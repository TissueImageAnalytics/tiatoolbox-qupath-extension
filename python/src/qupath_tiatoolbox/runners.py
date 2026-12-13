"""Engine dispatch.

Maps an engine name to a tiatoolbox engine class and runs it on a single WSI.

All engines share the EngineABC contract; the only structural difference between
tasks is which class we instantiate. We always run with ``output_type="qupath"``
in WSI mode so each input slide produces a GeoJSON file the Java side can import
directly.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Callable, Sequence

import ijson
import numpy as np

from .calibration import pixel_size, reader_kwargs, valid_mpp
from .devices import describe, resolve_device

logger = logging.getLogger(__name__)


class _GeometryWarnings(logging.Filter):
    """Count TIAToolbox's per-polygon repair messages for one engine run."""

    count = 0

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno == logging.WARNING and record.msg == "Invalid geometry found, fix using buffer().":
            self.count += 1
            return logging.getLogger().isEnabledFor(logging.DEBUG)
        return True


@dataclass(frozen=True)
class _EngineSpec:
    module: str
    cls: str


_ENGINES: dict[str, _EngineSpec] = {
    "patch_predictor": _EngineSpec(
        "tiatoolbox.models.engine.patch_predictor", "PatchPredictor"
    ),
    "semantic_segmentor": _EngineSpec(
        "qupath_tiatoolbox.semantic", "QuPathSemanticSegmentor"
    ),
    "multi_task_segmentor": _EngineSpec(
        "tiatoolbox.models.engine.multi_task_segmentor", "MultiTaskSegmentor"
    ),
    "nucleus_detector": _EngineSpec(
        "tiatoolbox.models.engine.nucleus_detector", "NucleusDetector"
    ),
}


_VISIBLE_BOUNDS_MASK_BASELINE_BIN = 64
_VISIBLE_BOUNDS_MASK_MAX_DIMENSION = 8192


def _load(engine_name: str):
    spec = _ENGINES.get(engine_name)
    if spec is None:
        raise ValueError(
            f"Unknown engine '{engine_name}'. Known: {sorted(_ENGINES)}"
        )
    mod = __import__(spec.module, fromlist=[spec.cls])
    return getattr(mod, spec.cls)


def run_engine(
    *,
    engine: str = "",
    model: str = "",
    wsi_path: str,
    save_dir: str,
    device: str = "auto",
    batch_size: int = 8,
    num_workers: int = -1,
    classes: Sequence[str] | None = None,
    artifact_path: str | None = None,
    auto_get_mask: bool = True,
    visible_bounds: Any | None = None,
    mpp: Any | None = None,
    selection: str | None = None,
    native_export: bool = False,
    on_status: Callable[[str], None] = logger.info,
) -> dict[str, Any]:
    """Run one tiatoolbox engine on a WSI, optionally restricted to intersecting tiles.

    Supply a catalog engine and model, or an exported training directory or
    model_config.yaml via ``artifact_path``. The export determines its engine.
    ``mpp`` is QuPath's pixel size, used only if the file records none.
    A negative ``num_workers`` chooses loader workers from the image size.
    ``selection`` is a WKT polygon or multipolygon in full-slide pixels.
    Java clips the returned predictions to the precise selection boundary.

    Returns
    -------
    dict with keys:
        ``geojson``: list[str] of output GeoJSON paths (one per input WSI).
        ``geometry``: semantic feature counts before QuPath import.
        ``raster``: labels.bin description for native semantic export instead of features.
    """
    wsi = Path(wsi_path)
    if not wsi.exists():
        raise FileNotFoundError(f"WSI not found: {wsi_path}")

    out_dir = Path(save_dir)
    # TIAToolbox removes the entire directory recursively with overwrite=True.
    # Let it create a fresh directory. Also accept an existing empty one.
    if out_dir.exists():
        try:
            out_dir.rmdir()
        except OSError as exc:
            raise ValueError(f"Choose a new or empty output directory: {out_dir}") from exc

    reader_overrides, pixels = _inspect_slide(wsi, mpp, visible_bounds)
    if selection is not None:
        from shapely import from_wkt

        area = from_wkt(selection)
        if area.is_empty or not area.is_valid or area.area <= 0:
            raise ValueError("Select one or more valid area annotations.")
        pixels = min(pixels, math.ceil(area.area))
    else:
        area = None
    if num_workers < 0:
        num_workers = _auto_workers(pixels)

    engine_model: Any = model
    ioconfig = None
    if artifact_path:
        engine, engine_model, ioconfig = _load_training_export(Path(artifact_path))
        # load_trained_model restores the training class IDs and preprocessing.
        # Never remap these outputs with labels from the GUI's model picker.
        classes = None
        if (
            engine == "semantic_segmentor"
            and not native_export
            and ioconfig.ignore_index is None
            and engine_model.class_dict
            and (auto_get_mask or visible_bounds is not None)
        ):
            # A masked-out pixel has no probabilities. Plain argmax would turn
            # it into foreground class 0. Use an extra ID only during export.
            masked_id = max(map(int, engine_model.class_dict)) + 1
            engine_model.postproc_func = partial(
                _exclude_masked_pixels,
                postproc=engine_model.postproc_func,
                masked_id=masked_id,
            )
            ioconfig = replace(ioconfig, ignore_index=masked_id)

    EngineCls = _load(engine)
    device = resolve_device(device)

    logger.info(
        "Running %s with model=%s on %s (device=%s, batch_size=%d, num_workers=%d)",
        EngineCls.__name__, artifact_path or model, wsi.name, device, batch_size, num_workers,
    )

    eng = EngineCls(
        model=engine_model,
        batch_size=batch_size,
        num_workers=num_workers,
        device=device,
        verbose=False,
    )

    run_kwargs: dict[str, Any] = dict(
        images=[str(wsi)],
        patch_mode=False,
        save_dir=str(out_dir),
        overwrite=False,
        output_type="qupath",
        auto_get_mask=auto_get_mask,
    )

    if ioconfig is not None:
        run_kwargs["ioconfig"] = ioconfig

    if reader_overrides is not None:
        logger.info("Using QuPath's pixel size %s µm for %s", reader_overrides["mpp"], wsi.name)
        run_kwargs["wsireader_kwargs"] = reader_overrides

    if engine == "semantic_segmentor":
        eng.on_status = on_status
        eng.native_export = native_export
        if classes:
            run_kwargs["class_dict"] = dict(enumerate(classes))
    elif engine == "nucleus_detector" and classes:
        run_kwargs["class_dict"] = dict(enumerate(classes))
        run_kwargs["memory_threshold"] = 50
    elif engine == "multi_task_segmentor" and classes:
        # HoVerNet+ exports separate nuclei and epithelial layer files. The
        # catalog's labels describe the nuclei only, even when IDs overlap.
        named_tasks = getattr(eng.model, "class_dict", None) or {}
        if "nuclei_segmentation" in named_tasks:
            nuclei = named_tasks["nuclei_segmentation"] or {}
            run_kwargs["class_dict"] = {
                **named_tasks,
                "nuclei_segmentation": {**nuclei, **dict(enumerate(classes))},
            }

    _maybe_add_visible_bounds_mask(
        run_kwargs,
        wsi=wsi,
        visible_bounds=visible_bounds,
        auto_get_mask=auto_get_mask,
    )

    on_status(f"Running inference on {wsi.name} using {describe(device)}…")
    # Only the engine in this call gets a wrapper. Workers see the unmodified
    # dataset, never the Java callback or a reference to the engine.
    get_loader = getattr(eng, "get_dataloader", None)
    if get_loader is not None:
        def monitored(**kwargs: Any) -> _InferenceBatches:
            loader = get_loader(**kwargs)
            if area is not None:
                _select_tiles(loader.dataset, eng._calculate_scale_factor(loader), area)
            return _InferenceBatches(loader, on_status)

        eng.get_dataloader = monitored
    # TIAToolbox 2.2.1 reports attempted repairs through the root logger.
    repairs = _GeometryWarnings()
    root = logging.getLogger()
    original_filters = tuple(root.filters)
    root.addFilter(repairs)
    try:
        result = eng.run(**run_kwargs)
    except ValueError as exc:
        if auto_get_mask and "No patch coordinates remain after filtering" in str(exc):
            raise ValueError(
                "The automatic tissue mask left no patches to analyse. "
                "Try again with automatic tissue masking turned off."
            ) from exc
        raise
    finally:
        if get_loader is not None:
            del eng.get_dataloader
            eng.dataloader = None
        root.removeFilter(repairs)
        # EngineABC 2.2.1 adds this per image but skips removal on exceptions.
        for item in tuple(root.filters):
            if (item not in original_filters and type(item).__module__ == "tiatoolbox"
                    and type(item).__name__ == "DuplicateFilter"):
                root.removeFilter(item)
        if repairs.count:
            logger.warning("TIAToolbox attempted to repair %d invalid geometries in %s.", repairs.count, wsi.name)

    if engine == "semantic_segmentor" and native_export:
        return {"geojson": [], "raster": eng.raster}
    geojsons = _collect_geojson_paths(result, out_dir)
    logger.info("Engine produced %d GeoJSON file(s): %s", len(geojsons), geojsons)

    labels = classes if "class_dict" not in run_kwargs else None
    for path in geojsons:
        object_type = "detection" if engine == "nucleus_detector" else None
        if engine == "multi_task_segmentor" and "nuclei_segmentation" in eng.tasks:
            # TIAToolbox omits the task suffix for single-task models. For
            # mixed outputs (HoVerNet+) keep epithelial layers as annotations.
            nuclei = len(eng.tasks) == 1 or path.stem.endswith("_nuclei_segmentation")
            object_type = "detection" if nuclei else "annotation"
        if object_type or labels:
            _prepare_geojson(path, None if object_type == "annotation" else labels, object_type, on_status)

    response: dict[str, Any] = {"geojson": [str(p) for p in geojsons]}
    if engine == "semantic_segmentor":
        response["geometry"] = eng.geometry
    return response


class _InferenceBatches:
    """Check for cancellation between inference batches, including with persistent workers."""

    def __init__(self, loader: Any, report: Callable[[str], None]) -> None:
        self.loader = loader
        self.dataset = loader.dataset
        self.report = report

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self):
        total = len(self)
        self.report(f"Reading patches for {total:,} {'batch' if total == 1 else 'batches'}…")
        next_update = 0.0
        for index, batch in enumerate(self.loader, 1):
            now = time.monotonic()
            if now >= next_update or index == total:
                self.report(f"Predicting batch {index:,} of {total:,}…")
                next_update = now + 0.25
            yield batch
        self.report("Processing predictions…")


def _select_tiles(dataset: Any, scale: Any, area: Any) -> None:
    """Inputs include context. Test the output footprint, keeping the original stitching grid."""
    import shapely

    has_outputs = len(dataset.outputs) > 0
    coords = dataset.outputs if has_outputs else dataset.inputs
    xy = np.broadcast_to(np.asarray(scale, dtype=float), (2,))
    shapely.prepare(area)
    selected = np.zeros(len(coords), dtype=bool)
    for start in range(0, len(coords), 16384):
        boxes = shapely.box(*(coords[start:start + 16384] * np.tile(xy, 2)).T)
        selected[start:start + len(boxes)] = shapely.intersects(area, boxes) & ~shapely.touches(area, boxes)
    if not selected.any():
        raise ValueError("No prediction tiles intersect the selected areas. Check the tissue mask and selection.")
    dataset.inputs = dataset.inputs[selected]
    if has_outputs:
        dataset.outputs = dataset.outputs[selected]


def _load_training_export(path: Path) -> tuple[str, Any, Any]:
    """Load a TIAToolbox training directory or its model_config.yaml."""
    import yaml

    from tiatoolbox.models.engine.io_config import (
        IOPatchPredictorConfig,
        IOSegmentorConfig,
    )
    from tiatoolbox.models.training import load_trained_model
    from tiatoolbox.models.training.export import DEFAULT_CONFIG_FILENAME

    from .compact_unet import CompactUNet

    # TIAToolbox requires a class for architectures outside its own registry.
    # Only allow our exact, bundled class. Never import a module named by YAML.
    config_path = path / DEFAULT_CONFIG_FILENAME if path.is_dir() else path
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    compact_name = f"{CompactUNet.__module__}.{CompactUNet.__qualname__}"
    architecture = CompactUNet if config["architecture"]["class"] == compact_name else None
    model, ioconfig = load_trained_model(config_path, model=architecture)
    if isinstance(model, CompactUNet):
        if type(ioconfig) is not IOSegmentorConfig:
            raise ValueError("CompactUNet requires a semantic segmentation IO configuration.")
        expected = [size - 2 * model.inference_margin for size in ioconfig.patch_input_shape]
        output = ioconfig.patch_output_shape
        if min(expected) <= 0 or output is None or expected != list(output):
            raise ValueError("CompactUNet inference_margin does not match patch_output_shape.")
    if isinstance(ioconfig, IOPatchPredictorConfig):
        return "patch_predictor", model, ioconfig
    # IOInstanceSegmentorConfig is a subclass, but requires a different engine.
    if type(ioconfig) is IOSegmentorConfig:
        # Keep the trained model's own decision rule, including multiclass argmax.
        return "semantic_segmentor", model, ioconfig
    raise ValueError(
        "Expected a trained patch classifier or semantic segmentor with an "
        f"inference IO configuration in {path}, got {type(ioconfig).__name__}."
    )


def _inspect_slide(
    wsi: Path, mpp: Any | None, visible_bounds: Any | None
) -> tuple[dict[str, Any] | None, int]:
    """Return reader arguments with QuPath's pixel size, only for files that record
    none (such as PNG or JPEG tiles), and the number of baseline pixels to process.
    """
    from tiatoolbox.wsicore.wsireader import WSIReader

    try:
        with WSIReader.open(wsi) as reader:
            own_mpp = valid_mpp(reader.info.mpp)
            width, height = (int(size) for size in reader.info.slide_dimensions)
    except Exception:  # noqa: BLE001 - the engine reports the real error when it opens the file
        logger.debug("Could not inspect %s before inference", wsi, exc_info=True)
        return None, 0
    bounds = _parse_visible_bounds(visible_bounds)
    if bounds is not None:
        width, height = min(width, int(bounds[2])), min(height, int(bounds[3]))
    pair = pixel_size(mpp)
    overrides = reader_kwargs(pair) if pair is not None and not own_mpp else None
    return overrides, width * height


def _auto_workers(pixels: int) -> int:
    """Loader workers for an image with this many baseline pixels.

    A spawned worker (Windows, macOS) imports PyTorch afresh, which added about
    15 s per image on Windows: workers paid off only for whole slides. Forked
    workers (Linux) start almost at once.
    """
    import multiprocessing

    threshold = 100_000_000 if multiprocessing.get_start_method() == "fork" else 1_000_000_000
    if pixels < threshold:
        return 0
    return max(0, min(4, (os.cpu_count() or 1) // 2))


def _exclude_masked_pixels(image: Any, *, postproc: Any, masked_id: int) -> Any:
    """Preserve the model's predictions wherever the engine evaluated a tile."""
    return np.where(image.max(axis=-1) > 0, postproc(image), masked_id)


def _maybe_add_visible_bounds_mask(
    run_kwargs: dict[str, Any],
    *,
    wsi: Path,
    visible_bounds: Any | None,
    auto_get_mask: bool,
) -> None:
    if auto_get_mask or run_kwargs.get("masks") is not None:
        return

    mask = _visible_bounds_mask(wsi, visible_bounds)
    if mask is None:
        return

    run_kwargs["masks"] = [mask]


def _visible_bounds_mask(wsi: Path, visible_bounds: Any | None) -> np.ndarray | None:
    bounds = _parse_visible_bounds(visible_bounds)
    if bounds is None:
        return None

    from tiatoolbox.wsicore.wsireader import WSIReader

    with WSIReader.open(wsi) as reader:
        slide_w, slide_h = (
            int(value)
            for value in reader.slide_dimensions(resolution=1.0, units="baseline")
        )
    if slide_w <= 0 or slide_h <= 0:
        return None

    x, y, width, height = bounds
    end_x = x + width
    end_y = y + height
    if x <= 0 and y <= 0 and end_x >= slide_w and end_y >= slide_h:
        return None

    downsample = max(
        float(_VISIBLE_BOUNDS_MASK_BASELINE_BIN),
        slide_w / float(_VISIBLE_BOUNDS_MASK_MAX_DIMENSION),
        slide_h / float(_VISIBLE_BOUNDS_MASK_MAX_DIMENSION),
    )
    mask_w = max(1, int(math.ceil(slide_w / downsample)))
    mask_h = max(1, int(math.ceil(slide_h / downsample)))

    mask_x0 = _scale_bound_floor(x, slide_w, mask_w)
    mask_y0 = _scale_bound_floor(y, slide_h, mask_h)
    mask_x1 = _scale_bound_ceil(end_x, slide_w, mask_w)
    mask_y1 = _scale_bound_ceil(end_y, slide_h, mask_h)
    if mask_x1 <= mask_x0 or mask_y1 <= mask_y0:
        logger.warning(
            "Skipping empty QuPath visible-bounds mask for %s: bounds=%s slide=(%d, %d)",
            wsi,
            bounds,
            slide_w,
            slide_h,
        )
        return None

    mask = np.zeros((mask_h, mask_w), dtype=np.uint8)
    mask[mask_y0:mask_y1, mask_x0:mask_x1] = 1
    logger.info(
        "Using QuPath visible-bounds mask for %s: bounds=(%.0f, %.0f, %.0f, %.0f), slide=(%d, %d), mask=(%d, %d)",
        wsi.name,
        x,
        y,
        width,
        height,
        slide_w,
        slide_h,
        mask_w,
        mask_h,
    )
    return mask


def _parse_visible_bounds(value: Any | None) -> tuple[float, float, float, float] | None:
    if not isinstance(value, dict):
        return None
    try:
        x = float(value["x"])
        y = float(value["y"])
        width = float(value["width"])
        height = float(value["height"])
    except (KeyError, TypeError, ValueError):
        logger.warning("Ignoring invalid QuPath visible bounds: %r", value)
        return None
    if width <= 0 or height <= 0:
        return None
    return x, y, width, height


def _scale_bound_floor(value: float, source_size: int, target_size: int) -> int:
    scaled = math.floor(value * target_size / source_size)
    return min(target_size, max(0, scaled))


def _scale_bound_ceil(value: float, source_size: int, target_size: int) -> int:
    scaled = math.ceil(value * target_size / source_size)
    return min(target_size, max(0, scaled))


def _prepare_geojson(
    path: Path, classes: Sequence[str] | None, object_type: str | None, on_status: Callable[[str], None]
) -> None:
    """Stream TIAToolbox's FeatureCollection, keeping only one nucleus at a time."""
    on_status("Preparing predictions for QuPath…")
    temp = path.with_suffix(path.suffix + ".tmp")
    try:
        with path.open("rb") as source, temp.open("w", encoding="utf-8") as out:
            out.write('{"type":"FeatureCollection","features":[')
            for index, feature in enumerate(ijson.items(source, "features.item", use_float=True)):
                if index:
                    out.write(",")
                    if index % 10000 == 0:
                        on_status(f"Prepared {index:,} predictions for QuPath…")
                # TIAToolbox 2.2.1 writes objectType on the feature. QuPath
                # reads properties.objectType, falling back to the class in
                # properties.type and then to an annotation.
                if object_type:
                    feature.pop("objectType", None)
                    feature.setdefault("properties", {})["objectType"] = object_type
                if classes:
                    _relabel_feature(feature, classes)
                out.write(json.dumps(feature, separators=(",", ":")))
            out.write("]}")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _relabel_feature(feature: dict[str, Any], classes: Sequence[str]) -> None:
    """Map numeric class IDs to QuPath class names, retaining the embedded RGB."""
    props = feature.get("properties") or {}
    cls = props.get("classification")
    if not isinstance(cls, dict):
        return
    name = cls.get("name")
    idx = _class_index(name)
    if idx is None:
        idx = _class_index(props.get("class_value"))
    if idx is None:
        idx = _class_index(feature.get("class_value"))
    if idx is not None and 0 <= idx < len(classes):
        cls["name"] = feature["name"] = classes[idx]
    elif isinstance(name, str) and name in classes:
        feature["name"] = name


def _class_index(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        index = int(value)
        return index if float(value) == float(index) else None
    if isinstance(value, str):
        text = value.strip()
        if text:
            try:
                return int(text)
            except ValueError:
                return None
    return None


_GEOJSON_SUFFIXES = (".geojson", ".json")


def _flatten_paths(value: Any) -> Any:
    """Yield ``Path`` objects from arbitrarily-nested dicts/lists/tuples."""
    if value is None:
        return
    if isinstance(value, (str, Path)):
        yield Path(value)
    elif isinstance(value, dict):
        for v in value.values():
            yield from _flatten_paths(v)
    elif isinstance(value, (list, tuple, set)):
        for v in value:
            yield from _flatten_paths(v)


def _collect_geojson_paths(result: Any, out_dir: Path) -> list[Path]:
    """Normalise the engine's return value to a list of GeoJSON paths.

    Values can be nested (e.g. ``MultiTaskSegmentor`` returns a list per WSI).
    Only search this slide's directory if no paths were returned.
    """
    paths = list(_flatten_paths(result))
    found = [p for p in paths if p.suffix in _GEOJSON_SUFFIXES and p.exists()]
    if found:
        return found

    return sorted(p for p in out_dir.rglob("*") if p.suffix in _GEOJSON_SUFFIXES and p.is_file())
