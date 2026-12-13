"""Export TIAToolbox semantic predictions as importable QuPath regions."""

from __future__ import annotations

import json
import logging
from itertools import chain
from pathlib import Path
from typing import Any, Callable

import numpy as np
from shapely import make_valid
from shapely.errors import GEOSException
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, mapping, shape
from tiatoolbox.models.engine.semantic_segmentor import SemanticSegmentor
from tiatoolbox.utils.misc import dict_to_store_semantic_segmentor
from tiatoolbox.wsicore.wsireader import is_zarr

logger = logging.getLogger(__name__)


class QuPathSemanticSegmentor(SemanticSegmentor):
    """Export labels for QuPath tracing or retain the standalone GeoJSON path."""

    on_status: Callable[[str], None] = logger.info
    geometry: dict[str, int]
    native_export = False
    raster: dict[str, Any]

    def infer_wsi(self, dataloader, save_path, **kwargs):
        if not self.native_export:
            return super().infer_wsi(dataloader=dataloader, save_path=save_path, **kwargs)
        from tiatoolbox.models.architecture.utils import eval_model_if_nn_module
        from tiatoolbox.models.engine.semantic_segmentor import get_wsi_output_shape

        # TIAToolbox supplies the WSI grid, readers, pre-processing and model.
        # The usual full probability canvas can exceed RAM before tracing starts.
        self.model = eval_model_if_nn_module(model=self.model)
        infer = self._get_model_attr("infer_batch")
        dataset = dataloader.dataset
        h, w = get_wsi_output_shape(dataset)
        x, y, right, bottom = map(int, self.mask_bounds)
        width, height = min(w, right) - x, min(h, bottom) - y
        if width <= 0 or height <= 0:
            raise ValueError("The selected tiles lie outside the image.")

        def predictions():
            for batch in dataloader:
                values = infer(self.model, batch["image"], device=self.device)
                yield from zip(batch["output_locs"].numpy(), values, strict=True)

        labels = kwargs.get("class_dict") or self._get_model_attr("class_dict")
        path = save_path.parent / "labels.bin"
        self.raster = _write_labels(
            path, _merged_rows(predictions(), x, y, width, height), self._get_model_attr("postproc_func"),
            labels, self._ioconfig.ignore_index, self._calculate_scale_factor(dataloader), (x, y),
            self.on_status,
        )
        return {"path": path}

    def post_process_wsi(self, raw_predictions, save_path, **kwargs):
        if self.native_export:
            return raw_predictions
        return super().post_process_wsi(raw_predictions, save_path, **kwargs)

    def save_predictions(self, processed_predictions, output_type, save_path, **kwargs):
        if self.native_export:
            return processed_predictions["path"]
        # The sidecar always runs one slide in WSI mode. For ordinary in-memory
        # predictions ask the native converter for features, avoiding a large
        # pretty-printed intermediate file and a second parse of all coordinates.
        self.on_status("Tracing predicted regions…")
        if is_zarr(save_path.with_suffix(".zarr")):
            # Leave disk-backed slides and cache cleanup to TIAToolbox.
            path = super().save_predictions(processed_predictions, output_type, save_path, **kwargs)
            self.on_status("Reading regions from disk…")
            with path.open(encoding="utf-8") as fh:
                collection = json.load(fh)
        else:
            path = save_path.with_suffix(".json")
            predictions = super().save_predictions(processed_predictions, "dict", save_path, **kwargs)
            collection = dict_to_store_semantic_segmentor(
                patch_output=predictions,
                scale_factor=kwargs["scale_factor"],
                output_type="qupath",
                class_dict=kwargs.get("class_dict", self._get_model_attr("class_dict")),
                ignore_index=self._ioconfig.ignore_index,
                verbose=False,
            )
        self.geometry = _write_regions(path, collection["features"], self.on_status)
        return path


def _merged_rows(predictions, x0, y0, width, height):
    """Average overlapping output tiles, flushing rows as soon as no later tile can touch them."""
    sums = counts = None
    top = y0
    for bounds, tile in predictions:
        x, y, right, bottom = map(int, bounds)
        h, w, channels = tile.shape
        if (bottom - y, right - x) != (h, w) or y < top or x < x0:
            raise ValueError("Unexpected segmentation tile dimensions or grid order.")
        if sums is None:
            sums = np.zeros((h, width, channels), dtype=np.float32)
            counts = np.zeros((h, width, 1), dtype=np.uint32)
        while top < y:
            n = min(y - top, h, y0 + height - top)
            if n <= 0:
                raise ValueError("Segmentation tile lies outside the image.")
            yield sums[:n] / np.maximum(counts[:n], 1).astype(np.float32)
            sums[:-n], counts[:-n] = sums[n:], counts[n:]
            sums[-n:] = 0
            counts[-n:] = 0
            top += n
        left = x - x0
        end = min(right - x0, width)
        if left < end and np.any(tile):
            sums[:, left:end] += tile[:, :end - left]
            counts[:, left:end] += 1
    if sums is None:
        raise ValueError("No segmentation predictions were produced.")
    n = y0 + height - top
    yield sums[:n] / np.maximum(counts[:n], 1).astype(np.float32)


def _write_labels(path, blocks, postproc, classes, ignore, scale, origin, report):
    """Write an ephemeral row-major map. Reserve the largest value for unanalysed pixels."""
    labels = {int(k): str(v) for k, v in (classes or {}).items()}
    first = next(blocks)
    width, channels = first.shape[1:]
    maximum = max(max(labels, default=0), channels - 1, 1)
    dtype = np.dtype("u1" if maximum < 255 else ">u2")
    masked = np.iinfo(dtype).max
    if maximum >= masked:
        raise ValueError("Too many classes for a 16-bit segmentation map.")
    present = set()
    height = 0
    strips = chain([first], blocks)
    # The single-output tissue model applies a morphological filter across
    # rows. Give it the whole low-resolution plane to avoid strip seams.
    if channels == 1:
        strips = [np.concatenate(list(strips))]
    with path.open("wb") as output:
        for values in strips:
            prediction = np.asarray(postproc(values))
            if prediction.shape != values.shape[:2] or prediction.min() < 0 or prediction.max() >= masked:
                raise ValueError("Unexpected segmentation labels or dimensions.")
            strip = prediction.astype(dtype, copy=True)
            strip[~np.any(values, axis=-1)] = masked
            present.update(map(int, np.unique(strip)))
            strip.tofile(output)
            height += len(strip)
    report("Label map ready for tracing…")
    present.discard(masked)
    present.discard(ignore)
    sx, sy = np.broadcast_to(scale, (2,))
    return dict(width=int(width), height=int(height), bytes=dtype.itemsize,
                x=int(origin[0]), y=int(origin[1]), scale_x=float(sx), scale_y=float(sy),
                classes={i: labels.get(i, str(i)) for i in sorted(present)})


def _write_regions(path: Path, features: list[dict], on_status: Callable[[str], None]) -> dict[str, int]:
    """Check geometry and write compact JSON without building another full copy."""
    total = len(features)
    kept = repaired = 0
    temp = path.with_suffix(".json.tmp")
    on_status(f"Checking and exporting regions ({total:,} total)…")
    try:
        with temp.open("w", encoding="utf-8") as fh:
            fh.write('{"type":"FeatureCollection","features":[')
            for index, feature in enumerate(features):
                if index and index % 500 == 0:
                    on_status(f"Checked {index:,} of {total:,} regions…")
                original = feature.get("geometry")
                cleaned = _clean_geometry(original)
                if cleaned is None:
                    continue
                if cleaned is not original:
                    feature["geometry"] = cleaned
                    repaired += 1
                if kept:
                    fh.write(",")
                fh.write(json.dumps(feature, separators=(",", ":")))
                kept += 1
            fh.write("]}")
        on_status(f"Saving predicted regions ({kept:,} of {total:,})…")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    counts = {"kept": kept, "repaired": repaired, "dropped": total - kept}
    logger.info("Semantic regions in %s: %s", path, counts)
    return counts


def _clean_geometry(geometry: dict | None, min_area: float = 4.0) -> dict | None:
    """Repair self-intersections and filter slivers before QuPath rounds coordinates."""
    if not geometry:
        return None
    try:
        geom = shape(geometry)
        if not geom.is_valid:
            geom = make_valid(geom)
        elif isinstance(geom, Polygon):
            # Most features are already usable, including polygons with many
            # holes. Avoid converting those coordinates back into Python lists.
            return geometry if geom.area >= min_area else None
        elif isinstance(geom, MultiPolygon) and not geom.is_empty and all(
            part.area >= min_area for part in geom.geoms
        ):
            return geometry

        parts = [part for part in _polygons(geom) if part.area >= min_area]
        if not parts:
            return None
        result = parts[0] if len(parts) == 1 else MultiPolygon(parts)
        return mapping(result) if result.is_valid else None
    except (GEOSException, KeyError, TypeError, ValueError):
        return None


def _polygons(geom: Any):
    if isinstance(geom, Polygon):
        yield geom
    elif isinstance(geom, (MultiPolygon, GeometryCollection)):
        for part in geom.geoms:
            yield from _polygons(part)
