"""Export TIAToolbox semantic predictions as importable QuPath regions."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable

from shapely import make_valid
from shapely.errors import GEOSException
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, mapping, shape
from tiatoolbox.models.engine.semantic_segmentor import SemanticSegmentor
from tiatoolbox.utils.misc import dict_to_store_semantic_segmentor
from tiatoolbox.wsicore.wsireader import is_zarr

logger = logging.getLogger(__name__)


class QuPathSemanticSegmentor(SemanticSegmentor):
    """Keep the engine's predictions and contours, write each region just once."""

    on_status: Callable[[str], None] = logger.info
    geometry: dict[str, int]

    def save_predictions(self, processed_predictions, output_type, save_path, **kwargs):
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
