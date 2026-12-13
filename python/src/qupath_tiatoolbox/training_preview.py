"""Bounded examples and coverage from the same grid used for training."""

from __future__ import annotations

import base64
import io
import logging
import random
from collections import Counter
from typing import Any

import numpy as np
from PIL import Image, ImageChops, ImageFilter
from tiatoolbox.models.training import MaskTargetBuilder

logger = logging.getLogger(__name__)
_MAX_EXAMPLES = 24
_THUMBNAIL_SIZE = 192


class PatchStats:
    """Collect coverage and reservoir-sample a few grid indices per label."""

    def __init__(self, seed: int, *, validation: bool) -> None:
        self.counts: Counter[int] = Counter()
        self.area: Counter[int] = Counter()
        self.below_half: Counter[int] = Counter()
        self.examples: dict[int, list[tuple[int, float]]] = {}
        self._limit = 1 if validation else 2
        # Independent of training, augmentation and the sampler's random stream.
        self._rng = random.Random(seed + int(validation))

    def record(self, index: int, label: int, fraction: float, *, mask: bool = False) -> None:
        self.counts[label] += 1
        self.area[label] += fraction
        if not mask and fraction < 0.5:
            self.below_half[label] += 1
        slots = self.examples.setdefault(label, [])
        if len(slots) < self._limit:
            slots.append((index, fraction))
        elif self._limit == 2 and 0 < self.below_half[label] < self.counts[label]:
            # For mixed classification labels show one example either side of
            # the 50% threshold. Keep sampling uniformly within each group.
            weak = fraction < 0.5
            count = self.below_half[label] if weak else self.counts[label] - self.below_half[label]
            if self._rng.randrange(count) == 0:
                position = 0 if (slots[0][1] < 0.5) == weak else 1
                slots[position] = (index, fraction)
        else:
            position = self._rng.randrange(self.counts[label])
            if position < self._limit:
                slots[position] = (index, fraction)

    def record_mask(self, index: int, mask: np.ndarray, default: int) -> None:
        sizes = np.bincount(mask.ravel())
        for label in np.flatnonzero(sizes):
            if label != default:
                self.record(index, int(label), int(sizes[label]) / mask.size, mask=True)

    def summary(self, mapping: dict[str, int], samples: int, segmentation: bool) -> dict:
        # Patches are all the same size. Segmentation uses every sampled pixel,
        # including background / ignored pixels. Classification uses assigned patches.
        return {
            name: {
                "patches": self.counts[label],
                "fraction": self.area[label] / max(1, samples if segmentation else self.counts[label]),
                "below_half": 0 if segmentation else self.below_half[label],
            }
            for name, label in mapping.items()
        }


def _encode(image: Image.Image, fmt: str) -> str:
    with io.BytesIO() as buffer:
        image.save(buffer, format=fmt, quality=90)
        return base64.b64encode(buffer.getvalue()).decode("ascii")


def _thumbnail(dataset, index, slide, name, label, fraction):
    """Read the unaugmented grid window, including QuPath's calibration overrides."""
    number = int(dataset.sample_slide_indices[index])
    reader = dataset._get_reader(number)
    bounds = tuple(map(int, dataset.sample_bounds[index]))
    scale = dict(resolution=dataset.resolution, units=dataset.units)
    pixels = reader.read_bounds(bounds, coord_space="resolution", **scale)
    baseline = reader.bounds_at_resolution_to_baseline(bounds, **scale)
    builder = dataset.target_builder
    if not isinstance(builder, MaskTargetBuilder):
        # Classification uses the winning class's area even where classes overlap.
        builder = MaskTargetBuilder(class_mapping={name: 1}, class_property="class")
        label = 1
    target = builder.create_target(
        store=dataset._get_store(number), patch_bounds=baseline, output_shape=pixels.shape[:2],
    )
    image = Image.fromarray(pixels).convert("RGB")
    image.thumbnail((_THUMBNAIL_SIZE, _THUMBNAIL_SIZE), Image.Resampling.LANCZOS)
    mask = Image.fromarray((target == label).astype(np.uint8) * 255)
    mask = mask.resize(image.size, Image.Resampling.BOX)
    # A translucent tint plus an opaque edge leaves tissue detail visible.
    edge = ImageChops.subtract(mask.filter(ImageFilter.MaxFilter(3)), mask.filter(ImageFilter.MinFilter(3)))
    overlay = Image.new("RGBA", image.size, (0, 210, 240, 0))
    overlay.putalpha(ImageChops.lighter(edge, mask.point(lambda v: v * 0.32)))
    return {
        "slide": slide.name, "split": slide.split, "fraction": fraction,
        "x": round(baseline[0] - slide.origin_x), "y": round(baseline[1] - slide.origin_y),
        "image": _encode(image, "JPEG"), "overlay": _encode(overlay, "PNG"),
    }


def patch_examples(data, slides, mapping, check_cancelled) -> dict[str, list[dict[str, Any]]]:
    """Give every class a turn before drawing second examples. Never write slide pixels to disk."""
    result = {}
    remaining = _MAX_EXAMPLES
    for split, subset, stats, slot in (
        ("train", data.train, data.train_stats, 0),
        ("val", data.val, data.val_stats, 0),
        ("train", data.train, data.train_stats, 1),
    ):
        if subset is None or stats is None:
            continue
        dataset = subset.dataset
        # Balanced sampling shares one grid, capped sampling has a grid per split.
        sources = slides if data.sampler is not None else [s for s in slides if s.split == split]
        try:
            for name, label in mapping.items():
                check_cancelled()
                choices = stats.examples.get(label, [])
                if len(choices) <= slot:
                    continue
                if not remaining:
                    return result
                remaining -= 1
                index, fraction = choices[slot]
                slide = sources[int(dataset.sample_slide_indices[index])]
                try:
                    item = _thumbnail(dataset, index, slide, name, label, fraction)
                except Exception:
                    logger.warning("Cannot preview patch %d from %s", index, slide.name, exc_info=True)
                    continue
                result.setdefault(name, []).append(item)
        finally:
            # Do not pass live readers or stores to data loader workers.
            dataset.close()
    return result
