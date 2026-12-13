"""Pixel sizes sent by QuPath for files that do not record their own."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def pixel_size(value: Any) -> tuple[float, float] | None:
    """QuPath sends [width, height] in microns, or nothing for an uncalibrated image."""
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    try:
        pair = (float(value[0]), float(value[1]))
    except (TypeError, ValueError):
        return None
    return pair if all(math.isfinite(size) and size > 0 for size in pair) else None


def valid_mpp(value: Any) -> bool:
    """Whether a reader reported a usable pixel size of its own."""
    if value is None:
        return False
    array = np.asarray(value, dtype=float)
    return bool(array.size) and bool(np.all(np.isfinite(array) & (array > 0)))


def reader_kwargs(mpp: tuple[float, float]) -> dict[str, Any]:
    """WSIReader.open arguments that supply QuPath's pixel size.

    TIAToolbox also reads masks and thumbnails by objective power, which such
    files lack too, so estimate it from the pixel size as TIAToolbox does.
    """
    from tiatoolbox.utils.misc import mpp2common_objective_power

    # The estimate comes back as a NumPy array, which the readers reject as a power.
    power = float(np.asarray(mpp2common_objective_power(float(np.mean(mpp)))))
    return {"mpp": mpp, "power": power}
