"""Choose a PyTorch device that can actually run the bundled build."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def resolve_device(requested: str | None, *, allow_mps: bool = True) -> str:
    """Return a concrete device for ``auto``, or check an explicit choice.

    ``auto`` prefers a supported NVIDIA GPU, then Apple's MPS (when allowed),
    then the CPU.
    """
    choice = (requested or "auto").strip().lower()
    kind, separator, suffix = choice.partition(":")
    if kind == "auto":
        usable, reason = cuda_status()
        if usable:
            return "cuda"
        if reason:
            logger.warning("Not using the GPU: %s. Using the CPU instead.", reason)
        return "mps" if allow_mps and mps_available() else "cpu"
    if kind == "cpu":
        return "cpu"
    if kind == "cuda":
        if separator and not suffix.isdecimal():
            raise ValueError(f"Invalid CUDA device '{choice}'. Choose cuda or an index such as cuda:1.")
        usable, reason = cuda_status(int(suffix or 0))
        if not usable:
            raise ValueError(
                f"CUDA was selected, but {reason or 'no NVIDIA GPU is available'}. "
                "Choose auto or cpu."
            )
        return choice
    if kind == "mps":
        if not allow_mps:
            raise ValueError("MPS is unavailable for training. Choose auto or cpu.")
        if not mps_available():
            raise ValueError(
                "MPS was selected, but it is only available on Apple Silicon Macs. "
                "Choose auto or cpu."
            )
        return choice
    raise ValueError(f"Unknown device '{requested}'. Choose auto, cpu, cuda or mps.")


def cuda_status(index: int = 0) -> tuple[bool, str]:
    """Report whether CUDA is usable, with a reason when a GPU is present but not supported.

    Old GPUs (for example GTX 10xx, P100 or V100) still report CUDA as available,
    then fail on the first kernel when the PyTorch build has no code for them.
    """
    import torch

    if not torch.cuda.is_available():
        return False, ""
    if index and index >= torch.cuda.device_count():
        return False, f"cuda:{index} is not a visible NVIDIA GPU"
    major, minor = torch.cuda.get_device_capability(index)
    arches = _compiled_arches(torch.cuda.get_arch_list())
    if not arches or _supports(arches, major, minor):
        return True, ""
    oldest = min(version for _, version in arches)
    name = torch.cuda.get_device_name(index)
    return False, (
        f"{name} (compute capability {major}.{minor}) is not supported by the bundled "
        f"PyTorch, which needs compute capability {oldest[0]}.{oldest[1]} or newer"
    )


def describe(device: str) -> str:
    """Short, user-facing name of a resolved device."""
    kind = device.partition(":")[0]
    if kind == "cuda":
        import torch

        index = int(device.partition(":")[2] or 0)
        return f"the GPU ({torch.cuda.get_device_name(index)})"
    if kind == "mps":
        return "the Apple GPU (MPS)"
    return "the CPU"


def mps_available() -> bool:
    import torch

    backend = getattr(torch.backends, "mps", None)
    return bool(backend is not None and backend.is_available())


def _compiled_arches(names: list[str]) -> list[tuple[str, tuple[int, int]]]:
    """Parse ``sm_86`` / ``compute_90`` names; ignore variants such as ``sm_90a``."""
    arches = []
    for name in names:
        kind, _, digits = name.partition("_")
        if kind in {"sm", "compute"} and digits.isdigit() and len(digits) >= 2:
            arches.append((kind, (int(digits[:-1]), int(digits[-1]))))
    return arches


def _supports(arches: list[tuple[str, tuple[int, int]]], major: int, minor: int) -> bool:
    # Binaries run on the same major version with an equal or higher minor
    # version. PTX can be compiled for any newer GPU.
    return any(
        (kind == "sm" and version[0] == major and version[1] <= minor)
        or (kind == "compute" and version <= (major, minor))
        for kind, version in arches
    )
