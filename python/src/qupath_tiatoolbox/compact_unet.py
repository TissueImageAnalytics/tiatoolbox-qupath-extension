"""Full-resolution U-Net with optional context around each inference tile."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from tiatoolbox.models.architecture.unet import UNetModel
from tiatoolbox.models.models_abc import unwrap_model


class CompactUNet(UNetModel):
    """Train on the entire RGB patch and keep only its centre when tiling."""

    def __init__(self, *, inference_margin: int = 0, **kwargs: Any) -> None:
        if not isinstance(inference_margin, int) or inference_margin < 0:
            raise ValueError("inference_margin must be a non-negative integer.")
        kwargs.setdefault("num_input_channels", 3)
        kwargs.setdefault("encoder_levels", [16, 32, 64, 128])
        if kwargs.setdefault("encoder", "unet") != "unet":
            raise ValueError("CompactUNet requires the full-resolution unet encoder.")
        # UNetModel.forward already scales raw RGB by 1/255.
        super().__init__(**kwargs)
        self.inference_margin = inference_margin

    @staticmethod
    @torch.inference_mode()
    def infer_batch(
        model: torch.nn.Module,
        batch_data: torch.Tensor | np.ndarray,
        *,
        device: str,
    ) -> np.ndarray:
        """Return NHWC probabilities matching the exported patch_output_shape."""
        images = torch.as_tensor(batch_data, device=device).permute(0, 3, 1, 2).float()
        margin = unwrap_model(model).inference_margin
        if 2 * margin >= min(images.shape[-2:]):
            raise ValueError("inference_margin must leave a nonempty output patch.")
        logits = model(images)
        if margin:
            logits = logits[..., margin:-margin, margin:-margin]
        return logits.softmax(dim=1).permute(0, 2, 3, 1).cpu().numpy()
