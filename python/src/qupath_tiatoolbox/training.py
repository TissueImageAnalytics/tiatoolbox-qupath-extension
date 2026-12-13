"""Training workflow used by the QuPath extension."""

from __future__ import annotations

import json
import logging
import math
import random
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import CancelledError
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any
from urllib.error import URLError

import numpy as np
import torch
from shapely.affinity import translate
from shapely.geometry import shape
from tiatoolbox.annotation import Annotation, SQLiteStore
from tiatoolbox.models.architecture.efficientunet_tissue_mask_model import (
    EfficientUNetTissueMaskModel,
)
from tiatoolbox.models.architecture.vanilla import CNNModel, TimmModel
from tiatoolbox.models.dataset import predefined_preproc_func
from tiatoolbox.models.engine.io_config import IOPatchPredictorConfig, IOSegmentorConfig
from tiatoolbox.models.training import (
    ClassBalancedIndexSampler,
    ClassificationTask,
    CoverageClassTargetBuilder,
    MaskTargetBuilder,
    ModelExport,
    SegmentationTask,
    SlideAnnotationPatchDataset,
    Trainer,
    TrainerConfig,
    get_augmentation,
    set_seed,
)
from tiatoolbox.models.training._resources import _cache_resource
from tiatoolbox.models.training.export import DEFAULT_CONFIG_FILENAME
from tiatoolbox.wsicore.wsireader import WSIReader
from torch import nn
from torch.utils.data import DataLoader, Subset

from .calibration import pixel_size, reader_kwargs, valid_mpp
from .devices import describe, resolve_device
from .log_config import configure_worker
from .training_preview import PatchStats, patch_examples

logger = logging.getLogger(__name__)

# Preview warnings: classes with fewer training patches than this, and a ratio
# between the largest and smallest class, suggest the data needs another look.
_FEW_PATCHES = 20
_IMBALANCE_RATIO = 10
_COVERAGE_ADVICE = (
    "Check the image split and annotations. Try a smaller patch size or larger annotated "
    "regions before lowering Minimum class fraction."
)


@dataclass(frozen=True)
class _SlideSpec:
    name: str
    wsi_path: Path
    geojson_path: Path
    split: str
    origin_x: float = 0.0
    origin_y: float = 0.0
    # QuPath's pixel size, used only for files that do not record their own.
    mpp: tuple[float, float] | None = None


@dataclass(frozen=True)
class _TrainingData:
    """Sampled patches and counts on the original grid, before jitter or resampling."""

    train: Subset
    val: Subset | None
    sampler: ClassBalancedIndexSampler | None
    grid_size: int
    train_counts: Counter[int]
    val_counts: Counter[int]
    # Balanced counts describe dominance. Masks may contain additional labels.
    train_stats: PatchStats | None = None
    val_stats: PatchStats | None = None

    def preview(
        self, class_mapping: dict[str, int], *, segmentation: bool, ignore_unlabelled: bool = False
    ) -> dict[str, Any]:
        train = {name: self.train_counts[index] for name, index in class_mapping.items()}
        val = {name: self.val_counts[index] for name, index in class_mapping.items()}
        if not segmentation and sum(count > 0 for count in train.values()) < 2:
            missing = ", ".join(name for name, count in train.items() if not count)
            raise ValueError(
                "Patch classification needs at least two classes in the training patches. "
                f"No training patches for {missing}. {_COVERAGE_ADVICE}"
            )
        balanced = self.sampler is not None
        warnings = []
        for split, counts, stats in (("training", train, self.train_stats), ("validation", val, self.val_stats)):
            if split == "validation" and self.val is None:
                continue
            labels = stats.counts if stats is not None else {
                class_mapping[name] for name, count in counts.items() if count
            }
            missing = ", ".join(name for name, label in class_mapping.items() if label not in labels)
            if split == "training" and ignore_unlabelled and len(labels) < 2:
                raise ValueError(
                    "Segmentation with unannotated pixels ignored needs at least two classes "
                    f"in the training masks. No training pixels for {missing}. "
                    "Check the image split or add examples of the missing classes to training images."
                )
            if missing:
                warnings.append(f"No {split} patches for {missing}.")
            if segmentation and balanced and split == "training":
                minority = ", ".join(
                    name for name, count in counts.items() if not count and class_mapping[name] in labels
                )
                if minority:
                    warnings.append(
                        f"No training patches are dominated by {minority}. "
                        "The masks contain these labels, but balancing cannot target them directly."
                    )
        few = {name: count for name, count in train.items() if 0 < count < _FEW_PATCHES}
        if few:
            listed = ", ".join(f"{name} ({count})" for name, count in few.items())
            if balanced and segmentation:
                warnings.append(
                    f"Few training patches have these dominant labels — {listed}. "
                    "Balancing may repeat the same patches often."
                )
            else:
                warnings.append(
                    f"Few training patches for {listed}. The model may not learn "
                    f"{'this class' if len(few) == 1 else 'these classes'} reliably. "
                    "Add annotations or use a smaller patch size."
                )
        present = {name: count for name, count in train.items() if count}
        if not balanced and len(present) > 1:
            largest = max(present, key=present.__getitem__)
            smallest = min(present, key=present.__getitem__)
            if present[largest] >= _IMBALANCE_RATIO * present[smallest]:
                warnings.append(
                    f"Training patches are imbalanced: {largest} {present[largest]}, "
                    f"{smallest} {present[smallest]}. Consider Balance classes sampling."
                )
        return {
            "train_counts": train,
            "val_counts": val,
            "train_coverage": self.train_stats.summary(class_mapping, len(self.train), segmentation)
            if self.train_stats else {},
            "val_coverage": self.val_stats.summary(class_mapping, len(self.val), segmentation)
            if self.val_stats and self.val is not None else {},
            "train_samples": len(self.train),
            "val_samples": 0 if self.val is None else len(self.val),
            "draws": len(self.sampler) if balanced else len(self.train),
            "count_kind": "contains" if segmentation and not balanced else "dominant",
            "warnings": warnings,
        }


class TrainingCancelled(CancelledError):
    """Raised when the Java side requests cancellation."""


class _ProgressDataLoader(DataLoader):
    """Check for cancellation in the sidecar, never in worker processes."""

    def __init__(
        self,
        *args: Any,
        phase: str,
        listener: Any,
        cancel_event: Any,
        log_every_n_steps: int,
        check_ignore_index: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.phase = phase
        self.listener = listener
        self.cancel_event = cancel_event
        self.log_every_n_steps = log_every_n_steps
        self.check_ignore_index = check_ignore_index

    def __iter__(self) -> Iterator[Any]:
        _check_cancelled(self.cancel_event)
        # Jitter can shift every patch off its labels. Check CPU targets only
        # until the first valid one, before the trainer can save a zero-loss epoch.
        labelled = self.check_ignore_index is None
        for step, batch in enumerate(super().__iter__(), start=1):
            _check_cancelled(self.cancel_event)
            if not labelled and isinstance(batch, dict) and torch.is_tensor(batch.get("target")):
                labelled = bool((batch["target"] != self.check_ignore_index).any())
            if self.log_every_n_steps > 0 and step % self.log_every_n_steps == 0:
                _safe_status(self.listener, f"{self.phase} step {step}/{len(self)}")
            yield batch
        if not labelled:
            raise ValueError(
                "No labelled targets remained in this training epoch after patch jitter. "
                "Reduce jitter or set it to zero, then try again."
            )


def _check_cancelled(event: Any) -> None:
    if event is not None and event.is_set():
        raise TrainingCancelled("Training cancelled.")


def _resolve_options(payload: dict[str, Any], *, segmentation: bool) -> dict[str, Any]:
    options = {
        "device": "auto",
        "epochs": 10,
        "batch_size": 8,
        "num_workers": 4,
        "patch_size": 256,
        "mpp": 0.5,
        "seed": 1,
        "log_every_n_steps": 20,
        "min_mask_ratio": 0.01,
        "max_patches_per_class_slide": 250,
        "ignore_unlabelled": False,
        "sampling": "capped",
        "samples_per_epoch": 384,
        "augmentation": "light",
        "jitter": 0,
        "optimizer": "adam",
        "learning_rate": 1e-4,
        "weight_decay": 0.0,
        "scheduler": "none",
        # Validation loss often rises after the first epoch while Dice still improves.
        "monitor": "dice" if segmentation else "loss",
        "inference_margin": 0,
        "split_metadata_key": "",
        **payload,
    }
    options.setdefault("stride", options["patch_size"])
    # A classification patch is labelled by its dominant class, so require it to
    # cover half the patch. Segmentation learns every labelled pixel instead.
    if not segmentation:
        options.setdefault("min_fraction", 0.5)
    options.setdefault("min_fraction", 0.05 if options["sampling"] == "balanced" else 0.0)
    choices = {
        "sampling": ("capped", "balanced"),
        "augmentation": ("none", "light"),
        "optimizer": ("adam", "adamw"),
        "scheduler": ("none", "cosine"),
        "monitor": ("loss", "dice") if segmentation else ("loss",),
    }
    for key, allowed in choices.items():
        if options[key] not in allowed:
            raise ValueError(f"Unsupported {key}: {options[key]}")
    if str(options["device"]).partition(":")[0] == "mps":
        raise ValueError(
            "TIAToolbox 2.2.1 training requires double precision, which MPS does not "
            "support. Choose auto or CPU for training."
        )
    if not segmentation and options["ignore_unlabelled"]:
        raise ValueError("Ignoring unlabelled pixels applies only to semantic segmentation.")
    if options["sampling"] == "balanced" and int(options["samples_per_epoch"]) <= 0:
        raise ValueError("Samples per epoch must be positive.")
    if not 0 <= float(options["min_fraction"]) <= 1:
        raise ValueError("Minimum class coverage must be a fraction between 0 and 1.")
    for key in ("patch_size", "stride", "batch_size", "epochs"):
        if int(options[key]) <= 0:
            raise ValueError(f"{key} must be positive.")
    for key in ("jitter", "inference_margin", "num_workers"):
        if not isinstance(options[key], int) or options[key] < 0:
            raise ValueError(f"{key} must be a non-negative integer.")
    if not math.isfinite(float(options["mpp"])) or float(options["mpp"]) <= 0:
        raise ValueError("Training resolution `mpp` must be positive.")
    return options


def _write_json(path: Path, data: Any) -> None:
    """Keep the last completed epoch readable if a run is interrupted."""
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False, default=str), encoding="utf-8")
    temp.replace(path)


def _finite_metrics(metrics: dict[str, float]) -> dict[str, float | None]:
    return {key: value if math.isfinite(value) else None for key, value in metrics.items()}


def run_training(
    request: dict[str, Any],
    *,
    listener: Any = None,
    cancel_event: Any = None,
) -> dict[str, Any]:
    """Train on a QuPath project and return a checkpoint summary.

    The live results view and reopened runs both read history.json from the run folder.
    """
    _safe_status(listener, "Preparing training data...")

    task_type = str(request.get("task_type") or "patch_classification")
    if task_type not in {"patch_classification", "semantic_segmentation"}:
        raise ValueError(f"Unsupported training task: {task_type}")
    is_segmentation = task_type == "semantic_segmentation"

    options = _resolve_options(request.get("options") or {}, segmentation=is_segmentation)
    ignore_unlabelled = options["ignore_unlabelled"]
    use_background = is_segmentation and not ignore_unlabelled
    output_dir = Path(request["output_dir"])
    classes = list(request["classes"])
    if len(classes) < (1 if use_background else 2):
        raise ValueError(
            "Select at least one class for segmentation with background, or two classes otherwise."
        )
    class_mapping = _class_mapping(request, classes, first_index=int(use_background))
    if ignore_unlabelled and (
        len(classes) > 255
        or set(class_mapping) != set(classes)
        or set(class_mapping.values()) != set(range(len(classes)))
    ):
        raise ValueError(
            "Ignoring unlabelled pixels requires consecutive class IDs from 0 through at most 254."
        )
    slides = _parse_slides(request.get("slides", []))
    if any(slide.split not in {"train", "val"} for slide in slides):
        raise ValueError("Each training slide must have a train or val split.")
    if not any(slide.split == "train" for slide in slides):
        raise ValueError("Training request contains no training slides.")
    has_validation = any(slide.split == "val" for slide in slides)
    # An explicit metadata split might assign every image to training.
    if not has_validation:
        options["monitor"] = "loss"
    if options["sampling"] == "balanced":
        slides.sort(key=lambda slide: (slide.wsi_path.name, str(slide.wsi_path)))

    model_spec = dict(request.get("model") or {})
    model_spec.setdefault(
        "model_type", "EfficientUNetTissueMaskModel" if is_segmentation else "CNNModel"
    )
    if not is_segmentation:
        model_spec.setdefault("backbone", "resnet18")
    patch_size = int(options["patch_size"])
    mpp = float(options["mpp"])
    seed = int(options["seed"])
    device = resolve_device(str(options["device"]), allow_mps=False)
    _check_cancelled(cancel_event)
    slides = _check_slides(slides, patch_size=patch_size, mpp=mpp, cancel_event=cancel_event)
    output_dir.mkdir(parents=True, exist_ok=True)
    stores = _build_stores(slides, output_dir / "annotation-stores", listener, cancel_event)

    _safe_status(listener, "Building model...")
    set_seed(seed)
    class_dict = {index: name for name, index in class_mapping.items()}
    if use_background:
        class_dict[0] = "Background"
    class_dict = dict(sorted(class_dict.items()))
    model, export = _build_model_and_export(
        task_type=task_type,
        model_spec=model_spec,
        class_dict=class_dict,
        patch_size=patch_size,
        mpp=mpp,
        ignore_unlabelled=ignore_unlabelled,
        inference_margin=int(options["inference_margin"]),
    )
    target_builder = _target_builder(task_type, class_mapping, options)
    data = _training_subsets(
        slides, stores, target_builder, model.preproc_func, options, listener, cancel_event
    )
    try:
        preview = data.preview(
            class_mapping, segmentation=is_segmentation, ignore_unlabelled=ignore_unlabelled
        )
        preview["device"] = describe(device)
        batch_size = int(options["batch_size"])
        # DenseNet's last pooling layer rounds down, leaving a 1x1 feature map up to 60 px.
        singleton_limit = 60 if model_spec.get("backbone") == "densenet121" else 32
        if (
            patch_size <= singleton_limit
            and model_spec["model_type"] != "CompactUNet"
            and (batch_size == 1 or preview["draws"] % batch_size == 1)
        ):
            raise ValueError(
                f"A training batch with only one {patch_size} px patch cannot use batch "
                "normalisation in this model. Increase the patch size to at least 64 px "
                "or choose a batch size that avoids a final batch of one."
            )

        # Check the samples before fetching weights. Preserve the requested
        # setting alongside the actual initialization for reproducibility.
        if not is_segmentation:
            requested = bool(model_spec.get("pretrained"))
            model_spec["pretrained_requested"] = requested
            model_spec["pretrained"] = False
            if requested:
                _check_cancelled(cancel_event)
                _safe_status(listener, f"Loading ImageNet weights for {model_spec['backbone']}...")
                problem = _load_pretrained_backbone(model, model_spec["model_type"], model_spec["backbone"])
                if problem:
                    preview["warnings"].append(problem)
                else:
                    model_spec["pretrained"] = True

        monitor = ("val_" if has_validation else "train_") + options["monitor"]
        config = {
            "task_type": task_type,
            "model": model_spec,
            "classes": classes,
            "class_mapping": class_mapping,
            "options": options,
            "device": device,
            "output_dir": str(output_dir),
            "slides": [asdict(slide) for slide in slides],
            "grid_patches": data.grid_size,
            "train_samples": preview["train_samples"],
            "val_samples": preview["val_samples"],
            "best_metric": monitor,
            "preview": preview,
        }
        config_file = output_dir / "training_config.json"
        _write_json(config_file, config)
        _check_cancelled(cancel_event)
        for warning in preview["warnings"]:
            logger.warning(warning)
        confirm = getattr(listener, "confirmTraining", None)
        if confirm is not None:
            # Only the interactive dialog needs images. Keep them out of the run
            # configuration and release the payload before training starts.
            review = preview
            if getattr(listener, "wantsTrainingExamples", lambda: False)() is True:
                _safe_status(listener, "Reading example patches…")
                review = dict(preview, examples=patch_examples(
                    data, slides, class_mapping, partial(_check_cancelled, cancel_event)
                ))
            _check_cancelled(cancel_event)
            if not confirm(json.dumps(review)):
                raise TrainingCancelled("Training cancelled at the patch preview.")
            del review
        _check_cancelled(cancel_event)
        return _fit_model(model, export, data, config, listener, cancel_event)
    finally:
        _close_datasets(data)


def _close_datasets(data: _TrainingData) -> None:
    data.train.dataset.close()
    if data.val is not None:
        data.val.dataset.close()


def _fit_model(
    model: nn.Module,
    export: ModelExport,
    data: _TrainingData,
    config: dict[str, Any],
    listener: Any,
    cancel_event: Any,
) -> dict[str, Any]:
    """Fit the confirmed sample set and publish the last complete epoch."""
    options = config["options"]
    monitor = config["best_metric"]
    by_dice = monitor.endswith("_dice")
    output_dir = Path(config["output_dir"])
    config_file = output_dir / "training_config.json"
    is_segmentation = config["task_type"] == "semantic_segmentation"
    ignore_unlabelled = options["ignore_unlabelled"]

    optimizer_cls = torch.optim.AdamW if options["optimizer"] == "adamw" else torch.optim.Adam
    optimizer = optimizer_cls(
        model.parameters(),
        lr=float(options["learning_rate"]),
        weight_decay=float(options["weight_decay"]),
    )
    epochs = int(options["epochs"])
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        if options["scheduler"] == "cosine"
        else None
    )
    task = (
        SegmentationTask(
            ignore_index=255 if ignore_unlabelled else -100,
            # Report each class as well as the same all-class macro averages.
            metric_classes=tuple(model.class_dict),
        )
        if is_segmentation
        else ClassificationTask(ignore_index=-100)
    )

    num_workers = int(options["num_workers"])
    log_every_n_steps = int(options["log_every_n_steps"])
    loader_kwargs = {
        "batch_size": int(options["batch_size"]),
        "num_workers": num_workers,
        "persistent_workers": num_workers > 0,
        "worker_init_fn": partial(configure_worker, level=logging.getLogger().getEffectiveLevel()),
        "listener": listener,
        "cancel_event": cancel_event,
        "log_every_n_steps": log_every_n_steps,
    }
    train_loader = _ProgressDataLoader(
        data.train,
        phase="train",
        sampler=data.sampler,
        shuffle=data.sampler is None,
        check_ignore_index=(
            task.ignore_index if options["jitter"] and (not is_segmentation or ignore_unlabelled)
            else None
        ),
        **loader_kwargs,
    )
    val_loader = (
        _ProgressDataLoader(data.val, phase="val", shuffle=False, **loader_kwargs)
        if data.val is not None
        else None
    )

    history: list[dict[str, float | None]] = []

    def report_epoch(trainer: Trainer, metrics: dict[str, float]) -> None:
        history.append(_finite_metrics(metrics))
        config["best_epoch"] = trainer.best_epoch
        config["best_value"] = (
            history[trainer.best_epoch - 1][monitor] if trainer.best_epoch > 0 else None
        )
        _write_json(output_dir / "history.json", history)
        _write_json(config_file, config)
        message = (
            f"Epoch {int(metrics['epoch'])}/{trainer.config.max_epochs}"
            f"  ·  Training loss {metrics['train_loss']:.4f}"
        )
        if "val_loss" in metrics:
            message += f"  ·  Validation loss {metrics['val_loss']:.4f}"
        if by_dice:
            message += f"  ·  Validation Dice {metrics[monitor]:.4f}"
        _safe_status(listener, message)

    trainer = Trainer(
        model=model,
        task=task,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        val_loader=val_loader,
        config=TrainerConfig(
            max_epochs=epochs,
            device=config["device"],
            amp="auto",
            seed=int(options["seed"]),
            monitor=monitor,
            monitor_mode="max" if by_dice else "min",
            output_dir=output_dir,
            log_every_n_steps=log_every_n_steps,
        ),
        export=export,
        callbacks=[report_epoch],
    )

    _safe_status(listener, f"Training on {describe(config['device'])}...")
    trainer.fit()

    if trainer.best_epoch < 0:
        raise RuntimeError(
            "Training produced no best weights. Check the training and validation losses."
        )
    artifact_path = output_dir / DEFAULT_CONFIG_FILENAME

    _safe_status(listener, f"Training complete. Kept epoch {trainer.best_epoch} of {epochs}.")
    return {
        "artifact": str(artifact_path),
        "output_dir": str(output_dir),
        "best_epoch": trainer.best_epoch,
        "best_metric": monitor,
        "best_value": config.get("best_value"),
        "train_samples": config["train_samples"],
        "val_samples": config["val_samples"],
    }


def _class_mapping(
    request: dict[str, Any],
    classes: list[str],
    *,
    first_index: int,
) -> dict[str, int]:
    payload = dict(request.get("class_mapping") or {})
    if payload:
        return {str(name): int(index) for name, index in payload.items()}
    return {name: index + first_index for index, name in enumerate(classes)}


class _MeasuredCoverage(CoverageClassTargetBuilder):
    """Use TIAToolbox's own winning fraction, including its exact/rasterized distinction."""

    def _class_coverages(self, annotations, patch_bounds, output_shape):
        areas = super()._class_coverages(annotations, patch_bounds, output_shape)
        self.winning_fraction = max(areas.values(), default=0.0)
        self.single_class = len(areas) == 1
        return areas


def _target_builder(
    task_type: str,
    class_mapping: dict[str, int],
    options: dict[str, Any],
) -> Any:
    if task_type == "semantic_segmentation":
        return MaskTargetBuilder(
            class_mapping=class_mapping,
            class_property="class",
            default_label=255 if options.get("ignore_unlabelled") else 0,
        )
    return _MeasuredCoverage(
        class_mapping=class_mapping,
        class_property="class",
        default_label=-100,
        min_fraction=float(options.get("min_fraction", 0.0)),
        overlap_method="rasterized" if options.get("sampling") == "balanced" else "exact",
    )


def _build_model_and_export(
    *,
    task_type: str,
    model_spec: dict[str, Any],
    class_dict: dict[int, str],
    patch_size: int,
    mpp: float,
    ignore_unlabelled: bool = False,
    inference_margin: int = 0,
) -> tuple[nn.Module, ModelExport]:
    """Pair the trained architecture with the exact arguments needed to reload it.

    The training stride only spaces the training patches. Prediction uses its own
    stride: whole patches for classification, overlapping tiles for segmentation.
    """
    is_segmentation = task_type == "semantic_segmentation"
    model_type = model_spec.get(
        "model_type", "EfficientUNetTissueMaskModel" if is_segmentation else "CNNModel"
    )
    model_kwargs: dict[str, Any] = {"num_classes": max(class_dict) + 1}
    resolution = {"units": "mpp", "resolution": mpp}
    io_kwargs = {
        "input_resolutions": [resolution],
        "output_resolutions": [resolution],
        "patch_input_shape": [patch_size, patch_size],
        "stride_shape": [patch_size, patch_size],
    }

    if inference_margin and model_type != "CompactUNet":
        raise ValueError("Only CompactUNet supports an inference margin.")
    if is_segmentation:
        output_size = patch_size - 2 * inference_margin
        if inference_margin < 0 or output_size <= 0:
            raise ValueError(
                "The inference margin must be non-negative and less than half the patch size."
            )
        if model_type == "CompactUNet":
            from .compact_unet import CompactUNet

            if patch_size < 32 or patch_size % 8:
                raise ValueError("CompactUNet needs a patch size of at least 32 divisible by 8.")
            model_kwargs = {
                "num_input_channels": 3,
                "num_output_channels": max(class_dict) + 1,
                "encoder": "unet",
                "encoder_levels": [16, 32, 64, 128],
                "class_dict": class_dict,
                "inference_margin": inference_margin,
            }
            model = CompactUNet(**model_kwargs)
        elif model_type == "EfficientUNetTissueMaskModel":
            if patch_size < 32 or patch_size % 32:
                raise ValueError("Efficient U-Net needs a patch size divisible by 32.")
            model = EfficientUNetTissueMaskModel(**model_kwargs)
        else:
            raise ValueError(f"Unsupported segmentation model_type: {model_type}")
        io_kwargs["stride_shape"] = [prediction_stride(output_size)] * 2
        ioconfig = IOSegmentorConfig(
            **io_kwargs,
            patch_output_shape=[output_size, output_size],
            save_resolution=resolution,
            ignore_index=None if ignore_unlabelled else 0,
        )
    else:
        model_kwargs["backbone"] = model_spec.get("backbone", "resnet18")
        if model_type == "CNNModel":
            model = CNNModel(**model_kwargs)
        elif model_type == "TimmModel":
            # Pretrained weights are loaded separately. The export reloads its own weights.
            model_kwargs["pretrained"] = False
            model = TimmModel(**model_kwargs)
        else:
            raise ValueError(f"Unsupported classification model_type: {model_type}")
        # This preset scales uint8 to [0, 1] and is restored by load_trained_model.
        model.preproc_func = predefined_preproc_func("kather100k")
        ioconfig = IOPatchPredictorConfig(**io_kwargs, ignore_index=None)

    model.class_dict = class_dict
    return model, ModelExport(
        model_kwargs=model_kwargs,
        class_dict=class_dict,
        ioconfig=ioconfig,
    )


def prediction_stride(output_size: int) -> int:
    """Overlap neighbouring prediction tiles by about an eighth.

    TIAToolbox's own segmentation models overlap their tiles in the same way:
    averaging the overlap can reduce visible seams along tile edges.
    """
    return output_size - max(1, output_size // 8)


def _load_pretrained_backbone(model: nn.Module, model_type: str, backbone: str) -> str | None:
    """Start from ImageNet features, which small pathology datasets need.

    Returns a warning for the preview instead of failing when the weights cannot
    be downloaded, for example offline.
    """
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
    from httpx import TransportError

    # The private builders give exactly the layer layout of model.feat_extract.
    from tiatoolbox.models.architecture.vanilla import (
        _get_architecture,
        _get_timm_architecture,
    )

    try:
        if model_type == "TimmModel":
            source = _get_timm_architecture(backbone, pretrained=True)
        else:
            source = _get_architecture(backbone, weights="DEFAULT")
    except (URLError, ConnectionError, TimeoutError, TransportError, HfHubHTTPError, LocalEntryNotFoundError) as exc:
        logger.warning("Could not load ImageNet weights for %s", backbone, exc_info=True)
        return (
            f"ImageNet weights for {backbone} could not be loaded ({type(exc).__name__}), "
            "so the model starts from random weights and needs more data to learn. "
            "Check the internet connection to use pretrained weights."
        )
    # A parameter mismatch can copy some layers before raising. Never train
    # that partially initialised model or describe it as a random start.
    model.feat_extract.load_state_dict(source.state_dict())
    return None


def _parse_slides(payload: list[dict[str, Any]]) -> list[_SlideSpec]:
    slides = [
        _SlideSpec(
            name=str(item["name"]),
            wsi_path=Path(item["wsi_path"]),
            geojson_path=Path(item["geojson_path"]),
            split=str(item["split"]),
            origin_x=float(item.get("origin_x", 0.0) or 0.0),
            origin_y=float(item.get("origin_y", 0.0) or 0.0),
            mpp=pixel_size(item.get("mpp")),
        )
        for item in payload
    ]
    if not slides:
        raise ValueError("Training request contains no slides.")
    return slides


def _open_slide(slide: _SlideSpec) -> WSIReader:
    """Use QuPath's pixel size only where the checked file recorded none."""
    if slide.mpp is None:
        return WSIReader.open(slide.wsi_path)
    return WSIReader.open(slide.wsi_path, **reader_kwargs(slide.mpp))


def _safe_store_stem(slide: _SlideSpec, index: int) -> str:
    stem = "".join(
        character if character.isalnum() or character in {"-", "_", "."} else "_"
        for character in slide.name
    ).strip("._")
    if not stem:
        stem = "slide"
    return f"{slide.split}-{index:04d}-{stem}"


def _qupath_annotation(feature: dict[str, Any], slide: _SlideSpec) -> Annotation:
    """Convert an exported QuPath area to a labelled full-slide geometry."""
    geometry = shape(feature["geometry"])
    if slide.origin_x or slide.origin_y:
        geometry = translate(geometry, xoff=slide.origin_x, yoff=slide.origin_y)
    props = feature["properties"]
    classification = props.get("classification")
    if isinstance(classification, dict):
        # QuPath serialises a derived PathClass as its ordered list of names.
        names = classification.get("names")
        if isinstance(names, list) and names:
            props["class"] = ": ".join(names)
        elif classification.get("name") is not None:
            props["class"] = str(classification["name"])
    if "objectType" in props:
        props["type"] = props.pop("objectType")
    return Annotation(geometry, props)


def _write_areas(store: SQLiteStore, slide: _SlideSpec) -> None:
    features = json.loads(slide.geojson_path.read_text(encoding="utf-8"))["features"]
    # TIAToolbox breaks equal-area mask ties by store key. add_from_geojson
    # generates fresh UUIDs, so use QuPath IDs and disambiguate missing or repeated IDs.
    keys = [f"{feature.get('id', '')}:{i:010d}" for i, feature in enumerate(features)]
    store.append_many((_qupath_annotation(feature, slide) for feature in features), keys=keys)
    store.commit()


def _build_stores(
    slides: list[_SlideSpec],
    stores_dir: Path,
    listener: Any,
    cancel_event: Any = None,
) -> list[Path]:
    stores_dir.mkdir(parents=True, exist_ok=True)
    stores: list[Path] = []
    for index, slide in enumerate(slides):
        _check_cancelled(cancel_event)
        _safe_status(listener, f"Converting annotations: {slide.name}")
        store_path = stores_dir / f"{_safe_store_stem(slide, index)}.db"
        if store_path.exists():
            store_path.unlink()
        with closing(SQLiteStore(store_path)) as store:
            _write_areas(store, slide)
        stores.append(store_path)
    return stores


def _check_slides(
    slides: list[_SlideSpec],
    *,
    patch_size: int,
    mpp: float,
    cancel_event: Any = None,
) -> list[_SlideSpec]:
    """Check each image's pixel size and its size at the training resolution.

    Returns the slides with QuPath's pixel size kept only for files that record
    none of their own, such as PNG, JPEG and untiled TIFF tiles.
    """
    checked: list[_SlideSpec] = []
    too_small: list[str] = []
    for slide in slides:
        _check_cancelled(cancel_event)
        with WSIReader.open(slide.wsi_path) as reader:
            own_mpp = valid_mpp(reader.info.mpp)
            if own_mpp:
                width, height = reader.slide_dimensions(resolution=mpp, units="mpp")
        if own_mpp:
            slide = replace(slide, mpp=None)
        elif slide.mpp is None:
            raise ValueError(
                f"{slide.name} has no pixel size (MPP) in its file or in QuPath. "
                "Set the pixel width and height in QuPath's Image tab, save the image, "
                "then try again."
            )
        else:
            with _open_slide(slide) as reader:
                width, height = reader.slide_dimensions(resolution=mpp, units="mpp")
        checked.append(slide)
        if patch_size <= width and patch_size <= height:
            continue
        too_small.append(
            f"{slide.name}: requested {patch_size}x{patch_size} px at {mpp:g} MPP, "
            f"image is {max(0, int(width))}x{max(0, int(height))} px at that resolution"
        )

    if not too_small:
        return checked

    examples = "\n".join(f"- {example}" for example in too_small[:5])
    extra = ""
    if len(too_small) > 5:
        extra = f"\n- ... and {len(too_small) - 5} more"
    raise ValueError(
        f"Patch size {patch_size}px at {mpp:g} MPP is larger than some selected "
        "training images.\n\nPlease choose a smaller patch size or lower MPP "
        f"value.\n\nExamples:\n{examples}{extra}"
    )


class _ProgressCoverageBuilder(_MeasuredCoverage):
    """Report the one-off grid scan. Only the ordinary task builder reaches workers."""

    def __init__(
        self, validation: np.ndarray, listener: Any, cancel_event: Any,
        mask_builder: MaskTargetBuilder | None, train_stats: PatchStats, val_stats: PatchStats, **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.validation = validation
        self.mask_builder = mask_builder
        self.train_stats = train_stats
        self.val_stats = val_stats
        self.total = len(validation)
        self.done = 0
        self.listener = listener
        self.cancel_event = cancel_event

    def build_target(self, annotations, patch_bounds, output_shape) -> int:
        label = super().build_target(annotations, patch_bounds, output_shape)
        if label != self.default_label:
            # compute_targets visits the grid in order. Use the same annotations
            # to count final mask pixels, including small and nested classes.
            stats = self.val_stats if self.validation[self.done] else self.train_stats
            if self.mask_builder is None:
                stats.record(self.done, label, self.winning_fraction)
            elif self.single_class:
                # With one class TIAToolbox's rasterized coverage already
                # equals the foreground mask fraction. Avoid painting it twice.
                stats.record(self.done, label, self.winning_fraction, mask=True)
            else:
                mask = self.mask_builder.build_target(annotations, patch_bounds, output_shape)
                stats.record_mask(self.done, mask, self.mask_builder.default_label)
        return label

    def create_target(self, **kwargs: Any) -> int:
        _check_cancelled(self.cancel_event)
        target = super().create_target(**kwargs)
        self.done += 1
        if self.done % 100 == 0 or self.done == self.total:
            _safe_status(self.listener, f"Measuring patch coverage {self.done}/{self.total}")
        return target


class _SlideDataset(SlideAnnotationPatchDataset):
    """Keep file paths and calibration in the worker snapshot, never decoded tiles."""

    def __init__(self, slides: list[_SlideSpec], **kwargs: Any) -> None:
        self._calibration = {i: slide.mpp for i, slide in enumerate(slides) if slide.mpp}
        if self._calibration:
            # VirtualWSIReader retains the whole RGB image. Bound this per worker.
            kwargs["cache_size"] = 2
        super().__init__(slide_inputs=[slide.wsi_path for slide in slides], **kwargs)

    def _get_reader(self, index: int) -> WSIReader:
        mpp = self._calibration.get(index)
        if mpp is None:
            return super()._get_reader(index)
        # Use TIAToolbox's process-local LRU so close(), fork and spawn all
        # treat calibrated and ordinary readers identically.
        return _cache_resource(
            self._reader_cache, index,
            lambda: WSIReader.open(self.slide_inputs[index], **reader_kwargs(mpp)),
            self.cache_size,
        )


def _training_subsets(
    slides: list[_SlideSpec],
    stores: list[Path],
    target_builder: Any,
    preproc: Any,
    options: dict[str, Any],
    listener: Any,
    cancel_event: Any,
) -> _TrainingData:
    """Build the training and validation views, retaining seed-stable grid indices."""
    balanced = options["sampling"] == "balanced"
    augmentation = options["augmentation"]
    transform = get_augmentation(augmentation) if augmentation != "none" else None
    has_validation = any(slide.split == "val" for slide in slides)
    train_stats = PatchStats(int(options["seed"]), validation=False)
    val_stats = PatchStats(int(options["seed"]), validation=True)

    def grid(indices: list[int]) -> SlideAnnotationPatchDataset:
        _check_cancelled(cancel_event)
        paths = [stores[i] for i in indices]
        return _SlideDataset(
            slides=[slides[i] for i in indices],
            annotation_stores=paths,
            target_builder=target_builder,
            preproc=preproc,
            patch_size=int(options["patch_size"]),
            stride=int(options["stride"]),
            resolution=float(options["mpp"]),
            units="mpp",
            within_bound=True,
            jitter=int(options["jitter"]),
            input_masks=None if balanced else paths,
            min_mask_ratio=0.0 if balanced else float(options["min_mask_ratio"]),
        )

    if balanced:
        _safe_status(listener, "Building the patch grid...")
        dataset = grid(list(range(len(slides))))
        # Grid eligibility and label presence are measured before jitter.
        val_slides = np.array([slide.split == "val" for slide in slides])
        validation = val_slides[dataset.sample_slide_indices]
        mask_builder = target_builder if isinstance(target_builder, MaskTargetBuilder) else None
        coverage = _ProgressCoverageBuilder(
            validation,
            listener,
            cancel_event,
            mask_builder,
            train_stats,
            val_stats,
            class_mapping=target_builder.class_mapping,
            class_property="class",
            min_fraction=float(options["min_fraction"]),
            default_label=-1,
            overlap_method="rasterized",
        )
        dominant = np.asarray(dataset.compute_targets(coverage))
        eligible = np.flatnonzero(dominant != coverage.default_label)
        is_val = validation[eligible]
        train_indices, val_indices = eligible[~is_val], eligible[is_val]
        if not train_indices.size or (has_validation and not val_indices.size):
            phase = "training" if not train_indices.size else "validation"
            raise ValueError(f"No {phase} patches met the minimum class coverage. {_COVERAGE_ADVICE}")
        train = Subset(dataset.with_transforms(pair_transform=transform), train_indices)
        val = Subset(dataset, val_indices) if has_validation else None
        train_labels = dominant[train_indices]
        sampler = ClassBalancedIndexSampler(
            train_labels, num_samples=int(options["samples_per_epoch"])
        )
        _safe_status(
            listener,
            f"Of {len(dataset)} grid patches, {len(train)} are eligible for training "
            f"and {len(val_indices)} for validation. Drawing {len(sampler)} per epoch.",
        )
        return _TrainingData(
            train, val, sampler, len(dataset), Counter(train_labels), Counter(dominant[val_indices]),
            train_stats, val_stats,
        )

    def capped(split: str) -> tuple[Subset, Counter[int]]:
        indices = [i for i, slide in enumerate(slides) if slide.split == split]
        group = [slides[i] for i in indices]
        paths = [stores[i] for i in indices]
        dataset = grid(indices)
        cap = int(options["max_patches_per_class_slide"])
        validation = split == "val"
        if not validation and transform is not None:
            dataset = dataset.with_transforms(pair_transform=transform)
        _safe_status(listener, f"Sampling {split} patches from {len(dataset)} candidates...")
        return _capped_subset(
            dataset,
            slides=group,
            stores=paths,
            max_per_class_slide=max(1, cap // 4) if validation else cap,
            seed=int(options["seed"]) + int(validation),
            stats=val_stats if validation else train_stats,
            listener=listener,
            cancel_event=cancel_event,
        )

    train, train_counts = capped("train")
    val, val_counts = capped("val") if has_validation else (None, Counter())
    grid_size = len(train.dataset) + (len(val.dataset) if val else 0)
    return _TrainingData(train, val, None, grid_size, train_counts, val_counts, train_stats, val_stats)


def _capped_subset(
    dataset: SlideAnnotationPatchDataset,
    *,
    slides: list[_SlideSpec],
    stores: list[Path],
    max_per_class_slide: int,
    seed: int,
    stats: PatchStats,
    listener: Any,
    cancel_event: Any,
) -> tuple[Subset, Counter[int]]:
    """Sample targets without reading pixels or materializing every patch mask."""
    if max_per_class_slide <= 0:
        raise ValueError("`max_patches_per_class_slide` must be positive.")

    candidates: dict[int, list[int]] = {}
    for index, slide_index in enumerate(dataset.sample_slide_indices.tolist()):
        candidates.setdefault(slide_index, []).append(index)

    builder = dataset.target_builder
    is_segmentation = isinstance(builder, MaskTargetBuilder)
    rng = random.Random(seed)
    selected: list[int] = []
    counts: Counter[int] = Counter()
    evaluated = 0
    ignored = 0
    for number, (slide_index, indices) in enumerate(candidates.items(), start=1):
        _check_cancelled(cancel_event)
        rng.shuffle(indices)
        _safe_status(
            listener,
            f"Sampling slide {number}/{len(candidates)} from {len(indices)} candidates...",
        )
        with (
            _open_slide(slides[slide_index]) as reader,
            closing(SQLiteStore(stores[slide_index])) as store,
        ):
            # Only wait for classes present on this slide. Background has no cap.
            names = store.pquery('props["class"]')
            remaining = {
                label: max_per_class_slide
                for name, label in builder.class_mapping.items()
                if name in names and (not is_segmentation or label != builder.default_label)
            }
            for index in indices:
                _check_cancelled(cancel_event)
                if not any(remaining.values()):
                    break

                bounds = tuple(dataset.sample_bounds[index].tolist())
                baseline = reader.bounds_at_resolution_to_baseline(
                    bounds, dataset.resolution, dataset.units
                )
                target = builder.create_target(
                    store=store,
                    patch_bounds=baseline,
                    output_shape=(bounds[3] - bounds[1], bounds[2] - bounds[0]),
                )
                evaluated += 1
                labels = np.unique(target) if is_segmentation else [target]
                matched = [label for label in labels if label in remaining]
                if not matched:
                    ignored += 1
                    continue
                # A segmentation patch can satisfy more than one class's quota.
                if any(remaining[label] for label in matched):
                    selected.append(index)
                    counts.update(matched)
                    if is_segmentation:
                        stats.record_mask(index, target, builder.default_label)
                    else:
                        stats.record(index, target, builder.winning_fraction)
                    for label in matched:
                        remaining[label] = max(0, remaining[label] - 1)

    if not selected:
        phase = "training" if slides[0].split == "train" else "validation"
        advice = "Check the annotations and patch size." if is_segmentation else _COVERAGE_ADVICE
        raise ValueError(f"No labelled {phase} patches were available after sampling. {advice}")
    _safe_status(
        listener,
        f"Selected {len(selected)} patches after evaluating "
        f"{evaluated}/{len(dataset)} candidates ({ignored} ignored).",
    )
    return Subset(dataset, sorted(selected)), counts


def _safe_status(listener: Any, message: str) -> None:
    logger.info(message)
    if listener is None:
        return
    try:
        listener.onStatus(message)
    except Exception:
        logger.debug("Listener status callback failed", exc_info=True)
