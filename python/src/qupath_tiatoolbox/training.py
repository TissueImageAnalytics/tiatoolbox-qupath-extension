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
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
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
from tiatoolbox.models.training.export import DEFAULT_CONFIG_FILENAME
from tiatoolbox.wsicore.wsireader import WSIReader
from torch import nn
from torch.utils.data import DataLoader, Subset

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _SlideSpec:
    name: str
    wsi_path: Path
    geojson_path: Path
    split: str
    origin_x: float = 0.0
    origin_y: float = 0.0


@dataclass(frozen=True)
class _TrainingData:
    """Sampled patches and counts on the original grid, before jitter or resampling."""

    train: Subset
    val: Subset | None
    sampler: ClassBalancedIndexSampler | None
    grid_size: int
    train_counts: Counter[int]
    val_counts: Counter[int]

    def preview(self, class_mapping: dict[str, int], *, segmentation: bool) -> dict[str, Any]:
        train = {name: self.train_counts[index] for name, index in class_mapping.items()}
        val = {name: self.val_counts[index] for name, index in class_mapping.items()}
        if not segmentation and sum(count > 0 for count in train.values()) < 2:
            missing = ", ".join(name for name, count in train.items() if not count)
            raise ValueError(
                "Patch classification needs at least two classes in the training patches. "
                f"No training patches for {missing}. Check the split, annotations and patch size."
            )
        balanced = self.sampler is not None
        warnings = []
        for split, counts in (("training", train), ("validation", val)):
            if split == "validation" and self.val is None:
                continue
            missing = ", ".join(name for name, count in counts.items() if not count)
            if missing:
                if segmentation and balanced:
                    warnings.append(
                        f"No {split} patches are dominated by {missing}. "
                        "These labels may still appear in smaller regions."
                    )
                else:
                    warnings.append(f"No {split} patches for {missing}.")
        return {
            "train_counts": train,
            "val_counts": val,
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
        "epochs": 1,
        "batch_size": 8,
        "num_workers": 4,
        "patch_size": 224,
        "mpp": 0.5,
        "seed": 1,
        "log_every_n_steps": 20,
        "min_mask_ratio": 0.01,
        "max_patches_per_class_slide": 250,
        "ignore_unlabelled": False,
        "sampling": "capped",
        "samples_per_epoch": 384,
        "augmentation": "none",
        "jitter": 0,
        "optimizer": "adam",
        "learning_rate": 1e-4,
        "weight_decay": 0.0,
        "scheduler": "none",
        "monitor": "loss",
        "inference_margin": 0,
        "split_metadata_key": "",
        **payload,
    }
    options.setdefault("stride", options["patch_size"])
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
    """Run a QuPath project training workflow."""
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
    if options["monitor"] == "dice" and not any(slide.split == "val" for slide in slides):
        raise ValueError("Selecting the best model by Dice requires validation slides.")
    if options["sampling"] == "balanced":
        slides.sort(key=lambda slide: (slide.wsi_path.name, str(slide.wsi_path)))

    model_spec = dict(request.get("model") or {})
    model_spec.setdefault(
        "model_type", "EfficientUNetTissueMaskModel" if is_segmentation else "CNNModel"
    )
    if not is_segmentation:
        model_spec.setdefault("backbone", "resnet18")
    patch_size = int(options["patch_size"])
    stride = int(options["stride"])
    mpp = float(options["mpp"])
    seed = int(options["seed"])
    _check_cancelled(cancel_event)
    _validate_patch_size_against_slides(
        slides, patch_size=patch_size, mpp=mpp, cancel_event=cancel_event
    )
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
        stride=stride,
        mpp=mpp,
        ignore_unlabelled=ignore_unlabelled,
        inference_margin=int(options["inference_margin"]),
    )
    target_builder = _target_builder(task_type, class_mapping, options)
    data = _training_subsets(
        slides, stores, target_builder, model.preproc_func, options, listener, cancel_event
    )
    try:
        preview = data.preview(class_mapping, segmentation=is_segmentation)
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

        monitor = ("val_" if data.val is not None else "train_") + options["monitor"]
        config = {
            "task_type": task_type,
            "model": model_spec,
            "classes": classes,
            "class_mapping": class_mapping,
            "options": options,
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
        if confirm is not None and not confirm(json.dumps(preview)):
            raise TrainingCancelled("Training cancelled at the patch preview.")
        _check_cancelled(cancel_event)
        return _fit_model(model, export, data, config, listener, cancel_event)
    finally:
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
        if options["monitor"] == "dice":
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
            device=str(options["device"]),
            amp="auto",
            seed=int(options["seed"]),
            monitor=monitor,
            monitor_mode="max" if options["monitor"] == "dice" else "min",
            output_dir=output_dir,
            log_every_n_steps=log_every_n_steps,
        ),
        export=export,
        callbacks=[report_epoch],
    )

    _safe_status(listener, "Training...")
    trainer.fit()

    if trainer.best_epoch < 0:
        raise RuntimeError(
            "Training produced no best weights. Check the training and validation losses."
        )
    artifact_path = output_dir / DEFAULT_CONFIG_FILENAME

    _safe_status(listener, "Training complete.")
    return {
        "artifact": str(artifact_path),
        "output_dir": str(output_dir),
        "history": history,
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
    return CoverageClassTargetBuilder(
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
    stride: int,
    mpp: float,
    ignore_unlabelled: bool = False,
    inference_margin: int = 0,
) -> tuple[nn.Module, ModelExport]:
    """Pair the trained architecture with the exact arguments needed to reload it."""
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
        "stride_shape": [stride, stride],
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
            io_kwargs["stride_shape"] = [output_size, output_size]
        elif model_type == "EfficientUNetTissueMaskModel":
            if patch_size < 32 or patch_size % 32:
                raise ValueError("Efficient U-Net needs a patch size divisible by 32.")
            model = EfficientUNetTissueMaskModel(**model_kwargs)
            # Sparse training grids are valid, but inference must cover every pixel.
            io_kwargs["stride_shape"] = [min(stride, output_size)] * 2
        else:
            raise ValueError(f"Unsupported segmentation model_type: {model_type}")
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
            model = TimmModel(**model_kwargs, pretrained=bool(model_spec.get("pretrained", False)))
            # Reload the exported weights without fetching the initial backbone.
            model_kwargs["pretrained"] = False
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


def _parse_slides(payload: list[dict[str, Any]]) -> list[_SlideSpec]:
    slides = [
        _SlideSpec(
            name=str(item["name"]),
            wsi_path=Path(item["wsi_path"]),
            geojson_path=Path(item["geojson_path"]),
            split=str(item["split"]),
            origin_x=float(item.get("origin_x", 0.0) or 0.0),
            origin_y=float(item.get("origin_y", 0.0) or 0.0),
        )
        for item in payload
    ]
    if not slides:
        raise ValueError("Training request contains no slides.")
    return slides


def _safe_store_stem(slide: _SlideSpec, index: int) -> str:
    stem = "".join(
        character if character.isalnum() or character in {"-", "_", "."} else "_"
        for character in slide.name
    ).strip("._")
    if not stem:
        stem = "slide"
    return f"{slide.split}-{index:04d}-{stem}"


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
        store = SQLiteStore(store_path)
        try:
            # PathIO writes UTF-8. Passing a path makes TIAToolbox use the OS locale.
            with slide.geojson_path.open(encoding="utf-8") as annotations:
                store.add_from_geojson(
                    annotations,
                    transform=lambda annotation, slide=slide: _qupath_transform(
                        annotation,
                        origin_x=slide.origin_x,
                        origin_y=slide.origin_y,
                    ),
                )
            store.commit()
        finally:
            store.close()
        stores.append(store_path)
    return stores


def _validate_patch_size_against_slides(
    slides: list[_SlideSpec],
    *,
    patch_size: int,
    mpp: float,
    cancel_event: Any = None,
) -> None:
    too_small: list[str] = []
    for slide in slides:
        _check_cancelled(cancel_event)
        with WSIReader.open(slide.wsi_path) as reader:
            source_mpp = np.asarray(reader.info.mpp, dtype=float)
            if not np.all(np.isfinite(source_mpp) & (source_mpp > 0)):
                raise ValueError(
                    f"TIAToolbox could not read a valid pixel size (MPP) from {slide.name}. "
                    "Use an image with the original pixel size embedded in the file. "
                    "The training resolution and QuPath-only calibration cannot supply it."
                )
            width, height = reader.slide_dimensions(resolution=mpp, units="mpp")
        if patch_size <= width and patch_size <= height:
            continue
        too_small.append(
            f"{slide.name}: requested {patch_size}x{patch_size} px at {mpp:g} MPP, "
            f"image is {max(0, int(width))}x{max(0, int(height))} px at that resolution"
        )

    if not too_small:
        return

    examples = "\n".join(f"- {example}" for example in too_small[:5])
    extra = ""
    if len(too_small) > 5:
        extra = f"\n- ... and {len(too_small) - 5} more"
    raise ValueError(
        f"Patch size {patch_size}px at {mpp:g} MPP is larger than some selected "
        "training images.\n\nPlease choose a smaller patch size or lower MPP "
        f"value.\n\nExamples:\n{examples}{extra}"
    )


class _ProgressCoverageBuilder(CoverageClassTargetBuilder):
    """Report the one-off grid scan. Only the ordinary task builder reaches workers."""

    def __init__(self, count: int, listener: Any, cancel_event: Any, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.total = count
        self.done = 0
        self.listener = listener
        self.cancel_event = cancel_event

    def create_target(self, **kwargs: Any) -> int:
        _check_cancelled(self.cancel_event)
        target = super().create_target(**kwargs)
        self.done += 1
        if self.done % 100 == 0 or self.done == self.total:
            _safe_status(self.listener, f"Measuring patch coverage {self.done}/{self.total}")
        return target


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

    def grid(group: list[_SlideSpec], paths: list[Path]) -> SlideAnnotationPatchDataset:
        _check_cancelled(cancel_event)
        return SlideAnnotationPatchDataset(
            slide_inputs=[slide.wsi_path for slide in group],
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
        dataset = grid(slides, stores)
        # Grid eligibility is measured before jitter. Read only scalar coverage
        # labels here, then rasterize dense targets on demand during training.
        coverage = _ProgressCoverageBuilder(
            len(dataset),
            listener,
            cancel_event,
            class_mapping=target_builder.class_mapping,
            class_property="class",
            min_fraction=float(options["min_fraction"]),
            default_label=-1,
            overlap_method="rasterized",
        )
        dominant = np.asarray(dataset.compute_targets(coverage))
        eligible = np.flatnonzero(dominant != coverage.default_label)
        val_slides = np.array([slide.split == "val" for slide in slides])
        is_val = val_slides[dataset.sample_slide_indices[eligible]]
        train_indices, val_indices = eligible[~is_val], eligible[is_val]
        if not train_indices.size or (has_validation and not val_indices.size):
            phase = "training" if not train_indices.size else "validation"
            raise ValueError(f"No {phase} patches met the minimum class coverage.")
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
            train, val, sampler, len(dataset), Counter(train_labels), Counter(dominant[val_indices])
        )

    def capped(split: str) -> tuple[Subset, Counter[int]]:
        indices = [i for i, slide in enumerate(slides) if slide.split == split]
        group = [slides[i] for i in indices]
        paths = [stores[i] for i in indices]
        dataset = grid(group, paths)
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
            listener=listener,
            cancel_event=cancel_event,
        )

    train, train_counts = capped("train")
    val, val_counts = capped("val") if has_validation else (None, Counter())
    grid_size = len(train.dataset) + (len(val.dataset) if val else 0)
    return _TrainingData(train, val, None, grid_size, train_counts, val_counts)


def _capped_subset(
    dataset: SlideAnnotationPatchDataset,
    *,
    slides: list[_SlideSpec],
    stores: list[Path],
    max_per_class_slide: int,
    seed: int,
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
            WSIReader.open(slides[slide_index].wsi_path) as reader,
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
                    for label in matched:
                        remaining[label] = max(0, remaining[label] - 1)

    if not selected:
        raise ValueError("No labelled patches were available after sampling.")
    _safe_status(
        listener,
        f"Selected {len(selected)} patches after evaluating "
        f"{evaluated}/{len(dataset)} candidates ({ignored} ignored).",
    )
    return Subset(dataset, sorted(selected)), counts


def _qupath_transform(
    annotation: Annotation,
    *,
    origin_x: float = 0.0,
    origin_y: float = 0.0,
) -> Annotation:
    props = annotation.properties
    classification = props.get("classification")
    if isinstance(classification, dict):
        # QuPath serialises a derived PathClass as its ordered list of names.
        names = classification.get("names")
        name = classification.get("name")
        if isinstance(names, list) and names:
            props["class"] = ": ".join(names)
        elif name is not None:
            props["class"] = str(name)
    if "measurements" in props:
        measurements = props.pop("measurements")
        if isinstance(measurements, dict):
            props.update(measurements)
        elif isinstance(measurements, list):
            for measurement in measurements:
                if (
                    isinstance(measurement, dict)
                    and "name" in measurement
                    and "value" in measurement
                ):
                    props[str(measurement["name"])] = measurement["value"]
    if "objectType" in props:
        props["type"] = props.pop("objectType")
    if origin_x != 0.0 or origin_y != 0.0:
        try:
            from shapely.affinity import translate
        except ImportError as exc:  # pragma: no cover - tiatoolbox depends on shapely
            raise RuntimeError("Shapely is required to offset QuPath training annotations") from exc
        return Annotation(
            translate(annotation.geometry, xoff=origin_x, yoff=origin_y),
            props,
        )
    return annotation


def _safe_status(listener: Any, message: str) -> None:
    logger.info(message)
    if listener is None:
        return
    try:
        listener.onStatus(message)
    except Exception:
        logger.debug("Listener status callback failed", exc_info=True)
