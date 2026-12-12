"""CPU integration tests for environments with the managed TIAToolbox installed."""

import json
import os
import pickle
import subprocess
import sys
import textwrap
import threading
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("tiatoolbox", reason="requires the extension's full Python runtime")

import torch
import tifffile
from PIL import Image
from qupath_tiatoolbox import training
from qupath_tiatoolbox.compact_unet import CompactUNet
from shapely.geometry import box, mapping
from tiatoolbox.annotation import SQLiteStore
from tiatoolbox.models.engine.io_config import IOPatchPredictorConfig, IOSegmentorConfig
from tiatoolbox.models.training import load_trained_model
from tiatoolbox.wsicore.wsireader import VirtualWSIReader, WSIReader

# Exported by QuPath 0.7.0 with the same PathIO options as TrainingProject.
QUPATH_AREAS = Path(__file__).parent / "fixtures" / "qupath-areas.geojson"


@pytest.fixture
def tiny_slide(tmp_path, monkeypatch):
    """Two labelled regions, each covering two patches before sampling."""
    image = np.random.default_rng(1).integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    path = tmp_path / "slide.svs"
    original_open = WSIReader.open

    def open_slide(input_img, *args, **kwargs):
        if isinstance(input_img, Path) and input_img == path:
            return VirtualWSIReader(image, mpp=8, power=1.25)
        return original_open(input_img, *args, **kwargs)

    monkeypatch.setattr(WSIReader, "open", staticmethod(open_slide))
    annotations = tmp_path / "labels.geojson"
    features = [
        {
            "type": "Feature",
            "geometry": mapping(box(x + 4, 4, x + 60, 124)),
            "properties": {"classification": {"name": label}},
        }
        for x, label in [(0, "Stroma"), (64, "Tumor")]
    ]
    annotations.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    return {"name": path.name, "wsi_path": str(path), "geojson_path": str(annotations)}


@pytest.mark.parametrize("segmentation", [False, True])
def test_training_defaults_and_overrides(segmentation):
    defaults = training._resolve_options({}, segmentation=segmentation)
    assert defaults["epochs"] == 10
    assert defaults["patch_size"] == defaults["stride"] == 256
    assert defaults["augmentation"] == "light"
    assert defaults["jitter"] == 0

    custom = training._resolve_options(
        {"patch_size": 128, "epochs": 1, "augmentation": "none"}, segmentation=segmentation
    )
    assert custom["epochs"] == 1
    assert custom["stride"] == 128
    assert custom["augmentation"] == "none"


def test_default_loader_workers_and_training_only_augmentation(tmp_path, tiny_slide, monkeypatch):
    # Inspect both loaders before iteration starts any child processes.
    trainer = Mock()
    trainer.return_value.best_epoch = 1
    monkeypatch.setattr(training, "Trainer", trainer)
    training.run_training(
        {
            "slides": [dict(tiny_slide, split=split) for split in ("train", "val")],
            "classes": ["Stroma", "Tumor"],
            "options": {"device": "cpu", "patch_size": 64, "mpp": 8},
            "output_dir": str(tmp_path),
        }
    )
    for name in ("train_loader", "val_loader"):
        loader = trainer.call_args.kwargs[name]
        assert loader.num_workers == 4
        assert loader.persistent_workers
        assert (loader.dataset.dataset.pair_transform is not None) == (name == "train_loader")


def test_sidecar_workers_on_calibrated_tiffs(tmp_path, tiny_slide):
    """Exercise real persistent workers from a callback thread, with a hard timeout."""
    slides = []
    rng = np.random.default_rng(1)
    for split in ("train", "val"):
        path = tmp_path / f"{split}.tiff"
        tifffile.imwrite(
            path, rng.integers(256, size=(128, 128, 3), dtype=np.uint8),
            tile=(32, 32), photometric="rgb", metadata=None,
            resolution=(1250, 1250), resolutionunit="CENTIMETER",  # 8 microns per pixel
        )
        slides.append(dict(tiny_slide, name=path.name, wsi_path=str(path), split=split))
    request = {
        "slides": slides,
        "classes": ["Stroma", "Tumor"],
        "model": {"backbone": "mobilenet_v3_small"},
        "options": {
            "device": "cpu", "num_workers": 2, "epochs": 2, "batch_size": 2,
            "patch_size": 64, "mpp": 8, "sampling": "balanced", "samples_per_epoch": 4,
            "augmentation": "light", "jitter": 4,
        },
        "output_dir": str(tmp_path),
    }
    script = textwrap.dedent("""
        import json, multiprocessing, sys, threading
        from concurrent.futures import ThreadPoolExecutor
        sys.path.insert(0, sys.argv[1])
        from qupath_tiatoolbox.bridge import TIATask

        workers = []
        class Listener:
            def onStatus(self, message):
                if message.startswith("Epoch "):
                    workers.append({p.pid for p in multiprocessing.active_children()})

        task = TIATask(threading.Event())
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = json.loads(pool.submit(task.runTraining, sys.stdin.read(), Listener()).result())
        assert result["status"] == "ok", result
        assert result["train_samples"] == result["val_samples"] == 4
        assert "history" not in result
        # Two workers per loader must survive from the first epoch into the second.
        assert len(workers) == 2 and len(workers[0]) == 4 and workers[0] == workers[1], workers
    """)
    # Use the same sidecar sources as pytest, including under isolated Python.
    source = str(Path(training.__file__).resolve().parents[1])
    subprocess.run(
        [sys.executable, "-I", "-X", "utf8", "-c", script, source],
        input=json.dumps(request), text=True, check=True, timeout=180,
        env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1"),
    )
    history = json.loads((tmp_path / "history.json").read_text(encoding="utf-8"))
    assert len(history) == 2 and "val_loss" in history[1]


@pytest.mark.parametrize(
    ("task", "model_type", "backbone", "validation"),
    [
        ("patch_classification", "CNNModel", "mobilenet_v3_small", True),
        ("patch_classification", "TimmModel", "efficientnet_b0", False),
        ("semantic_segmentation", "EfficientUNetTissueMaskModel", "efficientnet_b0", True),
    ],
)
def test_train_and_reload(tmp_path, tiny_slide, task, model_type, backbone, validation):
    slides = [dict(tiny_slide, split="train")]
    if validation:
        slides.append(dict(tiny_slide, split="val"))
    request = {
        "task_type": task,
        "model": {"model_type": model_type, "backbone": backbone},
        "options": {
            "device": "cpu",
            # The in-memory slide reader is monkeypatched only in this process.
            "num_workers": 0,
            "epochs": 1,
            "batch_size": 2,
            "patch_size": 64,
            "mpp": 8,
            "max_patches_per_class_slide": 1,
            "log_every_n_steps": 1,
        },
        "classes": ["Stroma", "Tumor"],
        "slides": slides,
        "output_dir": str(tmp_path),
    }
    listener = Mock()
    result = training.run_training(request, listener=listener)
    assert Path(result["artifact"]) == tmp_path / "model_config.yaml"
    assert result["train_samples"] == 2
    assert result["val_samples"] == (2 if validation else 0)
    history = json.loads((tmp_path / "history.json").read_text(encoding="utf-8"))
    assert ("val_loss" in history[0]) == validation
    assert np.isfinite(history[0]["train_loss"])
    listener.onStatus.assert_any_call("train step 1/1")
    preview = json.loads(listener.confirmTraining.call_args.args[0])
    config = json.loads((tmp_path / "training_config.json").read_text())
    assert config["preview"] == preview
    assert preview["train_counts"] == {"Stroma": 1, "Tumor": 1}
    assert preview["val_counts"] == {"Stroma": int(validation), "Tumor": int(validation)}
    assert preview["draws"] == preview["train_samples"] == 2
    assert preview["warnings"] == []

    model, config = load_trained_model(result["artifact"])
    assert type(model).__name__ == model_type
    assert config.patch_input_shape == [64, 64]
    assert config.stride_shape == [64, 64]
    assert config.input_resolutions == [{"resolution": 8, "units": "mpp"}]
    if task == "semantic_segmentation":
        assert isinstance(config, IOSegmentorConfig)
        assert config.ignore_index == 0
        assert model.class_dict == {0: "Background", 1: "Stroma", 2: "Tumor"}
        for index in model.class_dict:
            assert f"train_iou_{index}" in history[0]
            assert f"val_dice_{index}" in history[0]
    else:
        assert isinstance(config, IOPatchPredictorConfig)
        assert model.class_dict == {0: "Stroma", 1: "Tumor"}
        white = np.full((64, 64, 3), 255, dtype=np.uint8)
        assert torch.all(model.preproc_func(white) == 1)


def test_efficient_unet_validates_patch_and_bounds_prediction_stride():
    kwargs = dict(
        task_type="semantic_segmentation",
        model_spec={"model_type": "EfficientUNetTissueMaskModel"},
        class_dict={0: "Background", 1: "Tissue"},
        stride=224,
        mpp=1,
    )
    with pytest.raises(ValueError, match="divisible by 32"):
        training._build_model_and_export(patch_size=240, **kwargs)
    _, export = training._build_model_and_export(patch_size=128, **kwargs)
    assert export.ioconfig.patch_output_shape == export.ioconfig.stride_shape == [128, 128]


def test_dice_needs_validation(tmp_path, tiny_slide):
    with pytest.raises(ValueError, match="requires validation"):
        training.run_training({
            "task_type": "semantic_segmentation",
            "options": {"monitor": "dice"},
            "slides": [dict(tiny_slide, split="train")],
            "classes": ["Stroma"],
            "output_dir": str(tmp_path),
        })


@pytest.mark.parametrize(
    ("backbone", "size", "batch_size"),
    [("resnet18", 32, 1), ("densenet121", 48, 3)],
)
def test_single_small_patch_batch_preflight(tmp_path, tiny_slide, backbone, size, batch_size):
    with pytest.raises(ValueError, match=f"only one {size} px patch"):
        training.run_training({
            "model": {"backbone": backbone},
            "options": {"batch_size": batch_size, "patch_size": size, "mpp": 8},
            "slides": [dict(tiny_slide, split="train")],
            "classes": ["Stroma", "Tumor"],
            "output_dir": str(tmp_path),
        })


def test_cancel_between_batches():
    cancel = threading.Event()
    batches = iter(
        training._ProgressDataLoader(
            [1, 2], phase="train", listener=None, cancel_event=cancel, log_every_n_steps=0
        )
    )
    next(batches)
    cancel.set()
    with pytest.raises(training.TrainingCancelled):
        next(batches)


def test_missing_source_calibration_names_slide(tmp_path):
    path = tmp_path / "small.png"
    Image.new("RGB", (128, 128)).save(path)
    slide = training._SlideSpec("Uncalibrated ROI", path, tmp_path / "unused", "train")
    with pytest.raises(ValueError, match="MPP.*Uncalibrated ROI.*embedded"):
        training._validate_patch_size_against_slides([slide], patch_size=64, mpp=8)


@pytest.mark.parametrize("sampling", ["capped", "balanced"])
def test_classification_checks_sampled_labels_before_training(tmp_path, tiny_slide, sampling):
    # A selected class present only on validation slides cannot be learned.
    annotations = json.loads(Path(tiny_slide["geojson_path"]).read_text())
    slides = []
    for split, feature in zip(("train", "val"), annotations["features"], strict=True):
        path = tmp_path / f"{split}.geojson"
        path.write_text(json.dumps(dict(annotations, features=[feature])))
        slides.append(dict(tiny_slide, geojson_path=str(path), split=split))
    listener = Mock()
    with pytest.raises(ValueError, match="two classes.*Tumor"):
        training.run_training({
            "options": {"sampling": sampling, "patch_size": 64, "mpp": 8},
            "classes": ["Stroma", "Tumor"],
            "slides": slides,
            "output_dir": str(tmp_path),
        }, listener=listener)
    listener.confirmTraining.assert_not_called()


def test_qupath_area_export_preserves_class_paths_and_applies_the_display_origin(tmp_path):
    slide = training._SlideSpec("Crop", tmp_path / "slide.svs", QUPATH_AREAS, "train", 100, 200)
    (path,) = training._build_stores([slide], tmp_path, None)
    with closing(SQLiteStore(path)) as store:
        bounds = {a.properties["class"]: a.geometry.bounds for a in store.values()}
    assert bounds == {
        "Tumeur: Positive": (104, 204, 160, 324),
        "Stromă: Positive": (168, 204, 224, 324),
        "Artefact*": (100, 200, 103, 203),
    }


def test_equal_area_mask_ties_are_repeatable_across_imports(tmp_path, tiny_slide):
    path = Path(tiny_slide["geojson_path"])
    data = json.loads(path.read_text(encoding="utf-8"))
    first, second = data["features"]
    first["id"], second["id"] = "b", "a"
    second["geometry"] = first["geometry"]
    slide = training._SlideSpec("Crop", tmp_path / "slide.svs", path, "train")
    builder = training._target_builder("semantic_segmentation", {"Stroma": 1, "Tumor": 2}, {})

    def import_mask():
        path.write_text(json.dumps(data), encoding="utf-8")
        (db,) = training._build_stores([slide], tmp_path, None)
        with closing(SQLiteStore(db)) as store:
            mask = builder.create_target(store=store, patch_bounds=(0, 0, 128, 128), output_shape=(128, 128))
            return set(store.keys()), mask

    keys, mask = import_mask()
    assert keys == import_mask()[0]
    assert mask[20, 20] == 1
    data["features"].reverse()
    np.testing.assert_array_equal(import_mask()[1], mask)


@pytest.mark.parametrize("sampling", ["capped", "balanced"])
def test_preview_handles_utf8_hierarchies_and_missing_validation_class(tmp_path, tiny_slide, sampling):
    path = Path(tiny_slide["geojson_path"])
    data = json.loads(QUPATH_AREAS.read_text(encoding="utf-8"))
    data["features"] = data["features"][:2]  # Artefact* was left unchecked.
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    val = tmp_path / "val.geojson"
    val.write_text(json.dumps(dict(data, features=data["features"][:1])))
    listener = Mock()
    listener.confirmTraining.return_value = False
    request = {
        "classes": ["Tumeur: Positive", "Stromă: Positive"],
        "slides": [
            dict(tiny_slide, split="train"),
            dict(tiny_slide, split="val", geojson_path=str(val)),
        ],
        "output_dir": str(tmp_path),
        "options": {"patch_size": 64, "mpp": 8, "sampling": sampling},
    }
    with pytest.raises(training.TrainingCancelled):
        training.run_training(request, listener=listener)
    preview = json.loads(listener.confirmTraining.call_args.args[0])
    assert preview["train_counts"] == {"Tumeur: Positive": 2, "Stromă: Positive": 2}
    assert preview["val_counts"] == {"Tumeur: Positive": 2, "Stromă: Positive": 0}
    assert len(preview["warnings"]) == 1
    assert "Stromă: Positive" in preview["warnings"][0]
    assert not (tmp_path / "model_config.yaml").exists()
    listener.confirmTraining.side_effect = RuntimeError("Preview unavailable")
    with pytest.raises(RuntimeError, match="Preview unavailable"):
        training.run_training(request, listener=listener)


@pytest.mark.parametrize("segmentation", [True, False])
def test_unlabelled_jitter_epoch_cannot_save_weights(tmp_path, tiny_slide, segmentation):
    # Both narrow labels pass the coverage threshold. The seeded first epoch
    # shifts the left patch right and the right patch left, missing both.
    path = Path(tiny_slide["geojson_path"])
    data = json.loads(path.read_text())
    for feature, x in zip(data["features"], (1, 122), strict=True):
        feature["geometry"] = mapping(box(x, 4, x + 5, 60))
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Reduce jitter"):
        training.run_training({
            "task_type": "semantic_segmentation" if segmentation else "patch_classification",
            "model": (
                {"model_type": "CompactUNet"} if segmentation else {"backbone": "mobilenet_v3_small"}
            ),
            "classes": ["Stroma", "Tumor"],
            "slides": [dict(tiny_slide, split="train")],
            "output_dir": str(tmp_path),
            "options": {
                "device": "cpu", "num_workers": 0, "patch_size": 64, "mpp": 8,
                "sampling": "balanced", "samples_per_epoch": 8, "jitter": 12,
                "seed": 4, "ignore_unlabelled": segmentation,
            },
        })
    assert not (tmp_path / "best_model_weights.pth").exists()
    assert not (tmp_path / "last.ckpt").exists()


def test_balanced_compact_segmentation(tmp_path, tiny_slide):
    request = {
        "task_type": "semantic_segmentation",
        "model": {"model_type": "CompactUNet"},
        "classes": ["Tumor", "Stroma"],
        "slides": [dict(tiny_slide, split=split) for split in ("train", "val")],
        "output_dir": str(tmp_path),
        "options": {
            "device": "cpu",
            "num_workers": 0,
            "patch_size": 64,
            "mpp": 8,
            "epochs": 2,
            "batch_size": 2,
            "ignore_unlabelled": True,
            "sampling": "balanced",
            "samples_per_epoch": 6,
            "max_patches_per_class_slide": 1,  # No cap in balanced mode.
            "augmentation": "light",
            "jitter": 4,
            "optimizer": "adamw",
            "weight_decay": 1e-4,
            "learning_rate": 1e-3,
            "scheduler": "cosine",
            "monitor": "dice",
            "inference_margin": 8,
            "log_every_n_steps": 1,
        },
    }
    listener = Mock()
    result = training.run_training(request, listener=listener)
    listener.onStatus.assert_any_call("train step 3/3")
    listener.onStatus.assert_any_call("val step 2/2")
    config = json.loads((tmp_path / "training_config.json").read_text())
    history = json.loads((tmp_path / "history.json").read_text(encoding="utf-8"))
    assert config["grid_patches"] == 8
    assert config["options"]["min_fraction"] == 0.05
    assert result["train_samples"] == result["val_samples"] == 4
    assert config["preview"]["draws"] == 6
    assert config["preview"]["train_counts"] == {"Stroma": 2, "Tumor": 2}
    assert len(history) == 2
    assert history[1]["lr"] == pytest.approx(5e-4)
    assert "val_dice_0" in history[0]
    best = max(history, key=lambda row: row["val_dice"])
    assert config["best_metric"] == result["best_metric"] == "val_dice"
    assert config["best_epoch"] == result["best_epoch"] == best["epoch"]
    assert config["best_value"] == result["best_value"] == best["val_dice"]
    model, io = load_trained_model(result["artifact"], model=CompactUNet)
    assert model.class_dict == {0: "Tumor", 1: "Stroma"}
    assert model.inference_margin == 8
    assert io.patch_input_shape == [64, 64]
    assert io.patch_output_shape == io.stride_shape == [48, 48]
    assert io.ignore_index is None


def test_balanced_sampling_uses_shared_grid_and_picklable_transforms(tmp_path, tiny_slide):
    slides = training._parse_slides([dict(tiny_slide, split=s) for s in ("val", "train")])
    stores = training._build_stores(slides, tmp_path, None)
    options = training._resolve_options(
        {
            "sampling": "balanced",
            "jitter": 4,
            "patch_size": 64,
            "mpp": 8,
            "ignore_unlabelled": True,
        },
        segmentation=True,
    )
    builder = training._target_builder("semantic_segmentation", {"Stroma": 0, "Tumor": 1}, options)
    data = training._training_subsets(
        slides, stores, builder, None, options, Mock(), threading.Event()
    )
    train, val, sampler = data.train, data.val, data.sampler
    assert data.grid_size == 8
    assert list(train.indices) == [4, 5, 6, 7]
    assert list(val.indices) == [0, 1, 2, 3]
    assert sampler.replacement and len(sampler) == 384
    assert val.dataset.pair_transform is None
    assert train.dataset.pair_transform is not None
    # Windows workers pickle the dataset. Java listeners and cancellation
    # events must stay in the main process, even with augmentation enabled.
    with pickle.loads(pickle.dumps(train)).dataset as restored, val.dataset:
        restored.set_epoch(0, 7, training=True)
        assert torch.equal(restored[4]["image"], restored[4]["image"])
        val.dataset.set_epoch(1, 7, training=False)
        sample = val[0]
        assert sample["bounds"].tolist() == [0, 0, 64, 64]
        assert set(sample["target"].unique().tolist()) == {0, 255}


def test_nonfinite_metrics_are_json_null():
    metrics = training._finite_metrics({"dice_1": float("nan"), "loss": float("inf"), "dice": 0.5})
    assert metrics == {"dice_1": None, "loss": None, "dice": 0.5}
    json.dumps(metrics, allow_nan=False)


@pytest.mark.parametrize("sampling", ["capped", "balanced"])
def test_class_zero_is_foreground_when_unlabelled_is_ignored(tmp_path, tiny_slide, sampling):
    slides = training._parse_slides([dict(tiny_slide, split="train")])
    stores = training._build_stores(slides, tmp_path, None)
    options = training._resolve_options(
        {
            "sampling": sampling,
            "patch_size": 64,
            "mpp": 8,
            "ignore_unlabelled": True,
            "max_patches_per_class_slide": 1,
        },
        segmentation=True,
    )
    builder = training._target_builder("semantic_segmentation", {"Stroma": 0, "Tumor": 1}, options)
    data = training._training_subsets(
        slides, stores, builder, None, options, None, None
    )
    train = data.train
    assert data.val is None
    assert (data.sampler is None) == (sampling == "capped")
    assert len(train) == (2 if sampling == "capped" else 4)
    with train.dataset:
        labels = {int(label) for sample in train for label in sample["target"].unique()}
    assert labels == {0, 1, 255}


@pytest.mark.parametrize("sampling", ["capped", "balanced"])
def test_segmentation_preview_distinguishes_presence_from_dominance(tmp_path, tiny_slide, sampling):
    path = Path(tiny_slide["geojson_path"])
    data = json.loads(path.read_text())
    data["features"][0]["geometry"] = mapping(box(0, 0, 128, 128))
    data["features"][1]["geometry"] = mapping(box(10, 10, 24, 24))
    path.write_text(json.dumps(data))
    slides = training._parse_slides([dict(tiny_slide, split="train")])
    stores = training._build_stores(slides, tmp_path, None)
    options = training._resolve_options(
        {"sampling": sampling, "patch_size": 64, "mpp": 8}, segmentation=True
    )
    classes = {"Stroma": 1, "Tumor": 2}
    builder = training._target_builder("semantic_segmentation", classes, options)
    sampled = training._training_subsets(slides, stores, builder, None, options, None, None)
    preview = sampled.preview(classes, segmentation=True)
    assert preview["train_samples"] == 4
    if sampling == "capped":
        assert preview["count_kind"] == "contains"
        assert preview["train_counts"] == {"Stroma": 4, "Tumor": 1}
        assert preview["warnings"] == []
    else:
        assert preview["count_kind"] == "dominant"
        assert preview["train_counts"] == {"Stroma": 4, "Tumor": 0}
        assert len(preview["warnings"]) == 1
        assert "dominated by Tumor" in preview["warnings"][0]


def test_balanced_classification_requires_dominant_coverage(tmp_path, tiny_slide):
    slides = training._parse_slides([dict(tiny_slide, split="train")])
    stores = training._build_stores(slides, tmp_path, None)
    options = training._resolve_options(
        {
            "sampling": "balanced",
            "patch_size": 64,
            "mpp": 8,
            "min_fraction": 1.0,
        },
        segmentation=False,
    )
    builder = training._target_builder("patch_classification", {"Stroma": 0, "Tumor": 1}, options)
    with pytest.raises(ValueError, match="No training patches"):
        training._training_subsets(slides, stores, builder, None, options, None, None)


@pytest.mark.parametrize(
    "invalid",
    [
        {"jitter": -1},
        {"sampling": "unsupported"},
        {"num_workers": -1},
        {"device": "mps"},
        {"sampling": "balanced", "samples_per_epoch": 0},
        {"min_fraction": 5},
        {"monitor": "dice"},
        {"ignore_unlabelled": True},
    ],
)
def test_invalid_classification_options(invalid):
    with pytest.raises(ValueError):
        training._resolve_options(invalid, segmentation=False)
