"""Exercise TIAToolbox export and WSI inference on CPU without downloads."""

import json
from concurrent.futures import CancelledError
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("tiatoolbox", reason="requires the extension's full Python runtime")

import tifffile
import torch
from PIL import Image
from shapely.geometry import MultiPolygon, Polygon, box, mapping, shape
from tiatoolbox import rcParam
from tiatoolbox.models.architecture.efficientunet_tissue_mask_model import (
    EfficientUNetTissueMaskModel,
)
from tiatoolbox.models.architecture.vanilla import CNNModel
from tiatoolbox.models.dataset.classification import predefined_preproc_func
from tiatoolbox.models.engine.io_config import IOPatchPredictorConfig, IOSegmentorConfig
from tiatoolbox.models.training import ModelExport
from tiatoolbox.models.training.checkpoint import save_model_weights

from qupath_tiatoolbox import runners
from qupath_tiatoolbox.compact_unet import CompactUNet
from qupath_tiatoolbox.semantic import _merged_rows, _write_labels, _write_regions


def test_bundled_models_match_the_runtime_registry():
    catalog = (
        Path(__file__).resolve().parents[2]
        / "src/main/resources/qupath/ext/tiatoolbox/ui/models.json"
    )
    registry = rcParam["pretrained_model_info"]
    for model in json.loads(catalog.read_text(encoding="utf-8")):
        entry = registry[model["name"]]
        assert entry["catalog"]["engine"] == model["engine"], model["name"]
        labels = entry["architecture"]["kwargs"].get("class_dict")
        if labels:
            assert set(labels) == set(range(len(model["classes"]))), model["name"]
        if model["name"] in {"grandqc_tissue_detection", "efficientunet-tissue_mask"}:
            assert model["classes"] == [labels[0], labels[1]]
        if model["name"] == "resnet18-kather100k":
            aliases = {
                "background": "Ignore*",
                "normal": "Normal mucosa",
                "debris": "Necrosis",
                "lymphocytes": "Immune cells",
            }
            assert model["classes"] == [
                aliases.get(labels[i], labels[i].capitalize()) for i in sorted(labels)
            ]


@pytest.mark.parametrize("margin", [0, 32])
def test_compact_unet_crops_predictions_only(margin):
    model = CompactUNet(num_output_channels=3, inference_margin=margin).eval()
    images = torch.randint(256, (1, 256, 256, 3), dtype=torch.uint8)
    with torch.inference_mode():
        logits = model(images.permute(0, 3, 1, 2).float())
        assert logits.shape == (1, 3, 256, 256)
        end = 256 - margin
        crop = logits[..., margin:end, margin:end]
        expected = crop.softmax(dim=1).permute(0, 2, 3, 1)
        actual = model.infer_batch(model, images, device="cpu")
        torch.testing.assert_close(torch.from_numpy(actual), expected)


def test_unknown_external_architecture_is_not_loaded(tmp_path):
    config = tmp_path / "model_config.yaml"
    config.write_text("architecture:\n  class: other_package.CompactUNet\n")
    with pytest.raises(ValueError, match="other_package.CompactUNet"):
        runners._load_training_export(config)


@pytest.mark.parametrize("architecture", ["patch", "semantic", "compact"])
def test_exported_model_produces_labelled_geojson(tmp_path, architecture):
    wsi = tmp_path / "slide.png"
    Image.new("RGB", (128, 128), color="#e6b8b8").save(wsi)
    resolution = {"units": "baseline", "resolution": 1.0}
    io_kwargs = dict(
        input_resolutions=[resolution],
        output_resolutions=[resolution],
        patch_input_shape=[64, 64],
        stride_shape=[64, 64],
    )
    if architecture == "compact":
        kwargs = {"num_output_channels": 2, "inference_margin": 8}
        model = CompactUNet(**kwargs)
        head = model.clf
        io_kwargs["stride_shape"] = [48, 48]
        config = IOSegmentorConfig(
            **io_kwargs,
            patch_output_shape=[48, 48],
            save_resolution=resolution,
            ignore_index=None,
        )
    elif architecture == "semantic":
        kwargs = {"num_classes": 3}
        model = EfficientUNetTissueMaskModel(**kwargs)
        head = model.segmentation_head[0]
        config = IOSegmentorConfig(
            **io_kwargs,
            patch_output_shape=[64, 64],
            save_resolution=resolution,
            ignore_index=0,
        )
    else:
        kwargs = {"backbone": "mobilenet_v3_small"}
        model = CNNModel(**kwargs, num_classes=2)
        model.preproc_func = predefined_preproc_func("kather100k")
        head = model.classifier
        config = IOPatchPredictorConfig(**io_kwargs)

    # The compact model has two foreground classes. Its class 0 must survive
    # the engine's masking and export, even on partial tiles at the boundary.
    foreground_zero = architecture == "compact"
    classes = {0: "First tissue" if foreground_zero else "Background", 1: "Trained tissue"}
    with torch.no_grad():
        head.weight.zero_()
        if architecture == "semantic":
            # Native multiclass argmax selects class 1 even below 50% confidence.
            classes[2] = "Other"
            head.bias[:] = torch.tensor([0.20, 0.45, 0.35]).log()
        else:
            head.bias[:] = torch.tensor([2.0, -2.0] if foreground_zero else [-2.0, 2.0])
    weights = "best_model_weights.pth"
    save_model_weights(model, tmp_path / weights)
    export = ModelExport(
        model_kwargs=kwargs,
        ioconfig=config,
        class_dict=classes,
    )
    path = export.save(tmp_path / "model_config.yaml", model, weights)
    statuses = []
    (tmp_path / "out").mkdir()
    result = runners.run_engine(
        artifact_path=str(tmp_path if architecture == "patch" else path),
        wsi_path=str(wsi),
        save_dir=str(tmp_path / "out"),
        auto_get_mask=False,
        classes=["Ignore", "Overridden"],
        on_status=statuses.append,
    )
    (geojson,) = result["geojson"]
    features = json.loads(Path(geojson).read_text(encoding="utf-8"))["features"]
    assert len(features) == (4 if architecture == "patch" else 1)
    if architecture != "patch":
        assert result["geometry"] == {"kept": 1, "repaired": 0, "dropped": 0}
        assert any("exporting" in message for message in statuses)
    assert {f["properties"]["classification"]["name"] for f in features} == {
        "First tissue" if foreground_zero else "Trained tissue"
    }
    if architecture != "patch":
        dest = tmp_path / "selected"
        statuses.clear()
        result = runners.run_engine(
            artifact_path=str(path), wsi_path=str(wsi), save_dir=str(dest), auto_get_mask=False,
            native_export=True, selection=box(76, 76, 90, 90).wkt, on_status=statuses.append,
        )
        size = 48 if foreground_zero else 64
        raster = result["raster"]
        label = 0 if foreground_zero else 1
        assert raster["classes"] == {label: classes[label]}
        assert (raster["x"], raster["y"], raster["width"], raster["height"]) == (size,) * 4
        assert (dest / "labels.bin").read_bytes() == bytes([label]) * (size * size)
        assert any("batch 1 of 1" in message for message in statuses)


def test_selection_checks_output_tiles_not_context_or_boundary_touch():
    outputs = np.array([[x, 0, x + 4, 4] for x in (0, 4, 8, 12)])
    inputs = outputs + [-1, -1, 1, 1]
    dataset = SimpleNamespace(inputs=inputs, outputs=outputs)
    runners._select_tiles(dataset, (2, 3), box(8, 0, 32, 12).difference(box(16, 0, 24, 12)))
    np.testing.assert_array_equal(dataset.inputs, inputs[[1, 3]])
    np.testing.assert_array_equal(dataset.outputs, outputs[[1, 3]])
    with pytest.raises(ValueError, match="No prediction tiles"):
        runners._select_tiles(dataset, (2, 3), box(32, 0, 40, 12))


def test_rolling_average_matches_full_map_with_gaps_and_clipped_edges(tmp_path):
    sums = np.zeros((14, 9, 2), dtype=np.float32)
    counts = np.zeros((14, 9, 1), dtype=np.uint32)
    predictions = []
    rng = np.random.default_rng(7)
    for x, y in [(0, 0), (2, 0), (6, 0), (0, 2), (3, 2), (6, 11)]:
        tile = rng.random((4, 4, 2), dtype=np.float32)
        predictions.append(((x + 3, y + 7, x + 7, y + 11), tile))
        view = sums[y:y + 4, x:x + 4]
        view += tile[:view.shape[0], :view.shape[1]]
        counts[y:y + 4, x:x + 4] += 1
    expected = sums / np.maximum(counts, 1).astype(np.float32)
    blocks = list(_merged_rows(predictions, 3, 7, 9, 14))
    np.testing.assert_array_equal(np.concatenate(blocks), expected)
    path = tmp_path / "map"

    def postproc(values):
        return np.argmax(values, axis=-1) * 400

    meta = _write_labels(path, iter(blocks), postproc, {0: "Ignore", 400: "Test"}, 0,
                         (2, 3), (3, 7), lambda _: None)
    assert meta["classes"] == {400: "Test"} and meta["bytes"] == 2
    labels = np.where(counts[..., 0], postproc(expected), 65535)
    np.testing.assert_array_equal(np.fromfile(path, dtype=">u2").reshape(14, 9), labels)


def test_cancellation_between_batches(monkeypatch):
    class Loader(list):
        dataset = None

    def report(message):
        if "batch 2" in message:
            raise CancelledError

    monkeypatch.setattr(runners.time, "monotonic", iter([1, 2]).__next__)
    batches = iter(runners._InferenceBatches(Loader([1, 2, 3]), report))
    assert next(batches) == 1
    with pytest.raises(CancelledError):
        next(batches)


def test_export_counts_repairs_and_drops_per_feature(tmp_path):
    large = box(0, 0, 10, 10)
    sliver = box(13, 0, 14, 1)
    bowtie = Polygon([(0, 0), (10, 10), (10, 0), (0, 10)])
    features = [
        {"geometry": mapping(geom), "id": idx, "name": "Tümör: Positive"}
        for idx, geom in enumerate([large, sliver, bowtie, MultiPolygon([large, sliver])])
    ]
    path = tmp_path / "regions.json"
    counts = _write_regions(path, features, lambda _: None)
    saved = json.loads(path.read_text(encoding="utf-8"))["features"]
    assert counts == {"kept": 3, "repaired": 2, "dropped": 1}
    assert [f["id"] for f in saved] == [0, 2, 3]
    assert all(f["name"] == "Tümör: Positive" and shape(f["geometry"]).is_valid for f in saved)
    assert shape(saved[2]["geometry"]).equals(large)


@pytest.mark.parametrize("mask,ignore_index", [(True, None), (False, 0)])
def test_masked_foreground_zero_and_ignored_background(tmp_path, mask, ignore_index):
    # A textured tissue-like rectangle on the left side of a calibrated slide.
    slide = tmp_path / "slide.tiff"
    pixels = np.full((256, 256, 3), 255, dtype=np.uint8)
    pixels[32:216, 8:80] = np.random.default_rng(15).integers(43, 184, (184, 72, 3), np.uint8)
    tifffile.imwrite(
        slide, pixels, tile=(64, 64), photometric="rgb", metadata=None,
        resolution=(1250, 1250), resolutionunit="CENTIMETER",
    )
    resolution = {"units": "mpp", "resolution": 8.0}
    config = IOSegmentorConfig(
        input_resolutions=[resolution], output_resolutions=[resolution],
        patch_input_shape=[64, 64], patch_output_shape=[64, 64], stride_shape=[64, 64],
        save_resolution=resolution, ignore_index=ignore_index,
    )
    kwargs = {"num_output_channels": 2}
    model = CompactUNet(**kwargs)
    with torch.no_grad():
        model.clf.weight.zero_()
        model.clf.bias[:] = torch.tensor([2.0, -2.0])
    weights = "model.pth"
    save_model_weights(model, tmp_path / weights)
    export = ModelExport(model_kwargs=kwargs, ioconfig=config, class_dict={0: "Zero", 1: "One"})
    export.save(tmp_path / "model_config.yaml", model, weights)
    result = runners.run_engine(
        artifact_path=str(tmp_path), wsi_path=str(slide),
        save_dir=str(tmp_path / "out"), auto_get_mask=mask,
    )
    features = json.loads(Path(result["geojson"][0]).read_bytes())["features"]
    assert result["geometry"] == {"kept": len(features), "repaired": 0, "dropped": 0}
    if ignore_index == 0:
        assert features == []
    else:
        (region,) = features
        assert region["name"] == "Zero"
        # Without the mask exclusion, unanalysed pixels would also map to 0.
        assert shape(region["geometry"]).bounds[2] < 200


@pytest.mark.parametrize("num_dropped", [0, 2])
def test_empty_export_is_a_valid_collection_with_counts(tmp_path, num_dropped):
    path = tmp_path / "empty.json"
    features = [{"geometry": mapping(box(0, 0, 1, 1))}] * num_dropped
    assert _write_regions(path, features, lambda _: None) == {
        "kept": 0, "repaired": 0, "dropped": num_dropped
    }
    assert json.loads(path.read_bytes()) == {"type": "FeatureCollection", "features": []}


def test_cancellation_partway_through_export_leaves_no_partial_file(tmp_path):
    def cancel(message):
        if "500 of 501" in message:
            raise CancelledError()

    features = [{"geometry": mapping(box(0, 0, 5, 5))}] * 501
    with pytest.raises(CancelledError):
        _write_regions(tmp_path / "cancelled.json", features, cancel)
    assert not list(tmp_path.iterdir())
