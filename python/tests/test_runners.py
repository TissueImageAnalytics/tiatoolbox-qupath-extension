"""Unit tests for the pure logic in ``qupath_tiatoolbox.runners``.

These cover validation, coordinate math, path collection and GeoJSON class
remapping. None of them import torch/tiatoolbox or download a model.
"""

import json
import logging

import numpy as np
import pytest

from qupath_tiatoolbox import runners


class TestClassIndex:
    @pytest.mark.parametrize(
        "value, expected",
        [
            (3, 3),
            (-1, -1),
            (3.0, 3),
            (3.5, None),
            (True, None),
            ("5", 5),
            (" 7 ", 7),
            ("x", None),
            ("", None),
            (None, None),
        ],
    )
    def test_parses_only_whole_numbers(self, value, expected):
        assert runners._class_index(value) == expected


class TestParseVisibleBounds:
    def test_valid_dict_returns_floats(self):
        bounds = {"x": 1, "y": 2, "width": 3, "height": 4}
        assert runners._parse_visible_bounds(bounds) == (1.0, 2.0, 3.0, 4.0)

    @pytest.mark.parametrize(
        "value",
        [
            None,
            [1, 2, 3, 4],
            {"x": 0, "y": 0, "width": 5},  # missing height
            {"x": 0, "y": 0, "width": 0, "height": 5},  # non-positive width
            {"x": 0, "y": 0, "width": 5, "height": 0},  # non-positive height
            {"x": "a", "y": 0, "width": 5, "height": 5},  # non-numeric
        ],
    )
    def test_invalid_returns_none(self, value):
        assert runners._parse_visible_bounds(value) is None


class TestScaleBound:
    def test_floor_and_ceil_round_as_named(self):
        assert runners._scale_bound_floor(55, 100, 10) == 5
        assert runners._scale_bound_ceil(55, 100, 10) == 6

    def test_clamped_to_target_range(self):
        assert runners._scale_bound_floor(200, 100, 10) == 10
        assert runners._scale_bound_ceil(-5, 100, 10) == 0


class TestFlattenPaths:
    def test_walks_nested_structures(self):
        from pathlib import Path

        value = {"a": "x.json", "b": ["y.geojson", ("z",)]}
        result = {p.name for p in runners._flatten_paths(value)}
        assert result == {"x.json", "y.geojson", "z"}
        assert all(isinstance(p, Path) for p in runners._flatten_paths(value))

    def test_none_yields_nothing(self):
        assert list(runners._flatten_paths(None)) == []


class TestCollectGeojsonPaths:
    def test_returns_existing_paths_from_result(self, tmp_path):
        out_dir = tmp_path / "run"
        out_dir.mkdir()
        geojson = out_dir / "0.json"
        geojson.write_text("{}")

        found = runners._collect_geojson_paths(str(geojson), out_dir)

        assert found == [geojson]

    def test_fallback_cannot_import_predictions_from_another_run(self, tmp_path):
        out_dir = tmp_path / "run"
        out_dir.mkdir()
        sibling = tmp_path / "run_2026-01-01"
        sibling.mkdir()
        geojson = sibling / "0.geojson"
        geojson.write_text("{}")

        found = runners._collect_geojson_paths(None, out_dir)

        assert found == []


class TestPrepareGeojson:
    def test_cancel_during_conversion_keeps_original_file(self, tmp_path):
        path = tmp_path / "slide.json"
        original = json.dumps({"type": "FeatureCollection", "features": [{}] * 10001})
        path.write_text(original)

        def stop_after_first_batch(message):
            if "10,000" in message:
                raise InterruptedError

        with pytest.raises(InterruptedError):
            runners._prepare_geojson(path, None, "detection", stop_after_first_batch)
        assert path.read_text() == original
        assert list(tmp_path.iterdir()) == [path]

    def test_numeric_names_become_labels(self, tmp_path):
        path = tmp_path / "out.geojson"
        path.write_text(
            json.dumps(
                {
                    "type": "FeatureCollection",
                    "features": [
                        {"properties": {"classification": {"name": "0"}}},
                        {"properties": {"classification": {"name": "2"}}},
                        {"properties": {"classification": {"name": "tissue"}, "class_value": 1}},
                        {"properties": {"classification": {"name": "99"}}},  # out of range
                    ],
                }
            )
        )
        classes = ["Tumor", "Stroma", "Immune cells"]

        runners._prepare_geojson(path, classes, None, lambda _: None)

        features = json.loads(path.read_text())["features"]
        assert features[0]["properties"]["classification"]["name"] == "Tumor"
        assert features[1]["properties"]["classification"]["name"] == "Immune cells"
        assert features[2]["properties"]["classification"]["name"] == "Stroma"
        assert features[3]["properties"]["classification"]["name"] == "99"  # unchanged


class TestLoad:
    def test_unknown_engine_raises(self):
        with pytest.raises(ValueError, match="Unknown engine"):
            runners._load("not_an_engine")


class TestRunEngine:
    def test_geometry_warnings_are_summarised_even_on_failure(self, tmp_path, monkeypatch, caplog):
        class Failed:
            def __init__(self, **kwargs):
                pass

            def run(self, **kwargs):
                for _ in range(3):
                    logging.getLogger().warning("Invalid geometry found, fix using buffer().")
                logging.getLogger().warning("Read failure")
                raise RuntimeError("stopped")

        monkeypatch.setattr(runners, "_load", lambda _: Failed)
        slide = tmp_path / "test.svs"
        slide.touch()
        filters = list(logging.getLogger().filters)
        with pytest.raises(RuntimeError, match="stopped"):
            runners.run_engine(wsi_path=str(slide), save_dir=str(tmp_path / "out"))
        assert "attempted to repair 3 invalid geometries in test.svs" in caplog.text
        assert "Read failure" in caplog.text
        assert logging.getLogger().filters == filters

    @pytest.mark.parametrize("mask", [True, False])
    def test_mask_hint_only_for_automatic_filtering(self, tmp_path, monkeypatch, mask):
        class NoPatches:
            def __init__(self, **kwargs):
                pass

            def run(self, **kwargs):
                raise ValueError("No patch coordinates remain after filtering.")

        monkeypatch.setattr(runners, "_load", lambda _: NoPatches)
        slide = tmp_path / "blank.svs"
        slide.touch()
        match = "masking turned off" if mask else "No patch coordinates remain"
        with pytest.raises(ValueError, match=match):
            runners.run_engine(
                wsi_path=str(slide), save_dir=str(tmp_path / "out"), auto_get_mask=mask
            )

    def test_never_overwrites_an_existing_run(self, tmp_path):
        slide = tmp_path / "slide.svs"
        slide.touch()
        output = tmp_path / "out"
        output.mkdir()
        previous = output / "slide.json"
        previous.write_text("previous predictions")
        with pytest.raises(ValueError, match="empty output directory"):
            runners.run_engine(wsi_path=str(slide), save_dir=str(output))
        assert previous.read_text() == "previous predictions"

    @pytest.mark.parametrize(
        "engine, tasks, geometry, original_type",
        [
            ("nucleus_detector", set(), {"type": "Point", "coordinates": [4, 7]}, "detection"),
            (
                "multi_task_segmentor",
                {"nuclei_segmentation"},
                {"type": "Polygon", "coordinates": [[[0, 0], [8, 0], [8, 8], [0, 0]]]},
                "annotation",
            ),
        ],
    )
    def test_single_task_nuclei_are_detections_without_label_overrides(
        self, tmp_path, monkeypatch, engine, tasks, geometry, original_type
    ):
        slide = tmp_path / "slide.svs"
        slide.touch()
        output = tmp_path / "out" / "slide.json"
        props = {"classification": {"name": "Tumor", "color": [255, 0, 0]}, "probability": 0.8}

        class Engine:
            def __init__(self, **kwargs):
                self.tasks = tasks

            def run(self, **kwargs):
                output.parent.mkdir()
                feature = {
                    "type": "Feature",
                    "objectType": original_type,
                    "geometry": geometry,
                    "properties": props,
                }
                output.write_text(json.dumps({"type": "FeatureCollection", "features": [feature]}))
                return {slide: [output]}

        monkeypatch.setattr(runners, "_load", lambda _: Engine)
        runners.run_engine(engine=engine, wsi_path=str(slide), save_dir=str(output.parent))
        feature = json.loads(output.read_text())["features"][0]
        assert feature["properties"] == {**props, "objectType": "detection"}
        assert "objectType" not in feature
        assert feature["geometry"] == geometry

    def test_nucleus_labels_and_object_types_leave_epithelial_layers_intact(self, tmp_path, monkeypatch):
        from types import SimpleNamespace

        wsi = tmp_path / "slide.svs"
        wsi.touch()
        output = tmp_path / "out" / "slide_layer_segmentation.json"
        nuclei = output.with_name("slide_nuclei_segmentation.json")
        layers = {1: "Other Tissue", 2: "Basal Epithelium"}

        class Segmentor:
            def __init__(self, **kwargs):
                self.model = SimpleNamespace(class_dict={
                    "nuclei_segmentation": {1: "Other", 2: "Epithelial"},
                    "layer_segmentation": layers,
                })
                self.tasks = set(self.model.class_dict)

            def run(self, *, class_dict, **kwargs):
                output.parent.mkdir()
                assert class_dict["nuclei_segmentation"][2] == "Epithelial nucleus"
                assert class_dict["layer_segmentation"] == layers
                feature = {
                    "properties": {
                        "classification": {"name": layers[2]},
                        "class_value": 2,
                    }
                }
                output.write_text(json.dumps({"features": [feature]}))
                feature["properties"]["classification"]["name"] = class_dict["nuclei_segmentation"][2]
                nuclei.write_text(json.dumps({"features": [feature]}))
                return {wsi: [output, nuclei]}

        monkeypatch.setattr(runners, "_load", lambda engine: Segmentor)
        runners.run_engine(
            engine="multi_task_segmentor",
            model="hovernetplus-oed",
            wsi_path=str(wsi),
            save_dir=str(output.parent),
            classes=["Background", "Other", "Epithelial nucleus"],
        )
        feature = json.loads(output.read_text())["features"][0]
        assert feature["properties"]["classification"]["name"] == "Basal Epithelium"
        assert feature["properties"]["objectType"] == "annotation"
        nucleus = json.loads(nuclei.read_text())["features"][0]
        assert nucleus["properties"]["objectType"] == "detection"
        assert nucleus["properties"]["classification"]["name"] == "Epithelial nucleus"

    @pytest.mark.parametrize("trained", [False, True])
    def test_export_uses_saved_model_config_and_labels(self, tmp_path, monkeypatch, trained):
        wsi = tmp_path / "slide.svs"
        wsi.touch()
        output = tmp_path / "out" / "slide.json"
        export = tmp_path / "model_config.yaml"
        saved_model, config = object(), object()

        def load_export(path):
            assert path == export
            return "patch_predictor", saved_model, config

        class Predictor:
            def __init__(self, *, model, **kwargs):
                assert model == (saved_model if trained else "pretrained")

            def run(self, **kwargs):
                assert not kwargs["overwrite"]
                output.parent.mkdir()
                assert kwargs.get("ioconfig") is (config if trained else None)
                assert kwargs["output_type"] == "qupath"
                assert kwargs["patch_mode"] is False
                assert kwargs["auto_get_mask"] is False
                feature = {
                    "class_value": 0,
                    "properties": {"classification": {"name": "Saved"}},
                }
                output.write_text(json.dumps({"features": [feature]}))
                return {wsi: output}

        def load_engine(engine):
            assert engine == "patch_predictor"
            return Predictor

        monkeypatch.setattr(runners, "_load", load_engine)
        monkeypatch.setattr(runners, "_load_training_export", load_export)
        result = runners.run_engine(
            engine="" if trained else "patch_predictor",
            model="pretrained",
            artifact_path=str(export) if trained else None,
            wsi_path=str(wsi),
            save_dir=str(output.parent),
            classes=["Override"],
            auto_get_mask=False,
        )
        assert result == {"geojson": [str(output)]}
        feature = json.loads(output.read_text())["features"][0]
        expected = "Saved" if trained else "Override"
        assert feature["properties"]["classification"]["name"] == expected
        assert "objectType" not in feature["properties"]


class TestNumpyHelpers:
    def test_masked_pixels_remain_distinct_from_foreground_zero(self):
        probabilities = np.array([[[0.9, 0.1], [0.0, 0.0], [0.2, 0.8]]])
        result = runners._exclude_masked_pixels(
            probabilities, postproc=lambda x: x.argmax(axis=-1), masked_id=2
        )
        np.testing.assert_array_equal(result, [[0, 2, 1]])


class TestAutoWorkers:
    @pytest.mark.parametrize(
        "start, pixels, cpus, expected",
        [
            ("spawn", 50_000 * 50_000, 16, 4),  # a whole slide
            ("spawn", 5_000 * 5_000, 16, 0),  # a crop: starting workers costs more
            ("spawn", 50_000 * 50_000, 2, 1),
            ("fork", 15_000 * 15_000, 16, 4),  # forked workers start at once
            ("fork", 5_000 * 5_000, 16, 0),
        ],
    )
    def test_workers_only_where_they_pay_off(self, monkeypatch, start, pixels, cpus, expected):
        import multiprocessing

        monkeypatch.setattr(multiprocessing, "get_start_method", lambda allow_none=False: start)
        monkeypatch.setattr(runners.os, "cpu_count", lambda: cpus)
        assert runners._auto_workers(pixels) == expected
