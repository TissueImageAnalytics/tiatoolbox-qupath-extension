"""Unit tests for the pure logic in ``qupath_tiatoolbox.bridge``.

Covers the error-payload shape, request validation, and the listener
dispatch helper, including inference requests for a saved model.
"""

import json
import threading

import pytest

from qupath_tiatoolbox import bridge
from qupath_tiatoolbox.bridge import TIATask


class TestErr:
    def test_error_payload_without_trace(self):
        payload = json.loads(bridge._err("boom"))
        assert payload == {"status": "error", "message": "boom"}

    def test_error_payload_with_trace(self):
        payload = json.loads(bridge._err("boom", trace="stack"))
        assert payload["status"] == "error"
        assert payload["trace"] == "stack"


class TestTaskState:
    def test_ping(self):
        task = TIATask(threading.Event())
        assert task.ping() == "pong"

    def test_shutdown_sets_event(self):
        event = threading.Event()
        TIATask(event).shutdown()
        assert event.is_set()

    def test_cancel_training_sets_flag(self):
        task = TIATask(threading.Event())
        task.cancelTraining()
        assert task._training_cancel.is_set()

    def test_stop_arriving_before_training_dispatch(self):
        class Cancelled:
            def isCancelled(self):
                return True

        task = TIATask(threading.Event())
        task.cancelTraining()
        result = json.loads(task.runTraining("{}", Cancelled()))
        assert result["status"] == "error"
        assert "TrainingCancelled" in result["message"]
        assert not task._training_cancel.is_set()

    def test_back_to_setup_is_not_logged_as_failure(self, monkeypatch, caplog):
        from qupath_tiatoolbox import training

        def decline(*args, **kwargs):
            raise training.TrainingCancelled("Back to setup")

        monkeypatch.setattr(training, "run_training", decline)
        task = TIATask(threading.Event())
        result = json.loads(task.runTraining("{}", None))
        assert result["message"] == "TrainingCancelled: Back to setup"
        assert "Training failed" not in caplog.text


class TestRunInferenceValidation:
    def test_export_progress_and_cancellation(self, monkeypatch, caplog):
        messages = []

        class Listener:
            def onStatus(self, message):
                messages.append(message)

            def isCancelled(self):
                return "Checking regions" in messages

        def run_export(*, on_status, **kwargs):
            on_status("Checking regions")
            on_status("Writing regions")
            pytest.fail("Cancelled run continued to save")

        monkeypatch.setattr(bridge.runners, "run_engine", run_export)
        request = {"wsi_path": "slide.tiff", "save_dir": "results", "artifact_path": "model"}
        task = TIATask(threading.Event())
        result = json.loads(task.runInference(json.dumps(request), Listener()))
        assert result["status"] == "error"
        assert "Inference cancelled" in result["message"]
        assert messages[-1] == "Checking regions"
        assert "Inference failed" not in caplog.text

    @pytest.mark.parametrize(("options", "workers"), [({}, -1), ({"num_workers": 0}, 0)])
    def test_training_export_needs_no_model_or_engine(self, monkeypatch, options, workers):
        task = TIATask(threading.Event())
        request = {
            "wsi_path": "slide.svs",
            "save_dir": "results",
            "artifact_path": "run/model_config.yaml",
            **options,
        }

        def run_export(**kwargs):
            assert kwargs["artifact_path"] == request["artifact_path"]
            assert kwargs["num_workers"] == workers
            return {"geojson": ["results/slide.json"]}

        monkeypatch.setattr(bridge.runners, "run_engine", run_export)
        payload = json.loads(task.runInference(json.dumps(request), listener=None))
        assert payload == {"status": "ok", "geojson": ["results/slide.json"]}

    def test_invalid_json_returns_error(self):
        task = TIATask(threading.Event())
        payload = json.loads(task.runInference("{not json", listener=None))
        assert payload["status"] == "error"
        assert "invalid request JSON" in payload["message"]

    def test_missing_required_field_returns_error(self):
        task = TIATask(threading.Event())
        payload = json.loads(task.runInference('{"engine": "patch_predictor"}', listener=None))
        assert payload["status"] == "error"
        assert "missing required field" in payload["message"]


class TestSafeCall:
    def test_none_listener_is_noop(self):
        bridge._safe_call(None, "onStatus", "hi")  # must not raise

    def test_dispatches_to_listener(self):
        class Recorder:
            def __init__(self):
                self.calls = []

            def onStatus(self, message):
                self.calls.append(message)

        rec = Recorder()
        bridge._safe_call(rec, "onStatus", "hi")
        assert rec.calls == ["hi"]

    def test_swallows_listener_errors(self):
        class Boom:
            def onStatus(self, message):
                raise RuntimeError("listener down")

        bridge._safe_call(Boom(), "onStatus", "hi")  # must not raise

    def test_missing_method_is_swallowed(self):
        bridge._safe_call(object(), "onStatus", "hi")  # must not raise
