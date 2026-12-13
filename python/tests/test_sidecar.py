"""Device choice and sidecar process settings."""

import logging

import pytest

torch = pytest.importorskip("torch")

from qupath_tiatoolbox import __main__ as sidecar  # noqa: E402
from qupath_tiatoolbox import devices  # noqa: E402
from qupath_tiatoolbox import log_config  # noqa: E402

# torch 2.11 cu128: Turing (7.5) and newer, plus PTX for the newest GPUs.
CU128 = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120", "compute_120"]


def test_gpu_support_follows_cuda_binary_compatibility():
    arches = devices._compiled_arches(CU128 + ["sm_90a", "bogus"])
    assert ("sm", (12, 0)) in arches and ("compute", (12, 0)) in arches
    assert len(arches) == len(CU128)
    assert devices._supports(arches, 8, 9)  # Ada runs sm_86 code
    assert devices._supports(arches, 12, 1)
    assert not devices._supports(arches, 6, 1)  # GTX 10xx
    assert not devices._supports(arches, 7, 0)  # V100
    assert devices._supports([("compute", (7, 0))], 8, 6)  # PTX compiles for newer GPUs


@pytest.fixture
def old_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=0: (6, 1))
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: CU128)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=0: "NVIDIA GeForce GTX 1080")
    monkeypatch.setattr(devices, "mps_available", lambda: False)


def test_auto_uses_the_cpu_for_a_gpu_the_bundled_pytorch_cannot_run(old_gpu, caplog):
    assert devices.resolve_device("auto") == "cpu"
    assert "GTX 1080 (compute capability 6.1) is not supported" in caplog.text
    with pytest.raises(ValueError, match=r"needs compute capability 7\.5 or newer\. Choose auto or cpu"):
        devices.resolve_device("cuda")


def test_explicit_devices_are_checked(monkeypatch):
    monkeypatch.setattr(devices, "cuda_status", lambda index=0: (False, ""))
    monkeypatch.setattr(devices, "mps_available", lambda: False)
    assert devices.resolve_device("cpu") == "cpu"
    assert devices.resolve_device(None) == "cpu"
    with pytest.raises(ValueError, match="only available on Apple Silicon"):
        devices.resolve_device("mps")
    with pytest.raises(ValueError, match="no NVIDIA GPU is available"):
        devices.resolve_device("cuda:0")
    with pytest.raises(ValueError, match="Unknown device"):
        devices.resolve_device("tpu")
    monkeypatch.setattr(devices, "mps_available", lambda: True)
    assert devices.resolve_device("auto") == "mps"
    # TIAToolbox training needs float64, which MPS lacks.
    assert devices.resolve_device("auto", allow_mps=False) == "cpu"
    assert devices.describe("mps") == "the Apple GPU (MPS)"


@pytest.mark.parametrize("supported", [0, 1])
def test_explicit_cuda_checks_the_requested_card(monkeypatch, old_gpu, supported):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: f"Card {index}")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i: (8, 6) if i == supported else (6, 1))
    assert devices.resolve_device(f"cuda:{supported}") == f"cuda:{supported}"
    with pytest.raises(ValueError, match=f"Card {1 - supported}"):
        devices.resolve_device(f"cuda:{1 - supported}")
    with pytest.raises(ValueError, match="not a visible"):
        devices.resolve_device("cuda:2")
    with pytest.raises(ValueError, match="Invalid CUDA"):
        devices.resolve_device("cuda:-1")


def test_sidecar_watches_the_pid_qupath_passes():
    assert sidecar._parse_args(["--parent-pid", "4321"]).parent_pid == 4321
    assert sidecar._parse_args([]).parent_pid == 0


def test_routine_tiatoolbox_advice_stays_out_of_the_qupath_log():
    def record(level, message):
        return logging.LogRecord("root", level, __file__, 1, message, None, None)

    quiet = log_config._HideRoutineMessages()
    root = logging.getLogger()
    level = root.level
    try:
        root.setLevel(logging.INFO)
        assert not quiet.filter(record(logging.WARNING, "Metadata: Objective power inferred from MPP."))
        assert not quiet.filter(record(logging.WARNING, "Rust extension not available; using NumPy."))
        assert quiet.filter(record(logging.WARNING, "Read failed for tile 3"))
        assert quiet.filter(record(logging.ERROR, "Invalid geometry found, fix using buffer()."))
        root.setLevel(logging.DEBUG)
        assert quiet.filter(record(logging.WARNING, "Metadata: Objective power inferred from MPP."))
    finally:
        root.setLevel(level)


def test_qupath_pixel_size_also_supplies_an_objective_power():
    from qupath_tiatoolbox import calibration

    pytest.importorskip("tiatoolbox")
    kwargs = calibration.reader_kwargs((0.5, 0.5))
    assert kwargs == {"mpp": (0.5, 0.5), "power": 20} and type(kwargs["power"]) is float
    assert calibration.reader_kwargs((0.25, 0.26))["power"] == 40


def test_inference_uses_qupath_pixel_size_only_for_files_without_one(tmp_path):
    pytest.importorskip("tiatoolbox")
    import numpy as np
    import tifffile
    from PIL import Image

    from qupath_tiatoolbox import runners

    png = tmp_path / "tile.png"
    Image.new("RGB", (300, 200)).save(png)
    overrides, pixels = runners._inspect_slide(png, [0.5, 0.5], None)
    assert overrides == {"mpp": (0.5, 0.5), "power": 20} and pixels == 300 * 200
    bounds = {"x": 10, "y": 10, "width": 100, "height": 50}
    assert runners._inspect_slide(png, None, bounds) == (None, 100 * 50)

    tiff = tmp_path / "tile.tiff"
    tifffile.imwrite(
        tiff, np.zeros((64, 64, 3), dtype=np.uint8), tile=(32, 32), photometric="rgb",
        metadata=None, resolution=(20000, 20000), resolutionunit="CENTIMETER",
    )
    assert runners._inspect_slide(tiff, [0.25, 0.25], None) == (None, 64 * 64)
    # The engine reports unreadable files itself.
    assert runners._inspect_slide(tmp_path / "missing.png", [0.5, 0.5], None) == (None, 0)
