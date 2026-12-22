"""Checks for the real-camera data boundary and validation discipline."""
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from control.camera.aurora930 import Aurora930, Calibration, FrameInfo, RGBDFrame, SDK, decode_rgb
from control.camera.diagnostics import alignment_review, frame_summary, save_capture, unit_check


@pytest.mark.parametrize("direct_file", [True, False])
def test_live_viewer_entrypoints_resolve_project_without_pythonpath(tmp_path, direct_file):
    root = Path(__file__).resolve().parents[1]
    arguments = [str(root / "scripts/live_aurora930.py")] if direct_file else ["-m", "scripts.live_aurora930"]
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    result = subprocess.run([sys.executable, *arguments, "--help"],
                            cwd=tmp_path if direct_file else root, env=environment,
                            text=True, capture_output=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert "--max-frames" in result.stdout
    assert "--headless" in result.stdout


def frame():
    raw = np.full((100, 120), 500, np.uint16)
    raw[:, :10] = 0
    rgb = np.zeros((100, 120, 3), np.uint8)
    k = dict(fx=100, fy=100, cx=60, cy=50, width=120, height=100)
    return RGBDFrame(rgb, raw, raw.astype(np.float32) * 0.001, k,
                     {"rgb_index": 1, "depth_index": 1, "equal_nonzero_sensor_timestamps": True}, 123)


def test_physical_unit_check_requires_reference_and_enough_valid_depth():
    raw = np.full((100, 120), 500, np.uint16)
    assert unit_check(raw)["physical_check"] == "pending"
    checked = unit_check(raw, 0.5)
    assert checked["physical_check"] == "consistent_with_documented_mm"
    assert checked["candidate_errors_m"]["meters"] == 499.5
    assert unit_check(raw, 0.9)["physical_check"] == "failed_or_ambiguous"
    raw[:] = 0
    assert unit_check(raw, 0.5)["physical_check"] == "insufficient_valid_depth_in_target_roi"


def test_float_meter_reading_cannot_be_mislabeled_mm():
    raw = np.full((100, 120), 0.5, np.float32)
    assert unit_check(raw, 0.5)["physical_check"] == "failed_or_ambiguous"


def test_saved_snapshot_preserves_raw_depth_holes_and_pending_alignment(tmp_path):
    sample = frame()
    calibration = {"sdk_alignment_enabled": True}
    report = save_capture(tmp_path / "sample", sample, calibration, reference_distance_m=0.5)
    assert np.array_equal(np.load(tmp_path / "sample/depth_raw.npy"), sample.depth_raw)
    assert np.load(tmp_path / "sample/depth_raw.npy").dtype == np.uint16
    assert np.all(np.load(tmp_path / "sample/depth_m.npy")[:, :10] == 0)
    assert report["ready_for_localization"] is False
    assert report["optical_z_physically_verified"] is False
    assert report["alignment_review"]["physical_alignment_verified"] is False
    assert report["summary"]["unit_check"]["physical_check"] == "consistent_with_documented_mm"
    with pytest.raises(FileExistsError):
        save_capture(tmp_path / "sample", sample, calibration)


def test_bridge_abi_matches_python_structures_without_opening_camera():
    ct.CDLL(str(SDK / "libdeptrum_stream_aurora900.so.1.1.19"))
    lib = ct.CDLL(str(SDK / "libdeptrum_bridge_v2.so"))
    assert lib.aurora_frame_info_size() == ct.sizeof(FrameInfo)
    assert lib.aurora_calibration_size() == ct.sizeof(Calibration)


def test_matching_frame_method_rejects_sensor_timestamp_mismatch():
    class Native:
        def aurora_read(self, handle, rgb, rgb_count, depth, depth_count, output, timeout):
            info = ct.cast(output, ct.POINTER(FrameInfo)).contents
            info.rgb_timestamp, info.depth_timestamp = 100, 200
            info.rgb_index = info.depth_index = 1
            info.rgb_width = info.depth_width = 2
            info.rgb_height = info.depth_height = 2
            info.rgb_bytes = 12
            info.rgb_format = 5
            return 0

    camera = Aurora930()
    camera.handle = 1
    camera.lib = Native()
    camera.calibration = {"rgb_intrinsics": dict(width=2, height=2)}
    with pytest.raises(RuntimeError, match="do not match"):
        camera.capture_rgbd()


def test_live_headless_stream_saves_final_snapshot_and_stops(tmp_path, monkeypatch):
    from scripts import live_aurora930

    class Camera:
        calibration = {"sdk_alignment_enabled": True}
        def __init__(self, **_): pass
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def refresh_calibration(self): return self.calibration
        def capture_rgbd(self): return frame()

    monkeypatch.setattr(live_aurora930, "Aurora930", Camera)
    monkeypatch.setattr(live_aurora930, "_check_usb_access", lambda: None)
    output = tmp_path / "live"
    live_aurora930.run_live(output, headless=True, max_frames=3)
    assert json.loads((output / "session.json").read_text())["paired_frame_count"] == 3
    assert (output / "final/depth_raw.npy").exists()


def test_color_decoder_handles_documented_bgr_and_nv21():
    import cv2
    info = FrameInfo()
    info.rgb_width, info.rgb_height, info.rgb_bytes, info.rgb_format = 2, 2, 12, 5
    raw = np.tile([10, 20, 30], 4).astype(np.uint8)
    assert decode_rgb(raw, info)[0, 0].tolist() == [30, 20, 10]
    info.rgb_format, info.rgb_bytes = 8, 6
    nv21 = np.array([80, 80, 80, 80, 160, 100], np.uint8)
    assert np.array_equal(decode_rgb(nv21, info), cv2.cvtColor(nv21.reshape(3, 2), cv2.COLOR_YUV2RGB_NV21))


def test_clutter_edge_metric_never_certifies_physical_alignment():
    sample = frame()
    sample.rgb[:, 60:] = 255
    sample.depth_m[:, 60:] = 0.8
    report, overlay = alignment_review(sample, roi=(10, 0, 120, 100))
    assert report["depth_edge_count"] > 0
    assert report["physical_alignment_verified"] is False
    assert overlay.shape == sample.rgb.shape
    summary = frame_summary(sample)
    assert summary["nonzero_samples"]
    assert summary["raw_dtype"] == "uint16"
