"""Offline tests for the physical-camera capture boundary."""

import asyncio
import json
from pathlib import Path
import re

import numpy as np
import pytest
from PIL import Image

from deptrum_stream_aurora900.deptrum_camera import CameraIntrinsics, FrameData
from deptrum_stream_aurora900 import deptrum_camera
from scripts import capture_aurora930


class FakeCamera:
    def __init__(self, device_index=0):
        self.intrinsics = CameraIntrinsics(500, 501, 1, 1, 3, 2)
        self.rgb_intrinsics = CameraIntrinsics(600, 601, 1, 1, 3, 2)
        self.closed = False

    async def connect(self):
        return True

    async def get_frame(self):
        color = np.zeros((2, 3, 3), dtype=np.uint8)
        color[0, 0] = [10, 20, 30]  # BGR
        depth = np.full((2, 3), 0.5, dtype=np.float32)
        return FrameData(timestamp=123.0, color=color, depth=depth)

    async def disconnect(self):
        self.closed = True


def test_default_output_is_unique_capture_under_project_camera_folder():
    output = capture_aurora930._default_output()
    assert output.parent == capture_aurora930.CAPTURE_ROOT
    assert re.fullmatch(r"\d{8}T\d{12}Z", output.name)
    assert not output.exists()


def test_capture_saves_real_frame_contract_without_claiming_alignment(tmp_path, monkeypatch):
    camera = FakeCamera()
    monkeypatch.setattr(capture_aurora930, "DeptrumCamera", lambda **kwargs: camera)
    monkeypatch.setattr(capture_aurora930, "_check_usb_access", lambda: None)
    output = tmp_path / "capture"

    asyncio.run(capture_aurora930.capture(output, 0, 1))

    assert np.array(Image.open(output / "rgb.png"))[0, 0].tolist() == [30, 20, 10]
    assert np.load(output / "depth_m.npy").dtype == np.float32
    metadata = json.loads((output / "intrinsics.json").read_text())
    assert metadata["rgb_intrinsics"]["fx"] == 600
    assert metadata["depth_ir_intrinsics"]["fx"] == 500
    assert metadata["discarded_warmup_frames"] == 10
    assert metadata["rgb_depth_alignment_verified"] is False
    assert metadata["depth_scale_verified_on_real_device"] is False
    assert camera.closed


def test_missing_usb_bus_rejects_capture_without_creating_output(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "exists", lambda self: False)
    output = tmp_path / "capture"
    with pytest.raises(RuntimeError, match="No USB device bus"):
        asyncio.run(capture_aurora930.capture(output, 0, 1))
    assert not output.is_dir()


def test_connected_usb_without_write_permission_is_reported(monkeypatch):
    class Listing:
        stdout = "Bus 003 Device 005: ID 3251:1930 Linux Foundation Aurora 930\n"

    monkeypatch.setattr(Path, "exists", lambda self: True)
    monkeypatch.setattr(capture_aurora930.subprocess, "run", lambda *args, **kwargs: Listing())
    monkeypatch.setattr(capture_aurora930.os, "access", lambda *args, **kwargs: False)
    with pytest.raises(RuntimeError, match="cannot write"):
        capture_aurora930._check_usb_access()


def test_missing_native_library_never_enables_synthetic_mode(monkeypatch):
    monkeypatch.setattr(deptrum_camera, "_lib", None)
    monkeypatch.setattr(deptrum_camera, "_load_lib", lambda: None)
    camera = deptrum_camera.DeptrumCamera()
    assert camera.simulation is False
    assert asyncio.run(camera.connect()) is False
    assert asyncio.run(camera.get_frame()) is None


def test_empty_depth_is_not_saved_as_success(tmp_path, monkeypatch):
    class EmptyDepthCamera(FakeCamera):
        async def get_frame(self):
            frame = await super().get_frame()
            frame.depth[:] = 0
            return frame

    camera = EmptyDepthCamera()
    monkeypatch.setattr(capture_aurora930, "DeptrumCamera", lambda **kwargs: camera)
    monkeypatch.setattr(capture_aurora930, "_check_usb_access", lambda: None)
    output = tmp_path / "capture"
    with pytest.raises(RuntimeError, match="no valid positive"):
        asyncio.run(capture_aurora930.capture(output, 0, 1))
    assert not output.exists()
    assert camera.closed
