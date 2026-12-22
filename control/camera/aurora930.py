"""One-call RGB-D acquisition through the documented Deptrum native SDK.

SDK User Guide sections 4.3 and 6.1.3 explicitly specify uint16 millimeters.
Physical scale and edge registration are separate checks, not inferred from dtype.
"""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SDK = ROOT / "deptrum_stream_aurora900"
UNIT_EVIDENCE = {
    "units": "millimeters", "meters_per_unit": 0.001,
    "source": "deptrum_stream_aurora900/docs/Aurora900 Series SDK User Guide.pdf",
    "sections": ["4.3 Get the image", "6.1.3 StreamFrame"],
    "confirmation": "SDK documentation for the SHA-256 matched native library",
}


class FrameInfo(ct.Structure):
    _fields_ = [(name, ct.c_uint64) for name in ("rgb_timestamp", "depth_timestamp")] + [
        (name, ct.c_int) for name in ("rgb_index", "depth_index", "rgb_format", "rgb_bytes",
                                    "rgb_width", "rgb_height", "depth_width", "depth_height")]


class Calibration(ct.Structure):
    _fields_ = [(n, ct.c_int) for n in ("rgb_width", "rgb_height", "depth_width", "depth_height")] + [
        ("rgb_k", ct.c_float * 4), ("depth_k", ct.c_float * 4),
        ("rgb_distortion", ct.c_float * 14), ("depth_distortion", ct.c_float * 14),
        ("rgb_distortion_count", ct.c_int), ("depth_distortion_count", ct.c_int),
        ("rotation", ct.c_float * 9), ("translation_mm", ct.c_float * 3),
        ("aligned", ct.c_int), ("rgb_undistorted", ct.c_int)]

    def to_dict(self):
        result = {}
        for sensor in ("rgb", "depth"):
            count = getattr(self, f"{sensor}_distortion_count")
            if count not in (4, 5, 8, 12, 14):
                raise RuntimeError(f"Unsupported {sensor} distortion model {count}")
            intr = dict(zip(("fx", "fy", "cx", "cy"), getattr(self, f"{sensor}_k")))
            intr.update(width=getattr(self, f"{sensor}_width"), height=getattr(self, f"{sensor}_height"))
            if not all(np.isfinite(intr[k]) for k in ("fx", "fy", "cx", "cy")) or min(intr["fx"], intr["fy"]) <= 0:
                raise RuntimeError("Invalid device-reported intrinsics")
            result[f"{sensor}_intrinsics"] = intr
            result[f"{sensor}_distortion"] = list(getattr(self, f"{sensor}_distortion"))[:count]
        result.update(sdk_alignment_enabled=bool(self.aligned), rgb_undistorted=bool(self.rgb_undistorted),
                      alignment_basis="SDK SwitchAlignedMode returned success; physical edge validation remains pending",
                      vendor_extrinsic_rotation=list(self.rotation),
                      vendor_extrinsic_translation_mm=list(self.translation_mm),
                      vendor_extrinsic_direction="vendor supplied; not used for a guessed software registration")
        return result


@dataclass
class RGBDFrame:
    rgb: np.ndarray
    depth_raw: np.ndarray
    depth_m: np.ndarray
    intrinsics: dict
    info: dict
    host_timestamp_s: float


def decode_rgb(buffer, info: FrameInfo) -> np.ndarray:
    width, height, size = info.rgb_width, info.rgb_height, info.rgb_bytes
    raw = np.frombuffer(buffer, np.uint8, count=size)
    if info.rgb_format in (7, 8):
        if width % 2 or height % 2 or size != width * height * 3 // 2:
            raise RuntimeError("Unexpected NV12/NV21 frame size")
        code = cv2.COLOR_YUV2RGB_NV12 if info.rgb_format == 7 else cv2.COLOR_YUV2RGB_NV21
        return cv2.cvtColor(raw.reshape(height * 3 // 2, width), code)
    if size == width * height * 3:
        # SDK guide specifies decoded 3-channel bytes in BGR order.
        return cv2.cvtColor(raw.reshape(height, width, 3), cv2.COLOR_BGR2RGB)
    if info.rgb_format == 9:
        image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if image is not None:
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    raise RuntimeError(f"Unsupported SDK color format {info.rgb_format}, {size} bytes")


class Aurora930:
    """Synchronous camera; one capture_rgbd call reads one SDK stream group."""
    def __init__(self, *, aligned=True, filter_size=110, depth_correction=True, device_index=0):
        if filter_size < 0 or device_index < 0:
            raise ValueError("Filter size and device index must be nonnegative")
        self.aligned = aligned
        self.filter_size = filter_size
        self.depth_correction = depth_correction
        self.device_index = device_index
        self.handle = None
        self.calibration = None
        self.rgb_buffer = (ct.c_uint8 * (1920 * 1080 * 3))()
        self.depth_buffer = (ct.c_uint16 * (1920 * 1080))()

    def __enter__(self):
        binary = SDK / "libdeptrum_stream_aurora900.so.1.1.19"
        provenance = json.loads((SDK / "sdk_provenance.json").read_text())
        self.provenance = provenance
        if hashlib.sha256(binary.read_bytes()).hexdigest() != provenance["library_sha256"]:
            raise RuntimeError("SDK binary changed: recheck the depth-unit documentation before capture")
        guide = SDK / UNIT_EVIDENCE["source"].split("deptrum_stream_aurora900/", 1)[1]
        if hashlib.sha256(guide.read_bytes()).hexdigest() != provenance["files"][str(guide.relative_to(SDK))]:
            raise RuntimeError("SDK unit-evidence document has changed")
        self.sdk_binary = ct.CDLL(str(binary))
        try:
            self.lib = ct.CDLL(str(SDK / "libdeptrum_bridge_v2.so"))
        except OSError as exc:
            raise RuntimeError("Build the camera bridge with bash deptrum_stream_aurora900/build_bridge_v2.sh") from exc
        self.lib.aurora_error.restype = ct.c_char_p
        self.lib.aurora_open.argtypes = [ct.c_int] * 4
        self.lib.aurora_open.restype = ct.c_void_p
        self.lib.aurora_close.argtypes = [ct.c_void_p]
        self.lib.aurora_close.restype = None
        self.lib.aurora_calibration.argtypes = [ct.c_void_p, ct.POINTER(Calibration)]
        self.lib.aurora_read.argtypes = [ct.c_void_p, ct.POINTER(ct.c_uint8), ct.c_int,
                                       ct.POINTER(ct.c_uint16), ct.c_int, ct.POINTER(FrameInfo), ct.c_int]
        if self.lib.aurora_frame_info_size() != ct.sizeof(FrameInfo) or self.lib.aurora_calibration_size() != ct.sizeof(Calibration):
            raise RuntimeError("Python/native bridge ABI mismatch")
        self.handle = self.lib.aurora_open(self.device_index, self.aligned, self.filter_size, self.depth_correction)
        if not self.handle:
            raise RuntimeError(self.lib.aurora_error().decode())
        try:
            self.refresh_calibration()
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def refresh_calibration(self):
        calibration = Calibration()
        if self.lib.aurora_calibration(self.handle, ct.byref(calibration)) != 0:
            raise RuntimeError(self.lib.aurora_error().decode())
        self.calibration = calibration.to_dict()
        self.calibration["native_sdk_sha256"] = self.provenance["library_sha256"]
        self.calibration["unit_guide_sha256"] = self.provenance["files"]["docs/Aurora900 Series SDK User Guide.pdf"]
        return self.calibration

    def capture_rgbd(self, timeout_ms=2000) -> RGBDFrame | None:
        info = FrameInfo()
        result = self.lib.aurora_read(self.handle, self.rgb_buffer, len(self.rgb_buffer),
                                      self.depth_buffer, len(self.depth_buffer), ct.byref(info), timeout_ms)
        if result == 1:
            return None
        if result != 0:
            raise RuntimeError(self.lib.aurora_error().decode())
        rgb = decode_rgb(self.rgb_buffer, info)
        raw = np.frombuffer(self.depth_buffer, np.uint16,
                            count=info.depth_width * info.depth_height).reshape(info.depth_height, info.depth_width).copy()
        if self.aligned and rgb.shape[:2] != raw.shape:
            raise RuntimeError("SDK alignment returned incompatible image grids")
        k = self.calibration["rgb_intrinsics" if self.aligned else "depth_intrinsics"]
        if (k["height"], k["width"]) != raw.shape:
            raise RuntimeError("Depth grid and reported intrinsic dimensions differ")
        metadata = {name: getattr(info, name) for name, _ in info._fields_}
        metadata.update(same_sdk_stream_group=True,
                        timestamp_units="SDK ticks; not assumed to be milliseconds",
                        equal_nonzero_sensor_timestamps=bool(info.rgb_timestamp and info.rgb_timestamp == info.depth_timestamp))
        if not metadata["equal_nonzero_sensor_timestamps"] or info.rgb_index != info.depth_index:
            raise RuntimeError("SDK RGB/depth timestamps or frame indices do not match; refusing a mixed pair")
        return RGBDFrame(rgb, raw, raw.astype(np.float32) * UNIT_EVIDENCE["meters_per_unit"],
                         k.copy(), metadata, time.time())

    def __exit__(self, *_):
        if self.handle:
            self.lib.aurora_close(self.handle)
            self.handle = None
