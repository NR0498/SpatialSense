"""
Deptrum Aurora 930 — Camera Controller
Uses libdeptrum_bridge.so (built from deptrum_bridge.cpp via build_deptrum.sh).
Mirrors the OrbbecCamera interface so it is a drop-in replacement.
"""
import asyncio
import ctypes
import logging
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ── Locate library paths ──────────────────────────────────────────────────────

_HERE     = Path(__file__).parent
_LIB_PATH = _HERE / "libdeptrum_bridge.so"

# The mentor-provided bundle keeps the native SDK and bridge side by side.
_SDK_SO = _HERE / "libdeptrum_stream_aurora900.so.1.1.19"

_lib: Optional[ctypes.CDLL] = None


def _load_lib() -> Optional[ctypes.CDLL]:
    if not _LIB_PATH.exists() or not _SDK_SO.exists():
        logger.warning(
            "Deptrum native libraries are missing from %s", _HERE
        )
        return None

    # Pre-load the SDK dependency with its full path so the dynamic linker finds
    # it regardless of LD_LIBRARY_PATH or rpath baked into the bridge .so.
    try:
        ctypes.CDLL(str(_SDK_SO))
    except OSError as e:
        logger.warning("Could not pre-load SDK .so (%s): %s", _SDK_SO, e)
        return None

    try:
        lib = ctypes.CDLL(str(_LIB_PATH))
        _configure_signatures(lib)
        return lib
    except OSError as e:
        logger.warning("Failed to load libdeptrum_bridge.so: %s", e)
        return None


def _configure_signatures(lib: ctypes.CDLL) -> None:
    # deptrum_create
    lib.deptrum_create.restype  = ctypes.c_void_p
    lib.deptrum_create.argtypes = [ctypes.c_char_p]
    # deptrum_device_count
    lib.deptrum_device_count.restype  = ctypes.c_int
    lib.deptrum_device_count.argtypes = [ctypes.c_void_p]
    # deptrum_has_depth (added in bridge v2 — gracefully absent in older builds)
    try:
        lib.deptrum_has_depth.restype  = ctypes.c_int
        lib.deptrum_has_depth.argtypes = [ctypes.c_void_p]
    except AttributeError:
        lib.deptrum_has_depth = None
    # deptrum_open
    lib.deptrum_open.restype  = ctypes.c_int
    lib.deptrum_open.argtypes = [ctypes.c_void_p, ctypes.c_int]
    # deptrum_start
    lib.deptrum_start.restype  = ctypes.c_int
    lib.deptrum_start.argtypes = [ctypes.c_void_p]
    # deptrum_stop
    lib.deptrum_stop.restype  = ctypes.c_int
    lib.deptrum_stop.argtypes = [ctypes.c_void_p]
    # deptrum_close
    lib.deptrum_close.restype  = None
    lib.deptrum_close.argtypes = [ctypes.c_void_p]
    # deptrum_destroy
    lib.deptrum_destroy.restype  = None
    lib.deptrum_destroy.argtypes = [ctypes.c_void_p]
    # deptrum_get_frame
    lib.deptrum_get_frame.restype  = ctypes.c_int
    lib.deptrum_get_frame.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),   # rgb_buf
        ctypes.POINTER(ctypes.c_int),     # rgb_w
        ctypes.POINTER(ctypes.c_int),     # rgb_h
        ctypes.POINTER(ctypes.c_int),     # rgb_size_out
        ctypes.POINTER(ctypes.c_int),     # rgb_fmt_out
        ctypes.POINTER(ctypes.c_uint16),  # depth_buf
        ctypes.POINTER(ctypes.c_int),     # depth_w
        ctypes.POINTER(ctypes.c_int),     # depth_h
        ctypes.c_int,                     # timeout_ms
    ]
    # deptrum_get_intrinsics
    lib.deptrum_get_intrinsics.restype  = ctypes.c_int
    lib.deptrum_get_intrinsics.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),  # ir_fx
        ctypes.POINTER(ctypes.c_float),  # ir_fy
        ctypes.POINTER(ctypes.c_float),  # ir_cx
        ctypes.POINTER(ctypes.c_float),  # ir_cy
        ctypes.POINTER(ctypes.c_int),    # ir_w
        ctypes.POINTER(ctypes.c_int),    # ir_h
        ctypes.POINTER(ctypes.c_float),  # rgb_fx
        ctypes.POINTER(ctypes.c_float),  # rgb_fy
        ctypes.POINTER(ctypes.c_float),  # rgb_cx
        ctypes.POINTER(ctypes.c_float),  # rgb_cy
        ctypes.POINTER(ctypes.c_int),    # rgb_w
        ctypes.POINTER(ctypes.c_int),    # rgb_h
    ]
    # deptrum_device_name
    lib.deptrum_device_name.restype  = ctypes.c_char_p
    lib.deptrum_device_name.argtypes = [ctypes.c_void_p]


# ── Shared data structures (same as OrbbecCamera) ────────────────────────────

class CameraState(str, Enum):
    DISCONNECTED = "disconnected"
    CONNECTING   = "connecting"
    STREAMING    = "streaming"
    ERROR        = "error"


@dataclass
class CameraIntrinsics:
    fx: float = 460.0
    fy: float = 460.0
    cx: float = 320.0
    cy: float = 240.0
    width: int  = 640
    height: int = 480
    depth_scale: float = 0.001   # depth values in the array are in mm → scale to metres

    def to_dict(self):
        return {
            "fx": self.fx, "fy": self.fy,
            "cx": self.cx, "cy": self.cy,
            "width": self.width, "height": self.height,
            "depth_scale": self.depth_scale,
        }

    def to_matrix(self) -> np.ndarray:
        return np.array([
            [self.fx,       0, self.cx],
            [0,       self.fy, self.cy],
            [0,             0,       1],
        ])


@dataclass
class FrameData:
    timestamp: float
    color: Optional[np.ndarray] = None        # H×W×3 uint8 BGR
    depth: Optional[np.ndarray] = None        # H×W float32 metres
    point_cloud: Optional[np.ndarray] = None  # N×3 float32
    colors: Optional[np.ndarray] = None       # N×3 float32 [0,1]


# ── ImageFormat values from the Deptrum SDK common_types.h ───────────────────
_FMT_BGR888    = 5
_FMT_YUV_NV12  = 7


# ── DepthrumCamera ────────────────────────────────────────────────────────────

class DeptrumCamera:
    """
    Deptrum Aurora 930 — async camera controller.
    Matches the OrbbecCamera public interface so it can be used as a drop-in.

    Prerequisites:
      1. Build the C++ bridge:  cd backend/camera && bash build_deptrum.sh
      2. Plug in the Aurora 930 via USB 3.
      3. udev rules must be installed (done by build_deptrum.sh).
    """

    # Pre-allocate frame buffers large enough for the maximum expected resolution
    _MAX_RGB_BYTES   = 1920 * 1080 * 3
    _MAX_DEPTH_PIXELS = 1280 * 960

    def __init__(self,
                 device_index: int   = 0,
                 max_depth:    float = 3.0,
                 simulation:   bool  = False):
        global _lib
        if _lib is None:
            _lib = _load_lib()

        self.device_index  = device_index
        self.max_depth     = max_depth
        # Never present synthetic frames as a real camera if loading failed.
        self.simulation    = simulation
        self.state         = CameraState.DISCONNECTED
        self.intrinsics    = CameraIntrinsics()  # legacy alias for depth/IR K
        self.rgb_intrinsics = CameraIntrinsics()
        self.intrinsics_valid = False
        self.dist_coeffs   = np.zeros(5, dtype=np.float64)
        self._ctx          = None      # opaque C handle
        self._streaming    = False
        self._frame_count  = 0
        self._last_frame: Optional[FrameData] = None

        # Persistent ctypes buffers (avoid per-frame allocation)
        self._rgb_buf   = (ctypes.c_uint8  * self._MAX_RGB_BYTES)()
        self._depth_buf = (ctypes.c_uint16 * self._MAX_DEPTH_PIXELS)()

    # ── Properties ──────────────────────────────────────────────────────────

    @property
    def connected(self) -> bool:
        return self._streaming

    # ── Connection ──────────────────────────────────────────────────────────

    async def connect(self) -> bool:
        self.state = CameraState.CONNECTING
        logger.info("Initializing Deptrum Aurora 930...")

        if self.simulation:
            await asyncio.sleep(0.2)
            self.state      = CameraState.STREAMING
            self._streaming = True
            logger.info("Deptrum camera: simulation mode active")
            return True

        if _lib is None:
            logger.error("Deptrum native libraries could not be loaded")
            self.state = CameraState.ERROR
            return False

        try:
            return await asyncio.get_event_loop().run_in_executor(None, self._connect_sync)
        except Exception as exc:
            logger.error("Deptrum connect error: %s", exc)
            self.state = CameraState.ERROR
            return False

    def _connect_sync(self) -> bool:
        # The bridge interprets an empty path as disabled SDK file logging.
        ctx = _lib.deptrum_create(b"")
        if not ctx:
            logger.error("deptrum_create failed — no devices found?")
            self.state = CameraState.ERROR
            return False

        count = _lib.deptrum_device_count(ctx)
        logger.info("Deptrum: %d device(s) found", count)
        if count == 0:
            _lib.deptrum_destroy(ctx)
            self.state = CameraState.ERROR
            return False

        ret = _lib.deptrum_open(ctx, self.device_index)
        if ret != 0:
            logger.error("deptrum_open failed: %d", ret)
            _lib.deptrum_destroy(ctx)
            self.state = CameraState.ERROR
            return False

        name = _lib.deptrum_device_name(ctx)
        logger.info("Deptrum device opened: %s", name.decode() if name else "unknown")

        ret = _lib.deptrum_start(ctx)
        if ret != 0:
            logger.error("deptrum_start failed: %d", ret)
            _lib.deptrum_destroy(ctx)
            self.state = CameraState.ERROR
            return False

        self._ctx = ctx
        if not self._read_intrinsics():
            logger.error("Deptrum did not provide camera intrinsics")
            _lib.deptrum_destroy(ctx)
            self._ctx = None
            self.state = CameraState.ERROR
            return False
        self._streaming = True
        self.state = CameraState.STREAMING
        has_depth = bool(_lib.deptrum_has_depth(ctx)) if _lib.deptrum_has_depth else True
        logger.info(
            "Deptrum Aurora 930 streaming — intrinsics fx=%.1f fy=%.1f — depth stream: %s",
            self.intrinsics.fx, self.intrinsics.fy,
            "OK" if has_depth else "NOT AVAILABLE (RGB only)",
        )
        if not has_depth:
            logger.warning(
                "Depth stream failed to start. Point cloud will be unavailable. "
                "Try unplugging and replugging the Aurora 930."
            )
        return True

    def _read_intrinsics(self) -> bool:
        if not self._ctx:
            return False
        ir_fx  = ctypes.c_float(); ir_fy  = ctypes.c_float()
        ir_cx  = ctypes.c_float(); ir_cy  = ctypes.c_float()
        ir_w   = ctypes.c_int();   ir_h   = ctypes.c_int()
        rgb_fx = ctypes.c_float(); rgb_fy = ctypes.c_float()
        rgb_cx = ctypes.c_float(); rgb_cy = ctypes.c_float()
        rgb_w  = ctypes.c_int();   rgb_h  = ctypes.c_int()

        ret = _lib.deptrum_get_intrinsics(
            self._ctx,
            ctypes.byref(ir_fx),  ctypes.byref(ir_fy),
            ctypes.byref(ir_cx),  ctypes.byref(ir_cy),
            ctypes.byref(ir_w),   ctypes.byref(ir_h),
            ctypes.byref(rgb_fx), ctypes.byref(rgb_fy),
            ctypes.byref(rgb_cx), ctypes.byref(rgb_cy),
            ctypes.byref(rgb_w),  ctypes.byref(rgb_h),
        )
        if ret == 0 and all(v > 0 for v in
                            (ir_fx.value, ir_fy.value, rgb_fx.value, rgb_fy.value,
                             ir_w.value, ir_h.value, rgb_w.value, rgb_h.value)):
            # Use IR (depth) intrinsics as the primary camera intrinsics
            self.intrinsics = CameraIntrinsics(
                fx    = ir_fx.value,
                fy    = ir_fy.value,
                cx    = ir_cx.value,
                cy    = ir_cy.value,
                width = ir_w.value,
                height= ir_h.value,
                depth_scale = 0.001,  # depth values are in mm
            )
            self.rgb_intrinsics = CameraIntrinsics(
                fx=rgb_fx.value, fy=rgb_fy.value,
                cx=rgb_cx.value, cy=rgb_cy.value,
                width=rgb_w.value, height=rgb_h.value,
                depth_scale=0.001,
            )
            self.intrinsics_valid = True
            return True
        return False

    # ── Disconnection ────────────────────────────────────────────────────────

    async def disconnect(self) -> None:
        if self.simulation:
            self._streaming = False
            self.state = CameraState.DISCONNECTED
            return
        await asyncio.get_event_loop().run_in_executor(None, self._disconnect_sync)

    def _disconnect_sync(self) -> None:
        self._streaming = False
        if self._ctx:
            _lib.deptrum_destroy(self._ctx)
            self._ctx = None
        self.state = CameraState.DISCONNECTED
        logger.info("Deptrum Aurora 930 disconnected")

    # ── Frame capture ────────────────────────────────────────────────────────

    async def get_frame(self) -> Optional[FrameData]:
        """Return a single frame (colour + depth). Non-blocking via executor."""
        if not self._streaming:
            return None
        if self.simulation:
            return self._synthetic_frame()
        return await asyncio.get_event_loop().run_in_executor(None, self._capture_sync)

    async def get_fresh_frame(self, timeout: float = 2.0) -> Optional[FrameData]:
        """Wait for a fresh frame (useful right after connect when buffers may be stale)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            frame = await self.get_frame()
            if frame and (frame.color is not None or frame.depth is not None):
                return frame
            await asyncio.sleep(0.02)
        return None

    def _capture_sync(self) -> Optional[FrameData]:
        if not self._ctx:
            return None

        rgb_w   = ctypes.c_int(0); rgb_h     = ctypes.c_int(0)
        rgb_sz  = ctypes.c_int(0); rgb_fmt   = ctypes.c_int(0)
        depth_w = ctypes.c_int(0); depth_h   = ctypes.c_int(0)

        ret = _lib.deptrum_get_frame(
            self._ctx,
            self._rgb_buf,   ctypes.byref(rgb_w),   ctypes.byref(rgb_h),
            ctypes.byref(rgb_sz),  ctypes.byref(rgb_fmt),
            self._depth_buf, ctypes.byref(depth_w), ctypes.byref(depth_h),
            2000,
        )
        if ret != 0:
            return None

        color_img = self._decode_color(rgb_fmt.value, rgb_w.value, rgb_h.value, rgb_sz.value)
        depth_img = self._decode_depth(depth_w.value, depth_h.value)

        pc, pc_colors = None, None
        if depth_img is not None:
            pc, pc_colors = self._depth_to_pointcloud(depth_img, color_img)

        self._frame_count += 1
        frame = FrameData(
            timestamp=time.time(),
            color=color_img,
            depth=depth_img,
            point_cloud=pc,
            colors=pc_colors,
        )
        self._last_frame = frame
        return frame

    def _decode_color(self, fmt: int, w: int, h: int, size: int) -> Optional[np.ndarray]:
        if w <= 0 or h <= 0 or size <= 0:
            return None
        raw = np.frombuffer(self._rgb_buf, dtype=np.uint8, count=size)
        if fmt == _FMT_YUV_NV12:
            # YUV NV12 → BGR via cv2
            try:
                import cv2
                yuv = raw.reshape(int(h * 1.5), w)
                return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_NV12)
            except ImportError:
                logger.warning("cv2 not available for YUV conversion; returning None")
                return None
        else:
            # Already BGR888 (SDK internally decoded JPEG)
            if size == w * h * 3:
                return raw.reshape(h, w, 3).copy()
            # Fallback: try JPEG decode
            try:
                import cv2
                return cv2.imdecode(raw, cv2.IMREAD_COLOR)
            except ImportError:
                return None

    def _decode_depth(self, w: int, h: int) -> Optional[np.ndarray]:
        if w <= 0 or h <= 0:
            return None
        depth_mm = np.frombuffer(self._depth_buf, dtype=np.uint16, count=w * h).reshape(h, w).copy()
        depth_m  = depth_mm.astype(np.float32) * 0.001  # mm → metres
        depth_m[depth_m > self.max_depth] = 0.0
        return depth_m

    def _depth_to_pointcloud(self,
                              depth: np.ndarray,
                              color: Optional[np.ndarray] = None):
        """Back-project depth image to 3-D point cloud using camera intrinsics."""
        try:
            import cv2
            _cv2 = cv2
        except ImportError:
            _cv2 = None

        h, w   = depth.shape
        fx, fy = self.intrinsics.fx, self.intrinsics.fy
        cx, cy = self.intrinsics.cx, self.intrinsics.cy

        u, v  = np.meshgrid(np.arange(w), np.arange(h))
        valid = (depth > 0.05) & (depth <= self.max_depth)
        z     = depth[valid]
        pts   = np.stack(
            [(u[valid] - cx) * z / fx,
             (v[valid] - cy) * z / fy,
             z],
            axis=-1,
        ).astype(np.float32)

        if color is not None:
            col = color
            if col.shape[:2] != (h, w) and _cv2 is not None:
                col = _cv2.resize(col, (w, h))
            c = col[valid].astype(np.float32) / 255.0
        else:
            c = np.full_like(pts, 0.5)

        return pts, c

    # ── Simulation helpers ───────────────────────────────────────────────────

    def _synthetic_frame(self) -> FrameData:
        w, h = self.intrinsics.width, self.intrinsics.height
        color = np.zeros((h, w, 3), dtype=np.uint8)
        color[..., 1] = 80
        depth = np.full((h, w), 0.5, dtype=np.float32)
        pc, pc_colors = self._depth_to_pointcloud(depth, color)
        self._frame_count += 1
        frame = FrameData(
            timestamp=time.time(),
            color=color, depth=depth,
            point_cloud=pc, colors=pc_colors,
        )
        self._last_frame = frame
        return frame

    # ── Intrinsics ───────────────────────────────────────────────────────────

    def get_intrinsics_dict(self) -> dict:
        return self.intrinsics.to_dict()
