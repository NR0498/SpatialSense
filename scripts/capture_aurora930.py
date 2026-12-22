"""Capture one real Aurora930 Pro RGB-D pair and its device-reported intrinsics.

Run from the project root: .venv-linux/bin/python -m scripts.capture_aurora930
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np
from PIL import Image

from deptrum_stream_aurora900.deptrum_camera import DeptrumCamera


CAPTURE_ROOT = Path(__file__).resolve().parents[1] / "data" / "camera" / "aurora930"


def _default_output() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return CAPTURE_ROOT / stamp


def _camera_matrix(intrinsics) -> dict:
    return {key: getattr(intrinsics, key)
            for key in ("fx", "fy", "cx", "cy", "width", "height")}


def _check_usb_access() -> None:
    if not Path("/dev/bus/usb").exists():
        raise RuntimeError(
            "No USB device bus is visible in this Linux session. Connect or pass "
            "through the Aurora930 Pro before starting the vendor SDK."
        )
    try:
        listing = subprocess.run(
            ["lsusb", "-d", "3251:1930"], capture_output=True, text=True,
            check=False, timeout=3,
        ).stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return  # Let the SDK discover a device with another firmware ID.
    match = re.search(r"Bus\s+(\d+)\s+Device\s+(\d+):", listing)
    if match:
        node = Path(f"/dev/bus/usb/{int(match[1]):03d}/{int(match[2]):03d}")
        if node.exists() and not os.access(node, os.W_OK):
            raise RuntimeError(
                f"Aurora930 Pro is connected at {node}, but this user cannot "
                "write to its USB device. Install scripts/99-aurora930.rules, "
                "reload udev, and unplug/replug the camera."
            )


async def capture(output: Path, device_index: int, attempts: int,
                  warmup_frames: int = 10) -> None:
    _check_usb_access()
    camera = DeptrumCamera(device_index=device_index)
    if not await camera.connect():
        raise RuntimeError(
            "No real Aurora930 stream opened. Check USB access, camera power, "
            "and the native libraries; no synthetic capture was saved."
        )

    try:
        print("Depth/IR intrinsics:", _camera_matrix(camera.intrinsics))
        print("RGB intrinsics:     ", _camera_matrix(camera.rgb_intrinsics))
        for _ in range(warmup_frames):
            await camera.get_frame()  # let color auto-exposure settle
        frame = None
        for _ in range(attempts):
            candidate = await camera.get_frame()
            if candidate is not None and candidate.color is not None and candidate.depth is not None:
                frame = candidate
                break
        if frame is None:
            raise RuntimeError(f"No paired RGB and depth frame after {attempts} attempts")

        color = frame.color
        depth = frame.depth
        if color.dtype != np.uint8 or color.ndim != 3 or color.shape[2] != 3:
            raise RuntimeError("Unexpected RGB frame format")
        if depth.dtype != np.float32 or depth.ndim != 2:
            raise RuntimeError("Unexpected metric depth frame format")
        if color.shape[:2] != (camera.rgb_intrinsics.height, camera.rgb_intrinsics.width):
            raise RuntimeError("RGB frame dimensions differ from device RGB intrinsics")
        if depth.shape != (camera.intrinsics.height, camera.intrinsics.width):
            raise RuntimeError("Depth frame dimensions differ from device depth intrinsics")

        valid = np.isfinite(depth) & (depth > 0)
        if not valid.any():
            raise RuntimeError("Depth frame contains no valid positive measurements")
        output.mkdir(parents=True, exist_ok=False)
        Image.fromarray(color[..., ::-1]).save(output / "rgb.png")  # BGR to RGB
        np.save(output / "depth_m.npy", depth)
        preview = np.zeros(depth.shape, dtype=np.uint8)
        if valid.any():
            lo, hi = np.percentile(depth[valid], (2, 98))
            if hi > lo:
                preview[valid] = np.clip((depth[valid] - lo) * 255 / (hi - lo), 0, 255).astype(np.uint8)
        Image.fromarray(preview).save(output / "depth_preview.png")
        metadata = {
            "device": "Deptrum Aurora930 Pro",
            "source": "mentor-provided deptrum_stream_aurora900 native SDK and bridge",
            "host_capture_timestamp_s": frame.timestamp,
            "discarded_warmup_frames": warmup_frames,
            "rgb_intrinsics": _camera_matrix(camera.rgb_intrinsics),
            "depth_ir_intrinsics": _camera_matrix(camera.intrinsics),
            "depth_units": "meters after assumed uint16 millimeter-to-meter conversion",
            "depth_scale_verified_on_real_device": False,
            "rgb_depth_alignment_verified": False,
            "note": "Bridge disables SDK alignment. Do not pass depth_m.npy with rgb.png to locate_object until registration is calibrated and verified.",
            "valid_depth_fraction": float(valid.mean()),
        }
        (output / "intrinsics.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"Saved RGB, raw-grid metric depth, preview and intrinsics to {output}")
        print(f"Valid depth pixels: {100 * valid.mean():.1f}%")
        if valid.mean() < 0.5:
            print("WARNING: less than half the depth pixels are valid; inspect distance and IR scene conditions.")
        print("RGB-depth alignment remains unverified; do not use this pair for 3D localization yet.")
    finally:
        await camera.disconnect()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        help="New output directory (default: timestamped folder under data/camera/aurora930)")
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--attempts", type=int, default=10)
    parser.add_argument("--warmup-frames", type=int, default=10,
                        help="Discard initial auto-exposure frames (default: 10)")
    args = parser.parse_args()
    if args.device_index < 0 or args.attempts < 1 or args.warmup_frames < 0:
        parser.error("--device-index and --warmup-frames must be nonnegative; --attempts must be positive")
    try:
        asyncio.run(capture(args.output or _default_output(), args.device_index, args.attempts,
                            args.warmup_frames))
    except RuntimeError as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
