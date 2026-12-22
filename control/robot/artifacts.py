"""Project-local immutable run folders and RGB/mask/grasp diagnostics."""
from datetime import datetime, timezone
import json
import hashlib
import importlib.metadata
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .profile import ROOT


def new_run(kind="pick-place"):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return ROOT / "data/robot" / f"{stamp}-{kind}"


def json_safe(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: json_safe(v) for key, v in value.items() if key != "mask"}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(json_safe(value), indent=2, allow_nan=False)+"\n")


def provenance():
    from perception.runtime import model_manifest
    files = ["perception/localize.py", "perception/grasp.py", "control/robot/pipeline.py",
             "control/robot/planning.py", "control/robot/kinematics.py", "control/robot/execution.py",
             "control/robot/follower.py", "control/robot/recording.py"]
    return dict(source_sha256={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files},
                models=model_manifest(), hf_home=os.environ.get("HF_HOME"),
                packages={name: importlib.metadata.version(name) for name in ("numpy","scipy","torch","transformers","pybullet")})


def save_observation(folder, rgb, depth, intrinsics, result, *, frame_info=None, profile=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    Image.fromarray(rgb).save(folder / "rgb.png")
    np.save(folder / "depth_m.npy", depth)
    write_json(folder / "intrinsics.json", intrinsics)
    write_json(folder / "result.json", result)
    if frame_info is not None:
        write_json(folder / "frame.json", frame_info)
    image = Image.fromarray(rgb.copy())
    located = result.get("localization", {})
    mask = located.get("mask")
    if mask is not None:
        np.save(folder / "mask.npy", mask)
        pixels = np.asarray(image).copy()
        pixels[mask] = (.6*pixels[mask]+.4*np.array([0, 255, 110])).astype(np.uint8)
        image = Image.fromarray(pixels)
    draw = ImageDraw.Draw(image)
    if located.get("box_xyxy") is not None:
        draw.rectangle(located["box_xyxy"], outline="yellow", width=2)
    if profile is not None and result.get("geometry", {}).get("candidates"):
        pose = np.array(result["geometry"]["candidates"][0]["base_from_tcp"])
        point = np.linalg.inv(np.array(profile["base_from_camera"])) @ pose[:, 3]
        if point[2] > 0:
            x = intrinsics["fx"]*point[0]/point[2]+intrinsics["cx"]
            y = intrinsics["fy"]*point[1]/point[2]+intrinsics["cy"]
            draw.ellipse((x-4, y-4, x+4, y+4), fill="#ff36c9")
    draw.text((8, 8), f"{result.get('status')}: {result.get('reason', '')}", fill="yellow",
              stroke_width=1, stroke_fill="black")
    image.save(folder / "overlay.png")
