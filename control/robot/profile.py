"""Explicit hardware measurements and evidence gates; no guessed extrinsics."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from calibration.solve_handeye import validate_transform
from perception.geometry import validate_intrinsics

ROOT = Path(__file__).resolve().parents[2]
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
CHECKS = ("physical_depth", "physical_alignment", "joint_mapping", "tcp",
          "gripper", "handeye", "workspace", "operator_stop")


def calibration_directory(profile):
    # HF_HOME selects perception weights; it must not silently relocate the
    # user's already-tested LeRobot motor calibration to an empty project cache.
    value = profile.get("calibration_dir")
    if value:
        path = Path(value)
        return path if path.is_absolute() else ROOT/path
    return Path.home()/".cache/huggingface/lerobot/calibration/robots/so_follower"


def example_profile():
    """Unknown measurements are null; none is inferred from simulation success."""
    intr = json.loads((ROOT / "calibration/aurora930_rgbd_sdk.json").read_text())["projection_intrinsics"]
    return dict(schema_version=1, robot_id="so101_follower",
                calibration_dir="calibration/lerobot/so_follower",
                port="/dev/serial/by-id/usb-1a86_USB_Single_Serial_5AE7045188-if00",
                urdf="control/sim/so101_urdf/so101_new_calib.urdf", tcp_link="gripper_frame_link",
                link_from_tcp=None, intrinsics=intr, base_from_camera=None,
                joint_mapping={j: {"sign": 1, "zero_deg": 0.0} for j in JOINTS},
                joint_mapping_note="Provisional signs/zeros, must validate against physical FK before use",
                table_z_m=0.0, base_spacer_height_m=0.0,
                workspace_xy=None, tray=None, home_deg=None,
                gripper={"max_opening_m": None, "finger_pad_depth_m": None,
                         "opening_to_percent": None, "percent_to_urdf_rad": None,
                         "close_percent": None},
                motion={"hz": 15, "max_speed_deg_s": 8.0, "max_step_deg": 1.0,
                        "tracking_error_deg": 5.0, "settle_error_deg": 2.0,
                        "max_observation_age_s": 2.0, "approach_m": .06,
                        "lift_m": .07, "release_hover_m": .005,
                        "collision_margin_m": .003, "scene_age_limit_s": 15.0},
                verification={name: {"verified": False, "evidence": None, "sha256": None}
                              for name in CHECKS},
                limitations="Top-down rigid-object development policy; no certified hidden geometry or force sensing")


def load_profile(path):
    p = Path(path)
    data = json.loads(p.read_text())
    if data.get("schema_version") != 1:
        raise ValueError("Unsupported hardware profile schema")
    data["_directory"] = str(p.resolve().parent)
    return data


def resolve_path(profile, path):
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def _finite(value, shape=None):
    if value is None:
        return False
    try:
        array = np.asarray(value, dtype=float)
        return bool(np.isfinite(array).all() and (shape is None or array.shape == shape))
    except (TypeError, ValueError):
        return False


def blockers(profile, *, execution=False):
    issues = []
    try:
        validate_intrinsics(profile["intrinsics"])
        if min(profile["intrinsics"]["width"], profile["intrinsics"]["height"]) <= 0:
            raise ValueError("Invalid image size")
    except (KeyError, TypeError, ValueError):
        issues.append("intrinsics: measured RGB camera mode missing/invalid")
    for name in ("base_from_camera", "link_from_tcp"):
        try:
            validate_transform(profile.get(name))
        except (TypeError, ValueError):
            issues.append(f"{name}: measured rigid transform missing/invalid")
    if not _finite(profile.get("workspace_xy"), (2, 2)):
        issues.append("workspace_xy: measured pickup bounds missing")
    elif np.any(np.diff(np.asarray(profile["workspace_xy"]), axis=1) <= 0):
        issues.append("workspace_xy: bounds must increase")
    if not _finite(profile.get("table_z_m")):
        issues.append("table_z_m: measured support plane missing")
    tray = profile.get("tray") or {}
    if not _finite(tray.get("center_xy"), (2,)) or not _finite(tray.get("inner_size_xy_m"), (2,)):
        issues.append("tray: center_xy and inner_size_xy_m required")
    elif min(tray["inner_size_xy_m"]) <= 0:
        issues.append("tray: inner dimensions must be positive")
    for key in ("surface_z_m", "rim_height_m"):
        if not _finite(tray.get(key)) or (key == "rim_height_m" and tray[key] < 0):
            issues.append(f"tray: {key} required")
    if not _finite(profile.get("home_deg"), (5,)):
        issues.append("home_deg: measured clear-view pose required")
    for name in JOINTS:
        mapping = profile.get("joint_mapping", {}).get(name, {})
        if mapping.get("sign") not in (-1, 1) or not _finite(mapping.get("zero_deg")):
            issues.append(f"joint_mapping.{name}: sign/zero missing")
    gripper = profile.get("gripper", {})
    for key in ("max_opening_m", "finger_pad_depth_m", "close_percent"):
        if not _finite(gripper.get(key)):
            issues.append(f"gripper.{key}: measured value required")
    if _finite(gripper.get("max_opening_m")) and gripper["max_opening_m"] <= 0:
        issues.append("gripper.max_opening_m must be positive")
    if _finite(gripper.get("finger_pad_depth_m")) and gripper["finger_pad_depth_m"] <= 0:
        issues.append("gripper.finger_pad_depth_m must be positive")
    if _finite(gripper.get("close_percent")) and not 0 <= gripper["close_percent"] <= 100:
        issues.append("gripper.close_percent must be in [0,100]")
    for key in ("opening_to_percent", "percent_to_urdf_rad"):
        values = gripper.get(key)
        if not _finite(values) or np.asarray(values).ndim != 2 or np.asarray(values).shape[1:] != (2,) or len(values) < 2:
            issues.append(f"gripper.{key}: at least two measured [input,output] pairs required")
        else:
            pairs = np.asarray(values)
            if np.any(np.diff(pairs[:, 0]) <= 0):
                issues.append(f"gripper.{key}: input values must strictly increase")
            percent = pairs[:, 1] if key == "opening_to_percent" else pairs[:, 0]
            if np.any((percent < 0) | (percent > 100)):
                issues.append(f"gripper.{key}: percentages must be in [0,100]")
    if not resolve_path(profile, profile.get("urdf", "missing.urdf")).is_file():
        issues.append("urdf: file missing")
    motion = profile.get("motion", {})
    for key in ("hz", "max_speed_deg_s", "max_step_deg", "tracking_error_deg", "settle_error_deg",
                "max_observation_age_s", "approach_m", "lift_m", "release_hover_m",
                "collision_margin_m", "scene_age_limit_s"):
        if not _finite(motion.get(key)) or motion[key] <= 0:
            issues.append(f"motion.{key}: positive finite value required")
    if execution:
        for name in CHECKS:
            check = profile.get("verification", {}).get(name, {})
            if check.get("verified") is not True:
                issues.append(f"verification.{name}: pending physical check")
                continue
            evidence = check.get("evidence")
            if not evidence or not resolve_path(profile, evidence).is_file():
                issues.append(f"verification.{name}: evidence file missing")
            elif hashlib.sha256(resolve_path(profile, evidence).read_bytes()).hexdigest() != check.get("sha256"):
                issues.append(f"verification.{name}: evidence hash missing/changed")
            elif check.get("measurement_signature") != measurement_signature(profile, name):
                issues.append(f"verification.{name}: configuration changed since verification")
    return issues


def require_ready(profile, *, execution=False):
    issues = blockers(profile, execution=execution)
    if issues:
        raise ValueError("Hardware profile is incomplete:\n- " + "\n- ".join(issues))


def profile_digest(profile):
    clean = copy.deepcopy(profile)
    clean.pop("_directory", None)
    return hashlib.sha256(json.dumps(clean, sort_keys=True, allow_nan=False).encode()).hexdigest()


def measurement_signature(profile, check):
    fields = {
        "physical_depth": ("intrinsics",), "physical_alignment": ("intrinsics",),
        "joint_mapping": ("joint_mapping", "tcp_link"),
        "tcp": ("joint_mapping", "tcp_link", "link_from_tcp"),
        "gripper": ("gripper",),
        "handeye": ("joint_mapping", "tcp_link", "intrinsics", "base_from_camera", "base_spacer_height_m"),
        "workspace": ("workspace_xy", "table_z_m", "base_spacer_height_m", "tray", "home_deg", "base_from_camera", "link_from_tcp"),
        "operator_stop": ("motion", "port", "robot_id"),
    }[check]
    value = {key: profile.get(key) for key in fields}
    if check in ("joint_mapping", "tcp", "handeye", "workspace"):
        urdf = resolve_path(profile, profile["urdf"])
        value["urdf_sha256"] = hashlib.sha256(urdf.read_bytes()).hexdigest() if urdf.is_file() else None
        calibration_file = calibration_directory(profile)/(profile["robot_id"]+".json")
        value["motor_calibration_sha256"] = (hashlib.sha256(calibration_file.read_bytes()).hexdigest()
                                              if calibration_file.is_file() else None)
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def to_urdf(profile, observed_deg):
    values = np.asarray(observed_deg, float)
    if values.shape != (5,) or not np.isfinite(values).all():
        raise ValueError("Expected five finite arm joint observations in degrees")
    return np.array([np.deg2rad((v-profile["joint_mapping"][j]["zero_deg"]) *
                               profile["joint_mapping"][j]["sign"]) for j, v in zip(JOINTS, values)])


def to_degrees(profile, q):
    return np.array([np.rad2deg(v)*profile["joint_mapping"][j]["sign"] +
                     profile["joint_mapping"][j]["zero_deg"] for j, v in zip(JOINTS, q)])


def interpolate_measured(table, value):
    pairs = np.asarray(table, float)
    if not np.isfinite(value) or value < pairs[0, 0] or value > pairs[-1, 0]:
        raise ValueError("Requested gripper value outside measured calibration range")
    return float(np.interp(value, pairs[:, 0], pairs[:, 1]))
