"""Physical RGB-D checks and held-out eye-to-hand validation (no simulator truth)."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .solve_handeye import consistency_metrics, inverse, solve_eye_to_hand, validate_transform


def check_depth_references(references):
    """Small face ROIs with measured range or optical-Z; never assume equivalence."""
    rows = []
    for item in references:
        folder = Path(item["capture"])
        depth = np.load(folder / "depth_m.npy", allow_pickle=False)
        calibration = json.loads((folder / "intrinsics.json").read_text())
        k = calibration.get("projection_intrinsics", calibration)
        # save_capture stores the full calibration in intrinsics.json.
        if "fx" not in k:
            report = json.loads((folder / "report.json").read_text())
            k = report["projection_intrinsics"]
        x0, y0, x1, y1 = item["roi_xyxy"]
        if not (0 <= x0 < x1 <= depth.shape[1] and 0 <= y0 < y1 <= depth.shape[0]):
            raise ValueError("Reference ROI outside image")
        if max(x1-x0, y1-y0) > 21:
            raise ValueError("Use a small <=21x21 pixel face ROI for a point-distance reference")
        patch = depth[y0:y1, x0:x1]
        valid = np.isfinite(patch) & (patch > 0)
        expected = float(item["measured_distance_m"])
        if not np.isfinite(expected) or expected <= 0:
            raise ValueError("Measured distance must be positive meters")
        if item["distance_kind"] not in ("range", "optical_z"):
            raise ValueError("distance_kind must be range or optical_z")
        values = patch.astype(float)
        if item["distance_kind"] == "range":
            v, u = np.indices(patch.shape)
            values *= np.sqrt(1+((u+x0-k["cx"])/k["fx"])**2+((v+y0-k["cy"])/k["fy"])**2)
        measured = float(np.median(values[valid])) if valid.any() else None
        rows.append(dict(capture=str(folder), roi_xyxy=item["roi_xyxy"], measured_distance_m=expected,
                         distance_kind=item["distance_kind"], valid_fraction=float(valid.mean()),
                         sdk_distance_m=measured, absolute_error_m=None if measured is None else abs(measured-expected)))
    errors = [r["absolute_error_m"] for r in rows if r["absolute_error_m"] is not None]
    distinct = len({round(r["measured_distance_m"], 2) for r in rows})
    passed = bool(len(rows) >= 3 and distinct >= 3 and len(errors) == len(rows) and
                  all(r["valid_fraction"] >= .9 for r in rows) and np.median(errors) <= .01 and max(errors) <= .02)
    return dict(check="physical_depth", passed=passed, references=rows,
                median_absolute_error_m=float(np.median(errors)) if errors else None,
                criteria="3 distinct measured distances; each ROI >=90% valid; median error<=10mm, max<=20mm",
                measurement_reference="Lens/front-center to the corresponding target face; document housing offset")


def check_alignment_edges(annotations):
    """Manual correspondence on controlled RGB/depth edges, not generic nearest edges."""
    errors = []
    for row in annotations:
        a, b = np.asarray(row["rgb_uv"], float), np.asarray(row["depth_uv"], float)
        if a.shape != (2,) or b.shape != (2,) or not np.isfinite(np.r_[a, b]).all():
            raise ValueError("Two finite image coordinates required per edge correspondence")
        if not row.get("capture") or not row.get("region") or not row.get("distance_label"):
            raise ValueError("Each edge needs capture, image region and distance label")
        if not Path(row["capture"]).is_dir():
            raise ValueError("Referenced controlled-edge capture missing")
        errors.append(float(np.linalg.norm(a-b)))
    regions = {r["region"] for r in annotations}
    distances = {r["distance_label"] for r in annotations}
    passed = bool(len(errors) >= 6 and {"center", "left", "right"} <= regions and len(distances) >= 2 and
                  np.median(errors) <= 2 and np.percentile(errors, 95) <= 3)
    return dict(check="physical_alignment", passed=passed, edge_errors_px=errors,
                criteria=">=6 corresponding controlled edges; center/left/right; >=2 distances; median<=2px,p95<=3px",
                method="Human annotated same physical boundary in RGB and native aligned depth; retain captures",
                median_error_px=float(np.median(errors)) if errors else None)


def fit_handeye(samples, *, holdout=5):
    if len(samples) < 20 or holdout < 5 or len(samples)-holdout < 15:
        raise ValueError("Need at least 20 poses: >=15 fit and >=5 held out")
    # Last five are explicitly collected as held-out poses; never refit on them.
    train, test = samples[:-holdout], samples[-holdout:]
    keys = ("marker_id", "marker_size_m", "dictionary", "intrinsics", "kinematics_signature")
    for sample in samples:
        if any(sample[k] != samples[0][k] for k in keys):
            raise ValueError("Changed marker, imaging mode, or joint/FK definition in sample set")
        if sample["pnp_error_px"] > 2 or sample["stationary_joint_delta_deg"] > .3:
            raise ValueError("Reject poor PnP or moving-arm sample before calibration")
    camera = solve_eye_to_hand([s["gripper_to_base"] for s in train], [s["target_to_camera"] for s in train])
    closure = consistency_metrics([s["gripper_to_base"] for s in train],
                                  [s["target_to_camera"] for s in train], camera)
    mount = validate_transform(closure["estimated_gripper_from_marker"])
    rows = []
    for sample in test:
        expected_base = validate_transform(sample["gripper_to_base"]) @ mount
        observed_base = camera @ validate_transform(sample["target_to_camera"])
        position_error = float(np.linalg.norm(expected_base[:3, 3]-observed_base[:3, 3]))
        rotation_error = float(np.rad2deg(np.linalg.norm(cv2.Rodrigues(expected_base[:3, :3].T @ observed_base[:3, :3])[0])))
        expected_camera = inverse(camera) @ expected_base
        k = sample["intrinsics"]
        matrix = np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1.]])
        size = sample["marker_size_m"] / 2
        corners = np.array([[-size,size,0], [size,size,0], [size,-size,0], [-size,-size,0]])
        projected = cv2.projectPoints(corners, cv2.Rodrigues(expected_camera[:3, :3])[0],
                                      expected_camera[:3, 3], matrix, np.zeros(5))[0].reshape(4, 2)
        reprojection = float(np.mean(np.linalg.norm(projected-np.array(sample["corners_px"]), axis=1)))
        rows.append(dict(sample=sample.get("source"), position_error_m=position_error,
                         rotation_error_deg=rotation_error, reprojection_error_px=reprojection))
    errors = [r["position_error_m"] for r in rows]
    return dict(check="handeye", passed=bool(max(errors) <= .01 and all(r["reprojection_error_px"] <= 3 for r in rows)),
                base_from_camera=camera.tolist(), translation_units="meters", fit_count=len(train),
                heldout_count=len(test), fit_consistency=closure, heldout=rows,
                heldout_mean_position_error_cm=float(np.mean(errors)*100),
                heldout_max_position_error_mm=float(max(errors)*1000),
                criteria="held-out position max<=10mm and reprojection<=3px; independent workspace checks still required",
                note="Closure against FK/PnP is not independent metrology; physical reference points remain necessary")


def kinematics_signature(profile):
    from control.robot.profile import calibration_directory, resolve_path
    value = {key: profile[key] for key in ("joint_mapping", "tcp_link")}
    value["urdf_sha256"] = hashlib.sha256(resolve_path(profile, profile["urdf"]).read_bytes()).hexdigest()
    motor_calibration = calibration_directory(profile)/(profile["robot_id"]+".json")
    value["motor_calibration_sha256"] = hashlib.sha256(motor_calibration.read_bytes()).hexdigest() if motor_calibration.is_file() else None
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
