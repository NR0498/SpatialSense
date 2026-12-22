"""Capture ONE stationary physical eye-to-hand sample, without commanding motion.

Move via the tested teleoperation command, STOP teleoperation to release the
serial port, then run this command for each pose. Never share a motor bus.
"""
import argparse
import copy
import json
from pathlib import Path

import cv2
import numpy as np

from control.camera.aurora930 import Aurora930
from control.camera.diagnostics import new_run_dir, save_capture
from control.robot.follower import Follower
from control.robot.kinematics import PlanningModel
from control.robot.profile import blockers, load_profile, to_urdf
from .solve_handeye import validate_transform
from control.sim.calibrate_handeye import detect_marker
from .hardware import kinematics_signature
from .fiducial import marker_selection, marker_length_m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--marker-id", type=int, help="Default: active calibration/handeye-marker.json selection")
    parser.add_argument("--marker-length-m", type=float, help="Measured black edge in meters; default: active target's measured size")
    parser.add_argument("--dictionary", help="OpenCV dictionary or TAG36H11; default: active marker config")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        args.marker_length_m = marker_length_m(args.dictionary, args.marker_id, args.marker_length_m)
    except ValueError as exc:
        parser.error(str(exc))
    profile = load_profile(args.profile)
    if any(item.startswith("verification.joint_mapping:") for item in blockers(profile, execution=True)):
        parser.error("Validate physical joint signs/zeros and FK before recording hand-eye samples")
    output = args.output or new_run_dir("handeye-sample")
    if output.exists():
        parser.error("Choose a new output directory")
    try:
        dictionary_name, marker_id, dictionary = marker_selection(args.dictionary, args.marker_id)
        with Follower(profile) as follower, Aurora930() as camera:
            for _ in range(10):
                camera.capture_rgbd()
            before, _ = follower.read()
            frame = camera.capture_rgbd()
            after, _ = follower.read()
            if frame is None:
                raise ValueError("No synchronized frame")
            delta = float(np.max(np.abs(before-after)))
            if delta > .3:
                raise ValueError("Arm moved during capture; keep camera, marker and arm stationary")
            k = frame.intrinsics
            matrix = np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1.]])
            detected = detect_marker(frame.rgb, dictionary, marker_id, args.marker_length_m, matrix)
            if detected is None:
                raise ValueError("Requested marker not detected")
            pose, corners, error = detected
            validate_transform(pose)
            if not np.isfinite(error) or error > 2:
                raise ValueError("Marker reprojection error >2px; improve visibility/lighting")
            # The calibration gripper frame is the URDF link, not an unmeasured TCP.
            fk_profile = copy.deepcopy(profile); fk_profile["link_from_tcp"] = np.eye(4).tolist()
            with PlanningModel(fk_profile) as model:
                base_from_gripper = model.fk(to_urdf(profile, (before+after)/2))
            sample = dict(gripper_to_base=base_from_gripper.tolist(), target_to_camera=pose.tolist(),
                          marker_id=marker_id, marker_size_m=args.marker_length_m,
                          dictionary=dictionary_name, intrinsics=k, corners_px=np.asarray(corners).tolist(),
                          pnp_error_px=float(error), observed_deg=((before+after)/2).tolist(),
                          stationary_joint_delta_deg=delta, kinematics_signature=kinematics_signature(profile))
            save_capture(output, frame, camera.calibration)
            (output / "handeye_sample.json").write_text(json.dumps(sample, indent=2)+"\n")
            print("Saved stationary sample:", output)
            print("PnP reprojection error (pixels):", error)
    except (ValueError, RuntimeError, OSError, AttributeError, cv2.error) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
