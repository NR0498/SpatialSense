"""Record stationary marker/joint observations for diagnosing an unverified mapping.

Read only. Does not compute FK, assign offsets, accept calibration, or move motors.
Stop teleoperation first; camera and follower must each have one owner.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from calibration.fiducial import marker_selection, marker_length_m
from calibration.hardware import kinematics_signature
from control.camera.aurora930 import Aurora930
from control.camera.diagnostics import save_capture
from control.robot.follower import Follower
from control.robot.profile import load_profile, JOINTS
from control.sim.calibrate_handeye import detect_marker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--session', required=True, help='New session whenever camera/base/marker mounting changes')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output directory; observations are never overwritten')
    profile = load_profile(args.profile)
    name, identity, dictionary = marker_selection()
    size = marker_length_m(name, identity)
    with Follower(profile) as follower, Aurora930() as camera:
        for _ in range(10):
            camera.capture_rgbd()
        before, grip_before = follower.read()
        frame = camera.capture_rgbd()
        after, grip_after = follower.read()
        if frame is None:
            raise ValueError('No complete synchronized RGB-D pair')
        delta = float(np.max(np.abs(after-before)))
        if delta > .3 or abs(grip_after-grip_before) > .5:
            raise ValueError('Arm/gripper changed during capture; keep still and retry')
        k = frame.intrinsics
        matrix = np.array([[k['fx'],0,k['cx']],[0,k['fy'],k['cy']],[0,0,1.]])
        result = detect_marker(frame.rgb, dictionary, identity, size, matrix)
        if result is None:
            raise ValueError('Requested marker not detected; keep full marker visible')
        pose, corners, error = result
        if not np.isfinite(error) or error > 2:
            raise ValueError('Marker pose image fit failed the 2 pixel criterion')
        report = dict(kind='unverified_joint_reference_observation', session=args.session,
                      physical_fk_validated=False, accepted_handeye_sample=False,
                      observed_deg=((before+after)/2).tolist(), joint_names=list(JOINTS),
                      before_deg=before.tolist(), after_deg=after.tolist(),
                      gripper_before_percent=grip_before, gripper_after_percent=grip_after,
                      stationary_joint_delta_deg=delta, target_to_camera=pose.tolist(),
                      marker_id=identity, dictionary=name, marker_size_m=size,
                      corners_px=np.asarray(corners).tolist(), intrinsics=k,
                      pnp_error_px=float(error), kinematics_signature=kinematics_signature(profile),
                      note='Encoder-bracketed image capture checks endpoint stationarity, not continuous motion. No FK or offsets assigned.')
        save_capture(args.output, frame, camera.calibration)
        (args.output/'joint_reference.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
