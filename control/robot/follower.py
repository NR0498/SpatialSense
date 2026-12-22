"""Measured-feedback LeRobot transport, with explicit motion authorization.

Connect/disconnect do not calibrate, configure PID, or change torque. The user
must already have a calibrated, configured arm. Disconnect leaves torque as-is.
"""
import time

import numpy as np

from .profile import JOINTS, calibration_directory, require_ready


class Follower:
    def __init__(self, profile, *, allow_motion=False, require_matching_calibration=True):
        self.profile = profile
        self.allow_motion = allow_motion
        self.require_matching_calibration = require_matching_calibration
        self.calibration_matches = False
        if allow_motion and not require_matching_calibration:
            raise ValueError("Unmatched calibration is allowed only for raw read-only diagnostics")
        if allow_motion:
            require_ready(profile, execution=True)
        self.robot = None

    def __enter__(self):
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        class PreserveConfiguration(SO101Follower):
            def configure(self):
                pass

            def disconnect(self):
                if self.bus.is_connected:
                    self.bus.disconnect(disable_torque=False)

        self.robot = PreserveConfiguration(SO101FollowerConfig(
            port=self.profile["port"], id=self.profile["robot_id"], cameras={},
            calibration_dir=calibration_directory(self.profile),
            use_degrees=True, disable_torque_on_disconnect=False,
            max_relative_target={**{j: self.profile["motion"]["max_step_deg"] for j in JOINTS},
                                 "gripper": 2.0}))
        try:
            self.robot.connect(calibrate=False)
            self.calibration_matches = bool(self.robot.calibration) and self.robot.is_calibrated
            if self.require_matching_calibration and not self.calibration_matches:
                raise ValueError("Follower calibration does not match the motors; finish LeRobot calibration first")
            if self.allow_motion:
                torque = self.robot.bus.sync_read("Torque_Enable", normalize=False)
                if not all(torque.values()):
                    raise ValueError("Motor torque is not enabled; prepare the arm through the tested LeRobot setup")
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def read(self):
        if not self.calibration_matches:
            raise ValueError("Normalized joint reads require matching device/file calibration")
        before = time.monotonic()
        observation = self.robot.get_observation()
        arm = np.array([observation[j+".pos"] for j in JOINTS], float)
        grip = float(observation["gripper.pos"])
        if not np.isfinite(arm).all() or not np.isfinite(grip):
            raise RuntimeError("Nonfinite follower feedback")
        if time.monotonic()-before > self.profile["motion"]["max_observation_age_s"]:
            raise RuntimeError("Follower feedback exceeded freshness deadline")
        return arm, grip

    def move(self, target_deg, gripper_percent, *, log=None, phase="move", stop=None):
        if not self.allow_motion:
            raise RuntimeError("Motion disabled; explicitly select --execute after calibration")
        target = np.asarray(target_deg, float)
        if target.shape != (5,) or not np.isfinite(target).all() or not np.isfinite(gripper_percent):
            raise ValueError("Finite five-joint target and gripper value required")
        if not 0 <= gripper_percent <= 100:
            raise ValueError("Gripper target must be a calibrated percentage")
        motion = self.profile["motion"]
        current, grip = self.read()
        start = current.copy()
        delta = target-start
        largest = float(np.max(np.abs(delta)))
        alpha = 1.0 if largest < 1e-8 else 0.0
        step = min(motion["max_step_deg"], motion["max_speed_deg_s"]/motion["hz"])
        progress_tolerance = min(.1, step*.2)
        effective_speed = (step-progress_tolerance)*motion["hz"]
        duration = max(.5, largest/effective_speed)+abs(gripper_percent-grip)/15
        deadline = time.monotonic()+duration+5
        previous = current.copy()
        last_tick = time.monotonic()
        last_grip = grip
        last_grip_progress = last_tick
        while True:
            tick = time.monotonic()
            if stop is not None and stop():
                raise RuntimeError("Operator stop requested")
            if tick > deadline:
                raise RuntimeError(f"{phase}: motion timeout")
            if tick-last_tick > max(1., 3/motion["hz"]):
                raise RuntimeError(f"{phase}: control watchdog expired")
            last_tick = tick
            observed, grip = self.read()
            if np.max(np.abs(observed-previous)) > motion["tracking_error_deg"]:
                raise RuntimeError(f"{phase}: excessive joint tracking error")
            grip_ready = abs(gripper_percent-grip) < 2
            done = alpha >= 1 and np.max(np.abs(target-observed)) < motion["settle_error_deg"] and grip_ready
            if done:
                return dict(gripper_contact_candidate=False, observed_gripper_percent=grip)
            if abs(grip-last_grip) > .25:
                last_grip, last_grip_progress = grip, tick
            arm_settled = alpha >= 1 and np.max(np.abs(target-observed)) < motion["settle_error_deg"]
            if phase == "grasp" and arm_settled and tick-last_grip_progress >= .5:
                # An object can prevent reaching the empty-jaw goal. A plateau is
                # only a contact candidate; the camera must verify the later lift.
                if log:
                    log(dict(phase=phase, timestamp_s=time.time(), event="gripper_plateau_not_proof_of_grasp",
                             observed_gripper_percent=grip))
                return dict(gripper_contact_candidate=True, observed_gripper_percent=grip)
            # Open/close jaws at the starting arm pose, then follow the same
            # straight joint-space segment checked by the planner. Independent
            # per-joint stepping would follow a different, unchecked trajectory.
            if grip_ready and np.max(np.abs(observed-previous)) <= progress_tolerance and alpha < 1:
                alpha = min(1., alpha+(step-progress_tolerance)/largest)
            command = start+alpha*delta
            if np.max(np.abs(command-observed)) > motion["max_step_deg"]+1e-6:
                raise RuntimeError(f"{phase}: feedback left the bounded commanded path")
            grip_command = float(grip+np.clip(gripper_percent-grip, -1., 1.))
            sent = self.robot.send_action({**{j+".pos": float(v) for j, v in zip(JOINTS, command)},
                                           "gripper.pos": grip_command})
            previous = command
            if log:
                log(dict(phase=phase, timestamp_s=time.time(), observed_deg=observed.tolist(),
                         observed_gripper_percent=grip, commanded=sent))
            time.sleep(max(0, 1/motion["hz"]-(time.monotonic()-tick)))

    def hold(self):
        """Best-effort hold; not a substitute for the physical stop procedure."""
        if not self.allow_motion or self.robot is None:
            return
        arm, grip = self.read()
        self.robot.send_action({**{j+".pos": float(v) for j, v in zip(JOINTS, arm)}, "gripper.pos": grip})

    def __exit__(self, *_):
        if self.robot is not None and self.robot.bus.is_connected:
            self.robot.disconnect()
