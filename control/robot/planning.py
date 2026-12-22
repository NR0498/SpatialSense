"""Plan a complete pick/place sequence before issuing any motor command."""
import numpy as np

from .kinematics import PlanningModel
from .profile import interpolate_measured, to_degrees, to_urdf


def plan_pick_place(profile, geometry, observed_deg, observed_grip, *, object_points, obstacle_points=None):
    if geometry["status"] != "ok":
        return dict(status="rejected", reason=geometry["reason"], category="perception")
    grip = profile["gripper"]
    tray = profile["tray"]
    motion = profile["motion"]
    initial = to_urdf(profile, observed_deg)
    initial_grip = interpolate_measured(grip["percent_to_urdf_rad"], observed_grip)
    rejected = []
    with PlanningModel(profile) as model:
        model.set_state(initial, initial_grip)
        model.configure_scene(object_points=object_points,
                               object_bounds=geometry.get("support_volume_bounds_base_m"), obstacle_points=obstacle_points)
        for candidate in geometry["candidates"]:
            # Restore the target after any previous held-object collision check.
            if model.target is not None:
                import pybullet as p
                p.resetBasePositionAndOrientation(model.target, model.object_center, [0, 0, 0, 1],
                                                  physicsClientId=model.client)
            if np.any(2*model.object_half[:2]+.012 > tray["inner_size_xy_m"]):
                return dict(status="rejected", category="calibration/reach", reason="object_does_not_fit_tray")
            open_percent = interpolate_measured(grip["opening_to_percent"], candidate["opening_m"])
            closed_percent = grip["close_percent"]
            open_rad = interpolate_measured(grip["percent_to_urdf_rad"], open_percent)
            close_rad = interpolate_measured(grip["percent_to_urdf_rad"], closed_percent)
            grasp = np.asarray(candidate["base_from_tcp"])
            lifted = grasp.copy(); lifted[2, 3] += motion["lift_m"]
            above = grasp.copy(); above[2, 3] += motion["approach_m"]
            lower = grasp.copy()
            lower[:2, 3] = tray["center_xy"]
            lower[2, 3] = tray["surface_z_m"]+candidate["tcp_to_support_m"]+motion["release_hover_m"]
            transfer = lower.copy()
            transfer[2, 3] = max(lifted[2, 3], lower[2, 3]+tray["rim_height_m"]+motion["approach_m"])
            retreat = transfer.copy()
            waypoints = [("above", above, open_percent), ("descend", grasp, open_percent),
                         ("grasp", grasp, closed_percent), ("lift", lifted, closed_percent),
                         ("transfer", transfer, closed_percent), ("lower", lower, closed_percent),
                         ("release", lower, open_percent), ("retreat", retreat, open_percent)]
            steps = []; previous = initial.copy(); previous_grip = initial_grip; failure = None; mount = None
            for name, pose, percent in waypoints:
                fit = model.solve(pose, previous)
                if not fit["reachable"]:
                    failure = dict(stage=name, reason="ik_tolerance", **fit)
                    break
                q = np.array(fit["q_rad"])
                if name == "lift":
                    object_pose = np.eye(4); object_pose[:3, 3] = model.object_center
                    mount = np.linalg.inv(model.fk(previous)) @ object_pose
                held = name in ("lift", "transfer", "lower")
                finger_rad = close_rad if name in ("grasp", "lift", "transfer", "lower") else open_rad
                jaw_check = model.check_path(previous, previous, finger_rad, start_gripper_rad=previous_grip,
                                             held=held, tcp_from_object=mount)
                check = (model.check_path(previous, q, finger_rad, held=held, tcp_from_object=mount)
                         if jaw_check["clear"] else jaw_check)
                if not check["clear"]:
                    failure = dict(stage=name, **check)
                    break
                steps.append(dict(phase=name, target_deg=to_degrees(profile, q).tolist(),
                                  q_rad=q.tolist(), gripper_percent=percent, ik=fit,
                                  jaw_collision_check=jaw_check, collision_check=check))
                previous = q
                previous_grip = finger_rad
            if failure is None:
                home = to_urdf(profile, profile["home_deg"])
                check = model.check_path(previous, home, open_rad)
                if not check["clear"]:
                    failure = dict(stage="clear_view", **check)
                else:
                    steps.append(dict(phase="clear_view", target_deg=profile["home_deg"],
                                      q_rad=home.tolist(), gripper_percent=open_percent, collision_check=check))
            if failure is None:
                return dict(status="ok", reason="complete_path_checked", candidate=candidate,
                            start_deg=list(observed_deg), start_gripper_percent=float(observed_grip),
                            stages=steps, hidden_geometry_verified=False)
            rejected.append(dict(yaw_rad=candidate["yaw_rad"], failure=failure))
    return dict(status="rejected", category="calibration/reach", reason="no_collision_clear_ik_sequence",
                rejected_candidates=rejected)
