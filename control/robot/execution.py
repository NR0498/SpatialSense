"""Supervised execution and conservative visual verification.

No autonomous recovery after closing on an object: an occluded/uncertain hold
requires operator inspection. Perception-only failures may be reobserved once.
"""
import time

import numpy as np

from perception.grasp import masked_cloud
from .artifacts import provenance, save_observation, write_json
from .follower import Follower
from .pipeline import observe_target, outcome_evidence, prepare, verify_sequence
from .planning import plan_pick_place
from .profile import interpolate_measured, profile_digest, require_ready, to_urdf


def fresh_frame(camera, profile):
    # Discard one SDK pair to avoid reusing a queued frame after model inference.
    camera.capture_rgbd()
    frame = camera.capture_rgbd()
    if frame is None or time.time()-frame.host_timestamp_s > profile["motion"]["max_observation_age_s"]:
        raise RuntimeError("No fresh synchronized RGB-D frame")
    return frame


def run(profile, prompt, output, *, execute=False, retries=1, camera_factory=None, follower_factory=Follower):
    require_ready(profile, execution=execute)
    if retries not in (0, 1):
        raise ValueError("At most one additional observation attempt")
    if camera_factory is None:
        from .recording import RecordingCamera
        camera_factory = lambda: RecordingCamera(output)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(prompt=prompt, profile_sha256=profile_digest(profile), mode="execute" if execute else "plan_only",
                  success=False, automatic_success=False, requires_video_review=True,
                  first_attempt_automatic_success=False, recovery_assisted_automatic_success=False, attempts=[],
                  recovery_policy="one reobservation before grasp; uncertain holds require operator review")
    write_json(output / "profile.json", {k: v for k, v in profile.items() if not k.startswith("_")})
    with (output / "events.jsonl").open("x", buffering=1) as stream:
        def log(event):
            import json
            stream.write(json.dumps(event, allow_nan=False)+"\n")
        try:
            with follower_factory(profile, allow_motion=execute) as follower, camera_factory() as camera:
                for _ in range(10):
                    camera.capture_rgbd()
                trial_start = time.monotonic()
                for attempt in range(retries+1):
                    deadline = trial_start+60*(attempt+1)
                    folder = output / f"attempt-{attempt+1:02d}"
                    folder.mkdir()
                    frame = fresh_frame(camera, profile)
                    observed, grip = follower.read()
                    before = time.monotonic()
                    result = prepare(frame.rgb, frame.depth_m, frame.intrinsics, prompt, profile)
                    save_observation(folder / "acquisition", frame.rgb, frame.depth_m, frame.intrinsics,
                                     result, profile=profile, frame_info=frame.info)
                    if hasattr(camera, "annotate"):
                        from PIL import Image
                        camera.annotate(phase="planning", acquisition=np.asarray(Image.open(folder / "acquisition/overlay.png")))
                    entry = dict(index=attempt+1, status=result["status"], reason=result["reason"],
                                 category=result.get("category"), success=False)
                    report["attempts"].append(entry)
                    if result["status"] != "ok":
                        # Before any grasp, clear the view only along a checked path.
                        # Physical precondition: the operator starts with empty jaws.
                        if execute and attempt < retries:
                            from .kinematics import PlanningModel
                            scene_points = masked_cloud(frame.depth_m, np.ones(frame.depth_m.shape, bool),
                                                        frame.intrinsics, profile["base_from_camera"])
                            q = to_urdf(profile, observed)
                            finger = interpolate_measured(profile["gripper"]["percent_to_urdf_rad"], grip)
                            with PlanningModel(profile) as model:
                                model.set_state(q, finger)
                                model.configure_scene(obstacle_points=scene_points)
                                clearance = model.check_path(q, to_urdf(profile, profile["home_deg"]), finger)
                            if not clearance["clear"]:
                                entry["recovery_blocked"] = clearance
                                break
                            try:
                                if hasattr(camera, "annotate"):
                                    camera.annotate(phase="clear_view_before_reobservation")
                                follower.move(profile["home_deg"], grip, log=log, phase="clear_view_before_reobservation",
                                              stop=lambda: time.monotonic() > deadline)
                            except BaseException:
                                follower.hold()
                                raise
                        continue
                    if time.monotonic()-before > profile["motion"]["scene_age_limit_s"]:
                        raise RuntimeError("Perception exceeded allowed scene age; reobserve before motion")
                    mask = result["localization"]["mask"]
                    points = masked_cloud(frame.depth_m, mask, frame.intrinsics, profile["base_from_camera"])
                    obstacles = masked_cloud(frame.depth_m, ~mask, frame.intrinsics, profile["base_from_camera"])
                    plan = plan_pick_place(profile, result["geometry"], observed, grip,
                                           object_points=points, obstacle_points=obstacles)
                    write_json(folder / "plan.json", plan)
                    entry.update(status=plan["status"], reason=plan["reason"], category=plan.get("category"))
                    if plan["status"] != "ok" or not execute:
                        break
                    # Recheck state after inference/IK; never execute a stale-start path.
                    actual, actual_grip = follower.read()
                    if np.max(np.abs(actual-observed)) > 1 or abs(actual_grip-grip) > 2:
                        raise RuntimeError("Arm changed since planning; discard path")
                    if time.monotonic()-before > profile["motion"]["scene_age_limit_s"]:
                        raise RuntimeError("Planning exceeded allowed scene age; discard path")
                    try:
                        held_grip = None
                        for stage_index, stage in enumerate(plan["stages"]):
                            phase = stage["phase"]
                            if hasattr(camera, "annotate"):
                                camera.annotate(phase=phase)
                            percent = held_grip if held_grip is not None and phase in ("lift", "transfer", "lower") else stage["gripper_percent"]
                            motion_result = follower.move(stage["target_deg"], percent, log=log,
                                          phase=phase, stop=lambda: time.monotonic() > deadline or
                                          getattr(camera, "error", None) is not None or
                                          (getattr(camera, "latest", None) is not None and
                                           time.time()-camera.latest.host_timestamp_s > profile["motion"]["max_observation_age_s"]))
                            if phase == "grasp":
                                actual_arm, actual_grip = follower.read()
                                held_grip = float(actual_grip+np.clip(stage["gripper_percent"]-actual_grip, -.5, .5))
                                recheck = _recheck_held_paths(profile, plan["stages"][stage_index+1:], actual_arm,
                                    held_grip, points, obstacles, result["geometry"])
                                write_json(folder / "held_path_recheck.json", dict(grasp_feedback=motion_result,
                                                                                  held_percent=held_grip, recheck=recheck))
                                if not recheck["clear"]:
                                    entry.update(category="calibration/reach", reason="actual_gripper_opening_path_rejected")
                                    break
                            if phase == "lift":
                                verification = _verify(camera, profile, prompt, folder, kind="lift",
                                    initial_top=result["geometry"]["observed_top_z_m"], deadline=deadline)
                                if not verification["verified"]:
                                    entry.update(category="grasp-mechanics", reason="lift_not_visually_verified")
                                    break
                        else:
                            verification = _verify(camera, profile, prompt, folder, kind="placement", deadline=deadline)
                            entry.update(success=verification["verified"],
                                         category="success" if verification["verified"] else "grasp-mechanics",
                                         reason="automatic_placement_evidence" if verification["verified"] else "placement_not_verified")
                    except BaseException:
                        follower.hold()
                        raise
                    entry["elapsed_s"] = time.monotonic()-trial_start
                    report["automatic_success"] = entry["success"]
                    report["first_attempt_automatic_success"] = entry["success"] and attempt == 0
                    report["recovery_assisted_automatic_success"] = entry["success"]
                    report["success"] = None if entry["success"] else False
                    # An uncertain grasp is never automatically returned home or retried.
                    break
        except (Exception, KeyboardInterrupt) as exc:
            report.update(error=str(exc) or type(exc).__name__, category="execution", success=False,
                          automatic_success=False)
        finally:
            write_json(output / "result.json", report)
            write_json(output / "provenance.json", provenance())
    return report


def _recheck_held_paths(profile, stages, actual_arm, held_percent, points, obstacles, geometry):
    """A grasped object stops the jaw before its empty-close angle; recheck it."""
    from .kinematics import PlanningModel
    q = to_urdf(profile, actual_arm)
    finger = interpolate_measured(profile["gripper"]["percent_to_urdf_rad"], held_percent)
    with PlanningModel(profile) as model:
        model.set_state(q, finger)
        model.configure_scene(object_points=points, object_bounds=geometry.get("support_volume_bounds_base_m"),
                               obstacle_points=obstacles)
        object_pose = np.eye(4); object_pose[:3, 3] = model.object_center
        mount = np.linalg.inv(model.fk(q)) @ object_pose
        last_finger = finger
        for stage in stages:
            phase = stage["phase"]
            held = phase in ("lift", "transfer", "lower")
            target_finger = finger if held else interpolate_measured(profile["gripper"]["percent_to_urdf_rad"], stage["gripper_percent"])
            jaw_check = model.check_path(q, q, target_finger, start_gripper_rad=last_finger,
                                         held=held, tcp_from_object=mount)
            check = (model.check_path(q, stage["q_rad"], target_finger, held=held, tcp_from_object=mount)
                     if jaw_check["clear"] else jaw_check)
            if not check["clear"]:
                return dict(clear=False, phase=phase, collision=check)
            q = np.array(stage["q_rad"]); last_finger = target_finger
    return dict(clear=True, reason="remaining_paths_checked_with_actual_held_jaw_opening")


def _verify(camera, profile, prompt, folder, *, kind, initial_top=None, deadline):
    evidence = []
    for i in range(3):
        if time.monotonic() > deadline:
            raise RuntimeError("Task time budget exceeded during visual verification")
        frame = fresh_frame(camera, profile)
        _, located = observe_target(frame.rgb, frame.depth_m, frame.intrinsics, prompt)
        if located["status"] == "ok":
            observed = outcome_evidence(frame.depth_m, located["mask"], frame.intrinsics, profile,
                                        kind=kind, initial_top_z_m=initial_top)
        else:
            observed = dict(verified=False, reason=located["status"])
        evidence.append(dict(captured_at_s=frame.host_timestamp_s, result=observed))
        save_observation(folder / f"{kind}-{i}", frame.rgb, frame.depth_m, frame.intrinsics,
                         dict(status=located["status"], localization=located, evidence=observed), frame_info=frame.info)
        time.sleep(.6 if kind == "lift" else 1.6)
    result = verify_sequence(evidence, minimum_span_s=1 if kind == "lift" else 3)
    if time.monotonic() > deadline:
        result = dict(verified=False, reason="task_timeout")
    write_json(folder / f"{kind}_verification.json", dict(result=result, observations=evidence))
    return result
