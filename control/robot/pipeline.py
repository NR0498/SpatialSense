"""Reusable prompt/RGB-D planning and visual outcome checks."""
from dataclasses import asdict
import time

import numpy as np

from perception.box_sanity import BoxSanityConfig
from perception.grasp import GraspConfig, estimate_grasps, masked_cloud
from .profile import require_ready
from .prompt import parse_instruction


def observe_target(rgb, depth_m, intrinsics, prompt, *, locator=None):
    if locator is None:
        from perception.localize import locate_object
        locator = locate_object
    instruction = parse_instruction(prompt)
    located = locator(rgb, instruction["query"], intrinsics=intrinsics,
                      external_depth_map=depth_m, target_mode="grasp-center",
                      box_sanity=BoxSanityConfig(expected_size_m=None), return_mask=True)
    # Two similarly confident, spatially distinct matches are an ambiguous request.
    detections = sorted(located.get("detections", []), key=lambda d: -d["confidence"])
    if len(detections) > 1 and detections[0]["confidence"]-detections[1]["confidence"] < .05:
        a, b = [np.array(d["box_xyxy"], float) for d in detections[:2]]
        overlap = np.maximum(0, np.minimum(a[2:], b[2:])-np.maximum(a[:2], b[:2]))
        area = np.prod(overlap)
        union = np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-area
        if area/max(union, 1) < .5:
            located.update(status="ambiguous_target", reason="multiple_similarly_confident_matches")
    return instruction, located


def prepare(rgb, depth_m, intrinsics, prompt, profile, *, locator=None):
    require_ready(profile)
    expected = profile["intrinsics"]
    if any(not np.isclose(intrinsics[k], expected[k], atol=1e-4) for k in ("fx", "fy", "cx", "cy")):
        raise ValueError("Capture intrinsics differ from hardware calibration")
    if depth_m.shape != rgb.shape[:2] or rgb.shape[:2] != (expected["height"], expected["width"]):
        raise ValueError("Image grid differs from calibrated RGB-D mode")
    instruction, located = observe_target(rgb, depth_m, intrinsics, prompt, locator=locator)
    if located["status"] != "ok":
        return dict(status="rejected", category="perception", reason=located["status"],
                    instruction=instruction, localization=located)
    config = GraspConfig(max_opening_m=profile["gripper"]["max_opening_m"],
                         insertion_m=profile["gripper"]["finger_pad_depth_m"]*.6)
    geometry = estimate_grasps(depth_m, located["mask"], intrinsics, profile["base_from_camera"],
                               table_z_m=profile["table_z_m"], workspace_xy=profile["workspace_xy"], config=config)
    return dict(status="ok" if geometry["status"] == "ok" else "rejected",
                category=None if geometry["status"] == "ok" else "perception",
                reason=geometry["reason"], instruction=instruction, localization=located,
                geometry=geometry, grasp_config=asdict(config))


def outcome_evidence(depth_m, mask, intrinsics, profile, *, kind, initial_top_z_m=None):
    cloud = masked_cloud(depth_m, mask, intrinsics, profile["base_from_camera"])
    valid = (np.isfinite(depth_m[mask]) & (depth_m[mask] > 0)).mean() if mask.any() else 0
    if len(cloud) < 60 or valid < .9:
        return dict(verified=False, reason="insufficient_visible_object_depth")
    table = profile["table_z_m"] if kind == "lift" else profile["tray"]["surface_z_m"]
    cloud = cloud[cloud[:, 2] > table+.003]
    if len(cloud) < 60:
        return dict(verified=False, reason="no_supported_object_geometry")
    top = float(np.percentile(cloud[:, 2], 98))
    if kind == "lift":
        rise = top-float(initial_top_z_m)
        return dict(verified=rise >= .05, reason="visible_top_rise", rise_m=rise, top_z_m=top,
                    limitation="Visible geometry evidence; not force/contact sensing")
    tray = profile["tray"]
    lower, upper = np.percentile(cloud[:, :2], [1, 99], axis=0)
    half = np.asarray(tray["inner_size_xy_m"])/2-.003
    center = np.asarray(tray["center_xy"])
    inside = bool(np.all(lower > center-half) and np.all(upper < center+half))
    return dict(verified=inside, reason="visible_object_inside_tray", centroid_m=np.median(cloud, axis=0).tolist(),
                bounds_xy=[lower.tolist(), upper.tolist()], top_z_m=top,
                limitation="Visible bounds only; hidden overhang and grasp contact need video adjudication")


def verify_sequence(evidence, *, minimum_span_s, max_motion_m=.005):
    if len(evidence) < 3 or not all(e["result"]["verified"] for e in evidence):
        return dict(verified=False, reason="insufficient_consistent_visual_evidence")
    if evidence[-1]["captured_at_s"]-evidence[0]["captured_at_s"] < minimum_span_s:
        return dict(verified=False, reason="insufficient_observation_duration")
    centers = [e["result"].get("centroid_m") for e in evidence]
    if all(c is not None for c in centers):
        drift = float(np.max(np.linalg.norm(np.asarray(centers)-centers[0], axis=1)))
        if drift > max_motion_m:
            return dict(verified=False, reason="object_not_settled", maximum_centroid_drift_m=drift)
    return dict(verified=True, reason="consistent_observed_outcome",
                automatic_evidence_only=True, requires_video_review=True)
