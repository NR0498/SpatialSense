"""Compose detector, SAM, metric depth, and camera-frame geometry."""
import numpy as np
from .box_sanity import BoxSanityConfig, check_box_sanity
from .depth import get_depth
from .detect import detect_objects
from .segment import segment_object
from .geometry import (
    InsufficientDepthError, backproject, depth_statistics,
    validate_image, validate_intrinsics,
)


def locate_object(image, text_query, *, intrinsics, external_depth_map=None,
                  target_mode="front-surface", box_sanity=None, return_mask=False):
    """Locate the highest-confidence query match using RGB and real intrinsics.

    XYZ is a representative visible-surface point (coordinate-wise median),
    not an object center or grasp pose. Front distance is the 10th percentile
    of camera-axis Z over the predicted mask. Confidence is detector confidence.

    target_mode='front-surface' preserves the benchmark behavior above.
    'grasp-center' back-projects the full mask's pixel centroid at the median
    valid optical Z. This is a visible-surface target, not a volumetric center.
    front_surface_distance_m remains the p10 diagnostic in either mode.

    box_sanity optionally checks the selected detection before SAM/depth inference
    and XYZ. Rejected/review-required boxes return no position; no alternate
    candidate is silently substituted. None preserves existing dataset behavior.

    external_depth_map optionally supplies floating-point HxW optical-axis Z
    in meters, already registered to the RGB pixels and matching intrinsics.
    It replaces only get_depth; no resizing, registration or unit conversion is
    performed here. Nonfinite/nonpositive samples use the existing invalid-depth
    filtering. With None, Depth Anything V2 runs as before. Input is not mutated.

    return_mask=True includes SAM's boolean mask for downstream grasp planning.
    The default result stays JSON-compatible and unchanged for dataset callers.
    """
    if box_sanity is not None and not isinstance(box_sanity, BoxSanityConfig):
        raise TypeError("box_sanity must be a BoxSanityConfig or None")
    image = validate_image(image)
    intrinsics = validate_intrinsics(intrinsics)
    if target_mode not in ("front-surface", "grasp-center"):
        raise ValueError("target_mode must be 'front-surface' or 'grasp-center'")
    if not isinstance(text_query, str) or not text_query.strip():
        raise ValueError("text_query must be a nonempty category")
    if external_depth_map is not None:
        external_depth_map = np.asarray(external_depth_map)
        if external_depth_map.shape != image.shape[:2]:
            raise ValueError("external_depth_map must be HxW and aligned with the RGB image")
        if not np.issubdtype(external_depth_map.dtype, np.floating):
            raise TypeError("external_depth_map must contain floating-point optical Z in meters")
    result = {
        "object_name": text_query.strip().lower(),
        "status": "no_detection", "position_camera_m": None,
        "front_surface_distance_m": None, "confidence": None,
        "box_xyxy": None, "mask_quality_score": None,
        "valid_depth_count": 0, "valid_depth_coverage": 0.0,
        "coordinate_frame": "camera_optical", "units": "meters",
    }
    detections = detect_objects(image, text_query)
    if return_mask:
        result["detections"] = detections
    if not detections:
        return result
    selected = sorted(detections, key=lambda d: (-d["confidence"], *d["box_xyxy"]))[0]
    result.update(selected)
    if box_sanity is not None:
        check = check_box_sanity(selected["box_xyxy"], image.shape, intrinsics,
                                 box_sanity, external_depth_map)
        result["box_sanity"] = check
        if check["status"] != "accepted":
            result.update(status="detection_rejected" if check["status"] == "rejected"
                          else "detection_review_required", reason=check["reason"])
            return result
    segmented = segment_object(image, selected["box_xyxy"])
    mask = np.asarray(segmented["mask"])
    if mask.shape != image.shape[:2] or mask.dtype != bool:
        raise ValueError("SAM returned a misaligned or non-boolean mask")
    result["mask_quality_score"] = segmented["mask_quality_score"]
    if return_mask:
        result["mask"] = mask.copy()
    if not mask.any():
        result["status"] = "empty_mask"
        return result
    depth = get_depth(image) if external_depth_map is None else external_depth_map
    try:
        stats, valid = depth_statistics(depth, mask)
    except InsufficientDepthError as exc:
        result.update(status="insufficient_depth", reason=str(exc))
        return result
    if target_mode == "grasp-center":
        v, u = np.nonzero(mask)
        origin = intrinsics.get("pixel_origin", 0)
        u, v = float(u.mean() + origin), float(v.mean() + origin)
        z = float(np.median(depth[valid].astype(np.float64)))
        position = [(u-intrinsics["cx"])*z/intrinsics["fx"],
                    (v-intrinsics["cy"])*z/intrinsics["fy"], z]
        result.update(target_mode=target_mode, mask_centroid_uv=[u, v], median_depth_m=z)
    else:
        points = backproject(depth, valid, intrinsics)
        position = np.median(points, axis=0).tolist()
    result.update(stats, status="ok", position_camera_m=position)
    return result
