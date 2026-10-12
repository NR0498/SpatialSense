"""Compose detector, SAM, metric depth, and camera-frame geometry."""
import numpy as np
from .depth import get_depth
from .detect import detect_objects
from .segment import segment_object
from .geometry import (
    InsufficientDepthError, backproject, depth_statistics,
    validate_image, validate_intrinsics,
)


def locate_object(image, text_query, *, intrinsics):
    """Locate the highest-confidence query match using RGB and real intrinsics.

    XYZ is a representative visible-surface point (coordinate-wise median),
    not an object center or grasp pose. Front distance is the 10th percentile
    of camera-axis Z over the predicted mask. Confidence is detector confidence.
    """
    image = validate_image(image)
    intrinsics = validate_intrinsics(intrinsics)
    if not isinstance(text_query, str) or not text_query.strip():
        raise ValueError("text_query must be a nonempty category")
    result = {
        "object_name": text_query.strip().lower(),
        "status": "no_detection", "position_camera_m": None,
        "front_surface_distance_m": None, "confidence": None,
        "box_xyxy": None, "mask_quality_score": None,
        "valid_depth_count": 0, "valid_depth_coverage": 0.0,
        "coordinate_frame": "camera_optical", "units": "meters",
    }
    detections = detect_objects(image, text_query)
    if not detections:
        return result
    selected = sorted(detections, key=lambda d: (-d["confidence"], *d["box_xyxy"]))[0]
    result.update(selected)
    segmented = segment_object(image, selected["box_xyxy"])
    mask = np.asarray(segmented["mask"])
    if mask.shape != image.shape[:2] or mask.dtype != bool:
        raise ValueError("SAM returned a misaligned or non-boolean mask")
    result["mask_quality_score"] = segmented["mask_quality_score"]
    if not mask.any():
        result["status"] = "empty_mask"
        return result
    depth = get_depth(image)
    try:
        stats, valid = depth_statistics(depth, mask)
    except InsufficientDepthError as exc:
        result.update(status="insufficient_depth", reason=str(exc))
        return result
    points = backproject(depth, valid, intrinsics)
    result.update(stats, status="ok", position_camera_m=np.median(points, axis=0).tolist())
    return result
