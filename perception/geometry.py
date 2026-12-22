"""Pure NumPy geometry shared by inference and dataset reference generation."""
from collections.abc import Mapping
import numpy as np


class InsufficientDepthError(ValueError):
    """The selected region has too few reliable depth samples."""


def validate_image(image):
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) == 0:
        raise ValueError("image must be a nonempty HxWx3 RGB uint8 array")
    return np.ascontiguousarray(image)


def validate_intrinsics(intrinsics):
    if isinstance(intrinsics, Mapping):
        values = np.array([intrinsics[k] for k in ("fx", "fy", "cx", "cy")], dtype=float)
    else:
        matrix = np.asarray(intrinsics, dtype=float)
        if matrix.shape != (3, 3) or not np.allclose(matrix[2], [0, 0, 1]) or not np.allclose([matrix[0, 1], matrix[1, 0]], 0):
            raise ValueError("intrinsics must be a zero-skew 3x3 pinhole matrix")
        values = matrix[[0, 1, 0, 1], [0, 1, 2, 2]]
    if not np.isfinite(values).all() or (values[:2] <= 0).any():
        raise ValueError("intrinsics must be finite with positive focal lengths")
    origin = intrinsics.get("pixel_origin", 0) if isinstance(intrinsics, Mapping) else 0
    if origin not in (0, 1):
        raise ValueError("pixel_origin must be 0 or 1")
    return dict(zip(("fx", "fy", "cx", "cy"), map(float, values)), pixel_origin=int(origin))


def clip_box(box, shape):
    box = np.asarray(box, dtype=float)
    if box.shape != (4,) or not np.isfinite(box).all():
        raise ValueError("box must contain four finite xyxy coordinates")
    h, w = shape[:2]
    box = np.clip(box, [0, 0, 0, 0], [w, h, w, h])
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError("box has no area inside the image")
    return box


def box_mask(box, shape, *, inset_fraction=0.05):
    if not 0 <= inset_fraction < 0.5:
        raise ValueError("inset_fraction must be in [0, 0.5)")
    x1, y1, x2, y2 = clip_box(box, shape)
    dx, dy = (max(1, int(np.ceil(n * inset_fraction))) if inset_fraction else 0
              for n in (x2 - x1, y2 - y1))
    bounds = [int(np.ceil(x1)) + dx, int(np.ceil(y1)) + dy,
              int(np.floor(x2)) - dx, int(np.floor(y2)) - dy]
    mask = np.zeros(shape[:2], dtype=bool)
    a, b, c, d = bounds
    if c > a and d > b:
        mask[b:d, a:c] = True
    return mask, bounds


def depth_statistics(depth, mask, *, min_samples=25, min_coverage=0.5):
    depth = np.asarray(depth)
    mask = np.asarray(mask)
    if depth.ndim != 2 or mask.shape != depth.shape or mask.dtype != bool:
        raise ValueError("depth must be HxW and mask must be an aligned boolean array")
    valid = mask & np.isfinite(depth) & (depth > 0)
    count = int(valid.sum())
    coverage = count / int(mask.sum()) if mask.any() else 0.0
    if count < min_samples or coverage < min_coverage:
        raise InsufficientDepthError(f"Only {count} valid pixels; coverage={coverage:.3f}")
    return {
        "front_surface_distance_m": float(np.percentile(depth[valid], 10)),
        "valid_depth_count": count,
        "valid_depth_coverage": float(coverage),
    }, valid


def backproject(depth, valid_mask, intrinsics):
    k = validate_intrinsics(intrinsics)
    v, u = np.nonzero(valid_mask)
    z = np.asarray(depth)[v, u].astype(np.float64)
    return np.column_stack(((u + k["pixel_origin"] - k["cx"]) * z / k["fx"],
                            (v + k["pixel_origin"] - k["cy"]) * z / k["fy"], z))
