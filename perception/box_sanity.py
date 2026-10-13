"""Optional detection-size plausibility checks, before segmentation or XYZ."""
from dataclasses import dataclass
import numpy as np
from .geometry import clip_box, validate_intrinsics


@dataclass(frozen=True)
class BoxSanityConfig:
    max_image_area_fraction: float = 0.10
    expected_size_m: float | None = None
    max_projected_area_ratio: float = 6.0
    min_depth_samples: int = 25
    min_depth_coverage: float = 0.5

    def __post_init__(self):
        if not np.isfinite(self.max_image_area_fraction) or not 0 < self.max_image_area_fraction <= 1:
            raise ValueError('max_image_area_fraction must be in (0, 1]')
        if self.expected_size_m is not None and (not np.isfinite(self.expected_size_m) or self.expected_size_m <= 0):
            raise ValueError('expected_size_m must be positive finite meters')
        if not np.isfinite(self.max_projected_area_ratio) or self.max_projected_area_ratio < 1:
            raise ValueError('max_projected_area_ratio must be finite and >= 1')
        if not isinstance(self.min_depth_samples, int) or self.min_depth_samples < 1:
            raise ValueError('min_depth_samples must be a positive integer')
        if not np.isfinite(self.min_depth_coverage) or not 0 < self.min_depth_coverage <= 1:
            raise ValueError('min_depth_coverage must be in (0, 1]')


def check_box_sanity(box, image_shape, intrinsics, config, aligned_depth=None):
    """Check a selected box without detector truth, SAM or back-projection.

    expected_size_m is an approximate frontal linear size, not an exact bounding
    diameter. The ratio allowance accommodates cube orientation and loose boxes.
    p10 box depth is conservative: nearer depth permits a larger projected box.
    Missing/unreliable depth requests review rather than silently passing the
    physical-size check. No learned depth is invoked for this gate.
    """
    if not isinstance(config, BoxSanityConfig):
        raise TypeError('box_sanity must be a BoxSanityConfig')
    k = validate_intrinsics(intrinsics)
    x1, y1, x2, y2 = clip_box(box, image_shape)
    h, w = image_shape[:2]
    area = float((x2-x1)*(y2-y1))
    fraction = area/(h*w)
    result = dict(status='accepted', reason='size_plausible', box_area_px2=area,
                  image_area_fraction=fraction,
                  max_image_area_fraction=config.max_image_area_fraction)
    if fraction > config.max_image_area_fraction:
        return dict(result, status='rejected', reason='image_area_exceeded')
    if config.expected_size_m is None:
        return dict(result, reason='image_area_only')
    if aligned_depth is None:
        return dict(result, status='review_required', reason='aligned_depth_required')
    depth = np.asarray(aligned_depth)
    if depth.shape != (h, w) or not np.issubdtype(depth.dtype, np.floating):
        raise ValueError('Sanity-check depth must be aligned floating-point HxW optical Z in meters')
    region = depth[int(np.floor(y1)):int(np.ceil(y2)), int(np.floor(x1)):int(np.ceil(x2))]
    valid = region[np.isfinite(region) & (region > 0)]
    coverage = valid.size/region.size if region.size else 0.
    result.update(valid_box_depth_count=int(valid.size), valid_box_depth_coverage=coverage)
    if valid.size < config.min_depth_samples or coverage < config.min_depth_coverage:
        return dict(result, status='review_required', reason='insufficient_box_depth')
    z = float(np.percentile(valid.astype(np.float64), 10))
    expected_area = k['fx']*k['fy']*(config.expected_size_m/z)**2
    ratio = area/expected_area
    result.update(reference_depth_m=z, depth_statistic='p10_positive_finite_box_depth',
                  expected_size_m=config.expected_size_m, expected_frontal_area_px2=expected_area,
                  projected_area_ratio=ratio, max_projected_area_ratio=config.max_projected_area_ratio)
    if ratio > config.max_projected_area_ratio:
        return dict(result, status='rejected', reason='projected_area_exceeded')
    return result
