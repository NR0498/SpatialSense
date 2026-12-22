"""Unknown-size top-down grasp proposals from observed RGB-D geometry.

No shape catalog, simulator body IDs, true centers or object dimensions enter
this estimator. Proposals assume a rigid object resting on a horizontal table.
Visible extents are lower bounds; hidden geometry is not reconstructed/certified.
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, label
from scipy.spatial import ConvexHull, QhullError

from calibration.solve_handeye import validate_transform
from .geometry import validate_intrinsics


@dataclass(frozen=True)
class GraspConfig:
    min_points: int = 60
    min_depth_coverage: float = 0.9
    max_opening_m: float = 0.07
    min_width_m: float = 0.008
    uncertainty_margin_m: float = 0.004
    finger_clearance_m: float = 0.006
    insertion_m: float = 0.015
    max_object_height_m: float = 0.15

    def __post_init__(self):
        values = [self.max_opening_m, self.min_width_m, self.uncertainty_margin_m,
                  self.finger_clearance_m, self.insertion_m, self.max_object_height_m]
        if not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError("Grasp dimensions must be positive finite meters")
        if self.min_points < 3 or not 0 < self.min_depth_coverage <= 1:
            raise ValueError("Invalid point count or depth coverage")


def masked_cloud(depth_m, mask, intrinsics, base_from_camera):
    depth, mask = np.asarray(depth_m), np.asarray(mask)
    k = validate_intrinsics(intrinsics)
    t = validate_transform(base_from_camera)
    if depth.ndim != 2 or mask.shape != depth.shape or mask.dtype != bool:
        raise ValueError("Need an aligned HxW depth and boolean mask")
    if not np.issubdtype(depth.dtype, np.floating):
        raise ValueError("Depth must be floating-point optical Z in meters")
    valid = mask & np.isfinite(depth) & (depth > 0)
    v, u = np.nonzero(valid)
    z = depth[valid].astype(float)
    origin = k.get("pixel_origin", 0)
    camera = np.column_stack(((u + origin - k["cx"]) * z / k["fx"],
                              (v + origin - k["cy"]) * z / k["fy"], z))
    return camera @ t[:3, :3].T + t[:3, 3]


def estimate_grasps(depth_m, mask, intrinsics, base_from_camera, *, table_z_m,
                    workspace_xy, config=GraspConfig()):
    """Rank candidate poses in base coordinates; return rejection reasons too.

    pose axes: x=jaw closing direction, z=tool approach (down), y=z cross x.
    TCP is the calibrated contact reference, not the object's full center.
    """
    if not np.isfinite(table_z_m):
        raise ValueError("Measured table height in base coordinates is required")
    bounds = np.asarray(workspace_xy, float)
    if bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 1] <= bounds[:, 0]):
        raise ValueError("workspace_xy must be [[xmin,xmax],[ymin,ymax]]")
    mask = np.asarray(mask)
    depth = np.asarray(depth_m)
    # Validate grids/types even for empty masks.
    masked_cloud(depth, mask, intrinsics, base_from_camera)
    result = dict(status="rejected", reason=None, candidates=[], units="meters",
                  assumptions="rigid supported object; horizontal table; visible geometry only",
                  hidden_geometry_verified=False)
    if not mask.any():
        return dict(result, reason="empty_mask")
    components, count = label(mask)
    sizes = np.bincount(components.ravel()); sizes[0] = 0
    if count > 1 and sizes.max() / mask.sum() < .85:
        return dict(result, reason="disconnected_or_ambiguous_mask")
    mask = components == int(np.argmax(sizes))
    if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        return dict(result, reason="object_silhouette_cut_by_image_boundary")
    coverage = float((np.isfinite(depth[mask]) & (depth[mask] > 0)).mean())
    result["valid_depth_coverage"] = coverage
    if coverage < config.min_depth_coverage:
        return dict(result, reason="insufficient_target_depth")
    ring = binary_dilation(mask, iterations=2) & ~mask
    _, nearest = distance_transform_edt(~mask, return_indices=True)
    inner_depth = depth[nearest[0], nearest[1]]
    valid_ring = ring & np.isfinite(depth) & (depth > 0) & np.isfinite(inner_depth) & (inner_depth > 0)
    occluded = valid_ring & (depth < inner_depth-.015)
    fraction = float(occluded.sum()/max(1, valid_ring.sum()))
    result["nearer_boundary_fraction"] = fraction
    if fraction > .1:
        return dict(result, reason="foreground_occlusion_invalidates_full_silhouette_bound")
    cloud = masked_cloud(depth, binary_erosion(mask), intrinsics, base_from_camera)
    cloud = cloud[cloud[:, 2] > table_z_m + .003]
    result["point_count"] = len(cloud)
    if len(cloud) < config.min_points:
        return dict(result, reason="insufficient_object_points_above_table")
    top = float(np.percentile(cloud[:, 2], 98))
    height = top - table_z_m
    result.update(observed_top_z_m=top, estimated_height_m=height)
    if height > config.max_object_height_m or height < 2 * config.finger_clearance_m:
        return dict(result, reason="object_height_outside_grasp_limits")
    # Erosion stabilizes interior height, but using it for width shrinks a small
    # object by several millimeters. Use valid full-mask extents for opening.
    extent_cloud = masked_cloud(depth, mask, intrinsics, base_from_camera)
    extent_cloud = extent_cloud[(extent_cloud[:, 2] > table_z_m+.003) &
                                (extent_cloud[:, 2] <= top+.004)]
    lower, upper = np.percentile(extent_cloud[:, :2], [1, 99], axis=0)
    if np.any(lower < bounds[:, 0]) or np.any(upper > bounds[:, 1]):
        return dict(result, reason="object_outside_workspace")
    # Include the top layer to avoid centering a grasp on the nearest side face.
    footprint = cloud[cloud[:, 2] >= top - max(.004, height * .15), :2]
    if len(footprint) < 20:
        return dict(result, reason="insufficient_visible_top_surface")
    try:
        hull = ConvexHull(footprint)
        points = footprint[hull.vertices]
    except QhullError:
        return dict(result, reason="degenerate_visible_footprint")
    grasp_z = max(table_z_m + config.finger_clearance_m,
                  top - min(config.insertion_m, height * .45))
    # A masked depth cloud sees only the front of a rounded object. Bound hidden
    # width by intersecting its complete silhouette cone with the support-to-top
    # slab. This is shape-independent, but assumes an unoccluded full silhouette.
    boundary = mask & ~binary_erosion(mask)
    v, u = np.nonzero(boundary)
    k = validate_intrinsics(intrinsics)
    origin = k.get("pixel_origin", 0)
    corners = np.concatenate([np.column_stack((u+du+origin, v+dv+origin))
                               for du, dv in ((-.5,-.5),(-.5,.5),(.5,-.5),(.5,.5))])
    camera_rays = np.column_stack(((corners[:, 0]-k["cx"])/k["fx"],
                                  (corners[:, 1]-k["cy"])/k["fy"], np.ones(len(corners))))
    transform = np.asarray(base_from_camera)
    rays = camera_rays @ transform[:3, :3].T
    camera_origin = transform[:3, 3]
    if np.any(rays[:, 2] >= -1e-5):
        return dict(result, reason="silhouette_rays_do_not_intersect_support")
    def at_height(z):
        distance = (z-camera_origin[2])/rays[:, 2]
        if np.any(distance <= 0):
            raise ValueError("Camera must be above observed object and support plane")
        return camera_origin + distance[:, None]*rays
    volume = np.concatenate((at_height(table_z_m), at_height(top+config.uncertainty_margin_m)))
    # Anchor XY at the support-to-top midpoint to avoid shifting a rounded
    # object's grasp toward the camera when the finger TCP lies above midheight.
    # This is a support assumption, not a recovered volumetric object center.
    grasp_slice = at_height(table_z_m+height/2)
    center = (grasp_slice[:, :2].min(axis=0)+grasp_slice[:, :2].max(axis=0))/2
    result["width_model"] = "full silhouette cone bounded by table and observed top; unoccluded silhouette assumed"
    result["full_silhouette_verified"] = False
    result["xy_anchor_model"] = "silhouette slice at observed height midpoint; not full center reconstruction"
    result["support_volume_bounds_base_m"] = [volume.min(axis=0).tolist(), volume.max(axis=0).tolist()]
    # PCA adds shape-adapted angles to the fixed yaw search without a shape label.
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(footprint.T))
    axis = eigenvectors[:, np.argmax(eigenvalues)]
    principal = np.arctan2(axis[1], axis[0])
    angles = np.unique(np.round(np.mod(np.r_[np.arange(12)*np.pi/12,
                                                      principal, principal+np.pi/2], np.pi), 6))
    candidates = []
    for angle in angles:
        x = np.array([np.cos(angle), np.sin(angle)])
        y = np.array([-x[1], x[0]])
        projection = (extent_cloud[:, :2]-center) @ x
        width = float(np.diff(np.percentile(projection, [1, 99]))[0])
        bound = float(np.ptp((volume[:, :2]-center) @ x))
        opening = max(width, bound) + 2 * config.uncertainty_margin_m
        if width < config.min_width_m or opening > config.max_opening_m:
            continue
        # A broad top surface is required; a thin visible strip is not full geometry.
        span_y = float(np.ptp((points - center) @ y))
        if span_y < config.min_width_m or hull.volume < width * span_y * .25:
            continue
        pose = np.eye(4)
        pose[:3, 0] = [*x, 0]
        pose[:3, 2] = [0, 0, -1]
        pose[:3, 1] = np.cross(pose[:3, 2], pose[:3, 0])
        pose[:3, 3] = [*center, grasp_z]
        candidates.append(dict(base_from_tcp=pose.tolist(), opening_m=opening,
                               observed_width_m=width, conservative_width_bound_m=bound, yaw_rad=float(angle),
                               tcp_to_support_m=grasp_z-table_z_m,
                               rank_score=float(coverage - opening/config.max_opening_m*.2),
                               contact_model="visible-footprint heuristic; antipodal contacts unverified"))
    candidates.sort(key=lambda item: -item["rank_score"])
    return dict(result, status="ok" if candidates else "rejected",
                reason="visible_geometry_candidates" if candidates else "no_gripper_width_candidate",
                candidates=candidates)
