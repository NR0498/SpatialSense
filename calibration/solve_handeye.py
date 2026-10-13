"""Eye-to-hand: solve base_from_camera using inverted gripper-to-base poses."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def transform(rotation, translation):
    value = np.eye(4)
    value[:3, :3] = np.asarray(rotation).reshape(3, 3)
    value[:3, 3] = np.asarray(translation).reshape(3)
    return value


def validate_transform(value):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (4, 4) or not np.isfinite(value).all():
        raise ValueError('Expected finite 4x4 homogeneous transform')
    if not np.allclose(value[3], [0, 0, 0, 1], atol=1e-7):
        raise ValueError('Invalid homogeneous last row')
    r = value[:3, :3]
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(r), 1, atol=1e-5):
        raise ValueError('Rotation must be orthonormal with determinant +1')
    return value


def inverse(value):
    value = validate_transform(value)
    r = value[:3, :3].T
    return transform(r, -r @ value[:3, 3])


def solve_eye_to_hand(gripper_to_base, target_to_camera):
    """Inputs ^bT_g and ^cT_t in meters; output ^bT_c, optical camera -> base.

    OpenCV's nominal eye-in-hand gripper2base arguments receive ^gT_b here.
    Then ^gT_b @ ^bT_c @ ^cT_t is the constant gripper_from_target.
    Target/gripper mounting is unknown to this solver. No simulator truth enters it.
    """
    if len(gripper_to_base) != len(target_to_camera) or len(gripper_to_base) < 3:
        raise ValueError('Need at least three paired poses')
    grips = [validate_transform(v) for v in gripper_to_base]
    targets = [validate_transform(v) for v in target_to_camera]
    motions = np.array([cv2.Rodrigues(grips[0][:3, :3].T @ g[:3, :3])[0].ravel() for g in grips[1:]])
    singular = np.linalg.svd(motions, compute_uv=False)
    if len(singular) < 2 or singular[1] < 1e-3:
        raise ValueError('Insufficient rotational variety: need nonparallel rotation axes')
    inverted = [inverse(g) for g in grips]
    rotation, translation = cv2.calibrateHandEye(
        [g[:3, :3] for g in inverted], [g[:3, 3] for g in inverted],
        [t[:3, :3] for t in targets], [t[:3, 3] for t in targets],
        method=cv2.CALIB_HAND_EYE_PARK,
    )
    result = validate_transform(transform(rotation, translation))
    return result


def consistency_metrics(gripper_to_base, target_to_camera, base_from_camera):
    """In-sample rigid-mount closure scatter; needs no known marker mounting pose."""
    mounts = np.array([inverse(g) @ base_from_camera @ validate_transform(t)
                       for g, t in zip(gripper_to_base, target_to_camera)])
    u, _, vt = np.linalg.svd(mounts[:, :3, :3].sum(axis=0))
    correction = np.diag([1, 1, np.linalg.det(u @ vt)])
    mean_mount = transform(u @ correction @ vt, mounts[:, :3, 3].mean(axis=0))
    center_errors = np.linalg.norm(mounts[:, :3, 3] - mean_mount[:3, 3], axis=1)
    angles = [np.rad2deg(np.linalg.norm(cv2.Rodrigues(mean_mount[:3, :3].T @ m[:3, :3])[0])) for m in mounts]
    return {'mean_marker_center_consistency_error_cm': float(100 * np.mean(center_errors)),
            'mean_marker_orientation_consistency_error_deg': float(np.mean(angles)),
            'estimated_gripper_from_marker': mean_mount.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('samples', type=Path, help='JSON with gripper_to_base and target_to_camera lists')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.samples.read_text())
    result = solve_eye_to_hand(data['gripper_to_base'], data['target_to_camera'])
    metrics = consistency_metrics(data['gripper_to_base'], data['target_to_camera'], result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump({'base_from_camera': result.tolist(), 'translation_units': 'meters', 'metrics': metrics,
                   'method': 'OpenCV PARK, inverted gripper-to-base inputs'}, stream, indent=2)
        stream.write('\n')
    print('base_from_camera (camera optical -> robot base; translation meters):')
    print(result)
    print('Mean 3D marker-center consistency error (cm):', metrics['mean_marker_center_consistency_error_cm'])


if __name__ == '__main__':
    main()
