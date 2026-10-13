"""Render a gripper-mounted ArUco board at 12 real articulated SO-101 poses."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np
import pybullet as p
from PIL import Image

from calibration.solve_handeye import consistency_metrics, inverse, solve_eye_to_hand, transform
from .scene import Camera, TabletopScene, load_camera_config


def bullet_transform(position, quaternion):
    return transform(p.getMatrixFromQuaternion(quaternion), position)


def base_root_world(scene):
    # Bullet's base state is the inertial/COM frame; remove the URDF inertial offset.
    com = bullet_transform(*p.getBasePositionAndOrientation(scene.robot, physicsClientId=scene.client))
    dynamics = p.getDynamicsInfo(scene.robot, -1, physicsClientId=scene.client)
    return com @ inverse(bullet_transform(dynamics[3], dynamics[4]))


def tip_world(scene, link):
    state = p.getLinkState(scene.robot, link, computeForwardKinematics=True, physicsClientId=scene.client)
    return bullet_transform(state[4], state[5])  # world LINK frame, not link COM


def marker_corners(size):
    h = size / 2
    # Required IPPE_SQUARE order: top-left, top-right, bottom-right, bottom-left.
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)


def attach_marker(scene, link, output, size=0.07, marker_id=7):
    """A rigid textured board; its tip-to-marker transform never changes."""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    pixels, margin = 480, 60
    marker = cv2.aruco.generateImageMarker(dictionary, marker_id, pixels)
    texture = cv2.copyMakeBorder(marker, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=255)
    cv2.imwrite(str(output / 'marker.png'), texture)
    half = size * (pixels + 2 * margin) / pixels / 2
    # OBJ UVs make marker +X right, +Y up; the white quiet zone is outside size.
    obj = '\n'.join([
        f'v {-half} {half} 0', f'v {half} {half} 0', f'v {half} {-half} 0', f'v {-half} {-half} 0',
        'vt 0 1', 'vt 1 1', 'vt 1 0', 'vt 0 0', 'vn 0 0 1',
        'f 1/1/1 3/3/1 2/2/1', 'f 1/1/1 4/4/1 3/3/1',
    ]) + '\n'
    (output / 'marker.obj').write_text(obj)
    visual = p.createVisualShape(p.GEOM_MESH, fileName=str(output / 'marker.obj'),
                                 rgbaColor=[1, 1, 1, 1], physicsClientId=scene.client)
    board = p.createMultiBody(0, -1, visual, physicsClientId=scene.client)
    texture_id = p.loadTexture(str(output / 'marker.png'), physicsClientId=scene.client)
    p.changeVisualShape(board, -1, textureUniqueId=texture_id, physicsClientId=scene.client)
    # Orient once toward the camera at zero pose; do NOT billboard it at each pose.
    initial = tip_world(scene, link)
    camera_world_rotation = inverse(scene.camera.world_to_camera_matrix())[:3, :3]
    rotation = initial[:3, :3].T @ camera_world_rotation @ np.diag([1, -1, -1])
    mounting = transform(rotation, [0, 0, 0.045])
    return board, mounting, dictionary


def update_marker(scene, board, world_from_marker):
    rotation = world_from_marker[:3, :3]
    # Convert matrix through OpenCV axis-angle, then Bullet's quaternion helper.
    rv = cv2.Rodrigues(rotation)[0].ravel()
    angle = np.linalg.norm(rv)
    quat = p.getQuaternionFromAxisAngle((rv / angle).tolist(), float(angle)) if angle > 1e-12 else (0, 0, 0, 1)
    p.resetBasePositionAndOrientation(board, world_from_marker[:3, 3], quat, physicsClientId=scene.client)


def detect_marker(rgb, dictionary, marker_id, size, k):
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, parameters)
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    if ids is None or marker_id not in ids.ravel():
        return None
    image_points = corners[int(np.where(ids.ravel() == marker_id)[0][0])].reshape(4, 2).astype(np.float64)
    success, rvec, tvec = cv2.solvePnP(marker_corners(size), image_points, k, np.zeros(5), flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not success or tvec[2, 0] <= 0:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(marker_corners(size), image_points, k, np.zeros(5), rvec, tvec)
    projected = cv2.projectPoints(marker_corners(size), rvec, tvec, k, np.zeros(5))[0].reshape(4, 2)
    error = float(np.linalg.norm(projected - image_points, axis=1).mean())
    return transform(cv2.Rodrigues(rvec)[0], tvec), image_points, error


def calibration_metrics(estimate, samples, mounting, camera_truth, k, size):
    errors_cm, pixels = [], []
    corners = marker_corners(size)
    homogeneous = np.c_[corners, np.ones(4)].T
    for sample in samples:
        grip = np.asarray(sample['gripper_to_base'])
        observed = np.asarray(sample['target_to_camera'])
        expected_base = grip @ mounting
        observed_base = estimate @ observed
        errors_cm.extend((100 * np.linalg.norm((observed_base @ homogeneous - expected_base @ homogeneous)[:3], axis=0)).tolist())
        predicted_camera = inverse(estimate) @ expected_base
        projected = cv2.projectPoints(corners, cv2.Rodrigues(predicted_camera[:3, :3])[0],
                                      predicted_camera[:3, 3], k, np.zeros(5))[0].reshape(4, 2)
        pixels.extend(np.linalg.norm(projected - sample['corners_px'], axis=1).tolist())
    rotation_error = np.linalg.norm(cv2.Rodrigues(estimate[:3, :3].T @ camera_truth[:3, :3])[0])
    return {
        'mean_corner_alignment_error_cm': float(np.mean(errors_cm)),
        'mean_calibrated_reprojection_error_px': float(np.mean(pixels)),
        'mean_individual_pnp_reprojection_error_px': float(np.mean([s['pnp_error_px'] for s in samples])),
        'camera_translation_error_cm': float(100 * np.linalg.norm(estimate[:3, 3] - camera_truth[:3, 3])),
        'camera_rotation_error_deg': float(np.rad2deg(rotation_error)),
        'evaluation_note': 'In-sample errors; known simulation mount/camera used only to evaluate, not solve.',
    }


def load_validation_source(source, camera, size):
    """Load an existing calibration for evaluation; never solve or alter it."""
    source = Path(source)
    result = json.loads((source / 'result.json').read_text())
    data = json.loads((source / 'samples.json').read_text())
    canonical = lambda c: json.loads(json.dumps(asdict(c)))
    if canonical(Camera(**data['camera'])) != canonical(camera):
        raise ValueError('Validation camera must match the calibration camera exactly')
    if not np.isclose(data['marker_size_m'], size):
        raise ValueError('Validation marker size must match calibration')
    return result, data


def run(output, camera, count=12, seed=42, size=0.07, validation_from=None):
    training_result, training_data = load_validation_source(validation_from, camera, size) if validation_from else (None, None)
    output.mkdir(parents=True, exist_ok=False)
    samples, audit = [], []
    rng = np.random.default_rng(seed)
    k_values = camera.intrinsics()
    k = np.array([[k_values['fx'], 0, k_values['cx']], [0, k_values['fy'], k_values['cy']], [0, 0, 1.]])
    with TabletopScene(camera) as scene:
        link = next(j for j in range(p.getNumJoints(scene.robot, physicsClientId=scene.client))
                    if p.getJointInfo(scene.robot, j, physicsClientId=scene.client)[12] == b'gripper_frame_link')
        base_world = base_root_world(scene)
        board, mounting, dictionary = attach_marker(scene, link, output, size)
        if training_result is not None and not np.allclose(mounting, training_result['gripper_from_marker'], atol=1e-7):
            raise ValueError('Validation must use the same rigid marker mount')
        active = [scene.joints[name] for name in ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll']]
        # Deterministic articulated joint configurations, not teleported free-floating tips.
        for attempt in range(500):
            q = rng.uniform([-0.70, -0.65, -0.70, -0.65, -0.95], [0.70, 0.65, 0.70, 0.65, 0.95])
            for joint, value in zip(active, q):
                p.resetJointState(scene.robot, joint, float(value), physicsClientId=scene.client)
            world_tip = tip_world(scene, link)
            world_marker = world_tip @ mounting
            record = {'attempt': attempt, 'joint_positions_rad': q.tolist()}
            if world_tip[2, 3] < scene.table_height + 0.10 or world_marker[2, 3] < scene.table_height + 0.10:
                audit.append(dict(record, status='below_workspace'))
                continue
            p.performCollisionDetection(physicsClientId=scene.client)
            if p.getContactPoints(scene.robot, scene.table, physicsClientId=scene.client):
                audit.append(dict(record, status='arm_table_contact'))
                continue
            grip_base = inverse(base_world) @ world_tip
            if training_data is not None:
                old_samples = training_data['samples']
                position_gap = min(np.linalg.norm(grip_base[:3, 3] - np.asarray(s['gripper_to_base'])[:3, 3]) for s in old_samples)
                joint_gap = min(np.linalg.norm(q - np.asarray(s['joint_positions_rad'])) for s in old_samples)
                if position_gap < 0.025 or joint_gap < 0.10:
                    audit.append(dict(record, status='too_close_to_training', position_gap_m=float(position_gap), joint_gap_rad=float(joint_gap)))
                    continue
            if samples:
                distances = [np.linalg.norm(grip_base[:3, 3] - np.asarray(s['gripper_to_base'])[:3, 3]) for s in samples]
                if min(distances) < 0.025:
                    audit.append(dict(record, status='too_close_to_prior_pose'))
                    continue
            update_marker(scene, board, world_marker)
            rgb = scene.render_rgb()
            detected = detect_marker(rgb, dictionary, 7, size, k)
            if detected is None:
                audit.append(dict(record, status='marker_not_detected'))
                continue
            observed, corners, pnp_error = detected
            tilt = float(np.rad2deg(np.arccos(np.clip(-observed[2, 2], -1, 1))))
            # Nearly frontal squares have ambiguous/noisy planar PnP rotation.
            # Select by observed image pose/quality, never calibration truth error.
            if not 15 <= tilt <= 65 or pnp_error > 0.5:
                audit.append(dict(record, status='pnp_view_quality', tilt_deg=tilt, pnp_error_px=pnp_error))
                continue
            index = len(samples)
            Image.fromarray(rgb).save(output / f'pose-{index:02d}.png')
            samples.append(dict(record, gripper_to_base=grip_base.tolist(), target_to_camera=observed.tolist(),
                                corners_px=corners.tolist(), pnp_error_px=pnp_error, marker_tilt_deg=tilt))
            audit.append(dict(record, status='accepted', sample=index))
            print(f'Captured pose {index+1}/{count}; PnP reprojection {pnp_error:.3f} px', flush=True)
            if len(samples) == count:
                break
        data = {'camera': asdict(camera), 'camera_matrix': k.tolist(), 'distortion': [0.] * 5,
                'marker_size_m': size, 'marker_id': 7, 'dictionary': 'DICT_4X4_50', 'seed': seed,
                'units': 'meters', 'samples': samples, 'attempts': audit,
                'gripper_to_base': [s['gripper_to_base'] for s in samples],
                'target_to_camera': [s['target_to_camera'] for s in samples]}
        (output / 'samples.json').write_text(json.dumps(data, indent=2) + '\n')
        if len(samples) != count:
            raise RuntimeError(f'Only detected {len(samples)}/{count} poses; audit saved')
        estimate = np.asarray(training_result['base_from_camera']) if training_result is not None else solve_eye_to_hand(
            data['gripper_to_base'], data['target_to_camera'])
        truth = inverse(base_world) @ inverse(camera.world_to_camera_matrix())
        metrics = calibration_metrics(estimate, samples, mounting, truth, k, size)
        if training_result is None:
            metrics.update(consistency_metrics(data['gripper_to_base'], data['target_to_camera'], estimate))
        else:
            metrics['evaluation_note'] = 'Held-out simulated poses; fixed source extrinsics, no recalibration. Known mount/camera only evaluate.'
            data['validation_from'] = str(validation_from)
            data['source_seed'] = training_data['seed']
            (output / 'samples.json').write_text(json.dumps(data, indent=2) + '\n')
        grips = np.array(data['gripper_to_base'])
        motions = np.array([cv2.Rodrigues(grips[0, :3, :3].T @ g[:3, :3])[0].ravel() for g in grips[1:]])
        metrics['relative_rotation_singular_values_rad'] = np.linalg.svd(motions, compute_uv=False).tolist()
        metrics['gripper_position_span_cm'] = (100 * np.ptp(grips[:, :3, 3], axis=0)).tolist()
        result = dict(base_from_camera=estimate.tolist(), true_base_from_camera=truth.tolist(),
                      gripper_from_marker=mounting.tolist(), metrics=metrics, method='OpenCV PARK; inverted gripper-to-base',
                      pose_count=count, opencv_version=cv2.__version__, mount_status='Fixed external camera confirmed; physical pose/intrinsics pending')
        if validation_from is not None:
            import hashlib
            result.update(validation_from=str(validation_from), calibration_refit=False,
                          source_result_sha256=hashlib.sha256((Path(validation_from) / 'result.json').read_bytes()).hexdigest())
        (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        print('base_from_camera (optical camera -> robot base; translation meters):\n', estimate)
        print('Mean 3D corner alignment error (cm):', metrics['mean_corner_alignment_error_cm'])
        print('Mean image reprojection error (pixels):', metrics['mean_calibrated_reprojection_error_px'])
        print(json.dumps(metrics, indent=2))
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('control/sim/runs/handeye-01'))
    parser.add_argument('--width', type=int, default=1280)
    parser.add_argument('--height', type=int, default=960)
    parser.add_argument('--fov', type=float, default=Camera.fov)
    parser.add_argument('--eye', type=float, nargs=3, default=Camera.eye)
    parser.add_argument('--target', type=float, nargs=3, default=Camera.target)
    parser.add_argument('--camera-config', type=Path, help='JSON profile, overrides camera CLI settings')
    parser.add_argument('--validate-from', type=Path, help='Evaluate existing calibration on new poses; never refit')
    parser.add_argument('--seed', type=int, help='Capture RNG seed (42 for fitting; 73 for held-out validation)')
    args = parser.parse_args()
    if args.validate_from:
        camera = Camera(**json.loads((args.validate_from / 'samples.json').read_text())['camera'])
        if args.camera_config:
            camera = load_camera_config(args.camera_config)
    else:
        camera = load_camera_config(args.camera_config) if args.camera_config else Camera(
            width=args.width, height=args.height, fov=args.fov, eye=tuple(args.eye), target=tuple(args.target))
    seed = args.seed if args.seed is not None else (73 if args.validate_from else 42)
    run(args.output, camera, seed=seed, validation_from=args.validate_from)


if __name__ == '__main__':
    main()
