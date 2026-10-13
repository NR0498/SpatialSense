import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from calibration.solve_handeye import inverse, solve_eye_to_hand, transform
from control.sim.calibrate_handeye import detect_marker, load_validation_source, marker_corners
from control.sim.predict_scene import predicted_target_world
from control.sim.scene import Camera, load_camera_config


def test_eye_to_hand_recovers_known_pose_and_mount_without_truth_inputs():
    rng = np.random.default_rng(71)
    camera = transform(cv2.Rodrigues(np.array([0.4, -0.7, 0.2]))[0], [0.7, -0.4, 0.8])
    mount = transform(cv2.Rodrigues(np.array([0.2, 0.1, -0.3]))[0], [0.01, 0.02, 0.07])
    grips = [transform(cv2.Rodrigues(rng.uniform(-0.9, 0.9, 3))[0], rng.uniform(-0.3, 0.3, 3)) for _ in range(12)]
    targets = [inverse(camera) @ grip @ mount for grip in grips]
    actual = solve_eye_to_hand(grips, targets)
    np.testing.assert_allclose(actual, camera, atol=1e-9)
    for grip, target in zip(grips, targets):
        np.testing.assert_allclose(inverse(grip) @ actual @ target, mount, atol=1e-9)


def test_degenerate_rotation_and_bad_pairs_rejected():
    grips = [transform(cv2.Rodrigues(np.array([0, 0, angle], dtype=float))[0], [angle, 0, 0]) for angle in [0, 0.3, 0.7, 1]]
    with pytest.raises(ValueError, match='rotational variety'):
        solve_eye_to_hand(grips, [np.eye(4)] * 4)
    with pytest.raises(ValueError, match='paired'):
        solve_eye_to_hand(grips, [np.eye(4)] * 3)


def test_aruco_detection_and_pnp_on_independent_projected_image():
    # Analytic perspective-warp fixture tests detection, corner order and PnP;
    # rendered articulated-pose evidence is validated by the CLI separately.
    k = np.array([[900., 0, 400], [0, 900, 300], [0, 0, 1]])
    size = 0.08
    rotation = cv2.Rodrigues(np.array([np.pi - 0.3, 0.2, 0.1]))[0]
    truth = transform(rotation, [0.03, 0.02, 0.6])
    projected = cv2.projectPoints(marker_corners(size), cv2.Rodrigues(rotation)[0], truth[:3, 3], k, np.zeros(5))[0].reshape(4, 2)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker = cv2.aruco.generateImageMarker(dictionary, 7, 400)
    warp = cv2.getPerspectiveTransform(np.array([[0, 0], [399, 0], [399, 399], [0, 399]], np.float32), projected.astype(np.float32))
    image = cv2.warpPerspective(marker, warp, (800, 600), borderValue=255)
    result = detect_marker(cv2.cvtColor(image, cv2.COLOR_GRAY2RGB), dictionary, 7, size, k)
    assert result is not None
    got, corners, error = result
    assert error < 0.5
    np.testing.assert_allclose(got[:3, 3], truth[:3, 3], atol=0.006)
    assert np.rad2deg(np.linalg.norm(cv2.Rodrigues(got[:3, :3].T @ rotation)[0])) < 3


def test_measured_intrinsics_projection_and_example_profile(tmp_path):
    profile = tmp_path / 'camera.json'
    profile.write_text(json.dumps({'camera': {'width': 640, 'height': 400},
                                  'intrinsics': {'fx': 510, 'fy': 520, 'cx': 310, 'cy': 190},
                                  'distortion': [0, 0, 0, 0, 0]}))
    camera = load_camera_config(profile)
    assert camera.intrinsics()['fx'] == 510
    projection = np.array(camera.projection_matrix()).reshape(4, 4, order='F')
    np.testing.assert_allclose(projection[0, 0], 2*510/640)
    np.testing.assert_allclose(projection[1, 1], 2*520/400)
    np.testing.assert_allclose(projection[0, 2], 1-2*310/640, atol=1e-7)
    np.testing.assert_allclose(projection[1, 2], 2*190/400-1, atol=1e-7)
    example = load_camera_config(Path('control/sim/aurora930_pro.example.json'))
    assert (example.width, example.height) == (640, 400)


def test_validation_loads_fixed_transform_and_rejects_changed_camera(tmp_path):
    from dataclasses import asdict
    camera = Camera()
    known = transform(np.eye(3), [0.3, -0.5, 0.8])
    (tmp_path / 'result.json').write_text(json.dumps({'base_from_camera': known.tolist()}))
    (tmp_path / 'samples.json').write_text(json.dumps({'camera': asdict(camera), 'marker_size_m': 0.07}))
    result, _ = load_validation_source(tmp_path, camera, 0.07)
    np.testing.assert_array_equal(result['base_from_camera'], known)
    with pytest.raises(ValueError, match='camera'):
        load_validation_source(tmp_path, Camera(eye=(0.6, -0.75, 1.35)), 0.07)
    with pytest.raises(ValueError, match='marker size'):
        load_validation_source(tmp_path, camera, 0.1)


def test_model_target_uses_calibrated_camera_then_world_base_transform():
    base_camera = transform(cv2.Rodrigues(np.array([0., 0, np.pi/2]))[0], [0.1, 0.2, 0.3])
    world_base = transform(cv2.Rodrigues(np.array([np.pi/2, 0., 0]))[0], [1., 0., 0.])
    base, world = predicted_target_world([1., 2., 3.], base_camera, world_base)
    np.testing.assert_allclose(base, [-1.9, 1.2, 3.3], atol=1e-12)
    np.testing.assert_allclose(world, [-0.9, -3.3, 1.2], atol=1e-12)
