"""Run independently: python -m unittest discover -s tests -p test_sim_scene.py."""
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pybullet as p
from control.sim.scene import Camera, TabletopScene, depth_buffer_to_meters
from control.sim.compare_perception import compare_cube, QUERY, CUBE_BOX_SANITY


class SceneTests(unittest.TestCase):
    def test_metric_depth_analytic_conversion(self):
        # Independent encode/decode for distances spread across the clip range.
        near, far = 0.05, 8.0
        truth = np.array([near, 0.2, 1.0, 3.0, far])
        encoded = (far - near * far / truth) / (far - near)
        np.testing.assert_allclose(depth_buffer_to_meters(encoded, near, far), truth, rtol=1e-6)
        with self.assertRaises(ValueError):
            depth_buffer_to_meters([0.5], 1, 0.1)

    def test_optical_frame_and_rgbd_geometry(self):
        camera = Camera(width=640, height=480, near=0.05, far=6)
        np.testing.assert_allclose(camera.world_to_camera(camera.eye), 0, atol=2e-7)
        target = camera.world_to_camera(camera.target)
        np.testing.assert_allclose(target[:2], 0, atol=2e-7)
        self.assertGreater(target[2], 0)
        point = (0.2, 0.1, 0.8)
        np.testing.assert_allclose(camera.camera_to_world(camera.world_to_camera(point)), point, atol=1e-7)
        with TabletopScene(camera) as scene:
            cube = scene.spawn_cube((0.2, 0.1))
            scene.step()
            rgb, depth = scene.render_rgbd()
            self.assertEqual(depth.shape, rgb.shape[:2])
            self.assertEqual(depth.dtype, np.float32)
            self.assertTrue(np.isfinite(depth).all())
            self.assertGreaterEqual(float(depth.min()), camera.near)
            self.assertLessEqual(float(depth.max()), camera.far + 1e-5)
            center = camera.world_to_camera(p.getBasePositionAndOrientation(cube, physicsClientId=scene.client)[0])
            k = camera.intrinsics()
            u = round(center[0] / center[2] * k['fx'] + k['cx'])
            v = round(center[1] / center[2] * k['fy'] + k['cy'])
            ray = np.array([(u-k['cx'])/k['fx'], (v-k['cy'])/k['fy'], 1.0])
            hit = p.rayTest(camera.eye, camera.camera_to_world(ray * camera.far), physicsClientId=scene.client)[0]
            self.assertEqual(hit[0], cube)
            # Compare rendered optical Z against independent physics ray geometry;
            # allow subpixel rasterization differences, rather than assuming RGB-D is exact.
            self.assertAlmostEqual(float(depth[v, u]), camera.world_to_camera(hit[3])[2], delta=0.003)
            self.assertLess(float(depth[v, u]), center[2])

    def test_comparison_calls_existing_function_and_transforms_result(self):
        with TabletopScene(Camera(width=160, height=120)) as scene:
            cube = scene.spawn_cube((0.25, -0.1))
            scene.step()
            rgb, _ = scene.render_rgbd()
            world = p.getBasePositionAndOrientation(cube, physicsClientId=scene.client)[0]
            predicted = scene.camera.world_to_camera(world) + np.array([0.01, -0.02, 0.03])
            # This is an interface fixture, not a claimed real-model result.
            with patch('perception.localize.locate_object', return_value={
                'status': 'ok', 'position_camera_m': predicted.tolist()
            }) as locate:
                result = compare_cube(scene, cube, rgb)
                self.assertIs(locate.call_args.args[0], rgb)
                self.assertEqual(locate.call_args.args[1], 'a red cube.')
                self.assertEqual(result['detector_settings'], {
                    'processor_text': 'a red cube.', 'box_threshold': 0.35, 'text_threshold': 0.25})
                self.assertEqual(locate.call_args.kwargs, {'intrinsics': scene.camera.intrinsics(), 'target_mode': 'grasp-center', 'box_sanity': CUBE_BOX_SANITY})
            np.testing.assert_allclose(result['error_to_center_camera_m'], [0.01, -0.02, 0.03])
            self.assertAlmostEqual(result['distance_to_center_m'], np.sqrt(0.0014))
            with patch('perception.localize.locate_object', return_value={
                'status': 'no_detection', 'position_camera_m': None
            }):
                failure = compare_cube(scene, cube, rgb)
                self.assertNotIn('distance_to_center_m', failure)

    def test_assets_match_official_manifest(self):
        root = Path('control/sim/so101_urdf')
        manifest = json.loads((root / 'provenance.json').read_text())
        for name, record in manifest['files'].items():
            self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(), record['sha256'])

    def test_same_capture_depth_reaches_localization_and_backprojection(self):
        with TabletopScene(Camera(width=320, height=240)) as scene:
            cube = scene.spawn_cube()
            scene.step()
            rgb, depth = scene.render_rgbd()
            # Deterministic detector/mask fixture; the separate real-model run
            # verifies Grounding DINO/SAM. Geometry here uses actual rendered Z.
            mask = (rgb[:, :, 0] > 120) & (rgb[:, :, 1] < 60) & (rgb[:, :, 2] < 60)
            with patch('perception.localize.detect_objects', return_value=[{
                'object_name': QUERY, 'box_xyxy': [int(np.nonzero(mask)[1].min()), int(np.nonzero(mask)[0].min()),
                    int(np.nonzero(mask)[1].max()+1), int(np.nonzero(mask)[0].max()+1)], 'confidence': 0.9,
            }]), patch('perception.localize.segment_object', return_value={
                'mask': mask, 'mask_quality_score': 0.9,
            }), patch('perception.localize.get_depth', side_effect=AssertionError('Depth model called')) as model:
                result = compare_cube(scene, cube, rgb, external_depth_map=depth)
            model.assert_not_called()
            self.assertEqual(result['status'], 'ok')
            self.assertEqual(result['depth_source'], 'pybullet_metric_depth')
            self.assertAlmostEqual(result['perception']['position_camera_m'][2], float(np.median(depth[mask].astype(np.float64))))
            self.assertLess(result['distance_to_center_m'], 0.03)

    def test_scene_contact_camera_and_clients(self):
        with TabletopScene(Camera(width=320, height=240)) as scene:
            self.assertEqual(len(scene.joints), 6)
            before = scene.render_rgb()
            cube = scene.spawn_cube((0.15, 0), (1, 0, 0, 1))
            scene.step(480)
            z = p.getBasePositionAndOrientation(cube, physicsClientId=scene.client)[0][2]
            self.assertAlmostEqual(z, scene.table_height + 0.035 / 2, delta=0.002)
            self.assertTrue(p.getContactPoints(cube, scene.table, physicsClientId=scene.client))
            after = scene.render_rgb()
            self.assertEqual(after.shape, (240, 320, 3))
            self.assertEqual(after.dtype, np.uint8)
            self.assertGreater(np.count_nonzero(np.any(before != after, axis=2)), 20)
            red = (after[:, :, 0] > 120) & (after[:, :, 1] < 60) & (after[:, :, 2] < 60)
            self.assertGreater(red.sum(), 20)
            with TabletopScene() as other:
                other.spawn_cube()
                self.assertTrue(p.isConnected(scene.client))
            with self.assertRaises(ValueError):
                scene.spawn_cube((5, 5))
        self.assertFalse(p.isConnected(scene.client))
