"""View the current model's predicted target in the calibrated simulated workspace."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import pybullet as p

from .calibrate_handeye import base_root_world
from .compare_perception import compare_cube
from .scene import Camera, TabletopScene
from .presentation import decorate, save_view
from .viewer_controls import OrbitCamera, ViewerControls, run_interactive


def predicted_target_world(camera_point, base_from_camera, world_from_base):
    point_base = (np.asarray(base_from_camera) @ np.r_[camera_point, 1.])[:3]
    point_world = (np.asarray(world_from_base) @ np.r_[point_base, 1.])[:3]
    return point_base, point_world


def target_error_breakdown(camera, camera_point, solved_world_point, true_center):
    """Separate calibration displacement from the exact-transform residual.

    Residual includes target definition, segmentation and depth/render sampling.
    Component vectors add to total error; their magnitudes generally do not.
    """
    exact = np.asarray(camera.camera_to_world(camera_point))
    residual = exact - np.asarray(true_center)
    calibration = np.asarray(solved_world_point) - exact
    total = residual + calibration
    return {
        'exact_transform_target_world_m': exact.tolist(),
        'non_calibration_error_world_m': residual.tolist(),
        'non_calibration_error_m': float(np.linalg.norm(residual)),
        'calibration_displacement_world_m': calibration.tolist(),
        'calibration_displacement_m': float(np.linalg.norm(calibration)),
        'total_error_world_m': total.tolist(),
        'total_error_m': float(np.linalg.norm(total)),
        'interpretation': 'Total vector = non-calibration residual + calibration displacement; '
                          'norms are not additive. Residual includes surface-target definition, '
                          'segmentation and depth/render sampling; it is not pure calibration error.',
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison', type=Path, default=Path('control/sim/runs/rgbd-comparison-02'))
    parser.add_argument('--calibration', type=Path, default=Path('control/sim/runs/handeye-02'))
    parser.add_argument('--output', type=Path, help='Fresh output directory; default creates a timestamped run')
    parser.add_argument('--depth-source', choices=('sim', 'monocular', 'replay'), default='sim',
                        help='sim: fresh localization with aligned PyBullet depth (default); monocular: fresh learned depth; replay: saved comparison')
    parser.add_argument('--target-mode', choices=('front-surface', 'grasp-center'), default='grasp-center',
                        help='Fresh inference target; replay preserves the saved target mode')
    parser.add_argument('--infer', action='store_true', help='Fresh inference is now the default; retained for compatibility')
    parser.add_argument('--live', action='store_true', help='Keep an interactive PyBullet window open until closed/Ctrl+C')
    parser.add_argument('--quality', choices=('high', 'standard'), default='high', help='High saves 2x supersampled HD screenshots; standard renders HD directly')
    parser.add_argument('--smoke-test', action='store_true', help='Verify live camera changes and close automatically after 120 frames')
    args = parser.parse_args(argv)
    if args.infer and args.depth_source == 'replay':
        parser.error('--infer cannot be combined with --depth-source replay')
    if args.smoke_test and not args.live:
        parser.error('--smoke-test requires --live (or use control.sim.viewer)')
    if args.output is None:
        args.output = Path('control/sim/runs') / datetime.now().strftime('viewer-%Y%m%d-%H%M%S-%f')
    os.environ.setdefault('HF_HOME', str(Path(__file__).resolve().parents[2] / '.cache/huggingface'))
    os.environ['SPATIALSENSE_OFFLINE'] = '1'
    saved = json.loads((args.comparison / 'comparison.json').read_text())
    calibration = json.loads((args.calibration / 'result.json').read_text())
    fit_camera = Camera(**json.loads((args.calibration / 'samples.json').read_text())['camera'])
    camera = Camera(**saved['camera'])
    if not np.allclose(camera.world_to_camera_matrix(), fit_camera.world_to_camera_matrix(), atol=1e-7):
        raise ValueError('Prediction and calibration must use the same fixed camera pose')
    args.output.mkdir(parents=True, exist_ok=False)
    options = '--width=1600 --height=1000 --background_color_red=0.83 --background_color_green=0.87 --background_color_blue=0.92'
    with TabletopScene(camera, gui=args.live, gui_options=options if args.live else '') as scene:
        cube = scene.spawn_cube()
        scene.step()
        rgb, depth = scene.render_rgbd()
        original = np.asarray(Image.open(args.comparison / 'rgb.png').convert('RGB'))
        if not np.array_equal(rgb, original):
            raise ValueError('Scene replay differs from the saved prediction RGB')
        if args.depth_source == 'replay':
            prediction = saved
        else:
            prediction = compare_cube(scene, cube, rgb,
                                      external_depth_map=depth if args.depth_source == 'sim' else None,
                                      target_mode=args.target_mode)
        (args.output / 'comparison.json').write_text(json.dumps(prediction, indent=2) + '\n')
        if prediction['status'] != 'ok':
            (args.output / 'target.json').write_text(json.dumps(prediction, indent=2) + '\n')
            raise RuntimeError(f"No valid model target: {prediction['status']}")
        camera_point = prediction['perception']['position_camera_m']
        base_point, world_point = predicted_target_world(camera_point, calibration['base_from_camera'], base_root_world(scene))
        truth = np.asarray(p.getBasePositionAndOrientation(cube, physicsClientId=scene.client)[0])
        visual = p.createVisualShape(p.GEOM_SPHERE, radius=0.016, rgbaColor=[1, 0, 1, 1], physicsClientId=scene.client)
        p.createMultiBody(0, -1, visual, world_point.tolist(), physicsClientId=scene.client)
        # All presentation changes follow the exact saved-input replay above.
        decorate(scene, cube, world_point, high=args.quality == 'high')
        controls = ViewerControls(scene.client, truth, world_point, camera) if args.live else None
        orbit = controls.camera if controls else OrbitCamera()
        target = {
            'prediction_source': str(args.comparison) if args.depth_source == 'replay' else 'fresh locate_object',
            'depth_source': prediction.get('depth_source', 'depth_anything_v2'),
            'inference_mode': args.depth_source,
            'target_mode': prediction.get('target_mode', 'front-surface'),
            'error_breakdown': target_error_breakdown(camera, camera_point, world_point, truth),
            'calibration_source': str(args.calibration),
            'calibration_result_sha256': hashlib.sha256((args.calibration / 'result.json').read_bytes()).hexdigest(),
            'camera_intrinsics': camera.intrinsics(),
            'intrinsics_source': 'Exact ideal simulation projection; no physical camera measurement',
            'position_camera_m': camera_point, 'predicted_target_base_m': base_point.tolist(),
            'predicted_target_world_m': world_point.tolist(), 'true_cube_center_world_m': truth.tolist(),
            'distance_to_cube_center_m': float(np.linalg.norm(world_point-truth)),
            'target_height_relative_to_table_m': float(world_point[2]-scene.table_height),
            'visualization': 'Red cube = scene object; magenta sphere = model target through solved calibration',
            'scope': 'Target visualization and comparison; controller/IK is not implemented',
            'fixed_camera_view_note': 'The predicted point lies along the same viewing ray and can be occluded by the cube/table. Inspect target_overview.png or orbit the live scene.',
            'presentation': 'Movable HD viewer, visual-only fixtures/materials applied after unchanged model input capture',
            'quality': args.quality,
        }
        Image.fromarray(rgb).save(args.output / 'model_input_rgb.png')
        Image.fromarray(rgb).save(args.output / 'rgb.png')
        np.save(args.output / 'sim_depth_m.npy', depth)
        Image.fromarray(scene.render_rgb()).save(args.output / 'target_view.png')
        overview = Camera(eye=(0.65, 1.1, 1.15), target=(0.1, 0.1, 0.65))
        capture = p.getCameraImage(overview.width, overview.height,
                                  p.computeViewMatrix(overview.eye, overview.target, overview.up),
                                  overview.projection_matrix(), shadow=1,
                                  renderer=scene.renderer, physicsClientId=scene.client)
        overview_rgb = np.asarray(capture[2], dtype=np.uint8).reshape(overview.height, overview.width, 4)[:, :, :3]
        Image.fromarray(overview_rgb).save(args.output / 'target_overview.png')
        save_view(scene, orbit, args.output / 'viewer_hd.png', high=args.quality == 'high')
        (args.output / 'target.json').write_text(json.dumps(target, indent=2) + '\n')
        k = camera.intrinsics()
        intrinsics = {
            'source': 'Configured ideal simulator camera, derived from projection; hardware not connected',
            'width': camera.width, 'height': camera.height, 'intrinsics': k,
            'K': [[k['fx'], 0, k['cx']], [0, k['fy'], k['cy']], [0, 0, 1]],
            'distortion': [0, 0, 0, 0, 0],
            'physical_measurement': False,
        }
        (args.output / 'sim_intrinsics.json').write_text(json.dumps(intrinsics, indent=2) + '\n')
        print(json.dumps(target, indent=2), flush=True)
        print(f'Run saved: {args.output.resolve()}', flush=True)
        if args.live:
            # A short deterministic check against the actual GUI camera, not just
            # the pure controller math. It never moves the fixed sensor camera.
            if args.smoke_test:
                before = p.getDebugVisualizerCamera(physicsClientId=scene.client)[8:12]
                orbit.mouse_event((2, 100, 100, 0, p.KEY_WAS_TRIGGERED))
                orbit.mouse_event((1, 180, 130, -1, 0))
                orbit.mouse_event((2, 180, 130, 0, p.KEY_WAS_RELEASED))
                orbit.keys({ord('w'): p.KEY_IS_DOWN, ord('='): p.KEY_IS_DOWN}, 0.1)
                orbit.apply(scene.client)
                # GUI-thread camera resets are asynchronous: wait briefly for
                # the actual viewport state, rather than rejecting a stale read.
                for _ in range(100):
                    after = p.getDebugVisualizerCamera(physicsClientId=scene.client)[8:12]
                    if np.allclose(after[:3], [orbit.yaw, orbit.pitch, orbit.distance], atol=1e-4):
                        break
                    time.sleep(0.01)
                (args.output / 'navigation-check.json').write_text(json.dumps({
                    'before': before, 'after': after, 'fixed_sensor_unchanged': scene.camera == camera,
                    'scope': 'Synthetic mouse/key events through controller; actual OpenGL camera state read back'
                }, indent=2) + '\n')
                if before[:3] == after[:3] or np.allclose(before[3], after[3]):
                    raise RuntimeError('Live camera navigation did not change the viewport; see navigation-check.json')
                save_view(scene, orbit, args.output / 'navigation-check.png', high=False, hardware=True)
                orbit.preset('1')
                orbit.apply(scene.client)
            run_interactive(scene, controls, args.output, high=args.quality == 'high',
                            frames=120 if args.smoke_test else None)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
