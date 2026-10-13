"""Compare RGB-D or monocular localization with simulator cube truth."""
import argparse
from dataclasses import asdict
import hashlib
import inspect
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import pybullet as p

from perception.box_sanity import BoxSanityConfig

from .scene import Camera, TabletopScene, load_camera_config

QUERY = 'a red cube.'
CUBE_BOX_SANITY = BoxSanityConfig(expected_size_m=0.035)


def compare_cube(scene, cube, rgb, external_depth_map=None, *, target_mode="grasp-center"):
    """Use the public depth injection; cube position is comparison-only truth."""
    from perception.detect import detect_objects
    from perception.localize import locate_object
    from perception.runtime import model_manifest

    world = np.asarray(p.getBasePositionAndOrientation(cube, physicsClientId=scene.client)[0])
    camera = scene.camera.world_to_camera(world)
    report = {
        'box_sanity_config': asdict(CUBE_BOX_SANITY),
        'query': QUERY, 'units': 'meters', 'target_mode': target_mode,
        'detector_settings': {
            'processor_text': QUERY.strip().lower().rstrip('.').strip() + '.',
            **{key: inspect.signature(detect_objects).parameters[key].default
               for key in ('box_threshold', 'text_threshold')},
        },
        'depth_source': 'pybullet_metric_depth' if external_depth_map is not None else 'depth_anything_v2',
        'camera': asdict(scene.camera), 'intrinsics': scene.camera.intrinsics(),
        'true_cube_center_world_m': world.tolist(),
        'true_cube_center_camera_m': camera.tolist(),
        'comparison_note': 'Both target modes estimate a visible-surface point, not the volumetric cube center. '
                           'Center discrepancy includes this reference difference and target-selection errors.',
        'localize_sha256': hashlib.sha256(Path(sys.modules['perception.localize'].__file__).read_bytes()).hexdigest(),
        'software': {name: version(name) for name in ('pybullet', 'numpy', 'Pillow', 'torch', 'transformers')},
    }
    started = time.perf_counter()
    try:
        kwargs = {'intrinsics': scene.camera.intrinsics(), 'target_mode': target_mode, 'box_sanity': CUBE_BOX_SANITY}
        if external_depth_map is not None:
            kwargs['external_depth_map'] = external_depth_map
        result = locate_object(rgb, QUERY, **kwargs)
    except Exception as exc:
        # Keep the rendered evidence/truth when packages, weights or inference fail.
        report.update(status='perception_error', error=f'{type(exc).__name__}: {exc}',
                      inference_seconds=time.perf_counter() - started, models=model_manifest())
        return report
    report.update(status=result['status'], perception=result,
                  inference_seconds=time.perf_counter() - started, models=model_manifest())
    estimate = result.get('position_camera_m')
    if result['status'] == 'ok' and estimate is not None:
        estimate = np.asarray(estimate, dtype=float)
        if estimate.shape != (3,) or not np.isfinite(estimate).all():
            raise ValueError('Perception returned invalid XYZ')
        error = estimate - camera
        report.update(predicted_surface_world_m=scene.camera.camera_to_world(estimate).tolist(),
                      error_to_center_camera_m=error.tolist(),
                      distance_to_center_m=float(np.linalg.norm(error)))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('control/sim/runs/rgbd-comparison'))
    parser.add_argument('--no-display', action='store_true')
    parser.add_argument('--allow-model-download', action='store_true', help='Allow the existing model loader to download missing weights')
    parser.add_argument('--hf-home', type=Path, default=Path(os.environ.get('HF_HOME', Path(__file__).resolve().parents[2] / '.cache/huggingface')),
                        help='Model cache root; defaults to HF_HOME or project .cache/huggingface')
    parser.add_argument('--gui', action='store_true')
    parser.add_argument('--renderer', choices=('tiny', 'opengl'), default='tiny')
    parser.add_argument('--depth-source', choices=('sim', 'monocular'), default='sim',
                        help='sim: inject aligned metric depth from the RGB-D capture (default); monocular: run Depth Anything V2')
    parser.add_argument('--target-mode', choices=('front-surface', 'grasp-center'), default='grasp-center')
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--eye', type=float, nargs=3, default=Camera.eye)
    parser.add_argument('--target', type=float, nargs=3, default=Camera.target)
    parser.add_argument('--fov', type=float, default=Camera.fov)
    parser.add_argument('--near', type=float, default=Camera.near)
    parser.add_argument('--far', type=float, default=Camera.far)
    parser.add_argument('--cube-xy', type=float, nargs=2, default=(0.15, 0))
    parser.add_argument('--camera-config', type=Path, help='JSON camera profile; overrides camera CLI settings')
    args = parser.parse_args()
    # Write once: preserve each RGB/depth/comparison set for inspection.
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ['SPATIALSENSE_OFFLINE'] = '0' if args.allow_model_download else '1'
    os.environ['HF_HOME'] = str(args.hf_home.resolve())
    camera = load_camera_config(args.camera_config) if args.camera_config else Camera(eye=tuple(args.eye), target=tuple(args.target), fov=args.fov,
                    width=args.width, height=args.height, near=args.near, far=args.far)
    with TabletopScene(camera, gui=args.gui, renderer=args.renderer) as scene:
        cube = scene.spawn_cube(args.cube_xy)
        scene.step()
        rgb, depth = scene.render_rgbd()
        image = Image.fromarray(rgb)
        image.save(args.output / 'rgb.png')
        np.save(args.output / 'depth_m.npy', depth)
        # PNG is a display only. The .npy preserves float32 metric depth.
        preview = np.round(255 * (1 - np.clip((depth - camera.near) / (camera.far - camera.near), 0, 1))).astype(np.uint8)
        Image.fromarray(preview).save(args.output / 'depth_preview.png')
        print(f'RGB and metric depth saved in {args.output.resolve()}', flush=True)
        report = compare_cube(scene, cube, rgb, external_depth_map=depth if args.depth_source == 'sim' else None, target_mode=args.target_mode)
    report['renderer'] = args.renderer
    (args.output / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n')
    print('True cube center, world XYZ (m):', report['true_cube_center_world_m'])
    print('True cube center, camera XYZ (m):', report['true_cube_center_camera_m'])
    print('Perception status:', report['status'])
    print('Depth source:', report['depth_source'])
    print('Returned 3D position, camera XYZ (m):', report.get('perception', {}).get('position_camera_m'))
    if 'distance_to_center_m' in report:
        print('Estimated surface-to-true-center discrepancy (m):', report['distance_to_center_m'])
    print(report['comparison_note'])
    if 'error' in report:
        print('Perception could not complete:', report['error'])
        print('Check installed perception versions and HF_HOME; cache weights yourself before retrying.')
    if not args.no_display:
        image.show()
    return 1 if report['status'] != 'ok' else 0


if __name__ == '__main__':
    raise SystemExit(main())
