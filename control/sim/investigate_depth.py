"""Diagnose one saved comparison without changing production perception."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pybullet as p
from PIL import Image

from .scene import Camera, TabletopScene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison', type=Path, default=Path('control/sim/runs/rgbd-comparison-02'))
    parser.add_argument('--output', type=Path, default=Path('control/sim/runs/depth-audit-01'))
    args = parser.parse_args()
    os.environ.setdefault('HF_HOME', str(Path(__file__).resolve().parents[2] / '.cache/huggingface'))
    os.environ['SPATIALSENSE_OFFLINE'] = '1'
    from perception.depth import get_depth
    from perception.segment import segment_object
    from perception.geometry import backproject, depth_statistics

    old = json.loads((args.comparison / 'comparison.json').read_text())
    if old['status'] != 'ok':
        raise ValueError('Need a successful saved perception comparison')
    camera = Camera(**old['camera'])
    args.output.mkdir(parents=True, exist_ok=False)
    with TabletopScene(camera) as scene:
        cube = scene.spawn_cube()
        scene.step()
        rgb, metric = scene.render_rgbd()
        original = np.asarray(Image.open(args.comparison / 'rgb.png').convert('RGB'))
        if not np.array_equal(rgb, original):
            raise ValueError('Replay RGB differs; do not associate old predictions with new geometry')
        c = camera
        capture = p.getCameraImage(c.width, c.height, p.computeViewMatrix(c.eye, c.target, c.up),
                                  c.projection_matrix(), renderer=scene.renderer, physicsClientId=scene.client)
        ids = np.asarray(capture[4]).reshape(c.height, c.width)
        cube_mask = (ids >= 0) & ((ids & ((1 << 24) - 1)) == cube)
        center = np.asarray(p.getBasePositionAndOrientation(cube, physicsClientId=scene.client)[0])
        center_camera = camera.world_to_camera(center)
        k = camera.intrinsics()
        u = int(round(k['fx'] * center_camera[0] / center_camera[2] + k['cx']))
        v = int(round(k['fy'] * center_camera[1] / center_camera[2] + k['cy']))
        ray = np.array([(u-k['cx'])/k['fx'], (v-k['cy'])/k['fy'], 1.])
        hit = p.rayTest(camera.eye, camera.camera_to_world(ray * camera.far), physicsClientId=scene.client)[0]
        if hit[0] != cube:
            raise RuntimeError('Center ray did not hit cube')
        ray_z = float(camera.world_to_camera(hit[3])[2])

    learned = get_depth(rgb)
    sam = segment_object(rgb, old['perception']['box_xyxy'])['mask']
    regions = {}
    for name, mask in [('sam', sam), ('true_visible_cube', cube_mask), ('sam_cube_intersection', sam & cube_mask)]:
        predicted_stats, predicted_valid = depth_statistics(learned, mask)
        sim_stats, sim_valid = depth_statistics(metric, mask)
        regions[name] = {
            'pixels': int(mask.sum()), 'learned_z_median_m': float(np.median(learned[predicted_valid])),
            'sim_z_median_m': float(np.median(metric[sim_valid])),
            'learned_z10_m': predicted_stats['front_surface_distance_m'],
            'sim_z10_m': sim_stats['front_surface_distance_m'],
            'learned_surface_camera_m': np.median(backproject(learned, predicted_valid, k), axis=0).tolist(),
            'sim_surface_camera_m': np.median(backproject(metric, sim_valid, k), axis=0).tolist(),
            'median_absolute_depth_error_m': float(np.median(np.abs(learned[mask] - metric[mask]))),
        }
    intersection = int(np.count_nonzero(sam & cube_mask))
    union = int(np.count_nonzero(sam | cube_mask))
    report = {
        'source_comparison': str(args.comparison), 'camera': asdict(camera),
        'rgb_replay_identical': True,
        'rgb_sha256': hashlib.sha256(rgb.tobytes()).hexdigest(),
        'sam_true_cube_iou': intersection / union,
        'cube_pixel_fraction_in_sam': intersection / int(sam.sum()),
        'center_pixel_uv': [u, v], 'sim_render_z_at_center_pixel_m': float(metric[v, u]),
        'physics_ray_z_m': ray_z, 'render_minus_ray_z_m': float(metric[v, u]) - ray_z,
        'cube_center_camera_m': center_camera.tolist(), 'regions': regions,
        'scope': 'One synthetic frame; no scale fitted. Oracle mask/depth used only for diagnosis.',
    }
    np.save(args.output / 'learned_depth_m.npy', learned)
    np.save(args.output / 'sam_mask.npy', sam)
    np.save(args.output / 'true_cube_mask.npy', cube_mask)
    (args.output / 'diagnosis.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
