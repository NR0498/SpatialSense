"""Paired legacy/improved manipulation evaluation with bitwise RGB-D cache checks."""
import argparse
from dataclasses import asdict
import hashlib
import importlib
import json
import os
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault('HF_HOME', str(ROOT / '.cache/huggingface'))
os.environ.setdefault('SPATIALSENSE_OFFLINE', '1')

import numpy as np
from PIL import Image
import pybullet as p
from . import geometry_pick as baseline
from .scene import Camera, TabletopScene
from .gripper_scene import GripperScene
from .grasp_control import DiagnosticArm, POLICY, execute
from .pick_lift import HOME, OPEN
from .materials import apply_materials, render_material_rgbd
from .selection_sweep import COLORS

RUNS = ROOT / 'control/sim/runs'
SOURCES = ['control/sim/grasp_control.py', 'control/sim/gripper_scene.py',
           'control/sim/grip_evaluate.py', 'control/sim/geometry_pick.py',
           'control/sim/pick_lift.py', 'control/sim/materials.py', 'control/sim/scene.py',
           'perception/localize.py', 'perception/geometry_center.py']


def hashes():
    paths = [ROOT / f for f in SOURCES]
    paths += sorted((ROOT / 'control/sim/assets/gripper-collision').glob('*.obj'))
    paths += [ROOT / 'control/sim/assets/gripper-collision/so101_compound_jaws.urdf',
              RUNS / 'handeye-02/result.json']
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def improved_trial(spec, cache, output, camera=Camera()):
    """Replay actual cached perception only after identical acquisition RGB and depth."""
    output.mkdir(parents=True, exist_ok=False)
    old = json.loads((cache / 'result.json').read_text())
    with GripperScene(camera) as scene, TabletopScene(camera) as ghost:
        arm, planner = DiagnosticArm(scene), DiagnosticArm(ghost)
        arm.move(HOME, OPEN)
        body = scene.spawn_object(spec['shape'], spec['xy'], COLORS[spec['color']], spec['size_m'])
        p.changeDynamics(body, -1, lateralFriction=1., spinningFriction=.001,
                         rollingFriction=.001, restitution=0, physicsClientId=scene.client)
        scene.step()
        apply_materials(scene, body)
        rgb, depth = render_material_rgbd(scene)
        if not np.array_equal(rgb, np.asarray(Image.open(cache / 'rgb.png'))) or not np.array_equal(depth, np.load(cache / 'depth_m.npy')):
            raise RuntimeError('Acquisition changed; cached perception cannot be reused')
        Image.fromarray(rgb).save(output / 'rgb.png')
        np.save(output / 'depth_m.npy', depth)
        if (cache / 'mask.npy').exists():
            np.save(output / 'mask.npy', np.load(cache / 'mask.npy'))
        initial = np.array(p.getBasePositionAndOrientation(body, physicsClientId=scene.client)[0])
        result = dict(spec=spec, true_initial_center_world_m=initial.tolist(),
                      localize=old.get('localize'), geometry=old.get('geometry'),
                      geometry_errors=old.get('geometry_errors'),
                      perception_cache=str(cache), rgbd_bitwise_equal=True,
                      cached_result_sha256=hashlib.sha256((cache / 'result.json').read_bytes()).hexdigest())
        if old.get('localize', {}).get('status') != 'ok' or old.get('geometry', {}).get('status') != 'ok':
            result.update(success=False, category='perception', stage='localize_or_fit', reason='Same unchanged perception rejected')
        else:
            center = np.array(old['estimated_center_world_m'])
            destination = center + [0, .05, 0]
            result['estimated_center_world_m'] = center.tolist()
            result.update(execute(arm, planner, body, spec, center, destination, initial[2]))
            checks = result.pop('settle_checks')
            if checks:
                (output / 'settle_checks.json').write_text(json.dumps(checks) + '\n')
        Image.fromarray(scene.render_rgb()).save(output / 'final.png')
        (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        (output / 'trajectory.json').write_text(json.dumps(arm.trace) + '\n')
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--development', action='store_true')
    parser.add_argument('--seed', type=int, default=2026101504)
    parser.add_argument('--frozen-development', type=Path, default=RUNS / 'cube-grip-control-development-01')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    development = RUNS / 'geometry-development-01'
    if args.development:
        specs = json.loads((development / 'manifest.json').read_text())['trials']
    else:
        specs = baseline.specifications(28, args.seed)
        frozen = json.loads((args.frozen_development / 'manifest.json').read_text())
        if hashes() != frozen['source_sha256'] or asdict(POLICY) != frozen['policy']:
            raise RuntimeError('Policy/source changed after development; freeze a new development reference')
        used = set(tuple(s['xy']) for s in frozen['specs'])
        used |= set(tuple(s['xy']) for s in json.loads((RUNS / 'geometry-heldout-28-01/manifest.json').read_text())['trials'])
        assert not used.intersection(tuple(s['xy']) for s in specs)
    manifest = dict(development=args.development, seed=None if args.development else args.seed,
                    specs=specs, policy=asdict(POLICY), source_sha256=hashes(),
                    comparison='Identical acquisition RGB-D, query/mask/fit/calibration and destination XY; changed jaw collisions and control only.',
                    scoring='Unchanged sustained >=5cm lift/contact and all240 settle checks; no retries.',
                    scope='Model correction and control change; not a claim about hardware success.',
                    frozen_development=str(args.frozen_development))
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    for name in SOURCES:
        dest = args.output / 'sources' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT / name).read_bytes())
    calibration = json.loads((RUNS / 'handeye-02/result.json').read_text())
    results = []
    for i, spec in enumerate(specs, 1):
        name = f'G{i:02d}'
        if args.development:
            cache = development / name
            old = json.loads((cache / 'result.json').read_text())
        else:
            cache = args.output / name / 'legacy'
            cache.parent.mkdir()
            with patch.object(baseline, 'Arm', DiagnosticArm):
                old = baseline.trial(spec, cache, Camera(), calibration)
        new = improved_trial(spec, cache, args.output / name / 'improved')
        row = dict(id=name, spec=spec, legacy_success=old['success'], improved_success=new['success'],
                   legacy_category=old['category'], improved_category=new['category'],
                   legacy_stage=old['stage'], improved_stage=new['stage'],
                   legacy_lift=bool(old.get('lift') and old['lift']['success']),
                   improved_lift=bool(new.get('lift') and new['lift']['success']),
                   legacy_placement=old.get('placement'), improved_placement=new.get('placement'))
        results.append(row)
        (args.output / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
        print(json.dumps(row), flush=True)
    summary = {branch: dict(successes=sum(r[branch + '_success'] for r in results),
                            lifts=sum(r[branch + '_lift'] for r in results), attempted=len(results),
                            counts={c: sum(r[branch + '_category'] == c for r in results)
                                    for c in ('success', 'perception', 'calibration/reach', 'grasp-mechanics')},
                            by_shape={kind: dict(successes=sum(r['spec']['kind'] == kind and r[branch + '_success'] for r in results),
                                                  attempted=sum(r['spec']['kind'] == kind for r in results))
                                      for kind, _, _ in baseline.CATALOG})
               for branch in ('legacy', 'improved')}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
