"""Evaluate only the RGB-D grasp-center branch at 18 preset supported positions."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pybullet as p

from .calibrate_handeye import base_root_world
from .compare_perception import compare_cube
from .predict_scene import predicted_target_world, target_error_breakdown
from .scene import Camera, TabletopScene


def cases():
    """Six XY positions at each of three support heights, fixed before inference."""
    return [dict(id=f'P{i+1:02d}', x=x, y=y, support_height_m=h)
            for i, (h, x, y) in enumerate(
                (h, x, y) for h in (0., .08, .16)
                for x in (.03, .18, .33) for y in (-.15, .15))]


def error_metrics(camera, camera_point, solved_point, truth):
    """Signed prediction-minus-truth errors; world and optical axes stay distinct."""
    world_error = np.asarray(solved_point) - truth
    camera_error = np.asarray(camera_point) - camera.world_to_camera(truth)
    result = {f'world_d{axis}_cm': float(value*100)
              for axis, value in zip('xyz', world_error)}
    result.update({f'camera_d{axis}_cm': float(value*100)
                   for axis, value in zip('xyz', camera_error)})
    result.update(horizontal_error_cm=float(np.linalg.norm(world_error[:2])*100),
                  total_error_cm=float(np.linalg.norm(world_error)*100))
    breakdown = target_error_breakdown(camera, camera_point, solved_point, truth)
    for prefix, key in [('exact', 'non_calibration_error_world_m'),
                        ('calibration', 'calibration_displacement_world_m')]:
        result.update({f'{prefix}_d{axis}_cm': float(value*100)
                       for axis, value in zip('xyz', breakdown[key])})
    result['exact_center_error_cm'] = breakdown['non_calibration_error_m']*100
    result['calibration_displacement_cm'] = breakdown['calibration_displacement_m']*100
    return result


def summarize(rows):
    ok = [r for r in rows if r['status'] == 'ok']
    metrics = {}
    if ok:
        for key in ok[0]:
            if key.endswith('_cm'):
                values = np.array([r[key] for r in ok])
                metrics[key] = dict(mean=float(values.mean()),
                    mean_absolute=float(np.abs(values).mean()),
                    rmse=float(np.sqrt(np.mean(values**2))),
                    max_absolute=float(np.abs(values).max()))
    return dict(attempted=len(rows), successful=len(ok), failed=len(rows)-len(ok),
                metrics_cm=metrics, denominator_note='Metrics use status-ok rows, including wrong-object selections; non-ok rows are retained. Status ok is not an accuracy verdict.')


def historical_reference(camera):
    references = []
    for label, folder in [('Earlier monocular (historical only)', 'external-depth-replay-01'),
                          ('Earlier RGB-D front-surface (historical)', 'external-depth-viewer-01'),
                          ('Earlier RGB-D grasp-center (historical)', 'grasp-center-01')]:
        path = Path('control/sim/runs') / folder / 'target.json'
        old = json.loads(path.read_text())
        references.append(dict(label=label, source=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            truth_world_m=old['true_cube_center_world_m'],
            **error_metrics(camera, old['position_camera_m'], old['predicted_target_world_m'],
                            np.asarray(old['true_cube_center_world_m']))))
    return references


def write_table(output, rows, summary, references):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output/'rgbd-results.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    text = ['# RGB-D branch — 18-position grasp-center comparison', '',
        'All errors are prediction minus true cube center. Coordinates are meters; errors are centimeters.',
        'World dX/dY are signed table-plane offsets; world dZ is vertical height error (+ above).',
        'Camera dX is left/right (+ right), dY is up/down (+ down), dZ is optical depth (+ too far).',
        'World errors include solved calibration; camera errors precede that transform. Horizontal = hypot(world dX,dY).',
        'Exact = same camera prediction with the exact simulator transform. Cal = displacement caused by solved calibration.',
        'The CSV also records signed exact-transform and calibration XYZ components. No monocular inference is run.', '',
        '| ID | True world XYZ (m) | Support (m) | Status | World dX | World dY | Height dZ | Horizontal | Camera dX | Camera dY | Depth dZ | Total | Exact | Cal |',
        '|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    keys = ['world_dx_cm','world_dy_cm','world_dz_cm','horizontal_error_cm',
            'camera_dx_cm','camera_dy_cm','camera_dz_cm','total_error_cm',
            'exact_center_error_cm','calibration_displacement_cm']
    for r in rows:
        xyz = ', '.join(f'{r[f"true_{a}_m"]:.4f}' for a in 'xyz')
        numbers = [f'{r[k]:+.3f}' if k in r else '—' for k in keys]
        text.append(f'| {r["id"]} | {xyz} | {r["support_height_m"]:.2f} | {r["status"]} | '+ ' | '.join(numbers)+' |')
    text += ['', f'Pipeline status ok (not an accuracy verdict): {summary["successful"]}/{summary["attempted"]}. Failures remain in the table.', '',
             '## Aggregate RGB-D errors (successful rows)', '', '| Metric | Mean signed/value | Mean absolute | RMSE | Maximum absolute |',
             '|---|---:|---:|---:|---:|']
    for key in keys:
        if key in summary['metrics_cm']:
            m=summary['metrics_cm'][key]
            text.append('| '+key+' | '+' | '.join(f'{m[k]:.3f}' for k in ['mean','mean_absolute','rmse','max_absolute'])+' |')
    text += ['', '## Documented before/after reference — earlier single scene only', '',
             'These saved measurements are not new sweep trials, not live alternatives, and are excluded from all sweep aggregates.',
             'Original cube position is approximately (0.150, 0.000, 0.7675) m; these are not matched measurements for the 18 new positions.', '',
             '| Historical branch | World dX | World dY | Height dZ | Camera dX | Camera dY | Depth dZ | Total |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in references:
        text.append('| '+r['label']+' | '+' | '.join(f'{r[k]:+.3f}' for k in keys[:3]+keys[4:8])+' |')
    text += ['', 'Scope: one fixed ideal camera, one red 35 mm cube, upright orientation, six XY positions and three support levels.',
             'Gray static pedestals support elevated dynamic cubes; ground truth is read after 240 physics steps.',
             'No parameter fitting or calibration refitting. This tests positional/height coverage, not arbitrary objects, occlusions, real sensor noise or grasp success.',
             'Median visible depth plus mask centroid is not a volume-center estimator. Calibration and residual vectors add; their norms do not.', '']
    (output/'rgbd-comparison.md').write_text('\n'.join(text))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New directory; never overwrites evidence')
    parser.add_argument('--comparison', type=Path, default=Path('control/sim/runs/grasp-center-01'),
                        help='Camera configuration from the current localization capture')
    parser.add_argument('--calibration', type=Path, default=Path('control/sim/runs/handeye-02'))
    args = parser.parse_args()
    os.environ.setdefault('HF_HOME', str(Path(__file__).resolve().parents[2]/'.cache/huggingface'))
    os.environ['SPATIALSENSE_OFFLINE'] = '1'
    calibration = json.loads((args.calibration/'result.json').read_text())
    camera = Camera(**json.loads((args.comparison/'comparison.json').read_text())['camera'])
    fit_camera = Camera(**json.loads((args.calibration/'samples.json').read_text())['camera'])
    if not np.allclose(camera.world_to_camera_matrix(), fit_camera.world_to_camera_matrix(), atol=1e-7):
        raise ValueError('Evaluation camera pose must match the solved calibration')
    references = historical_reference(camera)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'evaluate_rgbd_source.py').write_bytes(Path(__file__).read_bytes())
    config = dict(branch='RGB-D branch', target_mode='grasp-center', camera=asdict(camera),
        intrinsics=camera.intrinsics(), camera_source=str(args.comparison), cases=cases(), calibration_source=str(args.calibration),
        calibration_sha256=hashlib.sha256((args.calibration/'result.json').read_bytes()).hexdigest(),
        historical_references=references, units='meters except *_cm fields',
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.output/'manifest.json').write_text(json.dumps(config,indent=2)+'\n')
    rows=[]; thumbnails=[]
    for case in cases():
        folder=args.output/case['id']; folder.mkdir()
        with TabletopScene(camera) as scene:
            x,y,h=case['x'],case['y'],case['support_height_m']
            if h:
                scene._box((.055,.055,h/2),(x,y,scene.table_height+h/2),(.45,.45,.45,1),0)
            cube=scene.spawn_cube((x,y))
            p.resetBasePositionAndOrientation(cube,(x,y,scene.table_height+h+.0175),(0,0,0,1),physicsClientId=scene.client)
            scene.step()
            rgb,depth=scene.render_rgbd()
            Image.fromarray(rgb).save(folder/'rgb.png'); np.save(folder/'depth_m.npy',depth)
            report=compare_cube(scene,cube,rgb,external_depth_map=depth,target_mode='grasp-center')
            truth=np.asarray(report['true_cube_center_world_m'])
            row=dict(id=case['id'],branch='RGB-D branch',support_height_m=h,status=report['status'],
                detection_confidence=report.get('perception', {}).get('confidence'),
                **{f'true_{a}_m':float(v) for a,v in zip('xyz',truth)})
            if report['status']=='ok':
                point=report['perception']['position_camera_m']
                _,world=predicted_target_world(point,calibration['base_from_camera'],base_root_world(scene))
                row.update(error_metrics(camera,point,world,truth))
                row.update({f'predicted_{a}_m':float(v) for a,v in zip('xyz',world)})
                report['error_breakdown']=target_error_breakdown(camera,point,world,truth)
            else:
                row['failure_reason']=report.get('error',report.get('perception',{}).get('reason',report['status']))
            if 'depth' in report.get('models',{}):
                raise RuntimeError('Unexpected learned-depth model loaded in RGB-D-only sweep')
            report['evaluation_row']=row
            (folder/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
            rows.append(row)
            thumb=Image.fromarray(rgb).resize((320,240))
            draw=ImageDraw.Draw(thumb);draw.rectangle((0,0,320,24),fill='white')
            draw.text((5,5),f'{case["id"]}: ({x:.2f}, {y:.2f}), support {h:.2f}m / {row["status"]}',fill='black')
            thumbnails.append(thumb)
            summary=summarize(rows)
            write_table(args.output,rows,summary,references)
            print(json.dumps(row),flush=True)
    sheet=Image.new('RGB',(960,1440),'white')
    for i,thumb in enumerate(thumbnails):sheet.paste(thumb,((i%3)*320,(i//3)*240))
    sheet.save(args.output/'contact-sheet.jpg')
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)
    return 0 if summary['failed']==0 else 1


if __name__=='__main__':
    raise SystemExit(main())
