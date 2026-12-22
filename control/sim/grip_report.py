"""Verify and summarize a completed paired grip evaluation; never rerun motion."""
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image
from .grip_evaluate import hashes
from .geometry_pick import specifications, score_settle
from .pick_lift import score_hold


def report(root):
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text())
    rows = json.loads((root / 'results.json').read_text())
    summary = json.loads((root / 'summary.json').read_text())
    assert not manifest['development'] and len(rows) == 28
    assert manifest['specs'] == specifications(28, manifest['seed'])
    assert hashes() == manifest['source_sha256']
    frozen = json.loads((Path(manifest['frozen_development']) / 'manifest.json').read_text())
    assert frozen['source_sha256'] == manifest['source_sha256']
    flat, phases, cards = [], [], []
    for pair in rows:
        case, spec = pair['id'], pair['spec']
        old, new = root / case / 'legacy', root / case / 'improved'
        assert np.array_equal(np.asarray(Image.open(old / 'rgb.png')), np.asarray(Image.open(new / 'rgb.png')))
        assert np.array_equal(np.load(old / 'depth_m.npy'), np.load(new / 'depth_m.npy'))
        if (old / 'mask.npy').exists():
            assert np.array_equal(np.load(old / 'mask.npy'), np.load(new / 'mask.npy'))
        for branch, folder in (('legacy', old), ('improved', new)):
            result = json.loads((folder / 'result.json').read_text())
            trace = json.loads((folder / 'trajectory.json').read_text())
            if result.get('lift'):
                holds = [x for x in trace if x['phase'] == 'hold']
                last = holds[-1]
                assert score_hold(holds, result['true_initial_center_world_m'][2],
                                  float(np.linalg.norm(np.array(last['cube_world_m']) - last['tcp_world_m']))) == result['lift']
            if result.get('placement'):
                assert score_settle(json.loads((folder / 'settle_checks.json').read_text())) == result['placement']
            row = dict(id=case, branch=branch, kind=spec['kind'], color=spec['color'],
                       pickup_x_m=spec['xy'][0], pickup_y_m=spec['xy'][1], success=result['success'],
                       category=result['category'], stage=result['stage'],
                       lift_success=bool(result.get('lift') and result['lift']['success']),
                       placement_executed=bool(result.get('placement')), dx_mm=None, dy_mm=None,
                       resting_dz_mm=None, xy_error_mm=None)
            if result.get('placement'):
                pos, goal = np.array(result['final_center_world_m']), np.array(result['destination_center_world_m'])
                error = pos - [goal[0], goal[1], .75 + spec['size_m'] / 2]
                row.update(dx_mm=error[0] * 1000, dy_mm=error[1] * 1000, resting_dz_mm=error[2] * 1000,
                           xy_error_mm=result['placement']['max_xy_error_m'] * 1000)
            flat.append(row)
            ends = {phase: [x for x in trace if x['phase'] == phase][-1]
                    for phase in dict.fromkeys(x['phase'] for x in trace)}
            phase_row = dict(id=case, branch=branch, kind=spec['kind'])
            for a, b, label in (('grasp', 'hold', 'grasp_to_hold_local_drift_mm'),
                                ('hold', 'transfer', 'transfer_local_drift_mm')):
                phase_row[label] = None
                if a in ends and b in ends:
                    phase_row[label] = float(np.linalg.norm(np.array(ends[b]['object_from_tcp_local_m']) - ends[a]['object_from_tcp_local_m']) * 1000)
            for a, b, label in (('lower', 'release', 'opening_object_xy_motion_mm'),
                                ('release', 'retreat', 'post_open_object_xy_motion_mm')):
                phase_row[label] = None
                if a in ends and b in ends:
                    phase_row[label] = float(np.linalg.norm(np.array(ends[b]['cube_world_m'][:2]) - ends[a]['cube_world_m'][:2]) * 1000)
            phases.append(phase_row)
        label = html.escape(f"{case} {spec['color']} {spec['kind']} | before {pair['legacy_category']} | after {pair['improved_category']}")
        cards.append(f'<section><h2>{label}</h2><p>Pickup XY {spec["xy"]} m. Same acquisition in both branches.</p>'
                     f'<img src="{case}/legacy/rgb.png"><div><img src="{case}/legacy/final.png">'
                     f'<img src="{case}/improved/final.png"></div>'
                     f'<p>Final: legacy left, revised right. <a href="{case}/legacy/result.json">Legacy log</a> · '
                     f'<a href="{case}/improved/result.json">Revised log</a></p></section>')
    for name, values in (('placement-comparison.csv', flat), ('phase-audit.csv', phases)):
        with (root / name).open('x', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    stats = {}
    for kind in summary['legacy']['by_shape']:
        data = {b: [r for r in flat if r['kind'] == kind and r['branch'] == b and r['placement_executed']]
                for b in ('legacy', 'improved')}
        ids = set(r['id'] for r in data['legacy']) & set(r['id'] for r in data['improved'])
        stats[kind] = {}
        for branch in data:
            all_rows, matched = data[branch], [r for r in data[branch] if r['id'] in ids]
            def mean(values, key):
                return float(np.mean([r[key] for r in values])) if values else None
            stats[kind][branch] = dict(executed=len(all_rows), mean_xy_mm=mean(all_rows, 'xy_error_mm'),
                                      max_xy_mm=max((r['xy_error_mm'] for r in all_rows), default=None),
                                      matched_executed=len(matched), matched_mean_xy_mm=mean(matched, 'xy_error_mm'))
    (root / 'accuracy-summary.json').write_text(json.dumps(stats, indent=2) + '\n')
    baseline = json.loads(Path('data/near-expansion-audit/frozen_before.json').read_text())
    assert all(hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest for name, digest in baseline.items())
    verification = dict(trials=28, paired_rgbd_and_masks_equal=True, source_frozen_since_development=True,
                        all_executed_holds_and_placements_rescored=True, random_seed_reproduced=True,
                        frozen_files_unchanged=len(baseline), summary=summary)
    (root / 'verification.json').write_text(json.dumps(verification, indent=2) + '\n')
    headings = ''.join(f'<tr><td>{kind}</td><td>{summary["legacy"]["by_shape"][kind]["successes"]}/7</td>'
                       f'<td>{summary["improved"]["by_shape"][kind]["successes"]}/7</td></tr>' for kind in stats)
    (root / 'index.html').write_text('''<!doctype html><meta charset="utf-8"><title>Paired cube grip evaluation</title>
<style>body{font:17px system-ui;background:#101925;color:#edf5fc;max-width:1400px;margin:30px auto;padding:16px}
img{width:48%;margin:4px}section{border-top:1px solid #456;margin:30px 0}td,th{padding:10px}a{color:#44e4ff}</style>
<h1>Paired jaw/control evaluation: 28 fresh held-out positions</h1>
<p>Same acquisition RGB-D, mask, fitted center, solved calibration and destination XY.
Revised branch changes jaw collision fidelity and manipulation policy; no held-out tuning.</p>
<table><tr><th>Object</th><th>Legacy placement</th><th>Revised placement</th></tr>''' + headings + '''</table>
<p><a href="placement-comparison.csv">Full outcomes and signed placement XYZ</a> ·
<a href="phase-audit.csv">Physical phase audit</a> · <a href="accuracy-summary.json">Accuracy with denominators</a> ·
<a href="verification.json">Verification</a></p>''' + '\n'.join(cards))
    print(json.dumps(dict(summary=summary, accuracy=stats), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    report(parser.parse_args().run)
