"""Pair RGB-D sweep CSVs only after exact scene-capture and truth verification."""
import argparse
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def read_rows(root):
    with (root/'rgbd-results.csv').open() as f:
        rows=list(csv.DictReader(f))
    mapped={r['id']:r for r in rows}
    if len(mapped)!=len(rows):raise ValueError('Duplicate scene IDs')
    return mapped


def metrics(rows, prefix):
    keys=['world_dx_cm','world_dy_cm','world_dz_cm','horizontal_error_cm',
          'camera_dx_cm','camera_dy_cm','camera_dz_cm','total_error_cm']
    out={}
    for key in keys:
        values=np.array([r[prefix+key] for r in rows if r.get(prefix+key) is not None],dtype=float)
        if values.size:
            out[key]=dict(n=int(values.size),mean=float(values.mean()),
                mean_absolute=float(np.abs(values).mean()),rmse=float(np.sqrt(np.mean(values**2))),
                max_absolute=float(np.abs(values).max()))
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before',type=Path,default=Path('control/sim/runs/rgbd-sweep-640-01'))
    parser.add_argument('--after',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    before,after=read_rows(args.before),read_rows(args.after)
    if set(before)!=set(after):raise ValueError('Scene ID sets differ')
    manifests=[json.loads((p/'manifest.json').read_text()) for p in (args.before,args.after)]
    for key in ('cases','camera','intrinsics','calibration_sha256'):
        if manifests[0][key]!=manifests[1][key]:raise ValueError(f'Mismatched {key}')
    args.output.mkdir(parents=True,exist_ok=False)
    rows=[];verified=[];settings=[]
    metric_keys=sorted({k for r in before.values() for k in r if k.endswith('_cm')})
    for scene in before:
        folders=[root/scene for root in (args.before,args.after)]
        for name in ('rgb.png','depth_m.npy'):
            arrays=[np.asarray(Image.open(f/name)) if name.endswith('.png') else np.load(f/name) for f in folders]
            if not np.array_equal(*arrays):raise ValueError(f'{scene}: {name} capture differs')
        reports=[json.loads((f/'comparison.json').read_text()) for f in folders]
        for axis in 'xyz':
            if abs(float(before[scene][f'true_{axis}_m'])-float(after[scene][f'true_{axis}_m']))>1e-12:
                raise ValueError(f'{scene}: true pose differs')
        for index,report in enumerate(reports):
            if report['depth_source']!='pybullet_metric_depth' or report['target_mode']!='grasp-center':
                raise ValueError('Expected RGB-D grasp-center only')
            if 'depth' in report.get('models',{}):raise ValueError('Learned depth loaded')
            csvrow=(before,after)[index][scene]
            for key in metric_keys:
                if csvrow.get(key):
                    if float(csvrow[key])!=report['evaluation_row'][key]:raise ValueError('CSV/report mismatch')
        a,b=reports
        if b['query']!='a red cube.' or b['detector_settings']!={'processor_text':'a red cube.','box_threshold':.35,'text_threshold':.25}:
            raise ValueError('Unexpected new query/thresholds')
        row=dict(id=scene,**{f'true_{axis}_m':float(before[scene][f'true_{axis}_m']) for axis in 'xyz'},
                 before_status=before[scene]['status'],after_status=after[scene]['status'],
                 before_confidence=a['perception']['confidence'],after_confidence=b.get('perception',{}).get('confidence'),
                 gate_status=b.get('perception',{}).get('box_sanity',{}).get('status'),
                 gate_reason=b.get('perception',{}).get('box_sanity',{}).get('reason'))
        for prefix,csvrow in [('before_',before[scene]),('after_',after[scene])]:
            row.update({prefix+k:float(csvrow[k]) if csvrow.get(k) else None for k in metric_keys})
        row['total_error_change_cm']=(row['after_total_error_cm']-row['before_total_error_cm']
                                     if row['after_total_error_cm'] is not None else None)
        rows.append(row);verified.append(scene)
        settings.append(dict(id=scene,query=b['query'],detector=b['detector_settings'],gate=b['box_sanity_config']))
    matched=[r for r in rows if r['before_status']==r['after_status']=='ok']
    summary=dict(before=str(args.before),after=str(args.after),verified_identical_rgb_depth_truth=verified,
        before_status_counts=dict(Counter(r['before_status'] for r in rows)),
        after_status_counts=dict(Counter(r['after_status'] for r in rows)),
        before_all=metrics(rows,'before_'),after_returned_targets=metrics(rows,'after_'),
        matched_returned_targets_n=len(matched),matched_before=metrics(matched,'before_'),matched_after=metrics(matched,'after_'),
        inference_settings=settings,scope='Paired rerun, same scenes. Query and gate changed together; no isolated attribution. Rejections are not zero-error successes.',
        csv_sha256={label:hashlib.sha256((root/'rgbd-results.csv').read_bytes()).hexdigest() for label,root in [('before',args.before),('after',args.after)]})
    with (args.output/'paired-results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (args.output/'paired-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    def xyz(row,prefix,frame):
        return ', '.join(f'{row[prefix+frame+"_d"+axis+"_cm"]:+.3f}' if row[prefix+frame+'_d'+axis+'_cm'] is not None else '—' for axis in 'xyz')
    def number(value):return '—' if value is None else f'{value:.3f}'
    lines=['# RGB-D branch — identical-scene before/after','',
        'Before: `the colored cube.` without size gate. After: `a red cube.` with size gate. Box/text thresholds unchanged at 0.35/0.25.',
        'All 18 scenes have exactly equal RGB pixels and metric-depth arrays, matching K, camera, calibration and settled cube truth.',
        'All errors are signed prediction minus true center, in centimeters. World X/Y are table-plane offsets, Z is height.',
        'Camera X is right, Y is down, Z is optical depth. Total is the world 3D norm. Rejections have no target/error.',
        'Both sides use aligned RGB-D and grasp-center; no monocular results are included in this paired comparison.', '',
        '| Scene | Before world dX,dY,dZ | After world dX,dY,dZ | Before camera dX,dY,dZ | After camera dX,dY,dZ | Before total | After total | After status |',
        '|---|---|---|---|---|---:|---:|---|']
    for r in rows:
        lines.append(f'| {r["id"]} | {xyz(r,"before_","world")} | {xyz(r,"after_","world")} | {xyz(r,"before_","camera")} | {xyz(r,"after_","camera")} | {number(r["before_total_error_cm"])} | {number(r["after_total_error_cm"])} | {r["after_status"]} |')
    lines+=['','## Coverage and aggregate errors','',f'Before statuses: {summary["before_status_counts"]}; after: {summary["after_status_counts"]}.',
            f'Matched returned-target subset: {len(matched)}/{len(rows)}. No dropped rows or zero substitution.', '',
            '| Metric | Before mean absolute | After mean absolute | Before worst absolute | After worst absolute |','|---|---:|---:|---:|---:|']
    for key,b in summary['before_all'].items():
        a=summary['after_returned_targets'].get(key,{})
        lines.append(f'| {key} | {number(b["mean_absolute"])} | {number(a.get("mean_absolute"))} | {number(b["max_absolute"])} | {number(a.get("max_absolute"))} |')
    lines+=['','The JSON also reports before/after metrics on the identical retained subset, so a lower mean cannot hide rejection-based selection.',
            'This validates the combined prompt-plus-gate change on the original scenes; it does not isolate prompt versus gate effects or establish held-out generalization.',
            'The original monocular single-scene numbers remain historical reference in the original report, not a live branch here.','']
    (args.output/'paired-comparison.md').write_text('\n'.join(lines))
    print(json.dumps({k:v for k,v in summary.items() if k not in ('inference_settings','matched_before','matched_after')},indent=2))


if __name__=='__main__':main()
