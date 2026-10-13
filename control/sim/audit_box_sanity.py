"""Replay the size gate on saved detections/depth, without rerunning models."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
from perception.box_sanity import check_box_sanity
from .compare_perception import CUBE_BOX_SANITY


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path('control/sim/runs/rgbd-sweep-640-01'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    files=sorted(args.source.glob('P*/comparison.json'))
    if not files:raise ValueError('No saved per-scene comparisons found')
    args.output.mkdir(parents=True,exist_ok=False)
    rows=[];records=[]
    for file in files:
        report=json.loads(file.read_text());depth_file=file.parent/'depth_m.npy'
        depth=np.load(depth_file)
        box=report['perception']['box_xyxy']
        check=check_box_sanity(box,depth.shape,report['intrinsics'],CUBE_BOX_SANITY,depth)
        row=dict(scene=file.parent.name,status=check['status'],reason=check['reason'],
            image_area_fraction=check['image_area_fraction'],
            projected_area_ratio=check.get('projected_area_ratio'),
            reference_depth_m=check.get('reference_depth_m'),
            original_confidence=report['perception']['confidence'])
        rows.append(row)
        records.append(dict(**row,check=check,original_query=report['query'],
            source=str(file),source_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
            depth_sha256=hashlib.sha256(depth_file.read_bytes()).hexdigest()))
    with (args.output/'box-sanity.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    audit=dict(scope='Counterfactual gate-only replay of saved boxes; no fresh detection, no candidate reselection, no new accuracy claim.',
        config=asdict(CUBE_BOX_SANITY),source=str(args.source),
        gate_sha256=hashlib.sha256(Path('perception/box_sanity.py').read_bytes()).hexdigest(),
        counts={state:sum(r['status']==state for r in rows) for state in ('accepted','rejected','review_required')},scenes=records)
    (args.output/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    (args.output/'box_sanity_source.py').write_bytes(Path('perception/box_sanity.py').read_bytes())
    print(json.dumps({'config':audit['config'],'counts':audit['counts'],'rows':rows},indent=2))


if __name__=='__main__':main()
