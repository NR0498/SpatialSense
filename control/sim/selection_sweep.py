"""Multi-object identity evaluation, independent of placement/IK accuracy."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image,ImageDraw
import pybullet as p
from .scene import Camera,TabletopScene
from .pick_lift import Arm,HOME,OPEN
from perception.localize import locate_object
from perception.detect import detect_objects
from perception.segment import segment_object
from perception.box_sanity import BoxSanityConfig

COLORS={'red':(.9,.1,.1,1),'blue':(.1,.2,.9,1),'green':(.1,.8,.15,1)}
QUERY='the red cube'


def classify_selection(result,mask,body_ids,objects):
    """Associate selected SAM mask with visible simulator body masks, for scoring only."""
    scores=[]
    if mask is not None and mask.any():
        for obj in objects:
            truth=body_ids==obj['body_id'];intersection=int(np.count_nonzero(mask & truth))
            scores.append(dict(label=obj['label'],body_id=obj['body_id'],target=obj['target'],
                intersection_px=intersection,purity=intersection/int(mask.sum()),
                iou=intersection/max(1,int(np.count_nonzero(mask | truth)))))
    if result['status']!='ok':return dict(category='no_detection',reason=result['status'],selected_object=None,overlaps=scores)
    if scores:
        best=max(scores,key=lambda s:s['intersection_px'])
        if best['purity']>=.5 and best['iou']>=.3:
            return dict(category='correct_selection' if best['target'] else 'wrong_object_selection',
                        reason='mask_associated_to_visible_body',selected_object=best['label'],overlaps=scores)
    return dict(category='no_detection',reason='no_unambiguous_object_association',selected_object=None,overlaps=scores)


def make_trials(seed):
    rng=np.random.default_rng(seed);trials=[]
    counts=np.array([2]*6+[3]*7+[4]*7);rng.shuffle(counts)
    two=0
    for count in counts:
        specs=[('red','cube')]
        if count==2:
            specs.append(('blue','cube') if two%2==0 else ('red','sphere'));two+=1
        else:
            specs += [('blue','cube'),('red','sphere')]
            if count==4:specs.append([('green','sphere'),('green','cube'),('blue','sphere')][int(rng.integers(3))])
        rng.shuffle(specs);objects=[]
        for color,shape in specs:
            for _ in range(10000):
                xy=rng.uniform([-.06,-.13],[.14,.13])
                if all(np.linalg.norm(xy-np.array(o['xy']))>=.065 for o in objects):break
            else:raise RuntimeError('Cannot place nonoverlapping objects')
            objects.append(dict(label=f'{color} {shape}',color=color,shape=shape,xy=xy.tolist(),target=(color,shape)==('red','cube')))
        trials.append(objects)
    return trials


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--seed',type=int,default=20261014);args=parser.parse_args()
    os.environ.setdefault('HF_HOME',str(Path.cwd()/'.cache/huggingface'));os.environ['SPATIALSENSE_OFFLINE']='1'
    args.output.mkdir(parents=True,exist_ok=False);trials=make_trials(args.seed);camera=Camera()
    manifest=dict(seed=args.seed,trials=trials,query=QUERY,effective_dino_query=QUERY+'.',box_threshold=.35,text_threshold=.25,
        target_present_all_trials=True,object_size_m=.035,minimum_spawn_separation_m=.065,
        identity_rule='SAM overlap with visible body IDs: purity >=0.5 and IoU >=0.3; majority target correct, majority distractor wrong; otherwise no accepted identity',
        no_detection_definition='No accepted object selection, with raw pipeline status and association failures separately logged',
        scope='Perception selection only; no physical grasp, IK, calibration or placement score',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');(args.output/'selection_sweep_source.py').write_bytes(Path(__file__).read_bytes())
    rows=[];posters=[]
    for index,specs in enumerate(trials,1):
        name=f'S{index:02d}';folder=args.output/name;folder.mkdir()
        with TabletopScene(camera) as scene:
            Arm(scene).move(HOME,OPEN);objects=[]
            for spec in specs:
                body=scene.spawn_object(spec['shape'],spec['xy'],COLORS[spec['color']]);objects.append(dict(spec,body_id=body))
            scene.step();rgb,depth=scene.render_rgbd()
            capture=p.getCameraImage(camera.width,camera.height,p.computeViewMatrix(camera.eye,camera.target,camera.up),camera.projection_matrix(),shadow=1,renderer=scene.renderer,flags=p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,physicsClientId=scene.client)
            assert np.array_equal(rgb,np.asarray(capture[2],dtype=np.uint8).reshape(camera.height,camera.width,4)[:,:,:3])
            raw=np.asarray(capture[4]).reshape(camera.height,camera.width);ids=np.where(raw<0,-1,raw & ((1<<24)-1))
            for obj in objects:
                obj['true_position_world_m']=list(p.getBasePositionAndOrientation(obj['body_id'],physicsClientId=scene.client)[0]);obj['visible_pixels']=int(np.count_nonzero(ids==obj['body_id']))
            observed={}
            def detect(image,query):
                detections=detect_objects(image,query);observed['detections']=detections;return detections
            def segment(image,box):
                segmented=segment_object(image,box);observed['mask']=segmented['mask'];return segmented
            # Transparent instrumentation: call real functions, capture their outputs unchanged.
            # Simulator IDs are never supplied to perception.
            with patch('perception.localize.detect_objects',side_effect=detect),patch('perception.localize.segment_object',side_effect=segment):
                result=locate_object(rgb,QUERY,intrinsics=camera.intrinsics(),external_depth_map=depth,target_mode='grasp-center',box_sanity=BoxSanityConfig(expected_size_m=.035))
            identity=classify_selection(result,observed.get('mask'),ids,objects)
            report=dict(id=name,query=QUERY,objects=objects,perception=result,candidates=observed.get('detections',[]),selection=identity)
            (folder/'result.json').write_text(json.dumps(report,indent=2)+'\n');Image.fromarray(rgb).save(folder/'rgb.png');np.save(folder/'depth_m.npy',depth);np.save(folder/'body_ids.npy',ids)
            overlay=rgb.copy()
            if 'mask' in observed:
                mask=observed['mask'];np.save(folder/'selected_mask.npy',mask);overlay[mask]=(overlay[mask]*.5+np.array([255,100,230])*.5).astype('uint8')
            im=Image.fromarray(overlay);d=ImageDraw.Draw(im)
            if result['box_xyxy']:d.rectangle(result['box_xyxy'],outline='magenta',width=2)
            for obj in objects:
                ys,xs=np.nonzero(ids==obj['body_id'])
                if len(xs):d.text((int(xs.min()),int(ys.min())-12),obj['label'],fill='black',stroke_width=1,stroke_fill='white')
            d.rectangle((0,0,640,38),fill='#101925');d.text((8,8),f'{name}: {identity["category"]} | selected: {identity["selected_object"]}',fill='white')
            im.save(folder/'annotated.png');posters.append(im.resize((320,240)))
            row=dict(id=name,object_count=len(objects),objects='; '.join(o['label'] for o in objects),category=identity['category'],reason=identity['reason'],selected=identity['selected_object'],pipeline_status=result['status'],confidence=result['confidence'])
            rows.append(row)
            with (args.output/'results.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(rows)
            print(json.dumps(row),flush=True)
    summary=dict(trials=20,counts={c:sum(r['category']==c for r in rows) for c in ['correct_selection','wrong_object_selection','no_detection']},
        raw_no_detection=sum(r['pipeline_status']=='no_detection' for r in rows),association_failures=sum(r['reason']=='no_unambiguous_object_association' for r in rows))
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    sheet=Image.new('RGB',(1280,1200))
    for i,im in enumerate(posters):sheet.paste(im,((i%4)*320,(i//4)*240))
    sheet.save(args.output/'contact-sheet.jpg');print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
