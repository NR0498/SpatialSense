"""Controlled P14 arm-occlusion captures and fixed-threshold DINO diagnostics."""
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

from perception.box_sanity import check_box_sanity
from perception.geometry import clip_box
from .compare_perception import CUBE_BOX_SANITY, QUERY
from .scene import Camera, TabletopScene


def capture(scene):
    c=scene.camera
    frame=p.getCameraImage(c.width,c.height,p.computeViewMatrix(c.eye,c.target,c.up),
        c.projection_matrix(),shadow=1,renderer=scene.renderer,physicsClientId=scene.client)
    ids=np.asarray(frame[4]).reshape(c.height,c.width)
    return ids


def object_mask(ids,body):
    return (ids>=0)&((ids&((1<<24)-1))==body)


def setup(camera):
    scene=TabletopScene(camera)
    support=scene._box((.055,.055,.08),(.03,.15,.83),(.45,.45,.45,1),0)
    cube=scene.spawn_cube((.03,.15))
    p.resetBasePositionAndOrientation(cube,(.03,.15,.9275),(0,0,0,1),physicsClientId=scene.client)
    scene.step()
    return scene,cube,support


def prepare(output):
    source=Path('control/sim/runs/rgbd-red-gated-640-01/P14')
    old=json.loads((source/'comparison.json').read_text())
    camera=Camera(**old['camera'])
    output.mkdir(parents=True,exist_ok=False)
    (output/'occlusion_sweep_source.py').write_bytes(Path(__file__).read_bytes())
    scene,cube,support=setup(camera)
    try:
        rgb,depth=scene.render_rgbd()
        assert np.array_equal(rgb,np.asarray(Image.open(source/'rgb.png')))
        assert np.array_equal(depth,np.load(source/'depth_m.npy'))
        truth=p.getBasePositionAndOrientation(cube,physicsClientId=scene.client)
        initial={name:p.getJointState(scene.robot,j,physicsClientId=scene.client)[0] for name,j in scene.joints.items()}
        clear_scene,clear_cube,_=setup(camera)
        try:
            p.removeBody(clear_scene.robot,physicsClientId=clear_scene.client)
            clear=object_mask(capture(clear_scene),clear_cube)
        finally:clear_scene.close()
        np.save(output/'unobstructed_cube_mask.npy',clear)
        vv,uu=np.nonzero(clear);bounds=[int(uu.min()),int(vv.min()),int(uu.max()+1),int(vv.max()+1)]
        def pose(delta):
            for name,j in scene.joints.items():
                p.resetJointState(scene.robot,j,initial[name]+(delta if name=='shoulder_pan' else 0),
                                 targetVelocity=0,physicsClientId=scene.client)
            p.performCollisionDetection(physicsClientId=scene.client)
            collisions=[]
            for body in (cube,support):
                collisions.extend(c for c in p.getContactPoints(scene.robot,body,physicsClientId=scene.client) if c[8]<-1e-5)
            mask=object_mask(capture(scene),cube)
            return dict(shoulder_pan_delta_rad=float(delta),occlusion_percent=float(100*np.count_nonzero(clear&~mask)/clear.sum()),
                        visible_cube_pixels=int(mask.sum()),penetrating_cube_or_support=bool(collisions))
        # Pose search is based only on geometry, before any model runs.
        # Positive pan along a single trajectory; retain the original pose for 71%.
        samples=[pose(float(delta)) for delta in np.linspace(0,.18,181)]
        (output/'pose-search.json').write_text(json.dumps(samples,indent=2)+'\n')
        choices=[]
        for target in (20.,40.,55.):
            valid=[r for r in samples if not r['penetrating_cube_or_support']]
            best=min(valid,key=lambda r:abs(r['occlusion_percent']-target))
            if abs(best['occlusion_percent']-target)>3:
                raise RuntimeError(f'Pose search did not reach {target}%: nearest {best}; inspect search before inference')
            choices.append(dict(best,target_occlusion_percent=target))
        choices.append(dict(samples[0],target_occlusion_percent=71.))
        for index,choice in enumerate(choices,1):
            folder=output/f'O{index:02d}';folder.mkdir()
            check=pose(choice['shoulder_pan_delta_rad'])
            assert check=={key:choice[key] for key in check}
            assert not check['penetrating_cube_or_support']
            assert p.getBasePositionAndOrientation(cube,physicsClientId=scene.client)==truth
            rgb,depth=scene.render_rgbd()
            Image.fromarray(rgb).save(folder/'rgb.png');np.save(folder/'depth_m.npy',depth)
            choice['id']=folder.name
            choice['joint_positions_rad']={name:initial[name]+(choice['shoulder_pan_delta_rad'] if name=='shoulder_pan' else 0) for name in initial}
            (folder/'pose.json').write_text(json.dumps(choice,indent=2)+'\n')
        manifest=dict(source=str(source),camera=asdict(camera),intrinsics=camera.intrinsics(),
            fixed_cube_pose=truth,cube_size_m=.035,unobstructed_cube_pixels=int(clear.sum()),
            unobstructed_cube_bbox=bounds,query=QUERY,box_threshold=.35,text_threshold=.25,
            cube_candidate_association='Diagnostic IoU >0.3 against full unobstructed cube bbox; not production selection',
            pose_selection='Nearest target percentage on 0..0.18 rad shoulder_pan grid, 0.001 rad step. No model score used.',
            cases=choices,scope='Static pose captures, no dynamics after arm reset. Same cube/camera/light parameters. Arm-dependent shadows/context may change.')
        (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print(json.dumps(choices,indent=2),flush=True)
    finally:scene.close()


def bbox_iou(box,reference):
    x1,y1,x2,y2=box;a,b,c,d=reference
    inter=max(0,min(x2,c)-max(x1,a))*max(0,min(y2,d)-max(y1,b))
    return inter/((x2-x1)*(y2-y1)+(c-a)*(d-b)-inter)


def infer(output):
    from perception.detect import detect_objects
    from perception.runtime import model_session,model_manifest
    os.environ.setdefault('HF_HOME',str(Path(__file__).resolve().parents[2]/'.cache/huggingface'))
    os.environ['SPATIALSENSE_OFFLINE']='1'
    if (output/'results.json').exists():raise ValueError('Inference evidence already exists')
    manifest=json.loads((output/'manifest.json').read_text());rows=[];panels=[];crops=[]
    for case in manifest['cases']:
        folder=output/case['id'];rgb=np.asarray(Image.open(folder/'rgb.png').convert('RGB'));depth=np.load(folder/'depth_m.npy')
        detected=detect_objects(rgb,QUERY,box_threshold=.35,text_threshold=.25)
        with model_session('detect') as (processor,model,target):
            inputs=processor(images=rgb,text=QUERY,return_tensors='pt').to(target)
            raw=model(**inputs)
            processed=processor.post_process_grounded_object_detection(raw,input_ids=inputs.input_ids,
                threshold=0.,text_threshold=.25,target_sizes=[rgb.shape[:2]])[0]
            proposals=[]
            for index,(score,box) in enumerate(zip(processed['scores'].cpu().tolist(),processed['boxes'].cpu().numpy())):
                box=clip_box(box,rgb.shape).tolist()
                proposals.append(dict(index=index,confidence=score,box_xyxy=box,
                    cube_bbox_iou=bbox_iou(box,manifest['unobstructed_cube_bbox'])))
            proposals.sort(key=lambda r:(-r['confidence'],*r['box_xyxy']))
        assert len(detected)==sum(r['confidence']>.35 for r in proposals)
        (folder/'all-proposals.json').write_text(json.dumps(proposals,indent=2)+'\n')
        associated=[r for r in proposals if r['cube_bbox_iou']>.3]
        cube_best=associated[0] if associated else None
        selected=detected[0] if detected else None
        gate=check_box_sanity(selected['box_xyxy'],rgb.shape,manifest['intrinsics'],CUBE_BOX_SANITY,depth) if selected else None
        row=dict(id=case['id'],occlusion_percent=case['occlusion_percent'],visible_cube_pixels=case['visible_cube_pixels'],
            shoulder_pan_delta_rad=case['shoulder_pan_delta_rad'],cube_candidate_confidence=cube_best['confidence'] if cube_best else None,
            cube_candidate_above_threshold=bool(cube_best and cube_best['confidence']>.35),
            returned_detection_count=len(detected),selected_confidence=selected['confidence'] if selected else None,
            selected_cube_bbox_iou=bbox_iou(selected['box_xyxy'],manifest['unobstructed_cube_bbox']) if selected else None,
            selected_gate_status=gate['status'] if gate else 'no_detection',gate_reason=gate['reason'] if gate else None)
        details=dict(**row,cube_best_proposal=cube_best,detections=detected,selected_gate=gate,models=model_manifest())
        (folder/'detections.json').write_text(json.dumps(details,indent=2)+'\n');rows.append(row)
        panel=Image.new('RGB',(640,510),'white');panel.paste(Image.fromarray(rgb),(0,30))
        label=f'{case["id"]}: {case["occlusion_percent"]:.2f}% hidden; cube score {row["cube_candidate_confidence"]:.4f}'
        ImageDraw.Draw(panel).text((8,8),label,fill='black');panels.append(panel)
        a,b,c,d=manifest['unobstructed_cube_bbox'];cx,cy=(a+c)//2,(b+d)//2
        crop=Image.fromarray(rgb).crop((cx-50,cy-50,cx+50,cy+50)).resize((300,300),Image.Resampling.NEAREST)
        close=Image.new('RGB',(300,330),'white');close.paste(crop,(0,30));ImageDraw.Draw(close).text((5,8),label,fill='black');crops.append(close)
        print(json.dumps(row),flush=True)
    with (output/'results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (output/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
    sheet=Image.new('RGB',(2560,510),'white');zoom=Image.new('RGB',(1200,330),'white')
    for i,(panel,crop) in enumerate(zip(panels,crops)):sheet.paste(panel,(640*i,0));zoom.paste(crop,(300*i,0))
    sheet.save(output/'rgb-comparison.png');zoom.save(output/'occlusion-closeups.png')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','infer'])
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    (prepare if args.action=='prepare' else infer)(args.output)


if __name__=='__main__':main()
