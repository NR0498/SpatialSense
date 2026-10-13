"""Inspect saved P14 detector candidates and matched-height visibility, offline."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pybullet as p
from perception.box_sanity import check_box_sanity
from .compare_perception import CUBE_BOX_SANITY
from perception.detect import detect_objects
from perception.geometry import clip_box
from perception.runtime import model_session, model_manifest
from .evaluate_rgbd import cases
from .scene import Camera, TabletopScene


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path('control/sim/runs/rgbd-red-gated-640-01'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    os.environ.setdefault('HF_HOME',str(Path(__file__).resolve().parents[2]/'.cache/huggingface'))
    os.environ['SPATIALSENSE_OFFLINE']='1'
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'inspect_p14_source.py').write_bytes(Path(__file__).read_bytes())
    rgb=np.asarray(Image.open(args.source/'P14/rgb.png').convert('RGB'))
    detections=detect_objects(rgb,'a red cube.',box_threshold=.35,text_threshold=.25)
    saved=json.loads((args.source/'P14/comparison.json').read_text())
    np.testing.assert_allclose(detections[0]['box_xyxy'],saved['perception']['box_xyxy'],rtol=0,atol=1e-5)
    np.testing.assert_allclose(detections[0]['confidence'],saved['perception']['confidence'],rtol=0,atol=1e-6)
    # Save all raw query proposals as well, without imposing the production score cutoff.
    with model_session('detect') as (processor,model,target):
        inputs=processor(images=rgb,text='a red cube.',return_tensors='pt').to(target)
        outputs=model(**inputs)
        full=processor.post_process_grounded_object_detection(outputs,input_ids=inputs.input_ids,
            threshold=0.,text_threshold=.25,target_sizes=[rgb.shape[:2]])[0]
        proposals=[]
        labels=full.get('text_labels',[])
        for index,(score,box) in enumerate(zip(full['scores'].cpu().tolist(),full['boxes'].cpu().numpy())):
            try:box=clip_box(box,rgb.shape).tolist()
            except ValueError:continue
            proposals.append(dict(proposal_index=index,confidence=score,box_xyxy=box,
                phrase=labels[index] if len(labels) else None,passes_box_threshold=score>.35))
        proposals.sort(key=lambda r:(-r['confidence'],*r['box_xyxy']))
    assert len([r for r in proposals if r['passes_box_threshold']])==len(detections)
    (args.output/'all-proposals.json').write_text(json.dumps(proposals,indent=2)+'\n')
    with (args.output/'all-proposals.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['rank','proposal_index','confidence','x1','y1','x2','y2','phrase','passes_box_threshold'])
        writer.writeheader()
        for rank,r in enumerate(proposals,1):
            writer.writerow(dict(rank=rank,**{k:v for k,v in r.items() if k!='box_xyxy'},**dict(zip(['x1','y1','x2','y2'],r['box_xyxy']))))
    scene_cases={r['id']:r for r in cases()}
    ids=['P01','P02','P08','P14'];panels=[];closeups=[];visibility=[]
    for name in ids:
        case=scene_cases[name];source=args.source/name
        report=json.loads((source/'comparison.json').read_text());camera=Camera(**report['camera'])
        original=np.asarray(Image.open(source/'rgb.png').convert('RGB'))
        with TabletopScene(camera) as scene:
            x,y,h=case['x'],case['y'],case['support_height_m']
            if h:scene._box((.055,.055,h/2),(x,y,scene.table_height+h/2),(.45,.45,.45,1),0)
            cube=scene.spawn_cube((x,y))
            p.resetBasePositionAndOrientation(cube,(x,y,scene.table_height+h+.0175),(0,0,0,1),physicsClientId=scene.client)
            scene.step()
            actual,depth=scene.render_rgbd()
            assert np.array_equal(actual,original)
            assert np.array_equal(depth,np.load(source/'depth_m.npy'))
            def capture():
                return p.getCameraImage(camera.width,camera.height,p.computeViewMatrix(camera.eye,camera.target,camera.up),
                    camera.projection_matrix(),shadow=1,renderer=scene.renderer,physicsClientId=scene.client)
            def mask(capture):
                ids=np.asarray(capture[4]).reshape(camera.height,camera.width)
                return (ids>=0)&((ids&((1<<24)-1))==cube)
            visible=mask(capture())
            contacts=len(p.getContactPoints(cube,scene.robot,physicsClientId=scene.client))
            # Diagnostic only: remove robot after capture, without stepping/changing cube pose.
            p.removeBody(scene.robot,physicsClientId=scene.client)
            unobstructed=capture();clear=mask(unobstructed)
            clear_rgb=np.asarray(unobstructed[2],dtype=np.uint8).reshape(camera.height,camera.width,4)[:,:,:3]
            Image.fromarray(clear_rgb).save(args.output/f'{name}-robot-removed-diagnostic.png')
            v,u=np.nonzero(clear);bounds=[int(u.min()),int(v.min()),int(u.max()+1),int(v.max()+1)]
            record=dict(id=name,requested_xy=[x,y],support_height_m=h,
                rgb_sha256=hashlib.sha256((source/'rgb.png').read_bytes()).hexdigest(),replay_rgb_depth_identical=True,
                visible_cube_pixels=int(visible.sum()),robot_removed_cube_pixels=int(clear.sum()),
                pixels_revealed_by_robot_removal=int((clear&~visible).sum()),
                fraction_occluded_by_robot=float((clear&~visible).sum()/clear.sum()),
                robot_removed_cube_bbox=bounds,cube_at_image_boundary=bool(u.min()==0 or v.min()==0 or u.max()==camera.width-1 or v.max()==camera.height-1),
                mean_visible_cube_rgb=original[visible].mean(axis=0).tolist() if visible.any() else None,
                cube_robot_contact_count=contacts)
            visibility.append(record)
        panel=Image.new('RGB',(640,510),'white');panel.paste(Image.fromarray(original),(0,30))
        ImageDraw.Draw(panel).text((8,8),f'{name}: XY=({x:.2f}, {y:.2f})m; support={h:.2f}m',fill='black');panels.append(panel)
        # Fixed-size 100px context crop, enlarged with nearest-neighbor; originals remain available.
        cx,cy=(bounds[0]+bounds[2])//2,(bounds[1]+bounds[3])//2
        crop=Image.fromarray(original).crop((cx-50,cy-50,cx+50,cy+50)).resize((300,300),Image.Resampling.NEAREST)
        canvas=Image.new('RGB',(300,330),'white');canvas.paste(crop,(0,30));ImageDraw.Draw(canvas).text((5,8),f'{name}: cube context (3x)',fill='black');closeups.append(canvas)
    sheet=Image.new('RGB',(2560,510),'white')
    crops=Image.new('RGB',(1200,330),'white')
    for i,(panel,crop) in enumerate(zip(panels,closeups)):sheet.paste(panel,(640*i,0));crops.paste(crop,(300*i,0))
    sheet.save(args.output/'rendered-rgb-comparison.png');crops.save(args.output/'cube-context-comparison.png')
    overlay=Image.fromarray(rgb);draw=ImageDraw.Draw(overlay)
    for rank,d in enumerate(detections,1):
        draw.rectangle(d['box_xyxy'],outline='magenta',width=2)
        draw.text((d['box_xyxy'][0],max(0,d['box_xyxy'][1]-12)),f'{rank}: {d["confidence"]:.6f}',fill='black')
    overlay.save(args.output/'P14-all-detections.png')
    for detection in detections:
        detection['sanity_check']=check_box_sanity(detection['box_xyxy'],rgb.shape,
            saved['intrinsics'],CUBE_BOX_SANITY,np.load(args.source/'P14/depth_m.npy'))
    a,b,c,d=visibility[-1]['robot_removed_cube_bbox']
    overlap=[]
    for proposal in proposals:
        x1,y1,x2,y2=proposal['box_xyxy']
        intersection=max(0,min(x2,c)-max(x1,a))*max(0,min(y2,d)-max(y1,b))
        iou=intersection/((x2-x1)*(y2-y1)+(c-a)*(d-b)-intersection)
        if iou>.3:overlap.append(dict(proposal,oracle_bbox_iou=iou))
    result=dict(diagnostic_cube_overlap_proposals=overlap[:5],
        diagnostic_cube_overlap_rule='IoU >0.3 with robot-removed cube bounding box; diagnostic only, not production candidate selection',query='a red cube.',box_threshold=.35,text_threshold=.25,
        production_candidates=detections,all_proposal_count=len(proposals),visibility=visibility,
        models=model_manifest(),top_candidate_matches_saved=True,
        scope='Detection diagnostics only. Robot removal measures occlusion without changing original captures or production inference. Lighting mean is conditional on visible faces, not a controlled illumination experiment.')
    (args.output/'diagnosis.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
