"""Matched shape/size and material experiments; no pooled shape error score."""
import argparse,csv,hashlib,json,os
from pathlib import Path
from unittest.mock import patch
from dataclasses import asdict
import numpy as np
from PIL import Image,ImageDraw
import pybullet as p
from .scene import Camera,TabletopScene
from .evaluate_rgbd import cases,error_metrics
from .calibrate_handeye import base_root_world
from .predict_scene import predicted_target_world
from .materials import apply_materials,render_material_rgbd,ensure_textures
from perception.localize import locate_object
from perception.segment import segment_object
from perception.box_sanity import BoxSanityConfig

SHAPES=[('cube35','cube',.035),('sphere35','sphere',.035),('cylinder35','cylinder',.035),('cube50','cube',.05)]
VISUAL_CASES={'P01','P04','P07','P10','P13','P14'}
BASE=Path('control/sim/runs/rgbd-red-gated-640-01')


def capture(scene,body,rgb,depth,query,size,calibration):
    c=scene.camera;observed={}
    def segment(image,box):
        result=segment_object(image,box);observed['mask']=result['mask'];return result
    with patch('perception.localize.segment_object',side_effect=segment):
        result=locate_object(rgb,query,intrinsics=c.intrinsics(),external_depth_map=depth,
            target_mode='grasp-center',box_sanity=BoxSanityConfig(expected_size_m=size))
    raw=p.getCameraImage(c.width,c.height,p.computeViewMatrix(c.eye,c.target,c.up),c.projection_matrix(),
        renderer=scene.renderer,flags=p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,physicsClientId=scene.client)[4]
    ids=np.asarray(raw).reshape(c.height,c.width);truth_mask=(ids>=0)&((ids&((1<<24)-1))==body)
    truth=np.array(p.getBasePositionAndOrientation(body,physicsClientId=scene.client)[0]);k=c.intrinsics()
    report=dict(perception=result,truth_world_m=truth.tolist(),visible_pixels=int(truth_mask.sum()))
    # Diagnostic only: ideal visible mask + exact depth + exact extrinsics isolates
    # visible-target definition/render sampling, without SAM or solved calibration.
    if truth_mask.any():
        v,u=np.nonzero(truth_mask);z=float(np.median(depth[truth_mask]));ideal=[(u.mean()-k['cx'])*z/k['fx'],(v.mean()-k['cy'])*z/k['fy'],z]
        delta=c.camera_to_world(ideal)-truth
        report['ideal_visible_error_xyz_cm']=(delta*100).tolist();report['ideal_visible_error_cm']=float(np.linalg.norm(delta)*100)
    mask=observed.get('mask')
    if mask is not None:
        inter=np.count_nonzero(mask&truth_mask);report['target_mask_purity']=float(inter/max(1,mask.sum()));report['target_mask_iou']=float(inter/max(1,np.count_nonzero(mask|truth_mask)))
    report['correct_target']=bool(result['status']=='ok' and report.get('target_mask_purity',0)>.5 and report.get('target_mask_iou',0)>=.3)
    if result['status']=='ok':
        cp=result['position_camera_m'];_,world=predicted_target_world(cp,calibration['base_from_camera'],base_root_world(scene))
        report['errors']=error_metrics(c,cp,world,truth)
    return report,mask


def save(folder,rgb,depth,report,mask):
    folder.mkdir();Image.fromarray(rgb).save(folder/'rgb.png');np.save(folder/'depth_m.npy',depth)
    (folder/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    im=Image.fromarray(rgb);d=ImageDraw.Draw(im)
    if report['perception'].get('box_xyxy'):d.rectangle(report['perception']['box_xyxy'],outline='magenta',width=2)
    im.save(folder/'detection.png')
    if mask is not None:np.save(folder/'mask.npy',mask)


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    os.environ.setdefault('HF_HOME',str(Path.cwd()/'.cache/huggingface'));os.environ['SPATIALSENSE_OFFLINE']='1'
    args.output.mkdir(parents=True,exist_ok=False);camera=Camera(**json.loads((BASE/'P01/comparison.json').read_text())['camera'])
    calibration_path=Path('control/sim/runs/handeye-02/result.json');calibration=json.loads(calibration_path.read_text())
    textures=ensure_textures()
    manifest=dict(shapes=SHAPES,cases=cases(),camera=asdict(camera),visual_subset=sorted(VISUAL_CASES),
        thresholds=dict(box=.35,text=.25),queries={name:f'a red {shape}.' for name,shape,size in SHAPES},
        texture_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in textures},
        calibration_sha256=hashlib.sha256(calibration_path.read_bytes()).hexdigest(),
        visual_policy='paired same simulation state and identical depth; only table/object material and lighting change',
        shape_policy='separate metrics for four geometries, 18 identical supported positions each; correct-target rows and all status counts retained',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');(args.output/'shape_material_sweep_source.py').write_bytes(Path(__file__).read_bytes())
    rows=[];visual=[]
    for name,shape,size in SHAPES:
        for case in cases():
            key=f'{name}-{case["id"]}';x,y,h=case['x'],case['y'],case['support_height_m']
            with TabletopScene(camera) as scene:
                if h:scene._box((.055,.055,h/2),(x,y,scene.table_height+h/2),(.45,.45,.45,1),0)
                body=scene.spawn_object(shape,(x,y),size=size)
                p.resetBasePositionAndOrientation(body,(x,y,scene.table_height+h+size/2),(0,0,0,1),physicsClientId=scene.client)
                scene.step();rgb,depth=scene.render_rgbd()
                if name=='cube35':
                    assert np.array_equal(rgb,np.asarray(Image.open(BASE/case['id']/'rgb.png'))),'Original flat RGB mismatch'
                    assert np.array_equal(depth,np.load(BASE/case['id']/'depth_m.npy')),'Original flat depth mismatch'
                report,mask=capture(scene,body,rgb,depth,f'a red {shape}.',size,calibration)
                save(args.output/key,rgb,depth,report,mask)
                row=dict(shape=name,id=case['id'],x=x,y=y,support_height_m=h,status=report['perception']['status'],correct_target=report['correct_target'],confidence=report['perception']['confidence'],
                    ideal_visible_error_cm=report.get('ideal_visible_error_cm'),**report.get('errors',{}))
                rows.append(row);write_csv(args.output/'shape-results.csv',rows);print(json.dumps(row),flush=True)
                if name=='cube35' and case['id'] in VISUAL_CASES:
                    apply_materials(scene,body);styled_rgb,styled_depth=render_material_rgbd(scene)
                    assert np.array_equal(depth,styled_depth),'Materials altered metric depth'
                    styled,mask=capture(scene,body,styled_rgb,styled_depth,'a red cube.',size,calibration)
                    save(args.output/(key+'-materials'),styled_rgb,styled_depth,styled,mask)
                    old=json.loads((BASE/case['id']/'comparison.json').read_text())['perception']
                    a=report['perception'];b=styled['perception']
                    pair=dict(id=case['id'],original_flat_confidence=old['confidence'],rerun_flat_confidence=a['confidence'],material_confidence=b['confidence'],
                        confidence_delta=(b['confidence']-old['confidence']) if b['confidence'] is not None and old['confidence'] is not None else None,
                        original_status=old['status'],flat_status=a['status'],material_status=b['status'],flat_correct=report['correct_target'],material_correct=styled['correct_target'],depth_identical=True,
                        original_report_sha256=hashlib.sha256((BASE/case['id']/'comparison.json').read_bytes()).hexdigest())
                    visual.append(pair);write_csv(args.output/'visual-pairs.csv',visual);print('VISUAL '+json.dumps(pair),flush=True)
    summary={}
    for name,_,_ in SHAPES:
        group=[r for r in rows if r['shape']==name];ok=[r for r in group if r['correct_target']]
        keys=['total_error_cm','exact_center_error_cm','world_dx_cm','world_dy_cm','world_dz_cm','camera_dx_cm','camera_dy_cm','camera_dz_cm']
        summary[name]=dict(attempted=len(group),correct=len(ok),status_counts={s:sum(r['status']==s for r in group) for s in sorted({r['status'] for r in group})},
            mean_correct={k:float(np.mean([r[k] for r in ok])) for k in keys} if ok else {},
            ideal_visible_mean_cm=float(np.mean([r['ideal_visible_error_cm'] for r in group if r['ideal_visible_error_cm'] is not None])))
    (args.output/'shape-summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
