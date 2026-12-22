"""Known-geometry RGB-D localization and physical mixed-object pick/place trials."""
import argparse,csv,hashlib,json,os
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
import pybullet as p
from .scene import Camera,TabletopScene
from .pick_lift import Arm,HOME,OPEN,CLOSED,score_hold
from .materials import apply_materials,render_material_rgbd
from .selection_sweep import COLORS
from .calibrate_handeye import base_root_world
from .predict_scene import predicted_target_world
from .evaluate_rgbd import error_metrics
from perception.localize import locate_object
from perception.segment import segment_object
from perception.box_sanity import BoxSanityConfig
from perception.geometry_center import estimate_geometry_center

CATALOG=[('cube35','cube',.035),('sphere35','sphere',.035),('cylinder35','cylinder',.035),('cube50','cube',.05)]
GRASP_HEIGHT_OFFSET=.010  # TCP/pad engagement offset; distinct from estimated object center.


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def specifications(count,seed):
    if count%4:raise ValueError('Use balanced multiples of four objects')
    rng=np.random.default_rng(seed);shapes=np.tile(np.arange(4),count//4);rng.shuffle(shapes);result=[]
    for index in shapes:
        name,shape,size=CATALOG[index];xy=rng.uniform([-.07,-.08],[.065,.08]);color=str(rng.choice(list(COLORS)))
        result.append(dict(kind=name,shape=shape,size_m=size,color=color,xy=xy.tolist(),query=f'a {color} {shape}.'))
    return result


def score_settle(samples):
    if len(samples)!=240:raise ValueError('Require 240 consecutive settle samples')
    passed=[s['xy_error_m']<.025 and s['height_error_m']<.003 and s['speed_m_s']<.01 and s['table_contact'] and not s['robot_contact'] for s in samples]
    return dict(success=all(passed),passed_samples=sum(passed),samples=240,max_xy_error_m=max(s['xy_error_m'] for s in samples),max_height_error_m=max(s['height_error_m'] for s in samples),max_speed_m_s=max(s['speed_m_s'] for s in samples))


def trial(spec,folder,camera,calibration):
    folder.mkdir();result=dict(spec=spec,success=False,category=None,stage=None,plans={},lift=None,placement=None);states=[]
    with TabletopScene(camera) as scene,TabletopScene(camera) as ghost:
        arm=Arm(scene);planner=Arm(ghost);arm.move(HOME,OPEN)
        body=scene.spawn_object(spec['shape'],spec['xy'],COLORS[spec['color']],spec['size_m'])
        p.changeDynamics(body,-1,lateralFriction=1.,spinningFriction=.001,rollingFriction=.001,restitution=0,physicsClientId=scene.client)
        scene.step();apply_materials(scene,body)
        initial=np.array(p.getBasePositionAndOrientation(body,physicsClientId=scene.client)[0]);result['true_initial_center_world_m']=initial.tolist()
        rgb,depth=render_material_rgbd(scene);Image.fromarray(rgb).save(folder/'rgb.png');np.save(folder/'depth_m.npy',depth)
        def capture(phase):
            pos,quat=p.getBasePositionAndOrientation(body,physicsClientId=scene.client)
            states.append(dict(phase=phase,joints=[p.getJointState(scene.robot,j,physicsClientId=scene.client)[0] for j in range(p.getNumJoints(scene.robot,physicsClientId=scene.client))],object_position=list(pos),object_orientation=list(quat)))
        capture('initial')
        def finish(category,stage,reason):
            result.update(success=category=='success',category=category,stage=stage,reason=reason);capture(stage)
            Image.fromarray(scene.render_rgb()).save(folder/'final.png')
            (folder/'result.json').write_text(json.dumps(result,indent=2)+'\n');(folder/'trajectory.json').write_text(json.dumps(arm.trace)+'\n');(folder/'states.json').write_text(json.dumps(states)+'\n')
            return result
        observed={}
        def segment(image,box):
            answer=segment_object(image,box);observed['mask']=answer['mask'];return answer
        with patch('perception.localize.segment_object',side_effect=segment):
            located=locate_object(rgb,spec['query'],intrinsics=camera.intrinsics(),external_depth_map=depth,target_mode='grasp-center',box_sanity=BoxSanityConfig(expected_size_m=spec['size_m']))
        result['localize']=located
        if located['status']!='ok':return finish('perception','localize',located.get('reason',located['status']))
        mask=observed['mask'];np.save(folder/'mask.npy',mask)
        transform=np.array(calibration['base_from_camera']);world_base=base_root_world(scene)
        _,baseline=predicted_target_world(located['position_camera_m'],transform,world_base)
        result['baseline_errors']=error_metrics(camera,located['position_camera_m'],baseline,initial)
        # Rotation prior comes from solved hand-eye, NOT exact simulator camera pose.
        fit=estimate_geometry_center(depth,mask,camera.intrinsics(),shape=spec['shape'],size_m=spec['size_m'],axes_camera=transform[:3,:3].T)
        result['geometry']=fit
        if fit['status']!='ok':return finish('perception','geometry_fit',fit['reason'])
        _,center=predicted_target_world(fit['position_camera_m'],transform,world_base)
        result['geometry_errors']=error_metrics(camera,fit['position_camera_m'],center,initial)
        result['estimated_center_world_m']=center.tolist()
        # Center estimates and grasp-pose offsets are logged separately.
        target=center+[0,0,GRASP_HEIGHT_OFFSET];destination=center+[0,.05,0]
        result['grasp_tcp_world_m']=target.tolist();result['destination_center_world_m']=destination.tolist()
        sample=arm.sample
        def traced(obj,phase):
            sample(obj,phase)
            if phase not in ('hold','settle') and len(arm.trace)%2==1:capture(phase)
        arm.sample=traced
        points={'above':target+[0,0,.05],'descend':target,'lift':target+[0,0,.08]};seed=arm.joints()
        for phase,point in points.items():
            plan=planner.solve(point,seed);result['plans'][phase]=plan;seed=np.array(plan['q'])
        for phase in points:
            if not result['plans'][phase]['reachable']:return finish('calibration/reach',phase+'_preflight','IK position >=5mm or tilt >=20deg')
        for phase in ('above','descend','grasp','lift'):
            plan=result['plans']['descend' if phase=='grasp' else phase]
            moved=arm.move(np.array(plan['q']),OPEN if phase in ('above','descend') else CLOSED,seconds=1.5 if phase=='grasp' else 2,cube=body,phase=phase)
            if phase in ('above','descend') and np.linalg.norm(np.array(moved['actual_tcp_m'])-points[phase])>.012:return finish('calibration/reach',phase,'motor tracking >12mm')
        for i in range(240):
            arm.command(np.array(result['plans']['lift']['q']),CLOSED);p.stepSimulation(physicsClientId=scene.client);arm.sample(body,'hold')
            if i%24==0:capture('hold')
        pos=np.array(p.getBasePositionAndOrientation(body,physicsClientId=scene.client)[0]);result['lift']=score_hold([s for s in arm.trace if s['phase']=='hold'],initial[2],float(np.linalg.norm(pos-arm.tcp()[0])))
        if not result['lift']['success']:return finish('grasp-mechanics','lift_hold','failed sustained lift or both-jaw contact')
        goal_tcp=destination+[0,0,GRASP_HEIGHT_OFFSET];points={'transfer':goal_tcp+[0,0,.08],'lower':goal_tcp,'retreat':goal_tcp+[0,0,.05]};seed=arm.joints()
        for phase,point in points.items():
            plan=planner.solve(point,seed);result['plans'][phase]=plan;seed=np.array(plan['q'])
        for phase in points:
            if not result['plans'][phase]['reachable']:return finish('calibration/reach',phase+'_preflight','placement IK position >=5mm or tilt >=20deg')
        for phase in ('transfer','lower','release','retreat'):
            plan=result['plans']['lower' if phase=='release' else phase]
            arm.move(np.array(plan['q']),OPEN if phase in ('release','retreat') else CLOSED,cube=body,phase=phase)
        checks=[]
        for i in range(240):
            arm.command(np.array(result['plans']['retreat']['q']),OPEN);p.stepSimulation(physicsClientId=scene.client);arm.sample(body,'settle')
            pos=p.getBasePositionAndOrientation(body,physicsClientId=scene.client)[0];velocity=p.getBaseVelocity(body,physicsClientId=scene.client)[0];contacts=p.getContactPoints(bodyA=body,physicsClientId=scene.client)
            checks.append(dict(xy_error_m=float(np.linalg.norm(np.array(pos[:2])-destination[:2])),height_error_m=abs(pos[2]-(scene.table_height+spec['size_m']/2)),speed_m_s=float(np.linalg.norm(velocity)),table_contact=any(c[2]==scene.table and c[9]>.001 for c in contacts),robot_contact=any(c[2]==scene.robot and c[9]>.001 for c in contacts)))
            if i%24==0:capture('settle')
        result['placement']=score_settle(checks);result['final_center_world_m']=list(pos)
        (folder/'settle_checks.json').write_text(json.dumps(checks)+'\n')
        return finish('success' if result['placement']['success'] else 'grasp-mechanics','placement_settle','stable release near destination' if result['placement']['success'] else 'placement proximity/stability/contact failed')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--development',action='store_true');args=parser.parse_args()
    os.environ.setdefault('HF_HOME',str(Path.cwd()/'.cache/huggingface'));os.environ['SPATIALSENSE_OFFLINE']='1'
    count,seed=(8,2026101501) if args.development else (28,2026101502)
    specs=specifications(count,seed);args.output.mkdir(parents=True,exist_ok=False)
    camera=Camera();calpath=Path('control/sim/runs/handeye-02/result.json');cal=json.loads(calpath.read_text())
    files=['control/sim/geometry_pick.py','perception/geometry_center.py','control/sim/pick_lift.py','control/sim/materials.py','perception/localize.py']
    manifest=dict(development=args.development,seed=seed,trials=specs,camera=asdict(camera),calibration_sha256=sha(calpath),source_hashes={f:sha(f) for f in files},
        priors='Known shape/size; upright axis-aligned cube/cylinder; solved hand-eye defines axes. No true center or object mask in estimator.',
        grasp_tcp_height_offset_m=GRASP_HEIGHT_OFFSET,xy_bounds_m=[[-.07,.065],[-.08,.08]],
        protocol='One attempt; materials enabled; no attachments/teleports during motion; lift >=5cm for1s, both-jaw contact>=90%; full placement stable for240 samples, XY<25mm,height<3mm,speed<10mm/s,table contact,no robot contact',
        geometry='robust known-primitive surface fit to eroded SAM RGB-D point cloud; reject p90 residual>=4mm or Jacobian condition>=1000',
        placement='estimated center translated +5cm world Y, TCP offset separately applied',
        baseline='same-frame raw grasp-center localization errors recorded for comparison; no second motion attempt')
    if not args.development:
        frozen=json.loads(Path('control/sim/runs/geometry-development-01/manifest.json').read_text())
        assert frozen['source_hashes']==manifest['source_hashes'],'Policy changed after development; use a new development run first'
        assert not set(tuple(s['xy']) for s in specs)&set(tuple(s['xy']) for s in frozen['trials'])
        manifest['development_source']='control/sim/runs/geometry-development-01'
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    for f in files:(args.output/(Path(f).stem+'_source.py')).write_bytes(Path(f).read_bytes())
    rows=[]
    for i,spec in enumerate(specs,1):
        name=f'G{i:02d}';r=trial(spec,args.output/name,camera,cal)
        row=dict(id=name,kind=spec['kind'],color=spec['color'],x_m=spec['xy'][0],y_m=spec['xy'][1],success=r['success'],category=r['category'],stage=r['stage'],reason=r['reason'],
            lift_success=bool(r['lift'] and r['lift']['success']),placement_attempted=r['placement'] is not None,
            baseline_error_cm=r.get('baseline_errors',{}).get('total_error_cm'),geometry_error_cm=r.get('geometry_errors',{}).get('total_error_cm'),
            geometry_exact_error_cm=r.get('geometry_errors',{}).get('exact_center_error_cm'))
        rows.append(row)
        with (args.output/'results.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(rows)
        print(json.dumps(row),flush=True)
    summary=dict(attempted=count,development=args.development,counts={c:sum(r['category']==c for r in rows) for c in ['success','perception','calibration/reach','grasp-mechanics']},lift_successes=sum(r['lift_success'] for r in rows),placement_attempted=sum(r['placement_attempted'] for r in rows))
    summary['success_rate']=summary['counts']['success']/count
    summary['by_shape']={k:dict(attempted=sum(r['kind']==k for r in rows),successes=sum(r['kind']==k and r['success'] for r in rows),counts={c:sum(r['kind']==k and r['category']==c for r in rows) for c in ['success','perception','calibration/reach','grasp-mechanics']}) for k,_,_ in CATALOG}
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
