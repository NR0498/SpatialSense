"""Matched 20-position physical placement evaluation, preserving archived perception."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pybullet as p
from .pick_lift import Arm, HOME, OPEN, CLOSED, score_hold
from .record_demo import BENCH, placement_score
from .scene import Camera, TabletopScene
from .predict_scene import predicted_target_world
from .calibrate_handeye import base_root_world


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def trial(name, folder, camera, calibration):
    folder.mkdir()
    original=json.loads((BENCH/name/'result.json').read_text())
    result=dict(id=name,requested_xy=original['requested_xy'],original_lift_success=original['success'],
                success=False,category=None,stage=None,plans={},lift=None,placement=None,
                source_result_sha256=digest(BENCH/name/'result.json'))
    states=[]
    with TabletopScene(camera) as scene, TabletopScene(camera) as ghost:
        arm=Arm(scene);planner=Arm(ghost);arm.move(HOME,OPEN)
        cube=scene.spawn_cube(original['requested_xy'])
        p.changeDynamics(cube,-1,lateralFriction=1.,spinningFriction=.001,rollingFriction=.001,restitution=0,physicsClientId=scene.client)
        scene.step();initial=np.array(p.getBasePositionAndOrientation(cube,physicsClientId=scene.client)[0])
        rgb,depth=scene.render_rgbd()
        if not np.array_equal(rgb,np.asarray(Image.open(BENCH/name/'rgb.png'))) or not np.array_equal(depth,np.load(BENCH/name/'depth_m.npy')):
            raise RuntimeError(f'{name}: archived perception cannot be reused: RGB-D mismatch')
        result['rgbd_bitwise_matches']=True
        Image.fromarray(rgb).save(folder/'initial.png')
        def capture(phase):
            pos,quat=p.getBasePositionAndOrientation(cube,physicsClientId=scene.client)
            states.append(dict(phase=phase,joints=[p.getJointState(scene.robot,j,physicsClientId=scene.client)[0] for j in range(p.getNumJoints(scene.robot,physicsClientId=scene.client))],cube_position=list(pos),cube_orientation=list(quat)))
        capture('initial')
        def finish(category,stage,reason):
            result.update(category=category,stage=stage,reason=reason,success=category=='success')
            capture(stage);Image.fromarray(scene.render_rgb()).save(folder/'final.png')
            (folder/'result.json').write_text(json.dumps(result,indent=2)+'\n')
            (folder/'states.json').write_text(json.dumps(states)+'\n')
            (folder/'trajectory.json').write_text(json.dumps(arm.trace)+'\n')
            return result
        if original['perception']['status']!='ok':return finish('perception','localize','archived_perception_non_ok')
        cp=original['perception']['perception']['position_camera_m']
        _,target=predicted_target_world(cp,calibration['base_from_camera'],base_root_world(scene))
        result['target_world_m']=target.tolist()
        # Freeze the same 5cm world-Y displacement tested in the single demo.
        destination=target+[0,.05,0];result['destination_tcp_m']=destination.tolist()
        result['initial_cube_world_m']=initial.tolist()
        sample=arm.sample
        def traced(body,phase):
            sample(body,phase)
            if phase not in ('hold','settle') and len(arm.trace)%2==1:capture(phase)
        arm.sample=traced
        points={'above':target+[0,0,.05],'descend':target,'lift':target+[0,0,.08]}
        seed=arm.joints()
        for stage,point in points.items():
            plan=planner.solve(point,seed);result['plans'][stage]=plan;seed=np.array(plan['q'])
        for stage in points:
            if not result['plans'][stage]['reachable']:
                return finish('calibration/reach',stage+'_preflight','IK residual >=5mm or downward tilt >=20deg; no arm motion')
        for stage in ('above','descend','grasp','lift'):
            plan=result['plans']['descend' if stage=='grasp' else stage]
            moved=arm.move(np.array(plan['q']),OPEN if stage in ('above','descend') else CLOSED,
                          seconds=1.5 if stage=='grasp' else 2,cube=cube,phase=stage)
            if stage in ('above','descend') and np.linalg.norm(np.array(moved['actual_tcp_m'])-points[stage])>.012:
                return finish('calibration/reach',stage,'motor tracking >12mm')
        for i in range(240):
            arm.command(np.array(result['plans']['lift']['q']),CLOSED);p.stepSimulation(physicsClientId=scene.client);arm.sample(cube,'hold')
            if i%24==0:capture('hold')
        pos=np.array(p.getBasePositionAndOrientation(cube,physicsClientId=scene.client)[0])
        result['lift']=score_hold([s for s in arm.trace if s['phase']=='hold'],initial[2],np.linalg.norm(pos-arm.tcp()[0]))
        if not result['lift']['success']:return finish('grasp-mechanics','lift_hold','original sustained lift/contact criteria failed')
        points={'transfer':destination+[0,0,.08],'lower':destination,'retreat':destination+[0,0,.05]}
        seed=arm.joints()
        for stage,point in points.items():
            plan=planner.solve(point,seed);result['plans'][stage]=plan;seed=np.array(plan['q'])
        for stage in points:
            if not result['plans'][stage]['reachable']:
                return finish('calibration/reach',stage+'_preflight','placement IK residual >=5mm or downward tilt >=20deg; stopped after lift')
        for stage in ('transfer','lower','release','retreat'):
            plan=result['plans']['lower' if stage=='release' else stage]
            arm.move(np.array(plan['q']),OPEN if stage in ('release','retreat') else CLOSED,cube=cube,phase=stage)
        # Score every sample of a full second, rather than one lucky endpoint.
        checks=[]
        for i in range(240):
            arm.command(np.array(result['plans']['retreat']['q']),OPEN);p.stepSimulation(physicsClientId=scene.client)
            pos=p.getBasePositionAndOrientation(cube,physicsClientId=scene.client)[0]
            velocity=p.getBaseVelocity(cube,physicsClientId=scene.client)[0]
            contacts=p.getContactPoints(bodyA=cube,physicsClientId=scene.client)
            checks.append(placement_score(pos,velocity,destination[:2],any(c[2]==scene.table and c[9]>.001 for c in contacts),any(c[2]==scene.robot and c[9]>.001 for c in contacts)))
            arm.sample(cube,'settle')
            if i%24==0:capture('settle')
        result['placement']=dict(success=all(c['success'] for c in checks),passed_samples=sum(c['success'] for c in checks),samples=240,
            max_xy_error_m=max(c['xy_error_m'] for c in checks),max_height_error_m=max(c['height_error_m'] for c in checks),max_speed_m_s=max(c['speed_m_s'] for c in checks),final=checks[-1])
        result['final_cube_world_m']=list(pos)
        return finish('success' if result['placement']['success'] else 'grasp-mechanics','placement_settle','released cube stable near destination for 1s' if result['placement']['success'] else 'placement proximity/stability/contact check failed')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    source=json.loads((BENCH/'manifest.json').read_text());camera=Camera(**source['camera']);calibration=json.loads(Path(source['calibration']).read_text())
    assert digest(source['calibration'])==source['calibration_sha256']
    manifest=dict(source_benchmark=str(BENCH),source_manifest_sha256=digest(BENCH/'manifest.json'),camera=source['camera'],
        calibration=source['calibration'],calibration_sha256=source['calibration_sha256'],positions=source['positions'],
        displacement_world_m=[0,.05,0],placement_policy='Each of 240 settle samples: XY <25mm, height error <3mm, speed <10mm/s, table contact, no robot contact',
        perception='Archived aligned-depth grasp-center outputs reused only after bitwise RGB-D identity; no new detector selection or ground-truth correction',
        motion='Original pick preflight then actual lift/hold, placement preflight, transfer/lower/release/retreat/1s settle; no retries',
        source_sha256=digest(__file__))
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');(args.output/'placement_sweep_source.py').write_bytes(Path(__file__).read_bytes())
    rows=[]
    for i in range(1,21):
        name=f'T{i:02d}';r=trial(name,args.output/name,camera,calibration)
        row=dict(id=name,x_m=r['requested_xy'][0],y_m=r['requested_xy'][1],original_lift_success=r['original_lift_success'],
            lift_success=bool(r['lift'] and r['lift']['success']),placement_attempted=r['placement'] is not None,
            success=r['success'],category=r['category'],stage=r['stage'],reason=r['reason'],
            placement_xy_error_cm=r['placement']['max_xy_error_m']*100 if r['placement'] else None)
        rows.append(row)
        with (args.output/'results.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(rows)
        print(json.dumps(row),flush=True)
    summary=dict(trials=20,successes=sum(r['success'] for r in rows),lift_successes=sum(r['lift_success'] for r in rows),
        placement_attempted=sum(r['placement_attempted'] for r in rows),counts={c:sum(r['category']==c for r in rows) for c in ['success','perception','calibration/reach','grasp-mechanics']})
    summary['success_rate']=summary['successes']/20
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
