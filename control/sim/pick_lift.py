"""Motor/contact-based SO-101 RGB-D pick-and-lift benchmark (simulation only)."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
import pybullet as p
from scipy.optimize import least_squares

from .scene import Camera,TabletopScene
from .compare_perception import compare_cube
from .calibrate_handeye import base_root_world
from .predict_scene import predicted_target_world,target_error_breakdown

HOME=np.array([0.,-.6,.5,0.,0.])
OPEN=.85
CLOSED=-.12
TCP_OFFSET=np.array([-.033,0.,-.01])


class Arm:
    """Joint motor execution; inverse kinematics runs in an isolated planning scene."""
    def __init__(self,scene):
        self.scene=scene;self.client=scene.client;self.robot=scene.robot
        self.arm=[scene.joints[n] for n in ('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll')]
        self.grip=scene.joints['gripper'];self.tip=5
        self.limits=np.array([p.getJointInfo(self.robot,j,physicsClientId=self.client)[8:10] for j in self.arm]).T
        self.trace=[]
        for link in (4,6):p.changeDynamics(self.robot,link,lateralFriction=1.2,restitution=0,physicsClientId=self.client)

    def joints(self):return np.array([p.getJointState(self.robot,j,physicsClientId=self.client)[0] for j in self.arm])

    def tcp(self):
        state=p.getLinkState(self.robot,self.tip,computeForwardKinematics=True,physicsClientId=self.client)
        rotation=np.array(p.getMatrixFromQuaternion(state[5])).reshape(3,3)
        return np.array(state[4])+rotation@TCP_OFFSET,rotation

    def command(self,q,grip):
        for j,target in zip(self.arm,q):
            p.setJointMotorControl2(self.robot,j,p.POSITION_CONTROL,targetPosition=float(target),
                force=10,maxVelocity=1.5,positionGain=.15,velocityGain=1,physicsClientId=self.client)
        p.setJointMotorControl2(self.robot,self.grip,p.POSITION_CONTROL,targetPosition=float(grip),
            force=1.0,maxVelocity=1.,positionGain=.12,velocityGain=1,physicsClientId=self.client)

    def move(self,q,grip,seconds=2.,cube=None,phase='move'):
        start=self.joints();steps=int(seconds*240)
        for i in range(steps):
            t=(i+1)/steps;t=t*t*(3-2*t)
            self.command(start+(q-start)*t,grip)
            p.stepSimulation(physicsClientId=self.client)
            if cube is not None and i%12==0:self.sample(cube,phase)
        for i in range(120):
            self.command(q,grip);p.stepSimulation(physicsClientId=self.client)
            if cube is not None and i%12==0:self.sample(cube,phase)
        pos,rotation=self.tcp()
        return dict(actual_tcp_m=pos.tolist(),actual_joints_rad=self.joints().tolist(),
            joint_error_rad=float(np.max(np.abs(self.joints()-q))))

    def sample(self,cube,phase):
        pos=p.getBasePositionAndOrientation(cube,physicsClientId=self.client)[0]
        contacts=p.getContactPoints(self.robot,cube,physicsClientId=self.client)
        self.trace.append(dict(phase=phase,cube_world_m=list(pos),tcp_world_m=self.tcp()[0].tolist(),
            finger_links=sorted({c[3] for c in contacts if c[9]>.001}),
            normal_force_n=sum(c[9] for c in contacts),gripper_angle_rad=p.getJointState(self.robot,self.grip,physicsClientId=self.client)[0]))

    def solve(self,target,seed):
        def fk(q):
            for j,v in zip(self.arm,q):p.resetJointState(self.robot,j,float(v),physicsClientId=self.client)
            return self.tcp()
        def residual(q):
            pos,R=fk(q)
            return np.r_[(pos-target)*10,(R[:,2]-[0,0,-1])*.5,(R[:,0]-[-1,0,0])*.1]
        def jac(q):
            return np.column_stack([(residual(q+np.eye(5)[i]*1e-4)-residual(q-np.eye(5)[i]*1e-4))/2e-4 for i in range(5)])
        seeds=[seed,[0,.1,0,1.4,0],[0,-.5,.7,.8,0],[0,.5,-.7,-.8,0]]
        fits=[least_squares(residual,np.clip(q,self.limits[0]+1e-5,self.limits[1]-1e-5),jac=jac,
                    bounds=self.limits,max_nfev=100) for q in seeds]
        best=min(fits,key=lambda f:np.linalg.norm(f.fun));pos,R=fk(best.x)
        error=float(np.linalg.norm(pos-target));tilt=float(np.degrees(np.arccos(np.clip(-R[2,2],-1,1))))
        return dict(q=best.x.tolist(),position_error_m=error,down_axis_tilt_deg=tilt,
                    reachable=error<.005 and tilt<20)


def score_hold(holds, initial_height, final_tcp_distance):
    if len(holds)!=240:
        raise ValueError('Success requires 240 consecutive 240Hz hold samples')
    minimum_rise=min(r['cube_world_m'][2]-initial_height for r in holds)
    contact_fraction=sum({4,6}.issubset(r['finger_links']) for r in holds)/len(holds)
    return dict(minimum_held_lift_m=minimum_rise,hold_contact_fraction=contact_fraction,
                success=bool(minimum_rise>=.05 and final_tcp_distance<.07 and contact_fraction>=.9))


def trial(camera,calibration,xy,folder,oracle_development=False):
    folder.mkdir()
    with TabletopScene(camera) as scene,TabletopScene(camera) as ghost:
        arm=Arm(scene);planner=Arm(ghost)
        arm.move(HOME,OPEN)
        cube=scene.spawn_cube(xy)
        p.changeDynamics(cube,-1,lateralFriction=1.,spinningFriction=.001,rollingFriction=.001,restitution=0,physicsClientId=scene.client)
        scene.step()
        initial=np.array(p.getBasePositionAndOrientation(cube,physicsClientId=scene.client)[0])
        rgb,depth=scene.render_rgbd();Image.fromarray(rgb).save(folder/'rgb.png');np.save(folder/'depth_m.npy',depth)
        report=dict(requested_xy=xy,initial_cube_world_m=initial.tolist(),stages={},success=False,
                    category=None,reason=None,oracle_development=oracle_development)
        if oracle_development:
            # Explicit controller development only; never used for benchmark trials.
            target=initial.copy()
        else:
            perception=compare_cube(scene,cube,rgb,external_depth_map=depth,target_mode='grasp-center')
            report['perception']=perception
            if perception['status']!='ok':
                report.update(category='perception',reason=perception.get('perception',{}).get('reason',perception['status']))
                return report
            cp=perception['perception']['position_camera_m']
            _,target=predicted_target_world(cp,calibration['base_from_camera'],base_root_world(scene))
            report['error_breakdown']=target_error_breakdown(camera,cp,target,initial)
        report['target_world_m']=target.tolist()
        # No ground-truth center correction. The perception target is used as returned.
        waypoints={'above':target+[0,0,.05],'descend':target,'lift':target+[0,0,.08]}
        seed=arm.joints()
        plans={}
        for name,point in waypoints.items():
            plan=planner.solve(point,seed);plans[name]=plan;seed=np.array(plan['q'])
        report['plans']=plans
        if not all(x['reachable'] for x in plans.values()):
            report.update(category='calibration/reach',reason='IK_position_or_orientation_tolerance')
            return report
        for name in ('above','descend'):
            result=arm.move(np.array(plans[name]['q']),OPEN,cube=cube,phase=name)
            result['tcp_error_to_waypoint_m']=float(np.linalg.norm(np.array(result['actual_tcp_m'])-waypoints[name]))
            report['stages'][name]=result
            Image.fromarray(scene.render_rgb()).save(folder/f'{name}.png')
            if result['tcp_error_to_waypoint_m']>.012:
                report.update(category='calibration/reach',reason=f'{name}_motor_tracking_error')
                break
        if report['category'] is None:
            report['stages']['grasp']=arm.move(np.array(plans['descend']['q']),CLOSED,seconds=1.5,cube=cube,phase='grasp')
            Image.fromarray(scene.render_rgb()).save(folder/'grasp.png')
            report['stages']['lift']=arm.move(np.array(plans['lift']['q']),CLOSED,cube=cube,phase='lift')
            # Require sustained lift at the held endpoint, not a transient bounce.
            for i in range(240):
                arm.command(np.array(plans['lift']['q']),CLOSED);p.stepSimulation(physicsClientId=scene.client)
                arm.sample(cube,'hold')
            holds=[r for r in arm.trace if r['phase']=='hold']
            final=p.getBasePositionAndOrientation(cube,physicsClientId=scene.client)[0]
            distance=float(np.linalg.norm(np.array(final)-arm.tcp()[0]))
            report.update(score_hold(holds,initial[2],distance))
            report.update(final_cube_world_m=list(final),
                final_cube_to_tcp_distance_m=distance,
                peak_lift_m=max(r['cube_world_m'][2]-initial[2] for r in arm.trace))
            if report['success']:report.update(category='success',reason='lift_5cm_held_1s_with_contact')
            else:report.update(category='grasp-mechanics',reason='no_sustained_contact_lift')
        Image.fromarray(scene.render_rgb()).save(folder/'final.png')
        (folder/'trajectory.json').write_text(json.dumps(arm.trace,indent=2)+'\n')
        return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--trials',type=int,default=20)
    parser.add_argument('--seed',type=int,default=20261013)
    parser.add_argument('--oracle-development',action='store_true',help='Explicit unscored controller development; never a benchmark result')
    args=parser.parse_args()
    if args.trials<1:parser.error('--trials must be positive')
    os.environ.setdefault('HF_HOME',str(Path(__file__).resolve().parents[2]/'.cache/huggingface'))
    os.environ['SPATIALSENSE_OFFLINE']='1'
    camera=Camera(**json.loads(Path('control/sim/runs/grasp-center-01/comparison.json').read_text())['camera'])
    calibration=json.loads(Path('control/sim/runs/handeye-02/result.json').read_text())
    fit_camera=Camera(**json.loads(Path('control/sim/runs/handeye-02/samples.json').read_text())['camera'])
    if not np.allclose(camera.world_to_camera_matrix(),fit_camera.world_to_camera_matrix(),atol=1e-7):
        raise ValueError('Camera pose differs from calibrated mount')
    rng=np.random.default_rng(args.seed)
    positions=rng.uniform([-.07,-.08],[.065,.08],size=(args.trials,2)).tolist()
    if args.oracle_development:positions=[[0.,0.]]
    args.output.mkdir(parents=True,exist_ok=False)
    manifest=dict(seed=args.seed,positions=positions,camera=asdict(camera),oracle_development=args.oracle_development,
        calibration='control/sim/runs/handeye-02/result.json',calibration_sha256=hashlib.sha256(Path('control/sim/runs/handeye-02/result.json').read_bytes()).hexdigest(),
        cube_size_m=.035,cube_mass_kg=.05,home_joints_rad=HOME.tolist(),tcp_offset_from_gripper_frame_m=TCP_OFFSET.tolist(),
        open_gripper_rad=OPEN,close_gripper_rad=CLOSED,arm_force_nm=10,gripper_force_nm=1,
        finger_friction=1.2,cube_friction=1.,success='>=5cm rise for final 1s, <7cm TCP distance, both-jaw contact >=90% of 240 hold samples',
        xy_sampling_bounds_m=[[-.07,.065],[-.08,.08]],
        reach_policy='all three IK waypoints: position residual <5mm, downward tilt <20deg; actual approach/descent error <=12mm',
        attribution='First failing stage: perception non-ok; calibration/reach IK or motor tracking; grasp-mechanics failed sustained contact lift. Categories do not uniquely prove physical root cause.',
        development_runs=['pick-dev-01','pick-dev-02','pick-dev-03'],
        development_decision='Native mesh gripper remains slip-prone. Freeze development-02 TCP/1Nm closure; 2.5Nm closed worse. No benchmark positions used to tune.',
        scope='Requested sequence ends at lift; no transfer/release destination is specified. No attachment constraints or cube teleports during control.',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');(args.output/'pick_lift_source.py').write_bytes(Path(__file__).read_bytes())
    rows=[]
    for index,xy in enumerate(positions,1):
        name=f'T{index:02d}';folder=args.output/name
        report=trial(camera,calibration,xy,folder,args.oracle_development)
        (folder/'result.json').write_text(json.dumps(report,indent=2)+'\n')
        row=dict(id=name,x=xy[0],y=xy[1],success=report['success'],category=report['category'],reason=report['reason'],
            minimum_held_lift_m=report.get('minimum_held_lift_m'),hold_contact_fraction=report.get('hold_contact_fraction'))
        rows.append(row);print(json.dumps(row),flush=True)
        with (args.output/'results.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(rows)
    counts={k:sum(r['category']==k for r in rows) for k in ('success','perception','calibration/reach','grasp-mechanics')}
    summary=dict(attempted=len(rows),counts=counts,success_rate=counts['success']/len(rows),oracle_development=args.oracle_development)
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
