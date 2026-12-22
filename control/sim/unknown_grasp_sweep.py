"""Geometry-only held-out probes; oracle masks are explicitly evaluator fixtures.

This is NOT detector evaluation, a pick-success benchmark or hardware evidence.
Object shape, dimensions and true pose are used only to spawn/score each case.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pybullet as p
from PIL import Image

from calibration.solve_handeye import inverse
from perception.grasp import GraspConfig, estimate_grasps
from .calibrate_handeye import base_root_world
from .scene import Camera, TabletopScene, depth_buffer_to_meters


def sweep(output, *, count=27, seed=20261022):
    if count < 3 or count % 3:
        raise ValueError("Use a multiple of three for balanced shape reporting")
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(seed)
    camera=Camera()
    rows=[]
    with TabletopScene(camera) as scene:
        for name,q in zip(('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll'),[0,-.6,.5,0,0]):
            p.resetJointState(scene.robot,scene.joints[name],q,physicsClientId=scene.client)
        world_from_base=base_root_world(scene)
        base_from_camera=inverse(world_from_base)@inverse(camera.world_to_camera_matrix())
        table_z=scene.table_height-world_from_base[2,3]
        for index in range(count):
            shape=('cube','sphere','cylinder')[index%3]
            size=float(rng.uniform(.025,.055)); xy=rng.uniform([-.08,-.075],[.035,.075])
            yaw=float(rng.uniform(-np.pi,np.pi))
            body=scene.spawn_object(shape,xy,size=size)
            center=np.array(p.getBasePositionAndOrientation(body,physicsClientId=scene.client)[0])
            p.resetBasePositionAndOrientation(body,center,p.getQuaternionFromEuler([0,0,yaw]),physicsClientId=scene.client)
            view=p.computeViewMatrix(camera.eye,camera.target,camera.up)
            frame=p.getCameraImage(camera.width,camera.height,view,camera.projection_matrix(),
                                   renderer=p.ER_TINY_RENDERER,physicsClientId=scene.client)
            rgb=np.asarray(frame[2],np.uint8).reshape(camera.height,camera.width,4)[...,:3]
            depth=depth_buffer_to_meters(np.asarray(frame[3]).reshape(camera.height,camera.width),camera.near,camera.far)
            ids=np.asarray(frame[4]).reshape(camera.height,camera.width)
            mask=(ids>=0)&((ids&((1<<24)-1))==body)
            result=estimate_grasps(depth,mask,camera.intrinsics(),base_from_camera,table_z_m=table_z,
                workspace_xy=[[-.05,.5],[-.25,.25]],config=GraspConfig(max_opening_m=.075))
            true_base=(inverse(world_from_base)@np.r_[center,1])[:3]
            row=dict(scene_id=f'U{index+1:02d}',shape=shape,size_m=size,yaw_rad=yaw,
                     true_center_base_m=true_base.tolist(),status=result['status'],reason=result['reason'],
                     lateral_tcp_offset_m=None,estimated_height_error_m=None,opening_margin_over_true_width_m=None)
            if result['status']=='ok':
                candidate=result['candidates'][0]
                pose=np.array(candidate['base_from_tcp'])
                axis=np.array([np.cos(candidate['yaw_rad']),np.sin(candidate['yaw_rad'])])
                relative=candidate['yaw_rad']-yaw
                true_width=size*(abs(np.cos(relative))+abs(np.sin(relative))) if shape=='cube' else size
                row.update(lateral_tcp_offset_m=float(np.linalg.norm(pose[:2,3]-true_base[:2])),
                           estimated_height_error_m=float(result['estimated_height_m']-size),
                           opening_margin_over_true_width_m=float(candidate['opening_m']-true_width))
            folder=output/row['scene_id'];folder.mkdir()
            Image.fromarray(rgb).save(folder/'rgb.png');np.save(folder/'depth_m.npy',depth);np.save(folder/'oracle_mask.npy',mask)
            (folder/'grasp.json').write_text(json.dumps(result,indent=2)+'\n')
            rows.append(row)
            p.removeBody(body,physicsClientId=scene.client)
    metrics={}
    for shape in ('cube','sphere','cylinder'):
        group=[r for r in rows if r['shape']==shape]; accepted=[r for r in group if r['status']=='ok']
        metrics[shape]=dict(attempted=len(group),proposals=len(accepted),
            mean_lateral_tcp_offset_mm=float(np.mean([r['lateral_tcp_offset_m'] for r in accepted])*1000) if accepted else None,
            mean_height_error_mm=float(np.mean([r['estimated_height_error_m'] for r in accepted])*1000) if accepted else None,
            openings_below_true_width=sum(r['opening_margin_over_true_width_m']<0 for r in accepted))
    summary=dict(seed=seed,count=count,by_shape=metrics,intrinsics=camera.intrinsics(),
        base_from_camera=base_from_camera.tolist(),table_z_m=float(table_z),
        protocol='Geometry only: exact sim camera transform and oracle visible masks. Dimensions/shape enter spawn/scoring only.',
        limitation='Proposals are not certified contacts; lateral TCP offset is not object-center reconstruction error; no grasp execution.',
        rows=rows)
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (output/'results.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--count',type=int,default=27)
    parser.add_argument('--seed',type=int,default=20261022)
    args=parser.parse_args()
    result=sweep(args.output,count=args.count,seed=args.seed)
    print(json.dumps(result['by_shape'],indent=2))


if __name__=='__main__':
    main()
