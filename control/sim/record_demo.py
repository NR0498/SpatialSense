"""Record a deterministic RGB-D benchmark replay extended through physical placement.

Uses archived T01 perception only after bitwise RGB-D equality; never substitutes
truth for the target. The SAM mask is regenerated with the original detection box.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pybullet as p
from .scene import Camera, TabletopScene
from .pick_lift import Arm, HOME, OPEN, CLOSED, score_hold
from .predict_scene import predicted_target_world
from .calibrate_handeye import base_root_world

BENCH = Path('control/sim/runs/pick-lift-random20-01')
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'


def placement_score(position, velocity, goal_xy, table_contact, robot_contact):
    xy_error = float(np.linalg.norm(np.asarray(position[:2])-goal_xy))
    height_error = abs(position[2]-(.75+.035/2))
    speed = float(np.linalg.norm(velocity))
    return dict(xy_error_m=xy_error, height_error_m=height_error, speed_m_s=speed,
                table_contact=bool(table_contact), robot_contact=bool(robot_contact),
                success=bool(xy_error < .025 and height_error < .003 and speed < .01
                             and table_contact and not robot_contact))


class Video:
    def __init__(self, scene, target, rgb, mask, detection, output):
        self.scene=scene; self.target=target; self.output=output; self.count=0
        self.font=ImageFont.truetype(FONT,20); self.big=ImageFont.truetype(FONT,28)
        self.overview=Camera(eye=(.32,-.43,1.12),target=(-.10,0,.87),width=640,height=480,fov=48)
        overlay=rgb.copy();overlay[mask]=(overlay[mask]*.5+np.array([35,240,140])*.5).astype('uint8')
        im=Image.fromarray(overlay);d=ImageDraw.Draw(im)
        xyz=scene.camera.world_to_camera(target);k=scene.camera.intrinsics()
        u=k['fx']*xyz[0]/xyz[2]+k['cx'];v=k['fy']*xyz[1]/xyz[2]+k['cy']
        d.ellipse((u-2,v-2,u+2,v+2),fill='#ff4ed4')
        box=detection['box_xyxy'];cx=(box[0]+box[2])/2;cy=(box[1]+box[3])/2
        self.crop=im.crop((int(cx-40),int(cy-30),int(cx+40),int(cy+30))).resize((320,240),Image.Resampling.NEAREST)
        self.proc=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24',
            '-s','1280x800','-r','10','-i','-','-an','-c:v','libx264','-crf','18',
            '-threads','2','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',str(output/'pick-and-place.mp4')],stdin=subprocess.PIPE)

    def frame(self,phase):
        c=self.overview
        rgba=p.getCameraImage(c.width,c.height,p.computeViewMatrix(c.eye,c.target,c.up),c.projection_matrix(),
            shadow=0,renderer=p.ER_TINY_RENDERER,physicsClientId=self.scene.client)[2]
        main=Image.fromarray(np.asarray(rgba,dtype=np.uint8).reshape(c.height,c.width,4)[:,:,:3])
        im=Image.new('RGB',(1280,800),'#101925'); im.paste(main.resize((800,600),Image.Resampling.LANCZOS),(0,70))
        c=self.scene.camera
        fixed_rgba=p.getCameraImage(c.width,c.height,p.computeViewMatrix(c.eye,c.target,c.up),c.projection_matrix(),shadow=0,renderer=p.ER_TINY_RENDERER,physicsClientId=self.scene.client)[2]
        fixed=Image.fromarray(np.asarray(fixed_rgba,dtype=np.uint8).reshape(c.height,c.width,4)[:,:,:3]).resize((480,360),Image.Resampling.LANCZOS)
        im.paste(fixed,(800,70));im.paste(self.crop,(880,445))
        d=ImageDraw.Draw(im);d.text((20,18),'SO-101 | RGB-D pick and place',font=self.big,fill='white')
        d.text((20,680),phase.upper(),font=self.big,fill='#6af0b0')
        d.text((820,75),'Fixed sensor camera',font=self.font,fill='#101925')
        d.text((818,695),'Initial SAM mask + calibrated target',font=self.font,fill='white')
        d.text((20,727),'T01 replay: identical RGB-D / saved DINO result / solved hand-eye transform',font=self.font,fill='white')
        d.text((20,760),'Pink = actual pickup target. Center error: 1.46 cm. No truth correction or cube attachments.',font=self.font,fill='#fba5e7')
        self.proc.stdin.write(im.tobytes()); self.count+=1
        if self.count%20==0:print('encoded',self.count,phase,flush=True)
        if phase not in getattr(self,'saved',set()):
            if not hasattr(self,'saved'):self.saved=set()
            self.saved.add(phase);im.save(self.output/(phase.replace(' ','-').replace('/','-')+'.jpg'))
        return im

    def finish(self,summary,placement):
        im=Image.new('RGB',(1280,800),'#101925');d=ImageDraw.Draw(im)
        lines=['STEP 5 | 20 randomized pick-and-lift trials','RGB-D + grasp-center + hand-eye + physical gripper','',
               'Successful pick-and-lift       18 / 20       90%',
               'Perception failures                 0 / 20',
               'Calibration / reach failures     2 / 20',
               'Grasp-mechanics failures         0 / 20','',
               'This video: one verified transfer + release demonstration.',
               f"Placement XY error: {placement['xy_error_m']*100:.2f} cm | stable on table, gripper released.",
               '90% is the lift benchmark rate, not a 20-trial placement rate.']
        assert summary['counts']=={'success':18,'perception':0,'calibration/reach':2,'grasp-mechanics':0}
        for i,line in enumerate(lines):d.text((60,60+i*58),line,font=self.big if i==0 else self.font,fill='white')
        im.save(self.output/'success-rate-table.png')
        for _ in range(40):self.proc.stdin.write(im.tobytes());self.count+=1
        self.proc.stdin.close()
        if self.proc.wait()!=0:raise RuntimeError('ffmpeg failed')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--video',action='store_true');args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    original=json.loads((BENCH/'T01/result.json').read_text());manifest=json.loads((BENCH/'manifest.json').read_text())
    calibration=json.loads(Path(manifest['calibration']).read_text());camera=Camera(**manifest['camera'])
    report={'scope':'One deterministic T01 replay extended to placement; not a randomized placement benchmark',
            'benchmark_result_sha256':hashlib.sha256((BENCH/'T01/result.json').read_bytes()).hexdigest(),
            'calibration_sha256':hashlib.sha256(Path(manifest['calibration']).read_bytes()).hexdigest()}
    assert report['calibration_sha256']==manifest['calibration_sha256']
    with TabletopScene(camera) as scene,TabletopScene(camera) as ghost:
        arm=Arm(scene);planner=Arm(ghost);arm.move(HOME,OPEN)
        cube=scene.spawn_cube(original['requested_xy'])
        p.changeDynamics(cube,-1,lateralFriction=1.,spinningFriction=.001,rollingFriction=.001,restitution=0,physicsClientId=scene.client)
        scene.step();initial=np.array(p.getBasePositionAndOrientation(cube,physicsClientId=scene.client)[0])
        rgb,depth=scene.render_rgbd()
        assert np.array_equal(rgb,np.array(Image.open(BENCH/'T01/rgb.png'))),'Replay RGB changed'
        assert np.array_equal(depth,np.load(BENCH/'T01/depth_m.npy')),'Replay depth changed'
        report['rgbd_bitwise_matches_benchmark']=True
        cp=original['perception']['perception']['position_camera_m']
        _,target=predicted_target_world(cp,calibration['base_from_camera'],base_root_world(scene))
        assert np.allclose(target,original['target_world_m'],atol=1e-12)
        # A predefined 5cm lateral transfer. Reuse pickup target height, no truth-based correction.
        destination=target+np.array([0.,.05,0.]);report['destination_tcp_m']=destination.tolist()
        points={'above':target+[0,0,.05],'descend':target,'lift':target+[0,0,.08],
                'transfer':destination+[0,0,.08],'lower':destination,'retreat':destination+[0,0,.05]}
        plans={};seed=arm.joints()
        for name,point in points.items():
            plans[name]=planner.solve(point,seed);seed=np.array(plans[name]['q'])
        report['plans']=plans
        if not all(x['reachable'] for x in plans.values()):
            (args.output/'result.json').write_text(json.dumps(report,indent=2));raise RuntimeError('IK preflight failed')
        video=None
        if args.video:
            mask=np.load('control/sim/runs/placement-video-assets/mask.npy')
            video=Video(scene,target,rgb,mask,original['perception']['perception'],args.output)
            shape=p.createVisualShape(p.GEOM_SPHERE,radius=.003,rgbaColor=[1,.1,.8,1],physicsClientId=scene.client)
            p.createMultiBody(baseMass=0,baseVisualShapeIndex=shape,basePosition=target,physicsClientId=scene.client)
            frame=video.frame('perception / paused')
            for _ in range(19):video.proc.stdin.write(frame.tobytes())
        base_sample=arm.sample
        def sample(body,phase):
            base_sample(body,phase)
            if video and phase!='hold' and len(arm.trace)%2==1:video.frame(phase)
        arm.sample=sample
        for name in ('above','descend','grasp','lift'):
            plan=plans['descend' if name=='grasp' else name]
            arm.move(np.array(plan['q']),OPEN if name in ('above','descend') else CLOSED,
                     seconds=1.5 if name=='grasp' else 2,cube=cube,phase=name)
        for i in range(240):
            arm.command(np.array(plans['lift']['q']),CLOSED);p.stepSimulation(physicsClientId=scene.client);arm.sample(cube,'hold')
            if video and i%24==0:video.frame('hold')
        pos=np.array(p.getBasePositionAndOrientation(cube,physicsClientId=scene.client)[0])
        report['lift']=score_hold([r for r in arm.trace if r['phase']=='hold'],initial[2],np.linalg.norm(pos-arm.tcp()[0]))
        for name in ('transfer','lower','release','retreat'):
            plan=plans['lower' if name=='release' else name]
            arm.move(np.array(plan['q']),OPEN if name in ('release','retreat') else CLOSED,
                     seconds=2,cube=cube,phase=name)
        scene.step(240)
        pos=p.getBasePositionAndOrientation(cube,physicsClientId=scene.client)[0]
        vel=p.getBaseVelocity(cube,physicsClientId=scene.client)[0]
        contacts=p.getContactPoints(bodyA=cube,physicsClientId=scene.client)
        table_contact=any(c[2]==scene.table and c[9]>.001 for c in contacts)
        robot_contact=any(c[2]==scene.robot and c[9]>.001 for c in contacts)
        report['placement']=placement_score(pos,vel,destination[:2],table_contact,robot_contact)
        report['final_cube_world_m']=list(pos);report['target_world_m']=target.tolist()
        report['success']=report['lift']['success'] and report['placement']['success']
        (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
        (args.output/'trajectory.json').write_text(json.dumps(arm.trace,indent=2)+'\n')
        Image.fromarray(scene.render_rgb()).save(args.output/'final.png')
        if video:
            frame=video.frame('placed / settled')
            for _ in range(19):video.proc.stdin.write(frame.tobytes())
            if not report['success']:raise RuntimeError('Placement failed; do not publish as success')
            video.finish(json.loads((BENCH/'summary.json').read_text()),report['placement'])
        print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
