"""Render every placement trial, including failures, from recorded physics states.

Pose resets below are visualization playback only; they never feed the evaluator.
Each state comes from the motor/contact simulation saved by placement_sweep.
"""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pybullet as p
from .scene import Camera, TabletopScene
from .record_demo import BENCH, FONT


def render(scene,camera):
    rgba=p.getCameraImage(camera.width,camera.height,p.computeViewMatrix(camera.eye,camera.target,camera.up),
        camera.projection_matrix(),shadow=0,renderer=p.ER_TINY_RENDERER,physicsClientId=scene.client)[2]
    return Image.fromarray(np.asarray(rgba,dtype=np.uint8).reshape(camera.height,camera.width,4)[:,:,:3])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True);args=parser.parse_args()
    out=args.run/'video';out.mkdir(exist_ok=False)
    manifest=json.loads((args.run/'manifest.json').read_text());summary=json.loads((args.run/'summary.json').read_text())
    font=ImageFont.truetype(FONT,20);big=ImageFont.truetype(FONT,28)
    proc=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1280x800','-r','5','-i','-',
        '-an','-c:v','libx264','-crf','18','-threads','2','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'all-20-placements.mp4')],stdin=subprocess.PIPE)
    frames=0;chapters=[]
    def write(im,count=1):
        nonlocal frames
        for _ in range(count):proc.stdin.write(im.tobytes());frames+=1
    def card(lines):
        im=Image.new('RGB',(1280,800),'#101925');d=ImageDraw.Draw(im)
        for i,line in enumerate(lines):d.text((45,65+i*57),line,font=big if i==0 else font,fill='white')
        return im
    write(card(['SO-101 | All 20 positions — successes AND failures','Same randomized positions as the original benchmark; no retries.',
        'RGB-D + grasp-center + solved hand-eye + motor/contact physics.',
        'Each placement destination is 5 cm in world +Y from the predicted pickup.',
        'Playback: 4x motion, with pauses to read outcomes.',
        'Pink: pickup target. Green: placement TCP destination.',
        'Masks are the initial SAM output, not live tracking.',
        'IK rejection means no motion: the failure gate stopped the attempt.',
        'Every trial is included, in order.']),20)
    overview=Camera(eye=(.32,-.43,1.12),target=(-.10,.01,.87),width=640,height=480,fov=48)
    camera=Camera(**manifest['camera'])
    small=Camera(**{**manifest['camera'],'width':320,'height':240,'calibration':None})
    # Preserve calibrated projection if this experiment ever uses explicit intrinsics.
    if camera.calibration is not None:small=Camera(**{**manifest['camera'],'width':320,'height':240,'calibration':[x/2 for x in camera.calibration]})
    posters=[]
    for n in range(1,21):
        name=f'T{n:02d}';folder=args.run/name;r=json.loads((folder/'result.json').read_text());states=json.loads((folder/'states.json').read_text())
        archived=json.loads((BENCH/name/'result.json').read_text());detection=archived['perception']['perception']
        rgb=np.asarray(Image.open(folder/'initial.png')).copy();mask=np.load(args.run/'masks'/f'{name}.npy')
        rgb[mask]=(rgb[mask]*.5+np.array([35,240,140])*.5).astype('uint8');initial=Image.fromarray(rgb);d=ImageDraw.Draw(initial)
        target=np.array(r['target_world_m']);cp=camera.world_to_camera(target);k=camera.intrinsics();u=k['fx']*cp[0]/cp[2]+k['cx'];v=k['fy']*cp[1]/cp[2]+k['cy']
        d.ellipse((u-2,v-2,u+2,v+2),fill='#ff4ed4');cx,cy=detection['mask_centroid_uv']
        crop=initial.crop((int(cx-40),int(cy-30),int(cx+40),int(cy+30))).resize((320,240),Image.Resampling.NEAREST)
        chapters.append(dict(id=name,start_seconds=frames/5,outcome=r['category'],stage=r['stage']))
        with TabletopScene(camera) as scene:
            cube=scene.spawn_cube(r['requested_xy'])
            for point,color in [(target,[1,.1,.8,1]),(r['destination_tcp_m'],[.1,1,.5,1])]:
                shape=p.createVisualShape(p.GEOM_SPHERE,radius=.003,rgbaColor=color,physicsClientId=scene.client)
                p.createMultiBody(baseMass=0,baseVisualShapeIndex=shape,basePosition=point,physicsClientId=scene.client)
            def frame(state,outcome=False):
                for j,value in enumerate(state['joints']):p.resetJointState(scene.robot,j,value,physicsClientId=scene.client)
                p.resetBasePositionAndOrientation(cube,state['cube_position'],state['cube_orientation'],physicsClientId=scene.client)
                im=Image.new('RGB',(1280,800),'#101925');im.paste(render(scene,overview).resize((800,600),Image.Resampling.LANCZOS),(0,70))
                im.paste(render(scene,small).resize((480,360),Image.Resampling.LANCZOS),(800,70));im.paste(crop,(880,442))
                d=ImageDraw.Draw(im);x,y=r['requested_xy'];color='#6af0b0' if r['success'] else '#ff8b88'
                d.text((20,18),f'{name} / 20 | Cube X {x*100:+.2f} cm, Y {y*100:+.2f} cm | '+('PASS' if r['success'] else 'FAIL'),font=big,fill=color)
                d.text((818,80),'Fixed camera / recorded state',font=font,fill='#101925')
                d.text((818,695),'Initial SAM mask + pickup target',font=font,fill='white')
                phase=state['phase'].upper().replace('_',' ')
                d.text((20,685),phase+(' | OUTCOME PAUSE' if outcome else ' | 4x playback'),font=big,fill=color)
                if r['placement']:
                    message=f"Placement XY error {r['placement']['max_xy_error_m']*100:.2f} cm / 2.50 cm limit; stable samples {r['placement']['passed_samples']}/240"
                else:
                    plan=r['plans'].get(r['stage'].replace('_preflight',''),{})
                    message=f"{r['stage']}: IK error {plan.get('position_error_m',0)*1000:.2f} mm / 5.00 mm limit; motion rejected"
                d.text((20,733),message,font=font,fill=color)
                d.text((20,769),'Saved motor/contact simulation; initial RGB-D verified identical to archived perception. No target correction.',font=font,fill='white')
                return im
            first=frame(states[0],True);first.save(out/f'{name}-initial.jpg');write(first,4)
            if len(states)>2:
                # 10 Hz saved physics states, every eighth state at 5 fps = 4x speed.
                for state in states[1:-1:8]:write(frame(state))
            final=frame(states[-1],True);final.save(out/f'{name}-outcome.jpg');write(final,12 if not r['success'] else 5)
            posters.append(final.resize((320,200)))
        print(f'Video {name}: {r["category"]}, frames={frames}',flush=True)
    table=card(['Full pick-and-place | 20 matched randomized positions',
        f"SUCCESS: {summary['successes']} / 20 = {summary['success_rate']*100:.0f}%",
        f"Perception failures: {summary['counts']['perception']}",
        f"Calibration / reach failures: {summary['counts']['calibration/reach']}",
        f"Grasp / placement mechanics failures: {summary['counts']['grasp-mechanics']}",
        f"Lift succeeded: {summary['lift_successes']}/20. Placement executed: {summary['placement_attempted']}/20.",
        'Placement: XY <2.5 cm, height error <3 mm, speed <1 cm/s,',
        'table contact and no robot contact throughout a 1-second settle check.',
        'Original pick-and-lift reference: 18/20 (90%). New results include release.',
        'No failed positions removed. No retries or retuning on this set.'])
    table.save(out/'success-rate-table.png');write(table,30)
    proc.stdin.close()
    if proc.wait()!=0:raise RuntimeError('ffmpeg encoding failed')
    sheet=Image.new('RGB',(1280,1000))
    for i,poster in enumerate(posters):sheet.paste(poster,((i%4)*320,(i//4)*200))
    sheet.save(out/'all-20-outcomes.jpg')
    (out/'chapters.json').write_text(json.dumps(chapters,indent=2)+'\n')
    (out/'video.json').write_text(json.dumps(dict(frames=frames,fps=5,duration_seconds=frames/5,motion_speed=4,all_trial_ids=[c['id'] for c in chapters]),indent=2)+'\n')

if __name__=='__main__':main()
