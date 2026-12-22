"""Independent geometry, units, planning and hardware-boundary regressions."""
import copy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from calibration.hardware import check_alignment_edges, check_depth_references, fit_handeye
from calibration.solve_handeye import inverse, transform
from control.robot.execution import run
from control.robot.kinematics import PlanningModel
from control.robot.pipeline import observe_target, prepare, verify_sequence
from control.robot.profile import (CHECKS, blockers, example_profile, interpolate_measured,
                                    measurement_signature, to_degrees, to_urdf)
from control.robot.prompt import parse_instruction
from perception.grasp import GraspConfig, estimate_grasps


@pytest.fixture
def profile():
    p = example_profile()
    p.update(link_from_tcp=np.eye(4).tolist(), base_from_camera=np.diag([1.,-1.,-1.,1.]).tolist(),
             workspace_xy=[[-.2,.2],[-.2,.2]], home_deg=[0.]*5,
             tray=dict(center_xy=[.12,.08], inner_size_xy_m=[.12,.10], surface_z_m=.005, rim_height_m=.01))
    p["base_from_camera"][2][3] = 1.
    p["gripper"] = dict(max_opening_m=.075, finger_pad_depth_m=.025, close_percent=0,
                        opening_to_percent=[[0.,0.],[.075,100.]], percent_to_urdf_rad=[[0.,-.17],[100.,1.7]])
    return p


def depth_fixture(*, size=.035, height=.035, center=(.02,.01), sphere=False):
    h,w=240,320
    k=dict(fx=500.,fy=500.,cx=w/2,cy=h/2,width=w,height=h)
    v,u=np.indices((h,w))
    x=(u-k['cx'])*(1-height)/k['fx']
    y=-(v-k['cy'])*(1-height)/k['fy']
    if sphere:
        mask=(x-center[0])**2+(y-center[1])**2<(size/2)**2
    else:
        mask=(np.abs(x-center[0])<size/2)&(np.abs(y-center[1])<size/2)
    depth=np.ones((h,w),np.float32)
    depth[mask]=1-height
    return np.zeros((h,w,3),np.uint8), depth, mask, k


@pytest.mark.parametrize('text',['the red cube','a red cube.','Pick up the red cube and put it in the tray.',
                                 'please grab the red cube and place it into the fixed tray'])
def test_prompt_specific_grounding_query(text):
    assert parse_instruction(text)['query']=='a red cube.'


@pytest.mark.parametrize('text',['pick up the cup and put it beside the box',
                                 'pick up the cube then stack it','cube and sphere',''])
def test_unsupported_task_is_not_silently_reinterpreted(text):
    with pytest.raises(ValueError):
        parse_instruction(text)


@pytest.mark.parametrize('size,height,center',[(.024,.028,(-.05,.02)),(.035,.035,(.04,-.04)),(.052,.05,(0.,0.))])
def test_unknown_dimensions_estimated_from_pixels(profile,size,height,center):
    _,depth,mask,k=depth_fixture(size=size,height=height,center=center)
    result=estimate_grasps(depth,mask,k,profile['base_from_camera'],table_z_m=0,
                            workspace_xy=profile['workspace_xy'],config=GraspConfig(max_opening_m=.075))
    assert result['status']=='ok',result
    candidate=result['candidates'][0]
    pose=np.array(candidate['base_from_tcp'])
    np.testing.assert_allclose(pose[:2,3],center,atol=.003)
    assert abs(result['estimated_height_m']-height)<1e-6
    assert abs(candidate['observed_width_m']-size)<.005
    assert candidate['opening_m']>candidate['observed_width_m']
    assert not result['hidden_geometry_verified']


def test_missing_depth_and_oversized_objects_rejected(profile):
    _,depth,mask,k=depth_fixture()
    depth[mask]=0
    result=estimate_grasps(depth,mask,k,profile['base_from_camera'],table_z_m=0,workspace_xy=profile['workspace_xy'])
    assert result['reason']=='insufficient_target_depth'
    _,depth,mask,k=depth_fixture(size=.13,height=.04)
    result=estimate_grasps(depth,mask,k,profile['base_from_camera'],table_z_m=0,workspace_xy=profile['workspace_xy'])
    assert result['reason']=='no_gripper_width_candidate'


def test_pixel_to_base_transform_and_mask_returned_once(profile):
    rgb,depth,mask,k=depth_fixture()
    profile['intrinsics']=k
    calls=[]
    def locator(image,query,**kwargs):
        calls.append((query,kwargs))
        return dict(status='ok',mask=mask.copy(),confidence=.8,box_xyxy=[160,100,190,125])
    result=prepare(rgb,depth,k,'pick up the red cube and put it in the tray',profile,locator=locator)
    assert result['status']=='ok'
    assert len(calls)==1
    assert calls[0][1]['external_depth_map'] is depth
    assert calls[0][1]['box_sanity'].expected_size_m is None
    assert calls[0][1]['return_mask']


def test_ambiguous_two_matching_objects_abstains():
    rgb,depth,mask,k=depth_fixture()
    def locator(*args,**kwargs):
        return dict(status='ok',mask=mask,detections=[
            dict(confidence=.8,box_xyxy=[10,10,25,25]),dict(confidence=.78,box_xyxy=[90,90,115,115])])
    _, result=observe_target(rgb,depth,k,'red cube',locator=locator)
    assert result['status']=='ambiguous_target'


def test_unverified_profile_refuses_execution_before_opening_devices(tmp_path,profile):
    opened=[]
    def forbidden(*args,**kwargs):
        opened.append(True)
        raise AssertionError('Must never open hardware')
    with pytest.raises(ValueError,match='pending physical check'):
        run(profile,'red cube',tmp_path/'run',execute=True,camera_factory=forbidden,follower_factory=forbidden)
    assert not opened and not (tmp_path/'run').exists()


def test_evidence_hash_and_configuration_changes_invalidate_readiness(tmp_path,profile):
    for name in CHECKS:
        evidence=tmp_path/(name+'.json')
        evidence.write_text(json.dumps(dict(check=name,passed=True)))
        profile['verification'][name]=dict(verified=True,evidence=str(evidence),
            sha256=hashlib.sha256(evidence.read_bytes()).hexdigest(),measurement_signature=measurement_signature(profile,name))
    assert blockers(profile,execution=True)==[]
    profile['base_spacer_height_m']=.01
    assert any('workspace: configuration changed' in item for item in blockers(profile,execution=True))
    assert any('handeye: configuration changed' in item for item in blockers(profile,execution=True))
    (tmp_path/'physical_depth.json').write_text('{}')
    assert any('physical_depth: evidence hash' in item for item in blockers(profile,execution=True))


def test_units_and_measured_gripper_mapping(profile):
    profile['joint_mapping']['elbow_flex']=dict(sign=-1,zero_deg=5.)
    degrees=np.array([12.,-24.,30.,40.,-18.])
    np.testing.assert_allclose(to_degrees(profile,to_urdf(profile,degrees)),degrees)
    assert interpolate_measured([[0.,0.],[.06,100.]],.03)==50
    with pytest.raises(ValueError,match='outside measured'):
        interpolate_measured([[0.,0.],[.06,100.]],.08)


def test_urdf_fk_ik_roundtrip_and_table_collision(profile):
    with PlanningModel(profile) as model:
        q=np.array([.2,-.3,.5,.4,-.2])
        target=model.fk(q)
        fit=model.solve(target,q)
        assert fit['reachable']
        assert fit['position_error_m']<1e-6
        model.profile['table_z_m']=.4
        model.configure_scene()
        assert model.collision(q,.5)=='table'


def test_visual_evidence_requires_duration_and_stability():
    e=[dict(captured_at_s=t,result=dict(verified=True,centroid_m=[0,0,.02])) for t in (0.,1.5,3.)]
    assert verify_sequence(e,minimum_span_s=3)['verified']
    assert not verify_sequence(e[:2],minimum_span_s=3)['verified']
    e[-1]['result']['centroid_m'][0]=.02
    assert verify_sequence(e,minimum_span_s=3)['reason']=='object_not_settled'


def test_physical_range_check_accounts_for_off_axis_ray(tmp_path):
    rows=[]
    k=dict(fx=100.,fy=100.,cx=30.,cy=30.,width=80,height=60)
    roi=[57,27,62,32]
    v,u=np.indices((5,5))
    factor=np.sqrt(1+((u+57-k['cx'])/k['fx'])**2+((v+27-k['cy'])/k['fy'])**2)
    for i,z in enumerate((.5,.7,.9)):
        folder=tmp_path/str(i);folder.mkdir()
        np.save(folder/'depth_m.npy',np.full((60,80),z,np.float32))
        (folder/'intrinsics.json').write_text(json.dumps(k))
        rows.append(dict(capture=str(folder),roi_xyxy=roi,distance_kind='range',
                         measured_distance_m=float(np.median(factor*z))))
    result=check_depth_references(rows)
    assert result['passed']
    assert result['median_absolute_error_m']<1e-6
    rows[-1]['measured_distance_m']+=.04
    assert not check_depth_references(rows)['passed']


def test_handeye_heldout_metrics_have_correct_units_and_no_truth_in_solver():
    rng=np.random.default_rng(123)
    camera=transform(cv2.Rodrigues(np.array([.4,-.7,.2]))[0],[.35,-.2,.65])
    mounting=transform(cv2.Rodrigues(np.array([.2,.1,-.3]))[0],[.01,.02,.07])
    k=dict(fx=500.,fy=500.,cx=320.,cy=200.,width=640,height=400)
    matrix=np.array([[500.,0,320],[0,500.,200],[0,0,1.]])
    size=.04
    corners=np.array([[-size/2,size/2,0],[size/2,size/2,0],[size/2,-size/2,0],[-size/2,-size/2,0]])
    samples=[]
    for i in range(20):
        gripper=transform(cv2.Rodrigues(rng.uniform(-.9,.9,3))[0],rng.uniform(-.2,.2,3))
        target=inverse(camera)@gripper@mounting
        px=cv2.projectPoints(corners,cv2.Rodrigues(target[:3,:3])[0],target[:3,3],matrix,np.zeros(5))[0].reshape(4,2)
        samples.append(dict(gripper_to_base=gripper.tolist(),target_to_camera=target.tolist(),
            marker_id=7,marker_size_m=size,dictionary='DICT_4X4_50',intrinsics=k,corners_px=px.tolist(),
            pnp_error_px=0.,stationary_joint_delta_deg=0.,kinematics_signature='fixture',source=str(i)))
    result=fit_handeye(samples)
    assert result['passed'] and result['heldout_count']==5 and result['fit_count']==15
    np.testing.assert_allclose(result['base_from_camera'],camera,atol=1e-9)
    samples[-1]['target_to_camera'][0][3]+=.03
    assert not fit_handeye(samples)['passed']


def test_oblique_sphere_opening_uses_silhouette_bound_not_visible_half():
    import pybullet as p
    from control.sim.scene import Camera, TabletopScene, depth_buffer_to_meters
    from control.sim.calibrate_handeye import base_root_world
    camera=Camera()
    with TabletopScene(camera) as scene:
        body=scene.spawn_object('sphere',[-.03,.03],size=.045)
        frame=p.getCameraImage(camera.width,camera.height,p.computeViewMatrix(camera.eye,camera.target,camera.up),
                               camera.projection_matrix(),renderer=p.ER_TINY_RENDERER,physicsClientId=scene.client)
        depth=depth_buffer_to_meters(np.asarray(frame[3]).reshape(camera.height,camera.width),camera.near,camera.far)
        ids=np.asarray(frame[4]).reshape(camera.height,camera.width);mask=(ids>=0)&((ids&((1<<24)-1))==body)
        base=base_root_world(scene)
        t=inverse(base)@inverse(camera.world_to_camera_matrix())
        result=estimate_grasps(depth,mask,camera.intrinsics(),t,table_z_m=scene.table_height-base[2,3],
                                workspace_xy=[[-.05,.5],[-.25,.25]])
        assert result['status']=='ok',result
        assert result['candidates'][0]['opening_m']>=.045
        assert result['candidates'][0]['conservative_width_bound_m']>result['candidates'][0]['observed_width_m']


def test_foreground_occlusion_rejects_unsafe_silhouette_bound(profile):
    from scipy.ndimage import binary_dilation
    _,depth,mask,k=depth_fixture()
    depth[binary_dilation(mask,iterations=2)&~mask]=.85
    result=estimate_grasps(depth,mask,k,profile['base_from_camera'],table_z_m=0,workspace_xy=profile['workspace_xy'])
    assert result['reason']=='foreground_occlusion_invalidates_full_silhouette_bound'


def test_evaluation_preserves_72_scenes_and_human_review(tmp_path,profile):
    from control.robot.evaluate import make_manifest,summarize
    objects=[dict(id=str(i),description=f'red object {i}',split='development' if i<6 else 'heldout') for i in range(8)]
    manifest=make_manifest(profile,objects)
    assert len(manifest['scenes'])==72
    assert all(sum(s['group']==g for s in manifest['scenes'])==24 for g in ('familiar','reserved_positions','unseen_objects'))
    video=tmp_path/'example.mp4';video.write_bytes(b'fixture')
    review=dict(scene_id=manifest['scenes'][0]['scene_id'],reviewed=True,reviewer='fixture',video=str(video),
                attempts=[dict(correct_object=True,lift_5cm_1s=True,inside_tray=True,stable_3s=True,
                               human_assistance=False,elapsed_s=20.)])
    result=summarize(manifest,[review])
    assert result['reviewed']==1 and result['pending']==71
    assert result['groups']['overall']['first_attempt_successes']==1
    review['attempts'][0]['human_assistance']=True
    review['failure_category']='grasp-mechanics'
    result=summarize(manifest,[review])
    assert result['groups']['overall']['first_attempt_successes']==0


def test_transport_requires_motion_flag_and_bounds_every_command(profile,monkeypatch):
    from control.robot.follower import Follower
    import control.robot.follower as module
    readonly=Follower(profile)
    with pytest.raises(RuntimeError,match='Motion disabled'):
        readonly.move([0.]*5,0)
    class Robot:
        def __init__(self):
            self.state={j+'.pos':0. for j in ('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')}
            self.commands=[]
        def get_observation(self):
            return self.state.copy()
        def send_action(self,action):
            self.commands.append(action.copy());self.state.update(action)
            return action
    transport=Follower.__new__(Follower)
    transport.profile=profile;transport.allow_motion=True;transport.calibration_matches=True;transport.robot=Robot()
    monkeypatch.setattr(module.time,'sleep',lambda _:None)
    transport.move([2.]*5,5.)
    assert transport.robot.commands
    last=0
    for command in transport.robot.commands:
        assert abs(command['shoulder_pan.pos']-last)<=profile['motion']['max_step_deg']
        last=command['shoulder_pan.pos']
    count=len(transport.robot.commands)
    with pytest.raises(RuntimeError,match='Operator stop'):
        transport.move([10.]*5,5.,stop=lambda:True)
    assert len(transport.robot.commands)==count


def test_recording_has_single_camera_owner_and_playable_video(tmp_path):
    import threading,time
    from control.camera.aurora930 import RGBDFrame
    from control.robot.recording import RecordingCamera
    owners=[];closed=[]
    class Camera:
        calibration={}
        def __enter__(self):return self
        def __exit__(self,*_):closed.append(True)
        def capture_rgbd(self):
            owners.append(threading.get_ident())
            return RGBDFrame(np.zeros((24,32,3),np.uint8),np.full((24,32),500,np.uint16),
                np.full((24,32),.5,np.float32),{},dict(equal_nonzero_sensor_timestamps=True),time.time())
    with RecordingCamera(tmp_path,fps=30,camera_factory=Camera) as camera:
        for _ in range(4):
            assert camera.capture_rgbd().depth_m[0,0]==.5
    assert len(set(owners))==1 and closed
    video=cv2.VideoCapture(str(tmp_path/'camera.mp4'))
    ok,frame=video.read();video.release()
    assert ok and frame.shape[:2]==(48,64)
    assert len((tmp_path/'video_timestamps.jsonl').read_text().splitlines())>=3


def test_blocked_jaw_is_contact_candidate_not_a_motion_timeout(profile,monkeypatch):
    from control.robot.follower import Follower
    from control.robot.profile import JOINTS
    import control.robot.follower as module
    clock=[0.]
    monkeypatch.setattr(module.time,'monotonic',lambda:clock[0])
    monkeypatch.setattr(module.time,'sleep',lambda dt:clock.__setitem__(0,clock[0]+max(dt,.1)))
    class Robot:
        def get_observation(self):
            return {**{j+'.pos':0. for j in JOINTS},'gripper.pos':40.}
        def send_action(self,action):return action
    transport=Follower.__new__(Follower)
    transport.profile=profile;transport.allow_motion=True;transport.calibration_matches=True;transport.robot=Robot()
    result=transport.move([0.]*5,0.,phase='grasp')
    assert result['gripper_contact_candidate'] is True
    assert result['observed_gripper_percent']==40.


def test_localization_mask_is_opt_in_and_preserves_dataset_schema(monkeypatch):
    from perception import localize
    image=np.zeros((24,32,3),np.uint8)
    depth=np.full((24,32),.5,np.float32)
    mask=np.zeros(depth.shape,bool);mask[6:18,10:22]=True
    monkeypatch.setattr(localize,'detect_objects',lambda *args:[dict(confidence=.8,box_xyxy=[10,6,22,18])])
    monkeypatch.setattr(localize,'segment_object',lambda *args:dict(mask=mask,mask_quality_score=.9))
    k=dict(fx=100.,fy=100.,cx=16.,cy=12.)
    default=localize.locate_object(image,'cube',intrinsics=k,external_depth_map=depth)
    requested=localize.locate_object(image,'cube',intrinsics=k,external_depth_map=depth,return_mask=True)
    assert 'mask' not in default and 'detections' not in default
    assert requested['mask'] is not mask
    requested['mask'][:]=False
    assert mask.any()


def test_joint_commands_follow_planned_segment_instead_of_independent_steps(profile,monkeypatch):
    from control.robot.follower import Follower
    from control.robot.profile import JOINTS
    import control.robot.follower as module
    class Robot:
        def __init__(self):
            self.state={**{j+'.pos':0. for j in JOINTS},'gripper.pos':0.}
            self.commands=[]
        def get_observation(self):return self.state.copy()
        def send_action(self,action):
            self.commands.append(action.copy());self.state.update(action);return action
    transport=Follower.__new__(Follower)
    transport.profile=profile;transport.allow_motion=True;transport.calibration_matches=True;transport.robot=Robot()
    monkeypatch.setattr(module.time,'sleep',lambda _:None)
    transport.move([8.,4.,0.,0.,0.],0.)
    assert transport.robot.commands[-1]['shoulder_pan.pos']==8.
    for command in transport.robot.commands:
        assert command['shoulder_lift.pos']==pytest.approx(command['shoulder_pan.pos']/2)


def test_live_plan_only_never_sends_motor_commands(tmp_path,profile,monkeypatch):
    import time
    import control.robot.execution as module
    from control.camera.aurora930 import RGBDFrame
    rgb,depth,mask,k=depth_fixture();profile['intrinsics']=k
    frame=RGBDFrame(rgb,(depth*1000).astype(np.uint16),depth,k,{},time.time())
    modes=[]
    class Robot:
        def __init__(self,p,allow_motion):modes.append(allow_motion)
        def __enter__(self):return self
        def __exit__(self,*_):pass
        def read(self):return np.zeros(5),0.
        def move(self,*args,**kwargs):raise AssertionError('Dry run must never send actions')
    class Camera:
        calibration={}
        def __enter__(self):return self
        def __exit__(self,*_):pass
        def capture_rgbd(self):return frame
    def locator(*args,**kwargs):return dict(status='ok',mask=mask,box_xyxy=[160,100,190,125])
    prepared=prepare(rgb,depth,k,'red cube',profile,locator=locator)
    monkeypatch.setattr(module,'prepare',lambda *args:prepared)
    monkeypatch.setattr(module,'plan_pick_place',lambda *args,**kwargs:dict(status='ok',reason='fixture',stages=[]))
    result=module.run(profile,'red cube',tmp_path/'dry-run',execute=False,
                      camera_factory=Camera,follower_factory=Robot)
    assert modes==[False]
    assert not result.get('error') and result['mode']=='plan_only'
    assert not result['automatic_success']


def test_raw_calibration_diagnostics_cannot_enable_motion_or_normalized_reads(profile):
    from control.robot.follower import Follower
    with pytest.raises(ValueError,match='raw read-only'):
        Follower(profile,allow_motion=True,require_matching_calibration=False)
    raw_only=Follower(profile,require_matching_calibration=False)
    with pytest.raises(ValueError,match='Normalized joint reads require matching'):
        raw_only.read()


def test_model_cache_cannot_relocate_explicit_motor_calibration(profile,tmp_path,monkeypatch):
    from control.robot.profile import ROOT,calibration_directory,measurement_signature
    monkeypatch.setenv('HF_HOME',str(tmp_path/'empty-model-cache'))
    assert calibration_directory(profile)==ROOT/'calibration/lerobot/so_follower'
    profile['calibration_dir']=str(tmp_path/'motor-calibration')
    folder=calibration_directory(profile);folder.mkdir()
    file=folder/(profile['robot_id']+'.json');file.write_text('{"offset":1}')
    before=measurement_signature(profile,'joint_mapping')
    file.write_text('{"offset":2}')
    assert measurement_signature(profile,'joint_mapping')!=before
