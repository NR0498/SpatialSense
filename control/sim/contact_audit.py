"""Audit development contacts against actual STL triangles, not convex hulls."""
import argparse
import json,struct,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np,pybullet as p
from .scene import TabletopScene
from .gripper_scene import GripperScene
from .pick_lift import Arm,HOME,OPEN,CLOSED
urdf=Path('control/sim/so101_urdf/so101_new_calib.urdf');xml=ET.parse(urdf)
def triangles(path):
 d=path.read_bytes();n=struct.unpack_from('<I',d,80)[0];assert len(d)==84+50*n
 return np.frombuffer(d,dtype=np.dtype([('n','<f4',(3,)),('v','<f4',(3,3)),('a','<u2')]),offset=84)['v'].astype(float)
def distance(point,tris):
 a,b,c=tris[:,0],tris[:,1],tris[:,2];e=b-a;f=c-a;w=point-a;n=np.cross(e,f);n2=(n*n).sum(1);plane=(w*n).sum(1)/np.maximum(n2,1e-30);proj=point-plane[:,None]*n
 v=proj-a;ee=(e*e).sum(1);ff=(f*f).sum(1);ef=(e*f).sum(1);ev=(e*v).sum(1);fv=(f*v).sum(1);det=ee*ff-ef*ef
 u=(ev*ff-fv*ef)/np.maximum(det,1e-30);v=(fv*ee-ev*ef)/np.maximum(det,1e-30);inside=(u>=0)&(v>=0)&(u+v<=1)&(n2>1e-20)
 values=np.where(inside,abs(plane)*np.sqrt(n2),np.inf)
 for start,end in ((a,b),(b,c),(c,a)):
  edge=end-start;t=np.clip(((point-start)*edge).sum(1)/np.maximum((edge*edge).sum(1),1e-30),0,1);values=np.minimum(values,np.linalg.norm(point-(start+t[:,None]*edge),axis=1))
 return float(values.min())
def audit(compound=False):
 report=[]
 for name in ('G01','G04'):
  r=json.loads(Path('control/sim/runs/geometry-development-01',name,'result.json').read_text());s=r['spec']
  with (GripperScene if compound else TabletopScene)() as scene:
   arm=Arm(scene);arm.move(HOME,OPEN);body=scene.spawn_object('cube',s['xy'],size=s['size_m']);p.changeDynamics(body,-1,lateralFriction=1.,spinningFriction=.001,rollingFriction=.001,restitution=0,physicsClientId=scene.client);scene.step()
   for phase in ('above','descend','grasp'):
    arm.move(np.array(r['plans']['descend' if phase=='grasp' else phase]['q']),OPEN if phase!='grasp' else CLOSED,seconds=1.5 if phase=='grasp' else 2,cube=body,phase=phase)
   for contact in p.getContactPoints(scene.robot,body,physicsClientId=scene.client):
    link=contact[3]
    if contact[9]<=.001:continue
    state=p.getLinkState(scene.robot,link,physicsClientId=scene.client);inv=p.invertTransform(state[4],state[5]);point=p.multiplyTransforms(*inv,contact[5],[0,0,0,1])[0]
    linkname=p.getJointInfo(scene.robot,link,physicsClientId=scene.client)[12].decode();distances={}
    for coll in xml.find(f"./link[@name='{linkname}']").findall('collision'):
     origin=coll.find('origin');xyz=[float(x) for x in origin.get('xyz','0 0 0').split()];rpy=[float(x) for x in origin.get('rpy','0 0 0').split()];trans=p.invertTransform(xyz,p.getQuaternionFromEuler(rpy));local=p.multiplyTransforms(*trans,point,[0,0,0,1])[0];mesh=urdf.parent/coll.find('geometry/mesh').get('filename');distances[mesh.name]=distance(local,triangles(mesh))
    row=dict(case=name,link=link,normal_world=contact[7],force_n=contact[9],distance_to_original_mesh_m=distances);report.append(row);print(row)
 return report

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--compound",action="store_true");parser.add_argument("--output",type=Path,required=True);args=parser.parse_args()
 args.output.parent.mkdir(parents=True,exist_ok=True)
 with args.output.open("x") as f:json.dump(audit(args.compound),f,indent=2)

if __name__=="__main__":main()
