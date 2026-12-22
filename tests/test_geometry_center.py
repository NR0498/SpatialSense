import numpy as np
import pytest
from scipy.optimize import least_squares
from perception.geometry_center import surface_distance,estimate_geometry_center


@pytest.mark.parametrize('shape',['sphere','cube','cylinder'])
def test_known_surface_fit_recovers_center(shape):
    rng=np.random.default_rng(22);size=.035;center=np.array([.04,-.03,.7]);r=size/2
    if shape=='sphere':
        directions=rng.normal(size=(400,3));directions[:,2]=-np.abs(directions[:,2]);directions/=np.linalg.norm(directions,axis=1)[:,None];surface=directions*r
    elif shape=='cube':
        surface=rng.uniform(-r,r,(400,3));surface[:133,2]=-r;surface[133:266,0]=r;surface[266:,1]=-r
    else:
        theta=rng.uniform(-np.pi,np.pi,400);surface=np.column_stack((r*np.cos(theta),r*np.sin(theta),rng.uniform(-r,r,400)));surface[:200,:2]*=rng.uniform(0,1,(200,1));surface[:200,2]=-r
    points=surface+center
    assert np.max(np.abs(surface_distance(points,center,shape,size)))<1e-12
    fit=least_squares(lambda c:surface_distance(points,c,shape,size),center+[.002,-.002,-.004])
    np.testing.assert_allclose(fit.x,center,atol=1e-5)


def test_sparse_mask_rejects_and_bad_rotation_raises():
    k=dict(fx=100,fy=100,cx=10,cy=10);depth=np.ones((20,20));mask=np.zeros_like(depth,dtype=bool);mask[4:6,4:6]=True
    assert estimate_geometry_center(depth,mask,k,shape='sphere',size_m=.035,axes_camera=np.eye(3))['status']=='rejected'
    with pytest.raises(ValueError):estimate_geometry_center(depth,mask,k,shape='sphere',size_m=.035,axes_camera=np.ones((3,3)))


def test_rgbd_sphere_recovers_center_from_visible_front_surface():
    k=dict(fx=200,fy=200,cx=40,cy=40);v,u=np.mgrid[:80,:80]
    rays=np.stack(((u-40)/200,(v-40)/200,np.ones_like(u)),axis=-1)
    center=np.array([.01,-.01,.5]);radius=.0175
    a=(rays*rays).sum(axis=-1);b=rays@center;disc=b*b-a*(center@center-radius**2)
    mask=disc>0;depth=np.ones((80,80));depth[mask]=(b[mask]-np.sqrt(disc[mask]))/a[mask]
    result=estimate_geometry_center(depth,mask,k,shape='sphere',size_m=.035,axes_camera=np.eye(3))
    assert result['status']=='ok'
    np.testing.assert_allclose(result['position_camera_m'],center,atol=1e-5)


def test_single_plane_cube_fit_rejects_ambiguous_tangential_center():
    mask=np.zeros((80,80),dtype=bool);mask[36:45,36:45]=True
    result=estimate_geometry_center(np.full((80,80),.5),mask,dict(fx=200,fy=200,cx=40,cy=40),shape='cube',size_m=.035,axes_camera=np.eye(3))
    assert result['status']=='rejected'


def test_rotated_cube_rgbd_fit_uses_axis_prior():
    from scipy.spatial.transform import Rotation
    rotation=Rotation.from_euler('xy',[25,35],degrees=True).as_matrix()
    k=dict(fx=200,fy=200,cx=40,cy=40);v,u=np.mgrid[:80,:80]
    rays=np.stack(((u-40)/200,(v-40)/200,np.ones_like(u)),axis=-1)@rotation
    center=np.array([.005,-.005,.5]);local=center@rotation;half=.0175
    t1=(local-half)/rays;t2=(local+half)/rays
    near=np.minimum(t1,t2).max(axis=-1);far=np.maximum(t1,t2).min(axis=-1)
    mask=(near<far)&(near>0);depth=np.ones((80,80));depth[mask]=near[mask]
    result=estimate_geometry_center(depth,mask,k,shape='cube',size_m=.035,axes_camera=rotation)
    assert result['status']=='ok'
    np.testing.assert_allclose(result['position_camera_m'],center,atol=1e-5)
