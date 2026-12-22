"""Fit a known upright primitive to an aligned RGB-D object mask.

No simulator state is used. Shape/dimensions and object-axis orientation are
explicit priors; this is not general 6-DoF pose or unknown-object reconstruction.
"""
import numpy as np
from scipy.ndimage import binary_erosion
from scipy.optimize import least_squares


def surface_distance(points, center, shape, size):
    p=np.asarray(points)-center
    if shape=='sphere':return np.linalg.norm(p,axis=1)-size/2
    if shape=='cube':q=np.abs(p)-size/2
    elif shape=='cylinder':q=np.column_stack((np.linalg.norm(p[:,:2],axis=1)-size/2,np.abs(p[:,2])-size/2))
    else:raise ValueError('shape must be cube, sphere or cylinder')
    return np.linalg.norm(np.maximum(q,0),axis=1)+np.minimum(np.max(q,axis=1),0)


def estimate_geometry_center(depth_m,mask,intrinsics,*,shape,size_m,axes_camera):
    """Return camera-frame center from known-size surface fitting, or reject.

    axes_camera's columns are the assumed object axes in optical-camera space.
    Cubes/cylinders are upright with known yaw. Spheres ignore orientation.
    Erode mask by one pixel to avoid mixed boundary depth; robust surface fitting
    tolerates small segmentation errors. All tolerances are in meters.
    """
    depth=np.asarray(depth_m);mask=np.asarray(mask);rotation=np.asarray(axes_camera,dtype=float)
    if depth.ndim!=2 or mask.shape!=depth.shape or mask.dtype!=bool:raise ValueError('aligned HxW depth and boolean mask required')
    if shape not in ('cube','sphere','cylinder') or not np.isfinite(size_m) or size_m<=0:raise ValueError('valid shape and positive size required')
    if rotation.shape!=(3,3) or not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-5) or np.linalg.det(rotation)<0:raise ValueError('axes_camera must be a proper rotation')
    valid=binary_erosion(mask)&np.isfinite(depth)&(depth>0)
    v,u=np.nonzero(valid)
    if len(u)<30:return dict(status='rejected',reason='insufficient_interior_depth',point_count=len(u))
    z=depth[v,u].astype(float);k=intrinsics;origin=k.get('pixel_origin',0)
    camera_points=np.column_stack(((u+origin-k['cx'])*z/k['fx'],(v+origin-k['cy'])*z/k['fy'],z))
    # Deterministic thinning bounds fitting work without selecting points by truth.
    if len(z)>1500:camera_points=camera_points[np.linspace(0,len(z)-1,1500).astype(int)]
    points=camera_points@rotation
    start=np.median(points,axis=0);direction=start/np.linalg.norm(start)
    fits=[least_squares(lambda center:surface_distance(points,center,shape,size_m),
                       start+direction*size_m*offset,bounds=(start-size_m,start+size_m),
                       loss='soft_l1',f_scale=.001,max_nfev=200)
          for offset in (0,.3,.6)]
    fit=min(fits,key=lambda f:f.cost);residual=np.abs(surface_distance(points,fit.x,shape,size_m))
    singular=np.linalg.svd(fit.jac,compute_uv=False);condition=float(singular[0]/max(singular[-1],1e-12))
    p90=float(np.percentile(residual,90));accepted=bool(fit.success and p90<.004 and condition<1000)
    return dict(status='ok' if accepted else 'rejected',reason='known_primitive_fit' if accepted else 'poor_or_degenerate_surface_fit',
                position_camera_m=(rotation@fit.x).tolist(),point_count=len(points),p90_surface_error_m=p90,
                rms_surface_error_m=float(np.sqrt(np.mean(residual**2))),jacobian_condition=condition,
                shape=shape,size_m=size_m,assumption='known size; upright, axis-aligned cube/cylinder; observed surface only')
