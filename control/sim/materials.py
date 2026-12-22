"""Procedural material textures and area-light approximation for RGB-D rendering.

No downloaded assets or PBR claims: PyBullet diffuse/specular shading, with RGB
averaged over nine light positions for softer shadows. Depth stays unaveraged.
"""
from pathlib import Path
import numpy as np
from PIL import Image
import pybullet as p
from .scene import depth_buffer_to_meters

ASSETS=Path(__file__).parent/'assets/materials'


def ensure_textures():
    ASSETS.mkdir(parents=True,exist_ok=True)
    wood=ASSETS/'wood-grain.png';plastic=ASSETS/'matte-plastic.png'
    if not wood.exists():
        rng=np.random.default_rng(734);y,x=np.mgrid[0:512,0:512]/512
        warped=x+.012*np.sin(y*15)+.008*np.sin(y*37+x*9)
        grain=np.sin(warped*240)+.4*np.sin(warped*690)+rng.normal(0,.15,x.shape)
        boards=((x*5)%1<.01)*-.20
        tone=np.clip(.78+.075*grain+boards,.40,1)
        Image.fromarray(np.uint8(tone[...,None]*np.array([192,137,84]))).save(wood)
    if not plastic.exists():
        rng=np.random.default_rng(735);noise=np.uint8(np.clip(rng.normal(242,4,(256,256)),225,255))
        Image.fromarray(np.repeat(noise[...,None],3,axis=2)).save(plastic)
    return wood,plastic


def apply_materials(scene,body):
    wood,plastic=ensure_textures()
    wood_id=p.loadTexture(str(wood),physicsClientId=scene.client)
    plastic_id=p.loadTexture(str(plastic),physicsClientId=scene.client)
    p.changeVisualShape(scene.table,-1,textureUniqueId=wood_id,rgbaColor=[1,1,1,1],specularColor=[.04]*3,physicsClientId=scene.client)
    p.changeVisualShape(body,-1,textureUniqueId=plastic_id,specularColor=[.025]*3,physicsClientId=scene.client)


def render_material_rgbd(scene):
    c=scene.camera;rgbs=[];depth=None
    for x in (-.7,0,.7):
        for y in (-.7,0,.7):
            capture=p.getCameraImage(c.width,c.height,p.computeViewMatrix(c.eye,c.target,c.up),c.projection_matrix(),
                lightDirection=[1.5+x,-1.5+y,3],lightColor=[1,.97,.92],lightAmbientCoeff=.55,
                lightDiffuseCoeff=.55,lightSpecularCoeff=.03,shadow=1,renderer=scene.renderer,physicsClientId=scene.client)
            rgbs.append(np.asarray(capture[2],dtype=np.uint8).reshape(c.height,c.width,4)[:,:,:3])
            buffer=np.asarray(capture[3]).reshape(c.height,c.width)
            if depth is None:depth=buffer.copy()
            elif not np.array_equal(buffer,depth):raise RuntimeError('Lighting changed depth geometry')
    return np.rint(np.mean(rgbs,axis=0)).astype(np.uint8),depth_buffer_to_meters(depth,c.near,c.far)
