"""Presentation-only materials, workspace fixtures and supersampled captures."""
from pathlib import Path

import numpy as np
from PIL import Image
import pybullet as p


def visual_box(scene, half, position, color, orientation=(0, 0, 0, 1)):
    shape = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=color,
                                specularColor=[0.15, 0.15, 0.15], physicsClientId=scene.client)
    return p.createMultiBody(0, -1, shape, position, orientation, physicsClientId=scene.client)


def decorate(scene, cube, predicted=None, high=True):
    """Apply AFTER perception capture; visual fixtures do not affect collisions."""
    client = scene.client
    # Cover the default checker floor with a neutral visual plane.
    visual_box(scene, (200, 200, 0.003), (0, 0, 0), (0.77, 0.81, 0.86, 1))
    p.changeVisualShape(scene.table, -1, rgbaColor=[0.69, 0.73, 0.77, 1],
                        specularColor=[0.18, 0.18, 0.18], physicsClientId=client)
    # Dark edge/frame and legs make the scene scale and target height legible.
    visual_box(scene, (0.453, 0.353, 0.012), (0.1, 0, 0.688), (0.11, 0.15, 0.20, 1))
    for x in (-0.27, 0.47):
        for y in (-0.27, 0.27):
            visual_box(scene, (0.022, 0.022, 0.34), (x, y, 0.35), (0.13, 0.18, 0.24, 1))
            visual_box(scene, (0.032, 0.032, 0.009), (x, y, 0.012), (0.07, 0.09, 0.12, 1))
    # A subtle 10 cm grid on the work surface, made of actual visual geometry.
    for x in np.arange(-0.30, 0.51, 0.1):
        visual_box(scene, (0.00045, 0.34, 0.00012), (float(x), 0, 0.751), (0.49, 0.55, 0.61, 1))
    for y in np.arange(-0.30, 0.31, 0.1):
        visual_box(scene, (0.44, 0.00045, 0.00012), (0.10, float(y), 0.751), (0.49, 0.55, 0.61, 1))
    for link in range(-1, p.getNumJoints(scene.robot, physicsClientId=client)):
        p.changeVisualShape(scene.robot, link, specularColor=[0.35, 0.35, 0.35], physicsClientId=client)
    # External camera stand: a presentation of the configured optical center.
    eye = np.array(scene.camera.eye)
    visual_box(scene, (0.09, 0.09, 0.012), (eye[0], eye[1], 0.015), (0.10, 0.14, 0.19, 1))
    visual_box(scene, (0.012, 0.012, eye[2]/2), (eye[0], eye[1], eye[2]/2), (0.20, 0.25, 0.31, 1))
    camera_world = np.linalg.inv(scene.camera.world_to_camera_matrix())
    import cv2
    rotation_vector = cv2.Rodrigues(camera_world[:3, :3])[0].ravel()
    angle = np.linalg.norm(rotation_vector)
    quaternion = p.getQuaternionFromAxisAngle(rotation_vector/angle, float(angle)) if angle > 1e-9 else (0, 0, 0, 1)
    visual_box(scene, (0.04, 0.016, 0.019), eye, (0.08, 0.11, 0.16, 1), quaternion)
    lens_position = eye + camera_world[:3, 2] * 0.021
    lens = p.createVisualShape(p.GEOM_CYLINDER, radius=0.010, length=0.012,
                               rgbaColor=[0.12, 0.45, 0.65, 1], specularColor=[0.6]*3, physicsClientId=client)
    p.createMultiBody(0, -1, lens, lens_position, quaternion, physicsClientId=client)
    true = p.getBasePositionAndOrientation(cube, physicsClientId=client)[0]
    p.addUserDebugText('CUBE', [true[0], true[1], true[2]+0.055], [0.7, 0.08, 0.05], 1.1, physicsClientId=client)
    if predicted is not None:
        p.addUserDebugText('MODEL TARGET', np.asarray(predicted)+[0, 0, 0.045], [0.65, 0, 0.65], 1.1, physicsClientId=client)
        p.addUserDebugLine(true, predicted, [0.85, 0.05, 0.70], lineWidth=3, physicsClientId=client)
    p.addUserDebugText('FIXED CAMERA', eye+[0, 0, 0.07], [0.1, 0.3, 0.5], 0.9, physicsClientId=client)
    p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1, lightPosition=[1.5, -1.5, 3],
                              shadowMapResolution=4096 if high else 2048, shadowMapWorldSize=4,
                              shadowMapIntensity=0.35, physicsClientId=client)


def save_view(scene, orbit, path, width=1600, height=1000, high=True, hardware=False):
    """Supersample RGB only; these captures are not metric sensor inputs."""
    scale = 2 if high else 1
    capture = p.getCameraImage(width*scale, height*scale, orbit.view_matrix(),
                               p.computeProjectionMatrixFOV(55, width/height, 0.01, 8),
                               lightDirection=[1.5, -1.5, 3], lightColor=[1, 1, 1],
                               lightAmbientCoeff=0.55, lightDiffuseCoeff=0.55,
                               lightSpecularCoeff=0.2, shadow=1,
                               renderer=p.ER_BULLET_HARDWARE_OPENGL if hardware else p.ER_TINY_RENDERER,
                               physicsClientId=scene.client)
    rgb = np.asarray(capture[2], dtype=np.uint8).reshape(height*scale, width*scale, 4)[:, :, :3]
    image = Image.fromarray(rgb)
    if scale > 1:
        image = image.resize((width, height), Image.Resampling.LANCZOS)
    image.save(Path(path))
