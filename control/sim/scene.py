"""Tabletop scene in meters, Z up. Run: python -m control.sim.scene."""
import argparse
from datetime import datetime
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pybullet as p
from PIL import Image


@dataclass(frozen=True)
class Camera:
    # Provisional mount: replace with measured real-camera extrinsics/intrinsics.
    eye: tuple = (0.65, -0.75, 1.35)
    target: tuple = (0.15, 0.0, 0.77)
    up: tuple = (0, 0, 1)
    width: int = 640
    height: int = 480
    fov: float = 55.0  # vertical degrees
    near: float = 0.01
    far: float = 5.0
    calibration: tuple | None = None  # Optional measured (fx,fy,cx,cy), not a guessed FOV.

    def __post_init__(self):
        if self.width <= 0 or self.height <= 0 or not (0 < self.fov < 180):
            raise ValueError('Positive image dimensions and FOV in (0,180) required')
        if not (0 < self.near < self.far):
            raise ValueError('Require 0 < near < far')
        vectors = np.asarray([self.eye, self.target, self.up], dtype=float)
        if vectors.shape != (3, 3) or not np.isfinite(vectors).all():
            raise ValueError('Camera vectors must contain three finite coordinates')
        if np.linalg.norm(np.cross(vectors[1] - vectors[0], vectors[2])) < 1e-9:
            raise ValueError('Camera direction and up vector must be nonzero and nonparallel')
        if self.calibration is not None:
            if len(self.calibration) != 4 or not np.isfinite(self.calibration).all() or min(self.calibration[:2]) <= 0:
                raise ValueError('calibration must be finite fx,fy,cx,cy with positive focal lengths')

    def intrinsics(self):
        """Pinhole calibration for the exact render resolution and vertical FOV."""
        focal = self.height / (2 * np.tan(np.deg2rad(self.fov) / 2))
        fx, fy, cx, cy = self.calibration or (focal, focal, self.width / 2, self.height / 2)
        return dict(fx=float(fx), fy=float(fy), cx=float(cx), cy=float(cy), pixel_origin=0)

    def projection_matrix(self):
        k = self.intrinsics()
        n = self.near
        return p.computeProjectionMatrix(-k['cx'] * n / k['fx'], (self.width-k['cx']) * n / k['fx'],
                                         -(self.height-k['cy']) * n / k['fy'], k['cy'] * n / k['fy'], n, self.far)

    def world_to_camera_matrix(self):
        """World -> optical camera: X right, Y down, Z forward (meters)."""
        view = np.asarray(p.computeViewMatrix(self.eye, self.target, self.up)).reshape(4, 4, order='F')
        return np.diag([1., -1., -1., 1.]) @ view

    def world_to_camera(self, point):
        return (self.world_to_camera_matrix() @ np.r_[point, 1.])[:3]

    def camera_to_world(self, point):
        return (np.linalg.inv(self.world_to_camera_matrix()) @ np.r_[point, 1.])[:3]


def load_camera_config(path):
    """Load a camera profile; render an undistorted image matching the supplied K."""
    data = json.loads(Path(path).read_text())
    settings = dict(data['camera'])
    calibration = data.get('intrinsics')
    if calibration is not None:
        settings['calibration'] = tuple(calibration[key] for key in ('fx', 'fy', 'cx', 'cy'))
    if any(abs(v) > 1e-12 for v in data.get('distortion', [])):
        raise ValueError('Bullet renders undistorted pinhole images; use rectified intrinsics with zero distortion')
    return Camera(**settings)


def depth_buffer_to_meters(buffer, near, far):
    """Linear camera-axis Z, not Euclidean range. Buffer=1 maps to far plane."""
    if not (np.isfinite(near) and np.isfinite(far) and 0 < near < far):
        raise ValueError('Require finite 0 < near < far')
    values = np.asarray(buffer, dtype=np.float64)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError('Depth buffer must be finite and in [0,1]')
    return (near * far / (far - (far - near) * values)).astype(np.float32)


class TabletopScene:
    table_height = 0.75
    table_center = (0.10, 0.0)
    table_half_size = (0.45, 0.35)

    def __init__(self, camera=Camera(), gui=False, renderer='tiny', gui_options=''):
        if renderer not in ('tiny', 'opengl'):
            raise ValueError('renderer must be tiny or opengl')
        if renderer == 'opengl' and not gui:
            raise ValueError('OpenGL rendering requires --gui in this scene')
        self.camera = camera
        self.renderer = p.ER_TINY_RENDERER if renderer == 'tiny' else p.ER_BULLET_HARDWARE_OPENGL
        self.client = p.connect(p.GUI if gui else p.DIRECT, options=gui_options)
        if self.client < 0:
            raise RuntimeError("Could not connect to PyBullet")
        try:
            p.setGravity(0, 0, -9.81, physicsClientId=self.client)
            p.setTimeStep(1 / 240, physicsClientId=self.client)
            ground = p.createCollisionShape(p.GEOM_PLANE, physicsClientId=self.client)
            self.ground = p.createMultiBody(0, ground, physicsClientId=self.client)
            self.table = self._box((0.45, 0.35, 0.025), (0.10, 0, 0.725), (0.55, 0.40, 0.27, 1), 0)
            urdf = Path(__file__).parent / 'so101_urdf/so101_new_calib.urdf'
            if not urdf.is_file():
                raise FileNotFoundError("Run python scripts/vendor_so101.py first")
            self.robot = p.loadURDF(str(urdf), (-0.22, 0, self.table_height + 0.003), useFixedBase=True,
                                    flags=p.URDF_USE_INERTIA_FROM_FILE, physicsClientId=self.client)
            self.joints = {}
            for j in range(p.getNumJoints(self.robot, physicsClientId=self.client)):
                info = p.getJointInfo(self.robot, j, physicsClientId=self.client)
                if info[2] != p.JOINT_FIXED:
                    self.joints[info[1].decode()] = j
                    p.setJointMotorControl2(self.robot, j, p.POSITION_CONTROL, targetPosition=0,
                                            force=info[10], physicsClientId=self.client)
        except Exception:
            self.close()
            raise

    def _box(self, half, position, color, mass):
        collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=half, physicsClientId=self.client)
        visual = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=color, physicsClientId=self.client)
        return p.createMultiBody(mass, collision, visual, position, physicsClientId=self.client)

    def spawn_cube(self, position=(0.15, 0.0), color=(0.9, 0.1, 0.1, 1), size=0.035, mass=0.05):
        """Place a cube using world (x,y); its bottom starts on the tabletop."""
        if len(position) != 2 or not np.all(np.isfinite(position)):
            raise ValueError("position must be two finite world coordinates")
        if not np.isfinite(size) or size <= 0 or not np.isfinite(mass) or mass <= 0:
            raise ValueError("size and mass must be positive and finite")
        if len(color) != 4 or not np.all(np.isfinite(color)) or any(c < 0 or c > 1 for c in color):
            raise ValueError("color must be RGBA in [0,1]")
        if any(abs(v - center) + size / 2 > half for v, center, half in zip(position, self.table_center, self.table_half_size)):
            raise ValueError("Cube footprint must fit on the table")
        return self._box((size / 2,) * 3, (*position, self.table_height + size / 2), color, mass)

    def spawn_object(self, shape="cube", position=(0.15, 0.0),
                     color=(0.9, 0.1, 0.1, 1), size=0.035, mass=0.05):
        """Spawn a cube, sphere, or cylinder; size is edge/diameter and cylinder height."""
        if shape == "cube":
            return self.spawn_cube(position, color, size, mass)
        if shape not in ("sphere", "cylinder"):
            raise ValueError("shape must be cube, sphere or cylinder")
        if len(position) != 2 or not np.all(np.isfinite(position)):
            raise ValueError("position must be two finite world coordinates")
        if not np.isfinite(size) or size <= 0 or not np.isfinite(mass) or mass <= 0:
            raise ValueError("size and mass must be positive and finite")
        if len(color) != 4 or not np.all(np.isfinite(color)) or any(c < 0 or c > 1 for c in color):
            raise ValueError("color must be RGBA in [0,1]")
        if any(abs(v-center)+size/2 > half for v,center,half in zip(position,self.table_center,self.table_half_size)):
            raise ValueError("Object footprint must fit on the table")
        geometry = p.GEOM_SPHERE if shape == "sphere" else p.GEOM_CYLINDER
        collision = p.createCollisionShape(geometry, radius=size/2, **({"height": size} if shape == "cylinder" else {}), physicsClientId=self.client)
        visual = p.createVisualShape(geometry, radius=size/2, **({"length": size} if shape == "cylinder" else {}), rgbaColor=color, physicsClientId=self.client)
        return p.createMultiBody(mass, collision, visual, (*position,self.table_height+size/2), physicsClientId=self.client)

    def step(self, count=240):
        for _ in range(count):
            p.stepSimulation(physicsClientId=self.client)

    def render_rgbd(self):
        """Render aligned RGB uint8 and metric optical-Z float32 in one capture.

        Background/no-hit pixels have depth equal to the far clipping plane.
        Metric depth may be supplied to locate_object as external_depth_map.
        """
        c = self.camera
        view = p.computeViewMatrix(c.eye, c.target, c.up)
        projection = c.projection_matrix()
        capture = p.getCameraImage(c.width, c.height, view, projection, shadow=1,
                                   renderer=self.renderer, physicsClientId=self.client)
        rgb = np.asarray(capture[2], dtype=np.uint8).reshape(c.height, c.width, 4)[:, :, :3].copy()
        buffer = np.asarray(capture[3]).reshape(c.height, c.width)
        return rgb, depth_buffer_to_meters(buffer, c.near, c.far)

    def render_rgb(self):
        return self.render_rgbd()[0]

    def close(self):
        if p.isConnected(self.client):
            p.disconnect(self.client)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('control/sim/preview.png'))
    parser.add_argument('--no-display', action='store_true', help='Save RGB without opening a desktop viewer')
    parser.add_argument('--gui', action='store_true', help='Keep an interactive scene open with mouse/keyboard camera controls')
    parser.add_argument('--quality', choices=('high', 'standard'), default='high', help='Presentation screenshot and shadow quality for --gui')
    parser.add_argument('--smoke-test', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--eye', type=float, nargs=3, default=Camera.eye)
    parser.add_argument('--target', type=float, nargs=3, default=Camera.target)
    parser.add_argument('--fov', type=float, default=Camera.fov)
    parser.add_argument('--cube-xy', type=float, nargs=2, default=(0.15, 0))
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--renderer', choices=('tiny', 'opengl'), default='tiny')
    parser.add_argument('--camera-config', type=Path, help='JSON camera profile; overrides camera CLI settings')
    args = parser.parse_args()
    if args.smoke_test and not args.gui:
        parser.error('--smoke-test requires --gui')
    camera = load_camera_config(args.camera_config) if args.camera_config else Camera(
        eye=tuple(args.eye), target=tuple(args.target), fov=args.fov, width=args.width, height=args.height)
    options = '--width=1600 --height=1000 --background_color_red=0.83 --background_color_green=0.87 --background_color_blue=0.92'
    with TabletopScene(camera, gui=args.gui, renderer=args.renderer,
                       gui_options=options if args.gui else '') as scene:
        cube = scene.spawn_cube(args.cube_xy)
        scene.step()
        image = Image.fromarray(scene.render_rgb())
        args.output.parent.mkdir(parents=True, exist_ok=True)
        image.save(args.output)
        print(f'RGB preview: {args.output.resolve()}; joints: {list(scene.joints)}')
        if args.gui:
            from .presentation import decorate, save_view
            from .viewer_controls import ViewerControls, run_interactive
            decorate(scene, cube, high=args.quality == 'high')
            truth = p.getBasePositionAndOrientation(cube, physicsClientId=scene.client)[0]
            controls = ViewerControls(scene.client, truth, None, camera)
            output = args.output.parent / 'scene-views' / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
            output.mkdir(parents=True, exist_ok=True)
            save_view(scene, controls.camera, output / 'overview.png', high=args.quality == 'high')
            run_interactive(scene, controls, output, high=args.quality == 'high',
                            frames=120 if args.smoke_test else None)
        elif not args.no_display:
            image.show()


if __name__ == '__main__':
    main()
