"""Isolated URDF planning model. No serial imports and no motor commands."""
from pathlib import Path

import numpy as np
import pybullet as p
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from calibration.solve_handeye import validate_transform
from .profile import JOINTS, resolve_path


class PlanningModel:
    def __init__(self, profile):
        self.profile = profile
        self.client = p.connect(p.DIRECT)
        try:
            self.robot = p.loadURDF(str(resolve_path(profile, profile["urdf"])), useFixedBase=True,
                                    flags=p.URDF_USE_SELF_COLLISION, physicsClientId=self.client)
            self.info = [p.getJointInfo(self.robot, i, physicsClientId=self.client)
                         for i in range(p.getNumJoints(self.robot, physicsClientId=self.client))]
            self.joints = {i[1].decode(): i[0] for i in self.info}
            self.links = {i[12].decode(): i[0] for i in self.info}
            self.arm = [self.joints[j] for j in JOINTS]
            self.tip = self.links[profile["tcp_link"]]
            self.offset = validate_transform(profile["link_from_tcp"])
            self.limits = np.array([[self.info[i][8], self.info[i][9]] for i in self.arm])
            self.obstacles = []
            self.target = None
            self.attached = None
            self.contact_links = {self.links[n] for n in ("gripper_link", "moving_jaw_so101_v1_link")}
            self.parents = {i[0]: i[16] for i in self.info}
        except Exception:
            self.close()
            raise

    def set_state(self, q, gripper_rad=None):
        q = np.asarray(q, float)
        if q.shape != (5,) or not np.isfinite(q).all():
            raise ValueError("Need five finite URDF arm angles")
        if np.any(q < self.limits[:, 0]) or np.any(q > self.limits[:, 1]):
            raise ValueError("Joint target exceeds URDF limits")
        for joint, angle in zip(self.arm, q):
            p.resetJointState(self.robot, joint, float(angle), physicsClientId=self.client)
        if gripper_rad is not None:
            info = self.info[self.joints["gripper"]]
            if not np.isfinite(gripper_rad) or not info[8] <= gripper_rad <= info[9]:
                raise ValueError("Gripper calibration maps outside URDF limits")
            p.resetJointState(self.robot, self.joints["gripper"], float(gripper_rad), physicsClientId=self.client)

    def fk(self, q):
        self.set_state(q)
        s = p.getLinkState(self.robot, self.tip, computeForwardKinematics=True, physicsClientId=self.client)
        result = np.eye(4)
        result[:3, :3] = np.array(p.getMatrixFromQuaternion(s[5])).reshape(3, 3)
        result[:3, 3] = s[4]
        return result @ self.offset

    def solve(self, pose, seed, *, position_tolerance_m=.005, angle_tolerance_deg=15):
        target = validate_transform(pose)
        def residual(q):
            actual = self.fk(q)
            orientation = Rotation.from_matrix(target[:3, :3].T @ actual[:3, :3]).as_rotvec()
            return np.r_[(actual[:3, 3]-target[:3, 3])*20, orientation*.15]
        def jacobian(q):
            step = 1e-4  # Bullet link poses are float32; relative differences near zero are too small.
            columns = []
            for i in range(5):
                plus, minus = q.copy(), q.copy()
                plus[i] = min(q[i]+step, self.limits[i, 1])
                minus[i] = max(q[i]-step, self.limits[i, 0])
                columns.append((residual(plus)-residual(minus))/(plus[i]-minus[i]))
            return np.column_stack(columns)
        seeds = [seed, np.zeros(5), [0, -.5, .7, .8, 0], [0, .5, -.7, -.8, 0]]
        fits = [least_squares(residual, np.clip(s, self.limits[:, 0]+1e-6, self.limits[:, 1]-1e-6),
                              bounds=(self.limits[:, 0]+1e-7, self.limits[:, 1]-1e-7),
                              jac=jacobian, max_nfev=180) for s in seeds]
        best = min(fits, key=lambda f: np.linalg.norm(f.fun))
        actual = self.fk(best.x)
        distance = float(np.linalg.norm(actual[:3, 3]-target[:3, 3]))
        angle = float(np.rad2deg(Rotation.from_matrix(target[:3, :3].T @ actual[:3, :3]).magnitude()))
        return dict(reachable=distance <= position_tolerance_m and angle <= angle_tolerance_deg,
                    q_rad=best.x.tolist(), position_error_m=distance, orientation_error_deg=angle)

    def _box(self, center, half):
        shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=np.maximum(half, .001).tolist(),
                                        physicsClientId=self.client)
        return p.createMultiBody(0, shape, basePosition=np.asarray(center).tolist(), physicsClientId=self.client)

    def configure_scene(self, *, object_points=None, object_bounds=None, obstacle_points=None):
        """Use measured support/tray plus conservative visible occupancy voxels."""
        table = p.createCollisionShape(p.GEOM_PLANE, planeNormal=[0, 0, 1], physicsClientId=self.client)
        self.table = p.createMultiBody(0, table, basePosition=[0, 0, self.profile["table_z_m"]],
                                       physicsClientId=self.client)
        self.obstacles.append((self.table, "table"))
        tray = self.profile["tray"]
        x, y = tray["center_xy"]; sx, sy = np.asarray(tray["inner_size_xy_m"])/2
        z, rim = tray["surface_z_m"], tray["rim_height_m"]
        self.obstacles.append((self._box([x, y, z-.005], [sx, sy, .005]), "tray_floor"))
        if rim > 0:
            for center, half in [([x-sx-.003, y, z+rim/2], [.003, sy+.006, rim/2]),
                                 ([x+sx+.003, y, z+rim/2], [.003, sy+.006, rim/2]),
                                 ([x, y-sy-.003, z+rim/2], [sx, .003, rim/2]),
                                 ([x, y+sy+.003, z+rim/2], [sx, .003, rim/2])]:
                self.obstacles.append((self._box(center, half), "tray_rim"))
        if object_points is not None and len(object_points):
            lower, upper = (np.asarray(object_bounds, float) if object_bounds is not None else
                            (np.min(object_points, axis=0), np.max(object_points, axis=0)))
            lower[2] = self.profile["table_z_m"]
            self.object_center = (lower+upper)/2
            self.object_half = np.maximum((upper-lower)/2, .002)
            self.target = self._box(self.object_center, self.object_half)
        if obstacle_points is not None and len(obstacle_points):
            points = np.asarray(obstacle_points)
            # Crop to the robot's local working volume; table is modeled separately.
            points = points[(points[:, 2] > self.profile["table_z_m"]+.008) &
                            (points[:, 2] < self.profile["table_z_m"]+.5) &
                            (np.linalg.norm(points[:, :2], axis=1) < .5)]
            # Remove pixels belonging to the current URDF robot silhouette bounds.
            keep = np.ones(len(points), bool)
            for link in range(-1, len(self.info)):
                lower, upper = np.array(p.getAABB(self.robot, link, physicsClientId=self.client))
                keep &= ~np.all((points >= lower-.008) & (points <= upper+.008), axis=1)
            voxels = np.unique(np.floor(points[keep]/.015).astype(int), axis=0)
            if len(voxels) > 2000:
                raise ValueError("Visible scene too complex for bounded voxel planner")
            for voxel in voxels:
                self.obstacles.append((self._box((voxel+.5)*.015, [.0075]*3), "observed_occupancy"))

    def _nearby_links(self, a, b):
        # Adjacent and grandparent links have designed overlaps in this URDF.
        def ancestors(link):
            result = {link}
            for _ in range(2):
                link = self.parents.get(link, -2)
                result.add(link)
            return result
        return a in ancestors(b) or b in ancestors(a)

    def collision(self, q, gripper_rad, *, held=False, tcp_from_object=None):
        self.set_state(q, gripper_rad)
        margin = self.profile["motion"]["collision_margin_m"]
        if held and self.target is not None:
            pose = self.fk(q) @ tcp_from_object
            p.resetBasePositionAndOrientation(self.target, pose[:3, 3],
                p.getQuaternionFromEuler(Rotation.from_matrix(pose[:3, :3]).as_euler("xyz")),
                physicsClientId=self.client)
        p.performCollisionDetection(physicsClientId=self.client)
        for contact in p.getClosestPoints(self.robot, self.robot, margin, physicsClientId=self.client):
            a, b = contact[3:5]
            if a != b and not self._nearby_links(a, b):
                return "self_collision"
        for body, name in self.obstacles:
            for contact in p.getClosestPoints(self.robot, body, margin, physicsClientId=self.client):
                if body == self.table and contact[3] in (-1, 0):
                    continue
                return name
            if held and self.target is not None:
                # Starting support contact is permitted; penetration is not.
                if p.getClosestPoints(self.target, body, -.001, physicsClientId=self.client):
                    return "held_object_" + name
        if self.target is not None:
            for contact in p.getClosestPoints(self.robot, self.target, margin, physicsClientId=self.client):
                if contact[3] not in self.contact_links:
                    return "nonfinger_target_collision"
        return None

    def check_path(self, start, end, gripper_rad, *, start_gripper_rad=None, held=False, tcp_from_object=None):
        # Bound every interpolated joint step to half a degree.
        start_gripper_rad = gripper_rad if start_gripper_rad is None else start_gripper_rad
        largest = max(np.max(np.abs(np.asarray(end)-start)), abs(gripper_rad-start_gripper_rad))
        steps = max(2, int(np.ceil(largest/np.deg2rad(.5)))+1)
        for fraction in np.linspace(0, 1, steps):
            q = np.asarray(start)+(np.asarray(end)-start)*fraction
            finger = start_gripper_rad+(gripper_rad-start_gripper_rad)*fraction
            collision = self.collision(q, finger, held=held, tcp_from_object=tcp_from_object)
            if collision:
                return dict(clear=False, reason=collision, fraction=float(fraction))
        return dict(clear=True, samples=steps)

    def close(self):
        if p.isConnected(self.client):
            p.disconnect(self.client)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
