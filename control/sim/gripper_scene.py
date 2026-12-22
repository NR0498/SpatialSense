"""Opt-in jaw collision fidelity; original scene and vendored URDF stay intact."""
from pathlib import Path
import pybullet as p
from .scene import TabletopScene

COLLISION_URDF = Path(__file__).parent / 'assets/gripper-collision/so101_compound_jaws.urdf'


class GripperScene(TabletopScene):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        try:
            if not COLLISION_URDF.exists():
                raise FileNotFoundError('Derived jaw assets missing; run python scripts/build_gripper_collision.py')
            p.removeBody(self.robot, physicsClientId=self.client)
            self.robot = p.loadURDF(str(COLLISION_URDF), (-.22, 0, self.table_height + .003),
                                    useFixedBase=True, flags=p.URDF_USE_INERTIA_FROM_FILE,
                                    physicsClientId=self.client)
            self.joints = {}
            for j in range(p.getNumJoints(self.robot, physicsClientId=self.client)):
                info = p.getJointInfo(self.robot, j, physicsClientId=self.client)
                if info[2] != p.JOINT_FIXED:
                    self.joints[info[1].decode()] = j
                    p.setJointMotorControl2(self.robot, j, p.POSITION_CONTROL,
                                            targetPosition=0, force=info[10], physicsClientId=self.client)
        except Exception:
            self.close()
            raise
