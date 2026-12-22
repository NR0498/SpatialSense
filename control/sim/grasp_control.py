"""Contact-based manipulation policy and stage diagnostics (no object-pose feedback)."""
from dataclasses import asdict, dataclass
import numpy as np
import pybullet as p
from .pick_lift import Arm, OPEN, CLOSED, score_hold
from .geometry_pick import score_settle


@dataclass(frozen=True)
class GripPolicy:
    name: str = 'compound-controlled-release'
    cube_open: float = 1.3
    cube_grasp_z: float = -.005
    cube_held_face_x: float = .031
    cube_release_hover: float = .004
    clear_fixed_jaw: float = .004
    gradual_release: bool = True


POLICY = GripPolicy()


class DiagnosticArm(Arm):
    def sample(self, body, phase):
        super().sample(body, phase)
        tcp, rotation = self.tcp()
        row = self.trace[-1]
        row['object_from_tcp_local_m'] = (rotation.T @ (np.array(row['cube_world_m']) - tcp)).tolist()
        row['tcp_rotation'] = rotation.tolist()
        row['contacts'] = [dict(link=c[3], point_robot_m=c[5], point_object_m=c[6],
                                normal_on_object=c[7], normal_force_n=c[9])
                           for c in p.getContactPoints(self.robot, body, physicsClientId=self.client) if c[9] > .001]
        row['table_contact'] = any(c[2] == self.scene.table and c[9] > .001
                                   for c in p.getContactPoints(bodyA=body, physicsClientId=self.client))


def execute(arm, planner, body, spec, center, destination, initial_height, *, policy=POLICY, notify=None):
    """Execute one attempt. Truth is sampled for scoring/diagnostics only.

    Inputs are perceived center, user destination, catalog size and known table.
    No measured object position/contact point drives the commands. Jaw angle is
    available as a normal encoder reading for gradual release.
    """
    result = dict(success=False, category=None, stage=None, plans={}, lift=None,
                  placement=None, policy=asdict(policy), settle_checks=[])
    cube = spec['shape'] == 'cube'
    opening = policy.cube_open if cube else OPEN
    offset_z = policy.cube_grasp_z if cube else .010
    target = np.asarray(center) + [0, 0, offset_z]
    goal = np.asarray(destination) + [0, 0, .010]
    if cube:
        goal = np.asarray(destination).copy()
        goal[0] += policy.cube_held_face_x - spec['size_m'] / 2
        goal[2] = arm.scene.table_height + spec['size_m'] / 2 + policy.cube_release_hover
    result.update(grasp_tcp_world_m=target.tolist(), drop_tcp_world_m=goal.tolist(),
                  destination_center_world_m=np.asarray(destination).tolist())

    def event(phase):
        if notify:
            notify(phase)

    def finish(category, stage, reason):
        result.update(success=category == 'success', category=category, stage=stage, reason=reason)
        result['final_center_world_m'] = list(p.getBasePositionAndOrientation(body, physicsClientId=arm.client)[0])
        return result

    def plans(points):
        seed = arm.joints()
        for name, point in points.items():
            event('planning ' + name)
            plan = planner.solve(point, seed)
            result['plans'][name] = plan
            seed = np.array(plan['q'])
        return next((name for name in points if not result['plans'][name]['reachable']), None)

    if cube:
        # Widen only after acquisition; all comparison branches see identical RGB-D.
        arm.move(arm.joints(), opening, seconds=1, cube=body, phase='open_wide')
    points = dict(above=target + [0, 0, .05], descend=target, lift=target + [0, 0, .08])
    failed = plans(points)
    if failed:
        return finish('calibration/reach', failed + '_preflight', 'Pickup IK position >=5 mm or tilt >=20 deg')
    for phase in ('above', 'descend', 'grasp', 'lift'):
        event(phase)
        plan = result['plans']['descend' if phase == 'grasp' else phase]
        moved = arm.move(np.array(plan['q']), opening if phase in ('above', 'descend') else CLOSED,
                         seconds=1.5 if phase == 'grasp' else 2, cube=body, phase=phase)
        if phase in ('above', 'descend') and np.linalg.norm(np.array(moved['actual_tcp_m']) - points[phase]) > .012:
            return finish('calibration/reach', phase, 'Motor tracking >12 mm')
    for _ in range(240):
        arm.command(np.array(result['plans']['lift']['q']), CLOSED)
        p.stepSimulation(physicsClientId=arm.client)
        arm.sample(body, 'hold')
    pos = np.array(p.getBasePositionAndOrientation(body, physicsClientId=arm.client)[0])
    result['lift'] = score_hold([r for r in arm.trace if r['phase'] == 'hold'], initial_height,
                                float(np.linalg.norm(pos - arm.tcp()[0])))
    if not result['lift']['success']:
        return finish('grasp-mechanics', 'lift_hold', 'Failed sustained 5 cm lift/two-jaw contact')
    points = dict(transfer=goal + [0, 0, .08], lower=goal)
    if cube:
        points['clear_jaw'] = goal - [policy.clear_fixed_jaw, 0, 0]
        points['retreat'] = points['clear_jaw'] + [0, 0, .05]
    else:
        points['retreat'] = goal + [0, 0, .05]
    failed = plans(points)
    if failed:
        return finish('calibration/reach', failed + '_preflight', 'Placement IK position >=5 mm or tilt >=20 deg')
    for phase in ('transfer', 'lower'):
        event(phase)
        arm.move(np.array(result['plans'][phase]['q']), CLOSED, cube=body, phase=phase)
    event('release')
    q = np.array(result['plans']['lower']['q'])
    if cube and policy.gradual_release:
        start = p.getJointState(arm.robot, arm.grip, physicsClientId=arm.client)[0]
        for i in range(480):
            t = min(1., (i + 1) / 360)
            t = t * t * (3 - 2 * t)
            arm.command(q, start + (opening - start) * t)
            p.stepSimulation(physicsClientId=arm.client)
            if i % 12 == 0:
                arm.sample(body, 'release')
    else:
        arm.move(q, opening, cube=body, phase='release')
    if cube:
        event('clear_jaw')
        arm.move(np.array(result['plans']['clear_jaw']['q']), opening,
                 seconds=1, cube=body, phase='clear_jaw')
    event('retreat')
    arm.move(np.array(result['plans']['retreat']['q']), opening, cube=body, phase='retreat')
    checks = result['settle_checks']
    for _ in range(240):
        arm.command(np.array(result['plans']['retreat']['q']), opening)
        p.stepSimulation(physicsClientId=arm.client)
        arm.sample(body, 'settle')
        pos = p.getBasePositionAndOrientation(body, physicsClientId=arm.client)[0]
        velocity = p.getBaseVelocity(body, physicsClientId=arm.client)[0]
        contacts = p.getContactPoints(bodyA=body, physicsClientId=arm.client)
        checks.append(dict(xy_error_m=float(np.linalg.norm(np.array(pos[:2]) - destination[:2])),
                           height_error_m=abs(pos[2] - (arm.scene.table_height + spec['size_m'] / 2)),
                           speed_m_s=float(np.linalg.norm(velocity)),
                           table_contact=any(c[2] == arm.scene.table and c[9] > .001 for c in contacts),
                           robot_contact=any(c[2] == arm.robot and c[9] > .001 for c in contacts)))
    result['placement'] = score_settle(checks)
    ok = result['placement']['success']
    return finish('success' if ok else 'grasp-mechanics', 'placement_settle',
                  f"{'PLACED' if ok else 'PLACEMENT FAILED'}: max settled XY error {result['placement']['max_xy_error_m']*100:.2f} cm")
