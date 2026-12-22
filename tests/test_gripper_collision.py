"""Collision fidelity must preserve the official robot's visible/kinematic model."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pybullet as p

from control.sim.gripper_scene import GripperScene, COLLISION_URDF
from control.sim.scene import TabletopScene
from control.sim.pick_lift import Arm, HOME, OPEN
from scripts.build_gripper_collision import PARTS


def test_derived_urdf_changes_only_two_collision_meshes_and_is_portable():
    source = COLLISION_URDF.parents[2] / 'so101_urdf/so101_new_calib.urdf'
    original, derived = ET.parse(source), ET.parse(COLLISION_URDF)
    old_meshes, new_meshes = original.findall('.//mesh'), derived.findall('.//mesh')
    assert len(old_meshes) == len(new_meshes)
    changes = 0
    for old, new in zip(old_meshes, new_meshes):
        before, after = Path(old.get('filename')), Path(new.get('filename'))
        assert not after.is_absolute()
        assert (COLLISION_URDF.parent / after).exists()
        assert before.stem == after.stem
        if before.suffix != after.suffix:
            changes += 1
            assert before.stem in PARTS and after.suffix == '.obj'
        old.set('filename', before.stem)
        new.set('filename', after.stem)
    assert changes == 2
    assert ET.tostring(original.getroot()) == ET.tostring(derived.getroot())


def test_compound_collision_assets_match_recorded_official_sources():
    root = COLLISION_URDF.parent
    provenance = json.loads((root / 'provenance.json').read_text())
    vendor = COLLISION_URDF.parents[2] / 'so101_urdf'
    for part in PARTS:
        assert hashlib.sha256((vendor / 'assets' / (part + '.stl')).read_bytes()).hexdigest() == provenance['sources'][part]['sha256']
        obj = root / (part + '.obj')
        assert hashlib.sha256(obj.read_bytes()).hexdigest() == provenance['outputs'][part]['sha256']
        assert sum(line.startswith('o ') for line in obj.read_text().splitlines()) == provenance['outputs'][part]['hulls'] > 1


def test_compound_robot_preserves_camera_acquisition_and_joint_limits():
    with TabletopScene() as legacy, GripperScene() as improved:
        arms = [Arm(scene) for scene in (legacy, improved)]
        for arm in arms:
            arm.move(HOME, OPEN)
        np.testing.assert_array_equal(arms[0].limits, arms[1].limits)
        for j in range(p.getNumJoints(legacy.robot, physicsClientId=legacy.client)):
            old = p.getDynamicsInfo(legacy.robot, j, physicsClientId=legacy.client)
            new = p.getDynamicsInfo(improved.robot, j, physicsClientId=improved.client)
            np.testing.assert_array_equal(old[0], new[0])
            for old_value, new_value in zip(old[2:5], new[2:5]):
                np.testing.assert_array_equal(old_value, new_value)
        old_rgb, old_depth = legacy.render_rgbd()
        rgb, depth = improved.render_rgbd()
        np.testing.assert_array_equal(rgb, old_rgb)
        np.testing.assert_array_equal(depth, old_depth)
