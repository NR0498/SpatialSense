"""Navigation regression tests independent of a desktop/X server."""
import numpy as np
import pybullet as p

from control.sim.scene import Camera, TabletopScene
from control.sim.viewer_controls import OrbitCamera, ViewerControls
from control.sim.presentation import decorate


def test_plain_mouse_drag_orbits_and_release_stops_motion():
    camera = OrbitCamera()
    initial = np.asarray(camera.view_matrix())
    camera.mouse_event((2, 100, 100, 0, p.KEY_WAS_TRIGGERED))
    camera.mouse_event((1, 160, 120, -1, 0))
    assert not np.allclose(camera.view_matrix(), initial)
    released = camera.view_matrix()
    camera.mouse_event((2, 160, 120, 0, p.KEY_WAS_RELEASED))
    camera.mouse_event((1, 300, 300, -1, 0))
    np.testing.assert_array_equal(camera.view_matrix(), released)


def test_pan_zoom_keyboard_and_pitch_bounds():
    camera = OrbitCamera()
    target = camera.target.copy()
    camera.mouse_event((2, 0, 0, 2, p.KEY_WAS_TRIGGERED))
    camera.mouse_event((1, 50, 40, -1, 0))
    assert not np.allclose(camera.target, target)
    yaw, pitch, distance = camera.yaw, camera.pitch, camera.distance
    action = camera.keys({p.B3G_RIGHT_ARROW: p.KEY_IS_DOWN, p.B3G_UP_ARROW: p.KEY_IS_DOWN,
                          ord('='): p.KEY_IS_DOWN, ord('p'): p.KEY_WAS_TRIGGERED}, 0.1)
    assert camera.yaw > yaw and camera.pitch > pitch and camera.distance < distance
    assert action['screenshot'] and not action['exit']
    camera.pitch = 1000
    camera.zoom(0.0001)
    assert camera.pitch == 89 and camera.distance == 0.08


def test_sensor_preset_matches_pose_without_changing_sensor_or_intrinsics():
    sensor = Camera()
    matrix, intrinsics = sensor.world_to_camera_matrix().copy(), sensor.intrinsics()
    camera = OrbitCamera()
    camera.preset('5', sensor=sensor)
    # Bullet debug camera view uses OpenGL axes, sensor uses optical axes.
    view = np.asarray(camera.view_matrix()).reshape(4, 4, order='F')
    np.testing.assert_allclose(np.diag([1., -1., -1., 1.]) @ view, matrix, atol=3e-7)
    camera.keys({ord('w'): p.KEY_IS_DOWN, ord('g'): p.KEY_WAS_TRIGGERED}, 0.1,
                predicted=[-0.1, 0.38, 0.47])
    np.testing.assert_array_equal(camera.target, [-0.1, 0.38, 0.47])
    np.testing.assert_array_equal(sensor.world_to_camera_matrix(), matrix)
    assert sensor.intrinsics() == intrinsics


def test_presentation_fixtures_add_no_collision_geometry():
    with TabletopScene(Camera(width=160, height=120)) as scene:
        cube = scene.spawn_cube()
        scene.step()
        rgb, depth = scene.render_rgbd()
        pose = p.getBasePositionAndOrientation(cube, physicsClientId=scene.client)
        bodies = p.getNumBodies(physicsClientId=scene.client)
        decorate(scene, cube, [-0.1, 0.38, 0.47])
        for index in range(bodies, p.getNumBodies(physicsClientId=scene.client)):
            body = p.getBodyUniqueId(index, physicsClientId=scene.client)
            assert not p.getCollisionShapeData(body, -1, physicsClientId=scene.client)
        assert p.getBasePositionAndOrientation(cube, physicsClientId=scene.client) == pose
        assert rgb.shape == (120, 160, 3) and depth.shape == (120, 160)


def test_camera_change_persists_across_gui_updates(monkeypatch):
    # A GUI-thread reset can lag one frame. Subsequent updates must retain the
    # new controller state rather than restoring stale viewport read-back data.
    with TabletopScene() as scene:
        controls = ViewerControls(scene.client, [0.15, 0, 0.77], None, scene.camera)
        events = iter([[(2, 0, 0, 0, p.KEY_WAS_TRIGGERED), (1, 80, 40, -1, 0)], []])
        monkeypatch.setattr(p, 'getMouseEvents', lambda **kw: next(events))
        monkeypatch.setattr(p, 'getKeyboardEvents', lambda **kw: {})
        initial = controls.camera.view_matrix()
        controls.update(1/60)
        moved = controls.camera.view_matrix()
        assert not np.allclose(moved, initial)
        controls.update(1/60)
        np.testing.assert_array_equal(controls.camera.view_matrix(), moved)
