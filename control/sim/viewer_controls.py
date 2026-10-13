"""Explicit orbit/pan/zoom for the presentation camera; fixed sensor stays untouched."""
from dataclasses import dataclass, field
from datetime import datetime
import math
from pathlib import Path
import time

import numpy as np
import pybullet as p


HELP = '''Camera controls (click the simulation window first):
  Left drag: orbit             Right/middle drag: pan
  Arrows: orbit                W/A/S/D: pan     Q/E: down/up
  + / -: zoom in/out           Mouse wheel: zoom (when forwarded)
  1 or R: overview  2: top  3: front  4: side  5: fixed-camera pose
  F: focus cube    G: focus model target    P: save HD screenshot
  H: print help    Esc: exit
'''


@dataclass
class OrbitCamera:
    yaw: float = 135.
    pitch: float = -25.
    distance: float = 1.9
    target: np.ndarray = field(default_factory=lambda: np.array([0.15, -0.10, 0.68]))
    _drag: int | None = None
    _mouse: tuple | None = None

    def clamp(self):
        self.yaw = (self.yaw + 180) % 360 - 180
        self.pitch = float(np.clip(self.pitch, -89, 89))
        self.distance = float(np.clip(self.distance, 0.08, 5.0))
        self.target = np.clip(np.asarray(self.target, dtype=float), [-3, -3, -0.2], [3, 3, 3])

    def zoom(self, factor):
        self.distance *= factor
        self.clamp()

    def pan(self, dx, dy):
        yaw, pitch = np.deg2rad([self.yaw, self.pitch])
        right = np.array([np.cos(yaw), np.sin(yaw), 0.])
        up = np.array([np.sin(yaw)*np.sin(pitch), -np.cos(yaw)*np.sin(pitch), np.cos(pitch)])
        self.target += self.distance * 0.0015 * (-dx * right + dy * up)
        self.clamp()

    def mouse_event(self, event):
        kind, x, y, button, state = event
        if kind == 2:
            if button in (3, 4) and state & (p.KEY_WAS_TRIGGERED | p.KEY_IS_DOWN):
                self.zoom(0.9 if button == 3 else 1/0.9)
            elif button in (0, 1, 2):
                if state & p.KEY_WAS_RELEASED:
                    self._drag = None
                elif state & (p.KEY_WAS_TRIGGERED | p.KEY_IS_DOWN):
                    self._drag = button
            self._mouse = (x, y)
        elif kind == 1:
            if self._mouse is not None and self._drag is not None:
                dx, dy = x-self._mouse[0], y-self._mouse[1]
                if self._drag == 0:
                    self.yaw -= dx * 0.35
                    self.pitch += dy * 0.25
                    self.clamp()
                else:
                    self.pan(dx, dy)
            self._mouse = (x, y)

    def preset(self, name, cube=None, predicted=None, sensor=None):
        if name in ('1', 'r'):
            self.yaw, self.pitch, self.distance = 135., -25., 1.9
            self.target = np.array([0.15, -0.10, 0.68])
        elif name in ('2', '3', '4'):
            self.target = np.array([0.10, 0, 0.72])
            self.yaw, self.pitch, self.distance = {'2': (0., -89., 1.35), '3': (0., -15., 1.3), '4': (90., -15., 1.3)}[name]
        elif name == '5' and sensor is not None:
            delta = np.asarray(sensor.eye)-np.asarray(sensor.target)
            self.distance = float(np.linalg.norm(delta))
            self.yaw = math.degrees(math.atan2(delta[0], -delta[1]))
            self.pitch = -math.degrees(math.atan2(delta[2], np.linalg.norm(delta[:2])))
            self.target = np.array(sensor.target, dtype=float)
        elif name in ('f', 'g'):
            point = cube if name == 'f' else predicted
            if point is not None:
                self.target = np.array(point, dtype=float)
                self.distance = 0.40
        self.clamp()

    def keys(self, keys, dt, **focus):
        active = lambda key: bool(keys.get(key, 0) & (p.KEY_IS_DOWN | p.KEY_WAS_TRIGGERED))
        angle = 65 * min(dt, 0.1)
        self.yaw += angle * (active(p.B3G_RIGHT_ARROW)-active(p.B3G_LEFT_ARROW))
        self.pitch += angle * (active(p.B3G_UP_ARROW)-active(p.B3G_DOWN_ARROW))
        yaw = np.deg2rad(self.yaw)
        right, forward = np.array([np.cos(yaw), np.sin(yaw), 0]), np.array([-np.sin(yaw), np.cos(yaw), 0])
        speed = self.distance * min(dt, 0.1) * 0.6
        self.target += speed * ((active(ord('d'))-active(ord('a'))) * right +
                                (active(ord('w'))-active(ord('s'))) * forward +
                                np.array([0, 0, active(ord('e'))-active(ord('q'))]))
        self.zoom(math.exp(1.5 * min(dt, 0.1) * (active(ord('-'))-active(ord('='))-active(ord('+')))))
        for name in '12345rfg':
            if keys.get(ord(name), 0) & p.KEY_WAS_TRIGGERED:
                self.preset(name, **focus)
        return {
            'exit': active(27),
            'screenshot': bool(keys.get(ord('p'), 0) & p.KEY_WAS_TRIGGERED),
            'help': bool(keys.get(ord('h'), 0) & p.KEY_WAS_TRIGGERED),
        }

    def apply(self, client):
        p.resetDebugVisualizerCamera(self.distance, self.yaw, self.pitch, self.target, physicsClientId=client)

    def view_matrix(self):
        return p.computeViewMatrixFromYawPitchRoll(self.target, self.distance, self.yaw, self.pitch, 0, 2)


class ViewerControls:
    def __init__(self, client, cube, predicted, sensor):
        self.client = client
        self.focus = dict(cube=cube, predicted=predicted, sensor=sensor)
        self.camera = OrbitCamera()
        p.configureDebugVisualizer(p.COV_ENABLE_MOUSE_PICKING, 0, physicsClientId=client)
        p.configureDebugVisualizer(p.COV_ENABLE_KEYBOARD_SHORTCUTS, 0, physicsClientId=client)
        # Keep the viewport clear of Bullet's default panels and buffer previews.
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=client)
        self.camera.apply(client)

    def update(self, dt):
        # Keep our state authoritative. Bullet applies camera resets on its GUI
        # thread; reading it back each frame can overwrite a fresh input with
        # stale camera state before that thread has drawn the change.
        for event in p.getMouseEvents(physicsClientId=self.client):
            self.camera.mouse_event(event)
        action = self.camera.keys(p.getKeyboardEvents(physicsClientId=self.client), dt, **self.focus)
        self.camera.apply(self.client)
        return action


def run_interactive(scene, controls, output, high=True, frames=None):
    """Run a 60 Hz viewer / 240 Hz physics loop until Escape or window close."""
    from .presentation import save_view
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    help_text = HELP if controls.focus['predicted'] is not None else HELP.replace('    G: focus model target', '')
    print(help_text, flush=True)
    count, previous = 0, time.monotonic()
    try:
        while p.isConnected(scene.client):
            now = time.monotonic()
            action = controls.update(now-previous)
            previous = now
            if action['exit']:
                break
            if action['help']:
                print(help_text, flush=True)
            if action['screenshot']:
                path = output / datetime.now().strftime('view-%H%M%S-%f.png')
                save_view(scene, controls.camera, path, high=high)
                print(f'Screenshot: {path.resolve()}', flush=True)
            scene.step(4)
            count += 1
            if frames is not None and count >= frames:
                break
            time.sleep(max(0, 1/60-(time.monotonic()-now)))
    except KeyboardInterrupt:
        pass
    except p.error:
        if p.isConnected(scene.client):
            raise
