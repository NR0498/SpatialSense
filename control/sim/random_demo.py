"""Live, recorded mixed-object RGB-D pick/place demo with refined jaw collisions and release control.

Run from the project root: .venv-linux/bin/python -m control.sim.random_demo
New scenes are demonstrations, not additions to the frozen 28-trial benchmark.
"""
import argparse
from dataclasses import asdict
from datetime import datetime
import hashlib
import html
import json
import os
from pathlib import Path
import queue
import secrets
import shutil
import subprocess
import threading
import time
from unittest.mock import patch

# Set these before NumPy/PyTorch initialization; respect explicit user overrides.
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault('HF_HOME', str(ROOT / '.cache/huggingface'))
os.environ.setdefault('SPATIALSENSE_OFFLINE', '1')

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pybullet as p

from .scene import Camera, TabletopScene, depth_buffer_to_meters
from .pick_lift import Arm, HOME, OPEN
from .grasp_control import DiagnosticArm, POLICY, execute
from .gripper_scene import GripperScene
from .geometry_pick import CATALOG
from .materials import apply_materials, render_material_rgbd
from .selection_sweep import COLORS
from .calibrate_handeye import base_root_world
from .predict_scene import predicted_target_world
from .evaluate_rgbd import error_metrics
from perception.localize import locate_object
from perception.segment import segment_object
from perception.geometry_center import estimate_geometry_center
from perception.box_sanity import BoxSanityConfig

RUNS = ROOT / 'control/sim/runs'
FRAME_SIZE = (1280, 1100)
PINK, CYAN = '#ff55d7', '#44e4ff'


def random_scene(rng, previous_kind=None):
    """Sample the held-out XY patch, plus an independent 4–10 cm drop target.

    Default invocations exclude the preceding demo's kind. Explicit seeded runs
    ignore persistent state so the full scenario can be reproduced.
    """
    previous_shape = next((entry[1] for entry in CATALOG if entry[0] == previous_kind), None)
    choices = [entry for entry in CATALOG if entry[1] != previous_shape]
    kind, shape, size = choices[int(rng.integers(len(choices)))]
    xy = rng.uniform([-.07, -.08], [.065, .08])
    for _ in range(1000):
        drop = rng.uniform([-.07, -.08], [.065, .08])
        if .04 <= np.linalg.norm(drop - xy) <= .10:
            break
    else:
        raise RuntimeError('Could not sample a separated drop position')
    color = str(rng.choice(list(COLORS)))
    return dict(kind=kind, shape=shape, size_m=size, color=color,
                xy=xy.tolist(), drop_xy=drop.tolist(), query=f'a {color} {shape}.')


def project(camera, point):
    xyz = camera.world_to_camera(point)
    if xyz[2] <= camera.near:
        return None
    k = camera.intrinsics()
    return (k['fx'] * xyz[0] / xyz[2] + k['cx'],
            k['fy'] * xyz[1] / xyz[2] + k['cy'])


def font(size):
    try:
        return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', size)
    except OSError:
        return ImageFont.load_default(size=size)


def render_view(scene, camera):
    """One warm light for animation; perception retains benchmark nine-light RGB."""
    capture = p.getCameraImage(
        camera.width, camera.height, p.computeViewMatrix(camera.eye, camera.target, camera.up),
        camera.projection_matrix(), lightDirection=[1.5, -1.5, 3],
        lightColor=[1, .97, .92], lightAmbientCoeff=.55, lightDiffuseCoeff=.55,
        lightSpecularCoeff=.03, shadow=1, renderer=scene.renderer,
        physicsClientId=scene.client)
    rgb = np.asarray(capture[2], dtype=np.uint8).reshape(camera.height, camera.width, 4)[..., :3]
    depth = depth_buffer_to_meters(np.asarray(capture[3]).reshape(camera.height, camera.width),
                                   camera.near, camera.far)
    return rgb, depth


def depth_panel(depth, far, grid=True):
    """Fixed optical-Z color scale, with actual cell-center depths in meters."""
    valid = np.isfinite(depth) & (depth > 0) & (depth < far - .01)
    scaled = np.uint8(np.clip((np.nan_to_num(depth) - .6) / 1.2, 0, 1) * 255)
    rgb = cv2.cvtColor(cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    rgb[~valid] = [14, 22, 32]
    im = Image.fromarray(rgb)
    if grid:
        draw = ImageDraw.Draw(im)
        h, w = depth.shape
        for row in range(6):
            for col in range(8):
                x0, y0 = col * w // 8, row * h // 6
                x1, y1 = (col + 1) * w // 8, (row + 1) * h // 6
                u, v = (x0 + x1) // 2, (y0 + y1) // 2
                draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline='#526471')
                text = f'{depth[v, u]:.2f}' if valid[v, u] else '--'
                draw.rectangle((u - 21, v - 9, u + 22, v + 10), fill='#101925')
                draw.text((u - 18, v - 8), text, font=font(14), fill='white')
    return im


def acquisition_panel(rgb, mask=None, detection=None):
    """The real inference frame, enlarged around its box; never fake live SAM."""
    overlay = rgb.copy()
    if mask is not None:
        overlay[mask] = np.uint8(.45 * overlay[mask] + .55 * np.array([35, 240, 140]))
    im = Image.fromarray(overlay)
    draw = ImageDraw.Draw(im)
    if detection and detection.get('box_xyxy') is not None:
        box = detection['box_xyxy']
        draw.rectangle(box, outline='#ffd766', width=2)
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        w = max(160, box[2] - box[0] + 100)
        h = w * .75
        im = im.crop((int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)))
    return im.resize((640, 480), Image.Resampling.LANCZOS)


class DemoStopped(Exception):
    pass


class Dashboard:
    def __init__(self, scene, spec, output, fps, emit, stop, live, grid):
        self.scene, self.spec, self.output = scene, spec, output
        self.fps, self.emit, self.stop, self.live, self.grid = fps, emit, stop, live, grid
        self.pick = None
        self.drop = np.r_[spec['drop_xy'], scene.table_height + spec['size_m'] / 2]
        self.initial_rgb, self.initial_depth = render_material_rgbd(scene)
        self.acquisition = acquisition_panel(self.initial_rgb)
        self.detection = None
        self.count = 0
        self.last_time = time.monotonic()
        self.overview = Camera(eye=(.32, -.43, 1.12), target=(-.10, 0, .87), fov=48)
        self.phase_frames = {}
        self.log = (output / 'ffmpeg.log').open('wb')
        self.encoder = subprocess.Popen([
            'ffmpeg', '-v', 'error', '-n', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
            '-s', f'{FRAME_SIZE[0]}x{FRAME_SIZE[1]}', '-r', str(fps), '-i', '-',
            '-an', '-c:v', 'libx264', '-crf', '18', '-preset', 'fast', '-threads', '2',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(output / 'demo.mp4')
        ], stdin=subprocess.PIPE, stderr=self.log)

    def targets(self, image, camera):
        draw = ImageDraw.Draw(image)
        # These are display overlays only: no bodies, collisions or RGB inference contamination.
        ring = [project(camera, [self.drop[0] + .025 * np.cos(t),
                                 self.drop[1] + .025 * np.sin(t), self.scene.table_height + .001])
                for t in np.linspace(0, 2 * np.pi, 41)]
        if all(point is not None for point in ring):
            draw.line(ring, fill=CYAN, width=3)
        for point, color, label in ((self.pick, PINK, 'PICK'), (self.drop, CYAN, 'DROP')):
            uv = project(camera, point) if point is not None else None
            if uv is not None:
                u, v = uv
                draw.line((u - 7, v, u + 7, v), fill=color, width=2)
                draw.line((u, v - 7, u, v + 7), fill=color, width=2)
                draw.text((u + 9, v - 17), label, font=font(15), fill=color, stroke_width=1, stroke_fill='black')

    def frame(self, phase, detail=''):
        if self.stop.is_set():
            raise DemoStopped()
        rgb, depth = render_view(self.scene, self.scene.camera)
        camera_im = Image.fromarray(rgb)
        self.targets(camera_im, self.scene.camera)
        overview = Image.fromarray(render_view(self.scene, self.overview)[0])
        self.targets(overview, self.overview)
        im = Image.new('RGB', FRAME_SIZE, '#101925')
        im.paste(camera_im, (0, 70))
        im.paste(overview, (640, 70))
        im.paste(depth_panel(depth, self.scene.camera.far, self.grid), (0, 590))
        im.paste(self.acquisition, (640, 590))
        draw = ImageDraw.Draw(im)
        s = self.spec
        draw.text((16, 6), f"SO-101 | {s['color']} {s['kind']} | {phase.upper()}", font=font(23), fill='white')
        draw.text((16, 38), f"Pick XY {s['xy'][0]*100:+.1f}, {s['xy'][1]*100:+.1f} cm   "
                  f"Drop XY {s['drop_xy'][0]*100:+.1f}, {s['drop_xy'][1]*100:+.1f} cm   Query: {s['query']}",
                  font=font(17), fill='#cfdeea')
        for xy, label in [((12, 75), 'LIVE FIXED CAMERA'), ((652, 75), 'LIVE ARM OVERVIEW'),
                          ((12, 558), 'LIVE DEPTH | optical Z, meters | scale 0.60 to 1.80 m'),
                          ((652, 558), 'ACQUISITION DINO BOX + SAM MASK | frozen, not tracking')]:
            draw.text(xy, label, font=font(16), fill='white', stroke_width=1, stroke_fill='black')
        confidence = self.detection.get('confidence') if self.detection else None
        status = f'DINO confidence {confidence:.3f} | box/text thresholds 0.35 / 0.25' if confidence is not None else 'Waiting for DINO + SAM inference (first load can take time)'
        draw.text((14, 1076), detail or status, font=font(17), fill='#82efbd')
        self.encoder.stdin.write(im.tobytes())
        self.count += 1
        if phase not in self.phase_frames:
            self.phase_frames[phase] = self.count - 1
            im.save(self.output / (phase.replace(' ', '-') + '.jpg'))
        self.emit(('frame', im))
        if self.live:
            self.stop.wait(max(0, 1 / self.fps - (time.monotonic() - self.last_time)))
        self.last_time = time.monotonic()

    def hold_frame(self, phase, seconds=1.5, detail=''):
        for _ in range(round(seconds * self.fps)):
            self.frame(phase, detail)

    def close(self):
        try:
            self.encoder.stdin.close()
            code = self.encoder.wait(timeout=60)
            if code:
                raise RuntimeError(f'FFmpeg failed; inspect {self.output / "ffmpeg.log"}')
        finally:
            self.log.close()
        (self.output / 'video.json').write_text(json.dumps(dict(
            fps=self.fps, frames=self.count, duration_seconds=self.count / self.fps,
            size=FRAME_SIZE, phase_first_frames=self.phase_frames,
            timing='Motion sampled in simulation time; inference/planning waits abbreviated in MP4.',
            segmentation='Frozen actual acquisition SAM mask; no continuous tracking.',
            rendering='Nine-light acquisition; single central warm light during animation.'), indent=2) + '\n')


class VideoArm(DiagnosticArm):
    """Observe existing motor samples without modifying motor commands or physics."""
    def __init__(self, scene, dashboard):
        super().__init__(scene)
        self.dashboard = dashboard
        self.phase_count = {}

    def sample(self, body, phase):
        super().sample(body, phase)
        count = self.phase_count.get(phase, 0)
        hz = 240 if phase in ('hold', 'settle') else 20
        stride = hz // self.dashboard.fps
        if count % stride == 0:
            self.dashboard.frame(phase)
        self.phase_count[phase] = count + 1


def run_episode(spec, output, emit, stop, live=True, fps=10, grid=True):
    output.mkdir(parents=True, exist_ok=False)
    calpath = RUNS / 'handeye-02/result.json'
    calibration = json.loads(calpath.read_text())
    camera = Camera()
    # Require the camera mount used to solve hand-eye (resolution may differ).
    calibrated_camera = Camera(**json.loads((RUNS / 'handeye-02/samples.json').read_text())['camera'])
    if not np.allclose(camera.world_to_camera_matrix(), calibrated_camera.world_to_camera_matrix(), atol=1e-7):
        raise ValueError('Demo camera mount differs from solved hand-eye calibration')
    result = dict(spec=spec, success=False, category=None, stage='initial', plans={}, lift=None, placement=None)
    with GripperScene(camera) as scene, TabletopScene(camera) as ghost:
        arm, planner = Arm(scene), Arm(ghost)
        arm.move(HOME, OPEN)
        body = scene.spawn_object(spec['shape'], spec['xy'], COLORS[spec['color']], spec['size_m'])
        p.changeDynamics(body, -1, lateralFriction=1., spinningFriction=.001,
                         rollingFriction=.001, restitution=0, physicsClientId=scene.client)
        scene.step()
        apply_materials(scene, body)
        initial = np.array(p.getBasePositionAndOrientation(body, physicsClientId=scene.client)[0])
        dashboard = Dashboard(scene, spec, output, fps, emit, stop, live, grid)
        arm = VideoArm(scene, dashboard)

        def finish(category, stage, reason):
            result.update(success=category == 'success', category=category, stage=stage, reason=reason)
            result['final_center_world_m'] = list(p.getBasePositionAndOrientation(body, physicsClientId=scene.client)[0])
            dashboard.hold_frame('success' if result['success'] else 'failed - ' + stage, 2, reason)
            return result

        try:
            rgb, depth = dashboard.initial_rgb, dashboard.initial_depth
            Image.fromarray(rgb).save(output / 'rgb.png')
            np.save(output / 'depth_m.npy', depth)
            result['true_initial_center_world_m'] = initial.tolist()
            dashboard.frame('detecting')
            emit(('status', 'Running cached Grounding DINO + SAM on RGB-D; please wait…'))
            observed = {}

            def capture_mask(image, box):
                answer = segment_object(image, box)
                observed['mask'] = answer['mask']
                return answer

            with patch('perception.localize.segment_object', side_effect=capture_mask):
                located = locate_object(rgb, spec['query'], intrinsics=camera.intrinsics(),
                                        external_depth_map=depth, target_mode='grasp-center',
                                        box_sanity=BoxSanityConfig(expected_size_m=spec['size_m']))
            result['localize'] = located
            dashboard.detection = located
            dashboard.acquisition = acquisition_panel(rgb, observed.get('mask'), located)
            if located['status'] != 'ok':
                return finish('perception', 'localize', located.get('reason', located['status']))
            mask = observed['mask']
            np.save(output / 'mask.npy', mask)
            transform = np.array(calibration['base_from_camera'])
            fit = estimate_geometry_center(depth, mask, camera.intrinsics(), shape=spec['shape'],
                                           size_m=spec['size_m'], axes_camera=transform[:3, :3].T)
            result['geometry'] = fit
            if fit['status'] != 'ok':
                return finish('perception', 'geometry_fit', fit['reason'])
            _, center = predicted_target_world(fit['position_camera_m'], transform, base_root_world(scene))
            result['geometry_errors'] = error_metrics(camera, fit['position_camera_m'], center, initial)
            result['estimated_center_world_m'] = center.tolist()
            dashboard.pick = center
            destination = dashboard.drop
            dashboard.hold_frame('localized', 1.5, 'Pink: calibrated fitted center | cyan ring: requested drop | green: real SAM mask')

            def notify(phase):
                emit(('status', phase.upper()))
                if phase.startswith('planning '):
                    dashboard.frame(phase)

            executed = execute(arm, planner, body, spec, center, destination, initial[2], notify=notify)
            checks = executed.pop('settle_checks')
            if checks:
                (output / 'settle_checks.json').write_text(json.dumps(checks) + '\n')
            result.update(executed)
            return finish(executed['category'], executed['stage'], executed['reason'])
        except DemoStopped:
            if result['category'] is None:
                result.update(success=False, category='cancelled', stage='user_stop', reason='Stopped by user; partial video retained')
            else:
                result['display_stopped'] = True
            return result
        except Exception as exc:
            result.update(category='runtime-error', stage='exception', reason=str(exc))
            raise
        finally:
            (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
            (output / 'trajectory.json').write_text(json.dumps(arm.trace) + '\n')
            dashboard.close()


def desktop(worker, events, stop):
    # Tk must stay on the main thread while models, simulation and encoding run elsewhere.
    import tkinter as tk
    from PIL import ImageTk
    root = tk.Tk()
    root.title('SO-101 random RGB-D pick and place')
    screen_scale = min(1., (root.winfo_screenwidth() - 60) / FRAME_SIZE[0],
                       (root.winfo_screenheight() - 150) / FRAME_SIZE[1])
    label = tk.Label(root, bg='#101925')
    label.pack()
    status = tk.StringVar(value='Preparing a new random scene…')
    tk.Label(root, textvariable=status, anchor='w', padx=10).pack(fill='x')

    def close():
        stop.set()
        status.set('Stopping; saving partial video…')
        if not worker.is_alive():
            root.destroy()
        else:
            root.after(100, close)

    tk.Button(root, text='Stop / close (Esc)', command=close).pack()
    root.protocol('WM_DELETE_WINDOW', close)
    root.bind('<Escape>', lambda _: close())

    def poll():
        latest = None
        while True:
            try:
                kind, value = events.get_nowait()
            except queue.Empty:
                break
            if kind == 'frame':
                latest = value
            else:
                status.set(value)
        if latest is not None:
            size = tuple(round(v * screen_scale) for v in FRAME_SIZE)
            photo = ImageTk.PhotoImage(latest.resize(size, Image.Resampling.LANCZOS))
            label.configure(image=photo)
            label.image = photo
        root.after(30, poll)

    worker.start()
    poll()
    root.mainloop()
    worker.join()


def write_gallery(output, results):
    cards = []
    for row in results:
        spec = row['spec']
        episode = f"E{row['episode']:02d}"
        label = html.escape(f"{episode}: {spec['color']} {spec['kind']} | {row['category']} / {row['stage']}")
        cards.append(f'<section><h2>{label}</h2><video controls preload="metadata" src="{episode}/demo.mp4"></video>'
                     f'<p>{html.escape(row.get("reason", ""))}</p><p>Pickup XY: {spec["xy"]} m; '
                     f'drop XY: {spec["drop_xy"]} m. <a href="{episode}/result.json">Raw result</a></p></section>')
    (output / 'index.html').write_text('''<!doctype html><meta charset="utf-8"><title>Random SO-101 RGB-D demo</title>
<style>body{background:#101925;color:#edf5fc;font:17px system-ui;max-width:1100px;margin:32px auto;padding:16px}
video{width:100%;max-height:80vh;background:black}a{color:#44e4ff}section{margin:32px 0}td,th{padding:8px;text-align:left}</style>
<h1>Random RGB-D pick and place</h1><p>Fresh demonstrations with compound jaw collisions and refined cube release. Failures are retained.
These new random drop positions differ from the benchmark's fixed +5 cm Y transfer.</p>
<p>Reference: frozen 28-trial benchmark: 23/28 sustained lifts; 16/28 full placements.</p>
<table><tr><th>Object</th><th>Benchmark placements</th></tr><tr><td>35 mm cube</td><td>2/7</td></tr>
<tr><td>35 mm sphere</td><td>7/7</td></tr><tr><td>35 mm cylinder</td><td>7/7</td></tr>
<tr><td>50 mm cube</td><td>0/7</td></tr></table>
<p>Video: live camera, arm overview, optical-Z depth grid and frozen real DINO/SAM acquisition.
Pink = estimated pickup center; cyan = requested drop. No continuous mask tracking is claimed.</p>
<p><a href="manifest.json">Seed, scenarios and provenance</a> · <a href="summary.json">Demo outcomes</a></p>
''' + '\n'.join(cards))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headless', action='store_true', help='Save MP4 without opening a window')
    parser.add_argument('--episodes', type=int, default=1, help='Number of fresh random scenes')
    parser.add_argument('--seed', type=int, help='Reproduce scenarios; default uses fresh entropy')
    parser.add_argument('--output', type=Path, help='New run directory; default creates a timestamped folder')
    parser.add_argument('--fps', type=int, choices=(5, 10, 20), default=10)
    parser.add_argument('--no-depth-grid', action='store_true')
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('--episodes must be positive')
    if args.seed is not None and args.seed < 0:
        parser.error('--seed must be nonnegative')
    if not shutil.which('ffmpeg'):
        parser.error('FFmpeg is missing. Please install FFmpeg yourself, then run again.')
    if not args.headless:
        try:
            import tkinter
        except ImportError:
            parser.error('Tkinter is missing. Please install your Python Tkinter package, or use --headless.')
        if os.name != 'nt' and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
            parser.error('No desktop display. Use --headless to save an MP4.')
    seed = args.seed if args.seed is not None else secrets.randbits(63)
    rng = np.random.default_rng(seed)
    state_path = RUNS / 'random-demo-latest.json'
    previous = None
    if args.seed is None and state_path.exists():
        previous = json.loads(state_path.read_text()).get('kind')
    specs = []
    for _ in range(args.episodes):
        spec = random_scene(rng, previous)
        specs.append(spec)
        previous = spec['kind']
    output = args.output or RUNS / ('random-demo-' + datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + secrets.token_hex(3))
    if output.exists():
        parser.error('Output already exists. Choose a new directory to preserve recordings.')
    benchmark = RUNS / 'geometry-heldout-28-01/manifest.json'
    calibration = RUNS / 'handeye-02/result.json'
    for required in (benchmark, calibration, RUNS / 'handeye-02/samples.json'):
        if not required.exists():
            parser.error(f'Required project evidence is missing: {required}')
    output.mkdir(parents=True)
    sources = ['control/sim/random_demo.py', 'control/sim/geometry_pick.py',
               'control/sim/pick_lift.py', 'perception/geometry_center.py', 'perception/localize.py',
               'control/sim/grasp_control.py', 'control/sim/gripper_scene.py',
               'control/sim/assets/gripper-collision/so101_compound_jaws.urdf',
               'control/sim/assets/gripper-collision/wrist_roll_follower_so101_v1.obj',
               'control/sim/assets/gripper-collision/moving_jaw_so101_v1.obj']
    manifest = dict(seed=seed, specs=specs, fps=args.fps, camera=asdict(Camera()),
                    grip_policy=asdict(POLICY), robot_collisions='compound jaw decomposition; official visuals/inertias/joints',
                    source_sha256={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in sources},
                    benchmark_reference=str(benchmark), benchmark_sha256=hashlib.sha256(benchmark.read_bytes()).hexdigest(),
                    calibration_sha256=hashlib.sha256(calibration.read_bytes()).hexdigest(),
                    scope='Fresh random demo with refined jaw/control policy, not an extension of the historical 28 held-out benchmark. No success filtering/retries.',
                    drop_policy='Independent XY in held-out patch, 4–10 cm from pickup; height from table and known size.',
                    priors='Known size, upright axis-aligned cubes/cylinders; ideal aligned depth; solved hand-eye.',
                    segmentation='Single acquisition DINO/SAM shown frozen; live camera and depth refresh during motion.')
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    state_path.write_text(json.dumps(dict(kind=previous, output=str(output), seed=seed), indent=2) + '\n')
    events, stop, failures = queue.Queue(maxsize=4), threading.Event(), []

    def emit(event):
        if args.headless:
            if event[0] != 'frame':
                print(event[1], flush=True)
            return
        while True:
            try:
                events.put_nowait(event)
                break
            except queue.Full:
                try:
                    events.get_nowait()
                except queue.Empty:
                    pass

    def work():
        results = []
        try:
            for i, spec in enumerate(specs, 1):
                if stop.is_set():
                    break
                print(f'Episode {i}/{len(specs)} | seed {seed} | {spec}', flush=True)
                result = run_episode(spec, output / f'E{i:02d}', emit, stop,
                                     live=not args.headless, fps=args.fps, grid=not args.no_depth_grid)
                results.append(dict(episode=i, **result))
                print(json.dumps(dict(episode=i, category=result['category'], stage=result['stage'],
                                      success=result['success'], reason=result.get('reason'))), flush=True)
            (output / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')
            write_gallery(output, results)
            emit(('status', f'Done. Videos and outcomes saved in {output}. Close this window to exit.'))
        except Exception as exc:
            failures.append(exc)
            (output / 'error.txt').write_text(str(exc) + '\n')
            emit(('status', f'ERROR: {exc} | see {output}'))
            print(f'Demo error: {exc}', flush=True)

    print(f'Output: {output}\nSeed: {seed}', flush=True)
    if args.headless:
        work()
    else:
        worker = threading.Thread(target=work, name='sim-demo')
        try:
            desktop(worker, events, stop)
        except Exception as exc:
            stop.set()
            if worker.is_alive():
                worker.join()
            parser.exit(1, f'Desktop could not open: {exc}. Use --headless to save an MP4.\n')
    if failures:
        parser.exit(1, f'{failures[0]}\n')


if __name__ == '__main__':
    main()
