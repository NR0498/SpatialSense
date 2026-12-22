"""Demo randomization, honest overlays and animation sampling contracts."""
from types import SimpleNamespace

import numpy as np
from PIL import Image

from control.sim.random_demo import (
    VideoArm, acquisition_panel, depth_panel, random_scene,
)


def test_random_scene_is_reproducible_separated_and_covers_catalog():
    first = [random_scene(np.random.default_rng(seed)) for seed in range(80)]
    assert first == [random_scene(np.random.default_rng(seed)) for seed in range(80)]
    assert {s['kind'] for s in first} == {'cube35', 'cube50', 'sphere35', 'cylinder35'}
    assert {s['color'] for s in first} == {'red', 'blue', 'green'}
    for spec in first:
        xy, drop = np.array(spec['xy']), np.array(spec['drop_xy'])
        assert np.all(xy >= [-.07, -.08]) and np.all(xy <= [.065, .08])
        assert np.all(drop >= [-.07, -.08]) and np.all(drop <= [.065, .08])
        assert .04 <= np.linalg.norm(drop - xy) <= .10
        assert spec['query'] == f"a {spec['color']} {spec['shape']}."
        assert random_scene(np.random.default_rng(1), spec['kind'])['shape'] != spec['shape']


def test_depth_panel_uses_fixed_metric_scale_and_invalid_pixels():
    depth = np.full((48, 64), 1., dtype=np.float32)
    depth[0, :4] = [np.nan, 0, 5., np.inf]
    saved = depth.copy()
    plain = np.array(depth_panel(depth, 5., grid=False))
    assert plain.shape == (48, 64, 3)
    assert np.all(plain[0, :4] == [14, 22, 32])
    assert not np.array_equal(plain[0, 4], [14, 22, 32])
    assert depth_panel(depth, 5., grid=True).size == (64, 48)
    np.testing.assert_equal(depth, saved)


def test_acquisition_overlay_preserves_real_input_and_mask_locality():
    rgb = np.full((480, 640, 3), 100, dtype=np.uint8)
    mask = np.zeros((480, 640), dtype=bool)
    mask[200:220, 300:320] = True
    panel = acquisition_panel(rgb, mask)
    array = np.array(panel)
    assert np.all(rgb == 100)
    assert np.all(array[0, 0] == 100)
    assert array[205, 305, 1] > 100
    box = dict(box_xyxy=[300, 200, 320, 220], confidence=.8)
    assert acquisition_panel(rgb, mask, box).size == (640, 480)


def test_video_samples_preserve_physics_trace_and_expected_fps(monkeypatch):
    # Existing controller samples at 20 Hz in moves and 240 Hz in scored holds.
    # Rendering must neither skip the scorer's samples nor add physics steps.
    from control.sim.grasp_control import DiagnosticArm
    calls, frames = [], []
    monkeypatch.setattr(DiagnosticArm, 'sample', lambda self, body, phase: calls.append((body, phase)))
    arm = object.__new__(VideoArm)
    arm.phase_count = {}
    arm.dashboard = SimpleNamespace(fps=10, frame=frames.append)
    for _ in range(20):
        arm.sample(7, 'lift')
    for _ in range(240):
        arm.sample(7, 'hold')
    assert len(calls) == 260
    assert frames.count('lift') == 10
    assert frames.count('hold') == 10
