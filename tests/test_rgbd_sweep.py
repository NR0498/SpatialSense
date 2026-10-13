"""Axis conventions and failure accounting for the RGB-D-only sweep."""
import numpy as np
import pytest
from control.sim.evaluate_rgbd import cases, error_metrics, summarize


class Camera:
    def world_to_camera(self, point):
        x, y, z = point
        return np.array([y, -z, x])

    def camera_to_world(self, point):
        x, y, z = point
        return np.array([z, x, -y])


def test_signed_axes_are_not_conflated():
    # Exact prediction world=[1.03,2.01,3.02]; calibration adds [.01,-.02,.03].
    r = error_metrics(Camera(), [2.01,-3.02,1.03], [1.04,1.99,3.05], np.array([1,2,3]))
    assert [r[f'world_d{a}_cm'] for a in 'xyz'] == pytest.approx([4,-1,5])
    assert [r[f'camera_d{a}_cm'] for a in 'xyz'] == pytest.approx([1,-2,3])
    assert r['horizontal_error_cm'] == pytest.approx(np.sqrt(17))
    for a in 'xyz':
        assert r[f'world_d{a}_cm'] == pytest.approx(r[f'exact_d{a}_cm']+r[f'calibration_d{a}_cm'])


def test_failures_not_treated_as_zero_error():
    s = summarize([{'status':'no_detection'}, {'status':'ok','world_dx_cm':-2},
                   {'status':'ok','world_dx_cm':4}])
    assert (s['attempted'],s['successful'],s['failed']) == (3,2,1)
    assert s['metrics_cm']['world_dx_cm']['mean'] == 1
    assert s['metrics_cm']['world_dx_cm']['mean_absolute'] == 3
    assert summarize([{'status':'no_detection'}])['metrics_cm'] == {}


def test_fixed_sweep_coverage():
    c = cases()
    assert len(c) == len({r['id'] for r in c}) == 18
    assert len({(r['x'],r['y']) for r in c}) == 6
    assert {r['support_height_m'] for r in c} == {0,.08,.16}
