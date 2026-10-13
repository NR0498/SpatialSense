import numpy as np
import pytest
from PIL import Image
from evaluate import evaluate_rows, summarize, box_iou


def test_error_denominators_include_failures():
    results = [{"status": "ok", "absolute_error_m": 0.1, "relative_error": 0.05},
               {"status": "ok", "absolute_error_m": 0.6, "relative_error": 0.3},
               {"status": "no_detection", "absolute_error_m": None, "relative_error": None}]
    metrics = summarize(results)
    assert metrics["median_absolute_error_m"] == pytest.approx(0.35)
    assert metrics["median_relative_error"] == pytest.approx(0.175)
    assert metrics["percent_within_10"] == pytest.approx(100 / 3)
    assert metrics["percent_within_10_valid_only"] == 50
    assert metrics["coverage_percent"] == pytest.approx(200 / 3)


def test_all_failed_has_null_medians():
    metrics = summarize([{"status": "empty_mask"}])
    assert metrics["median_absolute_error_m"] is None
    assert metrics["percent_within_10"] == 0


def test_evaluation_never_loads_reference_depth(tmp_path):
    Image.fromarray(np.zeros((10, 10, 3), dtype=np.uint8)).save(tmp_path / "rgb.png")
    row = dict(scene_id="test", object_category="cup", sensor_type="kv1", scene_type="normal",
               image_path="rgb.png", depth_path="deliberately-missing.npy",
               true_distance_m="2", fx="100", fy="100", cx="5", cy="5",
               x1="0", y1="0", x2="10", y2="10", pixel_origin="1")
    def locator(image, query, *, intrinsics):
        assert image.shape == (10, 10, 3)
        assert query == "cup"
        assert intrinsics["pixel_origin"] == 1
        return dict(status="ok", front_surface_distance_m=2.1, box_xyxy=[0, 0, 10, 10])
    results = evaluate_rows([row], tmp_path, locator=locator)
    assert results[0]["relative_error"] == pytest.approx(0.05)
    assert results[0]["box_iou"] == 1


def test_iou_diagnostic():
    assert box_iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3)
    assert box_iou(None, [0, 0, 10, 10]) is None


def test_exact_ten_percent_inclusive_despite_floating_point():
    value = abs(2.2 - 2.0) / 2.0
    metrics = summarize([{"status": "ok", "absolute_error_m": 0.2, "relative_error": value}])
    assert metrics["percent_within_10"] == 100
