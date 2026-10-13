"""Correctness tests use deterministic fixtures; no downloads or GPU required."""
import numpy as np
import pytest
from perception.geometry import (
    InsufficientDepthError, backproject, box_mask, depth_statistics,
    validate_image, validate_intrinsics,
)
from perception import localize

K = {"fx": 100.0, "fy": 200.0, "cx": 5.0, "cy": 5.0}
IMAGE = np.zeros((12, 12, 3), dtype=np.uint8)


def test_analytic_backprojection():
    depth = np.full((12, 12), 2.0)
    mask = np.zeros(depth.shape, dtype=bool)
    mask[7, 8] = True
    np.testing.assert_allclose(backproject(depth, mask, K), [[0.06, 0.02, 2.0]])


def test_sunrgbd_one_based_pixel_origin():
    depth = np.full((12, 12), 2.0)
    mask = np.zeros(depth.shape, dtype=bool)
    mask[7, 8] = True
    np.testing.assert_allclose(backproject(depth, mask, dict(K, pixel_origin=1)), [[0.08, 0.03, 2.0]])


def test_percentile_and_invalid_filtering():
    depth = np.arange(1, 101, dtype=float).reshape(10, 10)
    stats, valid = depth_statistics(depth, np.ones((10, 10), dtype=bool))
    assert stats["front_surface_distance_m"] == pytest.approx(10.9)
    depth.flat[:3] = [0, np.nan, -1]
    stats, valid = depth_statistics(depth, np.ones((10, 10), dtype=bool))
    assert valid.sum() == 97
    assert stats["valid_depth_coverage"] == 0.97


@pytest.mark.parametrize("value", [np.nan, 0, -2])
def test_insufficient_depth(value):
    with pytest.raises(InsufficientDepthError):
        depth_statistics(np.full((10, 10), value), np.ones((10, 10), dtype=bool))


def test_box_inset_excludes_contaminating_edge():
    mask, bounds = box_mask([0, 0, 20, 20], (20, 20))
    depth = np.full((20, 20), 9.0)
    depth[1:-1, 1:-1] = 2.0
    assert bounds == [1, 1, 19, 19]
    assert depth_statistics(depth, mask)[0]["front_surface_distance_m"] == 2


@pytest.mark.parametrize("k", [dict(K, fx=0), dict(K, cy=np.nan), np.eye(2)])
def test_invalid_intrinsics(k):
    with pytest.raises(ValueError):
        validate_intrinsics(k)


def test_image_contract():
    with pytest.raises(ValueError):
        validate_image(IMAGE.astype(float))
    with pytest.raises(ValueError):
        validate_image(np.zeros((12, 12), dtype=np.uint8))


def install_stubs(monkeypatch, *, detections=None, mask=None, depth=None):
    if detections is None:
        detections = [{"object_name": "cup", "box_xyxy": [0, 0, 12, 12], "confidence": 0.8}]
    calls = []
    def detect(image, query):
        calls.append("detect")
        assert query == "cup"
        assert image is IMAGE
        return detections
    def segment(image, box):
        calls.append("segment")
        return {"mask": np.ones((12, 12), dtype=bool) if mask is None else mask,
                "mask_quality_score": 0.9}
    def get_depth(image):
        calls.append("depth")
        # The default branch obtains learned depth from RGB only.
        return np.full((12, 12), 2.0) if depth is None else depth
    monkeypatch.setattr(localize, "detect_objects", detect)
    monkeypatch.setattr(localize, "segment_object", segment)
    monkeypatch.setattr(localize, "get_depth", get_depth)
    return calls


def test_complete_pipeline(monkeypatch):
    calls = install_stubs(monkeypatch)
    result = localize.locate_object(IMAGE, "cup", intrinsics=K)
    assert calls == ["detect", "segment", "depth"]
    assert result["status"] == "ok"
    assert result["front_surface_distance_m"] == 2
    np.testing.assert_allclose(result["position_camera_m"], [0.01, 0.005, 2.0])
    assert result["confidence"] == 0.8


def test_external_depth_matches_existing_pipeline_and_skips_depth_model(monkeypatch):
    depth = np.full(IMAGE.shape[:2], 1.25, dtype=np.float32)
    depth.flat[:4] = [0, -1, np.nan, np.inf]
    calls = install_stubs(monkeypatch, depth=depth)
    original = localize.locate_object(IMAGE, "cup", intrinsics=K)
    calls.clear()
    before = depth.copy()
    depth.setflags(write=False)
    def forbidden(image):
        pytest.fail('External depth must not load or call Depth Anything')
    monkeypatch.setattr(localize, 'get_depth', forbidden)
    supplied = localize.locate_object(IMAGE, "cup", intrinsics=K, external_depth_map=depth)
    assert calls == ['detect', 'segment']
    assert supplied == original
    assert supplied['valid_depth_count'] == 140
    np.testing.assert_array_equal(depth, before)


@pytest.mark.parametrize('shape', [(3, 3), (12, 12, 1), (144,)])
def test_external_depth_must_match_rgb_without_resizing(monkeypatch, shape):
    calls = install_stubs(monkeypatch)
    with pytest.raises(ValueError, match='aligned'):
        localize.locate_object(IMAGE, 'cup', intrinsics=K, external_depth_map=np.ones(shape))
    assert calls == []


@pytest.mark.parametrize('dtype', [np.uint16, np.bool_, np.complex64, object])
def test_external_depth_rejects_nonfloating_units_or_values(monkeypatch, dtype):
    calls = install_stubs(monkeypatch)
    with pytest.raises(TypeError, match='meters'):
        localize.locate_object(IMAGE, 'cup', intrinsics=K,
                               external_depth_map=np.ones(IMAGE.shape[:2], dtype=dtype))
    assert calls == []


@pytest.mark.parametrize('invalid', [0, -1, np.nan, np.inf])
def test_unusable_external_depth_does_not_fall_back_to_monocular(monkeypatch, invalid):
    calls = install_stubs(monkeypatch)
    result = localize.locate_object(IMAGE, 'cup', intrinsics=K,
                                   external_depth_map=np.full(IMAGE.shape[:2], invalid, dtype=float))
    assert calls == ['detect', 'segment']
    assert result['status'] == 'insufficient_depth'
    assert result['position_camera_m'] is None


def test_external_depth_preserves_no_detection_and_empty_mask(monkeypatch):
    depth = np.full(IMAGE.shape[:2], 1., dtype=np.float64)
    calls = install_stubs(monkeypatch, detections=[])
    assert localize.locate_object(IMAGE, 'cup', intrinsics=K, external_depth_map=depth)['status'] == 'no_detection'
    assert calls == ['detect']
    calls = install_stubs(monkeypatch, mask=np.zeros(IMAGE.shape[:2], dtype=bool))
    assert localize.locate_object(IMAGE, 'cup', intrinsics=K, external_depth_map=depth)['status'] == 'empty_mask'
    assert calls == ['detect', 'segment']


def test_missing_intrinsics_rejected():
    with pytest.raises(TypeError):
        localize.locate_object(IMAGE, "cup")


def test_no_detection_skips_other_models(monkeypatch):
    calls = install_stubs(monkeypatch, detections=[])
    result = localize.locate_object(IMAGE, "cup", intrinsics=K)
    assert result["status"] == "no_detection"
    assert result["position_camera_m"] is None
    assert calls == ["detect"]


def test_empty_mask_skips_depth(monkeypatch):
    calls = install_stubs(monkeypatch, mask=np.zeros((12, 12), dtype=bool))
    assert localize.locate_object(IMAGE, "cup", intrinsics=K)["status"] == "empty_mask"
    assert calls == ["detect", "segment"]


def test_invalid_depth_is_explicit_failure(monkeypatch):
    install_stubs(monkeypatch, depth=np.zeros((12, 12)))
    result = localize.locate_object(IMAGE, "cup", intrinsics=K)
    assert result["status"] == "insufficient_depth"
    assert result["front_surface_distance_m"] is None


def test_misaligned_mask_rejected(monkeypatch):
    install_stubs(monkeypatch, mask=np.ones((3, 3), dtype=bool))
    with pytest.raises(ValueError, match="misaligned"):
        localize.locate_object(IMAGE, "cup", intrinsics=K)


def test_deterministic_highest_confidence_selection(monkeypatch):
    detections = [
        {"object_name": "cup", "box_xyxy": [1, 1, 10, 10], "confidence": 0.9},
        {"object_name": "cup", "box_xyxy": [0, 0, 11, 11], "confidence": 0.9},
        {"object_name": "cup", "box_xyxy": [0, 0, 12, 12], "confidence": 0.8},
    ]
    install_stubs(monkeypatch, detections=detections)
    assert localize.locate_object(IMAGE, "cup", intrinsics=K)["box_xyxy"] == [0, 0, 11, 11]


@pytest.mark.parametrize('origin', [0, 1])
@pytest.mark.parametrize('external', [False, True])
def test_grasp_center_centroid_and_median(monkeypatch, origin, external):
    mask = np.zeros((12, 12), dtype=bool)
    mask[:6, :8] = True
    mask[6:10, :2] = True
    depth = np.arange(1, 145, dtype=float).reshape(12, 12) / 100
    depth[0, :8] = np.nan  # Holes affect depth, not the full mask centroid.
    calls = install_stubs(monkeypatch, mask=mask, depth=depth)
    k = dict(K, pixel_origin=origin)
    result = localize.locate_object(IMAGE, 'cup', intrinsics=k,
        external_depth_map=depth if external else None, target_mode='grasp-center')
    z = np.median(depth[mask & np.isfinite(depth)])
    # 56 mask pixels: sum u=172; sum v=180.
    u, v = 172/56 + origin, 180/56 + origin
    np.testing.assert_allclose(result['position_camera_m'], [(u-5)*z/100, (v-5)*z/200, z])
    np.testing.assert_allclose(result['mask_centroid_uv'], [u, v])
    assert result['median_depth_m'] == z
    assert result['front_surface_distance_m'] < z
    assert ('depth' in calls) is not external
    default = localize.locate_object(IMAGE, 'cup', intrinsics=k, external_depth_map=depth)
    explicit = localize.locate_object(IMAGE, 'cup', intrinsics=k, external_depth_map=depth,
                                     target_mode='front-surface')
    assert default == explicit
    assert not np.allclose(default['position_camera_m'], result['position_camera_m'])


def test_invalid_target_mode_before_inference(monkeypatch):
    calls = install_stubs(monkeypatch)
    with pytest.raises(ValueError, match='target_mode'):
        localize.locate_object(IMAGE, 'cup', intrinsics=K, target_mode='center')
    assert calls == []


def test_error_breakdown_vectors():
    from control.sim.predict_scene import target_error_breakdown
    class IdentityCamera:
        def camera_to_world(self, point):
            return point
    result = target_error_breakdown(IdentityCamera(), [1, 0, 0], [1, 2, 0], [0, 0, 0])
    assert result['non_calibration_error_m'] == 1
    assert result['calibration_displacement_m'] == 2
    assert result['total_error_m'] == pytest.approx(np.sqrt(5))
    np.testing.assert_allclose(np.array(result['non_calibration_error_world_m']) +
                              result['calibration_displacement_world_m'], result['total_error_world_m'])
