import pytest
from scripts.benchmark_report import distance_diagnostics, validate_saved_results


def test_half_meter_and_bias_diagnostics_use_valid_results_only():
    results = [
        {"status": "ok", "true_distance_m": 2, "prediction": {"front_surface_distance_m": 1},
         "absolute_error_m": 1, "relative_error": 0.5},
        {"status": "ok", "true_distance_m": 2, "prediction": {"front_surface_distance_m": 2.1},
         "absolute_error_m": 0.1, "relative_error": 0.05},
        {"status": "ok", "true_distance_m": 2, "prediction": {"front_surface_distance_m": 3.2},
         "absolute_error_m": 1.2, "relative_error": 0.6},
        {"status": "no_detection", "true_distance_m": 2, "prediction": {}},
    ]
    d = distance_diagnostics(results)
    assert d["valid_predictions"] == 3
    assert d["errors_at_least_half_meter"] == 2
    assert d["relative_errors_above_50_percent"] == 1
    assert d["overestimates"] == 2
    assert d["underestimates"] == 1
    assert d["median_signed_error_m"] == pytest.approx(0.1)
    assert d["median_prediction_reference_ratio"] == pytest.approx(1.05)


def test_no_valid_prediction_has_no_invented_bias():
    d = distance_diagnostics([{"status": "no_detection"}])
    assert d["median_signed_error_m"] is None
    assert d["median_prediction_reference_ratio"] is None
    assert d["errors_at_least_half_meter"] == 0


def test_missing_target_is_rejected_by_report_validation():
    with pytest.raises(ValueError, match="exactly one"):
        validate_saved_results([], [{"scene_id": "missing"}], {})
