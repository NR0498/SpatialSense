"""Tests for calibration-only scale fitting and failure-preserving held-out scoring."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import pytest

import scale_correction as correction


def row(scene, sensor="kv1", reference=1.0, prediction=2.0, status="ok"):
    valid = status == "ok"
    absolute = abs(prediction - reference) if valid else None
    return {
        "scene_id": scene, "sensor_type": sensor, "object_category": "cup",
        "scene_type": "normal", "status": status, "true_distance_m": reference,
        "prediction": {"status": status, "front_surface_distance_m": prediction if valid else None,
                       "position_camera_m": [1.0, 2.0, 3.0] if valid else None,
                       "box_xyxy": [0, 0, 10, 10] if valid else None, "confidence": 0.8 if valid else None},
        "absolute_error_m": absolute, "relative_error": absolute / reference if valid else None,
        "box_iou": 0.8 if valid else None, "elapsed_seconds": 1.0,
    }


def fixture_rows():
    records = []
    for sensor_index, sensor in enumerate(correction.SENSORS):
        for i in range(5):
            records.append(row(f"{sensor}-{i}", sensor, reference=1 + 0.1 * i + sensor_index * 0.2))
        records.append(row(f"{sensor}-failed", sensor, status="no_detection"))
    return records


def test_split_is_balanced_disjoint_complete_and_order_independent():
    records = fixture_rows()
    calibration, test = correction.split_results(records)
    other_calibration, other_test = correction.split_results(list(reversed(records)))
    calibration_ids = {r["scene_id"] for r in calibration}
    test_ids = {r["scene_id"] for r in test}
    assert len(calibration) == 8
    assert all(sum(r["sensor_type"] == sensor for r in calibration) == 2 for sensor in correction.SENSORS)
    assert calibration_ids == {r["scene_id"] for r in other_calibration}
    assert test_ids == {r["scene_id"] for r in other_test}
    assert not calibration_ids & test_ids
    assert calibration_ids | test_ids == {r["scene_id"] for r in records}
    assert all(r["status"] == "ok" for r in calibration)
    assert {r["scene_id"] for r in records if r["status"] == "no_detection"} <= test_ids


def test_fits_median_of_ratios_and_pooled_global_fallback():
    calibration = [
        row("a", reference=2, prediction=1),       # ratio 2
        row("b", reference=4, prediction=4),       # ratio 1
        row("c", reference=100, prediction=10),    # ratio 10
        row("d", sensor="kv2", reference=1, prediction=4),  # ratio 0.25
    ]
    factors = correction.fit_scale_factors(calibration)
    assert factors["per_sensor"]["kv1"]["scale_factor"] == 2  # NOT median(ref)/median(pred) = 1
    assert factors["global_fallback_value"] == 1.5  # pooled median of .25, 1, 2, 10
    assert factors["fallback_sensors"] == ["kv2", "realsense", "xtion"]
    for sensor in factors["fallback_sensors"]:
        assert factors["per_sensor"][sensor]["scale_factor"] == 1.5
        assert factors["per_sensor"][sensor]["used_global_fallback"] is True
    assert factors["per_sensor"]["kv2"]["calibration_scene_ids"] == ["d"]
    assert factors["per_sensor"]["realsense"]["calibration_scene_ids"] == []


def test_even_sample_median_is_average_of_two_ratios():
    factors = correction.fit_scale_factors([row("a", reference=1, prediction=2),
                                            row("b", reference=3, prediction=2)])
    assert factors["per_sensor"]["kv1"]["scale_factor"] == 1.0


def test_held_out_distances_cannot_influence_fit():
    original = fixture_rows()
    first = correction.run_experiment(original)
    changed = deepcopy(original)
    test_ids = set(first["split"]["test_scene_ids"])
    for record in changed:
        if record["scene_id"] in test_ids:
            record["true_distance_m"] *= 20
            if record["status"] == "ok":
                record["prediction"]["front_surface_distance_m"] *= 3
    second = correction.run_experiment(changed)
    assert first["scale_factors"] == second["scale_factors"]
    assert first["split"] == second["split"]
    assert first["summaries"]["corrected_test"] != second["summaries"]["corrected_test"]


def test_calibration_rows_cannot_be_corrected_or_scored():
    calibration = [row("cal1"), row("cal2")]
    factors = correction.fit_scale_factors(calibration)
    with pytest.raises(ValueError, match="never enter corrected"):
        correction.apply_test_correction(calibration, factors)


def test_only_test_distance_and_errors_change_failures_remain_counted():
    factors = correction.fit_scale_factors([row("cal1"), row("cal2")])  # factor .5
    test = [row("test"), row("failed", status="no_detection")]
    before = deepcopy(test)
    result = correction.apply_test_correction(test, factors)
    assert test == before
    assert result[1] == before[1]
    assert result[0]["prediction"]["front_surface_distance_m"] == 1.0
    assert result[0]["absolute_error_m"] == 0
    assert result[0]["relative_error"] == 0
    for key in ("position_camera_m", "box_xyxy", "confidence", "status"):
        assert result[0]["prediction"][key] == before[0]["prediction"][key]
    for key in ("scene_id", "sensor_type", "true_distance_m", "box_iou", "elapsed_seconds"):
        assert result[0][key] == before[0][key]
    metrics = correction.summarize_test(result)["overall"]
    assert metrics["targets"] == 2
    assert metrics["valid_predictions"] == 1
    assert metrics["percent_within_10"] == 50
    assert metrics["percent_within_10_valid_only"] == 100
    assert metrics["fraction_within_10_all_targets"] == 0.5
    assert metrics["fraction_within_10_valid_predictions"] == 1


def test_all_group_metrics_use_same_held_out_membership():
    experiment = correction.run_experiment(fixture_rows())
    raw, corrected = (experiment["summaries"][k] for k in ("raw_test", "corrected_test"))
    for scope in ("by_sensor_type", "by_object_category", "by_scene_type"):
        assert raw[scope].keys() == corrected[scope].keys()
        for group in raw[scope]:
            assert raw[scope][group]["targets"] == corrected[scope][group]["targets"]
            assert raw[scope][group]["valid_predictions"] == corrected[scope][group]["valid_predictions"]
    rows = experiment["comparison"]
    assert {r["metric"] for r in rows if r["scope"] == "overall"} == set(raw["overall"])


@pytest.mark.parametrize("invalid", [0, -1, float("nan"), float("inf"), None])
def test_invalid_ok_distances_are_rejected_not_silently_dropped(invalid):
    record = row("invalid")
    record["prediction"]["front_surface_distance_m"] = invalid
    with pytest.raises(ValueError, match="finite positive"):
        correction.split_results([record])


def test_no_valid_calibration_cannot_invent_scale():
    with pytest.raises(ValueError, match="global fallback"):
        correction.run_experiment([row("failed", status="no_detection")])


def test_failed_scene_cannot_be_fit_directly():
    with pytest.raises(ValueError, match="only valid"):
        correction.fit_scale_factors([row("failed", status="no_detection")])


def test_duplicate_ids_rejected():
    with pytest.raises(ValueError, match="unique"):
        correction.split_results([row("same"), row("same")])


def test_report_artifacts_are_reproducible_and_inference_free(tmp_path, monkeypatch):
    input_path = tmp_path / "source/results.json"
    input_path.parent.mkdir()
    input_path.write_text(json.dumps(fixture_rows()))
    original_bytes = input_path.read_bytes()
    out = tmp_path / "corrected"
    report = tmp_path / "docs/benchmark-report-corrected.md"
    def forbidden(*args, **kwargs):
        raise AssertionError("Scale correction must not run inference")
    import evaluate
    import perception.runtime
    monkeypatch.setattr(evaluate, "locate_object", forbidden)
    monkeypatch.setattr(perception.runtime, "_load", forbidden)
    monkeypatch.setattr(sys, "argv", ["scale_correction.py", "--input", str(input_path),
                                    "--output", str(out), "--report", str(report)])
    correction.main()
    factors = json.loads((out / "scale_factors.json").read_text())
    split = json.loads((out / "split.json").read_text())
    corrected = json.loads((out / "results_corrected_test.json").read_text())
    assert input_path.read_bytes() == original_bytes
    assert set(factors["calibration_scene_ids"]).isdisjoint(r["scene_id"] for r in corrected)
    assert set(split["test_scene_ids"]) == {r["scene_id"] for r in corrected}
    assert report.is_file()
    assert report.with_name("benchmark-comparison-corrected.md").is_file()
    # A deterministic fresh run produces identical factor and split artifacts.
    monkeypatch.setattr(sys, "argv", ["scale_correction.py", "--input", str(input_path),
                                    "--output", str(tmp_path / "repeat"),
                                    "--report", str(tmp_path / "repeat-docs/report.md")])
    correction.main()
    assert (out / "scale_factors.json").read_bytes() == (tmp_path / "repeat/scale_factors.json").read_bytes()
    assert (out / "split.json").read_bytes() == (tmp_path / "repeat/split.json").read_bytes()
    with pytest.raises(FileExistsError):
        correction.main()


@pytest.mark.skipif(not Path("data/evaluation/results.json").is_file(), reason="Original local benchmark unavailable")
def test_real_benchmark_split_keeps_all_three_failures():
    results = json.loads(Path("data/evaluation/results.json").read_text())
    experiment = correction.run_experiment(results)
    assert experiment["split"]["source_count"] == 40
    assert experiment["split"]["calibration_count"] == 8
    assert experiment["split"]["test_count"] == 32
    assert len(experiment["split"]["failed_test_scene_ids"]) == 3
    assert experiment["summaries"]["raw_test"]["overall"]["valid_predictions"] == 29
    assert experiment["summaries"]["corrected_test"]["overall"]["valid_predictions"] == 29
    assert experiment["scale_factors"]["fallback_sensors"] == []


@pytest.mark.skipif(not Path("data/evaluation-corrected/scale_factors.json").is_file(),
                    reason="Local correction experiment unavailable")
def test_saved_experiment_has_no_leakage_and_preserves_original_artifacts():
    import numpy as np
    folder = Path("data/evaluation-corrected")
    original = json.loads(Path("data/evaluation/results.json").read_text())
    by_id = {r["scene_id"]: r for r in original}
    split = json.loads((folder / "split.json").read_text())
    factors = json.loads((folder / "scale_factors.json").read_text())
    corrected = json.loads((folder / "results_corrected_test.json").read_text())
    calibration_ids = set(split["calibration_scene_ids"])
    assert len(calibration_ids) == 8
    assert calibration_ids.isdisjoint(r["scene_id"] for r in corrected)
    assert calibration_ids | {r["scene_id"] for r in corrected} == set(by_id)
    ratios = []
    for sensor in correction.SENSORS:
        ids = factors["per_sensor"][sensor]["calibration_scene_ids"]
        assert len(ids) == 2
        values = [by_id[i]["true_distance_m"] / by_id[i]["prediction"]["front_surface_distance_m"] for i in ids]
        assert factors["per_sensor"][sensor]["scale_factor"] == pytest.approx(float(np.median(values)))
        ratios.extend(values)
    assert factors["global_fallback_value"] == pytest.approx(float(np.median(ratios)))
    original_failures = {r["scene_id"] for r in original if r["status"] != "ok"}
    assert original_failures == {r["scene_id"] for r in corrected if r["status"] != "ok"}
    for result in corrected:
        before = by_id[result["scene_id"]]
        if before["status"] != "ok":
            assert result == before
        else:
            expected = before["prediction"]["front_surface_distance_m"] * factors["per_sensor"][before["sensor_type"]]["scale_factor"]
            assert result["prediction"]["front_surface_distance_m"] == pytest.approx(expected)
            assert result["true_distance_m"] == before["true_distance_m"]
    provenance = json.loads((folder / "provenance.json").read_text())
    assert provenance["source_results_sha256"] == correction.digest("data/evaluation/results.json")
    for path, expected_hash in provenance["protected_source_sha256"].items():
        # Verify the exact historical sources, archived when later features
        # version a module. Frozen provenance and its expected hashes stay intact.
        archived = {
            "evaluate.py": "docs/archive/evaluate-before-real275.py",
            "perception/localize.py": "docs/archive/localize-before-external-depth.py",
        }
        checked_path = archived.get(path, path)
        assert correction.digest(checked_path) == expected_hash
