"""Fit sensor distance scales on calibration scenes; score held-out scenes only.

Run: python scale_correction.py
Reuses evaluate.py metrics; never invokes inference or modifies model weights.
"""
import argparse
from collections import Counter
from copy import deepcopy
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

from evaluate import report as benchmark_metrics, summarize
from scripts.benchmark_report import distance_diagnostics

SENSORS = ("kv1", "kv2", "realsense", "xtion")
CALIBRATION_PER_SENSOR = 2


def validate_results(results, sensors=SENSORS):
    if not results:
        raise ValueError("No saved benchmark results")
    ids = [r["scene_id"] for r in results]
    if len(set(ids)) != len(ids):
        raise ValueError("Scene IDs must be unique")
    for row in results:
        if row["sensor_type"] not in sensors:
            raise ValueError(f"Unknown sensor: {row['sensor_type']}")
        truth = row["true_distance_m"]
        if not math.isfinite(truth) or truth <= 0:
            raise ValueError("Reference distances must be finite and positive")
        if row["status"] == "ok":
            value = row["prediction"].get("front_surface_distance_m")
            if value is None or not math.isfinite(value) or value <= 0:
                raise ValueError("An ok prediction must have finite positive distance")


def split_results(results, seed=42, *, sensors=SENSORS):
    """Sample two valid scenes per sensor from sorted IDs, then take the complement."""
    validate_results(results, sensors)
    rng = random.Random(seed)
    calibration_ids = set()
    for sensor in sensors:
        candidates = sorted(
            (r for r in results if r["sensor_type"] == sensor and r["status"] == "ok"),
            key=lambda r: r["scene_id"],
        )
        chosen = rng.sample(candidates, min(CALIBRATION_PER_SENSOR, len(candidates)))
        calibration_ids.update(r["scene_id"] for r in chosen)
    calibration = sorted((r for r in results if r["scene_id"] in calibration_ids), key=lambda r: r["scene_id"])
    test = [r for r in results if r["scene_id"] not in calibration_ids]
    if not test:
        raise ValueError("No held-out targets remain after calibration")
    return calibration, test


def fit_scale_factors(calibration, *, sensors=SENSORS):
    """The fit function receives calibration rows only, never the test set."""
    if not calibration:
        raise ValueError("No valid calibration ratios; a global fallback cannot be fitted")
    validate_results(calibration, sensors)
    if any(r["status"] != "ok" for r in calibration):
        raise ValueError("Calibration may contain only valid predictions")
    samples = [
        {"scene_id": r["scene_id"], "sensor_type": r["sensor_type"],
         "reference_distance_m": r["true_distance_m"],
         "predicted_distance_m": r["prediction"]["front_surface_distance_m"],
         "reference_over_prediction": r["true_distance_m"] / r["prediction"]["front_surface_distance_m"]}
        for r in sorted(calibration, key=lambda r: r["scene_id"])
    ]
    global_scale = statistics.median(s["reference_over_prediction"] for s in samples)
    per_sensor, fallback = {}, []
    for sensor in sensors:
        selected = [s for s in samples if s["sensor_type"] == sensor]
        use_global = len(selected) < 2
        if use_global:
            fallback.append(sensor)
        per_sensor[sensor] = {
            "scale_factor": global_scale if use_global else statistics.median(s["reference_over_prediction"] for s in selected),
            "calibration_count": len(selected),
            "calibration_scene_ids": [s["scene_id"] for s in selected],
            "used_global_fallback": use_global,
        }
    return {
        "schema_version": 1,
        "method": "median(reference_distance_m / predicted_distance_m) per sensor",
        "application": "corrected_front_surface_distance_m = scale_factor * raw_front_surface_distance_m",
        "units": "meters", "distance_convention": "camera-axis Z, 10th-percentile front surface",
        "global_fallback_value": global_scale,
        "fallback_sensors": fallback,
        "per_sensor": per_sensor,
        "calibration_scene_ids": [s["scene_id"] for s in samples],
        "calibration_samples": samples,
        "scope": "SUN RGB-D sensor-family priors; refit for the actual camera and workspace",
    }


def rescore_raw(rows):
    scored = deepcopy(rows)
    for row in scored:
        if row["status"] == "ok":
            absolute = abs(row["prediction"]["front_surface_distance_m"] - row["true_distance_m"])
            row.update(absolute_error_m=absolute, relative_error=absolute / row["true_distance_m"])
    return scored


def apply_test_correction(test, factors):
    """Return derived test records; leave failed rows and all source rows unchanged."""
    if set(factors["calibration_scene_ids"]) & {r["scene_id"] for r in test}:
        raise ValueError("Calibration scenes must never enter corrected evaluation")
    corrected = deepcopy(test)
    for row in corrected:
        if row["status"] != "ok":
            continue
        sensor_factor = factors["per_sensor"][row["sensor_type"]]
        scale = sensor_factor["scale_factor"]
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Scale factors must be finite and positive")
        original = row["prediction"]["front_surface_distance_m"]
        scaled = original * scale
        if not math.isfinite(scaled) or scaled <= 0:
            raise ValueError("Corrected distance must be finite and positive")
        row["prediction"]["front_surface_distance_m"] = scaled
        row["distance_correction"] = {
            "raw_front_surface_distance_m": original,
            "scale_factor": scale,
            "used_global_fallback": sensor_factor["used_global_fallback"],
            "scope": "front_surface_distance_m only; position_camera_m remains the raw inference output",
        }
        absolute = abs(scaled - row["true_distance_m"])
        row.update(absolute_error_m=absolute, relative_error=absolute / row["true_distance_m"])
    return corrected


def add_fractions(metrics):
    output = dict(metrics)
    hits = round(metrics["percent_within_10"] * metrics["targets"] / 100)
    output.update(
        within_10_count=hits,
        fraction_within_10_all_targets=hits / metrics["targets"] if metrics["targets"] else None,
        fraction_within_10_valid_predictions=hits / metrics["valid_predictions"] if metrics["valid_predictions"] else None,
    )
    return output


def summarize_test(rows):
    output = benchmark_metrics(rows)
    output["overall"] = add_fractions(output["overall"])
    for field in ("by_sensor_type", "by_object_category", "by_scene_type"):
        output[field] = {name: add_fractions(metrics) for name, metrics in output[field].items()}
    output["diagnostics"] = distance_diagnostics(rows)
    output["by_box_overlap"] = {
        name: add_fractions(summarize([r for r in rows if r["status"] == "ok" and
                                      r.get("box_iou") is not None and predicate(r["box_iou"])]))
        for name, predicate in (("IoU >= 0.5", lambda i: i >= 0.5), ("IoU < 0.5", lambda i: i < 0.5))
    }
    joint = sum(r["status"] == "ok" and r.get("box_iou") is not None and r["box_iou"] >= 0.5
                and r["relative_error"] <= 0.1 + 1e-12 for r in rows)
    output["diagnostics"].update(joint_distance_and_iou_hits=joint,
                                  joint_distance_and_iou_percent=100 * joint / len(rows) if rows else 0.0)
    return output


def compare_summaries(raw, corrected):
    rows = []
    for scope in ("overall", "by_sensor_type", "by_object_category", "by_scene_type", "by_box_overlap", "diagnostics"):
        groups = {"all": raw[scope]} if scope in ("overall", "diagnostics") else raw[scope]
        for group, metrics in groups.items():
            other = corrected[scope] if scope in ("overall", "diagnostics") else corrected[scope][group]
            for metric, value in metrics.items():
                if isinstance(value, dict):
                    continue
                new = other[metric]
                rows.append({"scope": scope, "group": group, "metric": metric, "raw": value,
                             "corrected": new,
                             "delta_corrected_minus_raw": new - value if value is not None and new is not None else None})
    return rows


def run_experiment(results, seed=42):
    calibration, test = split_results(results, seed)
    factors = fit_scale_factors(calibration)
    raw_test = rescore_raw(test)
    corrected_test = apply_test_correction(raw_test, factors)
    summaries = {"raw_test": summarize_test(raw_test), "corrected_test": summarize_test(corrected_test)}
    split = {
        "seed": seed, "sensor_order": list(SENSORS), "requested_calibration_per_sensor": CALIBRATION_PER_SENSOR,
        "algorithm": "Python random.Random(seed).sample; fixed sensor order; candidates sorted by scene_id",
        "eligibility": "status == ok with finite positive predicted distance; no other prediction-quality filtering",
        "calibration_scene_ids": factors["calibration_scene_ids"],
        "test_scene_ids": [r["scene_id"] for r in test],
        "source_count": len(results), "calibration_count": len(calibration), "test_count": len(test),
        "calibration_counts_by_sensor": dict(Counter(r["sensor_type"] for r in calibration)),
        "test_counts_by_sensor": dict(Counter(r["sensor_type"] for r in test)),
        "failed_test_scene_ids": [r["scene_id"] for r in test if r["status"] != "ok"],
    }
    factors["seed"] = seed
    return {"split": split, "scale_factors": factors, "raw_test_results": raw_test,
            "corrected_test_results": corrected_test, "summaries": summaries,
            "comparison": compare_summaries(summaries["raw_test"], summaries["corrected_test"])}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/evaluation/results.json"))
    parser.add_argument("--output", type=Path, default=Path("data/evaluation-corrected"))
    parser.add_argument("--report", type=Path, default=Path("docs/benchmark-report-corrected.md"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    comparison_doc = args.report.with_name("benchmark-comparison-corrected.md")
    if args.output.exists() or args.report.exists() or comparison_doc.exists():
        raise FileExistsError("Choose fresh output/report paths; existing experiments are preserved")
    protected = sorted(set([Path("evaluate.py"), *Path("perception").glob("*.py"),
                            *[p for p in args.input.parent.iterdir() if p.is_file()]]))
    before = {str(p): digest(p) for p in protected}
    results = json.loads(args.input.read_text(encoding="utf-8-sig"))
    experiment = run_experiment(results, args.seed)
    source_hash = digest(args.input)
    original_summary_path = args.input.with_name("summary.json")
    provenance = {
        "source_results_path": str(args.input), "source_results_sha256": source_hash,
        "protected_source_sha256": before, "correction_code_sha256": digest(Path(__file__)),
        "inference_rerun": False,
    }
    if original_summary_path.exists():
        provenance["original_runtime"] = json.loads(original_summary_path.read_text())["runtime"]
    experiment["provenance"] = provenance
    experiment["split"]["source_results_sha256"] = source_hash
    experiment["scale_factors"].update(source_results_sha256=source_hash,
                                       original_models=provenance.get("original_runtime", {}).get("models", {}))
    from scripts.scale_report import render_report, render_comparison
    report_text = render_report(experiment)
    comparison_text = render_comparison(experiment)
    args.output.mkdir(parents=True)
    for key, name in (
        ("split", "split.json"), ("scale_factors", "scale_factors.json"),
        ("raw_test_results", "results_raw_test.json"), ("corrected_test_results", "results_corrected_test.json"),
        ("summaries", "summary.json"), ("provenance", "provenance.json"),
    ):
        write_json(args.output / name, experiment[key])
    with (args.output / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(experiment["comparison"][0]))
        writer.writeheader()
        writer.writerows(experiment["comparison"])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report_text, encoding="utf-8")
    comparison_doc.write_text(comparison_text, encoding="utf-8")
    after = {str(p): digest(p) for p in protected}
    if before != after:
        raise RuntimeError("A protected baseline or inference file changed during post-processing")
    print("Calibration:", experiment["split"]["calibration_counts_by_sensor"])
    print("Held-out test targets:", experiment["split"]["test_count"])
    print("Global fallback sensors:", experiment["scale_factors"]["fallback_sensors"] or "none")
    print(json.dumps({key: value["overall"] for key, value in experiment["summaries"].items()}, indent=2))
    print("Original benchmark and inference source hashes are unchanged.")
    print("Report:", args.report)
    print("Factors:", args.output / "scale_factors.json")


if __name__ == "__main__":
    main()
