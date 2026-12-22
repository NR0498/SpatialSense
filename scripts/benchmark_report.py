"""Render a full human-readable report from an unchanged benchmark's saved results."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

from evaluate import report as aggregate_report


def distance_diagnostics(results):
    valid = [r for r in results if r["status"] == "ok"]
    signed = [r["prediction"]["front_surface_distance_m"] - r["true_distance_m"] for r in valid]
    ratios = [r["prediction"]["front_surface_distance_m"] / r["true_distance_m"] for r in valid]
    return {
        "valid_predictions": len(valid),
        "overestimates": sum(x > 0 for x in signed),
        "underestimates": sum(x < 0 for x in signed),
        "median_signed_error_m": statistics.median(signed) if signed else None,
        "mean_absolute_error_m": statistics.mean(r["absolute_error_m"] for r in valid) if valid else None,
        "median_prediction_reference_ratio": statistics.median(ratios) if ratios else None,
        "errors_at_least_half_meter": sum(r["absolute_error_m"] >= 0.5 for r in valid),
        "relative_errors_above_50_percent": sum(r["relative_error"] > 0.5 + 1e-12 for r in valid),
        "status_counts": dict(Counter(r["status"] for r in results)),
    }


def validate_saved_results(results, rows, summary):
    expected = {row["scene_id"]: row for row in rows}
    actual = {r["scene_id"]: r for r in results}
    if len(expected) != len(rows) or len(actual) != len(results) or set(actual) != set(expected):
        raise ValueError("Benchmark must contain exactly one result per ground-truth target")
    for r in results:
        row = expected[r["scene_id"]]
        truth = float(row["true_distance_m"])
        if not math.isclose(r["true_distance_m"], truth, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("Saved reference differs from the approved table")
        if any(r[k] != row[k] for k in ("object_category", "sensor_type", "scene_type")):
            raise ValueError("Saved target metadata differs from the approved table")
        if r["status"] == "ok":
            absolute = abs(r["prediction"]["front_surface_distance_m"] - truth)
            if not math.isclose(absolute, r["absolute_error_m"], rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError("Saved absolute error is inconsistent")
            if not math.isclose(absolute / truth, r["relative_error"], rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError("Saved relative error is inconsistent")
    recomputed = aggregate_report(results)
    if any(summary.get(key) != value for key, value in recomputed.items()):
        raise ValueError("Saved summary does not match the per-scene results")


def number(value, digits=3):
    return f"{value:.{digits}f}" if value is not None else "—"


def result_table(results):
    lines = [
        "| Scene ID | Query | Sensor | Difficulty | Status | Reference m | Prediction m | Abs. error m | Rel. error | Box IoU | Within 10% |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        ok = r["status"] == "ok"
        estimate = r["prediction"].get("front_surface_distance_m")
        relative = f"{100 * r['relative_error']:.1f}%" if ok else "—"
        within = "yes" if ok and r["relative_error"] <= 0.1 + 1e-12 else "no"
        lines.append(f"| {r['scene_id']} | {r['object_category']} | {r['sensor_type']} | {r['scene_type']} "
                     f"| {r['status']} | {number(r['true_distance_m'])} | {number(estimate)} "
                     f"| {number(r['absolute_error_m'])} | {relative} | {number(r['box_iou'])} | {within} |")
    return lines


def group_table(groups):
    lines = [
        "| Group | Targets | Valid | Coverage | Median abs. error m | Median rel. error | Within 10% (all targets) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in groups.items():
        relative = None if m["median_relative_error"] is None else 100 * m["median_relative_error"]
        lines.append(f"| {name} | {m['targets']} | {m['valid_predictions']} | {m['coverage_percent']:.1f}% "
                     f"| {number(m['median_absolute_error_m'])} | {number(relative, 1)}% | {m['percent_within_10']:.1f}% |")
    return lines


def render_report(results, summary, manifest_hash):
    overall = summary["overall"]
    extra = distance_diagnostics(results)
    valid = [r for r in results if r["status"] == "ok"]
    passed = sum(r["relative_error"] <= 0.1 + 1e-12 for r in valid)
    relative_median = None if overall["median_relative_error"] is None else 100 * overall["median_relative_error"]
    lines = [
        "# Phase-one full benchmark report", "",
        "All approved targets were evaluated with the original model weights, thresholds, and distance method.",
        "No tuning, fine-tuning, reference-based scaling, or removal of unsuccessful cases was performed.", "",
        "## Primary results", "",
        "| Metric | Result |", "|---|---:|",
        f"| Targets evaluated | {overall['targets']} |",
        f"| Valid distance predictions | {overall['valid_predictions']} / {overall['targets']} |",
        f"| Prediction coverage | {overall['coverage_percent']:.1f}% |",
        f"| Median absolute error (valid predictions) | {number(overall['median_absolute_error_m'])} m |",
        f"| Median relative error (valid predictions) | {number(relative_median, 1)}% |",
        f"| Within 10%, counting all targets | {passed} / {overall['targets']} ({overall['percent_within_10']:.1f}%) |",
        f"| Within 10%, valid predictions only | {number(overall['percent_within_10_valid_only'], 1)}% |", "",
        "A valid prediction means inference returned a finite distance. It does not mean the correct object",
        "was selected or that the distance was accurate. Missing detections count as unsuccessful in the",
        "primary within-10% percentage; median errors cannot include cases with no distance.", "",
        "## The half-meter concern", "",
        f"- Errors of at least 0.5 m: {extra['errors_at_least_half_meter']} / {len(valid)} valid predictions.",
        f"- Relative errors greater than 50%: {extra['relative_errors_above_50_percent']} / {len(valid)}.",
        f"- Overestimates: {extra['overestimates']}; underestimates: {extra['underestimates']}.",
        f"- Median signed error (prediction minus reference): {number(extra['median_signed_error_m'])} m.",
        f"- Mean absolute error: {number(extra['mean_absolute_error_m'])} m.",
        f"- Median prediction/reference ratio: {number(extra['median_prediction_reference_ratio'])}.", "",
    ]
    smoke = next((r for r in results if r["scene_id"] == "df22e482505dadc4"), None)
    if smoke:
        lines.extend(["The original smoke-test bottle is included in the full benchmark:", ""] + result_table([smoke]) + [""])
    lines += ["## Category breakdown", ""] + group_table(summary["by_object_category"])
    lines += ["", "## Sensor breakdown", ""] + group_table(summary["by_sensor_type"])
    lines += ["", "## Difficulty breakdown", ""] + group_table(summary["by_scene_type"])
    matched = [r for r in results if r["status"] == "ok" and r.get("box_iou") is not None and r["box_iou"] >= 0.5]
    poor = [r for r in results if r["status"] == "ok" and r.get("box_iou") is not None and r["box_iou"] < 0.5]
    from evaluate import summarize
    lines += ["", "## Box-overlap diagnostic", "",
              "IoU >= 0.5 is an analysis-only grouping, not an inference filter or a formal accuracy claim.",
              "Ground-truth boxes were never used to guide the pipeline. Good box overlap does not verify",
              "SAM's mask or the purity of the eroded-box depth reference.", ""] + group_table({
                  "IoU >= 0.5": summarize(matched), "IoU < 0.5": summarize(poor)})
    joint_hits = sum(r["relative_error"] <= 0.1 + 1e-12 for r in matched)
    low_overlap_hits = sum(r["relative_error"] <= 0.1 + 1e-12 for r in poor)
    lines += ["",
              f"Of the {passed} distance-only passes, {low_overlap_hits} have box IoU below 0.5.",
              f"Requiring both IoU >= 0.5 and distance within 10% gives {joint_hits}/{len(results)} "
              f"({100 * joint_hits / len(results):.1f}%) across all targets.",
              "This post-hoc diagnostic is separate from the requested primary distance metric.",
              "A distance match can occur even when the pipeline selects a different object.", ""]
    lines += ["", "## Five largest absolute distance errors", ""] + result_table(
        sorted(valid, key=lambda r: r["absolute_error_m"], reverse=True)[:5])
    lines += ["", "## Every evaluated target", ""] + result_table(results)
    failures = [r for r in results if r["status"] != "ok"]
    lines += ["", "## Failure accounting", "", "```json", json.dumps(extra["status_counts"], indent=2), "```"]
    for r in failures:
        lines.append(f"- {r['scene_id']}: {r['prediction'].get('reason', r['status'])}")
    lines += [
        "", "## Method and interpretation", "",
        "- Reference: 10th percentile of valid cleaned SUN RGB-D depth inside an annotation box inset by 5% per edge.",
        "- Prediction: 10th percentile of metric Depth Anything V2 Z over the detector-prompted SAM mask.",
        "- Distance is camera-axis Z in meters, not Euclidean range or grasp-position error.",
        "- Zero depth is invalid; raw SUN RGB-D PNGs are decoded with the documented bit rotation before conversion to meters.",
        "- Original source intrinsics are preserved, with the one-based pixel convention recorded explicitly.",
        "- The mask and reference box cover different pixel sets. Foreground clutter and inpainted depth can affect references.",
        "- Exactly one annotated instance of the normalized query category is selected per scene; unannotated duplicates or grouped stacks remain possible.",
        "- This is a 40-scene, category/sensor-stratified development baseline, not a random sample of all SUN RGB-D or a robot-grasp benchmark.",
        "- Normal/hard labels are a visual review, not an official dataset difficulty annotation.",
        "- These results alone cannot separate depth-model error, target-selection error, mask error, and reference contamination.",
        "- This baseline does not establish the accuracy required to command robot grasps.", "",
        "## Reproduction and provenance", "",
        "Run from the project root in the documented WSL environment:", "",
        "```bash",
        "SPATIALSENSE_OFFLINE=1 SPATIALSENSE_DEVICE=cuda python evaluate.py --output data/evaluation-repeat",
        "python -m scripts.benchmark_report",
        "```", "",
        f"Approved dataset manifest SHA-256: `{manifest_hash}`.", "",
        "Runtime and unchanged inference settings:", "", "```json",
        json.dumps(summary["runtime"], indent=2), "```", "",
        "Machine-readable evidence: data/evaluation/results.json and summary.json.",
        "The original evaluator output is data/evaluation/report.md.",
        "The expanded report and diagnostic CSV are generated from those saved results without rerunning inference.", "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, default=Path("data/evaluation"))
    parser.add_argument("--dataset", type=Path, default=Path("data/sunrgbd-processed"))
    parser.add_argument("--output", type=Path, default=Path("docs/benchmark-report.md"))
    args = parser.parse_args()
    results = json.loads((args.evaluation / "results.json").read_text())
    summary = json.loads((args.evaluation / "summary.json").read_text())
    with (args.dataset / "ground_truth.csv").open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    validate_saved_results(results, rows, summary)
    manifest_hash = hashlib.sha256((args.dataset / "manifest.json").read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_report(results, summary, manifest_hash), encoding="utf-8")
    diagnostics = distance_diagnostics(results)
    (args.evaluation / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    flat_rows = []
    for r in results:
        flat = {k: r[k] for k in ("scene_id", "object_category", "sensor_type", "scene_type", "status",
                                   "true_distance_m", "absolute_error_m", "relative_error", "box_iou", "elapsed_seconds")}
        flat["predicted_distance_m"] = r["prediction"].get("front_surface_distance_m")
        flat["confidence"] = r["prediction"].get("confidence")
        flat_rows.append(flat)
    with (args.evaluation / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat_rows[0]))
        writer.writeheader()
        writer.writerows(flat_rows)
    print(json.dumps({"overall": summary["overall"], "diagnostics": diagnostics}, indent=2))
    print("Full report:", args.output)


if __name__ == "__main__":
    main()
