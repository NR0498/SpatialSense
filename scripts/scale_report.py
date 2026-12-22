"""Readable held-out scale-correction report; no fitting or inference occurs here."""
import json


def fmt(value, digits=3):
    return "N/A" if value is None else f"{value:.{digits}f}"


def pct(value):
    return "N/A" if value is None else f"{value:.1f}%"


def fraction(metrics, valid_only=False):
    denominator = metrics["valid_predictions"] if valid_only else metrics["targets"]
    percent = metrics["percent_within_10_valid_only"] if valid_only else metrics["percent_within_10"]
    return f"{metrics['within_10_count']}/{denominator} ({pct(percent)})"


def overall_table(raw, corrected):
    rows = [
        ("Test targets", str(raw["targets"]), str(corrected["targets"])),
        ("Valid predictions", str(raw["valid_predictions"]), str(corrected["valid_predictions"])),
        ("Coverage", pct(raw["coverage_percent"]), pct(corrected["coverage_percent"])),
        ("Median absolute error", fmt(raw["median_absolute_error_m"]) + " m", fmt(corrected["median_absolute_error_m"]) + " m"),
        ("Median relative error", pct(None if raw["median_relative_error"] is None else 100 * raw["median_relative_error"]),
         pct(None if corrected["median_relative_error"] is None else 100 * corrected["median_relative_error"])),
        ("Within 10%, all test targets", fraction(raw), fraction(corrected)),
        ("Within 10%, valid test predictions", fraction(raw, True), fraction(corrected, True)),
    ]
    return ["| Metric | Raw held-out test | Corrected held-out test |", "|---|---:|---:|"] + [
        f"| {name} | {a} | {b} |" for name, a, b in rows]


def group_table(raw, corrected):
    lines = [
        "| Group | Version | Targets | Valid | Coverage | Median abs. m | Median rel. | Within 10% / all | Within 10% / valid |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group, metrics in raw.items():
        for version, m in (("raw", metrics), ("corrected", corrected[group])):
            relative = None if m["median_relative_error"] is None else 100 * m["median_relative_error"]
            lines.append(f"| {group} | {version} | {m['targets']} | {m['valid_predictions']} "
                         f"| {pct(m['coverage_percent'])} | {fmt(m['median_absolute_error_m'])} "
                         f"| {pct(relative)} | {fraction(m)} | {fraction(m, True)} |")
    return lines


def comparison_sections(experiment):
    raw, corrected = (experiment["summaries"][key] for key in ("raw_test", "corrected_test"))
    lines = ["## Overall held-out comparison", ""] + overall_table(raw["overall"], corrected["overall"])
    for field, title in (("by_sensor_type", "Per sensor"), ("by_object_category", "Per category"),
                         ("by_scene_type", "Per difficulty"), ("by_box_overlap", "Box-overlap diagnostic")):
        lines += ["", "## " + title, ""] + group_table(raw[field], corrected[field])
    lines += ["", "## Additional distance diagnostics", "",
              "| Metric (valid predictions unless stated) | Raw test | Corrected test |", "|---|---:|---:|"]
    labels = {
        "mean_absolute_error_m": "Mean absolute error (m)",
        "median_signed_error_m": "Median signed error, prediction minus reference (m)",
        "median_prediction_reference_ratio": "Median prediction/reference ratio",
        "errors_at_least_half_meter": "Errors >= 0.5 m",
        "relative_errors_above_50_percent": "Relative errors > 50%",
        "overestimates": "Overestimates",
        "underestimates": "Underestimates",
        "joint_distance_and_iou_hits": "Within 10% AND box IoU >= 0.5 (count)",
        "joint_distance_and_iou_percent": "Within 10% AND box IoU >= 0.5 (% of all test targets)",
    }
    for key, label in labels.items():
        a, b = raw["diagnostics"][key], corrected["diagnostics"][key]
        digits = 0 if key in ("errors_at_least_half_meter", "relative_errors_above_50_percent",
                              "overestimates", "underestimates", "joint_distance_and_iou_hits") else 3
        lines.append(f"| {label} | {fmt(a, digits)} | {fmt(b, digits)} |")
    lines += ["", "## Test failure accounting", "", "| Status | Raw count | Corrected count |", "|---|---:|---:|"]
    for status in sorted(set(raw["diagnostics"]["status_counts"]) | set(corrected["diagnostics"]["status_counts"])):
        lines.append(f"| {status} | {raw['diagnostics']['status_counts'].get(status, 0)} "
                     f"| {corrected['diagnostics']['status_counts'].get(status, 0)} |")
    return lines


def render_comparison(experiment):
    split = experiment["split"]
    lines = ["# Raw versus scale-corrected benchmark comparison", "",
             f"Both columns evaluate the SAME {split['test_count']} held-out targets, including every failed prediction.",
             f"The {split['calibration_count']} calibration scenes are excluded from BOTH columns.",
             "Median errors exclude cases without a valid distance; all-target fractions include them.",
             "The original full 40-scene score is not the raw comparator for this experiment.", ""]
    return "\n".join(lines + comparison_sections(experiment) + [""])


def render_report(experiment):
    split, factors = experiment["split"], experiment["scale_factors"]
    raw, corrected = experiment["raw_test_results"], experiment["corrected_test_results"]
    provenance = experiment.get("provenance", {})
    lines = [
        "# Phase-one scale-corrected benchmark report", "",
        f"Source: {split['source_count']} saved benchmark predictions. Calibration: {split['calibration_count']} scenes. "
        f"Held-out test: {split['test_count']} scenes.",
        "This experiment is post-processing of the saved predictions. No model weights or inference code changed,",
        "and no inference was rerun. Only test-set front-surface distances are multiplied by fitted scales.", "",
        "## Split and calibration protocol", "",
        f"- Seed: {split['seed']}; two valid calibration scenes per sensor when available.",
        "- Fixed sensor iteration order: kv1, kv2, realsense, xtion.",
        "- Sort eligible candidates by scene_id, then use Python random.Random(seed).sample in that order.",
        "- Eligibility requires an ok prediction with finite positive distance. Do not filter by error, confidence, IoU, category, or difficulty.",
        "- Every unselected scene goes to the test set, including every no_detection scene.",
        "- Per-sensor factor = median(reference_distance / predicted_distance) using only that sensor's calibration scenes.",
        "- With fewer than two calibration samples for a sensor, use the global median of all calibration ratios.",
        "- No calibration-set corrected distances or corrected accuracy metrics are calculated or reported.",
        "- Raw-versus-corrected comparisons use the identical held-out targets; the raw 40-scene benchmark is preserved separately.", "",
        "| Sensor | Calibration count | Test count | Scale | Global fallback? |", "|---|---:|---:|---:|---|",
    ]
    for sensor, entry in factors["per_sensor"].items():
        lines.append(f"| {sensor} | {entry['calibration_count']} | {split['test_counts_by_sensor'].get(sensor, 0)} "
                     f"| {entry['scale_factor']:.9f} | {'yes' if entry['used_global_fallback'] else 'no'} |")
    lines += ["", f"Global median fallback value: **{factors['global_fallback_value']:.9f}**.",
              "Sensors using fallback: **" + (", ".join(factors["fallback_sensors"]) or "none") + "**.", "",
              "## Exact calibration samples", "",
              "These are fitting inputs only. The ratio column is not a corrected prediction or an evaluation metric.", "",
              "| Scene ID | Sensor | Reference m | Raw prediction m | Reference / prediction |",
              "|---|---|---:|---:|---:|"]
    for s in factors["calibration_samples"]:
        lines.append(f"| {s['scene_id']} | {s['sensor_type']} | {s['reference_distance_m']:.6f} "
                     f"| {s['predicted_distance_m']:.6f} | {s['reference_over_prediction']:.9f} |")
    lines += [""] + comparison_sections(experiment)
    lines += ["", "## Every held-out target", "",
              "| Scene ID | Query | Sensor | Difficulty | Status | Ref. m | Raw m | Corrected m | Scale | Raw abs. m | Corrected abs. m | Raw rel. | Corrected rel. |",
              "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    corrected_by_id = {r["scene_id"]: r for r in corrected}
    for row in raw:
        other = corrected_by_id[row["scene_id"]]
        valid = row["status"] == "ok"
        lines.append(f"| {row['scene_id']} | {row['object_category']} | {row['sensor_type']} | {row['scene_type']} "
                     f"| {row['status']} | {fmt(row['true_distance_m'])} "
                     f"| {fmt(row['prediction'].get('front_surface_distance_m'))} "
                     f"| {fmt(other['prediction'].get('front_surface_distance_m'))} "
                     f"| {fmt(factors['per_sensor'][row['sensor_type']]['scale_factor'], 6) if valid else 'not applied'} "
                     f"| {fmt(row['absolute_error_m'])} | {fmt(other['absolute_error_m'])} "
                     f"| {pct(100 * row['relative_error']) if valid else 'N/A'} "
                     f"| {pct(100 * other['relative_error']) if valid else 'N/A'} |")
    lines += ["", "## Preserved failures", ""]
    for row in raw:
        if row["status"] != "ok":
            lines.append(f"- {row['scene_id']} ({row['sensor_type']}, {row['object_category']}): "
                         f"{row['status']}. {row['prediction'].get('reason', 'No distance; retained in all-target denominators.')}")
    lines += [
        "", "## Interpretation and reuse", "",
        "- Factors are dimensionless and multiply camera-axis front-surface Z in meters; no offset is fitted.",
        "- Factors were fitted on only two examples per sensor here. The test subset is disjoint, but the original full benchmark had already been inspected before this experiment.",
        "- This is therefore a retrospective calibration experiment on a development dataset, not a previously unseen external validation set.",
        "- Sensor types label dataset camera families, not individual calibrated robot cameras. Saved scales are starting priors; refit using measurements from the actual camera and workspace.",
        "- Reference depth is an inset-box percentile from cleaned SUN RGB-D depth; foreground clutter, inpainting, and different mask/box sampling regions remain limitations.",
        "- Box-overlap and joint-distance diagnostics are post-hoc; no IoU filter was used to fit factors or drop test scenes.",
        "- Scaling a distance cannot repair a wrong detection or missing detection. Improved distance scores alone do not establish grasp-position accuracy.",
        "- Corrected result records alter only prediction.front_surface_distance_m and derived distance-error fields. Their position_camera_m, masks/boxes, confidence, and runtime fields still describe the ORIGINAL inference.",
        "- No scale was applied to calibration records, original RGB/depth data, reference distances, camera intrinsics, or original model outputs on disk.", "",
        "## Reproducibility artifacts", "",
        "- data/evaluation-corrected/scale_factors.json: factors, global fallback, fallback sensors, exact calibration IDs, input ratios, seed, source hash, and original model revisions.",
        "- data/evaluation-corrected/split.json: exact calibration/test IDs, selection algorithm, counts, and retained failure IDs.",
        "- data/evaluation-corrected/results_raw_test.json and results_corrected_test.json: paired held-out records.",
        "- data/evaluation-corrected/summary.json and comparison.csv: all aggregate raw/corrected metrics and numeric differences.",
        "- data/evaluation-corrected/provenance.json: hashes of the original benchmark and inference files.",
        "- docs/benchmark-comparison-corrected.md: standalone raw-versus-corrected comparison tables.", "",
        f"Source results SHA-256: `{provenance.get('source_results_sha256', 'not supplied')}`.", "",
        "The command refuses to overwrite existing experiment artifacts. To reproduce in fresh paths:", "",
        "```bash",
        "source ~/.local/share/spatialsense/venv/bin/activate",
        "python scale_correction.py --seed 42 --output data/evaluation-corrected-repeat --report docs/repeat/benchmark-report-corrected.md",
        "python -m pytest tests -q",
        "```", "",
        "The original benchmark runtime/settings below are provenance, not a new inference run:", "",
        "```json", json.dumps(provenance.get("original_runtime", {}), indent=2), "```", "",
    ]
    return "\n".join(lines)

