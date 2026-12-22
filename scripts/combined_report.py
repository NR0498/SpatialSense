"""Render the mixed SUN RGB-D / REAL275 benchmark from saved, unchanged results."""
import csv
import json
from pathlib import Path
import numpy as np
from evaluate import summarize
from perception.dataset_real275 import sha256, write_json
from scripts.benchmark_report import validate_saved_results, result_table, distance_diagnostics


def metric_table(groups):
    lines = [
        "| Group | Targets | Valid | Median abs. error m | Median rel. error | Within 10% (all) | Within 10% (valid) |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    def number(value, multiplier=1, suffix=""):
        return "N/A" if value is None else f"{value * multiplier:.3f}" + suffix
    for label, m in groups.items():
        lines.append(f'| {label} | {m["targets"]} | {m["valid_predictions"]} | '
                     f'{number(m["median_absolute_error_m"])} | {number(m["median_relative_error"], 100, "%")} | '
                     f'{number(m["percent_within_10"], suffix="%")} | {number(m["percent_within_10_valid_only"], suffix="%")} |')
    return lines


def main():
    root = Path("data/evaluation-combined")
    dataset = Path("data/combined-processed")
    results = json.loads((root / "results.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    with (dataset / "ground_truth.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    validate_saved_results(results, rows, summary)
    original = json.loads(Path("data/evaluation/results.json").read_text())
    rerun = [r for r in results if r["source_dataset"] == "sunrgbd"]
    comparison = []
    before = {r["scene_id"]: r for r in original}
    for r in rerun:
        old = before[r["scene_id"]]
        old_z = old["prediction"].get("front_surface_distance_m")
        new_z = r["prediction"].get("front_surface_distance_m")
        comparison.append(dict(scene_id=r["scene_id"], status_unchanged=r["status"] == old["status"],
                               distance_delta_m=None if old_z is None or new_z is None else new_z-old_z))
    real_rows = [r for r in rows if r["source_dataset"] == "real275"]
    # Supplemental same-definition diagnostic; original pose-Z metrics stay primary.
    surface_diagnostic = []
    row_by_id = {r["scene_id"]: r for r in real_rows}
    for r in results:
        if r["source_dataset"] != "real275":
            continue
        row = row_by_id[r["scene_id"]]
        if not row["box_depth_p10_m"]:
            continue
        truth = float(row["box_depth_p10_m"])
        item = dict(r, true_distance_m=truth)
        if r["status"] == "ok":
            item["absolute_error_m"] = abs(r["prediction"]["front_surface_distance_m"] - truth)
            item["relative_error"] = item["absolute_error_m"] / truth
        surface_diagnostic.append(item)
    audit = dict(original_sun_rerun=comparison,
                 real275_pose_minus_box_p10_median=float(np.median([
                     float(r["true_distance_m"]) - float(r["box_depth_p10_m"]) for r in real_rows
                     if r["box_depth_p10_m"]])),
                 real275_same_definition_diagnostic=summarize(surface_diagnostic),
                 overall_diagnostics=distance_diagnostics(results),
                 real275_diagnostics=distance_diagnostics([r for r in results if r["source_dataset"] == "real275"]))
    write_json(root / "diagnostics.json", audit)
    protected = json.loads(Path("data/evaluation-corrected/provenance.json").read_text())["protected_source_sha256"]
    for path, expected in protected.items():
        archived = {
            "evaluate.py": "docs/archive/evaluate-before-real275.py",
            "perception/localize.py": "docs/archive/localize-before-external-depth.py",
        }
        checked = archived.get(path, path)
        if sha256(checked) != expected:
            raise ValueError("Protected previous experiment changed: " + path)
    source_paths = ["evaluate.py", "perception/dataset_real275.py", "scripts/combined_report.py"] + [
        str(p) for p in Path("perception").glob("*.py") if p.name != "dataset_real275.py"]
    write_json(root / "provenance.json", dict(
        dataset_manifest_sha256=sha256(dataset / "manifest.json"),
        ground_truth_sha256=sha256(dataset / "ground_truth.csv"),
        results_sha256=sha256(root / "results.json"),
        summary_sha256=sha256(root / "summary.json"),
        code_sha256={p: sha256(p) for p in source_paths},
        original_results_sha256=sha256("data/evaluation/results.json"),
        earlier_experiment_protected_hashes_verified=True, scale_correction_applied=False,
        runtime=summary["runtime"]))
    lines = ["# Phase-one combined benchmark report", "",
             "Re-ran the unchanged RGB-only SpatialSense pipeline on 40 SUN RGB-D targets plus 18 REAL275 frames.",
             "Original weights and thresholds; no scale correction or fine-tuning. All 58 selected targets remain in the report.", "",
             "## Reference definitions", "",
             "SUN RGB-D uses the 10th percentile of measured depth inside a 5% inset annotation box.",
             "All selected REAL275 targets use camera-frame object-origin Z from the supplied gt_RTs pose matrices.",
             "The model predicts front-surface Z. Object-origin Z and front-surface Z differ; pooled errors therefore mix definitions.",
             "Use the source breakdown to interpret this experiment. Near means reference Z <1 m; far means >=1 m.", "",
             "## Primary results", ""] + metric_table({"Overall": summary["overall"]})
    lines += ["", "Failures count against within-10% over all targets. Medians and the valid-only percentage use finite predictions.",
              "A valid prediction can still identify the wrong object; box IoU is included as a diagnostic.", "",
              "## By source dataset", ""] + metric_table(summary["by_source_dataset"])
    lines += ["", "## Near/far breakdown", ""] + metric_table(summary["by_distance_bucket"])
    cross = {f"{source} / {bucket}": metrics
             for source, groups in summary["by_source_dataset_and_distance_bucket"].items()
             for bucket, metrics in groups.items()}
    lines += ["", "## Source and distance together", ""] + metric_table(cross)
    for field, title in [("object_category", "Category"), ("sensor_type", "Sensor"), ("scene_type", "Difficulty"),
                         ("distance_reference", "Reference method")]:
        lines += ["", f"## {title} breakdown", ""] + metric_table(summary["by_" + field])
    lines += ["", "## REAL275 interpretation", "",
              "All 18 REAL275 frames produced a distance, but none was within 10% of its pose-Z reference.",
              f'The median pose-Z minus measured box-p10 difference is {audit["real275_pose_minus_box_p10_median"]:.3f} m.',
              "For context, rescoring the same saved REAL275 predictions against measured box p10 gives:", ""] + metric_table({
                  "REAL275 / measured box p10 (diagnostic only)": audit["real275_same_definition_diagnostic"]})
    lines += ["", "This diagnostic changes only the reference definition. It is not a calibrated result or a replacement for the requested pose-Z benchmark.",
              "Frame selection used ground truth and seed 42 before inference. Six targets per category span 0.656-1.353 m.",
              "These are correlated views of five physical capture scenes, not 18 independent workspaces.",
              "The official bottle class includes a purple-topped cylindrical container partially occluded by a can in three selected views; the supplied class label is retained.",
              "All selected scenes were visually reviewed as hard because of tabletop clutter; two targets also touch an image boundary.",
              "Scene 6 supplies no unique-category candidates under the single-target-per-query selection rule; duplicate-category exclusions are logged.", "",
              "## Preservation of the original benchmark", "",
              f'All SUN statuses unchanged: {all(r["status_unchanged"] for r in comparison)}.',
              f'Maximum SUN distance difference on rerun: {max(abs(r["distance_delta_m"]) for r in comparison if r["distance_delta_m"] is not None):.9f} m.',
              "The original and corrected benchmark directories remain unchanged. The evaluator version used by the previous correction experiment is archived with its original hash.", "",
              "## Every target", ""] + result_table(results)
    lines += ["", "## Format verification and reproducibility", "",
              "Actual local input: data/real_test/ and data/gts/real_test/, already extracted. gts/val is not used.",
              "All 2,754 frames were inspected and decoded independently; all used uint16 millimeters. The RGB byte-encoding path is covered by tests.",
              "Sample pickle keys: gt_RTs and image_path; no boxes or class IDs. Instance-mask boxes use zero-based, exclusive xyxy coordinates.",
              "Pose rows follow sorted visible instance IDs before filtering classes, matching the official loader. Invalid/missing poses fall back to inset-box depth p10 with a logged reason.",
              "Fixed intrinsics: fx=591.0125, fy=590.16775, cx=322.525, cy=244.11084; 640x480; zero-based pixels.",
              "Official sources: [loader and depth encoding](https://github.com/hughw19/NOCS_CVPR2019/blob/master/dataset.py), "
              "[intrinsics and class mapping](https://github.com/hughw19/NOCS_CVPR2019/blob/master/detect_eval.py), "
              "[pose units and boxes](https://github.com/hughw19/NOCS_CVPR2019/blob/master/utils.py).", "",
              "Artifacts: data/real275-processed/{inspection.json,frame_decoding_log.json,candidate_exclusions.json,candidates.json,manifest.json,ground_truth.csv,preview-1.jpg,preview-2.jpg,preview-3.jpg}.",
              "Combined input: data/combined-processed/ground_truth.csv. Results: data/evaluation-combined/{results.json,summary.json,diagnostics.json,provenance.json}.", "",
              chr(96)*3 + "bash",
              "python -m perception.dataset_real275 inspect",
              "# Build once into a fresh folder:",
              "python -m perception.dataset_real275 build --count 18 --seed 42",
              "python -m perception.dataset_real275 review --review-file docs/real275-preview-review.json",
              "python -m perception.dataset_real275 combine",
              "SPATIALSENSE_OFFLINE=1 python evaluate.py --dataset data/combined-processed --output data/evaluation-combined",
              "python -m scripts.combined_report",
              "python -m pytest tests -q",
              chr(96)*3, "", "Build/combine/evaluation refuse to overwrite existing exports. Use fresh --output paths for another run.", ""]
    text = "\n".join(lines)
    Path("docs/benchmark-report-combined.md").write_text(text, encoding="utf-8")
    (root / "report.md").write_text(text, encoding="utf-8")
    print(json.dumps({"by_source": summary["by_source_dataset"], "by_distance": summary["by_distance_bucket"],
                      "real_diagnostic": audit["real275_same_definition_diagnostic"]}, indent=2))


if __name__ == "__main__":
    main()

