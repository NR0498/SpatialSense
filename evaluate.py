"""Evaluate RGB-only SpatialSense against reviewed local distance references."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import platform
import time
import numpy as np
from PIL import Image
from perception.localize import locate_object
from perception.runtime import model_manifest


def summarize(results):
    valid = [r for r in results if r["status"] == "ok"]
    within = sum(r["relative_error"] <= 0.1 + 1e-12 for r in valid)
    return {
        "targets": len(results), "valid_predictions": len(valid),
        "coverage_percent": 100 * len(valid) / len(results) if results else 0.0,
        "median_absolute_error_m": float(np.median([r["absolute_error_m"] for r in valid])) if valid else None,
        "median_relative_error": float(np.median([r["relative_error"] for r in valid])) if valid else None,
        "percent_within_10": 100 * within / len(results) if results else 0.0,
        "percent_within_10_valid_only": 100 * within / len(valid) if valid else None,
    }


def box_iou(a, b):
    if a is None:
        return None
    a, b = np.asarray(a, float), np.asarray(b, float)
    intersection = np.prod(np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])))
    union = np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - intersection
    return float(intersection / union) if union > 0 else 0.0


def evaluate_rows(rows, dataset_root, *, locator=locate_object):
    results = []
    root = Path(dataset_root).resolve()
    for row in rows:
        truth = float(row["true_distance_m"])
        if not np.isfinite(truth) or truth <= 0:
            raise ValueError("Ground truth must contain positive finite distances")
        image_path = (root / row["image_path"]).resolve()
        if not image_path.is_relative_to(root):
            raise ValueError("Image path escapes the processed dataset root")
        with Image.open(image_path) as source:
            image = np.asarray(source.convert("RGB"))
        intrinsics = {key: float(row[key]) for key in ("fx", "fy", "cx", "cy")}
        intrinsics["pixel_origin"] = int(row.get("pixel_origin", 1))
        start = time.perf_counter()
        try:
            prediction = locator(image, row["object_category"], intrinsics=intrinsics)
        except (RuntimeError, OSError) as exc:
            prediction = {"status": "inference_error", "reason": str(exc)}
        result = {key: row[key] for key in ("scene_id", "object_category", "sensor_type", "scene_type")}
        if row.get("source_dataset"):
            result["source_dataset"] = row["source_dataset"]
            result["distance_bucket"] = "near" if truth < 1.0 else "far"
            result["distance_reference"] = row.get("distance_reference") or "box_depth_p10"
        result.update(true_distance_m=truth, status=prediction["status"],
                      prediction=prediction, elapsed_seconds=time.perf_counter() - start,
                      absolute_error_m=None, relative_error=None,
                      box_iou=box_iou(prediction.get("box_xyxy"),
                                     [float(row[k]) for k in ("x1", "y1", "x2", "y2")]))
        if prediction["status"] == "ok":
            estimate = prediction.get("front_surface_distance_m")
            if estimate is None or not np.isfinite(estimate) or estimate <= 0:
                result["status"] = "invalid_prediction"
            else:
                result["absolute_error_m"] = abs(float(estimate) - truth)
                result["relative_error"] = result["absolute_error_m"] / truth
        results.append(result)
        print(f'{len(results)}/{len(rows)} {row["scene_id"]}: {result["status"]}', flush=True)
    return results


def report(results):
    output = {"overall": summarize(results)}
    fields = ["object_category", "sensor_type", "scene_type"]
    fields += [key for key in ("source_dataset", "distance_bucket", "distance_reference")
               if results and all(key in result for result in results)]
    for field in fields:
        groups = defaultdict(list)
        for result in results:
            groups[result[field]].append(result)
        output["by_" + field] = {key: summarize(value) for key, value in sorted(groups.items())}
    if results and all("source_dataset" in r and "distance_bucket" in r for r in results):
        output["by_source_dataset_and_distance_bucket"] = {
            source: {bucket: summarize([r for r in results if r["source_dataset"] == source and r["distance_bucket"] == bucket])
                     for bucket in ("near", "far")}
            for source in sorted({r["source_dataset"] for r in results})}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/sunrgbd-processed"))
    parser.add_argument("--output", type=Path, default=Path("data/evaluation"))
    args = parser.parse_args()
    manifest = json.loads((args.dataset / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("state") != "approved":
        raise ValueError("Dataset previews must be approved before evaluation")
    if args.output.exists():
        raise FileExistsError("Choose a fresh evaluation output directory")
    with (args.dataset / "ground_truth.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Ground-truth table is empty")
    import torch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    results = evaluate_rows(rows, args.dataset)
    summary = report(results)
    import transformers
    summary["runtime"] = {
        "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__, "models": model_manifest(),
        "cuda_available": torch.cuda.is_available(),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
        "elapsed_seconds": sum(r["elapsed_seconds"] for r in results),
        "box_threshold": 0.35, "text_threshold": 0.25, "depth_percentile": 10,
    }
    args.output.mkdir(parents=True)
    (args.output / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    lines = ["# Phase-one distance benchmark", "",
             "Reference: 10th-percentile camera-axis depth inside an inset annotation box.",
             "Prediction: 10th-percentile depth inside the predicted SAM mask.",
             "This is a box-based depth reference, not exact object-surface ground truth.", "",
             "Failures count as unsuccessful in the primary percentage within 10%.",
             "Median errors are computed only over valid predictions.", "",
             "```json", json.dumps(summary, indent=2), "```", ""]
    if any(r.get("distance_reference") == "gt_translation_z" for r in results):
        lines[2:5] = [
            "References: SUN RGB-D uses inset-box depth p10; REAL275 uses object-origin pose Z where valid.",
            "Prediction: front-surface depth p10 in the predicted SAM mask.",
            "Pooled metrics mix reference definitions; use the per-source breakdown for interpretation.",
            "Distance buckets use reference Z: near <1 m; far >=1 m. No scale correction applied."]
    (args.output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary["overall"], indent=2))


if __name__ == "__main__":
    main()
