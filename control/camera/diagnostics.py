"""Raw-depth unit checks, coverage, and registration review artifacts."""
from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .aurora930 import ROOT, UNIT_EVIDENCE, RGBDFrame


def new_run_dir(kind):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return ROOT / "data/camera/aurora930" / f"{stamp}-{kind}"


def checked_roi(shape, roi=None):
    h, w = shape
    if roi is None:
        return (max(0, w // 2 - 40), max(0, h // 2 - 40), min(w, w // 2 + 41), min(h, h // 2 + 41))
    x0, y0, x1, y1 = roi
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError("ROI must be inside the image, as x0 y0 x1 y1")
    return tuple(roi)


def unit_check(raw, reference_distance_m=None, roi=None):
    x0, y0, x1, y1 = checked_roi(raw.shape, roi)
    patch = raw[y0:y1, x0:x1]
    valid = patch > 0
    result = {"sdk_documented_units": "millimeters", "sdk_meters_per_unit": 0.001,
              "roi_xyxy": [x0, y0, x1, y1], "roi_valid_fraction": float(valid.mean()),
              "reference_distance_m": reference_distance_m,
              "physical_check": "pending", "raw_roi_median": None}
    if valid.any():
        median = float(np.median(patch[valid]))
        result.update(raw_roi_median=median, roi_median_m=median * 0.001)
    if reference_distance_m is not None:
        if not np.isfinite(reference_distance_m) or reference_distance_m <= 0:
            raise ValueError("Reference distance must be positive meters")
        if valid.mean() < 0.5:
            result["physical_check"] = "insufficient_valid_depth_in_target_roi"
        else:
            tolerance = max(0.05, reference_distance_m * 0.10)
            errors = {"millimeters": abs(median * 0.001 - reference_distance_m),
                      "meters": abs(median - reference_distance_m)}
            compatible = [name for name, value in errors.items() if value <= tolerance]
            result.update(candidate_errors_m=errors, tolerance_m=tolerance,
                          physical_check="consistent_with_documented_mm" if compatible == ["millimeters"] else "failed_or_ambiguous")
    return result


def depth_edges(depth_m):
    """Only real depth discontinuities, never hole boundaries or filled depth."""
    valid = np.isfinite(depth_m) & (depth_m > 0)
    edges = np.zeros(depth_m.shape, bool)
    horizontal = valid[:, 1:] & valid[:, :-1] & (np.abs(depth_m[:, 1:] - depth_m[:, :-1]) > 0.03)
    vertical = valid[1:] & valid[:-1] & (np.abs(depth_m[1:] - depth_m[:-1]) > 0.03)
    edges[:, 1:] |= horizontal
    edges[1:] |= vertical
    return edges


def alignment_review(frame, roi=None):
    """Edge proximity is a diagnostic, not proof on an uncontrolled scene."""
    edges_rgb = cv2.Canny(cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY), 60, 140)
    edges_depth = depth_edges(frame.depth_m)
    x0, y0, x1, y1 = checked_roi(frame.depth_raw.shape, roi)
    chosen = np.zeros(edges_depth.shape, bool)
    chosen[y0:y1, x0:x1] = edges_depth[y0:y1, x0:x1]
    result = {"physical_alignment_verified": False, "status": "controlled_edge_target_review_pending",
              "depth_edge_count": int(chosen.sum()), "roi_xyxy": [x0, y0, x1, y1],
              "note": "Nearest RGB-edge distance can look good by chance in clutter; do not certify alignment from this metric alone."}
    if chosen.any() and (edges_rgb[y0:y1, x0:x1] > 0).any():
        roi_edges = np.zeros_like(edges_rgb)
        roi_edges[y0:y1, x0:x1] = edges_rgb[y0:y1, x0:x1]
        distances = cv2.distanceTransform((roi_edges == 0).astype(np.uint8), cv2.DIST_L2, 5)[chosen]
        result.update(median_nearest_rgb_edge_px=float(np.median(distances)),
                      p95_nearest_rgb_edge_px=float(np.percentile(distances, 95)))
    overlay = frame.rgb.copy()
    overlay[edges_rgb > 0] = [40, 230, 100]
    overlay[edges_depth] = [255, 50, 210]
    cv2.rectangle(overlay, (x0, y0), (x1 - 1, y1 - 1), (255, 230, 0), 1)
    return result, overlay


def frame_summary(frame: RGBDFrame, reference_distance_m=None, roi=None):
    raw = frame.depth_raw
    h, w = raw.shape
    coordinates = [(w // 2, h // 2), (w // 4, h // 2), (3 * w // 4, h // 2),
                   (w // 2, h // 4), (w // 2, 3 * h // 4)]
    values = raw[raw > 0]
    vv, uu = np.nonzero(raw > 0)
    picked = np.linspace(0, len(vv) - 1, min(5, len(vv)), dtype=int) if len(vv) else []
    result = {"raw_dtype": str(raw.dtype), "metric_dtype": str(frame.depth_m.dtype),
              "raw_shape": list(raw.shape), "valid_nonzero_fraction": float(np.mean(raw > 0)),
              "within_sdk_150_to_4000mm_fraction": float(np.mean((raw >= 150) & (raw <= 4000))),
              "above_old_python_3m_clip_fraction": float(np.mean(raw > 3000)),
              "raw_nonzero_p05_p50_p95": np.percentile(values, [5, 50, 95]).tolist() if values.size else None,
              "samples": [{"uv": [x, y], "raw": int(raw[y, x]), "meters": float(frame.depth_m[y, x]),
                           "valid": bool(raw[y, x] > 0)} for x, y in coordinates],
              "nonzero_samples": [{"uv": [int(uu[i]), int(vv[i])], "raw": int(raw[vv[i], uu[i]]),
                                   "meters": float(frame.depth_m[vv[i], uu[i]])} for i in picked],
              "unit_check": unit_check(raw, reference_distance_m, roi),
              "frame_pair": frame.info, "host_timestamp_s": frame.host_timestamp_s}
    return result


def colorize_depth(depth_m, max_m=1.5):
    scaled = np.clip(depth_m / max_m * 255, 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    rgb[~np.isfinite(depth_m) | (depth_m <= 0)] = 0
    return rgb


def save_capture(directory: Path, frame, calibration, *, reference_distance_m=None, roi=None, extra=None):
    directory.mkdir(parents=True, exist_ok=False)
    summary = frame_summary(frame, reference_distance_m, roi)
    review, overlay = alignment_review(frame, roi) if calibration["sdk_alignment_enabled"] else (
        {"physical_alignment_verified": False, "status": "unaligned_baseline"}, frame.rgb.copy())
    report = {"calibration": calibration, "projection_intrinsics": frame.intrinsics,
              "units_evidence": UNIT_EVIDENCE, "summary": summary,
              "alignment_review": review, "ready_for_localization": False,
              "optical_z_physically_verified": False,
              "readiness_reason": "Physical ruler, optical-Z/plane, and controlled edge registration checks are still required."}
    if extra:
        report.update(extra)
    Image.fromarray(frame.rgb).save(directory / "rgb.png")
    np.save(directory / "depth_raw.npy", frame.depth_raw)
    np.save(directory / "depth_m.npy", frame.depth_m)
    Image.fromarray(colorize_depth(frame.depth_m)).save(directory / "depth_preview.png")
    Image.fromarray(overlay).save(directory / "alignment_overlay.png")
    (directory / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (directory / "intrinsics.json").write_text(json.dumps(calibration, indent=2) + "\n")
    return report
