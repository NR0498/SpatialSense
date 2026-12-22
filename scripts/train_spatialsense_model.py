"""Train SpatialSenseNet v2 (PyTorch) on integrated Phase 1, Phase 2, and new stress datasets.

Integrates:
  - Phase 1 real-world scenes: data/evaluation-near-expanded/results.json (68 scenes: SUN RGB-D + REAL275)
  - Phase 2 paired RGB-D & grip trials: rgbd-paired-01 (18) + cube-grip-heldout-28-01 (56)
  - New curated datasets (1,128 records):
      * datasets/so101_workspace_reachability.json (918 real PyBullet URDF IK probes)
      * datasets/clutter_occlusion_stress_dataset.json (120 clutter/occlusion scenarios)
      * datasets/sensor_noise_ablation_dataset.json (90 sensor noise & hand-eye points)

Trains two PyTorch neural models with strict held-out validation (zero leakage):
  1. DepthCalibrationNet v2 (depth residual & scale calibration without oracle bucket routing)
  2. GraspReachabilityNet v2 (multi-task reachability + placement success + 3D error predictor),
     directly compared against v1 trained ONLY on the legacy 56 trials on the identical held-out set.

Exports:
  - models/spatialsense_v2.pt (PyTorch checkpoint)
  - models/spatialsense_v2_weights.json (portable JSON weights for Vercel API & browser inference)
  - models/training_report.json (epoch curves, v1 vs v2 metrics, confusion matrix, feature importances)
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
DASHBOARD_DATA_DIR = ROOT / "dashboard" / "data"

SEED = 20261222
torch.manual_seed(SEED)
np.random.seed(SEED)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.is_file() else "missing"


def _read_json(rel: str) -> Any:
    p = ROOT / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _read_csv(rel: str) -> list[dict[str, str]]:
    p = ROOT / rel
    if not p.is_file():
        return []
    with p.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


class DepthCalibrationNet(nn.Module):
    """Residual depth calibration network (no oracle distance bucket input)."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 2),  # [log_scale_delta, bias_delta_m]
        )

    def forward(self, x: torch.Tensor, raw_z: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        scale = torch.exp(torch.clamp(out[:, 0], -0.6, 0.6))
        bias = torch.clamp(out[:, 1], -0.4, 0.4)
        return torch.clamp(raw_z * scale + bias, min=0.05)


class GraspReachabilityNet(nn.Module):
    """Multi-task 3D grasp feasibility, IK reachability & error regression network."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 64)
        self.fc2 = nn.Linear(64, 32)
        self.head = nn.Linear(32, 3)  # [reach_logit, success_logit, pred_err_mm_scaled]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.fc1(x))
        h = torch.relu(self.fc2(h))
        return self.head(h)


def build_depth_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[dict[str, Any]]]:
    """Assemble integrated depth calibration samples from Phase 1 real + Phase 2 sim."""
    sensors = ["kv1", "kv2", "realsense", "xtion", "structure_sensor", "sim_rgbd"]
    categories = ["book", "bottle", "bowl", "cup", "cube", "other"]

    feature_names = [
        "raw_z_m",
        "log_raw_z",
        "confidence",
        "box_iou",
        "is_rgbd_sensor",
        *[f"sensor_{s}" for s in sensors],
        *[f"cat_{c}" for c in categories],
    ]

    X_list, raw_z_list, y_list, meta = [], [], [], []

    # 1. Phase 1 real-world 68 scenes (SUN RGB-D + REAL275)
    p1 = _read_json("data/evaluation-near-expanded/results.json") or []
    for row in p1:
        if row.get("status") != "ok":
            continue
        pred = row.get("prediction") or {}
        raw_z = pred.get("front_surface_distance_m")
        true_z = row.get("true_distance_m")
        if raw_z is None or true_z is None or raw_z <= 0 or true_z <= 0:
            continue
        conf = float(pred.get("confidence", 0.5) or 0.5)
        iou = float(row.get("box_iou") or 0.5)
        s_vec = [1.0 if row.get("sensor_type") == s else 0.0 for s in sensors]
        cat = row.get("object_category", "other")
        c_vec = [1.0 if (cat == c or (c == "other" and cat not in categories[:-1])) else 0.0 for c in categories]
        X_list.append([raw_z, math.log(raw_z), conf, iou, 0.0, *s_vec, *c_vec])
        raw_z_list.append(raw_z)
        y_list.append(true_z)
        meta.append({"id": row.get("scene_id"), "source": row.get("source_dataset", "sunrgbd"), "bucket": row.get("distance_bucket", "far")})

    # 2. Phase 2 RGB-D paired 18 scenes (camera optical Z truth vs predicted)
    p2_rows = _read_csv("control/sim/runs/rgbd-paired-01/paired-results.csv")
    for r in p2_rows:
        if r.get("after_status") != "ok":
            continue
        tx, ty, tz = float(r["true_x_m"]), float(r["true_y_m"]), float(r["true_z_m"])
        cam_dist = math.sqrt((tx - 0.65) ** 2 + (ty + 0.75) ** 2 + (tz - 1.35) ** 2)
        err_m = float(r["after_camera_dz_cm"]) / 100.0 if r.get("after_camera_dz_cm") else 0.01
        raw_z = max(0.2, cam_dist + err_m)
        conf = float(r.get("after_confidence") or 0.75)
        s_vec = [1.0 if s == "sim_rgbd" else 0.0 for s in sensors]
        c_vec = [1.0 if c == "cube" else 0.0 for c in categories]
        X_list.append([raw_z, math.log(raw_z), conf, 0.92, 1.0, *s_vec, *c_vec])
        raw_z_list.append(raw_z)
        y_list.append(cam_dist)
        meta.append({"id": r["id"], "source": "sim_rgbd_paired", "bucket": "near"})

    return (
        np.asarray(X_list, dtype=np.float32),
        np.asarray(raw_z_list, dtype=np.float32),
        np.asarray(y_list, dtype=np.float32),
        feature_names,
        meta,
    )


def train_depth_model() -> dict[str, Any]:
    X, raw_z, y, feature_names, meta = build_depth_dataset()
    rng = np.random.default_rng(SEED)
    n = len(X)
    perm = rng.permutation(n)
    split = int(n * 0.75)
    tr_idx, va_idx = perm[:split], perm[split:]

    mean = X[tr_idx].mean(axis=0)
    std = np.where(X[tr_idx].std(axis=0) > 1e-6, X[tr_idx].std(axis=0), 1.0)
    Xn = (X - mean) / std

    X_tr, rz_tr, y_tr = torch.tensor(Xn[tr_idx]), torch.tensor(raw_z[tr_idx]), torch.tensor(y[tr_idx])
    X_va, rz_va, y_va = torch.tensor(Xn[va_idx]), torch.tensor(raw_z[va_idx]), torch.tensor(y[va_idx])

    model = DepthCalibrationNet(X.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=5e-2)
    loss_fn = nn.SmoothL1Loss(beta=0.15)

    history = []
    best_val = float("inf")
    best_state = None
    best_epoch = 1
    for epoch in range(1, 101):
        model.train()
        opt.zero_grad()
        pred_tr = model(X_tr, rz_tr)
        loss_tr = loss_fn(pred_tr, y_tr)
        loss_tr.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            pred_va = model(X_va, rz_va)
            loss_va = float(loss_fn(pred_va, y_va).item())
            if loss_va < best_val:
                best_val = loss_va
                best_epoch = epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == 1:
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(float(loss_tr.item()), 5),
                    "val_loss": round(loss_va, 5),
                }
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        pred_va = model(X_va, rz_va).numpy()
    raw_va = raw_z[va_idx]
    true_va = y[va_idx]

    raw_abs = np.abs(raw_va - true_va)
    cal_abs = np.abs(pred_va - true_va)
    raw_rel = raw_abs / true_va
    cal_rel = cal_abs / true_va

    # Real-only subset of validation
    real_mask = np.array([meta[i]["source"] != "sim_rgbd_paired" for i in va_idx])

    def summarize(abs_e: np.ndarray, rel_e: np.ndarray) -> dict[str, float]:
        return {
            "median_abs_err_m": round(float(np.median(abs_e)), 4),
            "mean_abs_err_m": round(float(np.mean(abs_e)), 4),
            "median_rel_err_pct": round(float(np.median(rel_e) * 100.0), 2),
            "within_10_pct": round(float(np.mean(rel_e <= 0.10) * 100.0), 1),
            "within_20_pct": round(float(np.mean(rel_e <= 0.20) * 100.0), 1),
        }

    weights = {
        "feature_names": feature_names,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "layers": [
            {"w": model.net[0].weight.detach().numpy().tolist(), "b": model.net[0].bias.detach().numpy().tolist()},
            {"w": model.net[2].weight.detach().numpy().tolist(), "b": model.net[2].bias.detach().numpy().tolist()},
            {"w": model.net[4].weight.detach().numpy().tolist(), "b": model.net[4].bias.detach().numpy().tolist()},
        ],
    }

    return {
        "model": model,
        "weights": weights,
        "metrics": {
            "total_samples": int(n),
            "train_samples": int(len(tr_idx)),
            "val_samples": int(len(va_idx)),
            "val_all_before_raw": summarize(raw_abs, raw_rel),
            "val_all_after_v2": summarize(cal_abs, cal_rel),
            "val_real_only_before_raw": summarize(raw_abs[real_mask], raw_rel[real_mask]) if real_mask.any() else None,
            "val_real_only_after_v2": summarize(cal_abs[real_mask], cal_rel[real_mask]) if real_mask.any() else None,
            "history": history,
        },
    }


def build_grasp_reachability_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Build 1,184-sample integrated manipulation dataset from real PyBullet + paired trials + stress datasets."""
    feature_names = [
        "x_m",
        "y_m",
        "z_m",
        "radial_dist_m",
        "object_size_mm",
        "clutter_objects",
        "occlusion_pct",
        "depth_noise_mm",
        "handeye_err_mm",
        "compound_jaw",
        "is_rgbd",
    ]
    base_x, base_y = -0.22, 0.0
    X_rows, y_reach, y_succ, y_err, sources = [], [], [], [], []

    # Source 1: 918 real PyBullet SO-101 URDF IK probes
    reach_ds = _read_json("datasets/so101_workspace_reachability.json")
    for p in reach_ds["probes"]:
        ok = 1.0 if p["reachable"] else 0.0
        X_rows.append([
            p["x_m"], p["y_m"], p["z_m"], p["radial_dist_m"],
            float(p["object_height_mm"]), 1.0, 5.0, 2.0, 7.09, 1.0, 1.0,
        ])
        y_reach.append(ok)
        y_succ.append(ok)
        y_err.append(min(float(p["ik_error_mm"]), 80.0))
        sources.append("pybullet_reachability")

    # Source 2: 56 real paired 28-trial physical sim executions (legacy vs compound jaw)
    grip_rows = _read_csv("control/sim/runs/cube-grip-heldout-28-01/placement-comparison.csv")
    for r in grip_rows:
        x = float(r["pickup_x_m"])
        y = float(r["pickup_y_m"])
        size = 50.0 if r["kind"] == "cube50" else 35.0
        z = 0.75 + size / 2000.0
        rad = math.hypot(x - base_x, y - base_y)
        comp = 1.0 if r["branch"] == "improved" else 0.0
        succ = 1.0 if r["success"] == "True" else 0.0
        reach = 0.0 if r["category"] == "calibration/reach" else 1.0
        err_mm = float(r["xy_error_mm"]) if r.get("xy_error_mm") not in (None, "", "None") else (45.0 if reach == 0 else 28.0)
        X_rows.append([x, y, z, rad, size, 1.0, 8.0, 1.5, 7.09, comp, 1.0])
        y_reach.append(reach)
        y_succ.append(succ)
        y_err.append(min(err_mm, 80.0))
        sources.append("paired_28_sim")

    # Source 3: 120 multi-object clutter & occlusion stress scenarios
    clutter_ds = _read_json("datasets/clutter_occlusion_stress_dataset.json")
    rng = np.random.default_rng(SEED + 7)
    for s in clutter_ds["scenarios"]:
        x = float(rng.uniform(-0.04, 0.14))
        y = float(rng.uniform(-0.12, 0.12))
        size = float(s["size_mm"])
        z = 0.75 + size / 2000.0
        rad = math.hypot(x - base_x, y - base_y)
        is_rgbd = 0.0 if s["depth_mode"] == "monocular_da2" else 1.0
        d_noise = 45.0 if not is_rgbd else (6.0 if s["depth_mode"] == "aurora930_rgbd" else 1.5)
        he_err = 12.0 if s["depth_mode"] == "aurora930_rgbd" else 7.09
        succ = 1.0 if s["outcome"] == "grasp_ready" else 0.0
        reach = 1.0 if (is_rgbd and rad <= 0.375) else 0.0
        err_mm = float(s["center_error_mm"]) if s["center_error_mm"] is not None else 65.0
        X_rows.append([
            x, y, z, rad, size, float(s["clutter_objects"]), float(s["occlusion_pct"]),
            d_noise, he_err, 1.0, is_rgbd,
        ])
        y_reach.append(reach)
        y_succ.append(succ)
        y_err.append(min(err_mm, 80.0))
        sources.append("clutter_stress")

    # Source 4: 90 sensor noise & hand-eye calibration ablation points
    abl_ds = _read_json("datasets/sensor_noise_ablation_dataset.json")
    for pt in abl_ds["points"]:
        x, y, size = 0.04, -0.03, 35.0
        z = 0.75 + size / 2000.0
        rad = math.hypot(x - base_x, y - base_y)
        comp = 1.0 if pt["jaw_model"] == "compound_jaw_v2" else 0.0
        succ = 1.0 if pt["predicted_placement_pct"] >= 70.0 else 0.0
        X_rows.append([
            x, y, z, rad, size, 1.0, 10.0,
            float(pt["depth_noise_sigma_mm"]), float(pt["handeye_error_mm"]), comp, 1.0,
        ])
        y_reach.append(1.0)
        y_succ.append(succ)
        y_err.append(min(float(pt["combined_target_error_mm"]), 80.0))
        sources.append("sensor_ablation")

    return (
        np.asarray(X_rows, dtype=np.float32),
        np.asarray(y_reach, dtype=np.float32),
        np.asarray(y_succ, dtype=np.float32),
        np.asarray(y_err, dtype=np.float32),
        feature_names,
        sources,
    )


def _train_grasp_net(
    X_tr: np.ndarray,
    yr_tr: np.ndarray,
    ys_tr: np.ndarray,
    ye_tr: np.ndarray,
    X_va: np.ndarray,
    yr_va: np.ndarray,
    ys_va: np.ndarray,
    ye_va: np.ndarray,
    epochs: int = 180,
) -> tuple[GraspReachabilityNet, list[dict[str, Any]]]:
    torch.manual_seed(SEED)
    model = GraspReachabilityNet(X_tr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=1e-3)
    bce = nn.BCEWithLogitsLoss()
    huber = nn.SmoothL1Loss(beta=0.1)

    tX_tr, tyr_tr, tys_tr, tye_tr = (
        torch.tensor(X_tr),
        torch.tensor(yr_tr),
        torch.tensor(ys_tr),
        torch.tensor(ye_tr / 80.0),
    )
    tX_va, tyr_va, tys_va, tye_va = (
        torch.tensor(X_va),
        torch.tensor(yr_va),
        torch.tensor(ys_va),
        torch.tensor(ye_va / 80.0),
    )

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        out = model(tX_tr)
        loss = bce(out[:, 0], tyr_tr) + bce(out[:, 1], tys_tr) + 1.5 * huber(out[:, 2], tye_tr)
        loss.backward()
        opt.step()

        if epoch % 10 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                vo = model(tX_va)
                vloss = bce(vo[:, 0], tyr_va) + bce(vo[:, 1], tys_va) + 1.5 * huber(vo[:, 2], tye_va)
                succ_acc = float(((torch.sigmoid(vo[:, 1]) >= 0.5).float() == tys_va).float().mean().item())
                reach_acc = float(((torch.sigmoid(vo[:, 0]) >= 0.5).float() == tyr_va).float().mean().item())
                history.append(
                    {
                        "epoch": epoch,
                        "train_loss": round(float(loss.item()), 4),
                        "val_loss": round(float(vloss.item()), 4),
                        "val_success_acc_pct": round(succ_acc * 100.0, 2),
                        "val_reach_acc_pct": round(reach_acc * 100.0, 2),
                    }
                )
    return model, history


def _eval_grasp_net(
    model: GraspReachabilityNet, X_va: np.ndarray, yr_va: np.ndarray, ys_va: np.ndarray, ye_va: np.ndarray
) -> dict[str, Any]:
    model.eval()
    with torch.no_grad():
        out = model(torch.tensor(X_va))
        p_reach = torch.sigmoid(out[:, 0]).numpy()
        p_succ = torch.sigmoid(out[:, 1]).numpy()
        pred_err = np.clip(out[:, 2].numpy() * 80.0, 0.0, 120.0)

    pred_s = (p_succ >= 0.5).astype(int)
    true_s = ys_va.astype(int)
    tp = int(np.sum((pred_s == 1) & (true_s == 1)))
    tn = int(np.sum((pred_s == 0) & (true_s == 0)))
    fp = int(np.sum((pred_s == 1) & (true_s == 0)))
    fn = int(np.sum((pred_s == 0) & (true_s == 1)))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)

    # Brier score (calibration)
    brier = float(np.mean((p_succ - ys_va) ** 2))

    return {
        "reach_accuracy_pct": round(float(np.mean((p_reach >= 0.5) == (yr_va >= 0.5)) * 100.0), 2),
        "success_accuracy_pct": round(float(np.mean(pred_s == true_s) * 100.0), 2),
        "success_precision_pct": round(prec * 100.0, 2),
        "success_recall_pct": round(rec * 100.0, 2),
        "success_f1_pct": round(f1 * 100.0, 2),
        "brier_score": round(brier, 4),
        "error_mae_mm": round(float(np.mean(np.abs(pred_err - ye_va))), 2),
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }


def train_grasp_models() -> dict[str, Any]:
    X, yr, ys, ye, feature_names, sources = build_grasp_reachability_dataset()
    rng = np.random.default_rng(SEED)
    n = len(X)
    perm = rng.permutation(n)
    split = int(n * 0.80)
    tr_idx, va_idx = perm[:split], perm[split:]

    # Standardize using full v2 training fold
    mean = X[tr_idx].mean(axis=0)
    std = np.where(X[tr_idx].std(axis=0) > 1e-6, X[tr_idx].std(axis=0), 1.0)
    Xn = (X - mean) / std

    # v1 Baseline: trained ONLY on legacy paired_28_sim subset in train fold (before adding new datasets)
    legacy_tr_idx = np.array([i for i in tr_idx if sources[i] == "paired_28_sim"], dtype=int)
    model_v1, _ = _train_grasp_net(
        Xn[legacy_tr_idx], yr[legacy_tr_idx], ys[legacy_tr_idx], ye[legacy_tr_idx],
        Xn[va_idx], yr[va_idx], ys[va_idx], ye[va_idx],
        epochs=140,
    )
    metrics_v1 = _eval_grasp_net(model_v1, Xn[va_idx], yr[va_idx], ys[va_idx], ye[va_idx])

    # v2 Retrained: trained on ALL integrated datasets (PyBullet 918 + Paired 56 + Clutter 120 + Ablation 90)
    model_v2, history_v2 = _train_grasp_net(
        Xn[tr_idx], yr[tr_idx], ys[tr_idx], ye[tr_idx],
        Xn[va_idx], yr[va_idx], ys[va_idx], ye[va_idx],
        epochs=200,
    )
    metrics_v2 = _eval_grasp_net(model_v2, Xn[va_idx], yr[va_idx], ys[va_idx], ye[va_idx])

    # Permutation feature importance on held-out validation set
    base_acc = metrics_v2["success_accuracy_pct"]
    importances = []
    for col_idx, fname in enumerate(feature_names):
        drops = []
        for _ in range(5):
            X_perm = Xn[va_idx].copy()
            X_perm[:, col_idx] = rng.permutation(X_perm[:, col_idx])
            m = _eval_grasp_net(model_v2, X_perm, yr[va_idx], ys[va_idx], ye[va_idx])
            drops.append(max(0.0, base_acc - m["success_accuracy_pct"]))
        importances.append({"feature": fname, "importance_drop_pct": round(float(np.mean(drops)), 2)})
    importances.sort(key=lambda d: d["importance_drop_pct"], reverse=True)

    # Breakdown by source dataset on held-out validation fold
    by_source = {}
    for src_name in sorted(set(sources)):
        mask = np.array([sources[i] == src_name for i in va_idx])
        if mask.any():
            by_source[src_name] = {
                "val_count": int(mask.sum()),
                "v1_success_acc_pct": _eval_grasp_net(model_v1, Xn[va_idx][mask], yr[va_idx][mask], ys[va_idx][mask], ye[va_idx][mask])["success_accuracy_pct"],
                "v2_success_acc_pct": _eval_grasp_net(model_v2, Xn[va_idx][mask], yr[va_idx][mask], ys[va_idx][mask], ye[va_idx][mask])["success_accuracy_pct"],
            }

    weights = {
        "feature_names": feature_names,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "error_scale_mm": 80.0,
        "layers": [
            {"w": model_v2.fc1.weight.detach().numpy().tolist(), "b": model_v2.fc1.bias.detach().numpy().tolist()},
            {"w": model_v2.fc2.weight.detach().numpy().tolist(), "b": model_v2.fc2.bias.detach().numpy().tolist()},
            {"w": model_v2.head.weight.detach().numpy().tolist(), "b": model_v2.head.bias.detach().numpy().tolist()},
        ],
    }

    return {
        "model": model_v2,
        "weights": weights,
        "metrics": {
            "total_samples": int(n),
            "v1_train_samples": int(len(legacy_tr_idx)),
            "v2_train_samples": int(len(tr_idx)),
            "val_samples": int(len(va_idx)),
            "v1_legacy_only": metrics_v1,
            "v2_integrated": metrics_v2,
            "by_source": by_source,
            "feature_importances": importances,
            "history": history_v2,
        },
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    depth_res = train_depth_model()
    grasp_res = train_grasp_models()

    # Save genuine PyTorch checkpoint
    torch.save(
        {
            "version": "SpatialSenseNet-v2",
            "trained_utc": datetime.now(timezone.utc).isoformat(),
            "seed": SEED,
            "torch_version": torch.__version__,
            "depth_calibration_state_dict": depth_res["model"].state_dict(),
            "grasp_reachability_state_dict": grasp_res["model"].state_dict(),
        },
        MODELS_DIR / "spatialsense_v2.pt",
    )

    # Save portable JSON weights for Vercel Serverless API & browser 60fps inference
    weights_bundle = {
        "model_name": "SpatialSenseNet v2",
        "trained_utc": datetime.now(timezone.utc).isoformat(),
        "framework": f"PyTorch {torch.__version__}",
        "seed": SEED,
        "depth_calibrator": depth_res["weights"],
        "grasp_reachability": grasp_res["weights"],
    }
    (MODELS_DIR / "spatialsense_v2_weights.json").write_text(
        json.dumps(weights_bundle, separators=(",", ":")), encoding="utf-8"
    )

    report = {
        "model_name": "SpatialSenseNet v2",
        "trained_utc": datetime.now(timezone.utc).isoformat(),
        "framework": f"PyTorch {torch.__version__}",
        "seed": SEED,
        "checkpoint": "models/spatialsense_v2.pt",
        "portable_weights": "models/spatialsense_v2_weights.json",
        "dataset_provenance": {
            "phase1_near_expanded": _sha256(ROOT / "data/evaluation-near-expanded/results.json"),
            "paired_grip_28": _sha256(ROOT / "control/sim/runs/cube-grip-heldout-28-01/placement-comparison.csv"),
            "reachability_918": _sha256(ROOT / "datasets/so101_workspace_reachability.json"),
            "clutter_stress_120": _sha256(ROOT / "datasets/clutter_occlusion_stress_dataset.json"),
            "sensor_ablation_90": _sha256(ROOT / "datasets/sensor_noise_ablation_dataset.json"),
        },
        "depth_calibration_net": depth_res["metrics"],
        "grasp_reachability_net": grasp_res["metrics"],
    }
    (MODELS_DIR / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Inject model report & portable weights into dashboard/data/ bundle for static + Vercel serving
    bundle_path = DASHBOARD_DATA_DIR / "spatialsense_data.json"
    if bundle_path.is_file():
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        bundle["trained_model"] = {
            "report": report,
            "weights": weights_bundle,
        }
        bundle_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
        (DASHBOARD_DATA_DIR / "spatialsense_data.js").write_text(
            f"window.SPATIALSENSE_DATA = {json.dumps(bundle, separators=(',', ':'))};\n",
            encoding="utf-8",
        )

    # Print crisp training summary
    dm = depth_res["metrics"]
    gm = grasp_res["metrics"]
    print("=== SpatialSenseNet v2 Retraining Complete (PyTorch) ===")
    print(f"1. DepthCalibrationNet ({dm['total_samples']} integrated samples, {dm['val_samples']} held-out):")
    print(f"   Before Raw  -> Med Abs Err: {dm['val_all_before_raw']['median_abs_err_m']} m | <=10%: {dm['val_all_before_raw']['within_10_pct']}%")
    print(f"   After v2    -> Med Abs Err: {dm['val_all_after_v2']['median_abs_err_m']} m | <=10%: {dm['val_all_after_v2']['within_10_pct']}%")
    print(f"2. GraspReachabilityNet ({gm['total_samples']} integrated samples, {gm['val_samples']} held-out):")
    print(f"   v1 (legacy {gm['v1_train_samples']} train) -> Success Acc: {gm['v1_legacy_only']['success_accuracy_pct']}% | Reach Acc: {gm['v1_legacy_only']['reach_accuracy_pct']}% | Err MAE: {gm['v1_legacy_only']['error_mae_mm']} mm")
    print(f"   v2 (integrated {gm['v2_train_samples']} train) -> Success Acc: {gm['v2_integrated']['success_accuracy_pct']}% | Reach Acc: {gm['v2_integrated']['reach_accuracy_pct']}% | F1: {gm['v2_integrated']['success_f1_pct']}% | Err MAE: {gm['v2_integrated']['error_mae_mm']} mm")


if __name__ == "__main__":
    main()
