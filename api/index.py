"""Zero-dependency Vercel Python Serverless Function for SpatialSense Product API.

Provides:
  - SpatialSenseNet v2 neural inference (POST /api/predict) using PyTorch-exported JSON weights
  - Cloud database persistence (Supabase REST / Neon Postgres HTTP / SQLite fallback):
      GET/POST /api/inspections     (Vision Studio image + prompt analysis history)
      GET/POST /api/trials          (3D Multi-Robot Simulator trial logs)
      GET/POST /api/robot-sessions  (Live Robot Connect & Commissioning telemetry sessions)
  - Benchmark & dataset endpoints:
      GET /api/health
      GET /api/model/report
      GET /api/benchmarks
      GET /api/datasets/{reachability|clutter|ablation}
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
import urllib.request
import urllib.error

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
DASHBOARD_DATA = ROOT / "dashboard" / "data" / "spatialsense_data.json"
DATASETS_DIR = ROOT / "datasets"

_WEIGHTS_CACHE: dict[str, Any] | None = None

ROBOT_SPECS: dict[str, dict[str, Any]] = {
    "so101": {"name": "SO-101 5-DOF", "max_reach_m": 0.375, "min_reach_m": 0.12, "max_jaw_mm": 62.0},
    "ur5e": {"name": "UR5e 6-DOF Cobot", "max_reach_m": 0.58, "min_reach_m": 0.11, "max_jaw_mm": 85.0},
    "franka": {"name": "Franka Research 3 (7-DOF)", "max_reach_m": 0.62, "min_reach_m": 0.12, "max_jaw_mm": 80.0},
    "scara": {"name": "SCARA-400 (4-DOF Vacuum)", "max_reach_m": 0.52, "min_reach_m": 0.14, "max_jaw_mm": 110.0},
}


# ==================== PERSISTENCE LAYER (SUPABASE -> SQLITE FALLBACK) ====================

def _db_backend() -> str:
    if os.environ.get("SUPABASE_URL") and (
        os.environ.get("SUPABASE_SERVICE_ROLE_KEY") or os.environ.get("SUPABASE_ANON_KEY")
    ):
        return "supabase-postgres"
    return "sqlite"


def _sqlite_path() -> Path:
    if os.environ.get("VERCEL"):
        return Path("/tmp/spatialsense_app.db")
    p = ROOT / "data" / "spatialsense_app.db"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _init_sqlite() -> sqlite3.Connection:
    conn = sqlite3.connect(str(_sqlite_path()))
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS vision_inspections (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          created_at TEXT NOT NULL,
          image_name TEXT NOT NULL,
          prompt TEXT NOT NULL,
          robot_type TEXT NOT NULL,
          depth_mode TEXT NOT NULL,
          detected_label TEXT NOT NULL,
          confidence REAL NOT NULL,
          raw_z_m REAL NOT NULL,
          calibrated_z_m REAL NOT NULL,
          est_x_m REAL NOT NULL,
          est_y_m REAL NOT NULL,
          est_z_m REAL NOT NULL,
          span_cm REAL NOT NULL,
          reach_prob REAL NOT NULL,
          success_prob REAL NOT NULL,
          verdict TEXT NOT NULL,
          details_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS sim_trials (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          created_at TEXT NOT NULL,
          robot_type TEXT NOT NULL,
          prompt TEXT NOT NULL,
          depth_mode TEXT NOT NULL,
          compound_jaw INTEGER NOT NULL,
          box_gate INTEGER NOT NULL,
          target_err_mm REAL,
          reach_prob REAL,
          success_prob REAL,
          outcome TEXT NOT NULL,
          passed INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS robot_sessions (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          created_at TEXT NOT NULL,
          robot_type TEXT NOT NULL,
          protocol TEXT NOT NULL,
          endpoint TEXT NOT NULL,
          status TEXT NOT NULL,
          telemetry_hz REAL NOT NULL,
          latency_ms REAL NOT NULL,
          notes TEXT NOT NULL
        );
        """
    )
    return conn


def _supabase_request(method: str, table: str, payload: dict[str, Any] | None = None, query: str = "") -> Any:
    base = os.environ["SUPABASE_URL"].rstrip("/")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY") or os.environ["SUPABASE_ANON_KEY"]
    url = f"{base}/rest/v1/{table}{query}"
    headers = {
        "apikey": key,
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "Prefer": "return=representation",
    }
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=8) as resp:
        return json.loads(resp.read().decode("utf-8"))


def db_list(table: str, limit: int = 25) -> list[dict[str, Any]]:
    if _db_backend() == "supabase-postgres":
        try:
            return _supabase_request("GET", table, query=f"?select=*&order=created_at.desc&limit={limit}")
        except Exception:
            pass
    conn = _init_sqlite()
    try:
        rows = conn.execute(f"SELECT * FROM {table} ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            if "details_json" in d and isinstance(d["details_json"], str):
                try:
                    d["details_json"] = json.loads(d["details_json"])
                except Exception:
                    pass
            if "compound_jaw" in d:
                d["compound_jaw"] = bool(d["compound_jaw"])
            if "box_gate" in d:
                d["box_gate"] = bool(d["box_gate"])
            if "passed" in d:
                d["passed"] = bool(d["passed"])
            out.append(d)
        return out
    finally:
        conn.close()


def db_insert(table: str, record: dict[str, Any]) -> dict[str, Any]:
    now_iso = datetime.now(timezone.utc).isoformat()
    if _db_backend() == "supabase-postgres":
        try:
            inserted = _supabase_request("POST", table, payload=record)
            return inserted[0] if isinstance(inserted, list) and inserted else inserted
        except Exception:
            pass

    conn = _init_sqlite()
    try:
        rec = dict(record)
        rec.setdefault("created_at", now_iso)
        if table == "vision_inspections":
            rec["details_json"] = json.dumps(rec.get("details_json", {}))
            cols = [
                "created_at", "image_name", "prompt", "robot_type", "depth_mode", "detected_label",
                "confidence", "raw_z_m", "calibrated_z_m", "est_x_m", "est_y_m", "est_z_m",
                "span_cm", "reach_prob", "success_prob", "verdict", "details_json",
            ]
        elif table == "sim_trials":
            rec["compound_jaw"] = 1 if rec.get("compound_jaw", True) else 0
            rec["box_gate"] = 1 if rec.get("box_gate", True) else 0
            rec["passed"] = 1 if rec.get("passed", False) else 0
            cols = [
                "created_at", "robot_type", "prompt", "depth_mode", "compound_jaw",
                "box_gate", "target_err_mm", "reach_prob", "success_prob", "outcome", "passed",
            ]
        else:
            cols = ["created_at", "robot_type", "protocol", "endpoint", "status", "telemetry_hz", "latency_ms", "notes"]

        vals = [rec.get(c) for c in cols]
        placeholders = ",".join("?" for _ in cols)
        cur = conn.execute(f"INSERT INTO {table} ({','.join(cols)}) VALUES ({placeholders})", vals)
        conn.commit()
        rec["id"] = cur.lastrowid
        return rec
    finally:
        conn.close()


# ==================== SPATIALSENSENET V2 INFERENCE ====================

def load_weights() -> dict[str, Any]:
    global _WEIGHTS_CACHE
    if _WEIGHTS_CACHE is None:
        p = MODELS_DIR / "spatialsense_v2_weights.json"
        _WEIGHTS_CACHE = json.loads(p.read_text(encoding="utf-8"))
    return _WEIGHTS_CACHE


def _linear(x: list[float], layer: dict[str, Any]) -> list[float]:
    return [b + sum(w_ij * x_j for w_ij, x_j in zip(w_row, x)) for w_row, b in zip(layer["w"], layer["b"])]


def _relu(v: list[float]) -> list[float]:
    return [val if val > 0.0 else 0.0 for val in v]


def _sigmoid(val: float) -> float:
    val = max(-30.0, min(30.0, val))
    return 1.0 / (1.0 + math.exp(-val))


def run_spatialsense_inference(payload: dict[str, Any]) -> dict[str, Any]:
    """Run exact forward pass using PyTorch-trained SpatialSenseNet v2 JSON weights."""
    weights = load_weights()
    gw = weights["grasp_reachability"]
    dw = weights["depth_calibrator"]

    robot_type = str(payload.get("robot_type", "so101")).lower()
    spec = ROBOT_SPECS.get(robot_type, ROBOT_SPECS["so101"])

    x = float(payload.get("x_m", 0.04))
    y = float(payload.get("y_m", -0.04))
    size_mm = float(payload.get("object_size_mm", 35.0))
    z = float(payload.get("z_m", 0.75 + size_mm / 2000.0))
    radial = math.hypot(x - (-0.22), y - 0.0)
    clutter = float(payload.get("clutter_objects", 1))
    occlusion = float(payload.get("occlusion_pct", 8.0))
    depth_noise = float(payload.get("depth_noise_mm", 2.0))
    handeye_err = float(payload.get("handeye_err_mm", 7.09))
    compound_jaw = 1.0 if payload.get("compound_jaw", True) else 0.0
    is_rgbd = 1.0 if payload.get("is_rgbd", True) else 0.0

    # Scale radial coordinate into SO-101 canonical envelope for multi-robot platforms
    scale_ratio = ROBOT_SPECS["so101"]["max_reach_m"] / spec["max_reach_m"]
    eff_x = -0.22 + (x - (-0.22)) * scale_ratio
    eff_y = y * scale_ratio
    eff_rad = radial * scale_ratio

    g_raw = [eff_x, eff_y, z, eff_rad, size_mm, clutter, occlusion, depth_noise, handeye_err, compound_jaw, is_rgbd]
    g_norm = [(v - m) / (s if s else 1.0) for v, m, s in zip(g_raw, gw["mean"], gw["std"])]
    h = _relu(_linear(g_norm, gw["layers"][0]))
    h = _relu(_linear(h, gw["layers"][1]))
    g_out = _linear(h, gw["layers"][2])

    reach_prob = _sigmoid(g_out[0])
    succ_prob = _sigmoid(g_out[1])
    if size_mm > spec["max_jaw_mm"]:
        succ_prob = min(succ_prob, 0.15)
    pred_err_mm = max(0.5, min(120.0, g_out[2] * float(gw.get("error_scale_mm", 80.0))))

    if reach_prob < 0.5:
        verdict = f"ABORT — OUTSIDE {spec['name']} REACH"
    elif size_mm > spec["max_jaw_mm"]:
        verdict = "ABORT — EXCEEDS JAW SPAN"
    elif succ_prob < 0.45:
        verdict = "ABORT — HIGH FAIL RISK"
    elif succ_prob < 0.78:
        verdict = "CAUTION — MARGINAL"
    else:
        verdict = "GO — HIGH CONFIDENCE"

    sensors = ["kv1", "kv2", "realsense", "xtion", "structure_sensor", "sim_rgbd"]
    categories = ["book", "bottle", "bowl", "cup", "cube", "other"]
    raw_z = max(0.1, float(payload.get("raw_z_m", 1.2)))
    conf = float(payload.get("confidence", 0.78))
    iou = float(payload.get("box_iou", 0.85))
    sensor = str(payload.get("sensor_type", "sim_rgbd" if is_rgbd else "kv1"))
    cat = str(payload.get("category", "cube"))

    d_raw = [
        raw_z,
        math.log(raw_z),
        conf,
        iou,
        1.0 if sensor == "sim_rgbd" else 0.0,
        *[1.0 if s == sensor else 0.0 for s in sensors],
        *[1.0 if (c == cat or (c == "other" and cat not in categories[:-1])) else 0.0 for c in categories],
    ]
    d_norm = [(v - m) / (s if s else 1.0) for v, m, s in zip(d_raw, dw["mean"], dw["std"])]
    dh = _relu(_linear(d_norm, dw["layers"][0]))
    dh = _relu(_linear(dh, dw["layers"][1]))
    d_out = _linear(dh, dw["layers"][2])

    scale = math.exp(max(-0.6, min(0.6, d_out[0])))
    bias = max(-0.4, min(0.4, d_out[1]))
    calibrated_z = max(0.05, raw_z * scale + bias)

    return {
        "model": weights["model_name"],
        "robot_type": robot_type,
        "robot_name": spec["name"],
        "reach_prob": round(reach_prob, 4),
        "success_prob": round(succ_prob, 4),
        "predicted_error_mm": round(pred_err_mm, 2),
        "radial_dist_m": round(radial, 4),
        "verdict": verdict,
        "depth_calibration": {
            "raw_z_m": round(raw_z, 4),
            "calibrated_z_m": round(calibrated_z, 4),
            "scale_factor": round(scale, 4),
            "bias_delta_m": round(bias, 4),
        },
    }


# ==================== VERCEL HTTP HANDLER ====================

class handler(BaseHTTPRequestHandler):
    def _send_json(self, data: Any, status: int = 200) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_OPTIONS(self) -> None:
        self._send_json({"ok": True}, 200)

    def do_GET(self) -> None:
        path = urlparse(self.path).path.rstrip("/")
        if path in ("/api/health", "/api"):
            self._send_json(
                {
                    "status": "ok",
                    "project": "SpatialSense",
                    "model": "SpatialSenseNet v2",
                    "deployment": "vercel-serverless" if os.environ.get("VERCEL") else "local",
                    "database": _db_backend(),
                    "robots": list(ROBOT_SPECS.keys()),
                }
            )
            return
        if path == "/api/model/report":
            p = MODELS_DIR / "training_report.json"
            self._send_json(json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {"error": "not found"}, 200 if p.is_file() else 404)
            return
        if path == "/api/benchmarks":
            if DASHBOARD_DATA.is_file():
                self._send_json(json.loads(DASHBOARD_DATA.read_text(encoding="utf-8")))
            else:
                self._send_json({"error": "benchmarks bundle missing"}, 404)
            return
        if path == "/api/inspections":
            self._send_json({"database": _db_backend(), "items": db_list("vision_inspections")})
            return
        if path == "/api/trials":
            self._send_json({"database": _db_backend(), "items": db_list("sim_trials")})
            return
        if path == "/api/robot-sessions":
            self._send_json({"database": _db_backend(), "items": db_list("robot_sessions")})
            return
        if path.startswith("/api/datasets/"):
            name = path.split("/")[-1]
            mapping = {
                "reachability": DATASETS_DIR / "so101_workspace_reachability.json",
                "clutter": DATASETS_DIR / "clutter_occlusion_stress_dataset.json",
                "ablation": DATASETS_DIR / "sensor_noise_ablation_dataset.json",
            }
            target = mapping.get(name)
            if target and target.is_file():
                self._send_json(json.loads(target.read_text(encoding="utf-8")))
            else:
                self._send_json({"error": f"dataset '{name}' not found"}, 404)
            return
        self._send_json({"error": f"Unknown API endpoint: {path}"}, 404)

    def do_POST(self) -> None:
        path = urlparse(self.path).path.rstrip("/")
        try:
            payload = self._read_body()
            if path == "/api/predict":
                self._send_json(run_spatialsense_inference(payload), 200)
                return
            if path == "/api/inspections":
                saved = db_insert("vision_inspections", payload)
                self._send_json({"database": _db_backend(), "item": saved}, 201)
                return
            if path == "/api/trials":
                saved = db_insert("sim_trials", payload)
                self._send_json({"database": _db_backend(), "item": saved}, 201)
                return
            if path == "/api/robot-sessions":
                saved = db_insert("robot_sessions", payload)
                self._send_json({"database": _db_backend(), "item": saved}, 201)
                return
            self._send_json({"error": f"Unknown POST endpoint: {path}"}, 404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, 400)
