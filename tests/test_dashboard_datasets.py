"""Regression tests for curated SpatialSense datasets and dashboard bundle."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_new_datasets_exist_and_valid():
    reach = json.loads((ROOT / "datasets/so101_workspace_reachability.json").read_text(encoding="utf-8"))
    assert reach["summary"]["total_probes"] == 918
    assert reach["summary"]["reachable_probes"] > 400
    assert len(reach["probes"]) == 918

    clutter = json.loads((ROOT / "datasets/clutter_occlusion_stress_dataset.json").read_text(encoding="utf-8"))
    assert clutter["summary"]["total_scenarios"] == 120
    assert len(clutter["scenarios"]) == 120

    ablation = json.loads((ROOT / "datasets/sensor_noise_ablation_dataset.json").read_text(encoding="utf-8"))
    assert ablation["summary"]["total_points"] == 90
    assert len(ablation["points"]) == 90

    for rel, expected_rows in [
        ("datasets/so101_workspace_reachability.csv", 918),
        ("datasets/clutter_occlusion_stress_dataset.csv", 120),
        ("datasets/sensor_noise_ablation_dataset.csv", 90),
    ]:
        with (ROOT / rel).open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == expected_rows


def test_dashboard_bundle_and_files():
    for rel in [
        "dashboard/index.html",
        "dashboard/styles.css",
        "dashboard/app.js",
        "dashboard/sim3d.js",
        "dashboard/server.py",
        "dashboard/data/spatialsense_data.json",
        "dashboard/data/spatialsense_data.js",
    ]:
        assert (ROOT / rel).is_file(), f"Missing {rel}"

    bundle = json.loads((ROOT / "dashboard/data/spatialsense_data.json").read_text(encoding="utf-8"))
    assert bundle["project"]["latest_paired_sim"]["successes"] == 27
    assert bundle["project"]["latest_paired_sim"]["attempted"] == 28
    assert bundle["project"]["new_dataset_samples"] == 1128
    assert len(bundle["phase1"]["sunrgbd_40_targets"]) == 40
    assert len(bundle["phase2"]["rgbd_paired_18"]) == 18


def test_dashboard_fastapi_endpoints():
    from fastapi.testclient import TestClient
    from dashboard.server import app

    client = TestClient(app)
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["model"] == "SpatialSenseNet v2"

    r2 = client.get("/api/datasets/reachability")
    assert r2.status_code == 200
    assert r2.json()["summary"]["total_probes"] == 918

    r3 = client.get("/")
    assert r3.status_code == 200
    assert "SpatialSense" in r3.text

    r4 = client.get("/api/model/report")
    assert r4.status_code == 200
    rep = r4.json()
    assert rep["grasp_reachability_net"]["v2_integrated"]["success_accuracy_pct"] > 90.0
    assert rep["grasp_reachability_net"]["v2_integrated"]["success_accuracy_pct"] > rep["grasp_reachability_net"]["v1_legacy_only"]["success_accuracy_pct"]

    r5 = client.post(
        "/api/predict",
        json={"x_m": 0.04, "y_m": -0.04, "object_size_mm": 35, "clutter_objects": 1, "occlusion_pct": 5, "compound_jaw": True, "is_rgbd": True},
    )
    assert r5.status_code == 200
    pred = r5.json()
    assert pred["reach_prob"] > 0.8
    assert pred["success_prob"] > 0.8
    assert pred["verdict"].startswith("GO")


def test_vercel_config_and_trained_model_artifacts():
    assert (ROOT / "vercel.json").is_file()
    assert (ROOT / ".vercelignore").is_file()
    assert (ROOT / "api/index.py").is_file()
    assert (ROOT / "models/spatialsense_v2.pt").is_file()
    assert (ROOT / "models/spatialsense_v2_weights.json").is_file()
    assert (ROOT / "models/training_report.json").is_file()
    assert (ROOT / "dashboard/model_inference.js").is_file()
    assert (ROOT / "dashboard/datasets/so101_workspace_reachability.csv").is_file()
    assert (ROOT / "dashboard/presentation/index.html").is_file()

    vc = json.loads((ROOT / "vercel.json").read_text(encoding="utf-8"))
    assert vc["outputDirectory"] == "dashboard"
    assert any(rw["destination"] == "/api/handler.js" for rw in vc["rewrites"])
    assert (ROOT / "api/handler.js").is_file()

    # Verify edge-of-workspace G12 rejection on SO-101 vs reachable on UR5e via pure-Python Vercel inference
    from api.index import run_spatialsense_inference
    g12_so101 = run_spatialsense_inference(
        {"robot_type": "so101", "x_m": 0.24, "y_m": -0.22, "object_size_mm": 50, "clutter_objects": 1, "occlusion_pct": 5, "compound_jaw": True, "is_rgbd": True}
    )
    assert g12_so101["reach_prob"] < 0.5
    assert "ABORT" in g12_so101["verdict"]

    g12_ur5e = run_spatialsense_inference(
        {"robot_type": "ur5e", "x_m": 0.24, "y_m": -0.22, "object_size_mm": 50, "clutter_objects": 1, "occlusion_pct": 5, "compound_jaw": True, "is_rgbd": True}
    )
    assert g12_ur5e["reach_prob"] > 0.7


def test_cloud_database_crud_and_schema():
    assert (ROOT / "supabase/schema.sql").is_file()
    sql = (ROOT / "supabase/schema.sql").read_text(encoding="utf-8")
    assert "ENABLE ROW LEVEL SECURITY" in sql
    assert "vision_inspections" in sql
    assert "sim_trials" in sql
    assert "robot_sessions" in sql

    from fastapi.testclient import TestClient
    from dashboard.server import app

    client = TestClient(app)
    r_in = client.post(
        "/api/inspections",
        json={
            "image_name": "test_scene.png",
            "prompt": "a red cube.",
            "robot_type": "so101",
            "depth_mode": "rgbd",
            "detected_label": "red cube",
            "confidence": 0.89,
            "raw_z_m": 0.64,
            "calibrated_z_m": 0.635,
            "est_x_m": 0.05,
            "est_y_m": -0.04,
            "est_z_m": 0.768,
            "span_cm": 3.5,
            "reach_prob": 0.99,
            "success_prob": 0.98,
            "verdict": "GO — HIGH CONFIDENCE",
            "details_json": {"source": "pytest"},
        },
    )
    assert r_in.status_code == 200
    assert len(client.get("/api/inspections").json()["items"]) >= 1

    r_tr = client.post(
        "/api/trials",
        json={
            "robot_type": "ur5e",
            "prompt": "sort all objects",
            "depth_mode": "geometry-center",
            "compound_jaw": True,
            "box_gate": True,
            "target_err_mm": 5.2,
            "reach_prob": 0.99,
            "success_prob": 0.97,
            "outcome": "PLACED OK",
            "passed": True,
        },
    )
    assert r_tr.status_code == 200
    assert len(client.get("/api/trials").json()["items"]) >= 1

    r_rs = client.post(
        "/api/robot-sessions",
        json={
            "robot_type": "so101",
            "protocol": "cloud_loopback",
            "endpoint": "loopback",
            "status": "connected_stream",
            "telemetry_hz": 60.0,
            "latency_ms": 1.21,
            "notes": "pytest session",
        },
    )
    assert r_rs.status_code == 200
    assert len(client.get("/api/robot-sessions").json()["items"]) >= 1
