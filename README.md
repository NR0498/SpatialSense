# SpatialSense Studio — Zero-Shot 3D Vision, Retrained PyTorch Grasp AI, 4-Robot 3D Sim & Cloud Control

**Live Cloud Deployment:** [https://spatialsense-studio.vercel.app](https://spatialsense-studio.vercel.app)

**SpatialSense Studio** is a cloud-deployable zero-shot 3D vision and robotics product that translates natural-language prompts and uploaded images into calibrated metric 3D targets, neural grasp feasibility predictions (**SpatialSenseNet v2**), multi-robot 3D tabletop manipulation (**SO-101, UR5e, Franka FR3, SCARA-400**), and live physical robot commissioning.

- **Vision Studio (Standalone Image Upload + Sample Prompts + Free Qwen2.5-VL / Gemini VLM):** Upload any JPG/PNG/WebP image or choose 4 curated sample scenes, run a live animated 5-stage pipeline (**Ingest → Qwen2.5-VL / Gemini / Local Reasoning → DINO + Box-Sanity → SAM + DepthCalibrationNet v2 → 3D Scene Report**), and persist analyses to the database (`/api/inspections`). Works out-of-the-box with zero API key, or paste a free OpenRouter (`Qwen2.5-VL-72B`), HuggingFace (`Qwen2.5-VL-7B`), or Google AI Studio (`Gemini 2.5 Flash`) key for cloud VLM reasoning.
- **Advanced 4-Robot 3D Tabletop Simulator:** Switch live between **SO-101 (5-DOF)**, **UR5e (6-DOF Cobot)**, **Franka Research 3 (7-DOF)**, and **SCARA-400 (4-DOF Vacuum)**; execute single-pick, **Auto-Sort All**, **Precision Stacking**, **Obstacle-Avoidance Arc**, **P14 Occlusion**, and **G12 Reach Boundary** prompts with glowing orchid 3D TCP trails, camera presets, playback speed controls, and real-time neural feasibility readouts.
- **Retrained PyTorch Model (`SpatialSenseNet v2`):** Trained on **1,266 integrated samples** (68 Phase 1 real scenes + 74 Phase 2 paired runs + **1,128 new PyBullet URDF IK, clutter & sensor ablation probes**), improving held-out grasp/placement accuracy from **55.70% → 97.89%** (**+42.2 pp**), reachability accuracy to **99.16%**, 3D error MAE from **14.24 mm → 2.44 mm**, and depth calibration median error from **0.3399 m → 0.1195 m** (**52.4%** within ±10%, no oracle distance bucket).
- **Physical Hardware Commissioning & Live Robot Control:** Connect to physical arms via **Browser Web Serial API (USB)**, **FastAPI/ROS 2 REST Bridge**, **URScript**, or **60 Hz Hardware Loopback** alongside a **Real-Time VLM (`Qwen2.5-VL` / `Gemini`) + SpatialSense Hardware Task Planner**, live latency sparklines, 8-gate SHA-256 safety locks, red **EMERGENCY STOP**, real **Deptrum Aurora930 Pro** RGB-D & **AprilTag ID3** captures, and **SO-101 90 s @ 60 Hz** bus telemetry.
- **Cloud Database Ready:** Includes a Postgres/Supabase schema with Row-Level Security ([`supabase/schema.sql`](./supabase/schema.sql)) powering `/api/inspections`, `/api/trials`, and `/api/robot-sessions` with automatic SQLite/cloud-memory fallback.

---

## Product Screenshots (Dashboard, Vision Studio, 4-Robot 3D Sim & Live Robot Connect)

> All screenshots live in [`./assets/screenshots/`](./assets/screenshots/) and are regenerated via `python scripts/capture_screenshots.py`.

### 1. Executive Overview & Six-Stage Accountable Pipeline
![SpatialSense Studio Overview](./assets/screenshots/dashboard-overview.png)

### 2. Vision Studio — Upload Any Image + Sample Prompts + 3D Spatial Details & DB History
![SpatialSense Vision Studio](./assets/screenshots/dashboard-vision-studio.png)

### 3. Advanced 4-Robot 3D Simulation Studio (SO-101 · UR5e · Franka FR3 · SCARA-400)
![SpatialSense 4-Robot 3D Simulator](./assets/screenshots/dashboard-simulation.png)

### 4. Unified Model & Benchmarks Hub — Sub-Page: Retrained `SpatialSenseNet v2` (PyTorch)
![SpatialSense Retrained Model v2](./assets/screenshots/dashboard-model-v2.png)

### 5. Unified Model & Benchmarks Hub — Sub-Page: 918-Probe PyBullet Reachability & Stress Datasets
![SpatialSense Benchmarks and Reachability Map](./assets/screenshots/dashboard-benchmarks.png)

### 6. Physical Hardware Commissioning, Live Robot Control & Qwen VLM Task Planner
![SpatialSense Hardware Commissioning and Live Robot Control](./assets/screenshots/dashboard-robot-connect.png)

---

## Executive Engineering Presentation (28-Slide PPT Package)

Located in [`docs/presentations/engineering-review-2026-10-15/`](docs/presentations/engineering-review-2026-10-15/README.md) and mirrored inside [`dashboard/presentation/`](dashboard/presentation/index.html) for live Vercel hosting:

| Artifact | Path | Description |
|---|---|---|
| **Editable PowerPoint** | [`SpatialSense-engineering-review.pptx`](docs/presentations/engineering-review-2026-10-15/SpatialSense-engineering-review.pptx) | 28 editable slides with speaker notes & 3 embedded MP4 demo videos |
| **Offline / Cloud HTML Viewer** | [`dashboard/presentation/index.html`](dashboard/presentation/index.html) | Browser-based slideshow accessible locally & on Vercel |
| **PDF Handout** | [`SpatialSense-engineering-review.pdf`](docs/presentations/engineering-review-2026-10-15/SpatialSense-engineering-review.pdf) | Printable static review deck |

### Live Presentation Viewer & Featured Slides

![SpatialSense PPT Viewer](./assets/screenshots/ppt-viewer-overview.png)

| Six-Stage Architecture (Slide 03) | Paired Validation: 17/28 → 27/28 (Slide 22) |
|---|---|
| ![Slide 03 Architecture](./assets/screenshots/ppt-slide-03-architecture.png) | ![Slide 22 Paired Results](./assets/screenshots/ppt-slide-22-paired-results.png) |

### Full 28-Slide Contact Sheet
![SpatialSense 28-Slide Contact Sheet](./assets/screenshots/ppt-contact-sheet.jpg)

---

## Retrained Model (`SpatialSenseNet v2` — PyTorch)

[`scripts/train_spatialsense_model.py`](scripts/train_spatialsense_model.py) trains two PyTorch neural networks on the integrated Phase 1 + Phase 2 + new PyBullet/stress datasets with strict zero-leakage held-out validation, exporting [`models/spatialsense_v2.pt`](models/spatialsense_v2.pt) and portable JSON weights ([`models/spatialsense_v2_weights.json`](models/spatialsense_v2_weights.json)) executed live in the browser (`dashboard/model_inference.js`), local FastAPI (`api/index.py`), and Vercel Serverless (`api/handler.js`).

| Model Head | Held-Out Split | Before (Baseline / v1) | After (`SpatialSenseNet v2`) | Gain |
|---|---|---:|---:|---:|
| **`GraspReachabilityNet`** (Multi-Task MLP) | 237 held-out samples | Success Acc **55.70%** · Reach **61.18%** · Err MAE **14.24 mm** (v1: 46 legacy trials) | Success Acc **97.89%** · Reach **99.16%** · F1 **98.07%** · Err MAE **2.44 mm** (v2: 947 samples) | **+42.19 pp** Acc · **-82.9%** MAE |
| **`DepthCalibrationNet`** (Residual MLP, no oracle bucket) | 21 held-out real + RGB-D scenes | Med Abs Err **0.3399 m** · Within ±10%: **28.6%** (Raw) | Med Abs Err **0.1195 m** · Within ±10%: **52.4%** (v2) | **-64.8%** Err · **+23.8 pp** ≤10% |

---

## Cloud Deployment (Vercel) & Database Setup (Supabase / Postgres)

### Live Production URL
- **App & 3D Studio:** [https://spatialsense-studio.vercel.app](https://spatialsense-studio.vercel.app)
- **Live Health API:** `GET https://spatialsense-studio.vercel.app/api/health`
- **Live Neural Inference API:** `POST https://spatialsense-studio.vercel.app/api/predict`

### Deploying Your Own Instance
```bash
vercel deploy --prod --yes --project spatialsense-studio --verify
```

### Connecting Persistent Supabase / Postgres Database
1. Run [`supabase/schema.sql`](./supabase/schema.sql) in your Supabase SQL Editor (creates `vision_inspections`, `sim_trials`, and `robot_sessions` with indexes and Row-Level Security).
2. Add `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` (or `SUPABASE_ANON_KEY`) in Vercel Project Settings → Environment Variables, or run `vercel integration add supabase`.
3. Without env vars, the app automatically persists locally to SQLite (`data/spatialsense_app.db`) or Vercel cloud-memory fallback with zero downtime.

### API Endpoints
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Health status, active model, database backend & robot platforms |
| `POST` | `/api/predict` | Multi-robot `SpatialSenseNet v2` reachability, grasp success & depth calibration |
| `GET / POST` | `/api/inspections` | Vision Studio image + prompt analysis persistence |
| `GET / POST` | `/api/trials` | 3D Multi-Robot simulator trial persistence |
| `GET / POST` | `/api/robot-sessions` | Live Robot Connect & commissioning session logs |
| `GET` | `/api/model/report` | Full PyTorch training report, epoch loss curves & feature importances |
| `GET` | `/api/datasets/{reachability\|clutter\|ablation}` | Full JSON records for the 1,128 new engineering probes |

---

## Verified Phase 1, Phase 2 & Curated Datasets Summary

| Benchmark / Dataset | Key Verified Metric | Artifact / Report |
|---|---|---|
| Phase 1 SUN RGB-D (40 raw → 32 scale-corrected) | 0.481 m → 0.268 m median error (17.5% → 25.0% ≤10%) | [benchmark-report-corrected.md](docs/benchmark-report-corrected.md) |
| Phase 2 Eye-to-Hand Calibration (12 fit + 12 held-out) | **0.709 cm** mean 3D alignment (1280×960) | [handeye-calibration.md](docs/handeye-calibration.md) |
| Phase 2 18-Scene Paired RGB-D Box-Sanity Sweep | **10.529 cm → 1.438 cm** mean error (P14 safely rejected) | [rgbd-paired-comparison.md](docs/rgbd-paired-comparison.md) |
| Phase 2 Paired Compound-Jaw Validation (28, 4 shapes) | **17/28 (60.7%) → 27/28 (96.4%)** placements (lone miss: G12 reach) | [cube-grip-improvement.md](docs/cube-grip-improvement.md) |
| **New Dataset:** Real PyBullet SO-101 URDF IK Grid | **918 probes** (18×17 XY × 3 heights, pinpointing G12 boundary) | [`datasets/so101_workspace_reachability.csv`](datasets/so101_workspace_reachability.csv) |
| **New Dataset:** Multi-Object Clutter & Occlusion Stress | **120 scenarios** (1–6 objects, 0–82% occlusion, unseen shapes) | [`datasets/clutter_occlusion_stress_dataset.csv`](datasets/clutter_occlusion_stress_dataset.csv) |
| **New Dataset:** Sim-to-Real Sensor Noise Ablation | **90 points** ($\sigma_z \in [0, 50]\text{ mm}$ × hand-eye × jaw model) | [`datasets/sensor_noise_ablation_dataset.csv`](datasets/sensor_noise_ablation_dataset.csv) |
| Phase 2.5 Physical Hardware Commissioning | Aurora930 **91.52%** ROI depth · SO-101 **90s @ 60Hz (0 faults)** · AprilTag **0.169 px** | [prompt-pick-place.md](docs/prompt-pick-place.md) |

---

## Local Quickstart

```bash
# 1. Start local FastAPI + SQLite + Dashboard server
python dashboard/server.py
# Open http://127.0.0.1:8080

# 2. Rebuild datasets, retrain SpatialSenseNet v2 (PyTorch), and capture screenshots
python scripts/build_dashboard_datasets.py
python scripts/train_spatialsense_model.py
python scripts/capture_screenshots.py

# 3. Run test suite
python -m pytest tests/test_dashboard_datasets.py tests/test_box_sanity.py tests/test_sim_scene.py tests/test_viewer_controls.py tests/test_materials.py -q
```
