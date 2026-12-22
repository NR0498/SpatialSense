# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

- **Primary (Operational):** Robotics and computer-vision engineers debugging perception accuracy and failure stages (depth drift, oversized boxes, occlusion, reach limits), evaluating retrained PyTorch models, running multi-robot tabletop simulations, and safely commissioning physical hardware (Deptrum Aurora930 Pro RGB-D + SO-101 arm).
- **Primary (Showcase / Review):** External stakeholders, engineering reviewers, and portfolio demo viewers exploring SpatialSense's zero-shot 3D vision, free VLM image analysis, 4-robot 3D simulation, and end-to-end engineering rigor directly in the browser without installing local GPUs, ROS, or PyBullet.

## Product Purpose

SpatialSense Studio turns natural-language prompts and tabletop imagery into transparent, accountable 3D spatial understanding and manipulation workflows. It unifies:
1. Standalone prompt-driven image analysis (**Vision Studio**) with optional free-tier VLM reasoning (`Qwen2.5-VL` / `Gemini 2.5 Flash`) and real-time 5-stage pipeline visibility.
2. Interactive multi-robot 3D pick-and-place simulation (**3D Robot Sim**) across four distinct arm architectures (`SO-101`, `UR5e`, `Franka FR3`, `SCARA-400`).
3. Traceable scientific benchmarking and model validation (**Model & Benchmarks**) covering Phase 1 real-world scenes, Phase 2 paired manipulation, 1,128 curated PyBullet/stress probes, and retrained PyTorch **SpatialSenseNet v2**.
4. Supervised physical hardware commissioning (**Hardware & Commissioning**) with live Web Serial / REST / ROS 2 / Loopback connection, VLM hardware task planning, real sensor/bus diagnostics, and 8-gate safety locks.

Success means an engineer can diagnose any stage failure and verify hardware readiness without blind trust, while any visitor can test uploaded images, multi-robot tasks, and live neural inference in seconds on the web.

## Positioning

A transparent, safety-gated language-to-3D robotics workbench—uniting free-tier VLM vision, retrained PyTorch grasp/depth AI, 4-robot 3D simulation, traceable datasets, and honest physical hardware commissioning inside one deployable cloud application, without overclaiming simulator results as certified real-world robot acceptance.

## Operating Context

- **Cloud Product:** Deployed on Vercel (`https://spatialsense-studio.vercel.app`) serving the static `dashboard/` app and zero-dependency Serverless API (`api/handler.js`) with optional Supabase Postgres persistence (`supabase/schema.sql`) and graceful fallback.
- **Local Engineering Workbench:** Runs locally via `python dashboard/server.py` (FastAPI + SQLite) alongside Python/PyTorch/PyBullet training and benchmark scripts (`scripts/`) and Ubuntu WSL hardware/simulation tooling (`.venv-linux`).
- **Physical Commissioning Context:** Connects to real desktop hardware (SO-101 Follower via USB serial `/dev/serial/by-id/...` or Web Serial API, Deptrum Aurora930 Pro RGB-D, mounted AprilTag TAG36H11 ID3) under strict read-only and operator-supervised safety protocols.

## Capabilities and Constraints

- **Five Top-Level Surfaces:** `Overview`, `Vision Studio`, `3D Robot Sim`, `Model & Benchmarks` (unified hub with 4 sub-pages: Retrained Model v2, Phase 2 Manipulation, PyBullet & Stress Datasets, Phase 1 Real-World Scenes), and `Hardware & Commissioning`.
- **Standalone Vision Studio:** Image upload + sample prompt analysis is an independent product feature decoupled from robot control; works instantaneously with zero API key out of the box and optionally enhances with free-tier `Qwen2.5-VL` (OpenRouter / HuggingFace) or `Gemini 2.5 Flash` keys.
- **Hardware & Commissioning Scope:** Must display real physical commissioning telemetry, live robot connection, VLM hardware planning, Aurora930/AprilTag evidence, and engineering validation summaries—never PPT slide decks or PDF downloads inside the dashboard.
- **Strict Evidence Honesty:** Simulator placement accuracy (`27/28 = 96.4%` paired) and PyTorch held-out metrics (`97.89%` success, `99.16%` reachability, `0.1195 m` depth median error) must always remain clearly separated from physical hardware acceptance (`0/8` SHA-256 gates currently certified; autonomous physical torque stays locked).
- **Zero-Bloat Cloud Deployment:** Vercel deployment excludes raw datasets, local venvs, PyTorch `.pt` binaries, and heavy simulator runs via root-anchored `.vercelignore`, running portable JSON weights (`models/spatialsense_v2_weights.json`) in both browser JS and serverless Node.js.
- **Open Decisions:** Public vs. Vercel-Authenticated deployment protection on `spatialsense-studio.vercel.app`; connecting a dedicated persistent Supabase Postgres project (`SUPABASE_URL` + key) vs. default cloud-memory/local SQLite fallback.

## Brand Commitments

- **Product Name:** SpatialSense Studio.
- **Voice:** Direct, technically honest, evidence-led engineering clarity—distinguishing verified results from pending commissioning without marketing hype.
- **Binding Aesthetic Direction (User-Specified):** Soft velvet purple and midnight black theme with smooth motion across the interface and a stylish, quirky display typography.

## Evidence on Hand

- **Phase 1 Real-World Benchmarks:** 68 real targets (40 SUN RGB-D + 28 REAL275) in `data/evaluation*/summary.json` and consolidated in `dashboard/data/spatialsense_data.json`.
- **Phase 2 PyBullet Manipulation:** Paired 28-trial legacy (`17/28`) vs. compound-jaw (`27/28 = 96.4%`) validation, 18-scene Box-Sanity paired sweep (`10.53 cm → 1.44 cm`), P14 occlusion bracket (`19.8%–71.4%`), and 12+12 hand-eye validation (`0.709 cm` held-out).
- **Curated Engineering Datasets (`datasets/`):** 918 real PyBullet `so101_new_calib.urdf` 5-DOF IK reachability probes (`so101_workspace_reachability.{json,csv}`), 120 clutter/occlusion stress scenarios (`clutter_occlusion_stress_dataset.{json,csv}`), and 90 sim-to-real sensor noise ablation points (`sensor_noise_ablation_dataset.{json,csv}`).
- **Retrained PyTorch Model (`models/`):** `spatialsense_v2.pt`, `spatialsense_v2_weights.json`, and `training_report.json` (`1,266` integrated samples, deterministic seed `20261222`).
- **Real Physical Hardware Media (`dashboard/assets/`):** Real Deptrum Aurora930 Pro RGB (`aurora_rgb.png`), aligned uint16 mm depth (`aurora_depth.png`), mounted AprilTag TAG36H11 ID3 (`apriltag_overlay.png`), and 90 s @ 60 Hz SO-101 bus telemetry (`5,358` reads, `0` faults, `1.207 ms` mean latency).
- **Absences Not to Fabricate:** No certified physical pick-and-place success rate, no passed physical 15+5 hand-eye acceptance, and no fabricated customer testimonials or pricing tiers.

## Product Principles

1. **Accountable Transparency:** Every stage—from VLM reasoning and bounding boxes to depth calibration, IK reachability, and safety gates—exposes its intermediate output and failure mode live in front of the user.
2. **Honest Evidence Over Hype:** Never blur simulation proof with physical robot certification; show real residuals, reach limits (`G12`), and locked safety gates openly.
3. **Zero-Friction Out of the Box, Extensible When Ready:** Every feature works immediately in the browser with zero API keys or hardware attached, while seamlessly upgrading when users connect a free VLM key, a cloud Supabase database, or a real USB/ROS robot.
4. **Clear Feature Separation:** Keep general-purpose image intelligence (**Vision Studio**) independent of robot manipulation while unifying model training, datasets, and benchmarks in a coherent hub.
