# Change log

## 2026-10-08 - Phase 1 started

- Inspected the empty project and found the raw release at data/SUNRGBD/.
- Confirmed all four sensors and 10,335 entries in SUNRGBDMeta2DBB_v2.mat.
- Created an isolated Python 3.11 environment in Ubuntu WSL.
- Added the perception modules, shared geometry, lazy model runtime, and CLI.
- Added deterministic tests and checkpoint documentation.
- Preserved raw SUN RGB-D intrinsics with an explicit one-based pixel-origin flag.
- Dataset previews and final benchmark are not yet approved or complete.

## 2026-10-08 - Implementation and preview checkpoint validated

- Added the dataset builder using the inspected local MAT schema and source intrinsics.
- Added references for every annotated box, staged RGB/depth copies, and 40 visual previews.
- Added the evaluator with explicit failure coverage and an inclusive 10% threshold.
- Added tests for source changes, corrupted export reuse, and local-scene alignment.
- Corrected an overflowing test fixture and floating-point threshold handling.
- Optimized metadata lookup to avoid walking every raw scene on the Windows mount.
- Cached official model weights and pinned the exact revisions used in the successful GPU check.
- Recorded the actual runtime dependency lock and setup/reproduction instructions.
- Recorded 40 agent-reviewed difficulty labels and five representative review images.
- Final verification: 41 tests passed; real GPU pipeline passed with about 1.93 GiB peak allocation.
- Recorded the smoke sample's depth discrepancy honestly: prediction 1.649 m vs reference 1.068 m.
- Final export and full benchmark remain pending the user's requested preview approval.

## 2026-10-08 - Approved dataset and full benchmark completed

- Recorded user approval of the previews and finalized the same 40-scene dataset.
- Recovered a WSL/Windows directory-rename permission error with a verified native Windows move; validated all source and processed hashes afterward.
- Ran all 40 targets with cached pinned weights, CUDA, and unchanged inference settings.
- Preserved raw benchmark output and added a reproducible full-report generator plus diagnostic CSV/JSON.
- Added tests for large-error/bias calculations and complete target accounting; 44 tests passed.
- Result: 37 valid predictions; 0.481 m median absolute error; 33.5% median relative error; 7/40 within 10%.
- Recorded that 18/37 predictions missed by at least 0.5 m and 31/37 overestimated distance.
- Updated phase, preview, and checkpoint documentation. No inference tuning or training was performed.

## 2026-10-08 - Held-out sensor scale-correction experiment

- Added scale_correction.py and scripts/scale_report.py for CPU-only saved-result post-processing using evaluate.py metric functions.
- Froze seed 42, 2 valid calibration scenes per sensor (8 total), and the 32-scene complement as test; all three no_detection cases remain in test.
- Fit sensor median reference/prediction ratios only on calibration data, with a pooled global median fallback for fewer than two samples; no fallback was needed in this run.
- Added exact split IDs, calibration ratios, reusable factor JSON, paired test results, summary JSON, comparison CSV, full corrected report, and standalone comparison tables.
- Added tests for leakage prevention, deterministic selection, fallback cases, unchanged non-distance fields, failure denominators, and saved-artifact integrity.
- Verified original benchmark and inference source hashes remained unchanged; no model inference or training was performed.
- On identical held-out targets: median absolute error 0.505 -> 0.268 m; median relative error 33.5% -> 20.0%; within 10% 5/32 -> 8/32.
- Recorded uneven gains and small-sample/calibration-quality limitations instead of resampling or tuning the split.
- Final verification: 62 tests passed in 2.11 seconds.

## 2026-10-08 - REAL275 adapter and combined benchmark

- Inspected the user's extracted real_test/ and gts/ folders: 2,754 frames, all uint16 depth, and pose-only pickles without boxes.
- Added perception/dataset_real275.py with per-frame decoding, metadata/pose association, mask-box fallback, documented fixed intrinsics, seeded distance selection, visual review and combined export.
- Exported 18 REAL275 frames (six each bottle/bowl/cup), reviewed overlays, and combined them with the original 40 SUN targets.
- Extended evaluate.py with source, reference-method and near/far groups while preserving the old summary format for existing benchmark rows.
- Ran all 58 targets with unchanged inference and offline model weights. Results: 55 valid; median absolute error 0.374 m; median relative error 32.1%; within 10% 7/58.
- REAL275: 18 valid; median absolute error 0.341 m; within 10% 0/18. Report distinguishes object-origin pose Z from predicted front-surface depth.
- SUN predictions and three no_detection failures exactly match the original benchmark. Previous corrected artifacts remain untouched.
- Saved docs/benchmark-report-combined.md, docs/checkpoint-05-real275.md, all audit/provenance files and three preview sheets.
- Archived the original evaluator with its recorded hash; restricted pytest discovery to tests/.
- Final verification: 77 tests passed in 2.01 seconds, plus the complete 58-target GPU benchmark.


## 2026-10-09 - Near-range expansion, held-out correction and consolidated learning docs

- Preserved frozen datasets, previous reports and the original phase-01.md; recorded a before/after hash audit.
- Reused all 4,038 logged REAL275 candidates without rescanning eligibility. Reviewed 1,255 near frames across 16 contact sheets and inspected seven provisional-normal targets at full resolution.
- Found zero normal near frames under the prior clutter rubric. Added ten reviewed near targets with seed 42 and minimum frame spacing; expanded combined dataset to 68 (22 near, 46 far).
- Generalized the existing correction fitter's sensor argument with unchanged defaults and median/fallback logic. Tests caught and fixed an output-variable shadowing regression before experiment generation.
- Added independent bucket splits: six pooled near calibration points and two far calibration points per sensor. All 52 held-out targets retain original failures.
- Near test: median absolute error 0.335 -> 0.236 m; median relative error 38.8% -> 26.0%; within 10% 0/16 -> 3/16. Eleven near targets improved and five worsened.
- Far test: median absolute error 0.348 -> 0.138 m; within 10% 7/36 -> 13/36.
- Corrected the assumption that earlier calibration was entirely far-range: the saved old split included two near calibration points and three near test points.
- Added docs/benchmark-report-near-corrected.md, a consolidated checkpoint containing the earlier checkpoints, a current phase-one goal, a benchmark explanation guide and root learn.md.
- Recorded remaining limits: clutter confound, mixed pose/surface references, correlated frames, small pooled near sample and oracle reference-based bucket routing.
- Final test suite: 90 passed in 1.86 seconds. Full offline inference completed on all 68 targets.



## 2026-10-12 - Phase 2 simulation scene completed

- Paused phase-one pipeline work and started docs/phase-02.md for step 4.
- Recreated missing vendor_so101.py; vendored the official RobotStudio SO-101
  follower URDF, 13 referenced STL meshes and Apache-2.0 license at commit
  a758567c3978dfeefe282ede0500085a48fe8f78, with source URLs and SHA-256 hashes.
- Added a fixed-base arm, ground, table, colored cube spawning, fixed angled
  camera, CPU RGB rendering, PNG output and optional desktop/GUI display.
- Verified both simulation unittest checks and visually inspected preview.png.
- Updated README, checkpoint, phase-one pause status and learn.md. Frozen data,
  reports and historical phase-01.md were preserved.
- No packages installed. Local PyBullet 3.2.7, NumPy and Pillow are available;
  pytest is absent, so the historical full test suite was not rerun. Camera
  geometry is provisional until real mounting measurements are supplied.


## 2026-10-12 - Phase 2 RGB-D and real perception comparison completed

- Added render_rgbd(): aligned RGB and float32 camera-Z depth in meters, using
  near*far/(far-(far-near)*buffer). Preserved render_rgb() compatibility.
- Derived intrinsics from render FOV/resolution and added optical/world transforms
  so the existing perception estimate and Bullet cube center share a frame.
- Added control/sim/compare_perception.py: imports and calls unchanged
  perception.localize.locate_object(rgb, 'the colored cube', intrinsics=...),
  prints XYZ and center discrepancy, and saves RGB/depth/JSON to fresh run paths.
  Simulator depth and truth are comparison evidence only, never perception inputs.
- Investigated the missing historical WSL model cache in project/nearby locations.
  Recovered all three official pinned model assets into project .cache/huggingface
  (about 1.1 GiB) using the approved existing loader. Cache and run outputs are
  ignored by Git. Offline inference is default; HF_HOME/--hf-home overrides work.
- Real RTX 3070 run succeeded: estimated camera XYZ [0,0,1.626728] m versus true
  cube center [0.000005,0.002106,1.073236] m, discrepancy 0.553496 m. Detector box
  covers the red cube, but depth accuracy remains inadequate. No correction fitted.
  Evidence: control/sim/runs/rgbd-comparison-02/comparison.json. Initial missing-cache
  failure remains in -01. Saved revisions, package versions, timing and code hash.
- Enabled shadows and added configurable resolution/optional desktop OpenGL;
  verified 1280x960 CPU render. OpenGL GUI viewing remains untested here.
- Verified 94 tests pass, one historical staged-data test fails on its frozen
  /mnt/c/... manifest path. All five simulation checks pass, including independent
  ray-hit depth validation. Frozen datasets, reports and phase-01.md were preserved.
- User installed SciPy (verified 1.18.1) and CUDA toolkit. No packages installed by
  the agent. Host CUDA sees RTX 3070; restricted sandbox CUDA checks report false.
- Updated README, phase-02.md, checkpoint and learn.md with findings, recovery,
  geometry logic, commands, limitations and next steps. Phase-one pipeline paused.


## 2026-10-12 - Phase 2 eye-to-hand calibration and depth investigation

- Implemented calibration/solve_handeye.py using cv2.calibrateHandEye PARK.
  Inputs are gripper-to-base and marker-to-camera in meters; gripper-to-base
  poses are inverted for eye-to-hand. Output is optical camera-to-robot-base.
  Added SE(3)/rotational-excitation validation and rigid-mount closure metrics.
- Added simulated 12-pose capture with an actual rendered ArUco texture at the
  gripper tip, a constant rigid mounting transform, articulated SO-101 joint
  configurations, Bullet LINK-frame FK, ArUco detection, IPPE_SQUARE solvePnP
  and LM refinement. Removed the base inertial offset when forming base-frame
  poses. No simulator camera/mount truth is passed to the solver.
- Saved images, texture/mesh, FK/PnP pairs, detected corners, acquisition audit,
  result matrices and metrics. Initial run retained in handeye-01; final observed
  tilt/PnP quality gate avoids nearly frontal planar ambiguity without selecting
  samples by truth error. 12 accepted poses span multiple positions/rotation axes.
- Final 1280x960 handeye-02: camera translation error 0.469 cm, rotation 0.194 deg;
  mean 3D corner alignment 0.802 cm, image reprojection 4.343 px, center closure
  scatter 0.602 cm. Standalone solver reproduces the capture result exactly.
- Approximate Aurora930 Pro 640x400 run retained in handeye-aurora-example-01:
  camera translation error 4.675 cm, corner alignment 2.422 cm, reprojection
  8.596 px. Low marker pixel counts and planar PnP remain accuracy limitations.
  Image reprojection is in pixels; physical 3D errors are separately labeled cm.
- User identified Hiwonder Aurora930 Pro and said mount is undecided. Added an
  explicitly approximate product-spec profile, camera-config CLI support and
  measured-intrinsics off-axis projection. Real mounting/intrinsic matching
  remains pending; a moving wrist would require eye-in-hand instead. Recorded
  conflicting manufacturer FOV figures and unit-specific calibration workflow.
- Depth diagnosis replays original RGB identically: SAM/true-cube IoU 99.48%,
  rendered depth and physics ray agree within 1.5 mm, but learned median Z is
  1.6267 m versus sim surface 1.0622 m on identical pixels. Isolated learned
  metric-depth discrepancy for this synthetic frame; no correction fitted and
  no perception/localize.py edits. Evidence: depth-audit-01/diagnosis.json.
- Fixed relocated-dataset test access via explicit SPATIALSENSE_SUNRGBD_ROOT,
  retaining the old WSL root as the default and leaving the frozen manifest
  untouched. Documented symlink/bind mount and fresh-manifest alternatives.
- Full verification: 99 passed in 3.20 s with the runtime root override; four
  hand-eye tests plus existing simulation checks. A float32 projection assertion
  needed 1e-7 absolute tolerance, with no change to production geometry.
  Preservation audit: 442 frozen files checked, zero changes. No dependencies
  installed by the agent; existing OpenCV 4.13/ArUco used and recorded in
  requirements-calibration.txt. User-installed SciPy/CUDA remain in place.
- Updated README, phase-02.md, checkpoint, learn.md, handeye-calibration.md and
  dataset-paths.md with guides, technologies, equations, commands and limitations.
  Next: decide real mount, retrieve measured RGB intrinsics, improve marker
  observability and validate independently before collision-aware motion work.


## 2026-10-12 - Fixed external camera, held-out poses and model-target simulation

- User confirmed an external fixed camera separate from the robot, then deferred
  hardware connection and asked to continue with the existing models/datasets.
  Eye-to-hand remains correct. Physical measured intrinsics/extrinsics are pending;
  no hardware access/SDK installation or measured-camera claim was made.
- Exported exact ideal simulator intrinsics from its configured projection:
  fx=fy=461.035710 px, cx=320, cy=240 for 640x480 / 55-degree vertical FOV.
  sim_intrinsics.json explicitly records physical_measurement=false. Explained
  intrinsics (internal pixel geometry) versus extrinsics (camera-to-base placement)
  and why PnP/back-projection require the matching image calibration.
- Added --validate-from mode: load frozen camera transform, capture 12 new poses
  with seed 73 versus fit seed 42, exclude training-near joint/position samples,
  retain acquisition rejection audits, and evaluate without calibrateHandEye/refit.
  Both source matrices/hashes verified unchanged; minimum train/test tip gap
  3.019 cm. Saved images, poses, results and validation-audit.json separately.
- HD held-out result: mean 3D corner alignment 0.709 cm, reprojection 4.760 px;
  approximate 640x400 Aurora-profile held-out result: 3.606 cm and 8.517 px.
  Captures accepted 12/23 and 12/36 candidate attempts respectively; rejected
  detections/views/low poses are retained. No hardware accuracy claim made.
- Added predict_scene.py: default replay of saved real model prediction after
  exact RGB match, optional --infer for fresh unchanged locate_object call using
  cached weights, and camera->base->world conversion via the solved calibration.
  Magenta sphere is the MODEL target; cube truth is comparison-only. Model target
  remains 55.05 cm off and 27.70 cm below the tabletop. IK/controller is not added.
- Added --live persistent orbitable PyBullet window and headless capture of input
  RGB, sim depth, intrinsics, fixed-camera target view and alternate target overview.
  Headless rendering/overview inspected; desktop live interaction remains untested
  in this headless agent run. Old one-shot scene/compare commands remain available.
- Verified 101 tests pass in 3.08 s with the documented local SUNRGBD root override.
  Added frozen-calibration camera-compatibility and calibrated-target transform
  order tests. Rechecked 442 frozen hashes: zero changes. No dependencies installed.
- Updated README, checkpoint, phase-02.md, handeye-calibration.md, Aurora example
  profile and learn.md with current mount decision, simulation-only workflow,
  intrinsic provenance, validation limits, commands and next steps. Existing
  SUN/REAL benchmark geometry remains tied to its own cameras and is preserved.
- Next: improve model-depth/marker accuracy, define target tolerances, and implement
  simulation reachability and collision-aware IK/reach control. Retrieve real
  unit intrinsics/physical pose when hardware is connected later.


## 2026-10-12 - Direct viewer navigation and clearer HD simulation

- Added `python -m control.sim.viewer` as the persistent interactive entry point,
  with automatically timestamped run directories. VS Code has a dedicated
  **SO-101: Interactive simulation** F5 launch using `.venv-linux`.
- Added plain left-drag orbit, right/middle-drag pan, keyboard orbit/pan/height,
  +/- zoom, overview/top/front/side/sensor-pose presets, cube/model focus,
  screenshot capture, help and clean exit. Existing `predict_scene --live`
  shares these controls; `scene --gui` now stays open after its sensor capture.
- Added presentation-only floor, table legs/frame, 10 cm grid, schematic fixed
  external camera stand, brighter contrasting materials and lighting/shadows.
  OpenGL window starts at 1600x1000. High screenshots use 3200x2000 TinyRenderer
  plus Lanczos downsampling to HD; standard reduces capture/shadow cost.
- Kept sensor camera/K and solved calibration independent of viewer navigation.
  Decorative changes happen after exact model-input RGB verification; fixtures
  add no collision geometry. No dependencies, model weights or perception source
  were changed. The current target discrepancy remains 55.05 cm.
- Actual desktop check ran OpenGL 4.6 on Mesa Intel UHD. First navigation check
  exposed asynchronous GUI camera reset/read-back; authoritative controller state
  fixes fresh inputs being overwritten by stale state. Successful repeat read
  changed actual GUI camera pose after synthetic input and exited cleanly.
  Evidence: viewer-opengl-02/navigation-check.json; failed first run retained.
  Older scene GUI also completed its timed check under scene-gui-01.
- Added five navigation/isolation regressions; full suite 106 passed in 4.30 s
  with the documented local SUNRGBD root override. Verified 442 frozen hashes
  unchanged, including historical phase-01.md. RGB replay is exact; metric depth
  matches the preceding target viewer bitwise (earlier comparison differs by
  at most 0.02432 mm, recorded explicitly). localize.py SHA-256 still matches.
  Final captures/audit: control/sim/runs/viewer-quality-03/.
- Updated README, living checkpoint/phase-two guide, learn.md and the new
  docs/simulation-viewer.md with commands, controls, technologies, camera-state
  logic, quality limits and reproduction steps. No physical camera is required.
- Next: evaluate target accuracy/tolerances on controlled scenes, then implement
  reachability and collision-aware IK in simulation. Real camera measurement
  remains deferred until hardware connection.


## 2026-10-12 - Depth error explained and accuracy improvements planned

- Rechecked saved inference, same-pixel depth/mask audit, calibration, cached
  metric checkpoint configuration and phase-one correction application. Confirmed
  learned median Z 1.626728 m versus sim surface 1.062184 m: 53.15% excess.
  The cube mask IoU is 99.48%; wrong learned metric depth dominates this frame.
- Added saved-frame analytical evidence under
  control/sim/runs/depth-explanation-01/analysis.json. The downward optical ray
  maps excess depth into 30.55 cm downward displacement; solved target height
  is 0.47297 m versus the 0.75 m tabletop. The static collisionless pink marker
  did not fall. Exact versus solved camera extrinsics changes it only 3.717 mm.
- Distinguished surface/center references: simulated surface depth through solved
  calibration is 1.476 cm from cube center in the saved-frame calculation.
  A known-height plane demo gives 7.891 mm for this one cube ray, explicitly
  not a general or implemented estimator. Single-frame ratio 0.652958 is an
  oracle illustration, not a validated learned-depth correction.
- Verified metric indoor max_depth=20 and consulted official model/configuration
  documentation. Indoor metric training uses synthetic Hypersim; specific
  renderer/workspace mismatch and the small 22x24-pixel cube are plausible
  contributors, not individually isolated causes. Existing SUN/REAL evaluations
  did not fine-tune the depth network. Historical correction changes only front
  distance, not the camera XYZ used by the viewer.
- Added docs/depth-accuracy-plan.md and updated learn.md, checkpoint, phase-two
  guide and README with causes, formulas, sources, ranked remedies and next steps.
  Recommend explicitly labeled raw-monocular versus sim-RGB-D comparison under
  the predicted mask, consistent target definitions and held-out scene evaluation;
  consider known-table geometry, fitted correction/model improvements separately.
  Documented why height clamping leaves 46.51 cm lateral error and why changing
  hand-eye calibration to hide depth bias is inappropriate.
- No correction, inference changes, training, model downloads or package installs
  performed. Analytical checks completed; all 442 frozen hashes and localize.py
  SHA-256 still match. The previous 106-test code-suite result remains current;
  this documentation/analysis task did not rerun it. Physical hardware deferred.


## 2026-10-12 - Generic external depth injection and default sim RGB-D localization

- Added optional external_depth_map=None to locate_object, as explicitly requested.
  A supplied aligned HxW floating-point optical-Z map in meters replaces get_depth
  directly; omission preserves the monocular API behavior. Detection, SAM,
  filtering, back-projection, statistics, return schema and input data stay
  unchanged. Invalid maps do not silently fall back to the learned model.
- Added explicit shape/type validation and documented registration/units as the
  acquisition adapter's responsibility. The API has no sim-specific logic and
  can accept future Aurora aligned metric output through the same parameter.
  No camera SDK/hardware integration or automatic dependency install was added.
- Wired compare_cube, comparison CLI and model-target viewer to use same-capture
  PyBullet metric depth by default. Viewer --depth-source monocular runs fresh
  learned depth; replay preserves saved comparisons. --infer remains compatible
  with the new fresh-inference default. Saved runs identify the depth source and
  include complete comparison/RGB files for replay. No pick-and-place/IK
  controller exists yet; this updates its localization prerequisite.
- Real cached-weight CUDA run loaded Grounding DINO and SAM only, never Depth
  Anything. Detector/mask fields match the baseline. Camera XYZ=(0,0,1.062184) m;
  solved-calibration world target=(0.156637,-0.007044,0.778630) m. Center discrepancy
  improved from the saved raw 55.050 cm to 1.476 cm; target is above the table.
  This is depth-backed surface localization on one scene, not learned-model
  retraining or validated center/grasp accuracy. Evidence and preservation audit:
  control/sim/runs/external-depth-viewer-01/. Explicit old replay also completed
  under external-depth-replay-01 and matches the prior world target exactly.
- Full suite: 120 passed in 5.17 s with the local SUNRGBD override; fourteen new
  cases cover bypass/equivalence, invalid maps/no fallback, shape/type errors,
  input immutability, early returns and rendered-depth geometry. A float32 median
  fixture was corrected to use the same float64 convention as back-projection.
- Historical protected-source verification correctly detected the authorized
  localize.py version change. Archived its exact original bytes/hash in
  docs/archive/localize-before-external-depth.py; historical test and combined
  report reader now resolve that snapshot, without changing expected hashes or
  frozen provenance. Current source has its own hash in new run reports.
  Verified all 442 frozen files unchanged, including phase-01.md. No weights or
  dependencies downloaded/installed; existing cached models used offline.
- Updated learn.md, README, checkpoint, phase-two, viewer, hand-eye and depth-plan
  living docs; added docs/external-depth.md with API usage, source selection,
  alignment/units, future Aurora contract, validation and preservation details.
- Next: multiple-position/occlusion evaluation and explicit center/grasp target
  definition, then reachability and collision-aware IK. Aurora acquisition waits
  for connected hardware and measured/validated sensor calibration.

### 2026-10-12 — Grasp-center mode and exact-transform error separation

- Added generic `target_mode='grasp-center'` to locate_object: full mask pixel
  centroid back-projected at median finite positive depth. Both learned and
  externally supplied depth work. Existing filtering and p10 diagnostic remain.
  Public `front-surface` default preserves dataset evaluation and return schema;
  its XYZ already used coordinate-wise surface medians, not p10 depth.
- Fresh sim comparison/viewer uses grasp-center; --target-mode front-surface
  restores the prior target. Saved replay retains its original mode. No IK or
  pick-and-place controller is claimed or added in this target-selection task.
- Added per-target exact-transform versus solved-calibration vector breakdown
  to viewer target.json, including residual and calibration displacement norms.
  No truth-derived offset or oracle mask enters production inference.
- Offline real CUDA Grounding DINO/SAM run completed using existing cached models
  and rendered metric depth; Depth Anything not loaded. New solved center error
  1.4798 cm versus previous 1.4764 cm, exact-transform residual 1.1269 cm,
  calibration displacement 0.4007 cm. Norms do not add; the error vectors do.
- Oracle visible-mask diagnostic still yields 1.1393 cm center error; SAM/oracle
  target displacement only 0.153 mm. Evidence supports surface-versus-volume
  target definition as the main remaining limitation, with rendering sampling
  also included. This does not demonstrate improved center/grasp accuracy.
  Evidence: control/sim/runs/grasp-center-01/{comparison,target,verification}.json.
- Validation: 126 tests passed in 4.81 s using the local SUNRGBD root override.
  Added both-source/centroid/depth-hole/pixel-origin/default-parity/bad-mode and
  vector-decomposition checks; existing rendered integration exercises new mode.
  Corrected an analytic fixture's centroid sum and used float64 median to match
  existing back-projection precision. All 442 frozen files unchanged.
- Archived pre-change localize.py under docs/archive/localize-before-grasp-center.py
  with SHA-256 7b296ef55b59fd48e6256a80dec7c8122af22b8838f16e68da81a07b31d7de23.
  Historical archives, reports, datasets and docs/phase-01.md preserved.
- Updated README, learn.md, checkpoint, phase-two, external-depth, viewer,
  hand-eye and accuracy docs; added docs/grasp-center.md with reproducible usage,
  API semantics and measured error decomposition. No dependency/model installs.
- Next: choose contact versus volume-center target, estimate geometry with
  explicit assumptions, validate held-out positions/orientations/occlusions,
  then implement reachability and collision-aware IK.

### 2026-10-12 — RGB-D-only 18-position/height sweep with signed XYZ errors

- Added control.sim.evaluate_rgbd: preset six XY locations at three support
  heights (0, 8, 16 cm), physically settled cube on table/gray pedestals, same
  fixed camera and solved calibration. Runs real detector/SAM with aligned
  metric depth and grasp-center only; never invokes monocular inference.
- Main 640×480 run: control/sim/runs/rgbd-sweep-640-01. Saved per-scene RGB/depth,
  complete reports, preset manifest, evaluator snapshot/hash, signed XYZ CSV,
  labeled Markdown comparison, aggregates, contact sheets and detection overlays.
  World XYZ errors and camera XYZ errors are separate; signed components,
  absolute errors, RMSE and extrema accompany horizontal/3D magnitudes.
- All 18 returned API ok, but mean 3D error is 12.140 cm and maximum 39.521 cm.
  Mean absolute world XYZ=(5.729,7.863,4.399) cm; mean absolute camera XYZ=
  (3.698,8.079,5.666) cm. No wrong-object rows excluded. Saved overlay review:
  6 table selections, 8 pedestal-inclusive selections, 4 tight cube selections.
  These are manual box-review descriptions, not mask IoU or grasp-success labels.
- Exact-transform mean error remains 12.155 cm; mean calibration displacement
  0.402 cm. Large residuals demonstrate semantic target-selection failure despite
  aligned depth. Tight-cube subset error 1.421–1.493 cm is not overall accuracy.
- Initial run rgbd-sweep-01 inherited calibration-capture 1280×960 resolution;
  kept it intact (mean 6.133 cm, maximum 39.552 cm). Corrected runner to read the
  current localization camera configuration and verify matching extrinsic pose.
  Main sweep reran the identical preset positions at viewer 640×480 resolution.
  Both runs are preserved separately; no resolution-based routing or tuning.
- Earlier monocular and RGB-D single-scene numbers are explicitly historical
  before/after reference only, with source hashes. Not rerun, not paired to the
  new positions and never included in current sweep aggregates.
- Validation: 129 tests passed in 4.64 s; added signed frame/axis, component-vector,
  failure-accounting and fixed-coverage tests. Verified 18 reports use only
  detector/segmenter models, decomposition identities and source snapshot hash.
  All 442 frozen artifact hashes unchanged. No dependencies or weights installed.
- Added docs/rgbd-comparison.md and docs/rgbd-sweep.md; updated checkpoint,
  phase-two, grasp-center and depth-accuracy docs, README and learn.md.
  Preserved frozen datasets/reports and historical docs/phase-01.md.
- Next: improve target selection/rejection, validate on separate scenes, then
  geometry-based contact/center estimation and reachability/collision-aware IK.

### 2026-10-12 — Specific DINO sim prompt and original confidence audit

- Traced original sim caller query `the colored cube` through existing detector
  normalization: actual processor input was already `the colored cube.`. Changed
  sim/sweep query to `a red cube.`; dataset caller queries remain unchanged.
- Confirmed unchanged box_threshold=0.35 and text_threshold=0.25. Original reports
  did not serialize thresholds; values recovered from unchanged defaults and
  the no-override call path. Future comparison reports store processor text and
  defaults; future sweep rows also include chosen detection confidence.
- Extracted all 18 original 640×480 scene confidences into a separate labeled CSV
  with source hashes: control/sim/runs/query-confidence-audit-01/. Tight-cube
  range 0.494232–0.584999; wrong/inclusive range 0.484206–0.584154. No single box
  threshold cleanly separates them. Wrong P06 (0.584154) outranks tight-cube P10
  (0.494232); threshold tuning alone cannot resolve the semantic selection.
- Inspected installed Transformers postprocessing: box score is max sigmoid token
  score, while text_threshold controls phrase extraction. This wrapper ignores
  returned phrase labels, so changing text_threshold alone does not change its
  chosen boxes. Scores are not calibrated probabilities of correct detection.
- No new-prompt inference run or accuracy claim in this task. Preserved all 81
  original sweep files and all 442 frozen artifact hashes. No installations.
- Validation: 129 tests passed in 4.44 s; sim interface asserts exact new query
  and report thresholds. Added docs/detection-query-audit.md, updated checkpoint,
  phase-two, sweep guide, README and learn.md. Next: matched new-prompt sweep at
  unchanged thresholds in a fresh directory, followed by held-out validation.

### 2026-10-12 — Reject oversized detections before segmentation and XYZ

- Added optional validated BoxSanityConfig/check_box_sanity and locate_object's
  box_sanity parameter. Sim enables the 3.5 cm prior; dataset default stays off.
  Check runs after top-confidence selection, before SAM, learned depth and XYZ.
- Reject above 10% image area or six times fx*fy*(size/Z)^2, using conservative
  p10 valid aligned box depth (25 samples, 50% coverage). Missing/insufficient
  depth requests review; no silent physical-check bypass or monocular fallback.
  Area-only mode is explicit. Thresholds are configurable heuristics, not fitted
  grasp tolerances or an exact perspective envelope.
- Rejected/review detections preserve confidence, box and gate measurements but
  return no position. No automatic candidate substitution. Viewer stops on non-ok
  targets; sweep retains rejection rows. This is separate from reachability/IK.
- Added reproducible saved-box audit at control.sim.audit_box_sanity. Original
  18-scene replay: 6 table boxes rejected by image area, 8 pedestal-inclusive
  boxes by projected size, 4 tight cube boxes retained. Retained ratios 2.17–2.39;
  oversized ratios 17.54–27.66. Evidence: control/sim/runs/box-sanity-audit-01/.
  This is counterfactual replay, not new detector/prompt inference or a claim of
  18 successful detections. Candidate coverage after this check is 4/18.
- Validation: 143 tests passed in 4.56 s, including depth/intrinsic sensitivity,
  invalid config/depth coverage and early rejection even at confidence 0.99.
  Existing rendered RGB-D integration passes with its actual small-object box.
  All 81 original sweep files and 442 frozen artifacts unchanged; pre-gate
  localize.py archived under docs/archive/localize-before-box-sanity.py.
- Updated learn.md, README, checkpoint, phase-two, sweep and query audit docs;
  added docs/box-sanity.md. No dependency/model installation or download.
- Next: fresh specific-prompt/gate evaluation reporting rejection coverage and
  XYZ errors, then candidate recovery and independent reachability/collision IK.

### 2026-10-12 — Identical-scene RGB-D before/after rerun

- Completed all 18 original 640×480 scenes with `a red cube.`, unchanged detector
  thresholds 0.35/0.25 and the new size gate. Real cached Grounding DINO/SAM CUDA
  inference; no learned depth or installations. New evidence rgbd-red-gated-640-01.
- Added control.sim.compare_sweeps and paired CSV/Markdown/JSON under
  control/sim/runs/rgbd-paired-01. Verified exact RGB/depth array equality for all
  18, same presets/camera/K/calibration, equal settled truth, and CSV/report
  consistency. Original CSV is the before source; hashes recorded.
- After: 17 ok, one detection_rejected (P14 table box, confidence 0.487953,
  49.12% image area). No SAM/XYZ for that case; no placeholder zero or reselection.
  Sweep completed all reports; exit 1 denotes the recorded rejection.
- On the SAME 17 retained scenes: mean 3D error 10.529 → 1.438 cm; maximum
  33.892 → 1.531 cm. Original all-18 mean12.140/worst39.521 cm reported separately
  with coverage, avoiding denominator confusion. New mean absolute world XYZ
  (0.645,0.716,1.055) cm; camera XYZ (0.122,0.168,1.075) cm. Full signed per-scene
  XYZ before/after, confidence, gate reason and error deltas saved in paired CSV.
- Saved new detector overlays/contact sheet; 17 returned boxes target cube-scale
  regions and P14 still targets the table but is stopped. This measures combined
  prompt+gate effects on repeated scenes, not isolated attribution or held-out
  generalization. Earlier monocular numbers remain historical only.
- Validation: 145 tests passed in 4.41 s; added duplicate-ID and signed-error/
  rejection-denominator checks. All 81 original sweep files and all 442 frozen
  artifact hashes unchanged. Comparator source snapshot and verification saved.
- Added docs/rgbd-paired-comparison.md; updated checkpoint, phase-two, sweep,
  query/gate guides, README and learn.md. Next: inspect P14 for candidate recovery,
  independently validate selection, then center/contact geometry and IK.

### 2026-10-12 — P14 full candidates and height-specific visibility diagnosis

- Reran cached DINO on actual saved P14 RGB with `a red cube.`, thresholds
  0.35/0.25. Full production list has two candidates: table 0.487953335,
  pedestal-sized 0.469176203. Top result reproduces saved box/score. Both fail
  plausibility (49.12% image; 17.37× expected area respectively).
- Exported all 900 raw proposals separately; diagnostic oracle-bbox-overlap
  search finds strongest cube-overlapping score 0.162236944, below cutoff.
  No threshold, production selection or fallback policy changed.
- Corrected scene correspondence: same XY is P02/P08/P14 (0/8/16 cm support);
  P01 has negative Y and is included separately as requested. Saved labeled
  full RGB side-by-side, context crops, candidate overlay and raw-proposal CSV.
- Exact RGB/depth replay of all four scenes passed. Simulator masks before/after
  removing robot without stepping physics show P14 visible cube pixels 97/339,
  242 obscured (71.39%); other three have zero robot occlusion. Cube fully in
  frame and no robot contact. Gripper blocks cube at raised height; slight
  darkening is observed but shadow contribution is not independently isolated.
- Added control.sim.inspect_p14 and docs/p14-candidates.md; evidence under
  control/sim/runs/p14-candidates-01/. Cached detector only; no installs/downloads.
  Source compiles; inference reproduction and four capture assertions passed.
  442 frozen hashes, 81 original sweep hashes and both paired CSV hashes match.
- Updated checkpoint, phase-two, gate/paired docs, README and learn.md. Next:
  camera-clear arm rest/viewpoint trial as a separate scene change, preserving
  the existing paired baseline and rejection of both oversized candidates.

### 2026-10-13 — Controlled P14 occlusion-severity sweep

- Added diagnostic control.sim.occlusion_sweep (prepare/infer). Original P14
  cube/camera/support/light parameters fixed; only shoulder_pan varies. Geometry
  scan 0..0.18 rad in 0.001 rad steps chooses target occlusions before any model
  scores are observed. No physics steps after resetting the arm; cube pose fixed.
- Four measured severities: 19.764%, 39.823%, 55.162%, 71.386% (272/204/152/97
  visible pixels of 339). Cube DINO scores: 0.636352, 0.584911, 0.513555, 0.162237
  with `a red cube.` and unchanged 0.35/0.25 thresholds. First three selected cube
  boxes pass gate; last selects table at 0.487953 and is rejected.
- Highest tested pass 55.16%, lowest tested failure 71.39%; no exact cutoff,
  interpolation or universal tolerance claim. Cube association uses diagnostic
  oracle-bbox IoU>0.3, never production selection. Shadows/context can vary with
  arm pose despite fixed lighting parameters. No SAM, XYZ or grasp trial claimed.
- Evidence control/sim/runs/p14-occlusion-01/: source snapshot, all geometry search
  poses, four RGB/depth captures, joint angles, candidate reports, 900 raw
  proposals per pose, results CSV/JSON and side-by-side images.
- Validation: cube-pose invariance and selected-pose cube/pedestal nonpenetration,
  original P14 endpoint RGB/depth identity, four public detector calls plus raw
  exports and matching cutoff counts, detector-only loading, source compilation
  and saved-result arithmetic. 442 frozen hashes, 18 persisted original report
  hashes and both paired CSV hashes unchanged. No packages/weights installed.
- Added docs/p14-occlusion-sweep.md; updated checkpoint, phase-two, P14/gate docs,
  README and learn.md. Production pipeline unchanged. Next refine 55.16–71.39%
  and validate across other occluder directions/positions before choosing a margin.

### 2026-10-13 — Perception-driven physical pick-and-lift, 20 randomized positions

- Added control.sim.pick_lift: aligned RGB-D + grasp-center + existing size gate,
  solved hand-eye transform, bounded SciPy/PyBullet-FK IK, actual joint motor
  approach/descent, revolute-jaw closure and physical-contact lift/hold. Planning
  robot is isolated; no attachments, cube teleports or truth corrections in
  scored control. Camera/calibration pose checked; Depth Anything not loaded.
- Fixed 20 uniform XY draws, seed20261013, X[-0.070,0.065] m, Y[-0.080,0.080] m,
  one red35 mm/50 g cube, fixed camera/home, one attempt each. All positions and
  model/controller assumptions recorded before inference. Three explicit oracle
  development runs are separate and excluded; final TCP/1 Nm setup frozen first.
- Result **18/20 success (90%)**; perception0, calibration/reach2, grasp-mechanics0.
  All18 executed grasps maintained two-jaw contact throughout1s hold and cube
  rise6.860–7.429 cm. Criterion >=5 cm throughout hold, >=90% both-jaw contact,
  final TCP distance<7 cm; no peak-only or screenshot scoring.
- T05/T17 stopped at preflight: lift IK residuals5.481/6.076 mm exceed fixed5 mm
  tolerance, with wrist-flex at limit. Planner-only exact-extrinsics checks still
  yield5.120/5.743 mm; no relabeling. Categories are first-failing-stage labels,
  not proof calibration is wrong or no other feasible configuration exists.
- Evidence: control/sim/runs/pick-lift-random20-01/ (20-row CSV, source/manifest,
  RGB-D, complete perception/IK/motor logs, contact trajectories, phase images,
  outcomes contact sheet, failure diagnosis and verification). Requested sequence
  ends at lift; no destination transfer/release or real-robot performance claimed.
- Validation:146 tests passed in5.45 s; all18 success contact traces rechecked,
  all20 seed positions/source/calibration hashes verified, detector/SAM-only
  models. All442 frozen hashes,18 original report hashes and both paired CSVs
  unchanged. No installations or model downloads.
- Added docs/pick-lift-benchmark.md and docs/pick-lift-results.md; updated README,
  checkpoint, phase-two and learn.md. Next improve IK feasibility on separate
  development cases, test held-out coverage, then add destination placement.


## 2026-10-13 — Step 5 pick-and-place recording

- Added control/sim/record_demo.py and placement-scoring tests. Replayed T01 only
  after bitwise RGB-D equality; recomputed solved-calibration target, regenerated
  original SAM mask from archived DINO box. Mask centroid matches original.
- Extended real joint/contact control through 5 cm transfer, lower, release,
  retreat and settle. No cube attachment, teleport or truth-based target correction.
  Development and recorded placement both pass: 1.674 cm XY error, 0.011 mm height
  error, stable table contact and no robot contact; held lift 7.390 cm.
- Completed control/sim/runs/placement-video-04/pick-and-place.mp4: 28.5 s,
  1280×800 H.264, 10 fps, 285 frames, full decode verified. Includes live fixed
  camera, overview, frozen initial SAM-mask crop, actual pink calibrated target
  (1.46 cm center error), physical placement, and Step 5 success table.
- Paired browser playback page and docs/pick-and-place-video.md explicitly retain
  18/20 (90%) as PICK-AND-LIFT performance: 0 perception, 2 calibration/reach,
  0 grasp-mechanics failures. One placement demonstration is not a randomized
  placement success rate. Original benchmark artifacts are unchanged.
- Three interrupted recording attempts are retained separately. Profiling located
  slow TinyRenderer calls; final presentation uses shadow-free source views and
  reuses static pauses, while original shadowed inference input remains unchanged.
- Validation: 148 tests pass with local SUNRGBD-root environment override; first
  full-suite run exposed frozen old WSL manifest path. No manifest edits or
  dependency installations. All 442 frozen-file hashes still match.
- Updated README, checkpoint, phase-02 and learn.md. Next evaluate complete
  transfer/release across the randomized set and then held-out positions.


## 2026-10-13 — All 20 positions: placement evaluation and failure-inclusive video

- Added control/sim/placement_sweep.py: reran all original randomized positions,
  preserving RGB-D identity, archived aligned-depth/grasp-center predictions,
  solved hand-eye transform and original pick controller. No retries or retuning.
- Extended 18 successful lifts through +5 cm world-Y transfer, lowering, release,
  retreat and a 240-sample settled-placement check. Full result:15/20 (75%);
  0 perception,2 calibration/reach,3 grasp/placement-mechanics failures. Among
  18 executed placements,15 pass (83.3%). Original lift rate remains18/20 (90%).
- T05/T17 still reject lift IK at5.481/6.076 mm. T08/T11/T19 release stable cubes
  but miss2.5 cm XY tolerance at2.979/2.739/2.776 cm. Diagnostics record full XYZ
  error and decompose TCP tracking, held-object offset and release/retreat drift;
  lowering TCP errors are only0.204/0.376/0.601 mm. Categories identify stages,
  not exclusive root causes. No failed trials excluded.
- Added control/sim/placement_video.py: every trial shown, including stationary
  IK rejection cards and actual placement misses. Recorded physics playback at4x,
  initial SAM inset, fixed camera, pink pickup and green destination markers.
  Visualization resets only replay measured states; evaluator uses real motors/
  contacts. All20 regenerated SAM-mask centroids match originals.
- Evidence control/sim/runs/placement-random20-01: CSV, all20 per-trial state/contact
  traces, source/manifest, diagnostics, position map, verification; video/index.html
  offers trial-seek buttons and full table. MP4:150.2 s,751 frames,1280x800 H.264,
  full decode passes. In-video stable-sample count includes proximity checks.
- Validation:148 tests pass with local dataset-root override; original positions,
  result hashes, all20 RGB-D inputs and lift outcomes match;18 held-lift/contact
  and settle traces rechecked. All442 frozen hashes unchanged. No installations.
- Updated README, checkpoint, phase-02, learn.md and docs/placement-random20.md.
  Next develop held-object offset/release control and improved constrained IK
  separately, freeze changes, then validate matched and held-out positions.
