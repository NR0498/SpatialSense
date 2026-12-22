an# SpatialSense

Zero-shot RGB object localization for the first phase of a tabletop robot project.
Phase one preserves the perception evaluations; phase two adds simulated SO-101
control. The user has tested physical SO-101 teleoperation; the Aurora930 Pro
has now produced real RGB/depth frames and device-reported intrinsics.

The new [prompt-driven physical pick-and-place guide](docs/prompt-pick-place.md)
has setup stages, commands and the current blockers. Start with
`.venv-linux/bin/python -m control.robot doctor --profile calibration/so101-hardware.json`.
Saved-frame prompt inspection works now; physical execution requires measured
camera/robot/tool/tray calibration and supervised commissioning. Unknown-size
grasp proposals are implemented, but physical picking is not yet validated.
SmolVLA comparison is removed; VLA fine-tuning is deferred until failure evidence
shows a need.

Open the live camera with `.venv-linux/bin/python -m scripts.live_aurora930`
or select **Aurora930: Live RGB-D camera** in VS Code and press F5. It displays
RGB, SDK-aligned depth and an edge overlay; **S** saves a snapshot, **Q/Esc**
closes it. The one-call diagnostic is
`.venv-linux/bin/python -m scripts.test_aurora930_rgbd`.
All camera output stays under `data/camera/aurora930/`.
[Live camera, units, alignment and coverage evidence](docs/aurora-live-rgbd.md).
The matching SDK guide confirms raw depth is uint16 millimeters. After mounting
and bypassing an unstable USB extension/hub, the current30-frame baseline has
55.15% whole-image and91.52% diagnostic cube-region depth coverage. Real-distance
and controlled-edge checks are deferred; these captures are not yet admitted
to physical localization.

For a fresh random pick-and-place video in the current Linux environment, run:

```bash
.venv-linux/bin/python -m control.sim.random_demo
```

The live window shows fixed-camera RGB, the arm, depth readings and the actual
initial detection/segmentation. Every run records an MP4 with a new object and
random pickup/drop positions. [Commands, controls and outputs](docs/random-pick-place-demo.md).

Cube gripping now uses compound jaw collisions and controlled release. A fresh
paired 28-position test improves full placements from17/28 to27/28; small cubes
pass7/7 and large cubes6/7. [Methods, accuracy and remaining IK failure](docs/cube-grip-improvement.md).

## Project story and engineering presentation

Read the [complete beginner guide](docs/project-learning-and-presentation-guide.md)
for the chronological what, why, how, alternatives and evidence. The
[engineering review package](docs/presentations/engineering-review-2026-10-15/README.md)
contains a 28-slide editable PowerPoint with speaker notes, three embedded demo
videos, PDF handout and offline viewer. It distinguishes simulator evidence from
future hardware/production acceptance.

The [research positioning review](docs/novelty-and-research-direction.md) compares
this prototype with existing Grounded SAM, RGB-D and language-driven robot systems
and lays out a testable direction for a distinct contribution.

## Connected SO-101 follower

The follower USB controller was identified by unplugging only the leader:
`/dev/serial/by-id/usb-1a86_USB_Single_Serial_5AE7045188-if00`
(currently `/dev/ttyACM0`). Read-only joint access now succeeds. The active
profile uses the project motor-calibration copy under ID `so101_follower`,
verified against live registers without rewriting them. Use
`python -m control.robot.calibration_audit --profile calibration/so101-hardware.json --output NEW_REPORT.json`.
[Connection history and current audit](docs/so101-hardware-connection.md).

## Environment

Run Python in Ubuntu WSL; edit files and view previews from Windows.
The verified project environment is Python 3.11 at
`~/.local/share/spatialsense/venv`. The working directory in WSL is
`/mnt/c/projects/spritle_software/3d-vision`.

```bash
uv venv --python 3.11 ~/.local/share/spatialsense/venv
uv pip install --python ~/.local/share/spatialsense/venv/bin/python -r requirements.txt
source ~/.local/share/spatialsense/venv/bin/activate
python -m pytest tests -q
```

The exact installed WSL dependencies are recorded in requirements-wsl.lock.txt.
Model weights download from official Hugging Face repositories on first use.
Use HF_HOME to choose a cache directory, SPATIALSENSE_OFFLINE=1 after caching,
and SPATIALSENSE_DEVICE=cpu or cuda to override automatic device selection.
SPATIALSENSE_DEPTH_REVISION, SPATIALSENSE_DETECT_REVISION, and
SPATIALSENSE_SEGMENT_REVISION can pin checkpoint commits reported by the smoke test.
Images remain local; inference is performed on your machine.

## Perception

```python
import numpy as np
from PIL import Image
from perception import locate_object

image = np.asarray(Image.open("scene.jpg").convert("RGB"))
result = locate_object(
    image, "cup",
    intrinsics={"fx": 525, "fy": 525, "cx": 319.5, "cy": 239.5},
)
print(result)
```

Replace those example intrinsics with the real camera calibration.
RGB input is uint8. Coordinates are X right, Y down, Z forward, in meters.
The front-surface distance is the 10th percentile of positive finite Z inside
the predicted SAM mask. XYZ is the median back-projected visible surface,
not the object center or a grasp target. The confidence is Grounding DINO's
score, not calibrated distance accuracy.

For aligned RGB-D input, pass `external_depth_map=depth_m` to `locate_object()`.
It accepts an HxW floating-point optical-Z map in meters and skips Depth Anything
while preserving detection, SAM and geometry. Omit it for the existing monocular
path. See [the external-depth API guide](docs/external-depth.md) for units,
alignment, invalid samples and the future Aurora adapter contract.

```bash
python -m perception scene.jpg cup --intrinsics intrinsics.txt
```

For raw SUN RGB-D intrinsics, specify `--pixel-origin 1`. For standard
zero-based camera coordinates, use the default `--pixel-origin 0`.

## Local dataset workflow

The actual release is at data/SUNRGBD/. No raw data is downloaded or moved.
Commands also accept the originally proposed data/sunrgbd-raw/ layout.

```bash
python dataset_build.py inspect --raw-root data/SUNRGBD
python dataset_build.py preview --raw-root data/SUNRGBD
```

Review data/sunrgbd-preview/contact-sheet.jpg and the full images in previews/.
Fill review.csv with normal/hard labels and concrete visual reasons. Approve
the representative previews before the following command is run:

```bash
python dataset_build.py finalize --raw-root data/SUNRGBD --approve-preview
python evaluate.py
```

The preview is a staged copy; data/sunrgbd-processed/ is created only after
approval. Matching approved exports are reused. A changed export requires a
new output directory. Source fingerprints prevent silently accepting changed
RGB, depth, intrinsics, or annotation metadata.

Final output contains annotations.jsonl, ground_truth.csv, metric depth arrays,
copied RGB images, provenance, visual previews, and review labels.
Evaluation writes per-target JSON, aggregate JSON, and a Markdown report.
Failures count as unsuccessful in the primary percentage within 10%; median
errors are calculated over valid predictions and accompanied by coverage.

## Checks and documentation

- `python -m pytest tests -q`: deterministic unit and integration fixtures.
- `python -m scripts.smoke_models --index 0`: real-model CUDA check after preview creation.
- docs/checkpoint-01-perception.md: module design and geometry conventions.
- docs/checkpoint-02-dataset.md: actual dataset schema and preparation decisions.
- docs/phase-01.md: current status, workflow, test evidence, and limitations.
- CHANGELOG.md: what changed and why.

The benchmark uses box-based depth references, which can contain clutter.
It does not establish robot grasp accuracy. No training or depth-scale fitting
on the selected scenes is performed.

## Full benchmark completed

The approved 40-scene benchmark produced 37 valid predictions. Median absolute
error was 0.481 m, median relative error was 33.5%, and 7/40 targets were within
10%. Eighteen valid predictions missed by at least half a meter. These results
are an unchanged baseline, not a claim of robot-grasp accuracy.

See [the full report](docs/benchmark-report.md) for all scenes, breakdowns, model
provenance, and limitations. The final test suite passed 44 tests.

## Offline sensor scale correction

Run `python scale_correction.py --seed 42` to fit per-sensor median
reference/prediction ratios on two valid scenes per sensor. The remaining
scenes form the test set, including every failed detection. The command reads
saved benchmark predictions and does not invoke model inference.

The completed experiment used 8 calibration and 32 test scenes. On the same
held-out test targets, median absolute error changed from 0.505 m to 0.268 m,
and within-10% accuracy from 5/32 (15.6%) to 8/32 (25.0%).

- [Corrected report](docs/benchmark-report-corrected.md)
- [Raw-versus-corrected tables](docs/benchmark-comparison-corrected.md)
- [Implementation and validation](docs/checkpoint-04-scale-correction.md)
- Factors and exact fit IDs: data/evaluation-corrected/scale_factors.json
- Numeric comparison table: data/evaluation-corrected/comparison.csv

Existing experiment artifacts are preserved; use fresh --output and --report
paths for another run. Scales are dimensionless starting priors for these SUN
RGB-D sensor families, not a substitute for calibrating the actual robot camera.
The complete test suite now passes 62 tests.

## REAL275 and combined evaluation

The local REAL275 test data has been processed from data/real_test/ and data/gts/real_test/. The 18 selected frames and original 40 SUN RGB-D targets form a 58-target benchmark.

Read [the complete combined report](docs/benchmark-report-combined.md) and [the implementation/workflow checkpoint](docs/checkpoint-05-real275.md). The report includes source-dataset, near/far, source-by-distance, category, sensor and difficulty metrics, plus every target.

The adapter is perception/dataset_real275.py; its inspect/build/review/combine commands are documented in the checkpoint and report. Prepared input is data/combined-processed/. Evaluate again into a fresh directory with:

    SPATIALSENSE_OFFLINE=1 python evaluate.py --dataset data/combined-processed --output data/evaluation-combined-new

Existing exports and benchmark directories are preserved. This run uses raw predictions, without the earlier SUN scale correction. REAL275 pose-Z references describe object origins; the report explicitly distinguishes them from front-surface distances.


## Current near-range experiment and consolidated documentation

The current dataset has 68 targets (22 near, 46 far). Ten near REAL275 frames were added from the existing candidate cache. Visual review found zero normal near frames under the existing scene-level clutter rubric.

The new correction uses six pooled near calibration points and ten far calibration points. On held-out near targets, median error changes from 0.335 m to 0.236 m and within-10% from 0/16 to 3/16. This is partial improvement; five near targets worsened.

Start with [the consolidated checkpoint](docs/checkpoint.md), [the current phase-one goal](docs/phase-01-goal.md), [the benchmark guide](docs/benchmarks-explained.md), and [learn.md](learn.md). The new full report is [benchmark-report-near-corrected.md](docs/benchmark-report-near-corrected.md).

New outputs: data/real275-near-additions/, data/combined-near-expanded/, data/evaluation-near-expanded/ and data/evaluation-near-corrected/. Existing outputs, reports and phase-01.md remain unchanged.

After each stage or fix, update the consolidated checkpoint, current phase goal, benchmark guide, learning guide and CHANGELOG.md. Add a fresh report/output path for every new experiment. The historical checkpoint files remain as preserved sources.

Validation: 90 tests passed. The correction uses reference-based near/far routing and mixed reference definitions; it does not establish deployment or grasp accuracy.



## Phase 2 active: PyBullet simulation

Phase-one pipeline work is paused. See [phase-two setup and camera guide](docs/phase-02.md).
Run `.venv-linux/bin/python -m control.sim.viewer` for the persistent interactive
simulation, or `python -m control.sim.scene` for a fixed-camera RGB image.
The official pinned SO-101
URDF and meshes live in `control/sim/so101_urdf/`. Camera mount values are provisional.
Dependency installation remains user-managed.


### Fixed-camera RGB-D and real perception comparison

```bash
source .venv-linux/bin/activate
python -m control.sim.compare_perception --no-display --output control/sim/runs/my-comparison-01
```

Use a fresh output path each time. This saves RGB, float32 metric depth (.npy),
a depth visualization and comparison.json; it calls the public
`perception.localize.locate_object()` with `the colored cube` and prints estimated
XYZ versus PyBullet cube truth in matching camera coordinates. Default uses the
aligned sim depth; add `--depth-source monocular` for learned-depth inference.
Model assets are
cached locally in `.cache/huggingface`; inference is offline by default.

The first completed real run returned Z=1.627 m versus cube-center Z=1.073 m,
a 0.553 m discrepancy. Integration works; this is not grasp-ready accuracy.
See [phase-two results and commands](docs/phase-02.md).
For sharper images, add `--width 1280 --height 960`; desktop GPU rendering uses
`--gui --renderer opengl`. Shadows are enabled; the CLI still captures once.


### Eye-to-hand calibration and Aurora930 Pro profile

```bash
python -m control.sim.calibrate_handeye --output control/sim/runs/my-handeye-01
python -m control.sim.calibrate_handeye --camera-config control/sim/aurora930_pro.example.json --output control/sim/runs/my-aurora-handeye-01
SPATIALSENSE_SUNRGBD_ROOT="$PWD/data/SUNRGBD" python -m pytest tests -q
```

The workflow detects a rendered gripper-tip ArUco marker at 12 articulated poses
and calls cv2.calibrateHandEye with inverted gripper-to-base poses. See the
[hand-eye calibration guide](docs/handeye-calibration.md) for frames, standalone
solver commands, results and the difference between pixel reprojection and
centimeter 3D alignment error. The camera mount is confirmed fixed and external; the Aurora
profile remains approximate, with physical intrinsics/pose pending hardware.

The depth audit isolates the earlier error to learned metric depth on this
synthetic image (near-perfect mask, millimeter ray/render agreement). It does
not fit a correction or change localize.py. The [dataset relocation guide](docs/dataset-paths.md)
explains the implemented runtime-root override: 99 tests pass with it, and
442 frozen files remain unchanged.


### Current simulation: model target and additional-pose validation

No physical camera is needed. Open the interactive simulation from the project root:

```bash
source .venv-linux/bin/activate
python -m control.sim.viewer
```

In VS Code, select **SO-101: Interactive simulation** in Run and Debug and press
F5 (uses `.venv-linux`). Click the simulation window to focus controls:

- Left drag: orbit; right/middle drag: pan; +/-: zoom.
- Arrow keys: orbit; WASD: pan; Q/E: down/up.
- 1/R: reset; 2/3/4: top/front/side; 5: fixed sensor pose.
- F: focus cube; G: focus model target; P: save HD screenshot; Esc: exit.

The viewer opens a 1600x1000 OpenGL window with clearer materials, lighting,
shadows, table grid/legs and a fixed external camera stand. Screenshots render at
3200x2000 and downsample to 1600x1000. Add `--quality standard` for faster captures.
See [the viewer guide](docs/simulation-viewer.md) for controls and troubleshooting.

Default runs fresh detection/SAM with the aligned PyBullet metric depth from
the same RGB-D capture. Use `--depth-source monocular` for fresh learned-depth
inference or `--depth-source replay` for the old saved prediction. `--infer`
remains compatible; fresh inference is now the default. Add
`--headless` for saved output only. Run directories are automatically timestamped;
an explicit `--output` must be fresh. The earlier `predict_scene --live` and
`scene --gui` launches also remain interactive. Red is the cube, magenta is the model target
transformed through solved camera-to-base calibration. The arm holds its initial
pose while you inspect the localized surface target. The measured discrepancy
to cube center is now 1.48 cm for the RGB-D branch, versus 55.05 cm in the saved
raw monocular baseline. This is one scene, not general grasp accuracy.

Twelve additional held-out poses give mean 3D corner alignment 0.709 cm at
1280x960, versus 3.606 cm for the approximate 640x400 Aurora profile, without
refitting calibration. Simulator K is known from its configured projection
(fx=fy=461.036, cx=320, cy=240 for 640x480); physical measured intrinsics wait
until hardware is connected. See [the updated calibration guide](docs/handeye-calibration.md).
Full verification now passes 120 tests with the documented raw-data root override.
OpenGL startup/navigation and the older scene GUI were also exercised on the desktop.

The [depth accuracy diagnosis and plan](docs/depth-accuracy-plan.md) explains
why the current model target falls below the table and ranks RGB-D, known-table
geometry, calibrated monocular depth and model-training options. The main
confirmed error is learned metric depth. The new optional external-depth branch
bypasses that estimate; the learned model itself has not been corrected/trained.

### Simulation target modes

Fresh sim/viewer inference uses `grasp-center`: mask pixel centroid back-projected
at median aligned depth. `locate_object()` defaults to `front-surface`, preserving
dataset evaluation. Use `--target-mode front-surface` for the old sim target.
The real-model grasp-center run has 1.480 cm cube-center error; bypassing solved
calibration leaves 1.127 cm. This is a visible-surface target, not an estimated
volume center. See [the target-mode guide](docs/grasp-center.md) for commands,
calibration/definition separation and next steps. 126 tests pass.

### RGB-D position/height evaluation

Run `python -m control.sim.evaluate_rgbd --output control/sim/runs/rgbd-sweep-new`
to evaluate 18 fixed positions/heights, with signed world XYZ and camera XYZ
errors saved as CSV/Markdown. This runs only aligned depth with grasp-center.
The completed sweep has mean 12.140 cm and worst 39.521 cm center error: detector
selection of the table/pedestal dominates many scenes despite valid depth.
See [the full labeled comparison](docs/rgbd-comparison.md) and
[reproduction guide](docs/rgbd-sweep.md). Earlier monocular results are historical
reference only, excluded from sweep statistics.

The sim query is now `a red cube.` (previously `the colored cube.` after
normalization). Detector thresholds remain 0.35/0.25. The prompt plus size gate is now evaluated in a separate paired rerun; the
original 18-scene table retains its original results.
See [all original detection confidences](docs/detection-query-audit.md).

The sim now rejects oversized detections before segmentation/XYZ using image
area and a 3.5 cm size prior with aligned depth/intrinsics. Missing physical-size
evidence requests review. [Gate policy and replay results](docs/box-sanity.md):
14 original oversized boxes rejected, four retained; this is rejection coverage,
not a fresh accuracy claim. Dataset behavior remains unchanged.

The identical-scene rerun returns 17/18 targets and rejects P14's table box.
On those same 17 scenes, mean center error falls from 10.529 to 1.438 cm;
maximum from 33.892 to 1.531 cm. [Paired full XYZ comparison](docs/rgbd-paired-comparison.md).

P14 diagnosis: the gripper obscures 71.39% of its cube silhouette. Both DINO
candidates above threshold are oversized (table/pedestal). See
[the full candidate list and RGB comparison](docs/p14-candidates.md).

The four-pose P14 occlusion sweep detects the cube at 19.76%, 39.82% and 55.16%
occlusion; its score drops below 0.35 at 71.39%. This brackets the observed
transition, not a universal cutoff. [Measured results and images](docs/p14-occlusion-sweep.md).

### Motor-driven pick-and-lift benchmark

```bash
python -m control.sim.pick_lift --trials 20 --seed 20261013 --output control/sim/runs/pick-lift-new
```

Now executes perception, solved hand-eye, bounded IK, approach, descent, physical
jaw closure and lift/hold in PyBullet. No cube attachment/teleport. Completed
20 randomized positions: **18 successes (90%)**, 2 lift-IK rejections, 0 perception
or executed-grasp failures. Success is sustained 5 cm lift for 1 second, not
destination placement. [Methods and limits](docs/pick-lift-benchmark.md),
[per-trial results](docs/pick-lift-results.md).

### Step 5 recorded demonstration

[Watch the pick-and-place video and see the success-rate table](docs/pick-and-place-video.md).
The 20 randomized pick-and-lift trials achieved 18/20 (90%); the video separately
demonstrates one physical transfer and release.

### All 20 positions: full pick-and-place

[Watch the all-trial video and full comparison table](docs/placement-random20.md).
15/20 placements succeed (75%); the video also shows both reach rejections and
all three placement misses. The original lift benchmark remains 18/20 (90%).

### Multi-object identity selection

[20-trial selection benchmark and annotated scenes](docs/multi-object-selection.md)
test `the red cube` among 2–4 objects. Identity results are tracked separately
from pick-and-place success.

### Shape and visual robustness

[Per-shape center errors and flat/textured image comparisons](docs/shape-material-evaluation.md)
cover72 matched shape trials plus6 appearance pairs. Opt-in wood/plastic materials
are available through `control.sim.materials`; baseline rendering stays unchanged.

### Geometry-aware mixed-object manipulation (2026-10-15)

[Held-out results and reproduction guide](docs/geometry-aware-heldout.md): 28
randomized positions with small/large cubes, spheres and cylinders. Known-shape
RGB-D fitting improves center accuracy; 23/28 sustained lifts and 16/28 complete
placements pass. Per-shape placement counts are 2/7, 0/7, 7/7 and 7/7 respectively.
The large-cube failures remain visible; this is not hardware validation.
[Browse all 28 scenes](control/sim/runs/geometry-heldout-28-01/index.html).
