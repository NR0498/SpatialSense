# SpatialSense

Zero-shot RGB object localization for the first phase of a tabletop robot project.
The current code produces camera-frame geometry; it does not command a robot.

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

