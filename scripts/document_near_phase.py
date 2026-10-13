"""Create the consolidated checkpoint and benchmark guide without rewriting history."""
import json
from pathlib import Path
from collections import Counter
from perception.dataset_real275 import write_json
from scripts.expand_near_dataset import read_rows

def fresh(path,text):
    p=Path(path)
    if p.exists(): raise FileExistsError(p)
    p.write_text(text+"\n",encoding="utf-8")

outputs = [
    "data/near-expansion-audit/per-target-change-counts.json",
    "docs/checkpoint-06-near-range.md", "docs/phase-01-goal.md",
    "docs/benchmarks-explained.md", "docs/checkpoint.md"]
if any(Path(name).exists() for name in outputs):
    raise FileExistsError("Existing documentation and audit outputs are preserved")

root=Path("data/evaluation-near-corrected")
s=json.loads((root/"summary.json").read_text())
f=json.loads((root/"scale_factors.json").read_text())
split=json.loads((root/"split.json").read_text())
raw=json.loads((root/"results_raw_test.json").read_text())
cor=json.loads((root/"results_corrected_test.json").read_text())
by={r["scene_id"]:r for r in cor}
movement={}
for b in ("near","far"):
    group=[r for r in raw if r["distance_bucket"]==b and r["status"]=="ok"]
    movement[b]=dict(improved=sum(by[r["scene_id"]]["absolute_error_m"]<r["absolute_error_m"]-1e-12 for r in group),
        worsened=sum(by[r["scene_id"]]["absolute_error_m"]>r["absolute_error_m"]+1e-12 for r in group),
        unchanged=sum(abs(by[r["scene_id"]]["absolute_error_m"]-r["absolute_error_m"])<=1e-12 for r in group))
write_json("data/near-expansion-audit/per-target-change-counts.json",movement)
table=["| Bucket | Test targets | Median abs raw -> corrected | Median rel raw -> corrected | Within 10% raw -> corrected |",
       "|---|---:|---:|---:|---:|"]
for b in ("near","far"):
    a=s["raw_test"]["by_distance_bucket"][b];c=s["corrected_test"]["by_distance_bucket"][b]
    table.append(f'| {b} | {a["targets"]} | {a["median_absolute_error_m"]:.3f} -> {c["median_absolute_error_m"]:.3f} m | '
        f'{100*a["median_relative_error"]:.1f}% -> {100*c["median_relative_error"]:.1f}% | {a["within_10_count"]}/{a["targets"]} -> {c["within_10_count"]}/{c["targets"]} |')
table="\n".join(table)

stage=f"""# Checkpoint 06: near-range expansion and distance-aware correction

Date: 2026-10-09. This checkpoint is integrated into the new consolidated checkpoint.md. Checkpoints 01-05 and all prior reports remain intact.

## Request and implemented changes

Expanded the 58-row mixed benchmark using ten additional near-range REAL275 frames, then fitted separate near/far correction models. All new results use separate, write-once output paths. Inference weights and code, original SUN build, old processed datasets and prior reports were preserved.

New scripts/expand_near_dataset.py imports the existing dataset_real275 adapter for depth decoding, preview generation, table writing and metadata conventions. Candidate eligibility comes exclusively from the saved candidates.json; no scan was repeated and no single-category eligibility rule was rewritten.

The far fitter in scale_correction.py gained an optional sensor-order argument. Defaults remain unchanged. near_scale_correction.py calls that exact existing split and median/fallback implementation for far data, extending the order with structure_sensor. It separately samples and fits pooled near calibration, then reuses the evaluator and correction metric helpers.

## Part A evidence and workflow

- Frozen cache: 4,038 eligible targets. Near subset: 1,667 targets in 1,255 distinct frames.
- Survey: 16 contact sheets cover every unique near frame. Seven heuristic normal candidates were also inspected at 640x480; all showed the same cluttered bowl/laptop/camera/marker setup.
- Normal near REAL275 frames found under the checkpoint-05 scene-level rubric: **zero**. This is a subjective single-reviewer label, not a new objective occlusion benchmark.
- Selected ten additional targets with seed 42: four bowls, three bottles, three cups; all under 1 m and visually hard.
- Selection favors normal frames when available, then balances category and capture scene. Only one target per frame is selected. Minimum allowed frame-number gap is 10 against both existing and new REAL frames; observed minimum is 18.
- The ten new frames span 0.661-0.995 m across four capture scenes. Every selected frame received a separate boxed preview review before inclusion.
- Expanded table has 68 targets: 22 near, 46 far. The original 58 rows are retained, with copied files under a separate path namespace.
- Re-ran all 68 targets with offline cached models: 65 valid predictions; the same three SUN detection failures remain.

Difficulty-review rules were not relaxed to manufacture normal examples. This expansion improves near coverage but cannot resolve distance versus clutter with REAL275 alone.

## Part B protocol

Near and far each initialize their own random.Random(42). Candidate IDs are sorted. Calibration includes only status=ok with finite positive predictions, without filtering by error, IoU, confidence or difficulty. All unselected failures stay in test.

Near: six calibration points pooled across sensors and datasets (two SUN, four REAL), leaving 16 near test targets. Scale = median(reference/raw prediction) = **{f["near"]["scale_factor"]:.9f}**. The sample is too small to estimate separate near scales per sensor. If the pooled near calibration itself has fewer than two points, the implementation uses identity 1.0, records that no near fit was possible, and never borrows far or test data.

Far: ten calibration points, two per sensor across five sensors, leaving 36 test targets. A sensor with fewer than two calibration samples would use the global FAR calibration median. No far sensor needed fallback in this run. Global far fallback value: {f["far"]["global_fallback_value"]:.9f}.

There are 16 total calibration points and 52 test targets. Corrected metrics are never computed on calibration points.

## Results

{table}

Near correction **partially closes the gap**, rather than solving it. Median errors improve, but 13/16 near targets still fail the 10% threshold. Corrected near relative error remains worse than far (26.0% versus 11.9%).

Per-target changes among valid predictions: near {movement["near"]}; far {movement["far"]}. Aggregate improvement does not mean every scene improved.

## What went wrong, what was fixed, and what remains

The assumption that the prior correction never saw near points was incorrect. Saved calibration references include 0.639 m and 0.937 m; its held-out set contained three near targets. The actual missing experiment was a dedicated near fit with REAL275 coverage. We documented the correction instead of changing the old record.

Generalizing the legacy sensor argument initially shadowed it with the output dictionary, leaving no fitted sensor entries. Eleven tests failed. Renaming that dictionary fixed the regression; the original split/factors still reproduce exactly. This bug never entered a published experiment output.

The near pool remains entirely cluttered by the existing scene-level rubric. Correlated views of the same physical capture setups cross the frame-level calibration/test split. Spacing ten frames is not independent-scene validation.

SUN box-p10 and REAL object-origin pose-Z references still differ. The correction inherits that mixed target definition.

Reference distance chooses the test bucket. This is oracle routing and must not be advertised as a deployable camera correction. A real robot needs a known workspace range or a separately validated prediction-based routing strategy.

Only saved front-surface distances are scaled. Camera XYZ remains raw; improved distance scores do not validate grasping or calibrate camera-to-robot extrinsics.

## New outputs

- data/near-expansion-audit/: frozen-file hashes, 16 survey sheets, per-frame review, seven full-size normal-candidate previews, selected-frame review and per-target change counts.
- data/real275-near-additions/: ten RGB/depth copies, ground-truth table, source candidate/exclusion copies, detailed selection audit, source hashes and two preview sheets.
- data/combined-near-expanded/: combined 68-row processed dataset.
- data/evaluation-near-expanded/: complete raw inference results, metrics and runtime.
- data/evaluation-near-corrected/: factors, exact split IDs, calibration-point provenance, paired test predictions, all comparison metrics, code/input hashes and report.
- docs/benchmark-report-near-corrected.md: full held-out report.
- docs/checkpoint.md, docs/phase-01-goal.md, docs/benchmarks-explained.md and learn.md: living consolidated documentation.

Tests cover bucket boundaries, independent random streams, legacy far equivalence, pooled median ratios, fallback without test borrowing, calibration/test isolation, unchanged failures, source grouping, raw/corrected report alignment, deterministic cached selection and frame gaps. Full-suite and preservation verification results are recorded at the end of the consolidated checkpoint after final checks.
"""
fresh("docs/checkpoint-06-near-range.md",stage)

goal="""# Phase one goal and current acceptance state

Keep the original phase-01.md. It is a historical record and has not been rewritten by this extension.

## Goal

Build a local, reproducible SpatialSense baseline that takes an RGB image, a text category and known camera intrinsics; detects and segments the target; estimates metric depth; and returns explicit status, camera-frame position, front-surface Z and confidence. Establish how accurate it is using correctly decoded, auditable local reference data and held-out calibration experiments.

The eventual project goal is a camera-guided robot that picks up the requested object. Phase one is the perception/evaluation foundation. It does not include camera-to-robot calibration, simulated or physical arm control, grasp planning, SmolVLA training, or the dashboard.

## What is complete

- Plain local perception modules with real model execution, pinned revisions and tests.
- Inspect-first SUN and REAL adapters, real intrinsics, verified depth formats, visual previews and source provenance.
- Original 40-target baseline, mixed 58-target raw benchmark and separate 68-target near-expanded benchmark.
- Sensor correction and a separately recorded near/far calibration experiment, with failures retained and no calibration/test overlap.
- Reports, consolidated history and a learning guide. Prior artifacts and phase-01.md remain frozen.

## What the evidence does not establish

The baseline implementation objective was achieved. The current extended investigation does not establish perception accurate enough for robot grasping.

Near correction improves held-out median absolute error from 0.335 m to 0.236 m, but only 3/16 near targets are within 10%. Near-normal REAL controls are absent, pose-Z and surface-Z references differ, frame-level splits share physical setups, and bucket routing uses ground truth. These are active limitations.

The 10% threshold is an evaluation metric, not an agreed robotic safety or grasp-success requirement. No new accuracy acceptance threshold is silently declared met. Before describing the perception as robot-ready, define task-specific position/depth tolerances and demonstrate them on independent scenes from the actual workspace, with an operational routing method and consistent reference definition.

## Next evidence needed

Collect or identify near-range normal and hard controls, use matching physical reference definitions, separate capture setups across fitting and testing, and validate the chosen correction/routing on the actual camera. Validate object selection and full XYZ as well as scalar distance before later motion work.

## Maintenance

Update this file after each completed stage or significant fix with evidence and remaining limitations. Keep phase-01.md and previous experiment reports as immutable history; add a new report/output directory for every new experiment. The living consolidated history is checkpoint.md.
"""
fresh("docs/phase-01-goal.md",goal)

guide=f"""# How to read every benchmark report

These reports answer different questions on different target sets. Compare raw and corrected scores only when their held-out rows are identical. Do not interpret differences between complete datasets and smaller test splits as model improvements.

## Shared metric definitions

Absolute error is |predicted Z-reference Z| in meters. Relative error divides by reference Z. A target is within 10% when relative error <=0.10. Median errors use valid distance predictions; all-target success includes every failure as unsuccessful. Valid-only success uses only rows with a valid distance. Coverage reports how many rows returned one.

A correct distance does not prove the detector found the right object. Box IoU and joint distance/box diagnostics address a separate question. Sensor/category/difficulty groups are small and differently composed; they do not identify causal effects.

## 1. Original 40-target raw report

[benchmark-report.md](benchmark-report.md) evaluates the original SUN RGB-D selection with no scaling. It answers whether zero-shot metric localization is accurate on the chosen multi-sensor scenes.

There are 37 valid predictions and three missing book detections. Median absolute error is 0.481 m; median relative error 33.5%; within 10% is 7/40. The original smoke bottle miss, 1.649 m versus 1.068 m, is representative of a broader accuracy issue.

Use this as the frozen baseline. Its all-40 score is not the raw comparator for later held-out experiments.

## 2. Original sensor-scale correction

[benchmark-report-corrected.md](benchmark-report-corrected.md) fits eight calibration targets, two per SUN sensor, and tests the remaining 32. It answers whether simple sensor-family scaling improves unseen-from-fitting rows within this development sample.

Median absolute error changes from 0.505 to 0.268 m; median relative error from 33.5% to 20.0%; within 10% from 5/32 to 8/32. All three failures remain.

The later claim that this experiment was entirely far-range was incorrect: its calibration included two near references (0.639 and 0.937 m), and its test had three near targets. It did not fit separate near/far models and had no REAL275 calibration.

## 3. Standalone corrected comparison

[benchmark-comparison-corrected.md](benchmark-comparison-corrected.md) is the paired-table view of report 2. It is not another run or another dataset. Read the raw and corrected columns as the same 32 test rows, with all eight fitting rows excluded.

## 4. Mixed 58-target raw report

[benchmark-report-combined.md](benchmark-report-combined.md) adds 18 REAL275 frames to the 40 SUN targets. It asks how the unchanged pipeline behaves on a second source with more tabletop views.

The combined median error is 0.374 m and within 10% is 7/58. REAL275 alone is 0.341 m with 0/18 within 10%. All REAL images were reviewed as hard, so range and clutter effects were not isolated.

SUN uses measured depth p10 in an inset box; REAL uses object-origin pose Z. The model predicts front-surface p10. The report separately checks REAL measured box p10, which also yields zero within-10% targets. The mixed primary score is not a pure same-definition surface benchmark.

## 5. Expanded 68-target raw run

[data/evaluation-near-expanded/report.md](../data/evaluation-near-expanded/report.md) is the evaluator's complete raw report before the new calibration. It contains all 68 rows' aggregate groups: 22 near and 46 far; 65 valid predictions.

Ten additional near frames came from the same frozen eligibility cache. This adds coverage without finding a near-normal REAL control. This full-data score is contextual evidence, not the paired comparator for report 6.

## 6. New near-range-aware correction

[benchmark-report-near-corrected.md](benchmark-report-near-corrected.md) uses six pooled near calibration points and ten far calibration points (two per sensor), leaving 52 test targets.

{table}

The answer is **partial improvement**, with substantial remaining near-range error. Three near targets pass and thirteen fail. The near factor pools two SUN and four REAL points; six points do not support reliable per-sensor near fitting.

Normal near REAL frames found: zero, after reviewing 1,255 unique candidate frames. This answers the control-availability question but leaves the clutter confound unresolved.

Reference depth selects the bucket at evaluation time. This is an offline oracle routing experiment, not a deployable factor selector. Physical capture scenes overlap across the frame-level split, so this is not independent-workspace validation.

## Files that support the conclusions

Every experiment has a results JSON and summary JSON. Corrections add exact calibration/test IDs, dimensionless factors, input ratios and hashes. The new experiment also stores each calibration point's original ground-truth row, source dataset, reference method, image hash and prediction source hash.

Use [checkpoint.md](checkpoint.md) for implementation history and [learn.md](../learn.md) for explanations of the underlying concepts. When a new experiment is completed, add its question, population, reference definition, fit/test protocol, result and limitation here; never rewrite an earlier report to hide an unfavorable outcome.
"""
fresh("docs/benchmarks-explained.md",guide)

header="""# Consolidated project checkpoint

Updated: 2026-10-09. This is the single living checkpoint to read and extend. It combines the complete checkpoint history below, with the latest status first. Original checkpoint files, reports and phase-01.md remain untouched because they are frozen evidence.

## Project and phase goal

The eventual project takes a text command and camera view and uses an SO-101 robot to pick the named object. Current phase one implements local perception and measures its accuracy. See phase-01-goal.md for the current acceptance state: the baseline is implemented, but grasp-ready accuracy has not been demonstrated.

Current architecture: RGB + text -> Grounding DINO box -> SAM mask; RGB -> Depth Anything metric depth; mask + depth + camera intrinsics -> camera-frame geometry. Future classical control uses a camera-to-robot transform and IK; future SmolVLA is a separate learned-control branch. Rerun monitoring is planned.

## Technology stack actually used

| Area | Current technology |
|---|---|
| Runtime | Python 3.11.16 under Ubuntu WSL on Windows |
| Inference | PyTorch 2.10.0+cu128, Transformers 4.57.6, RTX 3070 Laptop GPU |
| Models | Depth Anything V2 Metric Indoor Small; Grounding DINO Tiny; SAM ViT-B |
| Data/math | NumPy 2.4.6, SciPy 1.17.1, Pillow 12.3.0, Python CSV/JSON/pickle/pathlib |
| Tests | pytest 9.1.1; deterministic synthetic tests plus saved-data checks |
| Data | Local SUN RGB-D and NOCS REAL275; processed metric depth .npy plus CSV and JSON provenance |
| Reproducibility | Pinned model revisions, requirements-wsl.lock.txt, seed 42, file hashes and fresh output paths |
| Later phases, not current code | OpenCV hand-eye calibration, PyBullet simulation/IK, LeRobot/SO-101, SmolVLA demonstrations and Rerun |

## How the stages connect

1. Established module contracts and tested geometric operations.
2. Inspected SUN's actual metadata, depth encoding and intrinsics; exported and reviewed 40 scenes.
3. Ran the full raw benchmark and preserved the substantial depth errors.
4. Fitted sensor scales on calibration rows and scored only the held-out complement.
5. Inspected REAL275, exported 18 frames and evaluated a mixed 58-target dataset.
6. Reused the candidate cache for ten more near frames, checked the missing-normal-control question, fitted independent near/far corrections, and documented partial improvement.

## Main lessons and unresolved issues

A successful inference call is not accurate localization. The early half-meter miss led to benchmarking, not dismissal. Correct units depend on decoding and coordinate conventions. Data adapters must inspect real schemas, and ground-truth definitions must remain explicit. Calibration improves some aggregate metrics but does not solve missing detections, wrong targets or nonlinear errors.

The newest near correction still fails 13 of 16 held-out near targets at the 10% threshold. No normal near REAL control was found. Ground-truth bucket routing, mixed reference definitions and correlated frames limit interpretation. The complete stage-six evidence follows, then all original checkpoints in order.

## Current-stage record

"""
history=[]
for p in sorted(Path("docs").glob("checkpoint-0[1-5]-*.md")):
    body=p.read_text(encoding="utf-8-sig")
    # Adjust local headings for this combined document, without editing the source.
    lines=["##" + line if line.startswith("#") else line for line in body.splitlines()]
    history.append("## Historical source: "+p.name+"\n\n"+ "\n".join(lines))
tail="""## Documentation update rule

For every completed stage or meaningful fix: update this consolidated checkpoint, phase-01-goal.md, benchmarks-explained.md, learn.md and CHANGELOG.md with what changed, why, tests, observed results and remaining limitations. Preserve phase-01.md, old checkpoint source files and frozen experiment reports. New experiments use new paths and reject existing outputs.
"""
fresh("docs/checkpoint.md",header+stage+"\n\n# Complete earlier checkpoint history\n\n"+"\n\n".join(history)+"\n\n"+tail)
print("Created consolidated checkpoint, phase goal, benchmark guide.")
print("Per-target changes:",movement)

