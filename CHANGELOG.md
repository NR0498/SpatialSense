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

