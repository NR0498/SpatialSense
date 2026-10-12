# Learn: SpatialSense, from first principles to a robot project

This is the living learning guide. Current stage: local perception and honest distance evaluation, including the near-range experiment. Robot motion has not been implemented or validated. Read [the consolidated checkpoint](docs/checkpoint.md) for the complete build history and [the benchmark guide](docs/benchmarks-explained.md) for results.

## 1. Start with the problem

A person says “pick up the mug.” A camera records a flat grid of colors. A robot needs a physical target expressed relative to its own base. These are different kinds of information. Our project first connects words and pixels to an estimated 3D location. Later phases will connect that location to robot motion.

An RGB image is a height-by-width-by-3 array: red, green and blue at every pixel. An image does not directly measure meters. A learned depth model estimates a distance at each pixel from visual patterns; this estimate can be systematically wrong. A measured RGB-D dataset gives us separate sensor depth to check those estimates.

The full intended architecture has two control branches:

```mermaid
flowchart LR
  RGB[Camera RGB] --> D[Grounding DINO: requested object box]
  Query[Text query] --> D
  D --> S[SAM: object mask]
  RGB --> S
  RGB --> Z[Depth Anything V2: estimated metric depth]
  S --> L[SpatialSense geometry]
  Z --> L
  K[Camera intrinsics] --> L
  L --> T[Future camera-to-robot transform]
  T --> IK[Future IK and grasp controller]
  IK --> Robot[SO-101 arm]
  RGB --> VLA[Future SmolVLA policy]
  Query --> VLA
  State[Robot state] --> VLA
  VLA --> Robot
  L --> Viewer[Future Rerun monitoring]
  Robot --> Viewer
```

SmolVLA is a separate learned action policy; the planned policy branch does not consume SpatialSense's 3D target as its primary input. Learn its inputs and training workflow from the [official SmolVLA documentation](https://huggingface.co/docs/lerobot/smolvla). Both control branches and the dashboard are future work here.

## 2. Programming knowledge needed before models

Begin with variables (names for values), numbers, strings, lists, dictionaries, conditions, loops and functions. A function receives inputs and returns a result. A module is a Python file grouping related functions. An exception signals that a function cannot complete its contract.

Practice this without installing a model:

```python
def relative_error(prediction, reference):
    if reference <= 0:
        raise ValueError("Reference must be positive")
    return abs(prediction - reference) / reference

print(relative_error(1.2, 1.0))  # approximately 0.2, or 20%
```

Next learn reading files, paths, imports, virtual environments and running a command in a terminal. Use Git to see changes. Learn to write a test that asserts a known answer before running expensive inference. Once basic programming is familiar, the [Python tutorial](https://docs.python.org/3/tutorial/) introduces Python's language features; it assumes some prior programming knowledge.

A virtual environment isolates package versions. We run Python under Ubuntu WSL and keep a dependency lock. A GPU speeds up the neural networks; ordinary geometry and calibration tests use the CPU.

## 3. Arrays and image conventions

Study array shape, dtype, indexing and boolean masks. NumPy holds images, depth maps and coordinates efficiently; its [beginner guide](https://numpy.org/doc/stable/user/absolute_beginners.html) is a useful starting point.

An RGB image here is uint8 with shape (H,W,3). uint8 holds integers 0-255; uint16 holds 0-65535. A metric depth map is float32 with shape (H,W). A mask is an aligned (H,W) array of True/False values. NaN means missing depth, not a point at zero meters.

Array access is image[v,u]: row first, column second. A bounding box uses x1,y1,x2,y2. Exclusive upper edges mean a box from x=10 to x=20 covers ten columns. Confusing xyxy with yxyx or xywh moves the box to the wrong place even if the code runs successfully.

PIL loads RGB channels. OpenCV commonly loads BGR. Byte-packed depth must follow the loader's actual channel order. Multiplication on a small integer type can overflow; promote to a wider integer first.

Exercise: create a 10x10 depth array equal to 2 meters, mask a 4x4 square, and verify that its median and 10th percentile are both 2.

## 4. What each perception module does

| Module | Input -> output | Reason it exists |
|---|---|---|
| detect.py | RGB + category -> box and confidence | Grounding DINO locates a category named in text |
| segment.py | RGB + box -> mask | SAM separates object pixels from much of the box background |
| depth.py | RGB -> estimated metric Z map | Depth Anything V2 estimates distance without supplying reference depth |
| geometry.py | depth/mask/intrinsics -> statistics and points | Pure mathematical operations are easy to test in isolation |
| localize.py | RGB + query + intrinsics -> result dictionary | Chains the stages through a plain Python interface |
| runtime.py | model name -> cached model and device handling | Pins revisions and controls GPU memory use |

These models are used zero-shot: we did not fine-tune their weights for this project. Zero-shot describes the training setup, not a guarantee of accuracy. Detector confidence also does not tell us how accurate the depth is.

A missing detection should produce a clear failure status. It should not silently become a distance of zero or a made-up point. Tests check the pipeline order and failure behavior before we use real model weights.

## 5. Camera geometry in meters

Camera intrinsics describe how a 3D ray maps to a pixel. fx and fy are focal lengths in pixels; cx and cy are the principal point. They do not say where the camera is relative to the robot.

For a pixel (u,v) with camera-axis depth Z:

```text
X = (u + pixel_origin - cx) * Z / fx
Y = (v + pixel_origin - cy) * Z / fy
Z = depth[v,u]
```

Our camera convention is X right, Y down, Z forward. If fx=500, cx=320, pixel_origin=0, u=370 and Z=1 m, then X=0.1 m. The Euclidean distance to the camera is sqrt(X²+Y²+Z²), which differs from Z away from the center of the image. The benchmark evaluates Z.

SUN's supplied convention uses pixel_origin=1; REAL275 uses 0. Preserve the supplied intrinsics and explicitly account for that convention.

The pipeline reports median visible-surface XYZ and a 10th-percentile front-surface Z statistic. These are neither an object's geometric center nor a complete grasp pose. A grasp also needs orientation, reachable motion, collision checks and gripper geometry.

Study vectors, matrices, matrix multiplication, homogeneous transforms and the pinhole camera model. [OpenCV's calibration documentation](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) covers camera and hand-eye calibration. Future camera-to-robot calibration must match the actual fixed-camera or moving-camera setup; calling a function without checking frame conventions is insufficient.

## 6. Why a percentile, and why an inset box?

A region often contains many measured depths. The minimum is easily corrupted by one bad pixel. The median describes the middle of the distribution. The 10th percentile is a chosen estimate of the nearer visible surface: roughly 10% of valid samples lie below it.

For inference, we use valid positive depth inside the SAM mask. For the SUN reference, we inset an annotation box by 5% on each edge (at least one pixel) and use measured depth. This reduces edge/background contamination but does not eliminate it. The shared helper requires at least 25 valid samples and at least 50% coverage.

A box and a mask cover different pixels. Background, clutter and cleaned/inpainted depth can bias the reference. Matching percentiles does not make the sampled regions identical.

Exercise: add a few very small outliers to your synthetic depth array and compare the minimum, percentile and median. Then put background pixels inside a box and see how the statistic changes.

## 7. Inspect a dataset before designing its parser

The first SUN step printed the real folders and MATLAB metadata fields. scipy.io.loadmat reads the metadata without MATLAB. Each scene's intrinsics come from its own intrinsics.txt; we do not guess which camera it resembles.

SUN stores a rotated 16-bit depth encoding. Rotate right by three bits before dividing millimeters by 1,000. Dividing the uncorrected integer values directly produces wrong distances. Prefer depth_bfx when present, log the chosen source, and preserve the original files.

For REAL275, the actual download was real_test and gts, already extracted. We inspected one pickle, then the full local scan. All 2,754 pickles contain gt_RTs and image_path, without boxes or class IDs. Metadata maps instance IDs to categories; visible mask IDs determine pose-row order. Filtering categories before establishing that order can associate the wrong pose with the target.

REAL275 keeps bottle, bowl and mug, mapping mug to cup. The downloaded depths are uint16 millimeters. A tested alternate decoder supports packed RGB. This encoding is different from SUN's bit rotation. Fixed 640x480 intrinsics are documented in the official dataset implementation, not estimated from these images.

The source pose translation is already in meters. Its Z is an object-origin reference, not a measured front-surface percentile. We use it as requested and retain box-p10 depth as a separate diagnostic. Never quietly substitute one physical definition for the other.

Practice: print shapes, dtypes, minimum/maximum values and metadata fields. Draw a box on the original image. Compare its reference depth with the corresponding pixels. Only then export a processed copy.

## 8. Process once and leave an audit trail

Processed datasets contain copied RGB, metric depth .npy files and a ground-truth CSV. CSV rows preserve intrinsics, target identity, category, sensor, difficulty and reference provenance. JSON manifests record seeds, selected IDs, source hashes and review decisions.

A hash is a fingerprint of file bytes. It detects changes; it does not prove that the original file was correct. Visual inspection and mathematical tests address different questions.

The near expansion reused the logged 4,038 eligible candidates. It did not rescan or invent a new eligibility rule after observing predictions. Repeated same-category instances remain ineligible because “cup” alone does not specify which cup to score. We then chose ten additional near frames with seed 42 and spacing constraints.

Scene IDs in REAL275 identify frames, not independent physical setups. A ten-frame gap reduces adjacent duplicates but does not stop the same objects appearing in calibration and test.

The full near pool had 1,667 target candidates in 1,255 unique frames. Visual review found zero normal frames under our existing clutter rubric. Seven count-based provisional normal labels were rejected on inspection. The correct conclusion is that this pool cannot provide the missing uncluttered control group.

## 9. Evaluate without hiding failures

The evaluator gets RGB, text and intrinsics. It never reads measured reference depth to make a prediction. Once inference returns, the evaluator compares the predicted distance with the saved reference.

Absolute error = |prediction-reference|, in meters.
Relative error = absolute error/reference.
Within 10% means relative error <=0.10.

Always read the denominator. If seven targets succeed among 40 targets but only 37 returned a distance, all-target success is 7/40 and valid-only success is 7/37. Missing predictions count as unsuccessful in the first fraction. Median errors can only use valid distances, so report coverage alongside them.

Median error is the middle error, not the average. A small median can coexist with severe outliers. Our reports include all target records and group breakdowns so those failures remain visible.

Distance agreement alone is not correct object selection. Box intersection-over-union (IoU) compares predicted and reference boxes. A wrong object at a similar depth can pass a distance threshold; we retain box-overlap diagnostics.

## 10. Scale calibration is an experiment, not a model repair

Suppose a calibration target is measured at 1.0 m but the model predicts 1.5 m. Its reference/prediction ratio is 2/3. Across calibration points we take the median ratio, then multiply held-out predictions by that factor.

```text
scale = median(reference_i / prediction_i for calibration points i)
corrected_test_distance = scale * raw_test_distance
```

The median reduces sensitivity to extreme ratios. It cannot correct a missing detection, wrong target, shape-dependent error or nonlinear distance bias. These experiments change only saved front-surface distance fields and error metrics; saved XYZ stays raw. Do not pass these partially corrected dictionaries directly to a robot as though all geometry were calibrated.

Calibration and test IDs must be disjoint. A reproducible split sorts IDs, samples with random.Random(42), records membership and keeps every unselected failure in test. Fitting and scoring the same points exaggerates performance.

The first correction sampled two valid targets per SUN sensor. Contrary to the later assumption, two were already under 1 m; nevertheless there was no dedicated near-range factor.

The current experiment separates the buckets first. Far range keeps two calibration points per sensor and the original median-ratio method. Fewer than two points for one far sensor triggers a fallback to all far calibration ratios. Near range pools six points across sensors because the sample is too small for reliable per-sensor fitting. If fewer than two pooled near points exist, the code records an unfitted identity factor rather than borrowing test or far information.

The near factor is 0.533397351, based on two SUN and four REAL points. It improves some aggregate errors but leaves 13 of 16 near test targets outside 10%.

## 11. Recognize what the experiment cannot establish

A confound is another variable that changes alongside the thing you are studying. If all close examples are cluttered, errors could reflect distance, clutter, or both. More close cluttered frames improve coverage without resolving that causal question. SUN and REAL also have different reference definitions and camera/domain properties.

Bucket selection uses ground-truth distance in this offline experiment, including at test time. This is an oracle choice: a live camera does not know the reference distance. A future system needs independently known workspace range or a separately validated routing rule. Switching to a bucket based on raw predicted distance is a different experiment and may misroute biased predictions.

The test is held out from fitting, but much of this development dataset was already examined. Repeated views of the same physical scene also reduce independence. Neither a new seed nor a small gain turns this into external validation.

Good scientific reporting can end with “partially helps” or “does not help.” Keep the evidence even when it contradicts your hope.

## 12. What went wrong and what we learned

| Issue | Action | Lesson |
|---|---|---|
| Smoke prediction 1.649 m versus 1.068 m | Ran and preserved the full benchmark | A working pipeline is not an accurate pipeline |
| Raw SUN depth is encoded | Verified and tested the bit correction | Units alone are not enough; understand storage |
| Inclusive 10% floating-point boundary | Added a tiny numerical tolerance and regression test | Decimal arithmetic in floats needs careful comparisons |
| WSL could not finalize a directory rename | Verified files, then completed the exact rename through Windows | Diagnose filesystem problems separately from data correctness |
| REAL275 pickle lacked assumed boxes | Derived boxes from instance masks | Inspect before assuming a schema |
| Near samples all reviewed as cluttered | Reported zero normal controls honestly | A missing experimental control is a finding |
| Generalized sensor argument collided with output variable | Renamed the output dictionary; old and new tests pass | Regression tests protect reuse of existing code |

## 13. A practical study and exercise sequence

1. Learn basic Python and write the relative-error function above with tests.
2. Learn NumPy arrays, masking, slicing, dtype limits and percentile statistics.
3. Load one RGB/depth pair, draw a box and verify alignment manually.
4. Learn vectors and pinhole geometry; test back-projection on a constant-depth plane.
5. Learn the difference between detection, segmentation and depth estimation. Run each wrapper on one image.
6. Study dataset formats, JSON/CSV manifests, reproducible randomness and hashes. Export a tiny toy dataset before a large one.
7. Learn evaluation denominators, calibration/test separation, bias, variance, confounding and domain shift. Reproduce a saved report without loading a model.
8. Inspect incorrect predictions individually. Separate wrong detections, mask errors, reference-definition issues and depth-scale errors before choosing a fix.
9. Later learn rigid transforms, calibration motion requirements, robot kinematics, inverse kinematics and collision-aware planning in simulation.
10. After classical control works, study imitation learning, teleoperation demonstrations, action/state representations and SmolVLA. Compare success rates on the same clearly defined tasks.

Use the existing WSL environment and lock file. Run `python -m pytest tests -q` from the project root. To test the new correction again, provide fresh --output and --report paths; frozen artifacts are deliberately protected.

## 14. How this guide is maintained

After each completed stage or meaningful fix, update this guide with the reason, method, observed result and remaining limitation. Update docs/checkpoint.md, docs/phase-01-goal.md, docs/benchmarks-explained.md and CHANGELOG.md at the same time. Add new experiment reports and output directories; do not rewrite old evidence.

Keep docs/phase-01.md as the original phase record. The current phase goal and acceptance discussion live separately so that the historical record stays intact.



## Final verification, 2026-10-09

The complete suite passed **90 tests in 1.86 seconds**. The final audit verified **442 frozen files unchanged**, including the original phase-01.md and previous reports. All original 58 predictions match the new run exactly; new correction code/input hashes match their recorded provenance.

The near result remains partial: 11 held-out predictions improved and five worsened; only 3/16 are within 10%. The expanded REAL275 pool still supplies zero normal near controls.

Evidence: data/near-expansion-audit/final-tests.txt and data/near-expansion-audit/final-verification.json.
