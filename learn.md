# Learn: SpatialSense, from first principles to a robot project

This is the living learning guide. Current stage: phase-two simulation, fixed-camera RGB-D, model-target visualization and simulated hand-eye calibration. Phase-one perception development is paused; its accuracy limitations remain. Robot motion has not been implemented or validated. Read [the consolidated checkpoint](docs/checkpoint.md) for the complete build history and [the benchmark guide](docs/benchmarks-explained.md) for results.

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


## 15. Phase 2: build a tabletop simulation before motion

Phase-one pipeline development is paused. We now use PyBullet to represent the
physical workspace without commanding hardware. See [phase-02.md](docs/phase-02.md)
for the complete commands and dimensions. No dependencies are installed automatically.

1. Inspect the environment and interrupted processes before retrying a download.
   The local `.venv-linux` has PyBullet 3.2.7, NumPy and Pillow. pytest is absent;
   built-in unittest can validate this scene without another installation.
2. Fetch the official follower URDF from the pinned RobotStudio commit with
   `python scripts/vendor_so101.py`. URDF is XML describing links, joints,
   inertias, limits and visual/collision geometry. STL files supply the meshes.
   Preserve relative mesh paths, upstream license, source URLs and SHA-256 hashes.
   A mesh download is an asset operation, separate from package installation.
3. Connect to PyBullet DIRECT for headless CPU physics. Add a static ground plane
   and a static box table. Load the arm with `useFixedBase=True` so gravity cannot
   move its mounting base. Hold movable joints at the URDF zero pose using position
   motors; this is scene initialization, not a validated home/grasp configuration.
4. Spawn a cube with both collision and visual shapes. Its center Z equals table
   height plus half its side; its bottom therefore starts on the table. Gravity
   and collision contact keep it supported as simulation steps at 1/240 second.
   World coordinates are meters with Z up; they differ from perception camera XYZ.
5. Specify a fixed camera using eye, target and up vectors. The view matrix maps
   world points into camera space; the perspective projection uses vertical FOV,
   image aspect ratio and clipping planes. TinyRenderer renders RGBA on CPU;
   slicing the first three channels produces an RGB uint8 NumPy image. Pillow
   saves the PNG and opens the system image viewer when a display is available.
6. Run `python -m control.sim.scene --no-display`, inspect `control/sim/preview.png`,
   then run `python -m control.sim.scene` on a desktop to display the image.
   Customize `--eye`, `--target`, `--fov` and `--cube-xy`. In Python, use
   `with TabletopScene() as scene`, `scene.spawn_cube((x,y), color=(r,g,b,1))`,
   `scene.step()` and `scene.render_rgb()`. The context manager disconnects cleanly.
7. Verify hashes, cube rest height/contact, RGB shape, object visibility and
   independent clients with `python -m unittest discover -s tests -p test_sim_scene.py -v`.

The camera placement is a plausible starting geometry, not real-camera calibration.
Next measure the mount/intrinsics, inspect joint conventions, then add collision-aware
IK and reach tests. Simulation alone does not repair phase-one localization errors
or demonstrate real grasp success. Going forward update phase-two docs, this guide,
the checkpoint, README and changelog after each task; preserve historical evidence.

Observed result (2026-10-12): all 15 vendored upstream files were verified by hash;
two simulation checks passed in 1.116 seconds. The 640x480 fixed-camera PNG was
rendered and visually inspected. Desktop viewer execution remains untested.


## 16. Metric simulator depth and an honest perception comparison

See [phase-two task 2](docs/phase-02.md#task-2-fixed-camera-rgb-d-and-perception-comparison)
for the commands, cache recovery and rendering settings.

1. Capture RGB and graphics depth together with `getCameraImage`; use identical
   view/projection matrices so the arrays are aligned. The raw buffer is nonlinear.
   Recover meters with `near*far/(far-(far-near)*buffer)`, using those exact clipping
   planes. Compute in float64 for numerical stability, then store float32 `.npy`.
   A depth PNG is only a visualization; its intensities are not meters. Depth at
   the far plane normally represents no visible geometry and needs masking later.
2. Derive pinhole intrinsics from the simulated FOV and actual image dimensions.
   Never reuse a real camera's calibration for an unrelated virtual projection.
   Higher render resolution also changes focal length and principal point in pixels.
3. Import and call the existing `perception.localize.locate_object` with RGB,
   the exact query `the colored cube`, and derived intrinsics. Keep simulator
   ground truth outside the prediction path so the comparison measures the actual
   detector, segmenter and learned metric-depth pipeline rather than an oracle.
4. Read cube center truth from Bullet after stepping physics. Compare coordinates
   only after a frame transform: Bullet's world is Z up; the optical camera has
   Y down and Z forward. Bullet's column-major view matrix first maps world to
   OpenGL camera coordinates; premultiply diag(1,-1,-1,1) for optical coordinates.
   Invert this homogeneous transform to express predicted XYZ in world meters.
5. Print both truth and prediction, signed XYZ difference and Euclidean discrepancy.
   Explain the reference difference: perception's median visible surface is not
   the physical cube center. A failed detection must remain None/status failure,
   not a fabricated numeric result. Save camera settings, package versions,
   pinned model revisions and code hash with each fresh run for reproducibility.
6. Investigate missing weights separately from missing packages. The project
   lacked the old WSL model cache, so the approved recovery uses a project-local
   `.cache/huggingface` and existing official pinned loader. No dependency is
   installed automatically. In this environment SciPy is missing for historical
   dataset tests; the user must install it. Host CUDA sees the RTX 3070 even when
   a sandboxed CUDA check reports false.
7. Validate the depth equation with independent analytic distances and validate
   rendered depth against a Bullet ray hit in camera Z. Test optical transform
   round trips and a mocked interface call separately; mocked XYZ validates wiring
   and must never be described as real-model accuracy. Real inference results are
   saved separately in the simulation run directory.

Sharper images come from larger width/height; the renderer now enables shadows
and offers optional desktop OpenGL. These are rendering changes, not physics or
perception accuracy guarantees. Keep CPU TinyRenderer for reproducible headless
checks and the current one-shot capture workflow.


Task-2 observed result, 2026-10-12: official pinned weights were restored into
project-local `.cache/huggingface` (about 1.1 GiB); unchanged real perception ran
successfully on the RTX 3070 in 7.855 s. It returned camera XYZ (0,0,1.626728) m
versus true cube center (0.000005,0.002106,1.073236) m: discrepancy 0.553496 m.
The detector box matches the red cube visually. Valid segmentation and depth
samples still do not imply accurate metric depth, especially on synthetic images.
This error is far larger than the cube's surface-to-center difference.

The user installed SciPy (now 1.18.1) and CUDA toolkit; the agent installed no
packages. Full verification: 94 tests pass, one historical dataset test fails
because a frozen manifest records the old /mnt/c/projects/... WSL raw-data path.
Preserve that provenance and document environment relocation instead of changing
frozen evidence just to obtain a green run. All five simulation checks pass.
A higher-resolution 1280x960 shadowed render completed; optional desktop OpenGL
has not been exercised. See phase-02.md for evidence paths and next steps.


## 17. Eye-to-hand calibration, camera matching and diagnosis

Read [the full hand-eye guide](docs/handeye-calibration.md) for commands,
coordinate diagrams in equations, observed matrices, error definitions and hardware
setup. The new solver lives in calibration/solve_handeye.py; the rendering and
capture workflow is control/sim/calibrate_handeye.py.

1. Decide where the camera is attached. A fixed base/mast camera watching a marker
   on the moving gripper is eye-to-hand. A camera on the moving wrist observing a
   stationary board is eye-in-hand. The user identified the Aurora930 Pro but has
   not decided its mount, so physical camera matching remains pending.
2. Model name and advertised FOV are not a unit's measured intrinsics. The product
   page/manual even disagree on FOV. The example JSON is explicitly approximate
   (640x400, 51-degree vertical FOV, provisional fixed position). Replace its
   intrinsics with measured rectified RGB fx/fy/cx/cy and its pose with calibrated
   extrinsics when hardware is available. Bullet now uses an off-axis frustum
   for unequal focal lengths/off-center principal points; real distortion must
   be handled by rectifying real images, not pretending the ideal renderer has it.
3. Generate an ArUco dictionary marker with OpenCV and a white quiet zone. UV-map
   it onto a real mesh in Bullet. Set a single rigid marker-to-tip transform;
   changing board orientation independently at each pose invalidates hand-eye
   calibration. The implementation follows the tip with an invariant transform,
   rather than drawing markers onto final RGB images or billboarding each frame.
4. Sample 12 actual joint configurations with seed 42, inside URDF limits, and
   record FK from Bullet's tip LINK pose. Undo the robot base inertial/COM offset
   before forming base_from_gripper. Using base COM or link COM as if it were
   the URDF root/tip is an avoidable coordinate bug. These are kinematic snapshots,
   not validated dynamic trajectories. Save all acquisition rejection reasons.
5. Detect marker corners in rendered RGB using cv2.aruco with subpixel refinement.
   The physical black-square size is 0.07 m; the outer white border is not part
   of solvePnP's square size. IPPE_SQUARE requires the documented top-left,
   top-right, bottom-right, bottom-left 3D corner ordering. Refine pose with LM.
   Near-frontal planar observations can have ambiguous orientation despite a
   tiny image residual. Require observed tilt 15–65 degrees and <=0.5 px PnP
   residual, without using true calibration error to choose accepted samples.
6. Let B_G be base_from_gripper, C_T camera_from_marker, X base_from_camera.
   For eye-to-hand, inverse(B_G) @ X @ C_T is the constant gripper_from_marker.
   Pass inverse(B_G), not B_G, into cv2.calibrateHandEye's gripper2base slots.
   OpenCV PARK returns X in this configuration. Invert both rotation and
   translation correctly: R_inv=R.T, t_inv=-R.T@t. At least two nonparallel
   rotational motions are necessary; translations alone cannot solve the problem.
7. Keep units honest. Reprojection is in pixels. Print a separate physical 3D
   alignment error in centimeters and a marker-center rigid-mount consistency
   scatter. Compare the solved camera pose with simulator truth only for
   evaluation; never feed that known pose to the estimator. Save poses, images,
   intrinsics, criteria and result matrix so the standalone solver can reproduce it.
8. Investigate the earlier learned-depth error using the exact same image and
   pixels. The diagnostic replays saved RGB identically, compares SAM with a
   simulator object-ID mask, and compares metric rendered Z against a physics ray.
   SAM/cube IoU is 99.48%, while ray/render Z differ by only 1.5 mm. Learned median
   Z=1.6267 m vs simulator surface Z=1.0622 m on the same mask. This isolates a
   learned metric-depth mismatch for this synthetic scene, not a half-meter
   camera-transform or segmentation error. No correction was fitted. Changing
   extrinsics cannot repair inaccurate learned Z. Later use the Aurora's aligned
   measured depth in an explicit branch after verifying sensor scale/invalid data.
9. Handle relocated datasets as a runtime path problem. The frozen manifest
   records an original /mnt/c WSL root, while this machine uses /run/media/...
   The local-data test now accepts SPATIALSENSE_SUNRGBD_ROOT; the original default
   and provenance stay intact. Run:
   `SPATIALSENSE_SUNRGBD_ROOT="$PWD/data/SUNRGBD" python -m pytest tests -q`.
   Read [dataset-paths.md](docs/dataset-paths.md) for symlink/bind-mount and
   new-manifest alternatives. Do not silently edit frozen bytes or skip checks.

Observed results: final 1280x960 acquisition recovered camera position within
0.469 cm and orientation within 0.194 degrees, with mean 3D corner error 0.802 cm
and image reprojection 4.343 px. The approximate hardware-resolution 640x400 run
was worse (camera translation 4.675 cm, corner error 2.422 cm). Larger simulated
images do not give the real sensor more pixels. Increase the marker's actual
image footprint, improve image capture, use measured intrinsics, and verify on
additional poses before using calibrated positions for grasping. These residuals
are in-sample diagnostics, not held-out or real-hardware accuracy.

Verification: 99 tests pass with the explicit local root override. Four new tests
cover exact known-transform recovery, degenerate motions, independent ArUco/PnP
and measured-intrinsics projection. All 442 frozen files match recorded hashes.
No packages installed by the agent; OpenCV/ArUco was already available. The next
required user decision is the physical mount, followed by unit-specific intrinsics
and independent calibration validation before collision-aware motion work.


## 18. Known simulator intrinsics, held-out validation and a model-target viewer

The user confirmed a fixed camera mounted externally, separate from the robot,
and deferred camera connection. We therefore use the simulator's exact ideal
projection and keep real unit-specific intrinsic/extrinsic retrieval pending.
No camera driver or package was installed. The physical setup is eye-to-hand.

Intrinsics are the camera's internal pixel geometry: fx/fy express focal lengths
in pixels, cx/cy locate the optical-axis principal point. Real distortion describes
lens warping; our ideal renderer uses zero distortion. For the current 640x480,
55-degree vertical-FOV simulation, Camera.intrinsics derives fx=fy=461.035710,
cx=320, cy=240. These come from the configured projection, not the manufacturer,
physical measurement or benchmark dataset. They are exported as sim_intrinsics.json
with physical_measurement=false. Intrinsics enable pixel/depth back-projection
and PnP; hand-eye extrinsics map camera XYZ into the robot base. Neither repairs
an inaccurate depth estimate by itself.

To validate a calibrated transform, freeze it and collect different poses.
The new --validate-from mode loads an existing result, generates 12 poses with
seed 73 (fit seed was 42), excludes positions within 2.5 cm or joint vectors
within 0.10 rad of training configurations, and applies the same observed image
quality criteria. It never invokes calibrateHandEye again. Record the source
hash, check transform equality, save capture rejections, then compute new-pose
3D/pixel errors. This avoids reporting training residuals as validation.

Observed held-out corner errors: 0.709 cm at 1280x960 and 3.606 cm for the
approximate Aurora930 Pro 640x400 profile. Image reprojection: 4.760 and 8.517 px.
Both transforms match their source bitwise. Minimum train/test tip distance
was 3.019 cm; new poses share the simulated camera/workspace, so they do not
constitute independent hardware/domain validation. Native-profile acquisition
failed/rejected more candidates; every rejection is preserved in the audit.

Run the model-target simulation from the root:
`python -m control.sim.predict_scene --live --infer --output control/sim/runs/my-live-01`.
With --infer it calls unchanged locate_object on the current rendered RGB;
without it, the saved actual model prediction is reused after exact RGB replay
verification. Existing cached weights are used offline. The predicted camera
point is transformed first by solved base_from_camera, then world_from_base.
The magenta sphere marks that MODEL point; the red cube is scene truth for
comparison. Orbit the live window, close it/Ctrl+C to exit, or omit --live for
headless captures. The fixed-camera ray can hide the erroneous point behind
scene geometry; target_overview.png shows it from a separate diagnostic view.
The overview never becomes a perception input.

The current prediction remains 55.05 cm from the cube and 27.70 cm below the
tabletop. This makes the learned-depth limitation visible in robot space.
The arm currently holds its pose; IK/motion is the next controller task. The
SUN/REAL datasets remain evaluation data from their own cameras; their XYZ
cannot be assumed to describe the simulated table. Before motion, validate
chosen depth/target accuracy and add reachability/collision checks explicitly.

Verification: 101 tests pass with SPATIALSENSE_SUNRGBD_ROOT set to the local
raw-data directory. New tests check frozen-calibration camera compatibility and
camera/base/world multiplication order. Headless prediction rendering and both
additional-pose captures completed; the live desktop window is provided but
was not exercised in the agent's headless environment. Full details and evidence
paths are in docs/handeye-calibration.md. All previous artifacts remain intact.


## 19. Build an interactive viewer without changing the perception camera

A saved RGB image cannot orbit around the scene. PyBullet's GUI can, but native
navigation depends on modifier gestures and a one-shot script can close the
window immediately. We added a persistent viewer and explicit controls to make
inspection straightforward. The previous section's desktop limitation is now
resolved by actual GUI checks; physical camera hardware is still deferred.

Start from the project root with `source .venv-linux/bin/activate`, then
`python -m control.sim.viewer`. VS Code can launch the same module with F5 using
**SO-101: Interactive simulation**. That launch configuration sets the project
working directory and `.venv-linux` interpreter. Default runs replay the saved
actual model prediction after exact RGB matching; `--infer` calls unchanged
locate_object with cached weights. Each run gets a new timestamped output path.
`--headless` only saves images. The older `scene --gui` also stays open now.

The implementation uses Python, PyBullet, NumPy and Pillow. `OrbitCamera` in
viewer_controls.py stores yaw, pitch, distance and a world-space focus point.
Mouse movement changes yaw/pitch for orbit; right/middle drag changes focus in
camera-relative directions. Keyboard WASD pans, Q/E changes height, arrows orbit
and +/- changes distance multiplicatively. Limits prevent zero distance and a
flipped vertical view. Presets restore overview or choose top/front/side/sensor
pose; F/G focuses cube/model target. P saves an HD image and Escape exits.
Click the simulation window first; H prints help. +/- works even if the backend
does not forward mouse wheel events.

`ViewerControls.update` polls PyBullet's input queues and applies the controller
state to resetDebugVisualizerCamera each frame. The simulation runs four
1/240-second physics steps per nominal 60 Hz viewer update. A real OpenGL check
revealed that camera resets are asynchronous on Bullet's GUI thread. Reading
camera state back immediately can give an older pose and undo a fresh input.
Keep the controller's camera state authoritative and wait briefly only when
verifying GUI read-back. A regression test confirms changes persist across updates.

The movable viewer and fixed sensor serve different purposes. `scene.camera`
defines the actual RGB-D input, K and optical/world transform. Viewer orbit
never changes it. Preset 5 matches sensor pose while retaining presentation
aspect ratio, so it is not an exact sensor pixel export. Capture and verify the
original RGB-D before adding decorative materials/geometry; this preserves the
saved real prediction and solved calibration. Added visual fixtures have no
collision shapes, preserving the physical tabletop and arm model.

For visual clarity, presentation.py adds table legs/frame, a 10 cm surface grid,
neutral floor, a schematic fixed external camera stand, contrasting materials
and shadows. Live OpenGL starts at 1600x1000 with 4096 shadow maps. Exported HD
images use TinyRenderer at 3200x2000 and Pillow Lanczos downsampling to 1600x1000.
Supersampling averages finer pixel coverage and reduces jagged edges; it does
not add physical detail to the official meshes. `--quality standard` uses direct
HD captures and 2048 GUI shadows. Screenshot capture can briefly pause input.
CUDA model inference and OpenGL desktop rendering select graphics devices
independently; the verified desktop renderer was Intel Mesa, with no package changes.

Validation: 106 tests pass with the local SUNRGBD root override. New tests cover
mouse orbit/release, pan/zoom/keyboard limits, sensor-pose consistency, collision
isolation and persistent camera updates. An actual GUI check applied synthetic
mouse/key inputs and read changed OpenGL camera state; the older GUI command
also opened and exited successfully. Final evidence is in
control/sim/runs/viewer-quality-03/verification.json. All 442 frozen hashes match,
RGB replays exactly, depth matches the preceding target viewer bitwise, and
localize.py is unchanged. The older comparison depth differs by at most 0.025 mm;
this is separately recorded rather than claimed bitwise identical.

The clearer viewer still shows the same model target 55.05 cm from the true cube.
Presentation quality is separate from metric prediction accuracy. Next, validate
target accuracy/tolerances in controlled scenes, then add reachable-target and
collision-aware IK checks before moving the simulated arm. Read
[the viewer guide](docs/simulation-viewer.md) for all controls and troubleshooting.


## 20. Diagnose a wrong 3D target before trying to correct it

The current scene viewer works, but the pink marker is still a raw model-derived
target. To diagnose a miss, follow its data path rather than moving the visual
marker manually: object box -> mask -> depth -> camera XYZ -> calibrated world
XYZ. Use saved run artifacts so each alternative calculation uses the same image
and target. This investigation used Python/NumPy homogeneous transforms, JSON
reports and cached model configuration; no inference source or dependencies changed.

Start with depth-audit-01/diagnosis.json: SAM/true-cube IoU is 99.48%, while
learned median Z is 1.626728 m against 1.062184 m for identical simulated mask
pixels. This confirms a learned-depth error for this frame. The simulated ray
check differs by only 1.5 mm. Check the calibration independently: exact versus
solved camera transforms move the bad predicted point by only 3.717 mm. A large
error already present in camera Z cannot be repaired by refining millimeter-scale
camera-to-base translation.

For this near-center pixel, camera XYZ is (0,0,Z). In NumPy, world position is
`R @ np.array([0,0,Z]) + t`. The camera forward direction is R[:,2], approximately
(-0.4665,+0.6997,-0.5411). Its negative world-Z component means excess predicted
depth moves the target downward. At camera height 1.35 m, predicted depth gives
height 1.35-0.5411*1.6267=0.4698 m, below the 0.75 m table. Solved calibration
gives 0.4730 m. No sphere fell; its static collisionless marker was created at
those coordinates. The saved calculation is depth-explanation-01/analysis.json.

The metric depth network receives RGB, not simulator depth, actual object size
or camera K. It estimates meters from learned appearance/scale priors. The
verified checkpoint is the metric indoor model with max_depth=20. Official
indoor metric training uses synthetic Hypersim, so avoid reducing the cause to
"real-image training cannot handle simulation." Our small 22x24-pixel cube,
rendering and camera/workspace distribution can still be unfamiliar. Controlled
experiments are needed to separate those contributors. Existing SUN/REAL data
was evaluated and used for offline scalar fitting; it did not retrain the model.
CUDA changes speed, not the learned mapping.

Distinguish three localization sources in the next experiment. Raw monocular
preserves unchanged locate_object. A separately labeled RGB-D branch keeps its
object mask and back-projects aligned sim depth (future hardware depth must be
registered and unit-checked). A known-table/size branch intersects object rays
with an explicitly assumed target-height plane. The latter bypasses learned
depth but requires valid support/height assumptions. The analytical known-cube
plane example is about 7.9 mm from center in this one frame, not general accuracy.

To improve learned depth itself, collect varied calibration scenes, freeze a
disjoint test set, measure stable bias and fit a scale or offset only if supported.
Correct XYZ consistently before applying extrinsics. Old near/far factors scale
only front_surface_distance_m; the viewer uses position_camera_m. They also use
reference-based routing and mixed datasets, so blindly applying them cannot
establish simulation XYZ accuracy. A single-frame ratio 0.652958 matches surface
depth by construction and is not held-out validation. Evaluate larger indoor
models, input detail/preprocessing and workspace-specific fine-tuning only with
separate baselines and tests; no model download/training happened in this task.

Finally, choose what "at the object" means. A median of visible surface points
does not equal the center or a grasp pose. Even sim depth through the solved
transform leaves a roughly 1.48 cm center discrepancy in this frame, partly
from that definition. Use explicit size/shape/pose estimates for a center target.
Reject below-table/out-of-workspace points before control. Height-clamping this
bad target would leave 46.51 cm XY error; it hides a symptom rather than measuring
the object. See [the detailed accuracy plan](docs/depth-accuracy-plan.md) for
the recommended RGB-D/raw comparison, limitations and verified primary sources.


## 21. Swap metric depth sources without changing object localization

We added `external_depth_map=None` as an optional keyword argument to the public
locate_object function. The user explicitly authorized this live source change
after earlier tasks preserved the monocular implementation. The default API
still runs Depth Anything; a supplied map replaces only that depth-model call.
Grounding DINO selection, SAM mask, valid-depth rules, percentile distance,
back-projection and median XYZ remain identical, as does the result schema.
This uses existing Python/NumPy and requires no new dependencies or camera SDK.

The contract is HxW floating-point camera optical-Z in meters, already aligned
to the RGB pixels and their intrinsics. Validate exact shape and floating dtype
at entry. No automatic resizing or unit guessing: integer sensor millimeters
must be converted by the acquisition adapter first. Existing NaN/Inf/nonpositive
filtering handles missing data, with the same 25-sample/50%-coverage requirements.
If the supplied map is unusable, return insufficient_depth; do not switch back
to a learned estimate silently. Reading without mutation also supports read-only
sensor buffers. Matching dimensions alone cannot prove geometric registration.

To reproduce the simulation injection:

```python
rgb, depth_m = scene.render_rgbd()
result = locate_object(rgb, "the colored cube",
                       intrinsics=scene.camera.intrinsics(),
                       external_depth_map=depth_m)
```

render_rgbd returns both arrays from one Bullet capture and converts depth-buffer
values to meters using the configured near/far planes. Pass them before more
physics steps or presentation changes. compare_cube forwards that array through
the generic keyword, then compares returned geometry with separate cube truth.
The viewer and comparison CLI now choose sim depth by default. Start with
`python -m control.sim.viewer`; use --depth-source monocular for fresh learned
depth or --depth-source replay for the preserved old prediction. The existing
--infer flag remains compatible; fresh inference is now default. Reports save
source provenance and complete comparison results, without altering API fields.

For the future Aurora930, the adapter will synchronize RGB/depth, convert the
documented sensor units to meters, register/rectify into the RGB grid, supply
that grid's K and mark invalid pixels. Confirm optical Z versus radial range.
Then pass external_depth_map exactly as above. There is no hardware-specific
logic in localize.py and no connected camera/SDK work in this task.

Verify both branches with deterministic fixtures. Identical maps from a depth
stub and external injection must give identical results and detector/segmenter
behavior. Make get_depth fail if external injection calls it. Check read-only
inputs are unchanged, reject shape/type mistakes, preserve no-detection/empty-mask
behavior and ensure invalid supplied depth never falls back. A rendered-depth
integration fixture checks the same interface plus physical back-projection.
The full suite passed 120 tests; fourteen new cases cover these requirements.

The historical correction test originally hashes the exact old localize.py.
Updating the source appropriately failed that old-source check. Preserve the
old bytes under docs/archive/localize-before-external-depth.py, verify SHA-256
8a8a7895aaf7aaba5afcf90fc118e18180aaf6f07b414c76a743d34b7a36abf1, and make the
historical test/report reader resolve that snapshot, just as for the archived
evaluator. Do not change frozen provenance or skip validation. Current source
receives a distinct hash in new run reports. All 442 frozen artifacts still match.

The completed real detector/SAM CUDA run used cached weights offline and loaded
no depth model. Its box, confidence and segmentation fields match the saved
baseline, while Z changes from 1.626728 m to 1.062184 m. After solved calibration,
the pink target is 1.476 cm from cube center instead of 55.050 cm, now at world
height 0.77863 m above the 0.75 m table. This demonstrates depth-backed surface
localization on one scene, not improved monocular weights or a center/grasp pose.
Evidence and verification: control/sim/runs/external-depth-viewer-01/.

Next: test multiple positions and occlusions under an explicit target definition,
then implement reachability and collision-aware IK. Read
[the external-depth guide](docs/external-depth.md) for API usage, commands,
provenance and the sensor integration contract.

## 22. Select a target definition and separate calibration error

Use NumPy geometry and the existing PyBullet RGB-D capture with Grounding DINO
detection and SAM segmentation. Add keyword `target_mode` to `locate_object`;
keep `front-surface` as its default so historical dataset evaluation stays exact.
That default reports p10 depth separately from its coordinate-wise median XYZ.
For `grasp-center`, take the full mask centroid u=mean(column), v=mean(row), add
the configured pixel origin, and take Z=median(finite positive mask depths).
Back-project X=(u-cx)Z/fx and Y=(v-cy)Z/fy with the same intrinsics. Keep existing
coverage/sample checks. Invalid depths affect Z selection, not mask centroid.
Use float64 for the median, consistent with existing back-projection precision.

Call it with `external_depth_map=depth_m, target_mode='grasp-center'` in fresh sim
comparison/viewer inference. `depth_m` must be the same RGB capture's aligned
optical Z in meters; future Aurora output uses this identical interface. Preserve
p10 as a diagnostic. Add the new mode only where desired, leaving benchmark
callers unchanged. Replay keeps its original prediction, not a recomputed mode.
Run `python -m control.sim.viewer`, or headless
`python -m control.sim.predict_scene --output control/sim/runs/grasp-center-new`.
Switch back using `--target-mode front-surface`.

To diagnose errors, transform the SAME camera point twice: once through solved
camera-to-base and base-to-world calibration, once through exact simulator
camera-to-world. Let e_definition=p_exact-p_true and e_calibration=p_solved-p_exact.
Then e_total=e_definition+e_calibration. Compare vectors before norms; norms do
not add and cannot allocate meaningful percentages. The first residual includes
segmentation and rendering, so name it non-calibration residual. Optionally
repeat centroid/median geometry with the oracle visible-object mask purely for
diagnosis, never as a replacement for model detection in the actual pipeline.

Completed run: solved error 1.4798 cm, exact-transform residual 1.1269 cm,
calibration displacement 0.4007 cm. Prior surface-median error was 1.4764 cm: the
new rule does not find a hidden physical center, since median Z was already used.
Oracle mask still gives 1.1393 cm residual, and changes the target by just
0.153 mm relative to SAM. Thus most remaining error is the visible-surface versus
volume-center definition, with renderer sampling also present. A center estimator
needs geometry/shape assumptions; blindly adding a depth offset is not general.

Validate asymmetric masks so centroid differs from coordinate-wise point median,
depth holes, both pixel origins, model/external sources, unchanged defaults,
unknown modes and vector decomposition. Full suite: 126 pass. Existing evidence
and 442 frozen hashes remain unchanged. Pre-change code is archived for old-run
reproducibility. See [the full guide](docs/grasp-center.md) and
`control/sim/runs/grasp-center-01/verification.json`. Next build and validate a
geometry-based center/contact estimator across held-out poses before IK.

## 23. Evaluate RGB-D across positions without hiding axis errors

Use `control.sim.evaluate_rgbd` to run an explicit, fixed 18-case matrix: six XY
locations at three support heights. PyBullet provides a dynamic cube, neutral
static pedestals, 240 settling steps, and true post-settling center. Capture RGB
and aligned optical-Z depth together, then run existing Grounding DINO, SAM and
`locate_object(..., external_depth_map=depth, target_mode='grasp-center')`. Keep
query, cube size/color, camera and solved calibration fixed. This evaluates the
current algorithm; do not tune it against the test positions or feed object truth
into inference. Use only cached models offline; never install dependencies here.

Read camera configuration from the current localization capture, not calibration
samples: the viewer uses 640×480 while calibration was captured at 1280×960. An
initial sweep inherited the latter resolution; it is preserved separately as
`rgbd-sweep-01`. The main `rgbd-sweep-640-01` uses the same viewer camera input and
checks that its camera pose matches the solved extrinsics. Save the resolution
and matching K explicitly. Resolution changes detector behavior, not just image
appearance; do not silently mix results across resolutions.

Report prediction-minus-truth vectors in both frames. World X/Y are horizontal
offsets, world Z is height (+ above). Optical X points right, optical Y down,
optical Z forward. A tilted camera makes world height and camera depth different
quantities. Give signed axes, mean absolute errors, RMSE, extrema and horizontal
magnitude, with 3D norm only as an additional summary. Signed means alone can
cancel left/right misses. Apply exact and solved camera transforms to the same
point to isolate calibration displacement; vectors add, magnitudes do not.

Save each RGB/depth/report, preset manifest, source snapshot/hash, calibration
hash and historical references. Build labeled CSV/Markdown tables, retaining
non-ok rows with missing errors, never zero substitutes. Include all status-ok
rows in metrics even if they selected the wrong object. API ok only means a point
was returned. Earlier monocular measurements belong in a clearly separated
historical single-scene table, not per-position guesses or live branch selection.

Run in the activated environment:

```bash
python -m control.sim.evaluate_rgbd --output control/sim/runs/rgbd-sweep-new
SPATIALSENSE_SUNRGBD_ROOT="$PWD/data/SUNRGBD" python -m pytest tests -q
```

Completed main results: 18/18 returned points, mean 3D error 12.140 cm, worst
39.521 cm. Mean absolute world XYZ=(5.729,7.863,4.399) cm; camera XYZ absolute
errors=(3.698,8.079,5.666) cm. Detector overlays show 6 table boxes, 8
pedestal-inclusive boxes and 4 tight cube boxes. These visual categories are
diagnostic, not measured mask IoU or success thresholds. The tight-cube subset
is 1.421–1.493 cm, but do not report that subset as overall accuracy. Calibration
displaces points by only 0.402 cm on average; exact-transform error is still
12.155 cm. Aligned depth fixes the earlier scale problem, not object selection.

129 tests pass, including independent signed-axis fixtures and failure accounting.
All 442 frozen artifacts remain unchanged. [Full comparison](docs/rgbd-comparison.md)
and [method guide](docs/rgbd-sweep.md) link to reproducible evidence. Next prioritize
target selection/rejection, preserving this baseline and using separate validation
scenes; then improve object center/contact geometry and add IK.

## 24. Audit the actual DINO prompt before tuning thresholds

Trace the caller and processor input separately. The old sim constant was
`the colored cube`, but `perception.detect.detect_objects` already stripped
whitespace, lowercased and appended a period, so DINO actually saw
`the colored cube.`. Change the red-cube scene's query to `a red cube.`; this
adds specific color/shape wording without modifying dataset queries or detector
defaults. Future objects require descriptions matching their actual appearance.

Read thresholds from the detector signature: box_threshold=0.35 and
text_threshold=0.25. locate_object passes no overrides. Store the normalized
processor text and these defaults in future comparison reports, and the selected
confidence in future sweep rows. Old reports did not serialize thresholds, so
distinguish recovered source defaults from values logged at inference time.

For the original 18 scenes, read perception.confidence from each saved JSON and
join by scene ID with the existing visual box-review CSV. Save a new audit CSV
and source hashes without modifying the original evidence. Correct tight-cube
boxes score 0.494232–0.584999; wrong/inclusive boxes score 0.484206–0.584154.
Wrong P06 at 0.584154 outranks tight-cube P10 at 0.494232. A single threshold
cannot keep all useful detections and remove every wrong one; rejection also
reduces coverage. Under a highest-confidence policy, raising the threshold cannot
make a lower-ranked correct box outrank the wrong box.

Inspect installed Transformers GroundingDinoProcessor postprocessing to interpret
these values: sigmoid token scores are reduced by maximum to obtain box scores,
then compared with box_threshold. text_threshold selects tokens for decoded
phrases; our wrapper ignores those returned phrases and labels every box with
the query. Thus changing text_threshold alone does not change this wrapper's
selected boxes. Confidence is not a calibrated correctness probability.

This task only standardized wording and audited original scores; it did not
prove new-prompt accuracy. Next run the same matrix at unchanged thresholds
into a fresh directory (`python -m control.sim.evaluate_rgbd --output
control/sim/runs/rgbd-red-query-new`) and compare by scene ID, then use independent
scenes before claiming generalization. All 18 scores are in
[the audit](docs/detection-query-audit.md). 129 tests passed in 4.44 s, including
the sim call's exact query and recorded thresholds; all 81 original sweep files
and 442 frozen artifacts remain unchanged. No dependencies or models downloaded.

## 25. Reject implausibly large detections before computing a target

Add a pure NumPy `check_box_sanity` helper and validated `BoxSanityConfig`. Call it
in locate_object immediately after highest-confidence box selection, before SAM,
get_depth, back-projection or calibration. Keep it optional so dataset evaluation
remains unchanged. Sim passes expected_size_m=0.035; physical object size is an
explicit prior, not derived from ground truth. Use aligned depth already captured
with RGB; this is also the future Aurora interface.

First reject box area/image area >0.10. Then, for an expected size, take p10 finite
positive box optical Z with at least 25 samples and 50% coverage. Predict frontal
area fx*fy*(size/Z)^2 and reject a ratio >6. Near-depth sampling permits larger
boxes conservatively; the sixfold area allowance covers orientation and loose
bounds. These are configurable heuristics, not exact shape reconstruction.
At f=461 px, 3.5 cm and 1 m, frontal size is about 16.1 px per side.

Return detection_rejected or detection_review_required with a reason and all
measured metrics, leaving position_camera_m=None. Keep original box/confidence
for debugging. Missing or sparse aligned depth must not silently pass a requested
physical check or invoke monocular depth. Image-area-only checking is explicitly
available with expected_size_m=None. Do not silently pick a different candidate.
This catches oversized semantic mistakes upstream; robot reachability/collision
checking still belongs downstream and is a separate requirement.

Test high-confidence wrong boxes with downstream functions replaced by failing
stubs to prove rejection happens before segmentation/3D. Test depth and intrinsic
scaling, invalid configuration, holes/coverage and area-only behavior. The full
suite passes 143 tests; rendered RGB-D integration still passes.

Replay the gate without rerunning models using:

```bash
python -m control.sim.audit_box_sanity --output control/sim/runs/box-sanity-audit-new
```

The saved original sweep produces 6 image-area rejections, 8 projected-size
rejections and 4 accepted tight-cube boxes. Ratios are 2.17–2.39 for accepted
cubes versus 17.54–27.66 for pedestal-inclusive boxes. This prevents returning
those fourteen bad targets; it does not recover fourteen good detections. Only
4/18 original candidates survive. No new-prompt performance or generalization
is implied by this same-scene gate replay. All original sweep and frozen hashes
remain intact; the pre-change localizer is archived. Next validate fresh prompt
plus gate with both coverage and XYZ error, then handle recovery and reachability.
See [the gate guide](docs/box-sanity.md) for policy, statuses and evidence.

## 26. Compare a changed pipeline on exactly the same scenes

Rerun the unchanged 18-case sweep in a fresh directory using cached models:

```bash
python -m control.sim.evaluate_rgbd --output control/sim/runs/rgbd-red-gated-new
python -m control.sim.compare_sweeps --after control/sim/runs/rgbd-red-gated-new --output control/sim/runs/rgbd-paired-new
```

The pairing tool joins by scene ID, rejects duplicates or different ID sets,
and checks equal preset cases, K, camera and calibration hash. It then requires
exact equality of RGB pixel arrays and metric depth arrays, plus identical
settled truth within 1e-12 m. Verify CSV error values against per-scene JSON,
RGB-D/grasp-center modes, no learned-depth model, and exact new prompt/thresholds.
This prevents comparing a changed scene or capture configuration to an old score.
Keep all old artifacts unchanged and save both CSV source hashes.

Report before/after signed world and optical XYZ for every ID, confidence, gate
reason and status. A rejected detection has no XYZ/error; never substitute zero
or omit its row. Give coverage and both full-run metrics and before/after metrics
on the same retained subset. Lower mean error alone can hide rejected hard cases.
A nonzero sweep exit can mean completed intentional rejections: inspect all 18
reports and summary, rather than assuming the run crashed.

Completed results: all captures match; 17/18 return targets and P14 is rejected
because its table box covers 49.12% of the image. The original all-18 mean was
12.140 cm, worst 39.521 cm. On the identical 17 retained IDs, the fair paired
comparison is mean **10.529 → 1.438 cm**, worst **33.892 → 1.531 cm**. New absolute
world XYZ averages are (0.645,0.716,1.055) cm; optical XYZ averages are
(0.122,0.168,1.075) cm. All original four tight-cube cases remain, with thirteen
additional retained cube-scale targets. Overlay review supports their selections.

Only query and gate changed together; thresholds stay box=0.35/text=0.25. This
measures the combined change and cannot isolate each contribution. No monocular
inference was run or selected. Remaining surface-center/calibration offsets
persist; repeated-scene improvement is not held-out or real-camera validation.

145 tests passed in 4.41 s. All 81 original sweep files and 442 frozen artifacts
are unchanged. [Full paired table](docs/rgbd-paired-comparison.md) and
`control/sim/runs/rgbd-paired-01/` preserve CSV, source hashes and verification.
Next inspect P14's candidate list for possible controlled recovery, then validate
on independent scenes before physical-center/contact estimation and IK.

## 27. Inspect every candidate and isolate view occlusion

Use the actual saved RGB and the public detect_objects call with the exact query
and thresholds. Verify its top result reproduces the saved selected box/score.
Export every returned candidate, not just rank one. For deeper diagnostics, run
the identical processor/model with a zero score cutoff and save all raw proposals
with score, box, phrase and whether they pass the production cutoff. Keep this
export separate; it must not lower thresholds or substitute oracle-selected boxes
in production. P14 gives two production candidates: table 0.487953 and pedestal
0.469176. Both fail the size gate; the best raw proposal near the known cube is
0.162237, below 0.35. All 900 raw proposals are saved.

Check scene IDs against the manifest before comparing images. The same-XY trio
is P02/P08/P14 at supports 0/8/16 cm; P01 has a different Y. Save actual images
side by side with explicit labels, plus equal-size context crops without drawing
boxes over the features being examined. P14 visually places the gripper in front
of most of the cube. To quantify that, recreate each original scene and assert
exact RGB/depth equality. Read object-ID masks, remove the robot without physics
steps, and rerender. Count newly visible cube pixels versus its robot-free
silhouette. The oracle geometry is diagnosis-only, not a perception fallback.

Result: P02 290/290 visible pixels, P08 301/301, P14 only 97/339, or 71.39% hidden
by the robot. P01 also has no robot occlusion. P14's whole cube bbox is inside
the image and there are no robot-cube contacts. The visible patch is slightly
darker, but means over different visible faces do not isolate lighting; removing
the robot also changes shadows. Occlusion is directly demonstrated, while the
precise causal contribution of shadows/model context is not separately measured.

Reproduce with `python -m control.sim.inspect_p14 --output
control/sim/runs/p14-candidates-new`. Source compiles; real cached detector run
and four RGB/depth-exact replay assertions pass. No production pipeline change
or new package/model download. All 442 frozen files, 81 original sweep files
and both paired CSV hashes remain unchanged. See [images and candidate table](docs/p14-candidates.md).
Next test a camera-clear arm pose or viewpoint as a separate controlled scene
change; keep P14 rejected rather than accepting the second oversized candidate.

## 28. Measure confidence versus occlusion without selecting poses by score

Keep the P14 cube's settled pose, support, camera/K and light settings fixed.
Reproduce original RGB/depth first, then reset only shoulder_pan without stepping
physics. Render an object-ID mask for each pose and compare it with a robot-free
cube silhouette: hidden pixel count / full projected silhouette pixel count.
Do not confuse this with 3D surface-area occlusion. Pick the nearest poses to
20/40/55% plus the original 71% from a geometric scan BEFORE running any models.
This avoids choosing examples based on detector success. Check cube pose is
unchanged and selected poses do not penetrate the cube or support; this still
does not validate collision-free motion between captures.

Call DINO at the fixed query/thresholds and export all raw proposals separately
at threshold zero. Associate cube-region proposals using the same diagnostic
bbox-IoU convention (>0.3) as the previous audit. Record the strongest cube
proposal score even below threshold, alongside the actual top-ranked detection
and its size-gate result. A high-scoring table is not successful cube detection.
The oracle association is for measurement only; never feed it into production
selection. No SAM or XYZ result is claimed by this detector-tolerance test.

Commands (new output directory):

```bash
python -m control.sim.occlusion_sweep prepare --output control/sim/runs/p14-occlusion-new
python -m control.sim.occlusion_sweep infer --output control/sim/runs/p14-occlusion-new
```

Measured cube confidences: 19.764%→0.636352; 39.823%→0.584911;
55.162%→0.513555; 71.386%→0.162237. At box cutoff 0.35 the highest tested
passing severity is 55.16%, with failure by 71.39%. Save this bracket, not a
linearly interpolated hard cutoff. Moving the occluder changes which faces are
visible, shadows and surrounding context; confidence may be non-monotonic and
the same percentage can behave differently from another direction.

Four selected poses passed geometry checks; the original endpoint remains
RGB/depth-identical. Only cached detector weights loaded. All 900 raw proposals
per pose, exact joint poses, geometry search, images, CSV and verification are
in control/sim/runs/p14-occlusion-01. Persisted hashes confirm 442 frozen files,
18 original reports and both paired CSVs unchanged. Source compilation and real
capture/inference assertions passed; no production changes or installations.
[Full guide and images](docs/p14-occlusion-sweep.md). Next narrow the observed
55.16–71.39% interval and validate other occluder directions before selecting
an operational margin; do not advertise a general 55% guarantee.

## 29. Connect perception to a physical simulation grasp and score all attempts

Build a controller around the actual vendored SO-101 joints and mesh contacts.
Use SciPy least_squares for joint-limit-bounded IK with PyBullet FK in a separate
planning client; never reset the executing arm while solving. The arm has five
pose joints plus a revolute gripper, so use position, downward tool-axis and a
weak jaw-direction preference rather than assuming arbitrary six-DOF poses.
Document the tool-center offset; the URDF tip frame is not automatically the
center of the jaw opening. Here the simulator grasp-reference offset is
[-0.033,0,-0.010] m from gripper_frame_link, established on separate development
scenes, not a measured real TCP.

At each trial, move to home with jaws open, spawn/settle the dynamic cube, and
capture aligned RGB-D. Run the existing red-cube query, sanity gate and
grasp-center, then transform camera XYZ through solved camera-to-base and
base-root-to-world. Simulator ground truth is for scoring only. Do not secretly
correct the surface-center offset or use exact extrinsics for controller motion.
Plan above (+5 cm), descend (returned target), and lift (+8 cm). Require all
three IK residuals <5 mm and downward-axis tilt <20° before executing. Use
240 Hz motor control and smooth joint interpolation; track actual approach/
descent TCP error <=12 mm. These gates are separate from detection-size checks.

Close the real revolute jaw and lift using contact physics. No attachment
constraint, disabled collision or cube teleport may turn a failed grasp into a
success. Record explicit forces/friction (10 Nm arm, 1 Nm jaw, finger friction
1.2, cube friction1.0) and keep them fixed across the scored trials. Native mesh
contacts and these assumed values are a simulation model, not physical-camera
or robot validation. Full collision-free motion planning is not implemented.

Generate all20 XY draws before inference with seed20261013 from
X[-0.070,0.065], Y[-0.080,0.080] m. Do not resample failures or tune on these
positions. Preserve unscored controller development separately: initial TCP
pushed the cube; adjusted TCP lifted then slipped at the oracle center; higher
2.5 Nm closure performed worse. Freeze the adjusted TCP/1 Nm setup before the
perception-driven run. Development uses known target explicitly and must never
be mixed into the benchmark denominator.

Score a sustained outcome, not a screenshot or peak height: cube rise >=5 cm
throughout 240 final hold steps, both jaw links in nontrivial contact for >=90%
of samples, and final cube-to-TCP distance <7 cm. Classify the first failing
stage: perception non-ok; calibration/reach IK or tracking; grasp mechanics
failed contact/lift. These are operational categories, not proven causal
attribution; accepted perception error can still cause a mechanical miss.

```bash
python -m control.sim.pick_lift --trials 20 --seed 20261013 --output control/sim/runs/pick-lift-new
```

Completed result: **18/20 successes (90%)**, 0 perception failures, 2 IK-stage
failures, 0 grasp-mechanics failures among the18 executed grasps. Successful
minimum held rise ranges6.860–7.429 cm, with two-jaw contact throughout all
final holds. T05/T17 lift IK residuals5.481/6.076 mm exceed5 mm. Post-run exact-
extrinsics planner checks still fail at5.120/5.743 mm: improve solver feasibility
and joint-limit handling rather than attributing this entirely to calibration.
Do not relabel these trials or claim physical unreachability from solver failure.

146 tests passed, including sustained-vs-transient lift and two-jaw criteria.
Contact traces, motor/IK states, RGB-D, stage images, seed positions and source
snapshot are saved in control/sim/runs/pick-lift-random20-01. Persisted hashes
verify442 frozen files,18 old detection reports and both paired CSVs unchanged.
[Methods](docs/pick-lift-benchmark.md), [20-row results](docs/pick-lift-results.md).
No dependencies/models installed. Next improve IK on independent development
poses, validate held-out positions, and add transfer/release to a specified
destination; the user's enumerated sequence and this benchmark end at lift.

## Recording physical pick-and-place with perception evidence (2026-10-13)

Use `control.sim.record_demo` to extend the successful T01 pick-and-lift through
transfer, lowering, release and retreat. First verify the reconstructed fixed-camera
RGB and metric depth exactly match the archived input. Then replay the recorded
aligned-depth/grasp-center localization and recompute the world target using the
solved hand-eye transform. This avoids changing the experiment simply to film it.
Regenerate the original SAM mask from its saved DINO box via `segment_object`;
show this as a labeled frozen inset, not as live tracking. Project the actual world
target with camera intrinsics for the pink overlay; never snap it to cube truth.

PyBullet runs contact physics at 240 Hz; the existing motor controller is sampled
every 24 steps for 10 fps. Pillow composes the close overview, fixed camera and
mask crop. FFmpeg consumes RGB24 frames and encodes browser-compatible H.264,
yuv420p and faststart MP4. The encoder uses two threads. Profiling interrupted recording attempts located
the delay in TinyRenderer, not conclusively in FFmpeg. The final recording uses
10 fps, 640×480 source views and shadow-free presentation rendering; the initial
perception RGB-D still uses the original shadowed scene. Static pauses reuse
frames instead of re-rendering. No perception inputs or physics are changed. The first unrecorded physical
placement passed. The script refuses existing output folders to preserve evidence.

A pick is not a placement: retain the original 18/20 lift rate and label the video
as one placement demonstration. Score release only when the cube is near the
requested destination, at table height, almost stationary, touching the table and
not the robot. Tests reject held, moving, off-target and unsupported objects.
Run `.venv-linux/bin/python -m control.sim.record_demo --output
control/sim/runs/placement-video-new --video` as one shell command. See
[video and result table](docs/pick-and-place-video.md) for assets and reproduction.
Next measure transfer/release success across the full randomized set.

Final evidence: 28.5 s, 285 frames, 1280×800 H.264; complete decode passed.
Recorded and unrecorded placement metrics match exactly (1.674 cm XY error).
148 tests pass with `SPATIALSENSE_SUNRGBD_ROOT="$PWD/data/SUNRGBD"`; the
initial full-suite failure was the frozen old WSL root, fixed by the runtime
override without modifying provenance. All 442 frozen-file hashes still match.

## Evaluating and filming all randomized placements (2026-10-13)

`control.sim.placement_sweep` extends the original 20 seed-20261013 trials,
keeping each position, home pose, cube and controller fixed. Rebuild each scene,
render RGB-D and demand bitwise identity before reusing its archived aligned-depth
localization. Reapply solved hand-eye calibration. This isolates new transfer/
release behavior without changing perception inputs or selecting easier positions.
Run the original approach, descent, grasp, lift and one-second contact hold;
then preflight and execute a +5 cm world-Y transfer, lower, release and retreat.
Never move past failed IK just to make a dramatic failure animation.

Score all 240 physics samples in a one-second final check: XY error <25 mm,
table-height error <3 mm, speed <10 mm/s, actual table contact and no robot
contact. Save both attempted and unexecuted trials in the denominator. Result:
15/20 placement successes (75%); 18/20 original lifts still pass. T05/T17 reject
lift IK. T08/T11/T19 land stably but miss XY tolerance by ending 2.979/2.739/
2.776 cm from the destination. “Grasp-mechanics” here is the first failed
placement stage, not proof perception/calibration has no contribution.

Diagnose with vectors: final cube minus destination = lower TCP tracking error
+ cube-minus-TCP offset at lowering + subsequent cube drift. The failed releases
show sub-0.7 mm TCP tracking but centimeter-scale held-object offset and drift.
Use this to guide object-relative grasp/release development without secretly
subtracting the simulator's true cube center in production control.

`control.sim.placement_video` renders saved motor/contact states for all 20
trials, with 4x motion and outcome pauses. Visualization pose resets only replay
recorded results; the evaluation itself uses motors and contacts, not teleports.
Pillow composites the views, offline SAM regenerates initial masks (all centroids
match), and FFmpeg encodes H.264. Clickable HTML trial buttons seek to timestamps
from `chapters.json`. The world-XY map proves the starting positions vary.

Run `.venv-linux/bin/python -m control.sim.placement_sweep --output
control/sim/runs/placement-random20-new` as one command. Copy the matched run's
`masks/` directory or regenerate SAM on each archived RGB/box, then run
`.venv-linux/bin/python -m control.sim.placement_video --run
control/sim/runs/placement-random20-new` as one command. Use new output folders.
See [all-trial methods and results](docs/placement-random20.md).

Validation: 148 tests pass with the local SUNRGBD-root environment override;
all 20 RGB-D comparisons, original position/result hashes and original lift
outcomes match. Rechecked all 18 lift/contact and placement-settle traces; all
442 frozen-file hashes remain unchanged. No dependencies installed. Next develop
object-offset/release control and constrained IK on separate scenes, freeze them,
then run matched and held-out full-placement tests.
