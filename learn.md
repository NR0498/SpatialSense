# Learn: SpatialSense, from first principles to a robot project

This is the living learning guide. Current stage: phase-two simulation with fixed-camera RGB-D, solved hand-eye calibration, geometry-aware centering and motor/contact pick-and-place evaluation. A live random-scene video demo is available. Phase-one development is paused; its accuracy limitations remain, and no physical robot motion has been validated. Read [the consolidated checkpoint](docs/checkpoint.md) for the build history, [the benchmark guide](docs/benchmarks-explained.md) for perception results and [the demo guide](docs/random-pick-place-demo.md) to run the simulation.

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

## Selecting by color AND shape among multiple objects (2026-10-13)

Add generic `TabletopScene.spawn_object` with cube/sphere collision and visual
geometry; size means cube edge or sphere diameter. Validate table bounds, finite
coordinates, dimensions, mass and RGBA. Sphere center starts at table height plus
its radius, so it rests rather than intersects the surface. Existing cube API stays.

Run `.venv-linux/bin/python -m control.sim.selection_sweep --output
control/sim/runs/multi-object-selection-new` as one command. Seed20261014 generates
20 sets of 2–4 objects and randomized insertion order/positions. Include both a
blue cube and red sphere in larger scenes: matching only shape or only color is
insufficient. Keep one red cube in every scene and freeze query/thresholds.
Call the real `locate_object` with `the red cube`, aligned metric depth and
grasp-center. DINO normalizes to `the red cube.` at0.35/0.25 thresholds. Transparent
wrappers record real DINO candidates and SAM masks without replacing their outputs.

For evaluation only, get PyBullet's segmentation buffer at the same camera and
check its RGB equals the input. Decode the lower24 bits as body IDs, preserving
background -1. Associate the selected SAM mask by majority overlap and IoU with
visible object masks. This separates identity from geometric-center accuracy:
correct red cube, selected distractor, or no accepted detection/association.
Log the exact no-detection subtype; never treat a rejected box as a literal absence
of detector candidates. Simulator labels are not perception inputs. Save raw RGB,
depth, body IDs, mask, overlaps, candidate confidences and annotated views.

Result: 20/20 correct, 0/20 wrong-object selections, 0/20 no accepted detections. Minimum chosen-mask purity 0.959, IoU 0.957.
151 tests pass; all20 saved selections rechecked, perception code unchanged,
442 frozen hashes preserved. No dependency installations. This is CPU/offline
inference using cached models. Existing15/20 placement rate remains separate.
Next add absent targets, query other objects, and vary occlusion/lighting in new
selection experiments. [Guide and gallery](docs/multi-object-selection.md).

## Testing shape-dependent targets and visual realism (2026-10-13)

Extend `spawn_object` with PyBullet cylinder collision (`height`) and visual
(`length`) geometry; radius=size/2, height=size. A different-sized cube uses the
existing size argument. Keep mass, color, camera and support methodology fixed.
Use the old18-position/height grid for each of35mm cube,35mm sphere,35×35mm
cylinder and50mm cube. This is matched coverage, not a fresh random draw. Preserve
old RGB-D captures and require the35mm cube reconstruction to match them bitwise.

`shape_material_sweep` calls unchanged `locate_object` with aligned metric depth,
grasp-center, shape-specific short queries and unchanged0.35/0.25 thresholds.
The plausibility gate uses each object's known35/50mm size. Score the returned
SAM mask against visible body IDs before averaging valid-target errors. Save
world XYZ and optical XYZ separately, then compare solved versus exact camera
transforms. An additional diagnostic uses the true visible mask with the same
centroid/median-depth rule and exact extrinsics. That is scoring only, never a
truth-based target correction fed into perception or control.

Across all valid detections, total center errors are1.438/1.514/1.547/1.931cm
for small cube/sphere/cylinder/large cube; accepted counts17/17/15/18 of18.
Cylinder P15/P17 include the pedestal in the detected box and are size-rejected,
in addition to its occluded P14. The50mm cube is detected even at P14. Compare
only the15 common accepted positions to isolate geometry: ideal-mask residuals
are1.120/1.213/1.232/1.591cm. Even ideal depth measures visible surfaces. For a
sphere, an orthographic visible-disk median lies approximatelyR/sqrt(2) in front
of its center; R=17.5mm predicts about12.4mm. The larger cube changes size too,
so do not attribute its increase solely to shape.

For appearance, `materials.py` creates deterministic wood grain/board seams and
fine plastic mottling with NumPy/Pillow. `loadTexture` loads PNGs and
`changeVisualShape` assigns textures plus low specular color. TinyRenderer is
Phong-style diffuse/specular shading, not a full PBR shader. Average nine RGB
captures with nearby light directions to approximate a soft area light, adding
warm illumination and ambient fill. Check every depth buffer matches; keep one
unaltered metric depth map. No geometry or pose changes are allowed within a pair.
These textures are project-generated, not downloaded. Apply before inference;
keeping them presentation-only would not test detection robustness.

Use six predeclared cases spanning all support heights, including P14. Compare
saved flat scores and same-runtime flat reruns against the styled captures.
The five correct/correct pairs change confidence by+0.03435,+0.02684,-0.02325,
-0.02300,+0.00456 (mean+0.00390). P14 remains rejected: its confidence belongs to
a rejected box, not the cube. This subset shows no detection collapse, not a
universal robustness guarantee or isolated attribution to one visual change.

Run `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv-linux/bin/python -m
control.sim.shape_material_sweep --output control/sim/runs/shape-material-new`
as one command with a new output directory. Existing cached models run offline.
[Guide, complete XYZ tables and paired images](docs/shape-material-evaluation.md).
153 tests pass; all18 original cube RGB-D pairs and all6 styled depths match,
442 frozen hashes remain unchanged. No packages were installed. Next develop
geometry-aware center estimation on separate scenes, then validate held-out
shapes, poses and independent texture/lighting variations before updating control.

## Geometry-aware center fitting and honest manipulation evaluation (2026-10-15)

**What and why.** Median depth represents the visible surface, not the object's
volume center. Keep locate_object's detection, SAM mask and aligned metric depth
path intact; refine the resulting target downstream with a known-geometry fit.
`perception/geometry_center.py` uses NumPy for back-projection and SciPy for mask
erosion and robust nonlinear least squares. No dependency installation was needed.

**Geometry.** Erode the SAM mask one pixel, keep finite positive depths, and
back-project pixels using camera intrinsics. Rotate these points into known
object axes using the solved hand-eye rotation. Fit the center of a sphere, box
or upright cylinder by minimizing signed surface distances with soft-L1 loss.
Three deterministic initial offsets reduce sensitivity to initialization. Reject
insufficient points, residual p90 >=4 mm or Jacobian condition >=1000: one
visible flat face cannot constrain all translations. Catalog size and orientation
are priors, not measurements inferred from ground truth. The exact simulator
center and segmentation IDs never enter fitting or controller targets.

**Control.** `control/sim/geometry_pick.py` transforms the fitted camera center
through solved hand-eye calibration. A separately logged +10 mm world-Z TCP
offset sets jaw engagement. Existing bounded IK and motor/contact dynamics
execute approach, descend, close, lift/hold, transfer, lower, release and retreat.
Object attachment constraints and motion teleports are not used. Score sustained
lift separately from destination placement; use size-correct resting heights.
Each placement requires all 240 settle samples to pass XY, height, speed and
contact limits, so a transient success does not count.

**Reproduce.** Run from the project root with new output directories:

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv-linux/bin/python -m control.sim.geometry_pick --development --output control/sim/runs/geometry-development-new
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv-linux/bin/python -m control.sim.geometry_pick --output control/sim/runs/geometry-heldout-28-new
OMP_NUM_THREADS=4 SPATIALSENSE_SUNRGBD_ROOT="$PWD/data/SUNRGBD" .venv-linux/bin/python -m pytest -q
```

The default held-out run uses 28 cases (seven per shape), seed 2026101502, random
continuous XY and colors; development uses eight cases and seed 2026101501.
The held-out command checks source hashes against the original
`geometry-development-01/manifest.json`; a new development output alone does not
replace that frozen reference. For a changed policy, deliberately establish a
new development reference and fresh held-out seed. Never tune on these 28 cases.
The test data-root override resolves the old WSL absolute path at runtime without
rewriting the frozen manifest.

**Read results.** [Complete guide](docs/geometry-aware-heldout.md) links the gallery,
per-trial outcomes and signed XYZ errors. Lift 23/28; placement 16/28. Full-loop
failures: perception 0, calibration/reach 4, mechanics 8. Sphere/cylinder place
7/7 each; small cube 2/7, large cube 0/7. Center accuracy improved in all 28
paired observations, but that does not establish improved motion success without
a matched controller baseline. Separate exact-final-transform diagnostics from
calibrated errors; vector differences, not subtraction of distances, quantify
the final transform's effect. This diagnostic retains the fitted center's use
of solved rotation and is not an isolated target-definition measurement.

162 tests passed, all executed holds/settles were rescored, policy hashes and
seeded positions verified, and 442 frozen files preserved. Next diagnose
object-to-jaw slip and release displacement on separate development cases,
particularly the 50 mm cube, then independently validate the frozen improvements.

## Live random pick-and-place video dashboard (2026-10-15)

**What and why.** `control/sim/random_demo.py` turns the mixed-object controller
into an observable live demo. New invocations draw a fresh seed, shape, color,
pickup XY and independent drop XY. Default runs exclude the previous geometric
shape using a small latest-demo state file; explicit seeds ignore that history
for reproducibility. The object catalog and pickup bounds come from the 28-case
evaluation, but independent drop goals make these new demonstrations, not a
replay or extra benchmark trials. Failed attempts are retained without retries.

**Technologies and logic.** PyBullet advances physical joint motors at 240 Hz.
The existing aligned-depth `locate_object` call runs real Grounding DINO and SAM
once at acquisition, followed by the known-primitive SciPy center fit and solved
hand-eye transform. `VideoArm` subclasses the existing controller to observe its
20 Hz motion samples and 240 Hz hold/settle samples. It renders only the requested
5/10/20 FPS without changing physics steps or discarding scoring samples.
Initial RGB uses nine-light materials; animated RGB/depth uses one warm light
for performance. Exact body position is scoring evidence, not a control input.

Pillow composes a 1280×1100 dashboard: current fixed camera, current arm overview,
current optical-Z depth grid and frozen real acquisition mask/box enlarged around
the object. OpenCV supplies a Turbo depth colormap; cell-center readings remain
in meters even when the 0.60–1.80 m color scale saturates. Pink pickup and cyan
drop markers are projected image overlays, so they cannot contaminate DINO/SAM
or change collisions. The mask panel explicitly says it is frozen: there is no
continuous segmentation/tracking claim.

Tkinter runs on the main thread; a worker handles models, physics and encoding.
A bounded queue passes frames/status messages so the window stays responsive
during inference. The worker waits for expensive model calls to finish when
stopped, then closes FFmpeg and saves a partial MP4. FFmpeg receives raw RGB
frames over stdin and encodes H.264/YUV420p with a fast-start MP4 header. It saves
all frames even when the live UI drops stale preview frames. The installed
OpenCV has no GUI backend, which is why display uses Tkinter. No packages were
installed; missing dependencies should be installed by the user.

**Run in VS Code.** From the project root:

```bash
.venv-linux/bin/python -m control.sim.random_demo
.venv-linux/bin/python -m control.sim.random_demo --episodes 3
.venv-linux/bin/python -m control.sim.random_demo --headless --seed 1 --output control/sim/runs/my-new-demo
```

Alternatively choose **SO-101: Random pick-and-place video** in Run and Debug
and press F5. Esc/Stop closes after saving; otherwise the outcome stays visible.
The terminal prints the seed and unique run directory. Open its `index.html`
in a browser, or play `E01/demo.mp4` directly. Each episode logs actual RGB-D,
mask when available, fit, calibrated target, random destination, IK plans, physical
trajectory and outcome. Run-level source/calibration/reference hashes make the
recording auditable. Existing output directories are refused.

[Complete demo guide](docs/random-pick-place-demo.md). Validation includes the
full166-test suite, randomization/overlay/sampling tests and headless end-to-end
video checks. Desktop display requires a graphical session; headless mode works
without opening a window. The prior28 trials remain unchanged. Next use these
visuals to diagnose cube grip/slip/release on separate development scenes, then
freeze and validate any controller improvements on independent held-out scenes.

Random-demo recording verification (2026-10-15): seed1 sphere completes lift and
placement (25.7s video,1.15cm max settled XY error); seed0 large cube retains its
failed lift hold (14.4s video). Both H.264 MP4s decode fully, source hashes match,
and physical scores independently rescore. Evidence: random-demo-validation-01
and -02 under control/sim/runs/; these are functional checks, not a new benchmark.
Desktop playback is provided; agent verification ran headlessly. No installs;
166 tests pass and442 frozen files remain unchanged.

## Improve cube grip and release through collision fidelity (2026-10-15)

**Start with a stage diagnosis.** A correct visual center does not guarantee a
physical grip. Compare object motion in the TCP's rotating frame between closure,
lift/hold and transfer; compare world XY motion between lowering, opening and
retreat. `DiagnosticArm` records FK rotation, local object offset and contact
points/normals alongside the original motor samples. These object-state readings
are diagnostic/scoring only. The control targets never use the true object pose.

**What the diagnosis found.** Original development cubes slipped during transfer
or were moved sideways by opening/retreat. More critically, fixed-jaw collision
points lay9–12mm from the actual STL surface. A detailed rendered mesh and its
physics shape are different: Bullet imports an ordinary STL as a convex hull,
which can bridge an indentation. `contact_audit.py` transforms contacts through
FK into each original mesh frame and computes point-to-triangle distance using
plane projection plus closest edge/vertex checks. Unit tests cover those cases
and rigid-transform invariance. See the official engine sources and numeric
audit in [the grip improvement guide](docs/cube-grip-improvement.md).

**Correct the model before increasing forces.** `scripts/build_gripper_collision.py`
reads binary STL triangles with NumPy, writes OBJ and runs PyBullet's built-in
V-HACD. It produces11 fixed-jaw and8 moving-jaw convex pieces at500000 resolution
and0.001 concavity. A derived URDF replaces only those two collision meshes.
Original visual meshes, inertia, joints, limits and mounting stay unchanged;
relative paths keep the derived asset portable. Source/output hashes and the
original license are stored beside the assets. `GripperScene` opts into this
model while original `TabletopScene` remains the preserved baseline. The same
probe's fixed-jaw distance falls toabout1.63mm, still an approximation with
collision margins. We did not add pads or increase friction, force or object mass.

**Control changes.** `grasp_control.execute()` is shared by the evaluator and
random video demo. For cubes, open to1.30rad after acquisition, place the grasp
TCP5mm below the fitted center, then close and lift. The drop TCP X offset is
31mm minus half the known cube size; this nominal held-object/TCP model is chosen
from development traces. It is logged separately from perception, which remains
unchanged. Release TCP Z uses known table height plus half the cube size plus4mm.
This explicit support-plane prior avoids using uncertain fitted Z to push the
gripped cube into the table. Smoothly ramp the jaw encoder target open over1.5s,
hold0.5s, move4mm away from the fixed jaw, then retreat upward. That clearance
prevents the fixed jaw from dragging an already released cube. Other geometries
retain their prior control sequence but share the corrected collision model.

**Test without leakage.** Retain every candidate probe and use only development
scenes to choose the policy. Eight development scenes pass8/8 after the change,
versus4/8 previously. Freeze source, asset and calibration hashes. Then draw28
fresh scenes with seed2026101504, seven each of the four catalog geometries. Run
actual DINO/SAM once per legacy scene. Reuse its real result/mask/fit in the
revised branch only after bitwise equality of the new scene's RGB and metric
depth; reject cache reuse if either differs. Both branches share query, camera,
hand-eye calibration, predicted center and destination XY. No held-out retries,
reach filtering or tuning is allowed.

```bash
# Live demo / unchanged VS Code F5 entry:
.venv-linux/bin/python -m control.sim.random_demo

# Inspect the previously failed large-cube scenario under the revised policy:
.venv-linux/bin/python -m control.sim.random_demo --seed 0

# Reproduce development and the paired test into new folders:
.venv-linux/bin/python -m control.sim.grip_evaluate --development --output control/sim/runs/grip-dev-new
.venv-linux/bin/python -m control.sim.grip_evaluate --output control/sim/runs/grip-heldout-new
.venv-linux/bin/python -m control.sim.grip_report --run control/sim/runs/grip-heldout-new

# Independent mesh-contact audit, new files only:
.venv-linux/bin/python -m control.sim.contact_audit --output /tmp/native-contacts-new.json
.venv-linux/bin/python -m control.sim.contact_audit --compound --output /tmp/compound-contacts-new.json
```

Future policy development must use a new frozen reference (`--frozen-development`)
and fresh held-out seed (`--seed`), rather than tuning on these28 outcomes.

**Read the evidence correctly.** Full placements17/28→27/28; sustained lifts
19/28→27/28. Small cubes4/7→7/7; large cubes0/7→6/7. For the five small-cube
positions with placement executed in both branches, mean XY error23.11→2.94mm.
New large-cube mean2.85mm over six executed placements has no legacy paired
error mean, because none executed placement. Do not assign zero error to failed
trials or hide them from the success denominator. Signed X/Y and resting-height Z
errors, contact-phase drift, all results and the remaining G12 IK rejection are
in the report. Its lift residual5.814mm still fails the unchanged5mm gate; the
controller's lower target height improves some reach cases without changing IK.
Sphere mean error is slightly worse despite retaining7/7 success.

171 tests pass; all28 paired RGB-D/masks match, physical scores independently
rescore and442 frozen files remain unchanged. The new seed0 large-cube video
passes placement withinabout0.5mm with identical perception inputs to its old
failed video. No dependencies installed. Next investigate remaining reach paths
on new development scenes and validate rotations, masses, depth noise and
measured hardware table/jaw geometry. This model/controller improvement does
not establish real-robot success.


## 2026-10-15 — Explain and present the complete project from evidence

**What and why.** A changelog lists changes, while a learning guide must explain
what problem each change solves. We reviewed all 39 existing Markdown docs,
README, this learning log and CHANGELOG, then compared their claims with saved
JSON metrics and demonstration artifacts. The new single guide at
`docs/project-learning-and-presentation-guide.md` explains 24 ordered steps for a
beginner: purpose, technology, logic, alternatives, outcomes and presentation
phrasing. Its source coverage table accounts for every original document.

**Read historical records correctly.** A paused phase-one plan is not current
phase-two status. Detection identity, distance accuracy, lift and placement are
different tests. The latest paired result compares 17/28 with 27/28 on the same
new scenes; it must not use an earlier 16/28 or 15/20 as its matched baseline.
Reprojection pixels and 3D centimeters also describe different errors. No real
Aurora calibration, hardware manipulation or production deployment is claimed.

**How to build the presentation without installing packages.** The existing
Python/Pillow environment draws layout proofs. `scripts/presentation_ooxml.py`
uses standard-library XML and ZIP to write editable PresentationML text, shapes,
tables, notes and embedded MP4 movie pictures. `scripts/build_project_presentation.py`
assembles 28 slides, source footers, the actual saved demos, PDF, offline HTML
viewer and portable ZIP. This avoids adding python-pptx/Office dependencies.
The PDF uses raster layout proofs; native PPTX text and diagrams remain editable.

From the project root, reproduce it using the saved reviewed-input inventory:

```bash
.venv-linux/bin/python scripts/build_project_presentation.py --inventory docs/presentations/engineering-review-2026-10-15/source-inventory.json
```

The builder keeps source snapshots unchanged even after living documents are
updated. SHA-256 fingerprints identify exact inputs, not merely filenames.
It checks ZIP integrity, XML parsing, internal relationships, slide/notes counts
and text layout bounds. FFmpeg fully decodes the three bundled movies. Protected
phase-one fingerprints are compared too. These checks validate the presentation
artifacts; they do not rerun or improve the robot's measured performance.

**How to present.** Open the PPTX, start Slide Show, and click video posters.
Read speaker notes for the explanation and provenance. Allow about 20 minutes
for the main story; the optional original-20 clip adds 2½ minutes. If a viewer
does not support embedded movies, use the package's `index.html` and standalone
MP4 files offline. Use PDF for a static handout. There is no Office renderer in
this environment, so check native layout/playback on the presentation computer.
The package is under `docs/presentations/engineering-review-2026-10-15/`.

**Next.** Present the prototype honestly, collect the lead engineer's acceptance
criteria, investigate remaining reach limits on new development scenes, then
measure real Aurora intrinsics/alignment and hardware calibration when available.
No dependencies were installed and frozen datasets/reports were preserved.


## 2026-10-15 — Research positioning: separate a working integration from novelty

**Question.** Is Grounding DINO + SAM + a depth camera itself a new idea? No.
The official Grounded SAM project already joins detector and segmenter and lists
a 3D-box example. CLIPort, VoxPoser, OK-Robot and newer RGB-D grasp systems go
further into language-driven robot manipulation. See the primary-source comparison
in `docs/novelty-and-research-direction.md`.

**Logic learned.** Novelty requires a specific question, a method and a fair
comparison. Choosing different pretrained components or a different robot does
not by itself show a new scientific contribution. The project does have an
engineering contribution: measured depth/calibration/target/contact errors,
matched simulator trials, explicit denominators and preserved failures. The
17/28→27/28 result shows a simulator mechanics improvement; it does not prove
real-camera reliability or a new detection algorithm.

**Testable direction.** Ask when a cheap fixed-camera arm should act, clear its
own occlusion and re-observe, choose a safe alternative or abstain. Use the
observed P14 occlusion, G12 reach and jaw-contact failures to build held-out
stress tests. Compare the current always-act/gated loop with confidence-only and
selective/re-observe policies on identical trials. Report task success together
with wrong actions, abstentions, time, signed position errors and confidence
intervals. Do not call this novel until a concrete method outperforms existing
approaches and a focused literature check supports that narrower claim.

**Technology and boundaries.** The proposed study can begin with existing
PyBullet, DINO/SAM outputs, metric depth, calibration logs and motor controller;
no dependency installation is required to define the experiment. An external
fixed camera can regain visibility after the gripper moves away, but it cannot
magically view a permanently hidden object side. Actual Aurora noise, intrinsics
and hardware behavior must be measured after connection.


## 2026-10-15 — Identify the physical SO-101 follower and read joint positions

**Why.** The simulator's joint state is not evidence that the physical robot is
connected. Leader and follower use similar USB serial adapters and both have
motor IDs 1–6, so a USB manufacturer string or motor ping alone cannot label
which arm is which. We unplugged only the leader, leaving the follower attached,
and inspected Linux's serial list. The remaining controller has serial
`5AE7045188`, current device `/dev/ttyACM0`, and stable `by-id` path
`/dev/serial/by-id/usb-1a86_USB_Single_Serial_5AE7045188-if00`.

**Technology and logic.** Linux udev creates `/dev/ttyACM*` numbers and a
serial-number-based `/dev/serial/by-id/` symlink. The symlink is preferable when
both arms are attached because the numeric tty assignment can change. The
existing LeRobot 0.6.1 package exports `SO101Follower` and
`SO101FollowerConfig` from `lerobot.robots.so_follower`; in this version they
are aliases of the common SO follower class/config. The new
`scripts/test_so101_follower_connection.py` requires an explicit follower port,
connects with `calibrate=False`, reads `Present_Position` for all six motors and
prints raw ticks. If a matching calibration exists, `get_observation()` also
provides arm positions in degrees and the gripper's 0–100 position range.

**Why a read-only subclass.** LeRobot's standard follower `connect()` calls
`configure()`, which disables and re-enables torque and writes motor settings.
Standard `disconnect()` can also disable torque. For this measurement-only task,
the script overrides those hooks while reusing the LeRobot SO-101 follower's
motor definitions, serial handshake and observation methods. It sends no target
positions. With no calibration file, raw ticks remain available and no
interactive calibration is started. This is a connection check, not a control
session or calibration procedure.

**Observed result and blocker.** Host USB inspection confirms the follower port,
and the script compiles and lists that device. Host permission inspection shows
`root:dialout` with group-only access. This login lacks `dialout`, so an attempted
connection stops at its permission precheck before any motor reads. The user
must add their own account to `dialout` and start a new login session. The
script must then be rerun to obtain and record the six actual joint positions.
No Python dependencies were installed and no physical motion was commanded.

Full commands and interpretation: `docs/so101-hardware-connection.md`. Next,
verify six readings on the identified follower, then perform separate real-arm
calibration and camera measurements when ready; simulation calibration does not
carry over to the physical mount.

## Aurora930 Pro SDK research: verify the package before installing

**Purpose.** A camera SDK is the software that opens the physical device and
delivers color pixels, depth pixels and calibration values to Python. For this
project, the depth must be aligned with the color image, expressed as optical-Z
meters, and paired with the intrinsics for the same image grid. These are the
conditions required by `locate_object(..., external_depth_map=...)`.

**Method.** Read the manufacturer manual's entire table of contents and its
Windows and Appendix chapters, then cross-check the product-page claim of
standalone Python support. Inspect the local interpreters and package state.
The manual currently documents DeptrumScope and ROS but supplies no standalone
Python chapter, package name, installation command, or Python example. The
product-page answer promises standalone Python and points back to that manual.
The generic Orbbec `pyorbbecsdk2` documentation is for Orbbec devices; a
similar-looking SDK is not proof of Aurora930 compatibility.

**Result and next action.** Do not guess an import or install an unrelated
camera package. This checkout uses `.venv-linux` and `lerobot/.venv` Python
3.12 virtual environments; no conda executable/environment was found. Obtain
the official Aurora930 Pro standalone SDK archive or URL, inspect its wheel and
examples, install into the selected existing environment, and verify RGB,
depth, scale, alignment and intrinsics on the connected unit. The full source
trail and acceptance contract are in
`docs/aurora-python-sdk-investigation.md`. No SDK installation or camera read
was completed in this research step.

**Follow-up source check (2026-10-16).** On the separate Hiwonder product page,
the SDK is advertised but the only camera guide link goes back to the manual;
there is no visible SDK download tab or archive. The named Deptrum ROS driver
tarball and `deptrum-stream` subdirectory appear inside the ROS setup chapter,
which does not turn them into a Python SDK. Hiwonder's generic download center
has no Aurora entry. Its contact/after-sale pages provide a support form and
email, and advise including an order number for technical requests; no page
states that registration unlocks SDK files. The evidence and links are recorded
in `docs/aurora-python-sdk-investigation.md`. Next obtain the vendor's exact
standalone Python SDK link or supplied archive before installing anything.

## Aurora930 Pro: native library bridge, camera access and measured intrinsics

**Why this changes the approach.** The mentor supplied
`deptrum_stream_aurora900/`. It already contains the Deptrum camera SDK as an
x86-64 `.so` shared library, a compiled C++ bridge, and a Python wrapper. We
do not need ROS or an unrelated pip camera SDK to make an initial photo. A
shared library is machine code loaded at runtime; `ctypes` lets Python call
the small C functions exported by the bridge. The bridge in turn calls the
vendor's C++ `GetCameraParameters` and `GetFrames` methods.

**How it was prepared.** The copied Python wrapper had an old absolute-layout
assumption; it looked for the SDK outside this folder, while the bundled bridge
had an embedded RUNPATH to the mentor's former machine. The wrapper now loads
the supplied SDK by its actual local path before loading the bridge. It keeps
the depth/IR and RGB `fx`, `fy`, `cx`, `cy`, width and height separately. A
failed library load or failed intrinsic read returns an error; it does not
silently switch to synthetic data. The precompiled bridge loads on this host.
The old build script is not usable with this incomplete source bundle because
the required SDK headers are absent, and it may run package/udev installers.

**Real capture command.** After installing the narrow udev rule and reconnecting
the camera, run `.venv-linux/bin/python -m scripts.capture_aurora930 --output
/tmp/aurora930-first-capture` from the project root. The script saves a BGR-to-
RGB corrected `rgb.png`, `depth_m.npy`, `depth_preview.png`, and
`intrinsics.json`. It rejects missing USB access, absent frames, mismatched
intrinsic/frame sizes and all-invalid depth. The exact sudo commands and file
interpretation are in `docs/aurora-native-bridge.md`.

**What the host test proved and what it did not.** The host USB bus sees
`3251:1930 Linux Foundation Aurora 930`; the native libraries load. Its current
node is `root:root` mode `0664`, which denies this user USB writes. The SDK
enumerates zero devices until the user installs the prepared `plugdev` udev
rule with sudo and replugs the camera. Consequently **no real RGB frame or
intrinsics has yet been measured**. Five offline tests cover output format and
refusal to invent a camera frame. The bridge explicitly disables RGB-depth
alignment, so even a successful first capture cannot be passed directly to
`locate_object` as aligned RGB-D. Check the raw depth scale with a ruler and
register depth to RGB first; the bridge currently exposes neither distortion
nor the cross-camera extrinsic needed to prove that alignment.

## First live Aurora930 capture: what the output means

After the user installed the scoped USB rule, the Deptrum native bridge opened
the actual camera. `GetCameraParameters` returned **two** 640×400 intrinsic
sets: RGB `(fx,fy,cx,cy)=(416.175,417.008,335.504,186.152)` and depth/IR
`(422.728,423.538,321.756,201.089)`, in pixels. They are stored in
`calibration/aurora930_device_intrinsics.json`. Separate principal points are
normal for separate optical sensors; using the depth/IR K with the RGB image
would shift reconstructed X/Y. Neither K tells us where the camera sits relative
to the robot; that still needs the physical eye-to-hand calibration.

The first RGB image was very dark (mean pixel value 22/255). We captured twenty
consecutive frames to distinguish warm-up from a persistent fault: exposure
rose after about three frames and stabilized near 127/255, while depth coverage
stayed roughly 10–12%. The capture command now discards ten frames before
saving. Its new `/tmp/aurora930-warm-20261016-01/rgb.png` is clearly visible,
but only 9.1% of its depth pixels are positive. The median of those valid
pixels is 0.27 m under the wrapper's unverified millimeter conversion. About
71% of valid samples fall below 0.30 m, near or inside the manufacturer's
published 0.30–3.00 m operating range. The camera currently looks shallowly
across a cluttered desk at dark foam and reflective objects. Distance, angle,
and surface material are hypotheses for sparse depth, not a proved cause.

**Next experiment.** Re-aim at a clear matte target whose face is measured
about 0.5–0.8 m from the camera, with steady light. Capture a fresh directory,
compare depth coverage and median depth with the ruler value, then test
RGB/depth registration on a sharp object boundary. Do not inject this raw
depth into `locate_object` yet: the bridge explicitly disables alignment, and
distortion plus inter-sensor extrinsics are not exposed. The detailed artifact
paths, command and cautions are in `docs/aurora-native-bridge.md`.

## Keeping Aurora camera captures inside the project

**Why.** `/tmp` is useful for temporary diagnosis but can be cleared when the
machine restarts. Each still capture is only about 1–2 MB, so the current
project SSD can keep the photos, raw depth and intrinsics together. Keeping
each capture in its own folder also prevents a later run from overwriting the
measurements that explain an earlier result.

**How.** `scripts.capture_aurora930` now chooses
`data/camera/aurora930/<UTC timestamp>/` when `--output` is omitted. The path
is derived from the script's project root, so it does not depend on the shell's
working directory. `--output` still accepts an explicit fresh folder, including
`/tmp` for disposable runs. The existing `/data/` Git ignore rule keeps camera
arrays and images out of source control. The script saves RGB, depth, a depth
preview and the camera's intrinsics together in every run; it refuses to
overwrite an existing directory.

**Verification.** The first and warmed `/tmp` captures were copied into
`data/camera/aurora930/imported-20261016-first/` and
`data/camera/aurora930/imported-20261016-warmed/`; all eight copied files have
the same SHA-256 hashes as their originals. A real run without `--output`
created `data/camera/aurora930/20261016T064151862176Z/` with all four files
and 10.7% valid depth. The depth-quality and RGB-alignment limitations remain;
moving the files into the project does not improve the sensor readings.

## Live Aurora930 RGB-D: document units, pair frames, then verify registration

**Purpose and current result.** The physical robot needs a continuously visible
camera during setup, and perception later needs an RGB image and depth at the
same pixels and instant. `scripts.live_aurora930` now displays the actual camera,
SDK-aligned depth, an edge overlay and pixel readouts. `scripts.test_aurora930_rgbd`
performs acquisition and diagnostics in one call. Both save camera data under
`data/camera/aurora930/`. They do not move the robot or feed unverified depth
to localization. The user postponed the ruler and controlled-edge experiment;
the software records those checks as pending rather than treating them as passed.

**Finding the missing SDK information.** A filesystem search found the full
mentor SDK at `/home/nr1000/Downloads/deptrum_driver`, including headers and
the vendor's Aurora900 Series SDK User Guide. Its library SHA-256 matches the
project's existing version 1.1.19 binary. Sections 4.3 and 6.1.3 explicitly
state uint16 depth in millimeters. This confirms the documented scale independently
of array dtype and the appearance of the scene. The new adapter retains the
raw uint16 array and converts with `raw.astype(np.float32) * 0.001`. It checks
the binary/manual hashes at runtime. A physical ruler test remains a separate
check that the particular device/mode behaves consistently with that documentation.

**Why a new native bridge was needed.** The old bridge explicitly disabled
alignment, discarded frame timestamps and could classify any suitable 16-bit
non-RGB frame as depth. Its Python wrapper also clipped values above 3 m. The
new `deptrum_bridge_v2.cpp` uses the matching vendor headers, accepts only
`kDepthFrame`, checks buffer capacity before copying, and exposes RGB/depth
timestamps, frame indices, distortion and sensor-to-sensor calibration. The
original supplied bridge stays available for old captures. The new build script
uses existing g++ with a relative `$ORIGIN` runtime-library path and installs
no packages or system rules. Native/Python structure sizes are tested because
a wrong ctypes layout can corrupt data even when a library appears to load.

**Alignment versus equal image size.** Each optical sensor has its own lens
geometry, so two 640×400 arrays do not necessarily correspond pixel-for-pixel.
`control.camera.aurora930.Aurora930` enables vendor SDK alignment and RGB
undistortion, checks return codes, and uses the returned RGB K for the aligned
grid. One `capture_rgbd()` call uses one native `GetFrames` group and rejects
unequal timestamps or indices. RGB is uint8 in RGB channel order; depth_raw
is uint16 millimeters; depth_m is float32 meters. Missing values stay zero.
The new device calibration snapshot, including distortion and sensor-to-sensor
extrinsic values, is `calibration/aurora930_rgbd_sdk.json`. These values do not
replace the separate camera-to-robot hand-eye calibration.

**How the live display works.** A capture thread reads the camera while Tkinter
handles the window. A one-frame queue keeps the newest pair without building
a stale video backlog. Open with `.venv-linux/bin/python -m scripts.live_aurora930`
or the matching VS Code F5 launch. Click to inspect depth at a pixel, press S
for a snapshot, and Q/Escape to close. The display shows real holes in black;
its depth colors cover 0–1.5 m for display only, while saved values remain raw.
The session saves its final pair and coverage statistics, not every video frame.

**Validation evidence.** A 45-frame real GUI run succeeded and saved
`data/camera/aurora930/20261016T083731805158Z-live/`, with matching sensor
timestamps/indices and mean valid depth 6.67%. Example raw values were 628,
545 and 526, converted to 0.628, 0.545 and 0.526 m. Those points were not
ruler-measured. A separate 20-pair-per-profile test on the then-current desk
scene measured unaligned/default 3.03%, aligned/default 2.40% and aligned with
noise removal disabled 3.09%. Disabling noise removal gained only 0.69 percentage
points without proving accuracy, so the default filter remains. These scene/time
differences cannot be compared as a before/after improvement over earlier 10%
captures. No holes were interpolated to inflate coverage. Fourteen focused
camera tests cover raw preservation, physical-unit check states, sensor pairing,
native ABI, color decoding and finite live-session shutdown.

**What to do when physical testing resumes.** Aim a matte face near the image
center at a measured roughly 0.50 m distance. Run
`.venv-linux/bin/python -m scripts.test_aurora930_rgbd --reference-distance-m 0.50`
using the actual measured distance. The center ROI must have at least 50%
valid depth; the test compares meter and millimeter hypotheses rather than
assuming either. Its coarse 5 cm/10% tolerance catches unit mistakes and is
not an accuracy calibration. Then use a clearly visible object edge at several
positions and distances to review the green RGB/pink depth edge overlay.
Nearest-edge distances are diagnostics only; clutter can make them deceptively
small. Reports retain `physical_alignment_verified=false` and
`ready_for_localization=false` until that physical evidence is obtained.
The full procedure and source trail are in `docs/aurora-live-rgbd.md`.

## Put the camera in its final testing position before tuning depth

The user chose to mount the camera properly before repeating coverage tests.
This makes the test representative: a camera looking shallowly across nearby
desk clutter sees different surfaces and distances than one looking down at
the robot's actual pickup/drop area. Filtering cannot compensate for bad
framing, blocked optics or a target outside a useful distance.

A reasonable starting layout is60cm above the tabletop and35cm horizontally
from the workspace center, pointing at that center. Basic trigonometry gives
about69cm camera-to-center distance and60° downward tilt from horizontal.
The actual unit's RGB intrinsics imply about75×51° field of view. A hypothetical
straight-down view at60cm covers roughly92×58cm, calculated as
width=distance*image_width/fx and height=distance*image_height/fy. A tilted view
has a different table footprint, so use the live viewer to adjust until pickup,
drop and gripper approach all fit with margin. These are starting estimates,
not a claim that this is the optimal or already installed mount.

Use a rigid external mount and secure the USB cable. Finalize the mount first,
then validate depth units/plane behavior, coverage and RGB-depth edges. Only
after that should we solve the real camera-to-robot hand-eye transform.
Intrinsics describe the lens/pixels; moving the mount changes the external
camera-to-robot transform. If the camera moves after hand-eye calibration,
that calibration must be repeated. Exact framing instructions and the live
command remain in `docs/aurora-live-rgbd.md`.

## Mounted camera: separate USB stability from depth coverage

**What happened.** The user mounted the camera at the desired position.
The first two diagnostic starts failed before producing images: the SDK
reported `SetMode: 139280` and `bulk_transfer failed -4`. Linux kernel logs
showed the actual USB device disconnecting and appearing again with a new
device number. Permissions were correct and no other camera process was
running. The user confirmed an extension cable or hub had been added during
mounting. Bypassing that chain with the previously working direct cable let
the unchanged30-frame diagnostic complete. This implicates the added USB
connection chain, although it does not identify power versus signal integrity.

**Why this distinction matters.** A camera that disappears from USB has a
connection/initialization problem; changing depth thresholds cannot fix it.
First establish stable acquisition, then inspect missing-depth coverage and
geometry. Keep the mount fixed while changing the cable path so that the
framing is not unnecessarily changed during diagnosis.

**Mounted result.** The new view shows the tabletop, red cube and gripper area.
Whole-image positive-depth coverage averaged55.15% over30 matched pairs,
with54.83–55.57% across frames. The center81×81 ROI was92.10% valid in the
saved frame. A manually reviewed cube RGB ROI, segmented only by a simple
HSV-red threshold for diagnosis, had91.52% valid depth and0.636m median
SDK-reported depth. This mask is not a Grounding DINO/SAM result and is not
used to score localization. Whole-image coverage includes background and
reflective/cluttered regions, so target/workspace coverage is also useful.

**Evidence and limits.** The failed USB attempts and follow-up are recorded in
`data/camera/aurora930/20261016T090759233757Z-mount-usb-check/`; the successful
RGB, raw/metric depth, alignment overlay, per-frame report and diagnostic
cube mask are in `data/camera/aurora930/20261016T090901252009Z-rgbd-test/`.
The user deferred actual mount-height and ruler-distance measurements again.
We have not assigned the earlier suggested60cm height to the installed mount,
validated the0.636m against a ruler, certified physical RGB-depth alignment,
or solved real hand-eye calibration. Use the direct cable and live viewer for
now; resume those physical checks when the user is ready.

## Measure camera height, target distance and object size separately

**What changed.** The user measured the mounted camera at approximately60cm
above the table. We stored this in
`calibration/aurora930_mount_measurements.json`, explicitly approximate, leaving
the housing-versus-optical-center reference, offsets, angles and camera-to-robot
transform unknown. Earlier capture reports stay as historical snapshots.

**Why height is not object depth.** Height is vertical above the table; a ruler
from the lens to a target measures the angled ray distance. RGB-D localization
back-projects optical-axis Z using intrinsic K. Away from the image center,
ray distance is `Z*sqrt(1+((u-cx)/fx)^2+((v-cy)/fy)^2)`. These distances differ
even for a perfect camera. Knowing height alone cannot certify the cube depth.
Intrinsic K describes pixels/lens geometry; real hand-eye calibration estimates
the camera's position and angle relative to the robot. Manual mount angles are
useful checks but not required inputs to that calibration.

**How we cross-checked the saved view.** Using NumPy and OpenCV in the existing
environment, select the visible low-saturation bright tabletop region, reject
missing depth, and back-project each pixel into3D using the measured RGB K.
RANSAC finds a plane despite clutter; SVD refines it. For a unit normal n and
plane equation `n·p+d=0`, `abs(d)` is the camera-origin-to-plane distance.
The estimate was57.3cm, versus the approximate60cm ruler height. This supports
rough consistency only, not a proven2.7cm sensor bias: measurement reference,
plane identity, SDK scale and registration still need independent verification.
The saved `table_height_consistency.json` records ROI, thresholds, random seed,
fit counts and limitations beside the mounted capture. No new stream was opened.

**Practical next measurements.** Put a matte card near the RGB image center,
measure lens/front-center to its visible face in centimeters, then keep it still
for a matching capture. Use the actual mounted viewing distance rather than
forcing50cm. Measure the cube edge/height, and confirm whether the robot base
sits directly on the table or on a spacer (measure its height if present).
For accuracy tests use the measured face's pixel/ROI and ray-angle correction;
the existing command's broad central ROI is only a coarse unit check. Review
depth discontinuities against RGB edges at multiple positions next, then perform
real hand-eye calibration before physical localization/motion.

## Pick unknown objects without asking the user for dimensions

**Goal clarification.** The user wants to name an object and have the robot
estimate how to grasp it. Measuring a test cube is optional: it gives an
independent reference for accuracy, but should not become a per-object setup
requirement. Camera/robot calibration still needs physical reference geometry,
such as a known-size calibration marker; that is separate from pickup objects.

**What the current code actually does.** `locate_object()` detects, segments
and back-projects aligned RGB-D without requiring cube dimensions. However,
`perception/geometry_center.py` fits a known-size cube/sphere/cylinder with
specified axes. `control/sim/geometry_pick.py` and `random_demo.py` provide
catalog sizes for fitting and box checks. `grasp_control.py` uses size for cube
placement height and held-object offsets. Thus a good known-object simulator
score does not demonstrate general unknown-object manipulation. No algorithm
was changed in this audit and earlier scores remain frozen.

**How to progress.** Back-project masked valid depth to a visible3D point cloud,
remove table/background points, estimate graspable surfaces and opening width,
and generate gripper orientations/approaches with clearance checks. Replace
size-specific box filtering and release rules too. Grasp planning needs a
reachable stable contact pair, not necessarily an exact full object center.
Hidden surfaces make some dimensions ambiguous from one camera; another view
or abstention is preferable to inventing geometry. Test unseen sizes/shapes
without passing their catalog metadata to the policy. This is planned work.

**Physical base reference.** The user confirms the robot sits directly on the
table, so the current spacer height is0m. A future raised platform could be up
to0.01m; that maximum is not today's installed height. Record the actual value
if installed and update table clearance and camera-to-robot calibration, because
even1cm changes robot coordinates relative to the fixed camera/table. The
mount JSON now separates the current measurement from that future possibility.

## Build the physical prompt-to-pick software before commissioning hardware

**Goal,2026-10-22.** The user approved prompt-driven SO-101 picking and placing
into a fixed tray. There is no SmolVLA comparison. A VLA fine-tune is a future
option only if diagnosed manipulation failures justify it. Object dimensions
should not be typed in for each pickup. Small rigid matte objects are the first
scope; no universal household manipulation is claimed.

### Step1 — Audit what is actually installed and connected

The read-only host USB check found no Aurora930 or robot controllers connected.
The user's saved follower calibration exists as `my_follower_arm`. The current
RTX3070 Laptop GPU has8GiB memory. Existing NumPy/SciPy/OpenCV/PyTorch/
Transformers/PyBullet/LeRobot packages are available; their versions differ from
the historical phase-one environment. No installation or downgrade was needed.
`python -m control.robot doctor --profile calibration/so101-hardware.json`
prints dependencies, cached model files, camera bridge and outstanding physical
measurements without opening hardware. The profile leaves unknown transforms,
tool dimensions, tray geometry and clear-view pose null instead of copying
simulator values.

### Step2 — Parse the request and reuse actual perception

`control.robot.prompt` accepts a specific object description or the initial
pick/place grammar. It converts “the red cube” into Grounding DINO's short
lowercase `a red cube.` query, with the fixed tray as destination. Unsupported
multi-action/relational instructions are rejected rather than silently guessed.
The pipeline imports the existing `locate_object()` and supplies aligned metric
depth with `target_mode='grasp-center'`. A new opt-in `return_mask=True` returns
SAM's actual mask and detection candidates; default dataset results retain
their previous schema and target behavior. The mask is reused rather than
running SAM twice. Similar-confidence separate matches cause abstention.

Actual saved-frame inference initially failed because the new CLI used the
empty default home cache. Inspection found the already populated project
`.cache/huggingface`; the CLI now defaults there, respects explicit `HF_HOME`
and stays offline. Real CPU inference on the mounted camera capture then found
the red cube with0.7996 detector confidence,0.9884 SAM quality and90.72% valid
mask depth. The reported median optical Z remains0.636m, not ruler-certified.
No camera-to-base point was invented while hand-eye is missing. Reproduce with
`control.robot inspect --capture CAPTURE_FOLDER --prompt 'the red cube'`.

### Step3 — Estimate a grasp without a shape catalog

`perception/grasp.py` back-projects the aligned masked pixels into3D and uses
the measured camera-to-base transform and horizontal support plane. NumPy
performs the geometry; SciPy labels mask components, erodes uncertain boundaries,
finds nearby depth edges and computes the visible convex hull. Interior points
estimate height; valid boundary points estimate visible width. Using an eroded
mask for width was caught by tests because it shrank small objects by several
millimeters. Depth holes, disconnected/truncated masks, substantial nearer
foreground boundaries and inadequate points cause rejection.

A first27-scene rendered probe exposed a deeper issue: all9 spheres received
openings narrower than their true width. A camera only observes the front
surface of a rounded object. We preserved that failed result and replaced
visible-cloud-only opening with a conservative silhouette cone intersected with
the tabletop-to-observed-top slab. This geometric bound uses no shape label or
known size, but assumes a supported object with an unoccluded silhouette.
It is not a reconstruction of unseen surfaces. A midpoint-height silhouette
slice anchors XY; finger insertion sets TCP Z separately. Sampled yaw candidates
are filtered against the measured gripper opening and pickup workspace.

The matched rerun removed undersized sphere openings. Fresh seed20261023
produced4/9 cube,7/9 sphere and8/9 cylinder proposals. Six scenes rejected for
no opening candidate and two for insufficient points. No accepted opening was
undersized, and a separate per-side clearance audit found no negative jaw
clearance among those19 proposals. Its XYZ offsets are recorded explicitly;
contact-reference Z is intentionally different from the object's center.
These fixtures use oracle masks/exact transforms only to isolate geometry.
They do not establish detector generalization, grasp contact or pickup success.

### Step4 — Keep URDF planning separate from motor control

`control.robot.kinematics` loads the official URDF into an isolated PyBullet
DIRECT client. SciPy least-squares solves candidate tool poses within limits.
Joint signs/zeros convert physical LeRobot degrees to URDF radians explicitly.
The calibrated link-to-TCP transform defines the contact point. Collision checks
cover self-collision, the measured table/tray, visible occupancy voxels and a
conservative supported-object bounding volume. They do not certify unseen
obstacles. Check the entire interpolated path, not only endpoint poses.

`control.robot.follower` wraps LeRobot's SO101Follower but skips connect-time
calibration/configuration and preserves torque on disconnect. Existing hardware
configuration must already work. Plan-only mode cannot send actions; execution
requires explicit `--execute` plus measured verification evidence. Commands
first adjust jaws at the stationary starting arm pose, then advance the arm
along the same synchronized joint-space line checked by the planner. Independently
clamping each joint toward its goal would trace a different path; regression
tests now protect that distinction. Feedback lag, timeouts, stale observations,
operator stop and bounded per-command steps are checked.

An object can prevent the gripper reaching its empty-close angle. A feedback
plateau is a contact candidate, not proof of grasp. After closing, use the
actual measured jaw opening, recheck remaining paths, and preserve that opening
during lift/transfer. Reject an unclear lift before transferring. A hardware
stop procedure and operator supervision remain necessary; preserving torque
on disconnect intentionally avoids an automatic gravity drop.

### Step5 — Gather physical calibration without automatic arm movement

`calibration.capture_handeye` records one stationary RGB-D/marker/joint sample.
Move with the user's tested teleoperation workflow, stop it to release the
serial bus, then capture. The marker dictionary/ID and actual measured printed
edge length must be supplied. Do not use the simulator's marker size. FK's
gripper link, not an assumed contact TCP, is paired with ArUco/solvePnP.
Reject movement>0.3° and PnP reprojection>2px.

`calibration.cli handeye` fits15 poses and reserves the final5 for validation,
using the existing OpenCV solver with inverted gripper-to-base poses. Infer
marker mounting only from fitting poses. Report reprojection in pixels and3D
closure error in millimeters/centimeters separately. Three measured-distance
checks and six controlled corresponding-edge annotations have separate CLI
validators. Numerical thresholds do not make those physical tests completed.

`calibration.cli adopt` attaches passing evidence hashes and measurement
signatures to a new profile revision. Changed tool/mapping/workspace parameters
invalidate affected checks; adding a base spacer invalidates hand-eye and
workspace verification. Manual joint/TCP/gripper/workspace/stop reports must
contain actual measured findings. Evidence logging is not an independent
certification mechanism, and static consistency can share systematic errors.

### Step6 — Verify outcomes and preserve failures

The execution sequence is observe→approach→descend→grasp→lift→verify→transfer→
lower→release→retreat→verify. Three observations spanning1s assess visible lift;
three spanning3s assess inside-tray stability after retreat. Camera evidence
can be ambiguous, so automatic passes remain pending video review. Before
grasping, one checked clear-view/reobservation is allowed; after an uncertain
hold, stop for inspection rather than blindly returning home or retrying.

One worker owns the native camera and records a four-panel MP4 containing live
RGB, metric depth, frozen actual acquisition overlays and stage information.
The mask panel is labeled frozen to avoid presenting stale segmentation as
live tracking. Per-frame timestamps preserve actual timing independently of
the fixed-rate video. Profiles, source/model provenance, RGB/depth/masks,
plans, jaw feedback, commands and failures stay in timestamped `data/robot/`
folders. Existing camera captures remain under `data/camera/aurora930/`.

`control.robot.evaluate` generates72 single-pipeline scenes (24 familiar,
24 reserved positions,24 unseen-object), then scores explicit video reviews.
No automatic perception flag becomes benchmark success. First-attempt and
recovery-assisted counts, failures/abstentions and uncertainty remain separate.

### Verification and what remains

The full suite passed215 tests, including30 new tests for geometry, transformations,
hardware gates, command bounds/paths, blocked jaws, calibration validation,
video recording and review scoring. The first unrestricted dataset test found
the known frozen WSL path `/mnt/c/...`; the correct fix was the runtime
`SPATIALSENSE_SUNRGBD_ROOT="$PWD/data/SUNRGBD"` override, not rewriting the
manifest. All442 frozen hashes still match. Saved evidence and failed/revised
probes are in `data/robot/implementation-20261022/`.

Next reconnect the camera/follower, obtain marker ID/dictionary/edge length,
install/measure the tray and finish depth/alignment plus physical robot/tool
calibration. Then collect hand-eye poses, inspect plans and perform supervised
empty-gripper/pick/place development. The9/10 hardware milestone and72-scene
evaluation are pending. The complete command guide is `docs/prompt-pick-place.md`.

## Connect the actual devices and resolve calibration selection without motor writes

**What happened next.** The user connected the follower and depth camera.
The stable follower5188 port appeared as `/dev/ttyACM0` and returned all six raw
encoder positions. The camera initially did not enumerate: kernel logs showed
USB descriptor errors(-71) before any SDK processing. Reseating the known
working direct cable restored streaming and30 paired frames. This was a USB
connection problem, not a missing Python package or depth-model failure.

**Why an existing calibration file was not enough.** The named home-cache
`my_follower_arm.json` differed from live homing offsets/range limits on all
six motors. LeRobot correctly refused calibrated angle interpretation. A new
read-only `control.robot.calibration_audit` compared register values with files
and raw positions. Inspection found that the newer `None.json` exactly matched
every live calibration field. This is the filename LeRobot can create when no
robot ID is supplied. We did not guess a correction or write an older file to
the motors.

**How it was fixed.** Preserve both home-cache originals, copy the exact live-
matching `None.json` bytes into
`calibration/lerobot/so_follower/so101_follower.json`, then select the stable
`so101_follower` ID and explicit directory in the project hardware profile.
A second read-only audit confirmed `lerobot_is_calibrated=true`, zero field
differences, five arm angles in degrees and gripper1.36%. No torque/configuration
change, recalibration or movement was performed. The copied file's hash and
selection rationale are saved with the audits.

**A second cache issue.** Setting project `HF_HOME` for DINO/SAM also changes
LeRobot's implicit calibration location. Without an explicit motor-calibration
directory, the new wrapper would see an empty project cache even though the
working calibration exists in the home cache. Separate perception weight cache
selection from motor-calibration selection explicitly. Relative calibration
directories now resolve against the project root. A copied calibration change
invalidates joint/FK/hand-eye/workspace evidence signatures. Raw mismatch
diagnostics cannot enable motion or return normalized angles.

**Fresh camera evidence.** Actual DINO/SAM on the new capture found the red
cube at0.8883 confidence, with91.40% valid depth in its mask and0.311m median
optical Z. Whole-image coverage averaged32.91%, while the central81×81 patch
had only0.73%. Those metrics describe different regions: the cube is near the
lower-left in this view. This new wooden-table view differs from October16's
white-table view, so earlier height/coverage is not silently reused. The new
depth reading still needs a measured reference and physical edge checks.

**Reproduce and continue.** Run
`python -m control.robot.calibration_audit --profile calibration/so101-hardware.json --output NEW_REPORT.json`.
Close teleoperation before opening another motor client. The successful camera
capture is `data/camera/aurora930/20261022-connected-baseline-02/`; inference,
calibration selection and before/after audits are under
`data/robot/implementation-20261022/`. The updated full suite passed217 tests
(32 pipeline tests), including the cache-separation and raw-read restrictions.
All442 frozen hashes remain unchanged. Next confirm the final mount, obtain
marker dictionary/ID/measured edge length and finish physical camera/tool/tray
calibration. Matching motor registers does not establish URDF/FK or hand-eye
accuracy, and those gates remain pending.

## Fix VS Code Run Python File importing the live camera

**Problem.** Launching the absolute file path
`python /project/scripts/live_aurora930.py` failed with
`ModuleNotFoundError: No module named 'control'`. Python puts the script's
directory (`scripts/`) on `sys.path`; its sibling `control/` package lives one
level above. This is an import-path problem, not a missing dependency.

**Fix and logic.** Before project imports, direct execution checks
`__package__ in (None, '')` and adds
`Path(__file__).resolve().parents[1]` to `sys.path`. The standard-library
`pathlib`/`sys` modules resolve the real project location rather than relying
on the terminal directory. Module execution retains its normal import behavior.
No global PYTHONPATH, working-directory change or installation is needed.

**Run it.** VS Code Run Python File now works on `scripts/live_aurora930.py`.
Alternatively, from the project root run
`.venv-linux/bin/python -m scripts.live_aurora930`, or use the existing F5
camera launch. Quit with Q/Esc and save snapshots with S.

**Verification.** Subprocess tests remove PYTHONPATH, launch the absolute file
from an unrelated temporary directory, and check module launch from the root.
Both use `--help`, so they verify imports without opening USB or a GUI. The
camera-focused suite checks the existing RGB-D/capture behavior as well. Real
streaming still depends on the connected camera and its USB access; the next
step is to rerun the viewer and continue physical calibration afterward.

## Choose and print a known marker instead of identifying an unknown one

**Why.** The user confirmed the current camera position is final but does not
know a marker dictionary, ID or physical edge length. These are two different
types of information. An ArUco dictionary is a collection of allowed binary
patterns; the ID selects one pattern. We can choose both in software. The
physical black-square size supplies scale for solvePnP and must be measured
after printing; it cannot be inferred reliably from the nominal image size.

**What we made.** `calibration.make_marker` uses existing OpenCV ArUco to
generate DICT_4X4_50, ID7. The nominal black square is60mm with10mm white margin,
giving an80mm card. Pillow writes a254dpi PNG and A4 PDF; at10pixels/mm, the
PDF page is210×297mm and the black square is600pixels. A vector A4 SVG stores
the geometry directly in millimeter units. A100mm ruler-check bar is included.
No new dependencies were installed. The packet is in
`calibration/markers/aruco-4x4-50-id7-60mm/` and metadata deliberately records
`measured_black_square_edge_m: null`.

**How to use it.** Print the PDF at100%/Actual Size with Fit/Shrink disabled.
Measure the outside black-square width and height, excluding the white margin,
and check the100mm bar. Report actual measurements; if the print is distorted,
fix scaling and reprint. Convert measured mm to meters by dividing by1000.
Glue flat to lightweight rigid card and preserve the white quiet zone. Attach
to the gripper housing downstream of wrist roll, fixed relative to the
configured gripper frame, not to a moving jaw or an upstream wrist segment.
Avoid glare and obstruction. This target calibrates the camera/robot relationship;
pickup objects do not require markers or supplied dimensions.

**Verification and next step.** Eight marker/hand-eye tests passed. Tests decode
the actual generated PNG as ID7, inspect its DPI/corners and PDF A4 MediaBox,
and keep measured size null. Rendering the actual PDF with the already-installed
pdftoppm tool also decoded ID7; print layout was visually reviewed. This verifies
digital files, not printer accuracy or real-camera visibility. The final-mount
confirmation was recorded while leaving physical calibration flags false and
preserving the earlier60cm reading as historical, not newly confirmed height.
Next print, mount and measure the marker; then validate visibility/FK and gather
physical hand-eye poses after the remaining robot/tool checks. No robot motion
or hardware capture was performed for this preparation task.

## Use the user's AprilTag TAG36H11 ID3

The user obtained a physical TAG36H11 marker with ID3. This is an AprilTag
family rather than the earlier generated ArUco4x4 pattern. Existing OpenCV's
`cv2.aruco` module supports both; no additional AprilTag SDK is needed. The
OpenCV name is `DICT_APRILTAG_36h11`. `calibration.fiducial` maps the human
name `TAG36H11` to that canonical dictionary and validates the ID range.

The active identity is saved in `calibration/handeye-marker.json`, with the
physical black-square length deliberately null. `capture_handeye` defaults to
that file, accepts explicit overrides, and records canonical dictionary names
in samples so equivalent aliases do not cause false calibration mismatches.
The actual marker length remains a required measurement input. Do not inherit
the generated packet's nominal60mm: it is a different physical target. Measure
horizontal/vertical outer black edges, excluding the white margin, then divide
millimeters by1000 for meters. Do not mix targets in one calibration dataset.

Thirteen fiducial/printed-marker/hand-eye tests passed, including perspective-
warped synthetic AprilTag ID3 detection and solvePnP pose checking, alias/default
selection and explicit legacy ArUco support. This validates software, not the
real tag's visibility or scale. The old printable assets remain as an inactive
alternative. Next get the physical edge measurements, attach rigidly to the
gripper housing after wrist roll and check visibility/FK before collecting poses.
No robot motion, camera capture or dependency installation was performed here.


## Record the measured AprilTag scale (2026-10-22)

The physical TAG36H11 ID3 has equal black-square edges of53mm, or
53 /1000 =0.053 meters. Measure the outside black square, excluding white
margin. This known length gives OpenCV solvePnP physical scale: image corners
and camera intrinsics alone cannot establish absolute distance. A wrong marker
size scales the estimated translation and can corrupt hand-eye calibration.
Pickup objects still need no known dimensions.

The JSON target configuration stores both measured edges and the metric side.
`calibration.fiducial.marker_length_m()` supplies that value to stationary
capture only for the matching family/ID; aliases resolve to the same identity.
An explicit `--marker-length-m` overrides it. A different marker requires its
own measured length, and nonfinite/nonpositive or >=0.3m sizes are rejected.
The resolved length feeds PnP and is saved as `marker_size_m` in each sample.

Run `python -m calibration.capture_handeye --help` for arguments; the complete
command is in `docs/prompt-pick-place.md`. Physical FK validation must pass
before recording samples. Attach the marker rigidly downstream of wrist roll,
keep it visible, and gather varied stationary poses after that validation.
Nineteen fiducial/printable-marker/hand-eye tests passed, including identity
isolation and invalid-scale checks. These are software checks, not a physical
calibration result.


## Check a mounted marker without assuming FK is correct (2026-10-22)

## Mounted marker visibility and first FK check — 2026-10-22

Captured20 synchronized RGB-D pairs in `data/camera/aurora930/20261022-marker-mounted-01/`.
The real TAG36H11 ID3 is fully in frame: edges39.5–42.9px, border clearance159px,
mean PnP reprojection error0.169px. Estimated optical Z0.492m is a PnP result,
not a ruler-confirmed distance. User confirms rigid gripper housing attachment;
rigidity through jaw/wrist motion still needs observation. Saved annotated image,
motor audit and `visibility-fk-report.json` under `data/robot/20261022-marker-mounted-01/`.
Live motor calibration matches the project file with no differing fields.
Read degrees: pan-0.615, lift21.978, elbow95.692, wrist flex-64.352, roll-55.253.
Provisional all-positive/zero-offset mapping is within URDF limits, but predicts
gripper-frame XYZ(0.17083,0.00783,-0.04168)m, inconsistent with the visible
above-table gripper. This flags mapping/frame/reference geometry for investigation;
a single image cannot identify the correct signs or offsets. Keep joint/FK
verification false. No configuration, torque, calibration or motor targets written.
Camera and serial reads were sequential, not a synchronized hand-eye sample.
Next: supervised, small single-joint pose differences using tested teleoperation,
stopping it before each camera/encoder read; then measured reference poses and
held-out FK checks before physical hand-eye collection. No calibration bypass.

OpenCV ArUco detection finds the AprilTag corners; IPPE square PnP plus
LM refinement uses the camera intrinsics and measured0.053m side to estimate
its camera-relative pose. Small reprojection error means the corners fit the
image model; it does not prove physical scale, mounting rigidity or robot FK.
LeRobot reads encoder positions and motor calibration; matching files permit
normalized degrees but do not prove the degree-to-URDF mapping. Bullet DIRECT
computes the predicted link pose without moving hardware. Joint limits passing
also does not prove signs or zero offsets. Comparing predictions against visible
geometry exposed a below-base result; record this rather than declaring success.

For a direction check, record a baseline, use tested teleoperation for one small
clear-of-obstacles joint change, stop teleoperation, then record again. Repeat
for each joint and compare measured link motion/rotation to URDF predictions.
Avoid sharing a serial port or camera between tools. Absolute zeros need known
physical reference geometry or measured poses; unknown camera/base and tag/link
transforms prevent a single-view numeric FK accuracy claim. Validate corrections
on additional poses before updating evidence flags.


## Manual pose check 02 — 2026-10-22

Read-only camera/encoder capture saved to `data/camera/aurora930/20261022-marker-pan-02/`
and `data/robot/20261022-marker-pan-02/`. TAG36H11 ID3 detected again, mean
reprojection error0.138px. Marker black-square top is22px from image edge;
avoid raising the arm further. Compared with the first recorded pose, changes
were pan-25.58°, lift-72.79°, elbow+0.79°, wrist flex+17.85°, roll+53.89°.
Several joints moved, so this pair cannot isolate pan direction. Use this new
upright pose as the next baseline instead of asking the operator to recreate
an old pose. Next change only the leader base swivel slightly, keeping upper
arm/elbow/wrist steady, then stop teleoperation before the next read. Joint/FK
verification stays false. No motor/configuration/torque writes occurred.
Camera and serial reads are sequential, not paired hand-eye samples.

A single-joint check needs the other encoder changes to remain small.
Comparing only the marker image would confuse shoulder lifting with base
rotation. Read all five joints, subtract the previous values, and check which
actually changed before drawing conclusions. A successful detection with low
reprojection error does not validate FK. No software change or new dependency
was required for this check.


## Isolated shoulder-pan check 03 — 2026-10-22

Saved paired RGB-D capture in `data/camera/aurora930/20261022-marker-pan-03/`
and read-only motor audit, overlay and `pose-comparison.json` in
`data/robot/20261022-marker-pan-03/`. Relative to pose02, pan increased48.4396°;
lift, elbow and wrist flex changed0°, wrist roll changed-0.0879°. This is an
isolated pan movement, although substantially larger than requested. Marker ID3
remains detected with0.241px mean reprojection error. Relative PnP rotation
magnitude46.9021° differs from encoder pan change by1.5375°; marker moved63.46px
left and0.55px down. This supports joint isolation and approximate angular scale,
not absolute sign/zero or complete FK. Unknown camera/base and marker/link
transforms, small oblique tag and sequential camera/serial capture limit claims.
Motor calibration still matches; no target/configuration/torque writes. All
physical verification flags remain unchanged. Next: small shoulder-lift-only
movement that lowers the marker away from the top border, with other joints
steady; stop tested teleoperation before readout. Do not command guessed URDF zeros.

Compare marker rotations using R_new @ R_old.T and the magnitude of its
rotation vector, then convert radians to degrees. This magnitude is unchanged
by the unknown fixed camera orientation, unlike comparing camera XYZ directly
with robot-base XYZ. Its sign still needs an oriented reference axis. A low
corner reprojection error is not a bound on angular accuracy, especially for
a small or oblique planar tag. No new software dependency was needed.


## Shoulder check 04: movement not isolated — 2026-10-22

Saved read-only camera and encoder evidence in
`data/camera/aurora930/20261022-marker-lift-04/` and
`data/robot/20261022-marker-lift-04/`. Versus pose03: pan-16.440°,
shoulder lift+0.176°, elbow-9.407°, wrist flex+14.945°, roll+0.088°.
Thus the intended shoulder barely moved; this is not isolated shoulder evidence.
TAG36H11 ID3 still detects (0.042px reprojection error), but its upper black
corners are only3.8–4.7px from the image top; surrounding white margin is clipped.
Low reprojection error does not make this a good calibration view. Shoulder
raw885 is close to saved range_min874; that range is not a certified mechanical
limit. Do not force the joint farther toward it. Identify the lowest horizontal
hinge on the leader, which tilts the entire upper arm, before another small
movement; avoid raising the marker. FK and physical acceptance flags stay false.
No motion/configuration/torque writes. Sequential camera/joint reads are not
synchronized hand-eye samples. User-guided checks continue.

Use encoder deltas to identify the joint actually exercised, rather than
assuming an instruction produced the intended motion. The shoulder lift is
the first horizontal hinge above the base swivel; it moves the whole upper
arm. The elbow is the next hinge along the arm. Stop and clarify the joint
when several angles change, and maintain white margin around the marker.
No code changes or extra dependencies were required for this diagnostic.


## Shoulder retry 05 — 2026-10-22

Read-only evidence saved in `data/camera/aurora930/20261022-marker-lift-05/`
and `data/robot/20261022-marker-lift-05/`. Shoulder lift now changed+32.088°,
but pan also changed-18.549° and elbow+9.934°; wrist flex+0.176° and roll-0.088°.
The intended joint was exercised but movement is not isolated. Marker ID3 is
well inside the image again:140px black-corner border clearance,0.085px mean
PnP reprojection error. Motor calibration matches. Keep pose05 as the next
baseline; request a much smaller shoulder-only movement while steadying the
leader base and elbow. Do not adjust follower manually or force joints.
Current elbow97.011° is near the configured URDF upper bound; no automatic
motion or claim of safe mechanical range follows from these readings. Full
FK and absolute sign/zero mapping remain unverified. No motor targets, torque,
configuration or calibration written. Camera and motor reads sequential.

Separate progress from acceptance: the shoulder reading changed this time
and marker visibility improved, but coupled pan/elbow motion prevents a
single-joint interpretation. Keep the new pose as baseline rather than asking
the operator to reproduce an old pose. Smaller movements and steadying adjacent
leader links help isolate the joint; change no software mapping without evidence.


## Shoulder consistency check 06 — 2026-10-22

Saved read-only RGB-D capture at `data/camera/aurora930/20261022-marker-lift-06/`
and motor/pose reports plus overlay at `data/robot/20261022-marker-lift-06/`.
Relative to pose05: pan+15.2088°, shoulder-16.3516°, elbow+0.2637°,
wrist flex-0.0879°, roll0°. Not isolated, but non-pan/shoulder drift is small.
TAG36H11 ID3 detects with0.248px mean reprojection error and76.49px border
clearance. Using the earlier isolated-pan camera-axis estimate and assuming
unit encoder angular scale, left-remove the pan rotation from the observed
marker relative rotation. The residual magnitude is16.1871°, close to shoulder
magnitude16.3516° (gap0.1646°). This is exploratory consistency, not independent
metrology, a calibrated uncertainty bound, absolute sign/zero validation or full
FK acceptance. Earlier pan-axis uncertainty and small elbow/wrist changes remain.
Motor calibration matches; all verification flags remain unchanged. No motor,
configuration or torque writes. Camera/serial captures are sequential. Next:
small wrist-roll-only observation, then remaining joints and measured reference
poses; no further shoulder retry is required for this preliminary magnitude check.

For a fixed camera, shoulder pan rotates downstream joints about a fixed
camera-space axis. Estimate that axis from the earlier pan-only marker rotation.
For this pair, form R_relative = R_new @ R_old.T, build R_pan from that axis
and the encoder pan delta, then compute R_pan.T @ R_relative. The remaining
rotation magnitude approximates the shoulder motion when other joints barely
move. Matrix order matters. This avoids endless requests for perfect isolation,
but uses assumptions and cannot supply absolute zeros or certify FK. Keep
raw joint deltas, original poses, formula and limitations in the evidence report.


## Isolated wrist-roll check 07 — 2026-10-22

Camera and read-only motor evidence saved in
`data/camera/aurora930/20261022-marker-roll-07/` and
`data/robot/20261022-marker-roll-07/`. Relative to pose06: wrist roll-38.8571°,
shoulder-0.0879°, other arm joints0°. This is isolated wrist roll. The real
TAG36H11 ID3 remains detected:0.0448px mean PnP reprojection error,59.4px
black-corner border clearance. Marker relative rotation magnitude39.9366°
versus encoder magnitude38.8571° gives a1.0795° gap. This supports marker
attachment downstream of wrist roll and approximate angular consistency;
it does not establish rigid-mount stability under every motion, absolute sign,
zero or full FK accuracy. Motor calibration matches; no physical flags promoted.
No motor target/configuration/torque writes. Camera and serial reads sequential,
not a synchronized hand-eye sample. Next observe a small wrist-flex-only move,
then elbow/reference-pose checks and resolve the known provisional FK discrepancy.

When the marker rotates with an isolated wrist-roll change, it supports
that the marker is attached after that joint rather than on the forearm.
Compute R_new @ R_old.T and compare its rotation magnitude to the encoder
delta. Small corner reprojection error is an image-fit statistic, not a metric
calibration guarantee. Preserve both observations and keep verification flags
false until independent reference and held-out pose checks are complete.


## Wrist-flex consistency check 08 — 2026-10-22

Read-only evidence saved in `data/camera/aurora930/20261022-marker-flex-08/`
and `data/robot/20261022-marker-flex-08/`. Versus pose07: wrist flex+37.8901°,
roll-15.2088°, shoulder+0.1758°, pan/elbow0°. Not isolated wrist flex. ID3 remains
fully visible,176.20px black-corner border clearance and0.1615px mean PnP error.
Using the previous isolated-roll pair, estimate the wrist-roll axis in marker
body coordinates; right-remove the current encoder roll change from
R_old.T @ R_new. Residual rotation magnitude37.0422° versus flex37.8901°
gives0.8479° difference in magnitude. Exploratory angular consistency only:
assumes rigid attachment/unit angular scale, ignores small shoulder drift and
propagates planar-pose/axis uncertainty. Does not establish absolute signs,
zeros, translation accuracy or full FK. Motor calibration matches. No motor
commands/configuration/torque writes or verification promotions. Sequential
camera/serial observations are not synchronized hand-eye samples. Next check
elbow gently while preserving clearance, then measured reference/held-out poses
to resolve provisional FK below-base discrepancy before calibration acceptance.

Rotation compensation depends on which joint moved. Pan is upstream and
its axis is fixed in camera coordinates, so earlier compensation removed it
on the left. Wrist roll is the last arm joint; its axis is fixed relative to
a rigid marker. Express the old/new rotation in marker body coordinates,
then remove roll on the right. Mixing these multiplication orders produces
a misleading residual. These checks support angular consistency only and
do not replace independent physical FK reference measurements.


## Elbow observation 09 and transition to reference measurements — 2026-10-22

Read-only evidence saved in `data/camera/aurora930/20261022-marker-elbow-09/`
and `data/robot/20261022-marker-elbow-09/`. From pose08: elbow-54.945°,
shoulder-15.648°, wrist flex+84.923°, pan+0.615°, roll+0.088°. This is a
multi-joint change; elbow angular scale/direction cannot be isolated from it.
TAG36H11 ID3 remains detected, mean reprojection error0.122px and107.6px
black-corner border clearance. Motor calibration matches. No automatic motion,
configuration/torque writes or verification promotions occurred. Captures remain
sequential diagnostic observations, not synchronized hand-eye samples.

Overall preliminary checks: pan and wrist roll isolated; shoulder/wrist flex
only approximately consistent after rotational compensation; elbow not isolated.
Absolute signs/zeros and full metric FK remain unvalidated, including the
original below-base prediction. Stop repeated unguided pose changes and obtain
physical reference geometry: with current pose held, measure tabletop-to-elbow
pivot center and tabletop-to-wrist-bend pivot center vertically, not distances
along arm links. These are initial independent constraints, not enough alone
to certify all mapping parameters; reference frame and held-out poses follow.
Keep camera/base fixed and do not alter mapping merely to fit these observations.

A relative angular test cannot determine absolute joint zeros or validate
Cartesian height. Known joint pivot locations provide physical references
without needing the unknown marker-to-gripper offset. Measure vertically from
the tabletop to the pivot centers with the same pose held and record ruler
uncertainty. Compare with matching URDF joint origins, accounting for base
frame/table offset. Additional configurations and references are required to
resolve ambiguities and validate corrections on poses not used to fit them.


## Isolated elbow retry 10 — 2026-10-22

Read-only capture/audit and pose comparison saved in
`data/camera/aurora930/20261022-marker-elbow-10/` and
`data/robot/20261022-marker-elbow-10/`. Compared with pose09, elbow changed
-28.7473°, pan/wrist flex0°, shoulder/roll each-0.0879°. This is an isolated
elbow observation. TAG36H11 ID3 detects, mean PnP reprojection error0.0411px;
relative marker rotation29.0316° differs from encoder magnitude by0.2844°.
Black-corner border clearance18.09px; outer paper approaches the top edge,
so do not raise farther for measurement. Approximate elbow angular scale is
supported, not absolute sign/zero or full metric FK. Motor calibration matches;
no motor targets/configuration/torque writes. Camera and encoder captures remain
sequential diagnostic observations, not paired hand-eye calibration samples.

Current preliminary summary: isolated pan, wrist roll and elbow; shoulder and
wrist flex approximately consistent after compensation. All five have motion
evidence but none has certified absolute mapping. The original below-base FK
prediction remains unresolved; physical verification flags stay false. Next
hold pose10 and measure vertical tabletop-to-elbow-pivot and tabletop-to-wrist-
bend-pivot heights, with measurement uncertainty. Use corresponding URDF joint
origins and actual base/table reference before fitting corrections; additional
reference/held-out poses will still be required. Do not reuse pose09 measurements
for the newly changed pose10. Living docs and learning guide updated.

A second attempt can produce valid isolated evidence even after a coupled
first attempt: retain both reports and identify the actual comparison pair.
Here compare pose09 to pose10, not pose08 to pose10. Relative orientation
magnitude is invariant to a fixed unknown camera rotation, but neither its
absolute base-frame sign nor joint zero follows from that magnitude. Record
reference measurements while the exact measured pose is held.


## Approximate reference heights received — 2026-10-22

User reports elbow around7cm and wrist-bend around10cm following pose10.
Recorded in `data/robot/20261022-marker-elbow-10/user-reference-heights-pending.json`.
Using actual pose10 encoder readings and the existing provisional mapping,
Bullet predicts elbow_flex joint origin (`lower_arm_link`) at20.975cm and
wrist_flex joint origin (`wrist_link`) at29.503cm above the URDF base plane.
Differences from user numbers are+13.975cm and+19.503cm, respectively, but are
not accepted physical calibration errors: vertical tabletop reference, correct
pivot identity, unchanged pose and physical base/table reference need confirmation.
Asked whether measurements were straight vertical in the same held pose or
along links/another pose. No mapping corrections, verification promotions,
motor commands or new hardware captures made. Next confirm measurement meaning
before fitting; preserve original observations and do not invent uncertainty.

Match physical pivot centers to URDF joint origins, not inertial centers
or an unrelated tool frame. The elbow joint child is lower_arm_link; the wrist
bend child is wrist_link. Heights above tabletop and heights above the URDF
base plane are comparable only after their reference relationship is known.
Large disagreement can arise from wrong measurements, wrong reference or
wrong mapping. Two approximate numbers cannot identify all signs and offsets;
clarify first, then use multiple reference poses and held-out validation.


## User confirms vertical reference and held pose — 2026-10-22

User confirms7cm elbow and10cm wrist-bend were upward from the tabletop with
arm still in pose10. Preserve earlier pending record and save updated
`data/robot/20261022-marker-elbow-10/user-reference-heights-confirmed.json`.
The provisional model predicts20.975cm/29.503cm above its base plane. A common
base-height shift alone cannot explain both: residuals differ by5.528cm.
This discrepancy does not uniquely identify bad signs/zeros; hinge identity,
base/table reference and multiple physical poses still matter. The saved image
shows the upper hinges high above the base, so added a native SVG reference
image with approximate elbow/wrist-bend regions for explicit identity confirmation.
These labels are not measured pivot coordinates or independent metrology.
No new hardware access, mapping changes, calibration flags or motor writes.
Next confirm the physical reference points using the guide before fitting.

The measured relative height wrist-minus-elbow is3cm, while the provisional
model predicts8.528cm. Subtracting the heights removes any single common base
vertical translation. This rules out a base-height-only explanation if pivot
identity and measurements are correct, but cannot distinguish joint signs,
offsets or mistaken reference points. Keep each original report and its
confirmation history instead of overwriting earlier uncertainty.


## Correct measurement identity: 7 cm is shoulder lift — 2026-10-22

User said previous A label was too high, then answered yes to the lowest
horizontal hinge above the base swivel. Interpreted this as shoulder lift:
approximate vertical tabletop heights are shoulder7cm and wrist bend10cm;
true elbow height remains unknown. Preserve previous records as history,
superseded by `data/robot/20261022-marker-elbow-10/user-reference-heights-corrected.json`.
Added `hinge-reference-guide-corrected.svg`; regions are approximate identity
labels, not measured pixels. Provisional URDF heights for this pose:
shoulder11.660cm, elbow20.975cm,
wrist bend29.503cm. Earlier elbow7cm residual and
wrist-minus-elbow analysis must not be reused after this identity correction.
Reported heights still disagree with provisional FK; two approximate references
cannot establish all joint signs/zeros. No mapping changes, hardware access,
motor commands or verification promotions. Next obtain true elbow reference
and confirm/reference-check physical geometry before fitting and held-out checks.

Reference identity is part of a measurement. When it changes, recompute
the matching model quantity and retire conclusions based on the old identity.
Preserve raw observations and record the user clarification; never change
joint offsets merely to make mislabeled points agree. Shoulder lift maps to
the upper_arm_link joint origin, elbow to lower_arm_link, and wrist bend to
wrist_link. Base-plane and tabletop references still need reconciliation.


## Corrected hinge labels confirmed — 2026-10-22

User confirms the corrected guide is correct. Shoulder-lift pivot is the
reported7cm reference; wrist-bend pivot is the reported10cm reference. Both
are approximate vertical tabletop heights in the held pose10. Added explicit
identity confirmation to `data/robot/20261022-marker-elbow-10/user-reference-heights-corrected.json`.
True elbow height is still missing. This confirms measurement identity, not FK
accuracy: existing model disagreement remains unresolved. No hardware access,
motor commands, parameter fitting or verification promotion. Next obtain the
elbow pivot height in the unchanged pose, then reconcile physical/model frames
and use further independent poses before accepting mapping corrections.

Keep identity confirmation separate from metric calibration acceptance.
The operator has confirmed which physical points were measured, but missing
references and model residuals still prevent a validated FK claim.


## Elbow height received; reference discrepancy unresolved — 2026-10-22

User reports elbow around5cm. Updated the corrected reference record under
`data/robot/20261022-marker-elbow-10/`: shoulder7cm, elbow5cm, wrist bend10cm,
all approximate user-reported vertical tabletop heights. Numeric uncertainty
was not supplied. Provisional model base-plane heights are11.660cm,20.975cm,
29.503cm respectively. Raw differences+4.660cm,+15.975cm,+19.503cm are diagnostic,
not accepted calibration residuals while physical point/frame matching is unresolved.
Reported elbow is2cm below shoulder; model places it9.315cm above. A common
vertical base shift cannot fix this relative-height disagreement.

Additional offline check: shoulder-lift joint origin height stays unchanged
when its angle is perturbed0.01rad. Its upstream frame fixes that height, so
changing joint signs/zeros cannot explain the shoulder reference disagreement
by itself. Base collision AABB spans-0.00540 to0.07260m relative to the URDF
base origin; collision geometry is not a measured tabletop transform. Do not
invent a base offset or fit multiple signs/zeros from these three numbers.
Next obtain a side-on reference photo with a vertical ruler and identifiable
hinge centers in the held pose, then match physical references to URDF frames.
No camera/base movement requested. No hardware access, parameter edits, motor
writes or verification promotion; FK and hand-eye acceptance remain pending.

A revolute joint rotates its child around the joint origin; it does not
move that origin relative to its parent. Therefore an origin-height mismatch
at the first horizontal hinge cannot be repaired by changing its own angle
zero. Relative heights also cancel a common base-height translation. These
simple structural checks prevent fitting an apparent correction to mismatched
measurement points. Validate reference identity and scale visually with a
ruler before estimating joint offsets and checking held-out poses.


## Photo deferred; offline sign-only calibration diagnostic — 2026-10-22

User requests skipping the side photo and completing calibration quickly.
Photo is optional; no approval or dependency requirement mandates it. Ran
`data/robot/20261022-mapping-diagnostic/check_recorded_signs.py` using existing
10 diagnostic RGB captures, measured0.053m ID3 and corresponding sequential
encoder audits. No hardware opened and no dependencies installed. Enumerated
32 sign combinations with zero offsets fixed at their existing values. Four
poses05–08 are outside current symmetric elbow limits (recorded97.011–97.275°
vs upper limit about96.828°); record exclusions rather than widening limits.
The six within-limit poses are insufficient final calibration evidence and
have no held-out split. Best finite sign-only result has mean rigid-mount
center scatter19.138cm and orientation scatter40.244°. Existing all-positive
mapping yields an invalid OpenCV rotation and is recorded as a failed candidate.
These are exploratory in-sample closure diagnostics, not accepted physical
accuracy or proof of a specific incorrect joint sign. No sign combination is
adopted; unknown zeros, frame conventions, sequential acquisition/pose noise,
reference identity and mount rigidity remain potential issues. Report saved
as `sign-hypotheses.json`; reproducible script documents assumptions.

We can use the existing live camera instead of a new side photo. Next establish
physical reference geometry/joint conventions, collect properly bracketed
stationary samples with varied rotations and independent held-out poses, then
run the gated physical eye-to-hand acceptance. Existing hardware evaluator
requires15 fitting plus5 held-out samples; current records are diagnostic only.
No physical verification flags changed, no transforms promoted, no motor writes.

Reproduce from the project root with
`PYTHONPATH=. .venv-linux/bin/python data/robot/20261022-mapping-diagnostic/check_recorded_signs.py`.
This uses OpenCV PARK with inverted gripper poses and rigid-mount closure,
not an optimization of zero offsets. Fit closure must not be relabeled
reprojection accuracy or held-out performance. Failed hypotheses and excluded
poses remain in the report. Skipping a photo changes the reference-check method,
not the mathematical requirements for a reliable transform.


## Trace joint degree reference and test offset recovery — 2026-10-22

Local LeRobot `motors_bus.py` DEGREES normalization uses
`(Present_Position - (range_min+range_max)/2) * 360/4095`. It does not return
URDF geometric angles. The motor homing offset already affects device readings;
subtracting it again would double-correct. Saved per-joint midpoint audit as
`normalization-audit.json`: pan1910 ticks, shoulder1461, elbow1836.5,
wrist flex1035, roll2047.5. Tick2048 illustrations are not measured URDF zeros.
The existing profile's all-zero geometric conversion has no validated reference.

Added reproducible offline diagnostic `fit_recorded_offsets.py`, reconstructing
URDF transform chain in float64 and fitting camera/mount transforms plus three
internal offsets across32 sign hypotheses, two initializations each. End-joint
zeros fixed to arbitrary gauge because free camera/mount transforms absorb them.
A20-random-pose comparison against Bullet gives max matrix discrepancy1.48e-7;
`analytic-fk-check.json` records the software check. Fit used first8 sequential
diagnostic observations; last2 elbow observations were set aside before fitting.
Lowest training-cost candidate: train center mean4.899cm, orientation38.042°;
held-out diagnostic center mean34.131cm, max44.431cm. Rejected. No candidate
mapping adopted. Exploratory solver is unconstrained by URDF limits and is not
a production calibration tool. Limited multistart failure does not prove that
no valid mapping exists. Saved all candidates in `offset-hypotheses.json`.

Compensated camera-axis checks show shoulder/elbow axes within1.60° and
wrist-flex/elbow within4.81° up to sign, roughly compatible with parallel-axis
geometry but not independent calibration. Dataset sequence/stationarity, planar
pose ambiguity/noise, physical reference/mount correspondence and joint offsets
still need reliable reference evidence. No hardware access or motor writes,
profile changes, physical flag promotions, installations or model downloads.

Next use the existing camera and tested teleoperation to obtain a reference
pose: upper arm upright, forearm approximately horizontal forward, gripper
approximately level, marker facing camera. This is a visual reference observation,
not automatic torque-off/motor homing and not assumed to equal URDF q=0.
Stop teleoperation before read-only bracketed capture. Establish reference
angles/conventions and validate on additional poses before accepting offsets,
then collect the required15+5 stationary hand-eye samples. No side photo required.

A range-normalized zero, a servo homing reference, a URDF zero and a tool
contact point are different references. Audit the actual conversion code first.
Do not replace radians with normalized percentages or add motor homing offsets
to readings already corrected by firmware. Unknown first/last joint offsets
can be absorbed into unknown camera/base and marker/gripper rotations; fixing
them is a gauge choice, not evidence of their true values. Fitting internal
offsets also needs varied independent motion and validation. Never deploy the
best training fit when held-out observations disagree.

Reproduce with `PYTHONPATH=. .venv-linux/bin/python
data/robot/20261022-mapping-diagnostic/fit_recorded_offsets.py` as one shell
command. It reads saved data only and cannot update the live profile.


## New setup reference captured — 2026-10-23

User prepared the requested L-like pose. Camera shows upper arm approximately
upright, forearm approximately level; this is not exact URDF q=0. Read-only
capture and calibration audit saved at `data/camera/aurora930/20261023-reference-11/`
and `data/robot/20261023-reference-11/`. Motor calibration matches. Reported
joint degrees: pan3.868, lift51.341, elbow3.824, wrist flex19.077, roll-55.516.
ID3 detected (initial mean reprojection0.401px), black square fully visible
but outer printed sheet approaches top/left of image. Do not infer exact joint
zeros or independent height accuracy from this approximate reference image.

Static background changed; user confirms camera or base moved since yesterday.
Start fresh session `fixed-camera-20261023-01`; never pool old camera-relative
poses with new ones under a single fixed transform. Saved previous mount
confirmation and explicitly marked it stale in the hardware profile. Physical
verification flags and mapping parameters remain unchanged/false.

Added `calibration.record_joint_reference`, a read-only diagnostic collector
that requires a session label, rejects existing outputs, brackets RGB-D capture
with joint/gripper reads, rejects moving/missing/poor-fit observations and
saves raw reference data without FK or calibration acceptance. This does not
bypass the gated `capture_handeye` path: outputs explicitly unverified and not
accepted hand-eye samples. Actual reference saved at
`data/robot/20261023-reference-11/bracketed/joint_reference.json`:
endpoint joint change0.000°, PnP error0.384px.
No motor target, torque, calibration or configuration writes. CLI help and
real acquisition passed;19 existing fiducial/printable-marker/hand-eye tests
passed. No new dependency installed.

Next keep camera/base/marker mounting fixed, collect fresh bracketed reference
variations starting with a small elbow-only change while shoulder and wrist
stay steady. Fit/validate conversions from this consistent setup; no exact
zero assigned yet. Separate later15 fitting/5 held-out stationary eye-to-hand
samples still required after mapping is validated.

Use the diagnostic collector after stopping teleoperation:

```bash
.venv-linux/bin/python -m calibration.record_joint_reference \
  --profile calibration/so101-hardware.json \
  --session fixed-camera-20261023-01 \
  --output data/robot/20261023-reference-12
```

Change output for every observation; change session after camera, base or
marker mounting changes. Bracketing checks joint endpoint stability but is
not continuous motion tracking. A new camera/base relationship invalidates
the old fixed transform even when camera intrinsics remain identical. An
L-like pose supplies approximate geometry evidence, not exact geometric zeros.


## Fresh elbow reference 12 rejected for pose inconsistency — 2026-10-23

Captured encoder-bracketed reference12 in `data/robot/20261023-reference-12/`
under session fixed-camera-20261023-01. Joint endpoint change0°, marker PnP
error0.375px. Compared with reference11 bracketed: elbow+40°, shoulder+5.187°,
pan-4.308°, wrists0°. Marker relative rotation71.745° exceeds the sum of all
absolute encoder changes49.495° by22.250°. Under fixed camera, rigid marker
and unit angular scale, serial-joint rotation magnitude cannot exceed that sum,
regardless of zero offsets/signs. Reject this pair for fitting; do not force
zero offsets to explain it. Steeply viewed planar marker, mounting flex and
image/joint correspondence remain possible causes, not established diagnoses.

Initial visual suspicion of significant camera movement was not supported by
background matching: SIFT ratio0.7 plus2px homography RANSAC yields83/86 inliers,
median displacement1.632px. Saved `background-motion.json` and match image.
This small shift does not establish a perfectly fixed camera but does not
explain the large orientation discrepancy. Preserve this correction to the
initial suspicion; do not blame user camera movement on this evidence.

No mapping changes or verification promotions, no motor/configuration/torque
writes. Next ensure tag card is stiff and rigidly attached, avoid near-edge-on
views, and take a much smaller elbow change from a face-visible reference.
Need consistent marker/joint observations before fitting joint references.

A useful calibration sanity bound is rotation distance <= sum of absolute
joint angle changes for a serial arm with a rigid marker and fixed camera.
Violating it cannot be repaired by choosing different joint zeros. Endpoint
stationarity and low planar corner reprojection error are insufficient: a
poorly constrained pose estimate can still be wrong in3D. Test scene-motion
suspicions with background features and preserve the result even when it
contradicts an initial visual impression.


## Teleoperation no-status-packet investigation — 2026-10-23

User reports teleoperation stopped responding after~83s at59Hz. Position
sync_read failed after3 attempts; cleanup torque-disable write to motor1 failed
after6 attempts. This is a follower communication fault, not evidence of CPU
saturation or a resolved calibration error. User says it stopped moving/responding.
Stable serial IDs5188(follower)/5021(leader) still present; no port owners at
inspection, no USB reset in kernel incident interval. Cause remains unconfirmed.
Later read-only motor audit recovered communication.

User explicitly recalibrated both arms during the reported run. New follower
home-cache file exactly matches live registers; old project copy did not.
Backed up old project calibration under `data/robot/20261023-teleop-fault-01/`,
synchronized new follower bytes to the existing project ID file, copied new
leader file to explicit project leader directory. No writes to motors or home
cache. Profile records calibration change; prior normalized-angle references
cannot be used unchanged. Physical flags remain false; redo joint-reference
work only after stable teleoperation. Leader file copy is not live leader audit.

Added read-only `scripts.test_so101_bus` with bounded duration/rate, no overwrite,
position polling, raw voltage/temperature/torque reads, persistent-fault stop
and JSON report. Actual90s test at requested60Hz: 5358 successful reads,
0 persistent failures, mean1.207ms, max8.339ms.
All torque-enable registers read0 at test start (not proof of successful cleanup
at the original failure). Stationary test cannot establish under-load reliability.
No automatic teleoperation/motion or electrical root-cause claim.32 robot tests
passed; diagnostics CLI help checked. No dependency installed.

Added `docs/so101-teleoperation-recovery.md` with exact project-environment command,
stable by-id ports, explicit calibration paths,30Hz and0.5-unit per-action limit.
That limit is not a certified velocity controller or a cure for missing packets.
Default torque-disable-on-disconnect remains unchanged. Next operator inspects
power/USB/servo connectors with appropriate power-off handling, then tries
short gentle teleoperation; note joints/load at recurrence. Keep automatic
motion disabled and restart physical references under the new motor calibration.

Distinguish USB enumeration from motor-bus health: a serial adapter can stay
connected while its downstream motors stop answering. A second exception in
cleanup can result from the same loss of communication, not a second root
cause. Explicit calibration directories avoid selecting different files when
HF_HOME or Python environments differ. Calibration ID selects a file; it is
not the physical motor ID. Preserve old bytes before synchronizing, verify
new bytes against live registers, and never write cached calibration to
motors just to silence a mismatch prompt.


## Repeated mismatch resolved: nested working-directory calibration files — 2026-10-23

Read-only audits found BOTH project files mismatched current registers. Newest
user calibrations were under `lerobot/calibration/lerobot/so_follower/` and
`lerobot/calibration/lerobot/so_leader/` (11:35/11:33), while project/home copies
were older. `$PWD` in the prior retry command selected nested paths when run
inside LeRobot. Both nested files exactly matched their respective live
registers. Backed up prior project copies under `data/robot/20261023-mismatch-02/`
and synchronized bytes. Nested/home originals untouched; no motor calibration
or torque writes. Recorded source hashes and profile calibration-change metadata.
Earlier normalized-angle reference data remain stale.

Added `scripts.teleoperate_so101`: paths anchored to source-file project root,
stable USB IDs, explicit file IDs, default read-only checks of BOTH arms.
`--run` explicitly executes normal LeRobot teleoperation only after both checks
pass; default30Hz/0.5-unit per-action limit. It does not silently recalibrate.
Preflight leader subclass skips configure and preserves torque on disconnect;
follower uses existing read-only audit. Actual hardware preflight passed:
follower_matches=true, leader_matches=true, no differences. No teleoperation
automatically started.36 tests passed, including cwd-independent paths/direct
file help and motion refusal when either calibration mismatches. CLI success
and post-sync verification recorded in fault folder.

Updated recovery guide with the robust launcher. Root cause of repeated file
mismatch resolved; intermittent no-status-packet motor-bus failure remains
unconfirmed and needs gentle operator-run motion/power/cable checks. Joint/FK
and hand-eye physical acceptance remain false. Next use launcher, stop if any
new mismatch or communication failure, then restart reference observations under
the stable current motor calibration.

A path can be absolute yet depend on the wrong directory: expanding
`$PWD/calibration` uses the current terminal directory. Anchor configuration
to `Path(__file__).resolve().parents[1]` for this project launcher, and pass
absolute paths to child programs. `os.execv` uses an argument list rather than
shell interpolation. Unit tests change cwd and verify identical paths; mismatch
tests mock hardware and verify no motion launch. Source identity, live register
comparison and file provenance matter more than choosing a familiar file name.
