# SpatialSense speaker notes

Approximately 20 minutes; optional archival clip adds 2½ minutes.


## 01. SpatialSense: from language to pick-and-place

Opening: We built an evidence-driven simulation prototype for language-directed object localization and manipulation. This review takes about 20 minutes, with optional archival playback. Latest paired simulated placement is 27/28, not a hardware or production acceptance result. Use the learning guide for the full beginner explanation.

Sources: docs/phase-02.md · docs/cube-grip-improvement.md · saved simulator artifacts


## 02. What exists today—and what still needs validation

Phase one pipeline building is paused. Phase two implements the simulator and evaluation. Production means real sensor integration, measured calibration, robust planning and hardware validation; these are future steps. The camera is external and fixed, with no camera connected now.

Sources: README.md · docs/phase-01-goal.md · docs/phase-02.md


## 03. The complete loop has six accountable stages

The object query enters existing Grounding DINO detection. SAM refines its region. Aligned depth back-projects visible pixels. Geometry-aware fitting estimates volume center using known shape and size. Hand-eye maps camera coordinates into the robot base. IK and actual motor/contact simulation execute motion, then all hold samples determine success. No object teleporting or attachment constraints are used.

Sources: perception/localize.py · calibration/solve_handeye.py · control/sim/grasp_control.py


## 04. Progress followed the failures, not just the demos

The changelog dates are used for chronology. Older reports remain historical snapshots. Improvements were added only after a concrete failure was measured: scale, coordinate frame, semantics, occlusion, visible-surface bias, collision fidelity and release mechanics.

Sources: CHANGELOG.md · docs/checkpoint.md · source-inventory.json


## 05. Why use pretrained perception first?

Grounding DINO is a language-conditioned detector, SAM segments a prompted region, and Depth Anything V2 estimates depth from one RGB image. They provide a modular baseline without collecting robot training demonstrations. Monocular metric depth was tested rather than assumed accurate. SmolVLA training and a full learned action pipeline have not been completed.

Sources: docs/checkpoint-01-perception.md · learn.md · docs/phase-01-goal.md


## 06. The first benchmark exposed a metric-depth problem

SUN RGB-D metadata was decoded and reviewed before freezing targets. Forty distinct targets covered four sensors. Raw valid predictions were 37/40, but missing detections remain in the success-rate denominator. A depth prediction can look plausible while being wrong by tens of centimeters.

Sources: docs/checkpoint-02-dataset.md · docs/benchmark-report.md · data/evaluation/summary.json


## 07. Scale correction helped, but did not solve perception

Eight calibration targets fitted per-sensor depth scaling and 32 remained held out. The correction changes front-distance reporting, not XYZ. A separate REAL275 expansion raised the frozen population to 58; near-range work expanded it to 68. Those are different experiments, not a directly comparable progression of success rates. Near/far ground-truth bucketing was an oracle diagnostic, not a deployable gate.

Sources: docs/benchmark-comparison-corrected.md · docs/checkpoint-05-real275.md · docs/checkpoint-06-near-range.md


## 08. A reproducible robot scene became the test bench

The official RobotStudio SO-101 URDF and 13 STL meshes are vendored at a pinned commit with license. PyBullet provides physics, joint state and rendered RGB/depth. The table, object sizes and camera are explicit. Fixed RGB-D camera and navigable spectator views are separate, so moving the viewer does not invalidate calibration.

Sources: scripts/vendor_so101.py · control/sim/scene.py · docs/simulation-viewer.md


## 09. Why did the pink dot land below the table?

The rendered ray/depth path agreed to roughly 1.5 mm and the mask IoU was 99.48%, while monocular mask depth was 1.627 m versus simulator visible depth 1.062 m. A mostly correct mask therefore back-projected along the wrong distance. The pink marker was collisionless and static, so it did not fall. Bypassing solved calibration displaced the wrong point by only 3.72 mm, isolating the dominant depth bug.

Sources: docs/depth-accuracy-plan.md · docs/rgbd-comparison.md


## 10. Hand-eye calibration aligns camera and robot frames

An ArUco marker is attached to the gripper tip. Twelve scattered poses include rotational variety. Marker poses come from cv2.aruco and solvePnP; true robot poses stand in for forward kinematics. Eye-to-hand calibrateHandEye uses inverted gripper-to-base poses and the PARK method. Report 3D corner residual in cm separately from image reprojection in pixels.

Sources: docs/handeye-calibration.md · control/sim/runs/handeye-02/result.json


## 11. One generic RGB-D injection point; three different targets

locate_object accepts external_depth_map in aligned optical-Z meters, bypassing Depth Anything V2 while keeping detection, masks and back-projection. This same point will accept Aurora depth after real alignment. Default front-surface remains for benchmark compatibility. Grasp-center uses mask centroid and median depth; it is a visible-surface estimate, not automatically the volume center.

Sources: docs/external-depth.md · docs/grasp-center.md · perception/localize.py


## 12. The 18-scene sweep revealed confident wrong boxes

Eighteen fixed positions comprise six XY positions at three heights. The initial vague query often selected a table or pedestal with high confidence. Query changed to a red cube. Box and text thresholds remained .35/.25. Reject boxes above 10% of image or six times expected projected area for known size/depth. The gate precedes final XYZ, unlike the later reachability gate.

Sources: docs/rgbd-sweep.md · docs/detection-query-audit.md · docs/box-sanity.md · docs/rgbd-paired-comparison.md


## 13. Occlusion tolerance is a measured bracket

P14 is fully in frame but obscured by the gripper, unlike its same-XY lower-height relatives P02 and P08. The strongest cube candidate was .162237, while table/pedestal candidates were .488/.469. A four-pose occlusion sweep isolates visibility. Passing at 55.16% and failing at 71.39% brackets this scene, not a universal detector threshold.

Sources: docs/p14-candidates.md · docs/p14-occlusion-sweep.md


## 14. A lift is not a successful placement

The first 20 randomized red cubes used one attempt per position and no pre-filter for reach. Sustained lift requires 5 cm elevation throughout 240 hold samples, bilateral contact and bounded object/TCP distance. Full placement additionally requires all hold samples within 25 mm XY, 3 mm height, .01 m/s speed, with table contact and no robot contact.

Sources: docs/pick-lift-results.md · docs/placement-random20.md


## 15. Demo: all 20 original outcomes, including failures

Click the embedded video in PowerPoint slideshow. This is the archived original 20-trial experiment at four times recorded-state playback, not a live solver run. Pair its outcomes with the 15/20 placement table on the previous slide. Reach failures and release misses are intentionally retained. Offline HTML and standalone MP4 provide playback fallback.

Sources: control/sim/runs/placement-random20-01/video/all-20-placements.mp4 · chapters.json


## 16. Identity selection and visual realism were tested separately

Twenty scenes contain 2–4 objects and exactly one red cube. Correct identity was selected in all 20, but this does not establish physical cluttered-grasp success or absent-target handling. Seventy-two shape scenes track center error separately by shape. Six matched flat/textured pairs retained five detections and the P14 failure; mean confidence shift was only +.00390. PyBullet texture and averaged lighting are not photorealistic sensor simulation.

Sources: docs/multi-object-selection.md · docs/shape-material-evaluation.md


## 17. Geometry-aware fitting targets the hidden volume center

A visible median lies on the front surface and is shape-dependent. A robust least-squares fit uses known shape, size and upright-axis assumptions to infer volume center. Eroded masks reduce boundary depth mixing, and residual/conditioning checks reject weak fits. Development used eight scenes; the 28 held-out scenes were separate. Exact-transform checks still share solved rotation inside the fit, so their residual is not pure target-definition error.

Sources: docs/geometry-aware-heldout.md · geometry-heldout-28-01/center-summary.json


## 18. Better localization did not automatically fix cube grasps

On the first geometry-aware 28-scene mixed-shape test, 23 lifted and 16 placed. Four full-loop failures were reach and eight mechanics. Small cubes placed 2/7, spheres and cylinders 7/7 each, large cubes 0/7. This motivated jaw/contact diagnosis rather than further adjusting an already accurate perception center. This dataset differs from the later paired 28-trial grip comparison.

Sources: docs/geometry-aware-heldout.md · geometry-heldout-28-01/summary.json


## 19. The random demo makes the full pipeline visible

The live script chooses fresh shape, color, pick and destination positions by default; a seed reproduces a scene. Panels show fixed camera, movable overview, depth grid and the actual DINO/SAM localization overlay. Mask and box are frozen from initial perception, not continuously re-segmented during motion. Pink marks estimated center; cyan marks destination. The current demo shares the revised controller and jaw geometry.

Sources: docs/random-pick-place-demo.md · control/sim/random_demo.py


## 20. The jaw collision model was touching empty space

The original concave jaw STL was represented in a way that produced contact points roughly 9–12 mm from the actual fixed-jaw surface. V-HACD compound collision pieces reduced those distances to about 1.63 mm. Eleven fixed and eight moving convex pieces are derived assets; official visuals, joints, inertias and source meshes remain preserved. This is a simulator collision-model correction, not a physical robot retrofit.

Sources: docs/cube-grip-improvement.md · control/sim/assets/gripper-collision/


## 21. Release now respects the fixed jaw and table support

The policy was selected using development probes, not tuned on held-out failures. Wider opening is 1.3 rad. Grasp TCP is 5 mm below volume center. Release uses known object size and simulated table height plus 4 mm clearance, a size-dependent TCP X offset, 1.5 s opening ramp and .5 s hold. The gripper clears the fixed jaw by 4 mm before retreat. No ground-truth object feedback adjusts the estimated center.

Sources: docs/cube-grip-improvement.md · control/sim/grasp_control.py


## 22. Paired validation: 17/28 → 27/28 full placements

The new paired set uses seed 2026101504, seven objects per shape. Perception, calibration and destination XY are identical between legacy and revised branches; only jaw model and control differ. This is the clean comparator for the latest 96.4%, not the earlier 16/28 mixed-shape experiment. Revised breakdown: zero perception failures, one reach failure, zero mechanics failures. Legacy: zero perception, five reach, six mechanics.

Sources: cube-grip-heldout-28-01/summary.json · accuracy-summary.json · docs/cube-grip-improvement.md


## 23. Demo: the same cube, from failed lift to stable placement

Click either embedded clip. Both use seed zero, the same initial blue 50 mm cube and identical RGB-D/mask/detection input. Left is the archived failed lift; right is the revised success with about .5 mm XY error. This single demonstration is supporting evidence, not the 28-trial rate. Demo destination differs from the paired benchmark destination convention.

Sources: random-demo-validation-02/E01 · cube-grip-demo-01/E01 · cube-grip-demo-01/verification.json


## 24. Accuracy improved; one reach limit remains explicit

On five matched small-cube executions, mean final XY error fell from 23.107 to 2.939 mm. Revised all-seven small cubes average 3.457 mm; six executed large cubes average 2.851 mm. Those denominators differ. Sphere error slightly worsened from 13.49 to 13.99 mm while success stayed 7/7. G12 lift IK position residual is 5.814 mm, above the unchanged 5 mm threshold. Do not loosen that gate just to increase the displayed rate.

Sources: cube-grip-heldout-28-01/accuracy-summary.json · docs/cube-grip-improvement.md


## 25. The evidence is reproducible and historically preserved

The latest project record reports 171 passing tests and 442 protected phase-one files unchanged. This presentation task checks artifacts and provenance; it does not claim to have rerun perception benchmarks or those tests. Archived reports and phase-01 stay intact. The package snapshots all 42 reviewed inputs: 39 docs plus README, learn and CHANGELOG. Source paths and speaker notes trace claims back to experiments.

Sources: docs/checkpoint.md · learn.md · cube-grip-heldout-28-01/verification.json · source-inventory.json


## 26. Next: turn a strong simulator prototype into hardware evidence

First connect the Aurora930 Pro and read actual intrinsics/depth units from the device SDK or ROS camera info. Validate RGB-depth alignment and flat-plane depth. Then recalibrate the fixed camera using measured robot poses and held-out markers. Validate diverse real object contacts and safe reach planning before task expansion. Define tolerances and evaluate absent targets, clutter, orientation and sensor noise. Production is a subsequent acceptance process.

Sources: docs/phase-02.md · docs/handeye-calibration.md · docs/project-learning-and-presentation-guide.md


## 27. Appendix: metrics answer different questions

Use this slide to prevent false comparisons. Confidence is a model score, not calibrated probability. Mean vector error requires separate XYZ reporting to expose sideways and vertical bias. Reprojection is measured in pixels; geometric residual can be in cm. Selection, lift and placement have different criteria and denominators.

Sources: docs/rgbd-sweep.md · docs/pick-lift-benchmark.md · docs/placement-random20.md


## 28. Appendix: how to present and reproduce this work

Use PowerPoint slideshow and click videos. If video playback differs in another viewer, open index.html in a browser or use media MP4 files. PDF is static. The guide provides beginner explanations and session narrative, while source-documents preserves the original reviewed records. To run the live demo use the command in the learning guide; no new dependencies were installed for generating this package.

Sources: learning-guide.md · README.md in this presentation package · scripts/build_project_presentation.py
