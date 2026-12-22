"""Build the dated offline engineering review; no new dependencies or remote services.

Run from the repository root:
  .venv-linux/bin/python scripts/build_project_presentation.py --inventory INPUT.json
The inventory is a list of {path, sha256, lines, headings} for the reviewed inputs.
Existing output is rebuilt without deleting source snapshots. Living docs may change
later; their original snapshots remain tied to the recorded review hashes.
"""
import argparse
import hashlib
import html
import json
import re
from pathlib import Path
import shutil
import subprocess
import zipfile

from PIL import Image, ImageDraw
from presentation_ooxml import Deck, Slide, TEAL, AMBER, MUTED, WHITE, PANEL, validate, font

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/presentations/engineering-review-2026-10-15'
RUN = ROOT / 'control/sim/runs'
NAME = 'SpatialSense-engineering-review'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(inventory_path):
    inventory = json.loads(inventory_path.read_text())
    for directory in ('previews', 'media', 'source-documents'):
        (OUT / directory).mkdir(parents=True, exist_ok=True)
    for item in inventory:
        src, dst = ROOT/item['path'], OUT/'source-documents'/item['path']
        if not dst.exists():
            assert sha(src) == item['sha256'], f"Input changed before snapshot: {src}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        assert sha(dst) == item['sha256'], f"Snapshot changed: {dst}"
    (OUT/'source-inventory.json').write_text(json.dumps(inventory, indent=2)+'\n')
    deck = Deck()

    def slide(title, section, notes, source):
        return Slide(deck, title, section, notes, source)

    def cards(s, values):
        count = len(values)
        width = (1760-32*(count-1))//count
        for i, (title, body, value) in enumerate(values):
            s.card(80+i*(width+32), 285, width, title, body, value, h=650)

    def split(s, text, path, image_w=1000):
        s.image(ROOT/path, 80, 265, image_w, 690)
        s.text(text, 120+image_w, 280, 1720-image_w, 650, size=36)

    def flow(s, stages, y=300):
        width = (1760-50*(len(stages)-1))//len(stages)
        for i, (title, body) in enumerate(stages):
            x=80+i*(width+50)
            s.rect(x,y,width,340,PANEL,True)
            s.text(title,x+22,y+25,width-44,90,size=34,bold=True,color=TEAL)
            s.text(body,x+22,y+130,width-44,185,size=30)
            if i<len(stages)-1:s.arrow(x+width+8,y+155,34,28)

    s=slide('SpatialSense: from language to pick-and-place','Engineering review | 15 October 2026',
      'Opening: We built an evidence-driven simulation prototype for language-directed object localization and manipulation. This review takes about 20 minutes, with optional archival playback. Latest paired simulated placement is 27/28, not a hardware or production acceptance result. Use the learning guide for the full beginner explanation.',
      'docs/phase-02.md · docs/cube-grip-improvement.md · saved simulator artifacts')
    s.image(RUN/'cube-grip-demo-01/E01/success.jpg',80,260,1050,690)
    s.card(1170,285,670,'LATEST PAIRED SIM RESULT','27 successful placements / 28 attempts\nFour shapes, randomized positions\nOne reach failure remains','96.4%',h=650)

    s=slide('What exists today—and what still needs validation','Scope',
      'Phase one pipeline building is paused. Phase two implements the simulator and evaluation. Production means real sensor integration, measured calibration, robust planning and hardware validation; these are future steps. The camera is external and fixed, with no camera connected now.',
      'README.md · docs/phase-01-goal.md · docs/phase-02.md')
    cards(s,[('Implemented','Language detection + masks\nAligned metric RGB-D\nCalibration + shape fitting\nMotor-driven pick and release\nSaved trials and demo viewer',None),('Evidence','Frozen phase-one benchmarks\nMatched before/after scenes\nPer-shape held-out tests\nSuccess AND failure videos\nExplicit failure categories',None),('Still pending','Aurora930 Pro measured intrinsics\nReal depth alignment and noise\nHardware hand-eye calibration\nCluttered physical grasps\nProduction acceptance criteria',None)])

    s=slide('The complete loop has six accountable stages','Architecture',
      'The object query enters existing Grounding DINO detection. SAM refines its region. Aligned depth back-projects visible pixels. Geometry-aware fitting estimates volume center using known shape and size. Hand-eye maps camera coordinates into the robot base. IK and actual motor/contact simulation execute motion, then all hold samples determine success. No object teleporting or attachment constraints are used.',
      'perception/localize.py · calibration/solve_handeye.py · control/sim/grasp_control.py')
    flow(s,[('Describe','Specific query\n“a red cube.”'),('Localize','DINO + SAM\nMetric RGB-D'),('Estimate','Known geometry\nVolume center')])
    flow(s,[('Transform','Camera → base\nHand-eye solve'),('Move','IK → motors\nContact grasp'),('Verify','Lift + transfer\nStable release')],y=655)

    s=slide('Progress followed the failures, not just the demos','Chronology',
      'The changelog dates are used for chronology. Older reports remain historical snapshots. Improvements were added only after a concrete failure was measured: scale, coordinate frame, semantics, occlusion, visible-surface bias, collision fidelity and release mechanics.',
      'CHANGELOG.md · docs/checkpoint.md · source-inventory.json')
    cards(s,[('8–9 OCT','Phase 1\nPretrained perception\nDataset review\nMetric-depth benchmarks\nHeld-out scale correction',None),('12–13 OCT','Phase 2 begins\nOfficial robot simulation\nCamera + hand-eye\nRGB-D and box checks\nLift, place and identity tests',None),('15 OCT','Shape/material evaluation\nGeometry-aware center\nRandom live dashboard\nJaw collision correction\nPaired grip/release validation',None)])

    s=slide('Why use pretrained perception first?','Phase 1 | Learn before training',
      'Grounding DINO is a language-conditioned detector, SAM segments a prompted region, and Depth Anything V2 estimates depth from one RGB image. They provide a modular baseline without collecting robot training demonstrations. Monocular metric depth was tested rather than assumed accurate. SmolVLA training and a full learned action pipeline have not been completed.',
      'docs/checkpoint-01-perception.md · learn.md · docs/phase-01-goal.md')
    cards(s,[('Grounding DINO','Finds a box for a description.\nUseful for new object queries without a new fixed class list.\nConfidence is not proof of identity.',None),('SAM','Refines the box into a pixel mask.\nKeeps table/background depth out of object estimates.\nDepends on a sensible initial box.',None),('Depth Anything V2','Provides a monocular baseline.\nUseful when RGB is all we have.\nAbsolute scale can be wrong; measured depth is preferable when available.',None)])

    s=slide('The first benchmark exposed a metric-depth problem','Phase 1 | Data and baseline',
      'SUN RGB-D metadata was decoded and reviewed before freezing targets. Forty distinct targets covered four sensors. Raw valid predictions were 37/40, but missing detections remain in the success-rate denominator. A depth prediction can look plausible while being wrong by tens of centimeters.',
      'docs/checkpoint-02-dataset.md · docs/benchmark-report.md · data/evaluation/summary.json')
    s.image(ROOT/'data/sunrgbd-preview/contact-sheet.jpg',80,265,980,690)
    s.card(1100,285,740,'RAW BASELINE','37/40 valid predictions\nMedian absolute depth error: 48.1 cm\nOnly 7/40 within 10% of reference\nSensor and target conventions matter','17.5%',h=650)

    s=slide('Scale correction helped, but did not solve perception','Phase 1 | Held-out limits',
      'Eight calibration targets fitted per-sensor depth scaling and 32 remained held out. The correction changes front-distance reporting, not XYZ. A separate REAL275 expansion raised the frozen population to 58; near-range work expanded it to 68. Those are different experiments, not a directly comparable progression of success rates. Near/far ground-truth bucketing was an oracle diagnostic, not a deployable gate.',
      'docs/benchmark-comparison-corrected.md · docs/checkpoint-05-real275.md · docs/checkpoint-06-near-range.md')
    s.table([['Experiment','Held-out result','Interpretation'],['SUN scaling: 32 test','50.5 → 26.8 cm median','5/32 → 8/32 within 10%'],['Near range: 16 test','33.5 → 23.6 cm median','0/16 → 3/16 within 10%'],['Far range: 36 test','34.8 → 13.8 cm median','7/36 → 13/36 within 10%'],['Combined 58 baseline','37.4 cm median','REAL275: 0/18 within 10%']],widths=(520,600,640),row_h=125,size=32)

    s=slide('A reproducible robot scene became the test bench','Phase 2 | Simulator',
      'The official RobotStudio SO-101 URDF and 13 STL meshes are vendored at a pinned commit with license. PyBullet provides physics, joint state and rendered RGB/depth. The table, object sizes and camera are explicit. Fixed RGB-D camera and navigable spectator views are separate, so moving the viewer does not invalidate calibration.',
      'scripts/vendor_so101.py · control/sim/scene.py · docs/simulation-viewer.md')
    split(s,'Official SO-101 assets\nPinned and licensed\n\nGround + table + randomized objects\n\nFixed sensor view, free spectator view\n\n640 × 480, 55° synthetic field of view\nReal Aurora calibration remains pending.',Path('control/sim/runs/cube-grip-demo-01/E01/localized.jpg'))

    s=slide('Why did the pink dot land below the table?','Diagnosis | Separate causes',
      'The rendered ray/depth path agreed to roughly 1.5 mm and the mask IoU was 99.48%, while monocular mask depth was 1.627 m versus simulator visible depth 1.062 m. A mostly correct mask therefore back-projected along the wrong distance. The pink marker was collisionless and static, so it did not fall. Bypassing solved calibration displaced the wrong point by only 3.72 mm, isolating the dominant depth bug.',
      'docs/depth-accuracy-plan.md · docs/rgbd-comparison.md')
    cards(s,[('Wrong depth','Model: 1.627 m\nSimulator surface: 1.062 m\nA large scale error sends the target down the camera ray.','~55 cm'),('Mask was good','Mask overlap: 99.48%\nRay/depth agreement: ~1.5 mm\nA good outline cannot correct wrong metric depth.',None),('Calibration cross-check','Exact simulator transform versus solved transform moved the wrong point by only ~3.72 mm.\nCalibration was not the dominant cause.',None)])

    s=slide('Hand-eye calibration aligns camera and robot frames','Calibration | Fixed external camera',
      'An ArUco marker is attached to the gripper tip. Twelve scattered poses include rotational variety. Marker poses come from cv2.aruco and solvePnP; true robot poses stand in for forward kinematics. Eye-to-hand calibrateHandEye uses inverted gripper-to-base poses and the PARK method. Report 3D corner residual in cm separately from image reprojection in pixels.',
      'docs/handeye-calibration.md · control/sim/runs/handeye-02/result.json')
    s.image(RUN/'handeye-02/pose-00.png',80,265,1000,690)
    s.text('12 calibration poses\nTranslation error: 0.469 cm\nRotation error: 0.194°\n\nTraining: 0.802 cm / 4.343 px\n12 held-out poses:\n0.709 cm / 4.760 px\n\nThese are simulated measurements.',1120,280,720,650,size=36)

    s=slide('One generic RGB-D injection point; three different targets','Localization | API design',
      'locate_object accepts external_depth_map in aligned optical-Z meters, bypassing Depth Anything V2 while keeping detection, masks and back-projection. This same point will accept Aurora depth after real alignment. Default front-surface remains for benchmark compatibility. Grasp-center uses mask centroid and median depth; it is a visible-surface estimate, not automatically the volume center.',
      'docs/external-depth.md · docs/grasp-center.md · perception/localize.py')
    cards(s,[('Metric input','PyBullet buffer → meters\nnear × far /\n[far − (far − near) × buffer]\n\nFuture real sensor must provide aligned RGB-sized optical-Z depth.',None),('Target definition','Front surface: benchmark distance\n\nGrasp-center: mask centroid + median depth\n\nVolume center: geometry-aware fit',None),('Controlled comparison','Same scene, true RGB-D:\n55.05 → 1.476 cm error\n\nGrasp-center cross-check:\n1.480 cm solved transform\n1.127 cm exact transform',None)])

    s=slide('The 18-scene sweep revealed confident wrong boxes','Detection | Matched before/after',
      'Eighteen fixed positions comprise six XY positions at three heights. The initial vague query often selected a table or pedestal with high confidence. Query changed to a red cube. Box and text thresholds remained .35/.25. Reject boxes above 10% of image or six times expected projected area for known size/depth. The gate precedes final XYZ, unlike the later reachability gate.',
      'docs/rgbd-sweep.md · docs/detection-query-audit.md · docs/box-sanity.md · docs/rgbd-paired-comparison.md')
    cards(s,[('Specific query','“the colored cube.”\n↓\n“a red cube.”\n\nBox threshold: 0.35\nText threshold: 0.25',None),('Early box gate','Reject oversized detections\nBefore final 3D estimation\n\n17/18 accepted after rerun\nP14 rejected rather than returning a false target',None),('Same 17 scenes','Mean grasp-center error\n10.529 → 1.438 cm\n\nOriginal all-18 mean: 12.140 cm\nDo not compare mismatched denominators.',None)])

    s=slide('Occlusion tolerance is a measured bracket','Detection | P14 investigation',
      'P14 is fully in frame but obscured by the gripper, unlike its same-XY lower-height relatives P02 and P08. The strongest cube candidate was .162237, while table/pedestal candidates were .488/.469. A four-pose occlusion sweep isolates visibility. Passing at 55.16% and failing at 71.39% brackets this scene, not a universal detector threshold.',
      'docs/p14-candidates.md · docs/p14-occlusion-sweep.md')
    s.image(RUN/'p14-occlusion-01/occlusion-closeups.png',80,255,1760,380)
    s.table([['Occluded pixels','19.76%','39.82%','55.16%','71.39%'],['Cube confidence','0.636','0.585','0.514','0.162'],['At threshold 0.35','PASS','PASS','PASS','FAIL']],y=665,widths=(480,320,320,320,320),row_h=90,size=30)

    s=slide('A lift is not a successful placement','Manipulation | First 20 positions',
      'The first 20 randomized red cubes used one attempt per position and no pre-filter for reach. Sustained lift requires 5 cm elevation throughout 240 hold samples, bilateral contact and bounded object/TCP distance. Full placement additionally requires all hold samples within 25 mm XY, 3 mm height, .01 m/s speed, with table contact and no robot contact.',
      'docs/pick-lift-results.md · docs/placement-random20.md')
    cards(s,[('Pick + lift','18/20 sustained lifts\n2 calibration/reach failures\nNo perception failures\n\nLift-only success cannot be reported as placement success.','90%'),('Transfer + release','15/20 full placements\n2 calibration/reach failures\n3 placement-mechanics misses\n\nSame original 20 positions.','75%'),('Execution','Bounded SciPy IK\nPosition + tool orientation\n240 Hz motor/contact physics\nNo object attachments\nNo object teleporting',None)])

    archive=RUN/'placement-random20-01/video/all-20-placements.mp4'
    s=slide('Demo: all 20 original outcomes, including failures','Archival playback | Optional 2½ minutes',
      'Click the embedded video in PowerPoint slideshow. This is the archived original 20-trial experiment at four times recorded-state playback, not a live solver run. Pair its outcomes with the 15/20 placement table on the previous slide. Reach failures and release misses are intentionally retained. Offline HTML and standalone MP4 provide playback fallback.',
      'control/sim/runs/placement-random20-01/video/all-20-placements.mp4 · chapters.json')
    poster=OUT/'media/archive-poster.jpg'
    subprocess.run(['ffmpeg','-v','error','-y','-ss','4','-i',str(archive),'-frames:v','1',str(poster)],check=True)
    s.image(poster,80,250,1300,720,video=archive)
    s.text('ARCHIVAL RESULT\n15/20 placements\n\n4× recorded-state playback\nAll 20 trials preserved\n\nClick video to play.\nOptional during a 20-minute review.',1430,285,410,650,size=32)

    s=slide('Identity selection and visual realism were tested separately','Generalization | Different failure modes',
      'Twenty scenes contain 2–4 objects and exactly one red cube. Correct identity was selected in all 20, but this does not establish physical cluttered-grasp success or absent-target handling. Seventy-two shape scenes track center error separately by shape. Six matched flat/textured pairs retained five detections and the P14 failure; mean confidence shift was only +.00390. PyBullet texture and averaged lighting are not photorealistic sensor simulation.',
      'docs/multi-object-selection.md · docs/shape-material-evaluation.md')
    s.image(RUN/'multi-object-selection-01/S01/annotated.png',80,265,980,690)
    s.text('Identity: 20/20 correct\n0 distractor selections\n0 missing detections\n\nShape sweep: 18 scenes per shape\nFour shapes, 72 total\n\nSix paired visual changes:\n5 prior passes retained; P14 fails\nMean confidence shift: +0.00390',1110,280,730,650,size=35)

    center=json.loads((RUN/'geometry-heldout-28-01/center-summary.json').read_text())
    s=slide('Geometry-aware fitting targets the hidden volume center','Center estimation | 28 held-out scenes',
      'A visible median lies on the front surface and is shape-dependent. A robust least-squares fit uses known shape, size and upright-axis assumptions to infer volume center. Eroded masks reduce boundary depth mixing, and residual/conditioning checks reject weak fits. Development used eight scenes; the 28 held-out scenes were separate. Exact-transform checks still share solved rotation inside the fit, so their residual is not pure target-definition error.',
      'docs/geometry-aware-heldout.md · geometry-heldout-28-01/center-summary.json')
    rows=[['Shape / 7 held out each','Median-depth target: mean','Geometry center: mean']]
    for key,label in [('cube35','35 mm cube'),('sphere35','35 mm sphere'),('cylinder35','35 mm cylinder'),('cube50','50 mm cube')]:
        r=center[key];rows.append([label,f"{r['baseline_mean_cm']:.3f} cm",f"{r['geometry_mean_cm']:.3f} cm"])
    s.table(rows,widths=(650,555,555),row_h=115,size=34)
    s.text('All 28 center estimates improved. Known size and shape are explicit priors.',80,900,1760,70,size=34,color=TEAL,bold=True)

    s=slide('Better localization did not automatically fix cube grasps','Manipulation | Mixed shapes',
      'On the first geometry-aware 28-scene mixed-shape test, 23 lifted and 16 placed. Four full-loop failures were reach and eight mechanics. Small cubes placed 2/7, spheres and cylinders 7/7 each, large cubes 0/7. This motivated jaw/contact diagnosis rather than further adjusting an already accurate perception center. This dataset differs from the later paired 28-trial grip comparison.',
      'docs/geometry-aware-heldout.md · geometry-heldout-28-01/summary.json')
    cards(s,[('Center accuracy','~0.56–0.70 cm\nMean error by shape\n\nAll 28 estimates improved\nBut mechanics are downstream of perception.',None),('Lift result','23/28 sustained lifts\n\nGeometry-aware objects\nRandomized positions\nNo guaranteed-reach filtering','82.1%'),('Full placement','16/28 placements\n4 reach failures\n8 mechanics failures\n\nCube performance exposed a contact/release issue.','57.1%')])

    s=slide('The random demo makes the full pipeline visible','Interactive demonstration',
      'The live script chooses fresh shape, color, pick and destination positions by default; a seed reproduces a scene. Panels show fixed camera, movable overview, depth grid and the actual DINO/SAM localization overlay. Mask and box are frozen from initial perception, not continuously re-segmented during motion. Pink marks estimated center; cyan marks destination. The current demo shares the revised controller and jaw geometry.',
      'docs/random-pick-place-demo.md · control/sim/random_demo.py')
    split(s,'Fresh random scene on each run\nReproducible with a seed\n\nCamera + spectator + depth grid\nReal detection box and mask\nPink center + cyan drop target\n\nIncludes failure outcomes.\nThe mask is an initial snapshot.',Path('control/sim/runs/cube-grip-demo-01/E01/localized.jpg'))

    s=slide('The jaw collision model was touching empty space','Grip diagnosis | Physics fidelity',
      'The original concave jaw STL was represented in a way that produced contact points roughly 9–12 mm from the actual fixed-jaw surface. V-HACD compound collision pieces reduced those distances to about 1.63 mm. Eleven fixed and eight moving convex pieces are derived assets; official visuals, joints, inertias and source meshes remain preserved. This is a simulator collision-model correction, not a physical robot retrofit.',
      'docs/cube-grip-improvement.md · control/sim/assets/gripper-collision/')
    cards(s,[('Original fixed jaw','9.369 / 11.912 mm\nContact-to-STL distance\n\nFalse early contacts can block closing or destabilize a cube.',None),('Compound fixed jaw','1.632 / 1.626 mm\nContact-to-STL distance\n\n11 convex fixed-jaw pieces\n8 moving-jaw pieces\nOriginal visual geometry retained',None),('Controlled change','Same object mass\nSame friction and force\nNo added attachment or pads\n\nGeometry + controller changed together; effects are not individually isolated.',None)])

    s=slide('Release now respects the fixed jaw and table support','Controller | Development-tuned policy',
      'The policy was selected using development probes, not tuned on held-out failures. Wider opening is 1.3 rad. Grasp TCP is 5 mm below volume center. Release uses known object size and simulated table height plus 4 mm clearance, a size-dependent TCP X offset, 1.5 s opening ramp and .5 s hold. The gripper clears the fixed jaw by 4 mm before retreat. No ground-truth object feedback adjusts the estimated center.',
      'docs/cube-grip-improvement.md · control/sim/grasp_control.py')
    flow(s,[('Grasp','Open wider\nCenter-aware TCP'),('Support','Lower to table\nKnown-size offset'),('Release','Slow opening\n1.5 s + hold')])
    s.text('Then clear the fixed jaw by 4 mm before retreating.\nDevelopment scenes choose the policy; held-out scenes assess it.',100,740,1720,190,size=46,color=TEAL,bold=True)

    result=json.loads((RUN/'cube-grip-heldout-28-01/summary.json').read_text())
    assert result['legacy']['successes']==17 and result['improved']['successes']==27
    s=slide('Paired validation: 17/28 → 27/28 full placements','Latest result | Same inputs, two executions',
      'The new paired set uses seed 2026101504, seven objects per shape. Perception, calibration and destination XY are identical between legacy and revised branches; only jaw model and control differ. This is the clean comparator for the latest 96.4%, not the earlier 16/28 mixed-shape experiment. Revised breakdown: zero perception failures, one reach failure, zero mechanics failures. Legacy: zero perception, five reach, six mechanics.',
      'cube-grip-heldout-28-01/summary.json · accuracy-summary.json · docs/cube-grip-improvement.md')
    rows=[['Shape','Legacy placement','Revised placement']]
    for key,label in [('cube35','35 mm cube'),('sphere35','35 mm sphere'),('cylinder35','35 mm cylinder'),('cube50','50 mm cube')]:
        rows.append([label,f"{result['legacy']['by_shape'][key]['successes']}/7",f"{result['improved']['by_shape'][key]['successes']}/7"])
    rows.append(['Total / all attempts','17/28 (60.7%)','27/28 (96.4%)'])
    s.table(rows,widths=(650,555,555),row_h=108,size=34)

    old=RUN/'random-demo-validation-02/E01/demo.mp4'
    new=RUN/'cube-grip-demo-01/E01/demo.mp4'
    s=slide('Demo: the same cube, from failed lift to stable placement','Matched visual evidence',
      'Click either embedded clip. Both use seed zero, the same initial blue 50 mm cube and identical RGB-D/mask/detection input. Left is the archived failed lift; right is the revised success with about .5 mm XY error. This single demonstration is supporting evidence, not the 28-trial rate. Demo destination differs from the paired benchmark destination convention.',
      'random-demo-validation-02/E01 · cube-grip-demo-01/E01 · cube-grip-demo-01/verification.json')
    s.text('LEGACY · failed lift · 14.4 s',90,255,830,60,size=34,color=AMBER,bold=True)
    s.text('REVISED · successful placement · 30 s',1000,255,830,60,size=34,color=TEAL,bold=True)
    s.image(RUN/'random-demo-validation-02/E01/failed---lift_hold.jpg',80,330,850,640,video=old)
    s.image(RUN/'cube-grip-demo-01/E01/success.jpg',990,330,850,640,video=new)

    s=slide('Accuracy improved; one reach limit remains explicit','Latest result | Practical limits',
      'On five matched small-cube executions, mean final XY error fell from 23.107 to 2.939 mm. Revised all-seven small cubes average 3.457 mm; six executed large cubes average 2.851 mm. Those denominators differ. Sphere error slightly worsened from 13.49 to 13.99 mm while success stayed 7/7. G12 lift IK position residual is 5.814 mm, above the unchanged 5 mm threshold. Do not loosen that gate just to increase the displayed rate.',
      'cube-grip-heldout-28-01/accuracy-summary.json · docs/cube-grip-improvement.md')
    cards(s,[('Matched small cubes','23.107 → 2.939 mm\nMean final XY error\nFive paired executions\n\nAll revised small cubes:\n3.457 mm mean, n=7',None),('Remaining G12','50 mm cube\nLift IK residual: 5.814 mm\nThreshold remains 5 mm\n\nReach failure is retained, not hidden or retuned.',None),('Limits to transfer','Known object dimensions\nUpright ideal geometry\nPerfect aligned sim depth\nProvisional fixed camera\nNo real friction/noise validation\nOne attempt per held-out scene',None)])

    s=slide('The evidence is reproducible and historically preserved','Engineering quality',
      'The latest project record reports 171 passing tests and 442 protected phase-one files unchanged. This presentation task checks artifacts and provenance; it does not claim to have rerun perception benchmarks or those tests. Archived reports and phase-01 stay intact. The package snapshots all 42 reviewed inputs: 39 docs plus README, learn and CHANGELOG. Source paths and speaker notes trace claims back to experiments.',
      'docs/checkpoint.md · learn.md · cube-grip-heldout-28-01/verification.json · source-inventory.json')
    cards(s,[('Reproducibility','Seeds + paired inputs\nCSV/JSON trial records\nFailure categories retained\nVideo chapters and outcomes\nModel/cache paths documented',None),('Preservation','442 protected phase-one files\nHistorical phase-01 preserved\n42 reviewed input snapshots\nSHA-256 source inventory\nNo dependencies installed',None),('Presentation checks','Editable native slide objects\nSpeaker notes on every slide\nEmbedded videos + fallback\nPDF and offline viewer\nOOXML relationship validation\nNo Office renderer available',None)])

    s=slide('Next: turn a strong simulator prototype into hardware evidence','Engineering decisions',
      'First connect the Aurora930 Pro and read actual intrinsics/depth units from the device SDK or ROS camera info. Validate RGB-depth alignment and flat-plane depth. Then recalibrate the fixed camera using measured robot poses and held-out markers. Validate diverse real object contacts and safe reach planning before task expansion. Define tolerances and evaluate absent targets, clutter, orientation and sensor noise. Production is a subsequent acceptance process.',
      'docs/phase-02.md · docs/handeye-calibration.md · docs/project-learning-and-presentation-guide.md')
    cards(s,[('1 · Sensor truth','Read measured intrinsics\nVerify depth units + alignment\nUse the existing external-depth API\nCheck plane/known distances\nCalibrate the actual fixed mount',None),('2 · Reliable motion','Investigate G12 reach limit\nAdd collision-aware planning\nValidate jaw/contact on hardware\nMeasure safe release tolerances\nKeep failure gates explicit',None),('3 · Broader acceptance','Unknown size / orientation\nMissing target and clutter\nSensor noise + occlusion\nRepeated randomized trials\nAgree production success criteria',None)])

    s=slide('Appendix: metrics answer different questions','Metric glossary',
      'Use this slide to prevent false comparisons. Confidence is a model score, not calibrated probability. Mean vector error requires separate XYZ reporting to expose sideways and vertical bias. Reprojection is measured in pixels; geometric residual can be in cm. Selection, lift and placement have different criteria and denominators.',
      'docs/rgbd-sweep.md · docs/pick-lift-benchmark.md · docs/placement-random20.md')
    s.table([['Metric','Question answered'],['Detection confidence / selection','Did we identify the intended object?'],['XYZ center error / exact-frame cross-check','Where is it, and which frame contributes error?'],['Depth error within 10%','Is benchmark front-distance reasonably close?'],['Sustained lift / full placement','Did contact hold? Did transfer and release settle?'],['cm residual / pixel reprojection','Does calibration agree in 3D / in the image?']],widths=(760,1000),row_h=112,size=32)

    s=slide('Appendix: how to present and reproduce this work','Runbook',
      'Use PowerPoint slideshow and click videos. If video playback differs in another viewer, open index.html in a browser or use media MP4 files. PDF is static. The guide provides beginner explanations and session narrative, while source-documents preserves the original reviewed records. To run the live demo use the command in the learning guide; no new dependencies were installed for generating this package.',
      'learning-guide.md · README.md in this presentation package · scripts/build_project_presentation.py')
    cards(s,[('Present','20-minute core review\nOptional all-20 archival clip\nShow failed and successful clips\nUse embedded speaker notes\nAnswer detail with the guide',None),('Explore','Open index.html offline\nArrow keys switch slides\nClick video controls\nRead expandable notes\nPDF provides static handout',None),('Audit','Source SHA-256 inventory\nOriginal document snapshots\nMetric source JSON manifests\nBuild/layout verification\nNo claim of native Office rendering',None)])

    # Save native slides and raster layout proofs; proof PDF is intentionally static.
    deck.write(OUT/(NAME+'.pptx'))
    for s in deck.slides:s.canvas.save(OUT/f'previews/slide-{s.number:02d}.png')
    deck.slides[0].canvas.save(OUT/(NAME+'.pdf'),save_all=True,append_images=[s.canvas for s in deck.slides[1:]],resolution=144)
    thumbs=[]
    for s in deck.slides:
        im=s.canvas.resize((480,270));thumbs.append(im)
    cols=4;rows=(len(thumbs)+cols-1)//cols
    sheet=Image.new('RGB',(cols*480,rows*300),'#080F1A');draw=ImageDraw.Draw(sheet)
    for i,im in enumerate(thumbs):
        x=(i%cols)*480;y=(i//cols)*300;sheet.paste(im,(x,y));draw.text((x+12,y+273),f'{i+1:02d} · {deck.slides[i].section}',font=font(16),fill='#A7B7CD')
    sheet.save(OUT/'contact-sheet.jpg',quality=90)

    movie_map={}
    for path,label in [(old,'legacy-failed-lift.mp4'),(new,'revised-success.mp4'),(archive,'all-20-original-placements.mp4')]:
        shutil.copy2(path,OUT/'media'/label);movie_map[str(path)]='media/'+label
    payload=[];notes=['# SpatialSense speaker notes','Approximately 20 minutes; optional archival clip adds 2½ minutes.']
    for s in deck.slides:
        movies=[{'path':movie_map[p],'label':Path(movie_map[p]).stem} for _,p in s.videos]
        payload.append({'title':s.title,'image':f'previews/slide-{s.number:02d}.png','notes':s.notes,'source':s.source,'movies':movies})
        notes.extend([f'\n## {s.number:02d}. {s.title}',s.notes,'Sources: '+s.source])
    (OUT/'speaker-notes.md').write_text('\n\n'.join(notes)+'\n')
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SpatialSense engineering review</title>
<style>body{margin:0;background:#0e1726;color:#f1f5f9;font:18px Arial}main{max-width:1280px;margin:auto;padding:18px}nav{display:flex;align-items:center;gap:16px;margin-bottom:16px}button,a{color:#2dd4bf}button{background:#17263d;border:1px solid #2dd4bf;padding:10px;cursor:pointer}#slide{width:100%;height:auto}#videos{display:flex;gap:16px;flex-wrap:wrap}video{width:100%;max-height:70vh;background:black}.movie{flex:1;min-width:300px}details{padding:16px;line-height:1.6}#notes{white-space:pre-wrap}small{color:#a7b7cd}a{margin-left:auto}</style>
<main><nav><button id="prev">← Previous</button><span id="count"></span><button id="next">Next →</button><a href="learning-guide.md">Learning guide</a></nav><img id="slide" alt=""><div id="videos"></div><details><summary>Speaker notes and evidence</summary><p id="notes"></p><small id="source"></small></details><p><small>Simulation evidence through 15 Oct 2026. Videos are archived demonstrations; this viewer does not run the robot or perception models.</small></p></main><script>
const slides=PAYLOAD;let i=0;function show(){const s=slides[i];document.querySelector('#slide').src=s.image;document.querySelector('#slide').alt=s.title;document.querySelector('#count').textContent=`${i+1} / ${slides.length}`;document.querySelector('#notes').textContent=s.notes;document.querySelector('#source').textContent=s.source;const container=document.querySelector('#videos');container.replaceChildren();for(const m of s.movies){const d=document.createElement('div');d.className='movie';const p=document.createElement('p');p.textContent=m.label;const v=document.createElement('video');v.src=m.path;v.controls=true;v.preload='metadata';d.append(p,v);container.append(d);}document.querySelector('#prev').disabled=i===0;document.querySelector('#next').disabled=i===slides.length-1;}function move(n){i=Math.max(0,Math.min(slides.length-1,i+n));show();}document.querySelector('#prev').onclick=()=>move(-1);document.querySelector('#next').onclick=()=>move(1);document.addEventListener('keydown',e=>{if(e.target.tagName==='VIDEO')return;if(e.key==='ArrowRight')move(1);if(e.key==='ArrowLeft')move(-1);});show();</script></html>'''
    (OUT/'index.html').write_text(page.replace('PAYLOAD',json.dumps(payload).replace('</','<\\/')))
    guide=(ROOT/'docs/project-learning-and-presentation-guide.md').read_text()
    def local_guide_link(match):
        label,target=match.groups()
        if target.startswith('presentations/engineering-review-2026-10-15/'):
            return f'[{label}](README.md)'
        candidate=ROOT/'docs'/target.split('#')[0]
        if candidate.is_file():
            return f'[{label}](source-documents/docs/{target})'
        return match.group(0)
    guide=re.sub(r'\[([^\]]+)\]\(([^)]+)\)',local_guide_link,guide)
    (OUT/'learning-guide.md').write_text(guide)
    (OUT/'README.md').write_text('''# SpatialSense engineering review — 15 October 2026

Start with **SpatialSense-engineering-review.pptx** in PowerPoint. Use Slide Show,
then click a video poster to play. There are 28 slides: 26 core and two appendix
slides. Allow about 20 minutes, plus optional 2½-minute all-20 archival playback.
Speaker notes contain the explanation and source trail.

If your presentation software does not play embedded MP4s, open **index.html** in
a browser. It runs entirely offline; arrows switch slides and video controls play
the bundled MP4s. **SpatialSense-engineering-review.pdf** is a static handout.
**contact-sheet.jpg** is the slide overview. **learning-guide.md** is the full
beginner explanation, and **speaker-notes.md** is the narrative export.

The latest result is **27/28 simulated placements**, compared with **17/28** on
identical paired inputs. It is not real-hardware or production acceptance.
The archived 20-trial video represents an earlier **15/20** placement experiment
and uses 4× recorded-state playback. The two shorter videos compare a legacy
failed lift and a revised success on the same initial cube. No live inference
is performed by this package; current masks in videos are initial detections.

## Provenance and generation

source-inventory.json records the 42 original reviewed Markdown inputs and their
SHA-256 hashes. source-documents preserves those exact pre-update snapshots.
review-manifest.json traces the numeric input artifacts and videos.
verification.json records package and media checks. previews/ are Pillow layout
proofs, not screenshots rendered by Microsoft PowerPoint. The PDF is generated
from these proofs; its text is rasterized. Text, tables and diagrams in the PPTX
remain editable. No Office/LibreOffice renderer is installed, so native slideshow
rendering/playback still needs a check on the presentation computer.

Regenerate from the repository root using existing dependencies:

```sh
.venv-linux/bin/python scripts/build_project_presentation.py --inventory docs/presentations/engineering-review-2026-10-15/source-inventory.json
```

The local builder uses Python standard-library ZIP/XML and installed Pillow,
with FFmpeg for the archived poster. No packages, models or assets are downloaded.
Structural guidance: Microsoft Open XML presentation documentation and the
public python-pptx movie XML implementation (the python-pptx package is not used).

- https://learn.microsoft.com/en-us/office/open-xml/presentation/how-to-create-a-presentation-document-by-providing-a-file-name
- https://raw.githubusercontent.com/scanny/python-pptx/master/src/pptx/oxml/shapes/picture.py
- https://raw.githubusercontent.com/scanny/python-pptx/master/src/pptx/oxml/slide.py
''')
    numeric=[ROOT/'data/evaluation/summary.json',ROOT/'data/evaluation-corrected/summary.json',ROOT/'data/evaluation-combined/summary.json',ROOT/'data/evaluation-near-corrected/summary.json',RUN/'geometry-heldout-28-01/center-summary.json',RUN/'cube-grip-heldout-28-01/summary.json',RUN/'cube-grip-heldout-28-01/accuracy-summary.json']
    manifest={'as_of':'2026-10-15','scope':'Simulation prototype, not hardware acceptance','source_markdown_count':len(inventory),'numeric_sources':[{'path':str(p.relative_to(ROOT)),'sha256':sha(p)} for p in numeric],'videos':[{'source':str(Path(p).relative_to(ROOT)),'bundled':v,'sha256':sha(Path(p))} for p,v in movie_map.items()],'slides':[{'number':s.number,'title':s.title,'source':s.source} for s in deck.slides]}
    (OUT/'review-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    checks=validate(OUT/(NAME+'.pptx'))
    checks['source_snapshot_count']=len(inventory)
    checks['layout_proofs']=len(deck.slides)
    checks['native_office_rendering']='Not available; Pillow layout proofs and structural checks only'
    checks['media_checks']=[]
    for p in movie_map.values():
        target=OUT/p
        probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration:stream=codec_name,width,height','-of','json',str(target)]))
        subprocess.run(['ffmpeg','-v','error','-i',str(target),'-f','null','-'],check=True)
        checks['media_checks'].append({'path':p,'full_decode':'passed','probe':probe})
    protected=json.loads((ROOT/'data/near-expansion-audit/frozen_before.json').read_text())
    # The audit is stored as path->sha256; keep all frozen dataset/report inputs intact.
    if isinstance(protected,dict) and 'files' in protected:protected=protected['files']
    mismatches=[path for path,digest in protected.items() if not (ROOT/path).is_file() or sha(ROOT/path)!=digest]
    assert not mismatches, f'Protected files changed: {mismatches}'
    checks['protected_files_unchanged']=len(protected)
    historical=[item for item in inventory if item['path'].startswith('docs/') and item['path'] not in ('docs/checkpoint.md','docs/phase-02.md')]
    assert all(sha(ROOT/item['path'])==item['sha256'] for item in historical)
    checks['original_nonliving_docs_unchanged']=len(historical)
    checks['dependencies_installed']=False
    guide_links=re.findall(r'\]\(([^)]+)\)',(OUT/'learning-guide.md').read_text())
    assert all((OUT/link.split('#')[0]).exists() for link in guide_links if not link.startswith(('http:','https:','#')))
    checks['offline_guide_links_resolve']=True
    pdf=(OUT/(NAME+'.pdf')).read_bytes()
    assert pdf.startswith(b'%PDF-') and pdf.rstrip().endswith(b'%%EOF')
    assert len(re.findall(rb'/Type /Page\b',pdf))==len(deck.slides)
    checks['pdf_pages']=len(deck.slides)
    checks['output_sha256']={p.name:sha(p) for p in (OUT/(NAME+'.pptx'),OUT/(NAME+'.pdf'),OUT/'index.html',OUT/'learning-guide.md')}
    (OUT/'verification.json').write_text(json.dumps(checks,indent=2)+'\n')
    archive_path=OUT.parent/'SpatialSense-review-2026-10-15.zip'
    with zipfile.ZipFile(archive_path,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(OUT.parent))
    with zipfile.ZipFile(archive_path) as z:assert z.testzip() is None
    print(json.dumps({'slides':len(deck.slides),'pptx':str(OUT/(NAME+'.pptx')),'archive':str(archive_path),'checks':checks},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory',type=Path,required=True)
    args=parser.parse_args();build(args.inventory.resolve())
