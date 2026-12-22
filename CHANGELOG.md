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

## 2026-10-22 - Record measured 53 mm AprilTag scale

- User measured TAG36H11 ID3 black-square width and height as53mm; recorded0.053m.
- Stationary hand-eye capture defaults to the measured active target size, saves
  the resolved value, and requires explicit scale when switching marker identity.
- Added identity/invalid-length regression coverage:19 targeted tests pass.
- Updated setup guide, phase2, checkpoint and learning guide. Physical marker
  visibility, FK validation and hand-eye calibration remain pending; no motion.

# Change log

## 2026-10-22 - Select user's AprilTag TAG36H11 ID3

- Replaced the active physical calibration target with the user's TAG36H11 ID3
  in `calibration/handeye-marker.json`; actual black-square size stays null.
  The earlier generated ArUco ID7 packet remains an inactive alternative, with
  its nominal60mm explicitly not reused for this tag.
- Added dictionary-family resolution using existing OpenCV support:
  TAG36H11 maps to DICT_APRILTAG_36h11. Capture defaults to the active config,
  accepts explicit family/ID overrides and stores canonical dictionary names.
  No additional AprilTag package or SDK installation.
- Thirteen fiducial/marker/hand-eye tests passed, including synthetic ID3
  perspective detection/PnP, aliases/defaults and legacy ArUco compatibility.
  CLI help/import checks passed;442 frozen files unchanged. Updated setup
  guide, earlier packet README, phase-02, checkpoint and learn.md.
- Physical tag detection, measured scale and hand-eye remain unverified.
  No camera capture or robot motion. Next measure both outer black-square
  edges excluding white margin, then validate visibility/FK before pose capture.

## 2026-10-22 - Final camera mount confirmed; printable calibration marker

- User confirms the current camera position is final. Recorded confirmation
  and reference capture without passing physical extrinsics/depth/alignment
  checks or treating the earlier approximate60cm height as newly measured.
- Generated a known ArUco target rather than asking the user to identify one:
  DICT_4X4_50, ID7, nominal60mm black square and10mm white margin. Added A4
  PDF/SVG,254dpi marker-card PNG, metadata and print/mount instructions under
  `calibration/markers/aruco-4x4-50-id7-60mm/`. Physical printed edge stays null;
  print100%/Actual Size and measure both black edges, excluding white margin.
- Added reusable `calibration.make_marker` using existing OpenCV/Pillow only.
  Eight marker/hand-eye tests passed; generated PNG and rendered PDF both decode
  as ID7, A4 MediaBox/DPI verified and print layout visually reviewed.442 frozen
  files unchanged. Evidence: `data/robot/marker-preparation-20261022/`.
- Explained rigid mounting downstream of wrist roll, off the moving jaw, and
  that pickup objects do not need markers or manually entered sizes. Updated
  hardware/mount records, physical/camera guides, checkpoint, phase-02 and
  learn.md. No dependency installation, robot motion or new hardware capture.
  Next print/mount/measure the target, validate visibility/FK and proceed with
  physical calibration after the remaining tool/workspace checks.

## 2026-10-22 - Fix live viewer direct-file imports in VS Code

- Fixed `ModuleNotFoundError: control` when Run Python File launches
  `scripts/live_aurora930.py` by absolute path. Direct execution now adds
  its file-relative project root before project imports; module execution
  and the existing F5 configuration retain their normal behavior.
- No dependency installation, global PYTHONPATH or cwd change. Added subprocess
  regressions for direct launch from an unrelated directory without PYTHONPATH
  and module launch from the root. All16 camera-focused tests passed; direct
  `--help` also succeeded. These checks do not open USB or establish a new
  streaming/calibration result.
- Updated the live camera guide, checkpoint, phase-02 and learn.md. Next rerun
  the viewer using the same VS Code button, then resume physical calibration.

## 2026-10-22 - Connected follower/camera verified; matching calibration selected

- User connected hardware. The follower's stable5188 port returned six raw
  joint positions, but the older `my_follower_arm.json` did not match live
  calibration. Added read-only calibration audit and found the newer unnamed
  `None.json` exactly matched every motor's homing/range values. Preserved both
  originals; copied the matching bytes into project
  `calibration/lerobot/so_follower/so101_follower.json` and selected stable ID
  `so101_follower` in the active hardware profile. Follow-up audit confirmed
  normalized arm degrees/gripper percentage and zero device/file differences.
  No calibration, configuration, torque or target writes were performed.
- Fixed an additional lookup problem: perception HF_HOME also relocates
  LeRobot's default calibration cache. Motor calibration now has an explicit,
  project-relative directory independent of model weights. Calibration-file
  hashes bind joint/FK/hand-eye/workspace evidence. Unmatched raw diagnostics
  cannot enable motion or produce normalized angle observations.
- Camera initially failed USB enumeration with descriptor errors(-71). After
  user reseated the previously working direct cable, captured30 synchronized
  RGB-D pairs to `data/camera/aurora930/20261022-connected-baseline-02/`.
  Mean whole-image valid depth32.91%, central81x81ROI0.73%; device intrinsics
  unchanged and SDK-documented uint16mm conversion retained.
- Actual DINO/SAM inference on the new frame selected the red cube with0.8883
  confidence,91.40% valid mask depth and0.311m median optical Z. Camera view/table
  differs from October16; this is not a matched before/after or physical depth
  accuracy claim. Final mount confirmation, measured depth/alignment, marker
  dictionary/ID/edge length, tray/tool/FK/hand-eye and motion trials remain pending.
- Full suite217 passed (32 pipeline tests),442 frozen files unchanged. Saved
  calibration selection/provenance, initial/matching audits, fresh perception,
  test logs and connected-verification under `data/robot/implementation-20261022/`.
  Updated setup guide, hardware/camera guides, checkpoint, phase-02, README and
  learn.md. No dependencies installed, home-cache files changed or arm motion.

## 2026-10-22 - Prompt-driven SO-101 software; physical commissioning pending

- Implemented the approved single-pipeline direction: prompt to DINO/SAM,
  aligned metric RGB-D, unknown-size grasp proposals, calibrated robot-space
  planning and supervised LeRobot pick/place. Removed the planned SmolVLA
  comparison; VLA fine-tuning is deferred until physical failure evidence
  justifies it. No training, dependency installation or model download.
- Added `control.robot` commands for readiness, saved-frame inspection, FK,
  offline planning and explicitly enabled execution. The measured profile
  `calibration/so101-hardware.json` leaves unknown camera/TCP/tray/gripper/home
  parameters null. Physical evidence hashes and measurement signatures gate
  execution; changed base height invalidates hand-eye/workspace verification.
- Added opt-in `locate_object(return_mask=True)` to reuse actual SAM masks and
  inspect candidate ambiguity. Existing benchmark defaults/result schema stay
  unchanged. The new branch injects aligned depth, never monocular depth, and
  has no catalog dimension input. An initial cache lookup failed; found the
  existing project cache and made the robot CLI respect it/offline operation.
  Real CPU DINO/SAM inference on the saved mounted capture then succeeded:
  confidence0.7996, SAM quality0.9884,90.72% mask depth coverage, median0.636m Z.
  This is saved-image perception, not a physical depth-accuracy acceptance.
- Added support/silhouette-based grasp geometry and conservative rejection.
  Initial27-scene geometry fixtures exposed undersized openings for9/9 spheres;
  preserved that failure and fixed the matched cases using a supported
  silhouette-cone bound without shape/size priors. Fresh seed20261023 yielded
  proposals for4/9 cubes,7/9 spheres,8/9 cylinders; six opening-limit and two
  insufficient-point rejections. No accepted opening was undersized or had
  negative true per-side clearance. Mean accepted lateral TCP offsets were
  5.92/6.16/4.96mm. Oracle masks/exact transforms isolate geometry; these are
  not detector-generalization, grasp-contact or pick-success results. XYZ
  contact-reference offsets and clearance are preserved separately.
- Added isolated URDF FK/IK and interpolated collision checks for the robot,
  table/tray, visible occupancy and supported object bounds. Physical execution
  preserves existing calibration/PID/torque configuration, bounds commands,
  checks feedback/timeouts and follows synchronized checked joint-space paths.
  Jaw motion is checked at stationary arm poses. Gripper plateau indicates
  possible contact only; remaining paths are rechecked at measured held opening
  before lift. Visual lift/release checks and video review determine outcomes.
- Added a single-owner camera recorder with live RGB/depth plus labeled frozen
  acquisition mask/box/target panels, stage events and real capture timestamps.
  Automatic passes remain pending video adjudication. Pre-grasp recovery may
  clear the view/reobserve once; uncertain held objects require inspection.
- Added stationary physical ArUco/FK capture, measured-distance/ray-angle and
  controlled-edge checks,15-fit/5-heldout eye-to-hand validation and evidence
  adoption. Marker dictionary/ID/actual edge length are user-supplied. Added
  the72-scene single-pipeline manifest/review scorer with separate familiar,
  reserved-position and unseen-object groups, failure categories and intervals.
- Read-only host audit found no camera/arm controllers connected. Existing
  calibration ID is `my_follower_arm`; RTX3070 Laptop GPU8GiB is available.
  User has a marker (details forthcoming), tray not installed. No physical
  robot movement/new live capture or passed hardware calibration is claimed.
  The9/10 development milestone and72-scene physical validation remain pending.
- Full suite215 passed, including30 new tests; subsequent profile-invalidation
  regression and compile checks passed. The first full run hit the known frozen
  WSL SUNRGBD path; using `SPATIALSENSE_SUNRGBD_ROOT=<project>/data/SUNRGBD`
  resolved it without editing the manifest. Verified442 frozen files unchanged.
  Evidence, failed/revised geometry probes, source hashes, package versions,
  saved-frame outputs and remaining work: `data/robot/implementation-20261022/`.
- Updated README, phase-02, checkpoint and learn.md; added the full physical
  setup/run guide `docs/prompt-pick-place.md` and two no-motion VS Code launches.
  Historical phase-01, frozen datasets/reports and prior simulator results stay
  preserved. Next reconnect devices, complete measured camera/tool/tray checks,
  capture real hand-eye poses and perform supervised commissioning.

## 2026-10-16 - Unknown-object picking goal and tabletop base reference

- Clarified that object dimensions are optional accuracy-reference data, not
  a required user input for each requested pickup. Audited current code:
  aligned-depth localization has no mandatory size input; geometry-center
  fitting, simulator box checks and grip/release still use catalog shape/size.
  Existing simulator rates remain conditional on these priors; no universal
  picking behavior or new benchmark result is claimed.
- Recorded current base spacer0m (directly on tabletop), separately from a
  possible future platform up to0.01m. Documented actual-height recording and
  calibration/clearance updates if installed.
- Updated the live camera guide, phase-02, checkpoint and learn.md with the
  RGB-D visible-geometry/grasp-planning roadmap and unseen-object validation
  requirement. JSON validation and git diff whitespace checks passed. No
  dependencies installed, robot motion, algorithm changes or frozen artifacts
  modified.

## 2026-10-16 - Approximate mounted height and remaining measurement guide

- Recorded the user's approximate60cm camera-above-table measurement in
  `calibration/aurora930_mount_measurements.json`, with unspecified measurement
  reference and unknown offsets/angles/robot transform explicitly retained.
- Offline RANSAC/SVD fitting of the existing mounted tabletop depth estimates
  57.3cm perpendicular height;41,138/47,436 selected pixels lie within4mm of
  the plane. Saved method/settings/results as `table_height_consistency.json`
  beside the original capture. The roughly2.7cm difference is not certified
  sensor error: user height is approximate and its reference is unspecified.
- Updated the live camera guide, phase-02, checkpoint and learn.md with the
  distinction between vertical height, ray distance and optical-axis Z; next
  measurements are lens-to-target face distance, cube size and any robot-base
  spacer height. Manual mount angles are optional checks; real hand-eye will
  estimate camera-to-robot pose. Target-distance/physical-edge validation remain
  pending. JSON parsing and whitespace checks passed; no new hardware capture,
  dependency installation, robot motion or frozen artifact changes.

## 2026-10-16 - Mounted-camera baseline and USB connection diagnosis

- User reported installing the desired camera mount. Two RGB-D starts then
  failed at `SetMode: 139280`/`bulk_transfer failed -4`; kernel logs confirmed
  USB disconnect/re-enumeration. Permissions were valid and no competing
  camera process was running. User confirmed adding an extension cable/hub.
- After the user bypassed that connection chain with the previously working
  direct cable, the unchanged diagnostic captured30 matched RGB-D frames.
  Mean whole-image positive-depth coverage55.15% (range54.83–55.57%);
  saved centerROI92.10%; diagnostic red-cube RGB region91.52% with median
  SDK-reported depth0.636m. The connection chain is implicated; power/signal
  integrity were not separately isolated.
- Saved USB diagnosis/follow-up under
  `data/camera/aurora930/20261016T090759233757Z-mount-usb-check/`, and the
  mounted RGB-D/report plus an explicitly diagnostic HSV cube mask under
  `data/camera/aurora930/20261016T090901252009Z-rgbd-test/`. The cube mask
  is not a Grounding DINO/SAM localization result. No model accuracy or
  physical distance/alignment acceptance is inferred from these coverage values.
- Updated the camera guide, phase-02, checkpoint, README and learn.md. The
  user explicitly deferred mount-height and ruler-distance measurements;
  physical plane/edge checks and real hand-eye remain pending. No software
  dependency installation, robot motion or frozen-dataset/report change.

## 2026-10-16 - Camera mounting agreed before further coverage testing

- Set the next hardware step to establishing a rigid external camera mount
  before more depth tuning. Added provisional starting dimensions:60cm above
  tabletop,35cm horizontal offset from the pickup/drop center, aimed about60°
  downward. Derived the center distance (~69cm) and FOV (~75×51°) from the
  actual device intrinsics; these are guidance, not a measured final mount.
- Updated the live camera guide, phase-02, checkpoint and learn.md with live
  framing criteria and the sequence mount→depth/plane/edge checks→physical
  hand-eye→localization. Explained that mount changes require new hand-eye
  calibration while K remains tied to the unchanged imaging mode.
- No new camera captures, coverage improvement, robot motion or physical
  mounting/calibration is claimed for this planning/documentation step.

## 2026-10-16 - Live RGB-D viewer, matched-frame test and documented depth units

- Found the full mentor SDK under Downloads, including matching headers and
  the Aurora900 Series SDK User Guide. Its native library SHA-256 matches the
  project binary. The guide explicitly specifies uint16 millimeter depth in
  sections 4.3/6.1.3. Vendored headers/manual with source hashes; runtime checks
  the library/manual hashes before converting raw depth to float32 meters.
  Physical ruler verification was explicitly deferred by the user.
- Added a separately built native v2 bridge, preserving the original bridge
  and SDK binary. It enables vendor RGB-D alignment/RGB undistortion, checks
  configuration returns, copies only actual depth frames with buffer bounds,
  and exposes frame timestamps/indices, distortion and sensor calibration.
  Added `control.camera.aurora930.Aurora930.capture_rgbd()` for one SDK stream
  group; unequal sensor timestamps or indices reject the pair.
- Added `scripts.live_aurora930` with actual RGB, SDK-aligned depth, green/pink
  registration overlay, pixel unit readouts, snapshots and project-local session
  saves; added VS Code F5 launches. Added `scripts.test_aurora930_rgbd` to print
  raw dtype/samples, device RGB/depth K, optional physical-distance hypothesis
  checks and coverage, while preserving raw and converted depth plus metadata.
- A three-profile 20-pair experiment on the current cluttered desk measured
  mean positive depth: unaligned/default3.03%, aligned/default2.40%, aligned/
  noise-filter-off3.09%. Default filter retained; no useful coverage/accuracy
  improvement claimed and no depth holes filled. Saved all evidence under
  `data/camera/aurora930/20261016T074023338328Z-rgbd-test/`.
- Verified a real 45-frame GUI session at
  `data/camera/aurora930/20261016T083731805158Z-live/`, averaging6.67% valid
  depth in that later scene; recorded pairs had identical timestamps/indices.
  Raw samples included628→0.628m and545→0.545m, with physical distances not
  ruler-measured. Saved full device calibration in
  `calibration/aurora930_rgbd_sdk.json`.14 targeted tests pass.
- Updated [the live guide](docs/aurora-live-rgbd.md), previous camera guides,
  README, phase-02, checkpoint and learn.md. SDK alignment is enabled, but
  physical edge registration, optical-Z/plane and ruler checks remain pending;
  reports retain `ready_for_localization=false`. No packages were installed,
  no physical robot moved, and frozen datasets/reports/phase-01 were untouched.

## 2026-10-16 - Project-local Aurora930 capture storage

- Changed `scripts.capture_aurora930` so omitting `--output` saves each real
  capture in a unique UTC timestamp directory under `data/camera/aurora930/`.
  Explicit `--output` paths, including `/tmp`, still work and must be new.
  The existing `/data/` ignore rule prevents camera images and arrays from
  being added to Git; existing frozen datasets were untouched.
- Copied both earlier `/tmp` capture directories into this project under
  `imported-20261016-first/` and `imported-20261016-warmed/`, retaining the
  originals and verifying SHA-256 equality for all eight copied files.
- Verified a fresh real camera run without `--output`: it created
  `data/camera/aurora930/20261016T064151862176Z/` with RGB, depth, preview
  and intrinsics; valid depth was 10.7%. Six capture tests pass. Current camera
  storage totals about 4 MB with 249 GB free on the project SSD.
- Updated the capture guide, phase-02, checkpoint, README and learn.md. Next
  measure depth coverage and scale with a matte target at a known distance,
  then validate RGB-depth registration before physical localization.

## 2026-10-16 - First real Aurora930 capture and warm-up diagnosis

- The user installed the scoped USB rule and ran the camera capture command.
  The physical Deptrum Aurora930 opened and reported separate 640×400 RGB and
  depth/IR intrinsics. Preserved these unit-specific values in
  `calibration/aurora930_device_intrinsics.json` and saved the original RGB-D
  pair under `/tmp/aurora930-first-capture/`.
- Inspected the actual RGB and raw-grid depth. The first photo was dark
  (22.1/255 mean brightness) and 10.8% of depth pixels were valid. Across
  20 live frames, RGB auto-exposure stabilized near 127/255 after about three
  frames, while depth coverage remained around 10–12%. Updated the capture
  command to discard ten initial frames and warn about sparse depth. A second
  real capture at `/tmp/aurora930-warm-20261016-01/` has a clear RGB photo but
  only 9.1% valid depth; median valid depth is 0.27 m under the unverified
  millimeter assumption. Five capture tests pass.
- Updated the native-bridge guide, phase-02, checkpoint, README and learn.md.
  Next use a measured matte target around 0.5–0.8 m away to check depth
  coverage and scale, then obtain/register RGB-depth geometry before using
  measured depth in `locate_object`. No real robot movement or hand-eye
  calibration occurred; frozen datasets/reports/phase-01 were untouched.

## 2026-10-16 - Mentor-provided Deptrum native bridge prepared for Aurora930 capture

- Inspected `deptrum_stream_aurora900/`: the version 1.1.19 x86-64 native
  library, precompiled C++ bridge and Python ctypes wrapper load on this host.
  The supplied build script refers to missing headers/old paths and was not
  run; no ROS process or Python package installation is required for the first
  RGB/depth/intrinsics capture.
- Corrected the wrapper's native-library path, retained separate device RGB
  and IR/depth intrinsic sets, and removed its silent real-to-synthetic
  fallback. Added `scripts/capture_aurora930.py` to save a real RGB photograph,
  raw-grid depth array/preview and intrinsic metadata, refusing missing USB
  access, invalid frames or absent depth. Added a USB-ID-scoped udev rule for
  camera `3251:1930` and five passing offline tests.
- Host USB sees the Aurora930, but `/dev/bus/usb/003/005` is `root:root` mode
  `0664`, so this login cannot write; the SDK enumerated zero devices. Sudo
  requires interactive authentication, leaving rule installation/replug to
  the user. **No measured intrinsics or real photo was captured.** The bridge
  disables RGB-depth alignment and its assumed millimeter scale remains to be
  validated before injecting depth into perception.
- Added the [capture and USB-access guide](docs/aurora-native-bridge.md),
  corrected the earlier SDK investigation, and updated phase-02, checkpoint,
  README and learn.md. Frozen datasets, reports and phase-01 are unchanged.

## 2026-10-16 - Aurora930 product-page and support download audit

- Inspected the Aurora930 Pro product page separately from its manual. The
  page advertises an SDK but exposes no Downloads/Resources/Firmware tab or
  direct SDK/`deptrum-stream` archive; its camera guide link returns to the
  same manual. The named Deptrum driver tarball and stream directory occur
  only in the ROS setup chapter, which describes a supplied package directory.
- Checked Hiwonder's support/download center, PC software catalog, contact
  page, and warranty instructions. No public Aurora Python SDK or documented
  registration unlock was found. The after-sale route is
  `support@hiwonder.com` or the contact form; Hiwonder asks for an order number
  for technical support. No message was sent and no software was installed.
- Updated the investigation and learning guide with sources and the distinction
  between an advertised SDK, a ROS source archive, and a verified standalone
  Python package. Next obtain the specific SDK archive/link from the vendor.

## 2026-10-16 - Aurora930 Pro standalone Python SDK source check

- Checked Hiwonder's Aurora930 Pro manual index, Windows chapter and Appendix.
  The manual has no standalone Python SDK section, package name, install
  command, or example for RGB/depth/intrinsics, although Hiwonder's product
  page says standalone Python support exists and links to that manual.
- Confirmed this checkout has `.venv-linux` and `lerobot/.venv` Python 3.12
  virtual environments; no conda or mamba executable/environment was found.
  The camera is not connected. No SDK was installed, because no verified
  Aurora930-compatible package or vendor example was available. In particular,
  Orbbec's `pyorbbecsdk2` must not be assumed to support the Deptrum device.
- Added [the source and next-step record](docs/aurora-python-sdk-investigation.md)
  and updated phase-02 and learn.md. The next action is to obtain the camera's
  official standalone Python SDK archive/URL from Hiwonder or Deptrum, inspect
  its supported environment and example, then install and validate it on the
  connected camera. Frozen datasets, reports, and phase-01 were untouched.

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


## 2026-10-13 — Multi-object identity selection benchmark

- Added generic cube/sphere spawning with matching collision geometry and table/
  input validation. Existing cube callers unchanged.
- Added control/sim/selection_sweep.py:20 seeded randomized sets of2–4 objects,
  unique red cube plus color/shape distractors; direct real locate_object calls
  with aligned metric depth and grasp-center. DINO receives `the red cube.`;
  thresholds remain0.35/0.25. No detector/localize rewrite or oracle inputs.
- Result: 20/20 correct, 0/20 wrong-object selections, 0/20 no accepted detections. Raw pipeline statuses,
  all candidates/confidences, SAM mask/body-ID overlaps and visible pixel counts
  saved. Identity uses mask association, independent of calibration/placement.
  No physical grasp is claimed by a wrong-object-selection label.
- Evidence:control/sim/runs/multi-object-selection-01; annotated HTML gallery,
  20-row CSV, RGB-D/body masks, raw JSON, source/manifest/provenance and verification.
- Validation:151 tests passed;20 saved identities independently rescored; minimum
  mask purity 0.959, IoU 0.957; no ambiguous association ties.
  All442 frozen hashes match; perception source hashes unchanged. No installs.
- Updated README, checkpoint, phase-02, learn.md and multi-object-selection guide.
  Placement baseline remains15/20. Next test absent targets, alternative queries,
  occlusion and lighting as separate identity experiments.


## 2026-10-13 — Per-shape grasp-center errors and matched material experiment

- Extended spawn_object with cylinder geometry; added72-trial shape_material_sweep:
  35mm cube,35mm sphere,35×35mm cylinder and50mm cube at the same18 supported
  positions/heights. Separate XYZ/exact-transform/calibration results per shape.
- Correct target counts17/18,17/18,15/18,18/18; mean calibrated center errors
  1.438,1.514,1.547,1.931cm. Cylinder additionally rejects pedestal-inclusive
  detections atP15/P17. No threshold retuning or dropped failure rows.
- Added ideal-visible-mask/exact-transform diagnostic; common15-case residuals
  1.120,1.213,1.232,1.591cm expose geometry/size-dependent target definition.
  Oracle masks are scoring only and never supplied to locate_object/control.
- Added procedural wood grain and matte plastic PNGs plus PyBullet texture loading,
  low-specular material application and warm ambient lighting. Nine-light RGB
  averaging approximates softer shadows; this is not a PBR/path-traced renderer.
  Appearance is opt-in, preserving default scene and historical artifacts.
- Six paired appearance cases preserve poses and bitwise metric depth. Five
  previously passing cases remain correct; P14 stays rejected. Same-runtime
  valid-pair confidence deltas range-0.02325 to+0.03435, mean+0.00390. Saved-flat
  scores are also retained; rejected P14-box confidence excluded from cube mean.
- Evidence control/sim/runs/shape-material-01: per-shape CSV/summary, common-case
  summary, raw RGB-D/masks, visual-pair CSVs/images, HTML gallery and provenance.
  Updated README, checkpoint, phase-02, learn.md and shape-material guide.
- Validation:153 tests pass; all18 flat cube RGB-D reconstructions match originals;
  all6 material-pair depths identical; all442 frozen hashes unchanged. No installs.
  Next develop geometry-aware target estimation and evaluate broader held-out
  visual variation, keeping previous selection/placement baselines separate.

## 2026-10-15 — Geometry-aware centers and 28 held-out mixed-object trials

- Added downstream known-primitive center estimation using real SAM masks, aligned
  metric depth and robust SciPy surface fitting. Existing locate_object behavior
  remains unchanged. Explicit known dimensions/upright-axis priors; no simulator
  true center or ID mask enters fitting/control. Added quality/conditioning gates.
- Added geometry_pick: eight separate development cases followed by 28 unique
  randomized held-out positions, random colors, seven each of 35 mm cube, sphere,
  cylinder and 50 mm cube. Source hashes frozen before evaluation; no retuning.
- All 28 paired center estimates improved. Per-shape mean error old → new (cm):
  cube35 1.463 → 0.610; sphere35 1.583 → 0.558; cylinder35 1.567 → 0.698;
  cube50 1.903 → 0.614. Exact-final-transform diagnostics: 0.245–0.305 cm.
- Sustained lifts: 23/28 (82.1%), with 0 perception, 3 calibration/reach and
  2 mechanics failures. Full placements: 16/28 (57.1%), with 0 perception,
  4 calibration/reach and 8 mechanics failures. Per-shape placements respectively
  2/7, 7/7, 7/7 and 0/7. No pooling with older cube-only benchmarks.
- Audited failures: three lift IK rejections, one transfer IK rejection, two
  failed large-cube holds, and six stable releases missing XY tolerance by final
  errors of 2.54–7.19 cm. The categories identify stages, not isolated causes.
- Saved raw RGB-D/masks, fits, signed XYZ errors, plans, contact/state traces,
  settle checks, all-scene gallery, failure audit and verification under
  control/sim/runs/geometry-heldout-28-01/. Updated README, checkpoint, phase-02,
  learn.md and docs/geometry-aware-heldout.md with methods, commands and limits.
- Validation: 162 tests passed; executed holds/settles independently rescored;
  source hashes and seeded/disjoint positions verified; 442 frozen files unchanged.
  No dependencies installed. Next investigate cube engagement, transfer/release
  displacement and reach on separate development scenes, then a fresh held-out
  evaluation; preserve this run as evidence.

## 2026-10-15 — Live randomized pick-and-place video demo

- Added control/sim/random_demo.py, reusing the 28-case evaluation's real
  aligned-depth localization, SAM mask, known-geometry fit, solved hand-eye,
  bounded IK and physical Arm controller. Frozen benchmark sources unchanged.
- New entropy-backed scenes randomize catalog geometry, color and continuous
  pickup XY; independent drop XY is4–10cm away in the same patch. Default runs
  exclude the previous geometric shape using a latest-demo state file. Explicit
  seeds reproduce scenarios; --episodes runs several fresh scenes. No retries
  or success filtering, and no addition to the held-out benchmark denominator.
- Four-panel1280×1100 dashboard shows live fixed RGB, arm overview, optical-Z
  depth heatmap/grid and enlarged actual DINO/SAM acquisition. The segmentation
  panel is explicitly frozen; no continuous tracking claim. Pink pickup and cyan
  drop/tolerance markers are presentation overlays that never enter inference.
- Tkinter main-thread display receives frames/status from a simulation worker.
  FFmpeg records H.264 MP4s automatically; headless mode,5/10/20FPS and optional
  numeric grid controls supported. Video observes existing samples without
  changing240Hz physics or scorer inputs. Failures and partial runs are retained.
- Added VS Code F5 launch configuration: SO-101: Random pick-and-place video.
  Updated README/current status, checkpoint, phase-02, learn.md and new
  docs/random-pick-place-demo.md with commands, technologies, assumptions and
  examples. Each run saves seed/scenarios, source/calibration hashes, RGB-D,
  available mask, calibrated targets, plans, physical traces and outcomes.
- Functional video checks: seed1 blue sphere completes placement,1.15cm maximum
  settled XY error,25.7s/257frames; seed0 large cube visibly fails lift hold,
  14.4s/144frames. Both1280×1100 H.26410FPS videos decode fully. Independent
  physical rescoring and source checks pass; evidence in random-demo-validation-01
  and -02. These checks are not a new manipulation success-rate benchmark.
- Validation:166 tests pass; depth/randomization/overlay/sampling contracts tested;
  all442 frozen hashes and benchmark controller/estimator hashes unchanged.
  Desktop imports/config checked; end-to-end video verified headlessly. No
  dependencies installed. Next investigate cube engagement/transfer slip/release
  on separate development scenes, then freeze and independently validate fixes.

## 2026-10-15 — Correct cube jaw collisions and improve controlled release

- Diagnosed development grasp/transfer/release drift. Independent triangle-distance
  audit finds fixed-jaw contacts9.37/11.91mm from official STL surfaces, consistent
  with convex-hull bridging; corrected compound-model distances1.63/1.63mm.
  Added reproducible contact_audit and distance/rigid-invariance tests.
- Added build_gripper_collision using installed PyBullet V-HACD (resolution500000,
  concavity0.001), producing11 fixed-jaw and8 moving-jaw convex pieces. Portable
  derived URDF, original license and provenance under assets/gripper-collision.
  Vendor meshes/URDF, visuals, inertias, joint limits and mounting preserved.
  GripperScene opts in; original TabletopScene and benchmark controller unchanged.
- Added shared grasp_control: wider1.30rad opening, cube grasp TCP Z offset-5mm,
  explicit development-chosen held-object/TCP X model31mm-size/2, known-table
  release TCP height+half-size+4mm, gradual1.5s opening/0.5s hold and4mm fixed-jaw
  clearance before retreat. Other shapes retain prior control with corrected
  collisions. No force/friction/mass increases, added pads, object attachments,
  motion teleports or true-object-pose feedback in commands.
- Preserved48 native/compound candidate probes, including failures; final eight
  development scenes improve4/8→8/8. Froze source/model/calibration hashes before
  paired seed2026101504 evaluation at28 fresh random mixed-object positions.
  Actual legacy DINO/SAM reused only after bitwise revised acquisition equality.
- Held-out full placements17/28→27/28 (60.7%→96.4%); sustained lifts19/28→27/28.
  Full-loop failures legacy0 perception/5 reach/6 mechanics; revised0/1/0.
  Small cube4/7→7/7, large cube0/7→6/7, sphere7/7→7/7, cylinder6/7→7/7.
- Matched five small-cube placement XY mean23.11→2.94mm. Revised all-executed
  small-cube mean3.46mm(n=7), large-cube2.85mm(n=6). No legacy large-cube placement
  executed, so no paired error mean is claimed. Sphere mean error slightly worse
  while retaining7/7 success. G12 remains lift-IK rejected at5.814mm vs5mm gate.
- Added grip_evaluate/grip_report: paired raw evidence, signed XYZ CSV, stage
  drift audit, per-shape accuracy with denominators, gallery and verification.
  Model correction plus controller change is explicit; no hardware claim or
  overwriting the prior28-trial benchmark. Evidence: cube-grip-heldout-28-01.
- Live random_demo/F5 now shares the refined controller. New seed0 large-cube
  recording completes placement withinabout0.5mm; RGB-D, DINO result and SAM mask
  exactly match its preserved failed recording.30s/150frames,1280×1100 H.2645FPS,
  full decode/rescoring/source checks pass. Evidence: cube-grip-demo-01.
- Updated README, checkpoint, phase-02, learn.md, live demo guide and new
  docs/cube-grip-improvement.md with diagnosis, sources, commands and limitations.
- Validation:171 tests pass; all28 RGB-D/mask pairs equal; all executed holds and
  placements independently rescored; source/model freeze and seed/disjointness
  verified;442 frozen files and original benchmark sources unchanged. No
  dependencies installed. Next investigate remaining IK trajectories on new
  development scenes, then validate rotations, masses, sensor noise and measured
  hardware table/jaw behavior with another frozen independent evaluation.

## 2026-10-15 - Complete project learning guide and engineering presentation

- Reviewed all39 existing docs Markdown files against CHANGELOG, README, learn
  and saved numeric/demo artifacts; preserved42 exact pre-update input snapshots
  with SHA-256 provenance. Added docs/project-learning-and-presentation-guide.md:
  24 ordered beginner explanations covering what, why, technologies, logic,
  alternatives, results, glossary, session narrative, engineer questions and
  next steps. Its source coverage table accounts for every original docs file.
- Reconciled historical versus current status, reference/metric definitions,
  P14's corrected height trio, depth versus calibration error, initial mask
  versus live tracking, and differing benchmark denominators. Latest paired
  simulator placement17/28→27/28 is separate from older16/28 and15/20 experiments;
  real Aurora calibration, hardware operation and production acceptance remain
  pending. No benchmarks or physical evaluations were rerun for this task.
- Added docs/presentations/engineering-review-2026-10-15/:28 editable widescreen
  PowerPoint slides with speaker notes/source footers, three embedded saved
  success/failure videos,28-page static PDF, offline HTML slide/video viewer,
  slide proofs/contact sheet, portable learning guide and evidence manifest.
  Portable ZIP: docs/presentations/SpatialSense-review-2026-10-15.zip.
  About20-minute core presentation plus optional2.5-minute archival20-trial clip.
- Added scripts/presentation_ooxml.py and scripts/build_project_presentation.py
  using standard-library ZIP/XML, installed Pillow and FFmpeg; no dependencies
  installed or remote asset/model downloads. PPTX text/shapes/tables are editable;
  PDF is rasterized from layout proofs. Updated README, phase-02, checkpoint and
  learn.md with entry points, build/run instructions and interpretation guidance.
- Validation:28 slides/28 notes,547 editable text runs,3 embedded video shapes;
  ZIP integrity, all XML/internal relationships, text bounds,28 PDF pages and
  portable guide links checked. All three H.264 movies fully decode. Visually
  reviewed slide contact sheet and detailed result/demo proofs.442 protected
  phase-one files and37 original nonliving docs unchanged, including phase-01.
  Native PowerPoint/LibreOffice rendering is unavailable here: check slideshow
  layout/playback on the presentation computer; offline viewer/MP4s are fallback.
- Next: present the evidence and agree engineering acceptance criteria; investigate
  remaining reach paths on new development scenes, then validate actual Aurora
  depth/intrinsics/alignment and hardware calibration when connected.

## 2026-10-15 - Existing-work comparison and research direction

- Compared the actual simulator/perception stack with primary sources for
  Grounded SAM (including its 3D-box example), CLIPort, VoxPoser, OK-Robot,
  ConceptGraphs, FoundationPose and recent RGB-D language-guided grasping.
  Documented why Grounding DINO + SAM + aligned depth is an established
  perception pattern; this project currently extends it as a measured simulated
  manipulation integration, not a proven new algorithm or hardware result.
- Added docs/novelty-and-research-direction.md with beginner camera geometry,
  a direct layer-by-layer depth-camera comparison, known overlap, current
  evidence/limits, relevant prior work, and a falsifiable proposal: selective
  action, re-observation and failure attribution under one external fixed camera
  and a low-cost arm. The broad ideas of uncertainty, active perception and
  closed-loop recovery already exist; a narrower contribution remains to be
  designed and tested. Included P14 own-arm occlusion as the first experiment,
  fair baselines, success/coverage and false-action measures, and alternative
  benchmark or sim-to-real diagnostic directions.
- Linked the review from README and living phase-02; added its reasoning,
  technologies and experiment guide to learn.md. Checked local documentation
  links. No model evaluation, hardware test or dependency installation was done
  for this research review; frozen datasets, reports and phase-01 were untouched.
- Next: freeze a new held-out occlusion/re-observation benchmark, implement a
  minimal clear-arm/reacquire policy, and compare matched trials against current
  always-act and confidence-only behavior. Later measure Aurora intrinsics,
  depth noise and real-hardware outcomes when the camera and robot are available.

## 2026-10-15 - SO-101 follower USB identification and joint-read script

- Inspected host USB and serial devices. With the leader's USB unplugged and
  follower still connected, conclusively identified follower board serial
  `5AE7045188` (QinHeng `1a86:55d3`) at `/dev/ttyACM0`; stable path is
  `/dev/serial/by-id/usb-1a86_USB_Single_Serial_5AE7045188-if00`. Only one
  USB serial board was visible during the first both-connected inspection, so
  leader enumeration should be checked separately after it is reconnected.
- Added `scripts/test_so101_follower_connection.py` using the installed
  LeRobot 0.6.1 `SO101Follower`/`SO101FollowerConfig` aliases. It lists USB
  ports, requires the explicit follower path, connects without calibration,
  reads six `Present_Position` values, and prints calibrated observation angles
  when the selected LeRobot calibration ID already matches. Its read-only
  subclass skips connect-time motor configuration and torque-changing
  disconnect; it never sends a target/action command.
- Added `docs/so101-hardware-connection.md` with device evidence, exact run
  command, interpretation, LeRobot API notes, and the permission fix. Updated
  README, phase-02, checkpoint and learn.md with technology/logic and the
  hardware/simulator boundary. No Python packages were installed.
- Verified script syntax, USB-listing on host, nonexistent-port handling and
  documentation links. The actual motor read cannot run yet: device is
  `root:dialout` with `rw-rw----` and this login has no `dialout` membership.
  The attempted run stopped at its permission precheck before opening the port.
  User must add their account to `dialout` and start a new login session; then
  rerun the script and record actual joint readings. No physical motion or
  hardware calibration was performed; frozen datasets/reports remain unchanged.
