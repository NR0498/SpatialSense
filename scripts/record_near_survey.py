from pathlib import Path
import json
from perception.dataset_real275 import write_json,sha256
from scripts.expand_near_dataset import AUDIT,cached
manifest=json.loads((AUDIT/"survey/manifest.json").read_text())
frames={}
for page in manifest:
    for frame in page["frames"]:
        scene=frame.split("/")[0]
        details={"scene_1":"Laptop, cameras/cup/can and multiple calibration markers crowd the tabletop.",
                 "scene_2":"Laptop, camera, bottle, cup/can and markers remain visible around the tabletop.",
                 "scene_3":"Laptop, camera, bowl/cup and cylindrical objects share the marked tabletop.",
                 "scene_5":"Laptop, cameras, boxes, containers and markers crowd the counter."}[scene]
        frames[frame]=dict(scene_type="hard",notes=details,review_page=page["page"])
if (AUDIT/"difficulty-survey.json").exists(): raise FileExistsError("Existing survey is preserved")
write_json(AUDIT/"difficulty-survey.json",dict(
    reviewed_by="assistant",reviewed_before_inference=True,
    method="Visual census of all 16 contact sheets (200x150 thumbnails per frame); all seven provisional-normal targets also viewed at 640x480. Selected additions receive separate full preview review.",
    rubric="Same checkpoint-05 scene-level definition: hard for visibly cluttered tabletop or target occlusion/cropping; normal requires a sparse, uncluttered view. Clear target visibility alone does not make a cluttered scene normal.",
    near_candidate_targets=1667,unique_near_frames=len(frames),
    normal_targets_found=0,normal_frames_found=0,hard_targets_found=1667,
    provisional_normal_targets=7,provisional_normal_after_visual_review=0,
    limitation="Single-reviewer subjective scene labels; no near-normal REAL275 control found. This does not remove the distance/clutter confound.",
    page_sha256={p["page"]:sha256(AUDIT/"survey"/p["page"]) for p in manifest},frames=frames))
