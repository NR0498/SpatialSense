from pathlib import Path
import json
from perception.dataset_real275 import write_json,sha256,review
from scripts.expand_near_dataset import read_rows
root=Path("data/real275-near-additions")
items=[]
for r in read_rows(root):
    note="Box aligns with requested object. Cluttered tabletop with laptop, other objects and fiducial markers."
    if r["scene_id"]=="real275_scene_2_0214": note+=" Bottle touches the left image boundary."
    items.append(dict(scene_id=r["scene_id"],scene_type="hard",notes=note,image_sha256=sha256(root/r["image_path"])))
out=Path("data/near-expansion-audit/additions-review.json")
if out.exists(): raise FileExistsError(out)
write_json(out,dict(reviewed_by="assistant",method="All 10 targets viewed in full boxed previews before inference",items=items))
review(root,out)

