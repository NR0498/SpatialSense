from pathlib import Path
from collections import Counter
import json,csv
from perception.dataset_real275 import sha256,write_json
out=Path("data/near-expansion-audit")
out.mkdir(exist_ok=False)
roots=["data/sunrgbd-preview","data/sunrgbd-processed","data/real275-processed","data/combined-processed","data/evaluation","data/evaluation-corrected","data/evaluation-combined","docs"]
frozen={str(p):sha256(p) for root in roots for p in Path(root).rglob("*") if p.is_file()}
write_json(out/"frozen_before.json",frozen)
c=json.loads(Path("data/real275-processed/candidates.json").read_text())
near=[r for r in c if r["true_distance_m"]<1]
frames={r["source_frame"] for r in near}
print("Near candidates",len(near),"unique frames",len(frames))
print("By scene",dict(Counter(r["source_frame"].split("/")[0] for r in near)))
print("By category",dict(Counter(r["object_category"] for r in near)))
print("Heuristic",dict(Counter(r["scene_type"] for r in near)))
old=json.loads(Path("data/evaluation-corrected/scale_factors.json").read_text())
print("Prior calibration distances",[(r["scene_id"],r["reference_distance_m"]) for r in old["calibration_samples"]])

