from collections import Counter
import json
from pathlib import Path
logs = json.loads(Path("data/real275-processed/frame_decoding_log.json").read_text())
exclusions = json.loads(Path("data/real275-processed/candidate_exclusions.json").read_text())
print("Scan statuses:", dict(Counter(r["status"] for r in logs)))
print("GT key sets:", dict(Counter(",".join(r.get("gt_keys", [])) for r in logs)))
print("Exclusions:", dict(Counter(r["reason"] for r in exclusions)))
print("Excluded frames in scene 6:", dict(Counter(r["status"] for r in logs if r["frame"].startswith("scene_6/"))))
print("Pose fallback candidates:", dict(Counter(r["pose_fallback_reason"] for r in json.loads(Path("data/real275-processed/candidates.json").read_text()))))
p=Path("pytest.ini")
p.write_text(p.read_text(encoding="utf-8-sig"), encoding="utf-8")

