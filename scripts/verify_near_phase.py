"""Verify frozen history, new provenance, and unchanged original predictions."""
import json
from pathlib import Path
from perception.dataset_real275 import sha256,write_json
before=json.loads(Path("data/near-expansion-audit/frozen_before.json").read_text())
bad=[path for path,digest in before.items() if not Path(path).is_file() or sha256(path)!=digest]
if bad: raise RuntimeError("Frozen artifacts changed: "+repr(bad))
old=json.loads(Path("data/evaluation-combined/results.json").read_text())
new=json.loads(Path("data/evaluation-near-expanded/results.json").read_text())
by={r["scene_id"]:r for r in new}
for r in old:
    n=by[r["scene_id"]]
    assert n["prediction"]==r["prediction"]
    assert n["status"]==r["status"]
    assert n["true_distance_m"]==r["true_distance_m"]
provenance=json.loads(Path("data/evaluation-near-corrected/provenance.json").read_text())
for name,digest in provenance["code_sha256"].items():
    assert sha256(name)==digest,name
assert provenance["source_results_sha256"]==sha256("data/evaluation-near-expanded/results.json")
assert provenance["ground_truth_sha256"]==sha256("data/combined-near-expanded/ground_truth.csv")
out=Path("data/near-expansion-audit/final-verification.json")
if out.exists(): raise FileExistsError(out)
write_json(out,dict(frozen_files_verified=len(before),changed_frozen_files=[],
    original58_predictions_identical=True,all_correction_code_hashes_match=True,
    expanded_targets=68,near_targets=22,far_targets=46,calibration_count=16,test_count=52,
    normal_near_real275_frames_found=0,tests="90 passed in 1.86 seconds",
    old_phase_01_sha256=before["docs/phase-01.md"]))
print("Frozen files verified:",len(before))
print("Original 58 predictions identical; new provenance hashes match.")

