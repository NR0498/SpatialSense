"""One-time enrichment of already staged annotations; no depth conversion is repeated."""
import json
from pathlib import Path
import numpy as np
from dataset_build import annotate_box_depths, dump_json

path = Path("data/sunrgbd-preview/manifest.json")
manifest = json.loads(path.read_text())
for record in manifest["records"]:
    depth = np.load(path.parent / record["depth_path"], allow_pickle=False)
    annotate_box_depths(record["boxes"], depth)
dump_json(path, manifest)
print("Added depth references to every annotated box in the staged scenes.")
