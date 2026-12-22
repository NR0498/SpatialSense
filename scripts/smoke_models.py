"""Opt-in real GPU integration check; does not run the benchmark or use GT depth."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch

from perception import locate_object
from perception.runtime import model_manifest

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--preview", type=Path, default=Path("data/sunrgbd-preview"))
parser.add_argument("--index", type=int, default=0)
args = parser.parse_args()
manifest = json.loads((args.preview / "manifest.json").read_text(encoding="utf-8"))
record = manifest["records"][args.index]
with Image.open(args.preview / record["image_path"]) as source:
    image = np.asarray(source.convert("RGB"))
if not torch.cuda.is_available():
    raise RuntimeError("This integration check requires the agreed CUDA environment")
torch.cuda.reset_peak_memory_stats()
start = time.perf_counter()
result = locate_object(image, record["object_category"], intrinsics=record["intrinsics"])
elapsed = time.perf_counter() - start
report = {"scene_id": record["scene_id"], "result": result, "models": model_manifest(),
          "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
          "elapsed_seconds_including_load": elapsed,
          "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()}
output = Path("data/smoke-result.json")
output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
print(json.dumps(report, indent=2))
if result["status"] != "ok" or set(report["models"]) != {"depth", "detect", "segment"}:
    raise SystemExit("Smoke test did not exercise a complete successful localization; inspect result.")
