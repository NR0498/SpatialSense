"""Download official pretrained weights; no dataset download or inference."""
import torch
from perception.runtime import _load, MODEL_IDS

print("CUDA available:", torch.cuda.is_available(), flush=True)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
for kind in MODEL_IDS:
    print("Caching", kind, flush=True)
    processor, model = _load(kind)
    print("Cached", kind, "revision", model.config._commit_hash, flush=True)
    del processor, model
