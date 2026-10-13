"""Inspect local REAL275 files and one actual GT pickle before writing a parser."""
from pathlib import Path
import pickle
import numpy as np
from PIL import Image

root = Path("data/real_test")
gt_root = Path("data/gts/real_test")
print("Actual image root:", root, flush=True)
for scene in sorted(root.iterdir()):
    if scene.is_dir():
        frames = sorted(scene.glob("*_color.png"))
        print(scene.name, "frames:", len(frames), "sample:", [p.name for p in sorted(scene.iterdir())[:6]], flush=True)
sample = sorted(root.glob("scene_*/*_color.png"))[0]
base = sample.name.removesuffix("_color.png")
print("Frame companions:", [p.name for p in sorted(sample.parent.glob(base + "_*"))], flush=True)
print("Metadata:", (sample.parent / (base + "_meta.txt")).read_text(), flush=True)
pkl_path = gt_root / f"results_real_test_{sample.parent.name}_{base}.pkl"
with pkl_path.open("rb") as stream:
    gt = pickle.load(stream, encoding="latin1")
print("GT file:", pkl_path, "keys:", list(gt), flush=True)
for key, value in gt.items():
    array = np.asarray(value)
    print(key, "type:", type(value).__name__, "shape:", array.shape, "dtype:", array.dtype,
          "values:", repr(value)[:1600], flush=True)
for suffix in ("color", "depth", "mask"):
    with Image.open(sample.parent / (base + "_" + suffix + ".png")) as image:
        array = np.asarray(image)
        print(suffix, "PIL mode:", image.mode, "shape:", array.shape, "dtype:", array.dtype,
              "range:", (int(array.min()), int(array.max())), flush=True)
        if suffix == "mask":
            print("Mask per-channel unique IDs:", [np.unique(array[..., c]).tolist() for c in range(array.shape[2])] if array.ndim == 3 else np.unique(array).tolist(), flush=True)
