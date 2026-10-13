"""Read-only inspection of the actual local release before parser implementation."""
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.io import loadmat

root = Path("data/SUNRGBD")
for sensor in ("kv1", "kv2", "realsense", "xtion"):
    folder = root / sensor
    print(sensor, [p.name for p in sorted(folder.iterdir())[:5]])
    scene = next(folder.rglob("intrinsics.txt")).parent
    print("  scene:", scene, "contents:", [p.name for p in scene.iterdir()])
    print("  K:", np.loadtxt(scene / "intrinsics.txt").tolist())
path = root / "misc/SUNRGBDMeta2DBB_v2.mat"
mat = loadmat(path, simplify_cells=True)
for name, value in mat.items():
    if not name.startswith("__"):
        print("MAT variable:", name, "type:", type(value).__name__, "length:", len(value))
        entry = value[0]
        print("FIRST ENTRY:", repr(entry)[:7500])
        print("FIELD TYPES:", {k: (type(v).__name__, np.shape(v)) for k, v in entry.items()})
