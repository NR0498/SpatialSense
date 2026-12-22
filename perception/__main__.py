"""Run: python -m perception IMAGE QUERY --intrinsics path/to/intrinsics.txt."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .localize import locate_object
from .geometry import validate_intrinsics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("query")
    parser.add_argument("--intrinsics", type=Path, required=True)
    parser.add_argument("--pixel-origin", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    with Image.open(args.image) as source:
        image = np.asarray(source.convert("RGB"))
    intrinsics = validate_intrinsics(np.loadtxt(args.intrinsics))
    intrinsics["pixel_origin"] = args.pixel_origin
    print(json.dumps(locate_object(image, args.query, intrinsics=intrinsics),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
