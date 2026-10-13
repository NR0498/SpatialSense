"""Local integration validation; skips cleanly on machines without staged data."""
import json
import os
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
from perception.geometry import box_mask, depth_statistics

STAGE = Path(__file__).resolve().parents[1] / "data/sunrgbd-preview"


@pytest.mark.skipif(not (STAGE / "manifest.json").is_file(), reason="Local staged dataset unavailable")
def test_staged_scene_alignment_and_references():
    manifest = json.loads((STAGE / "manifest.json").read_text())
    records = manifest["records"]
    # The frozen manifest retains the original capture/export location. An explicit
    # runtime override relocates this checkout without rewriting that provenance.
    raw_root = Path(os.environ.get("SPATIALSENSE_SUNRGBD_ROOT", manifest["raw_root"]))
    assert raw_root.is_dir(), (
        f"Raw SUNRGBD root unavailable: {raw_root}. Set SPATIALSENSE_SUNRGBD_ROOT "
        "to this machine's data/SUNRGBD directory; keep the manifest unchanged."
    )
    assert 30 <= len(records) <= 50
    assert len({r["scene_id"] for r in records}) == len(records)
    assert len({r["sensor_type"] for r in records}) >= 2
    for record in records:
        with Image.open(STAGE / record["image_path"]) as image:
            shape = (image.height, image.width)
        depth = np.load(STAGE / record["depth_path"], allow_pickle=False)
        assert depth.shape == shape
        assert depth.dtype == np.float32
        raw_k = np.loadtxt(raw_root / record["source_scene"] / "intrinsics.txt")
        k = record["intrinsics"]
        np.testing.assert_allclose([k["fx"], k["fy"], k["cx"], k["cy"]],
                                   raw_k[[0, 1, 0, 1], [0, 1, 2, 2]], rtol=0, atol=0)
        assert k["pixel_origin"] == 1
        target_boxes = [b for b in record["boxes"] if b["object_category"] == record["object_category"]]
        assert len(target_boxes) == 1
        mask, _ = box_mask(record["box_xyxy"], shape)
        stats, _ = depth_statistics(depth, mask)
        assert stats["front_surface_distance_m"] == pytest.approx(record["true_distance_m"])
