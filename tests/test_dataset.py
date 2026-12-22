from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from scipy.io import savemat
from dataset_build import (
    decode_depth, find_root, load_metadata, parse_boxes, read_scene,
    resolve_source, finalize,
)


def test_decode_known_encoded_depth_and_uint16_overflow():
    # Independent literal encodings: 1000 mm -> 8000; 9000 -> 6465.
    encoded = np.array([[8000, 16000, 6465, 65535, 0]], dtype=np.uint16)
    actual = decode_depth(encoded)
    np.testing.assert_allclose(actual[0, :4], [1, 2, 9, 65.535], rtol=1e-6)
    assert np.isnan(actual[0, 4])
    assert actual.dtype == np.float32


def test_reject_wrong_depth_dtype():
    with pytest.raises(ValueError):
        decode_depth(np.array([[8]], dtype=np.uint8))


def test_matlab_fixture_and_box_conversion(tmp_path):
    entry = {"sequenceName": "SUNRGBD/kv1/scene", "rgbpath": "/old/SUNRGBD/kv1/scene/image/a.jpg",
             "depthpath": "/old/SUNRGBD/kv1/scene/depth/a.png",
             "groundtruth2DBB": {"objid": 2, "gtBb2D": [1, 2, 8, 9], "classname": "mug"}}
    path = tmp_path / "metadata.mat"
    savemat(path, {"SUNRGBDMeta2DBB": entry})
    records = load_metadata(path)
    box = parse_boxes(records[0], (20, 20))[0]
    assert box["box_xyxy"] == [0, 1, 8, 10]
    assert box["object_category"] == "cup"
    assert box["source_category"] == "mug"


def test_metadata_requires_real_schema(tmp_path):
    path = tmp_path / "wrong.mat"
    savemat(path, {"different_name": np.ones(3)})
    with pytest.raises(ValueError, match="verified MAT variable"):
        load_metadata(path)


def test_path_resolution_keeps_sensor_and_scene(tmp_path):
    root = tmp_path.resolve()
    assert resolve_source(root, "/old/SUNRGBD/kv2/s/image/a.jpg") == root / "kv2/s/image/a.jpg"
    with pytest.raises(ValueError):
        resolve_source(root, "SUNRGBD/../../outside")
    with pytest.raises(ValueError):
        resolve_source(root, "a.jpg")


def make_scene(root):
    scene = root / "kv1/scene"
    for name in ("image", "depth", "depth_bfx"):
        (scene / name).mkdir(parents=True)
    Image.fromarray(np.zeros((20, 20, 3), dtype=np.uint8)).save(scene / "image/a.jpg")
    Image.fromarray(np.full((20, 20), 8000, dtype=np.uint16)).save(scene / "depth/a.png")
    Image.fromarray(np.full((20, 20), 16000, dtype=np.uint16)).save(scene / "depth_bfx/a.png")
    np.savetxt(scene / "intrinsics.txt", [[100, 0, 9], [0, 110, 10], [0, 0, 1]])
    return {"sequenceName": "SUNRGBD/kv1/scene", "rgbpath": "SUNRGBD/kv1/scene/image/a.jpg",
            "depthpath": "SUNRGBD/kv1/scene/depth/a.png", "sensorType": "kv1"}


def test_cleaned_depth_preferred_and_exact_scene_intrinsics(tmp_path):
    entry = make_scene(tmp_path)
    values = read_scene(entry, tmp_path)
    assert values[2].parent.name == "depth_bfx"
    assert np.all(values[4] == 2)
    assert values[5] == {"fx": 100, "fy": 110, "cx": 9, "cy": 10, "pixel_origin": 1}


def test_raw_fallback_and_missing_intrinsics_rejected(tmp_path):
    entry = make_scene(tmp_path)
    (tmp_path / "kv1/scene/depth_bfx/a.png").unlink()
    assert np.all(read_scene(entry, tmp_path)[4] == 1)
    (tmp_path / "kv1/scene/intrinsics.txt").unlink()
    with pytest.raises(OSError):
        read_scene(entry, tmp_path)


def test_misaligned_depth_rejected(tmp_path):
    entry = make_scene(tmp_path)
    Image.fromarray(np.full((10, 10), 16000, dtype=np.uint16)).save(tmp_path / "kv1/scene/depth_bfx/a.png")
    with pytest.raises(ValueError, match="not aligned"):
        read_scene(entry, tmp_path)


def test_finalize_requires_explicit_review(tmp_path):
    with pytest.raises(ValueError, match="requires"):
        finalize(tmp_path, tmp_path, tmp_path / "out", False)



def test_reference_depth_is_attached_to_every_box():
    from dataset_build import annotate_box_depths
    depth = np.full((20, 40), 2.0)
    depth[:, 20:] = np.nan
    boxes = [{"box_xyxy": [0, 0, 20, 20]}, {"box_xyxy": [20, 0, 40, 20]}]
    result = annotate_box_depths(boxes, depth)
    assert result[0]["true_distance_m"] == 2.0
    assert result[0]["reference_status"] == "ok"
    assert result[1]["true_distance_m"] is None
    assert result[1]["reference_status"] == "insufficient_depth"
