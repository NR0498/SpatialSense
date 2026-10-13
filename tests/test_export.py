"""End-to-end export fixtures verify approval and reuse without model inference."""
import csv
import json
import numpy as np
import pytest
from PIL import Image
from scipy.io import savemat
from dataset_build import finalize, sha256, select_scenes


def fixture_export(tmp_path):
    root, stage, output = tmp_path / "raw", tmp_path / "stage", tmp_path / "processed"
    scene = root / "kv1/scene"
    for path in (scene / "image", scene / "depth", stage / "images", stage / "depth"):
        path.mkdir(parents=True)
    image = scene / "image/a.png"
    depth = scene / "depth/a.png"
    intrinsics = scene / "intrinsics.txt"
    Image.fromarray(np.zeros((10, 10, 3), dtype=np.uint8)).save(image)
    Image.fromarray(np.full((10, 10), 8000, dtype=np.uint16)).save(depth)
    np.savetxt(intrinsics, [[100, 0, 5], [0, 100, 5], [0, 0, 1]])
    (root / "misc").mkdir()
    metadata = root / "misc/SUNRGBDMeta2DBB_v2.mat"
    savemat(metadata, {"SUNRGBDMeta2DBB": {"example": 1}})
    (stage / "images/a.png").write_bytes(image.read_bytes())
    np.save(stage / "depth/a.npy", np.ones((10, 10), dtype=np.float32))
    record = {
        "scene_id": "a", "sensor_type": "kv1", "source_scene": "kv1/scene",
        "source_image": "kv1/scene/image/a.png", "source_depth": "kv1/scene/depth/a.png",
        "image_path": "images/a.png", "depth_path": "depth/a.npy", "object_id": 0,
        "object_category": "cup", "true_distance_m": 1.0, "scene_type": "pending_review",
        "depth_source": "depth", "valid_depth_coverage": 1.0, "box_xyxy": [0, 0, 10, 10],
        "boxes": [], "intrinsics": {"fx": 100, "fy": 100, "cx": 5, "cy": 5, "pixel_origin": 1},
        "source_hashes": {"rgb": sha256(image), "depth": sha256(depth), "intrinsics": sha256(intrinsics)},
        "processed_hashes": {"rgb": sha256(stage / "images/a.png"), "depth": sha256(stage / "depth/a.npy")},
    }
    manifest = {"state": "awaiting_review", "metadata_sha256": sha256(metadata), "records": [record]}
    (stage / "manifest.json").write_text(json.dumps(manifest))
    (stage / "review.csv").write_text("scene_id,scene_type,difficulty_reason\na,normal,Isolated visible cup\n")
    return root, stage, output


def test_finalize_exports_and_reuses_identical_dataset(tmp_path):
    root, stage, output = fixture_export(tmp_path)
    finalize(root, stage, output, True)
    original_time = (output / "depth/a.npy").stat().st_mtime_ns
    finalize(root, stage, output, True)
    assert (output / "depth/a.npy").stat().st_mtime_ns == original_time
    with (output / "ground_truth.csv").open() as stream:
        row = next(csv.DictReader(stream))
    assert row["pixel_origin"] == "1"
    assert float(row["true_distance_m"]) == 1
    assert json.loads((output / "manifest.json").read_text())["state"] == "approved"


@pytest.mark.parametrize("source", ["raw", "stage"])
def test_reject_changed_depth_after_review(tmp_path, source):
    root, stage, output = fixture_export(tmp_path)
    path = root / "kv1/scene/depth/a.png" if source == "raw" else stage / "depth/a.npy"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        finalize(root, stage, output, True)
    assert not output.exists()


def test_reject_unreviewed_scene(tmp_path):
    root, stage, output = fixture_export(tmp_path)
    (stage / "review.csv").write_text("scene_id,scene_type,difficulty_reason\na,pending_review,\n")
    with pytest.raises(ValueError, match="reviewed"):
        finalize(root, stage, output, True)


def test_selection_does_not_silently_expand_categories(tmp_path):
    with pytest.raises(ValueError, match="Only 0 qualifying"):
        select_scenes([], tmp_path, count=40)


def test_selection_is_seeded_unique_and_multi_sensor(tmp_path, monkeypatch):
    import dataset_build as builder
    entries = []
    for sensor in ("kv1", "kv2"):
        for i in range(20):
            entries.append({"sequenceName": f"SUNRGBD/{sensor}/scene{i}",
                            "groundtruth2DBB": {"objid": 0, "classname": "cup", "gtBb2D": [1, 1, 20, 20]}})
    def read(entry, root):
        scene = builder.resolve_source(root, entry["sequenceName"])
        sensor = scene.relative_to(root).parts[0]
        return (scene, scene / "image/a.jpg", scene / "depth/a.png",
                np.zeros((20, 20, 3), np.uint8), np.ones((20, 20)),
                {"fx": 100, "fy": 100, "cx": 10, "cy": 10, "pixel_origin": 1}, sensor)
    monkeypatch.setattr(builder, "read_scene", read)
    first, _ = select_scenes(entries, tmp_path, count=30, seed=42)
    second, _ = select_scenes(entries, tmp_path, count=30, seed=42)
    assert [r["scene_id"] for r in first] == [r["scene_id"] for r in second]
    assert len({r["scene_id"] for r in first}) == 30
    assert {r["sensor_type"] for r in first} == {"kv1", "kv2"}


def test_reuse_rejects_corrupted_processed_copy(tmp_path):
    root, stage, output = fixture_export(tmp_path)
    finalize(root, stage, output, True)
    (output / "depth/a.npy").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="corrupted"):
        finalize(root, stage, output, True)
