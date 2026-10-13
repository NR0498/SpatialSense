import csv
import json
from pathlib import Path
import zipfile
import numpy as np
from PIL import Image
import pytest
from perception import dataset_real275 as real
from evaluate import evaluate_rows, report


def test_depth_formats_decode_per_frame_and_promote_bytes():
    single = np.array([[0, 1000, 513]], dtype=np.uint16)
    depth, method = real.decode_depth(single)
    assert method == "uint16_mm"
    assert np.isnan(depth[0, 0])
    assert depth[0, 1:].tolist() == pytest.approx([1, .513])
    rgb = np.array([[[0, 0, 99], [232, 3, 77], [1, 2, 255]]], dtype=np.uint8)
    other, method = real.decode_depth(rgb)
    assert method == "rgb_green_high_red_low_mm"
    np.testing.assert_allclose(other, depth, equal_nan=True)
    with pytest.raises(ValueError):
        real.decode_depth(np.ones((2, 2), np.uint8))
    with pytest.raises(ValueError):
        real.decode_depth(np.ones((2, 2, 4), np.uint8))


def test_mask_channels_metadata_and_pose_order_before_category_filtering():
    meta = real.parse_meta("9 6 mug\n2 3 camera\n5 1 bottle\n3 0 background")
    mask = np.array([[255, 9, 2, 5, 3]], np.uint8)
    rgb = np.stack([mask, np.zeros_like(mask), np.zeros_like(mask)], axis=-1)
    np.testing.assert_array_equal(real.read_mask(rgb), mask)
    instances = real.visible_instances(mask, meta)
    assert instances == [2, 5, 9]
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, :3, :3] *= .2  # Official matrices include object scale.
    poses[:, 2, 3] = [2, .8, 1.1]
    gt = {"gt_RTs": poses}
    assert real.pose_z(gt, 1, instances, meta) == (.8, "")
    assert real.CATEGORIES[meta[9]] == "cup"
    gt["gt_class_ids"] = [6, 1, 3]
    assert real.pose_z(gt, 1, instances, meta)[0] is None
    with pytest.raises(ValueError):
        real.parse_meta("1 1 bottle\n1 6 mug")


@pytest.mark.parametrize("bad", [np.zeros((1, 4, 4)), np.full((1, 4, 4), np.nan),
                                  np.ones((2, 4, 4)), "bad"])
def test_invalid_pose_requests_depth_fallback(bad):
    assert real.pose_z({"gt_RTs": bad}, 0, [1], {1: 1})[0] is None
    assert real.pose_z({}, 0, [1], {1: 1})[0] is None


def test_prefer_gt_boxes_otherwise_derive_exclusive_mask_box():
    mask = np.full((20, 30), 255, np.uint8)
    mask[3:9, 7:13] = 4
    assert real.target_box({}, 0, [4], mask, 4) == ([7, 3, 13, 9], "instance_mask")
    assert real.target_box({"gt_bboxes": [[2, 6, 10, 14]]}, 0, [4], mask, 4) == ([6., 2., 14., 10.], "gts_gt_bboxes")
    assert real.target_box({"gt_bboxes": [[0, 0, 1, 1]]}, 0, [4], mask, 4)[1] == "instance_mask"


def test_selection_reproducible_balanced_unique_and_spans_distances():
    candidates = [
        dict(scene_id=f"{cat}_{i}", object_category=cat, true_distance_m=.3+i*.03,
             source_frame=f"scene_{i % 6 + 1}/{i:04d}_color.png")
        for cat in real.CATEGORIES.values() for i in range(120)]
    selected = real.select_frames(candidates)
    assert selected == real.select_frames(list(reversed(candidates)))
    assert len({r["scene_id"] for r in selected}) == 18
    for category in real.CATEGORIES.values():
        group = [r for r in selected if r["object_category"] == category]
        assert len(group) == 6
        assert min(r["true_distance_m"] for r in group) < 1
        assert max(r["true_distance_m"] for r in group) > 3


def test_archive_traversal_rejected_before_extraction(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("../escape.txt", "bad")
    with pytest.raises(ValueError):
        real.extract_local([archive], tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_source_buckets_keep_failures_and_exact_one_meter_is_far(tmp_path):
    Image.fromarray(np.zeros((10, 10, 3), np.uint8)).save(tmp_path / "image.png")
    common = dict(object_category="cup", sensor_type="structure_sensor", scene_type="hard",
                  image_path="image.png", x1=0, y1=0, x2=10, y2=10, **real.INTRINSICS)
    rows = [dict(common, scene_id="a", true_distance_m=.9, source_dataset="real275", distance_reference="gt_translation_z"),
            dict(common, scene_id="b", true_distance_m=1, source_dataset="real275", distance_reference="gt_translation_z")]
    results = evaluate_rows(rows, tmp_path, locator=lambda *a, **kw: {"status": "no_detection"})
    assert [r["distance_bucket"] for r in results] == ["near", "far"]
    summary = report(results)
    assert summary["overall"]["targets"] == 2
    assert summary["by_source_dataset"]["real275"]["percent_within_10"] == 0
    assert summary["by_distance_bucket"]["near"]["targets"] == 1
    assert summary["by_distance_bucket"]["far"]["targets"] == 1


def test_combine_copies_and_labels_without_mutating_sources(tmp_path):
    roots = [tmp_path / "sun", tmp_path / "real"]
    for i, root in enumerate(roots):
        root.mkdir()
        (root / "rgb.png").write_bytes(b"rgb")
        (root / "depth.npy").write_bytes(b"depth")
        real.write_json(root / "manifest.json", {"state": "approved"})
        real.write_table(root / "ground_truth.csv", [
            dict(scene_id=str(i), image_path="rgb.png", depth_path="depth.npy",
                 distance_reference="gt_translation_z" if i else "")])
    before = [real.sha256(root / "ground_truth.csv") for root in roots]
    real.combine(*roots, tmp_path / "combined")
    with (tmp_path / "combined/ground_truth.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [r["source_dataset"] for r in rows] == ["sunrgbd", "real275"]
    assert [r["distance_reference"] for r in rows] == ["box_depth_p10", "gt_translation_z"]
    assert before == [real.sha256(root / "ground_truth.csv") for root in roots]
    assert all((tmp_path / "combined" / r["image_path"]).read_bytes() == b"rgb" for r in rows)


def test_scan_prefers_pose_and_falls_back_for_missing_pose(tmp_path):
    frames = tmp_path / "real_test"
    scene = frames / "scene_1"
    scene.mkdir(parents=True)
    gts = tmp_path / "gts"
    gts.mkdir()
    import pickle
    for index in range(2):
        prefix = scene / f"{index:04d}"
        Image.fromarray(np.zeros((480, 640, 3), np.uint8)).save(str(prefix) + "_color.png")
        Image.fromarray(np.full((480, 640), 800, np.uint16)).save(str(prefix) + "_depth.png")
        mask = np.full((480, 640), 255, np.uint8)
        mask[100:150, 100:150] = 3
        Image.fromarray(mask).save(str(prefix) + "_mask.png")
        Path(str(prefix) + "_meta.txt").write_text("3 6 mug")
    pose = np.eye(4)[None]
    pose[0, 2, 3] = .9
    with (gts / "results_real_test_scene_1_0000.pkl").open("wb") as stream:
        pickle.dump({"gt_RTs": pose}, stream)
    candidates, logs = real.scan(frames, gts, tmp_path)
    assert len(logs) == 2
    assert candidates[0]["true_distance_m"] == .9
    assert candidates[0]["distance_reference"] == "gt_translation_z"
    assert candidates[1]["true_distance_m"] == pytest.approx(.8)
    assert candidates[1]["distance_reference"] == "box_depth_p10"
    assert candidates[1]["pose_fallback_reason"] == "missing_gt_file"
    assert candidates[0]["pixel_origin"] == 0


@pytest.mark.skipif(not Path("data/real275-processed/ground_truth.csv").exists(), reason="Local export absent")
def test_local_export_depth_and_gt_are_consistent():
    root = Path("data/real275-processed")
    with (root / "ground_truth.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 18
    assert len({r["scene_id"] for r in rows}) == 18
    for row in rows:
        assert row["object_category"] in {"bottle", "bowl", "cup"}
        assert float(row["true_distance_m"]) > 0
        assert float(row["fx"]) == real.INTRINSICS["fx"]
        assert np.load(root / row["depth_path"]).shape == (480, 640)



def test_visual_review_rejects_changed_images_and_records_reviewer(tmp_path):
    root = tmp_path / "export"
    root.mkdir()
    (root / "image.png").write_bytes(b"image")
    real.write_json(root / "manifest.json", {"state": "built"})
    real.write_table(root / "ground_truth.csv", [dict(scene_id="a", image_path="image.png")])
    review_file = tmp_path / "review.json"
    real.write_json(review_file, {"reviewed_by": "test", "items": [
        dict(scene_id="a", scene_type="hard", notes="clutter", image_sha256="wrong")]})
    with pytest.raises(ValueError, match="hash mismatch"):
        real.review(root, review_file)
    assert json.loads((root / "manifest.json").read_text())["state"] == "built"


@pytest.mark.skipif(not Path("data/evaluation-combined/results.json").exists(), reason="Combined run absent")
def test_saved_combined_benchmark_keeps_all_targets_and_baseline_predictions():
    results = json.loads(Path("data/evaluation-combined/results.json").read_text())
    summary = json.loads(Path("data/evaluation-combined/summary.json").read_text())
    baseline = json.loads(Path("data/evaluation/results.json").read_text())
    assert len(results) == 58
    assert len({r["scene_id"] for r in results}) == 58
    assert summary["overall"]["valid_predictions"] == 55
    assert [r["scene_id"] for r in results if r["status"] == "no_detection"] == [
        r["scene_id"] for r in baseline if r["status"] == "no_detection"]
    actual = {r["scene_id"]: r for r in results}
    for old in baseline:
        assert actual[old["scene_id"]]["prediction"] == old["prediction"]
    for key, value in report(results).items():
        assert summary[key] == value
    real_results = [r for r in results if r["source_dataset"] == "real275"]
    assert len(real_results) == 18
    assert all(r["distance_reference"] == "gt_translation_z" for r in real_results)
    assert len([r for r in results if r["distance_bucket"] == "near"]) == 12

