"""Inspect and export local NOCS REAL275 data without downloading or running models.

Official format sources are recorded in SOURCES and the output manifest.
PIL arrays are RGB, unlike the BGR arrays used in the official OpenCV loader.
Only load GT pickles from the trusted, locally downloaded dataset.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import pickle
import random
import shutil
import zipfile

import numpy as np
from PIL import Image, ImageDraw
from .geometry import box_mask, clip_box, depth_statistics, InsufficientDepthError

INTRINSICS = dict(fx=591.0125, fy=590.16775, cx=322.525, cy=244.11084, pixel_origin=0)
CATEGORIES = {1: "bottle", 2: "bowl", 6: "cup"}
SOURCES = {
    "loader": "https://github.com/hughw19/NOCS_CVPR2019/blob/master/dataset.py",
    "intrinsics_classes": "https://github.com/hughw19/NOCS_CVPR2019/blob/master/detect_eval.py",
    "pose_units_boxes": "https://github.com/hughw19/NOCS_CVPR2019/blob/master/utils.py",
}
BASE_FIELDS = ["scene_id", "sensor_type", "image_path", "depth_path", "object_id",
               "object_category", "true_distance_m", "scene_type", "depth_source",
               "valid_depth_coverage", "fx", "fy", "cx", "cy", "pixel_origin",
               "x1", "y1", "x2", "y2"]
EXTRA_FIELDS = ["source_dataset", "distance_reference", "depth_decoding", "bbox_source",
                "source_frame", "raw_split", "box_depth_p10_m", "pose_fallback_reason",
                "difficulty_method"]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_table(path, rows):
    fields = list(dict.fromkeys(BASE_FIELDS + EXTRA_FIELDS + [k for r in rows for k in r]))
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def extract_local(archives, destination):
    """Extract only new local archives; reject traversal and existing destinations."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    # Validate every archive before any files are written.
    for archive in archives:
        with zipfile.ZipFile(archive) as source:
            for member in source.infolist():
                name = member.filename.replace("\\", "/")
                target = (destination / name).resolve()
                if not target.is_relative_to(destination.resolve()) or ":" in name:
                    raise ValueError("Unsafe archive path: " + name)
                if (member.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("Archive symlinks are unsupported")
    destination.mkdir(parents=True)
    for archive in archives:
        with zipfile.ZipFile(archive) as source:
            source.extractall(destination)
    print("Extracted local archives to", destination)


def load_gt(path):
    if not Path(path).exists():
        return {}, "missing_gt_file"
    with Path(path).open("rb") as stream:
        try:
            gt = pickle.load(stream, encoding="latin1")
        except (pickle.UnpicklingError, EOFError, ValueError) as exc:
            return {}, "malformed_gt_pickle:" + type(exc).__name__
    if not isinstance(gt, dict):
        return {}, "gt_not_dictionary"
    return gt, ""


def frame_paths(image, gt_root, split):
    stem = image.name.removesuffix("_color.png")
    return {**{kind: image.with_name(stem + "_" + kind + ext)
               for kind, ext in (("color", ".png"), ("depth", ".png"), ("mask", ".png"), ("meta", ".txt"))},
            "gt": Path(gt_root) / f"results_{split}_{image.parent.name}_{stem}.pkl"}


def inspect(frame_root, gt_root):
    images = sorted(Path(frame_root).glob("scene_*/*_color.png"))
    if not images:
        raise FileNotFoundError("No scene_*/*_color.png files in " + str(frame_root))
    structure = {}
    for scene in sorted(Path(frame_root).glob("scene_*")):
        structure[scene.name] = {"frames": len(list(scene.glob("*_color.png"))),
                                 "sample_files": [p.name for p in sorted(scene.iterdir())[:8]]}
    sample = images[0]
    paths = frame_paths(sample, gt_root, Path(frame_root).name)
    gt, reason = load_gt(paths["gt"])
    fields = {key: {"type": type(value).__name__, "shape": list(np.shape(value)),
                    "sample": repr(value)[:1600]} for key, value in gt.items()}
    output = dict(frame_root=str(frame_root), gt_root=str(gt_root), structure=structure,
                  frame_count=len(images), sample_frame=str(sample),
                  sample_files=[p.name for p in sorted(sample.parent.glob(sample.stem[:-6] + "_*"))],
                  sample_meta=paths["meta"].read_text(), sample_gt_fields=fields,
                  sample_gt_error=reason, sources=SOURCES, intrinsics=INTRINSICS)
    print(json.dumps(output, indent=2), flush=True)
    return output


def decode_depth(array):
    """Decode each frame independently, returning metric float32 Z and audit label."""
    array = np.asarray(array)
    if array.ndim == 2 and array.dtype.kind == "u" and array.dtype.itemsize == 2:
        millimeters = array.astype(np.uint32)
        method = "uint16_mm"
    elif array.ndim == 3 and array.shape[2] == 3 and array.dtype == np.uint8:
        millimeters = array[..., 1].astype(np.uint32) * 256 + array[..., 0].astype(np.uint32)
        method = "rgb_green_high_red_low_mm"
    else:
        raise ValueError(f"Unsupported depth shape/dtype: {array.shape}/{array.dtype}")
    depth = millimeters.astype(np.float32) / 1000
    depth[millimeters == 0] = np.nan
    return depth, method


def parse_meta(text):
    meta = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        tokens = line.split()
        if len(tokens) < 3:
            raise ValueError("Malformed metadata line: " + line)
        instance, class_id = int(tokens[0]), int(tokens[1])
        if instance in meta or instance <= 0 or instance == 255 or class_id not in range(7):
            raise ValueError("Invalid or duplicate instance metadata")
        meta[instance] = class_id
    return meta


def read_mask(array):
    array = np.asarray(array)
    if array.ndim == 3 and array.shape[2] == 3:
        array = array[..., 0]  # Official OpenCV BGR channel 2 = PIL RGB red.
    if array.ndim != 2 or array.dtype != np.uint8:
        raise ValueError("Unsupported instance mask format")
    return array


def visible_instances(mask, meta):
    # Exactly the official process_data order, BEFORE filtering target categories.
    return [int(i) for i in np.unique(mask) if i not in (0, 255) and meta.get(int(i), 0) != 0]


def mask_box(mask, instance):
    y, x = np.nonzero(mask == instance)
    if not len(x):
        raise ValueError("Instance absent from mask")
    return [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]


def pose_z(gt, index, instances, meta):
    try:
        poses = np.asarray(gt["gt_RTs"], dtype=float)
        if poses.shape != (len(instances), 4, 4):
            return None, "pose_count_or_shape_mismatch"
        if "gt_class_ids" in gt and list(np.asarray(gt["gt_class_ids"]).reshape(-1)) != [meta[i] for i in instances]:
            return None, "pose_class_order_mismatch"
        matrix = poses[index]
        if (not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1])
                or abs(np.linalg.det(matrix[:3, :3])) < 1e-12 or matrix[2, 3] <= 0):
            return None, "invalid_pose_matrix"
        return float(matrix[2, 3]), ""
    except (KeyError, TypeError, ValueError):
        return None, "missing_or_malformed_pose"


def target_box(gt, index, instances, mask, instance):
    try:
        boxes = np.asarray(gt["gt_bboxes"], dtype=float)
        if boxes.shape != (len(instances), 4):
            raise ValueError("Box count mismatch")
        box = boxes[index][[1, 0, 3, 2]]  # Official y1,x1,y2,x2 -> xyxy.
        box = clip_box(box, mask.shape)
        # Reject a box that does not contain its associated instance.
        derived = np.asarray(mask_box(mask, instance))
        if np.any(box[:2] > derived[:2]) or np.any(box[2:] < derived[2:]):
            raise ValueError("Box does not contain associated mask")
        return box.tolist(), "gts_gt_bboxes"
    except (KeyError, TypeError, ValueError):
        return mask_box(mask, instance), "instance_mask"


def scan(frame_root, gt_root, audit_root):
    candidates, frame_log, exclusions = [], [], []
    images = sorted(Path(frame_root).glob("scene_*/*_color.png"))
    split = Path(frame_root).name
    for number, image in enumerate(images, 1):
        paths = frame_paths(image, gt_root, split)
        entry = {"frame": image.relative_to(frame_root).as_posix()}
        try:
            with Image.open(paths["depth"]) as source:
                raw = np.asarray(source)
                depth, method = decode_depth(raw)
                entry.update(depth_mode=source.mode, depth_dtype=str(raw.dtype), depth_decoding=method)
            if depth.shape != (480, 640):
                raise ValueError("Fixed documented intrinsics require 640x480 images")
            with Image.open(paths["color"]) as source:
                if source.size != (640, 480):
                    raise ValueError("RGB dimensions differ from documented rig")
            with Image.open(paths["mask"]) as source:
                mask = read_mask(np.asarray(source))
            if mask.shape != depth.shape:
                raise ValueError("Depth/mask alignment mismatch")
            meta = parse_meta(paths["meta"].read_text())
            instances = visible_instances(mask, meta)
            gt, gt_error = load_gt(paths["gt"])
            expected_tail = f"{split}/{image.parent.name}/{image.name}"
            if gt.get("image_path") and not str(gt["image_path"]).replace("\\", "/").endswith(expected_tail):
                gt, gt_error = {}, "gt_image_path_mismatch"
            entry.update(gt_keys=sorted(gt), visible_instances=instances, gt_error=gt_error)
            counts = Counter(meta[i] for i in instances)
            for index, instance in enumerate(instances):
                cls = meta[instance]
                if cls not in CATEGORIES:
                    continue
                if counts[cls] != 1:
                    exclusions.append(dict(frame=entry["frame"], instance=instance, reason="ambiguous_duplicate_category"))
                    continue
                box, bbox_source = target_box(gt, index, instances, mask, instance)
                region, _ = box_mask(box, depth.shape)
                try:
                    stats, _ = depth_statistics(depth, region)
                    p10 = stats["front_surface_distance_m"]
                    coverage = stats["valid_depth_coverage"]
                except InsufficientDepthError:
                    p10, coverage = None, float(np.count_nonzero(region & np.isfinite(depth)) / max(1, region.sum()))
                z, reason = pose_z(gt, index, instances, meta)
                reason = gt_error or reason
                if z is None and p10 is None:
                    exclusions.append(dict(frame=entry["frame"], instance=instance, reason=reason + ";insufficient_depth"))
                    continue
                candidate = dict(scene_id=f"real275_{image.parent.name}_{image.stem[:-6]}",
                                 sensor_type="structure_sensor", object_id=instance,
                                 object_category=CATEGORIES[cls], true_distance_m=z if z is not None else p10,
                                 scene_type="hard" if len(instances) >= 5 else "normal",
                                 depth_source="depth", valid_depth_coverage=coverage,
                                 source_dataset="real275", distance_reference="gt_translation_z" if z is not None else "box_depth_p10",
                                 depth_decoding=method, bbox_source=bbox_source,
                                 source_frame=entry["frame"], raw_split=split, box_depth_p10_m=p10,
                                 pose_fallback_reason=reason, difficulty_method="visible_instance_count_ge_5",
                                 **INTRINSICS, **dict(zip(("x1", "y1", "x2", "y2"), box)))
                candidates.append(candidate)
            entry["status"] = "scanned"
        except (OSError, ValueError) as exc:
            entry.update(status="excluded", reason=str(exc))
        frame_log.append(entry)
        if number % 250 == 0 or number == len(images):
            print(f"Scanned {number}/{len(images)} frames; {len(candidates)} candidate targets", flush=True)
    write_json(Path(audit_root) / "frame_decoding_log.json", frame_log)
    write_json(Path(audit_root) / "candidate_exclusions.json", exclusions)
    write_json(Path(audit_root) / "candidates.json", candidates)
    return candidates, frame_log


def select_frames(candidates, count=18, seed=42):
    if not 15 <= count <= 20:
        raise ValueError("Select 15-20 frames")
    rng = random.Random(seed)
    chosen, used = [], set()
    scene_counts = Counter()
    for category_index, category in enumerate(CATEGORIES.values()):
        ordered = sorted((r for r in candidates if r["object_category"] == category),
                         key=lambda r: (r["true_distance_m"], r["scene_id"]))
        quota = count // 3 + (category_index < count % 3)
        if len(ordered) < quota:
            raise ValueError("Too few eligible frames for " + category)
        # Equal-count distance strata, one random candidate per stratum; prefer
        # underrepresented capture scenes and avoid adjacent frames when possible.
        for stratum in np.array_split(np.arange(len(ordered)), quota):
            pool = [ordered[int(i)] for i in stratum if ordered[int(i)]["scene_id"] not in used]
            spaced = [r for r in pool if all(
                r["source_frame"].split("/")[0] != s["source_frame"].split("/")[0]
                or abs(int(Path(r["source_frame"]).name[:4]) - int(Path(s["source_frame"]).name[:4])) >= 10
                for s in chosen)]
            pool = spaced or pool
            if not pool:
                raise ValueError("Cannot select unique frames in a distance stratum")
            minimum = min(scene_counts[r["source_frame"].split("/")[0]] for r in pool)
            pool = [r for r in pool if scene_counts[r["source_frame"].split("/")[0]] == minimum]
            pick = dict(rng.choice(pool))
            chosen.append(pick)
            used.add(pick["scene_id"])
            scene_counts[pick["source_frame"].split("/")[0]] += 1
    return chosen


def previews(rows, root):
    root = Path(root)
    for page, offset in enumerate(range(0, len(rows), 6), 1):
        canvas = Image.new("RGB", (1280, 1620), "white")
        for index, row in enumerate(rows[offset:offset + 6]):
            with Image.open(root / row["image_path"]) as source:
                picture = source.convert("RGB")
            draw = ImageDraw.Draw(picture)
            draw.rectangle([row[k] for k in ("x1", "y1", "x2", "y2")], outline="red", width=4)
            picture = picture.resize((600, 450))
            x, y = (index % 2) * 640, (index // 2) * 540
            canvas.paste(picture, (x, y))
            caption = (f'{row["scene_id"]} | {row["object_category"]} | {row["scene_type"]}\n'
                       f'{row["distance_reference"]}: {float(row["true_distance_m"]):.3f} m; '
                       f'box p10: {row["box_depth_p10_m"]} m\n'
                       'K: fx=591.0125 fy=590.16775 cx=322.525 cy=244.11084; origin=0')
            ImageDraw.Draw(canvas).text((x + 5, y + 455), caption, fill="black")
        canvas.save(root / f"preview-{page}.jpg")


def build(frame_root, gt_root, output, count=18, seed=42):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Processed copy already exists: " + str(output))
    inspection = inspect(frame_root, gt_root)
    output.mkdir(parents=True)
    write_json(output / "inspection.json", inspection)
    candidates, logs = scan(frame_root, gt_root, output)
    rows = select_frames(candidates, count, seed)
    for row in rows:
        image = Path(frame_root) / row["source_frame"]
        paths = frame_paths(image, gt_root, Path(frame_root).name)
        row["image_path"] = "images/" + row["scene_id"] + ".png"
        row["depth_path"] = "depth/" + row["scene_id"] + ".npy"
        (output / "images").mkdir(exist_ok=True)
        (output / "depth").mkdir(exist_ok=True)
        shutil.copy2(image, output / row["image_path"])
        with Image.open(paths["depth"]) as source:
            depth, method = decode_depth(np.asarray(source))
        assert method == row["depth_decoding"]
        np.save(output / row["depth_path"], depth, allow_pickle=False)
    write_table(output / "ground_truth.csv", rows)
    previews(rows, output)
    source_hashes = {}
    for row in rows:
        for path in frame_paths(Path(frame_root) / row["source_frame"], gt_root, Path(frame_root).name).values():
            if path.exists():
                source_hashes[str(path)] = sha256(path)
    write_json(output / "manifest.json", dict(
        version=1, state="built", source_dataset="real275", raw_split=Path(frame_root).name,
        seed=seed, count=len(rows), selection="equal-count distance strata per category; prefer scene diversity and frame gap >=10",
        frame_count=len(logs), candidate_count=len(candidates),
        decoding_counts=dict(Counter(r.get("depth_decoding", "unsupported") for r in logs)),
        reference_counts=dict(Counter(r["distance_reference"] for r in rows)),
        sources=SOURCES, intrinsics=INTRINSICS, source_sha256=source_hashes,
        ground_truth_sha256=sha256(output / "ground_truth.csv"),
        selected_scene_ids=[r["scene_id"] for r in rows],
        reference_note="Pose Z is object-origin depth; inference is front-surface depth. These differ.",
        difficulty_note="Provisional instance-count heuristic; review previews before combining."))
    print(f"Built {len(rows)} targets in {output}", flush=True)


def review(root, review_file):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("state") != "built":
        raise ValueError("Review requires a newly built export")
    review_data = json.loads(Path(review_file).read_text(encoding="utf-8-sig"))
    with (root / "ground_truth.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    items = {item["scene_id"]: item for item in review_data["items"]}
    if len(items) != len(rows) or set(items) != {r["scene_id"] for r in rows}:
        raise ValueError("Review must cover every selected frame exactly once")
    for row in rows:
        item = items[row["scene_id"]]
        if item["image_sha256"] != sha256(root / row["image_path"]):
            raise ValueError("Review image hash mismatch")
        if item["scene_type"] not in ("normal", "hard") or not item.get("notes"):
            raise ValueError("Review requires difficulty and notes")
        row["scene_type"] = item["scene_type"]
        row["difficulty_method"] = "visual_review"
    write_table(root / "ground_truth.csv", rows)
    manifest.update(state="approved", reviewed_by=review_data["reviewed_by"],
                    review_sha256=sha256(review_file),
                    ground_truth_sha256=sha256(root / "ground_truth.csv"),
                    difficulty_note="Every selected frame visually reviewed; see preview-review.json")
    write_json(root / "preview-review.json", review_data)
    write_json(root / "manifest.json", manifest)
    # CSV values need conversion for drawing.
    for row in rows:
        for key in ("x1", "y1", "x2", "y2"):
            row[key] = float(row[key])
    previews(rows, root)


def combine(sun_root, real_root, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    rows, hashes = [], {}
    for source, root in (("sunrgbd", Path(sun_root)), ("real275", Path(real_root))):
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8-sig"))
        if manifest.get("state") != "approved":
            raise ValueError("Dataset must have reviewed previews before combining: " + source)
        with (root / "ground_truth.csv").open(encoding="utf-8-sig", newline="") as stream:
            source_rows = list(csv.DictReader(stream))
        hashes[source] = sha256(root / "ground_truth.csv")
        for original in source_rows:
            row = dict(original, source_dataset=source)
            row["distance_reference"] = row.get("distance_reference") or "box_depth_p10"
            for field in ("image_path", "depth_path"):
                relative = Path(row[field])
                original_path = (root / relative).resolve()
                if not original_path.is_relative_to(root.resolve()):
                    raise ValueError("Source dataset path escapes its root")
                destination = output / source / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(original_path, destination)
                row[field] = destination.relative_to(output).as_posix()
            rows.append(row)
    if len({r["scene_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate scene IDs in combined table")
    write_table(output / "ground_truth.csv", rows)
    write_json(output / "manifest.json", dict(
        version=1, state="approved", count=len(rows), source_table_sha256=hashes,
        ground_truth_sha256=sha256(output / "ground_truth.csv"),
        source_counts=dict(Counter(r["source_dataset"] for r in rows)),
        distance_bucket_definition="near: reference Z <1m; far: reference Z >=1m",
        reference_note="SUN: box depth p10; REAL: pose Z if valid, otherwise box depth p10"))
    print("Combined", len(rows), "targets into", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["inspect", "build", "review", "combine", "extract"])
    parser.add_argument("--frame-root", type=Path, default=Path("data/real_test"))
    parser.add_argument("--gt-root", type=Path, default=Path("data/gts/real_test"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sun-root", type=Path, default=Path("data/sunrgbd-processed"))
    parser.add_argument("--real-root", type=Path, default=Path("data/real275-processed"))
    parser.add_argument("--count", type=int, default=18)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--archives", type=Path, nargs="+")
    parser.add_argument("--review-file", type=Path)
    args = parser.parse_args()
    if args.command == "extract":
        if not args.archives or not args.output:
            parser.error("extract requires --archives and --output")
        extract_local(args.archives, args.output)
    elif args.command == "inspect":
        inspect(args.frame_root, args.gt_root)
    elif args.command == "review":
        if not args.review_file:
            parser.error("review requires --review-file")
        review(args.real_root, args.review_file)
    elif args.command == "build":
        build(args.frame_root, args.gt_root, args.output or args.real_root, args.count, args.seed)
    else:
        combine(args.sun_root, args.real_root, args.output or Path("data/combined-processed"))


if __name__ == "__main__":
    main()

