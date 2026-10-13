"""Local SUN RGB-D export. Commands: inspect, preview, finalize (after review)."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil

import numpy as np
from PIL import Image, ImageDraw
from scipy.io import loadmat
from perception.geometry import (
    InsufficientDepthError, box_mask, clip_box, depth_statistics, validate_intrinsics,
)

SENSORS = ("kv1", "kv2", "realsense", "xtion")
ALIASES = {"cup": "cup", "mug": "cup", "coffee_cup": "cup",
           "bottle": "bottle", "water_bottle": "bottle",
           "bowl": "bowl", "book": "book"}
VERSION = 1


def dump_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def as_records(value):
    if isinstance(value, dict):
        return [value]
    if value is None:
        return []
    if isinstance(value, np.ndarray) and value.size == 0:
        return []
    return list(value)


def find_root(path):
    path = Path(path).resolve()
    candidates = [path, path / "SUNRGBD"]
    roots = [candidate for candidate in candidates if any((candidate / s).is_dir() for s in SENSORS)]
    if len(roots) != 1:
        raise ValueError(f"Expected one SUNRGBD sensor root under {path}, found {len(roots)}")
    return roots[0]


def find_metadata(root):
    filename = "SUNRGBDMeta2DBB_v2.mat"
    paths = [p for p in (root / "misc" / filename, root / filename,
                         root / "SUNRGBDtoolbox" / "Metadata" / filename) if p.is_file()]
    if not paths:
        paths = sorted(root.rglob(filename))
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one SUNRGBDMeta2DBB_v2.mat, found {len(paths)}")
    return paths[0]


def load_metadata(path, *, verbose=False):
    mat = loadmat(path, simplify_cells=True)
    if verbose:
        for key, value in mat.items():
            if not key.startswith("__"):
                entries = as_records(value)
                print(f"MAT variable {key}: {type(value).__name__}, entries={len(entries)}")
                if entries:
                    print("Actual first-entry fields:", list(entries[0]))
                    print("First entry:", repr(entries[0])[:5000])
    if "SUNRGBDMeta2DBB" not in mat:
        raise ValueError("Expected verified MAT variable SUNRGBDMeta2DBB")
    entries = as_records(mat["SUNRGBDMeta2DBB"])
    required = {"sequenceName", "rgbpath", "depthpath", "groundtruth2DBB"}
    for entry in entries:
        if not required.issubset(entry):
            raise ValueError(f"Metadata entry missing fields: {required - entry.keys()}")
    return entries


def resolve_source(root, metadata_path):
    # Do not match just a basename: many sensor scenes share image filenames.
    parts = str(metadata_path).replace("\\", "/").split("/")
    if "SUNRGBD" not in parts:
        raise ValueError(f"Missing SUNRGBD path anchor: {metadata_path}")
    relative = Path(*parts[parts.index("SUNRGBD") + 1:])
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError("Metadata path escapes the dataset root")
    return resolved


def decode_depth(encoded):
    encoded = np.asarray(encoded)
    if encoded.ndim != 2 or encoded.dtype != np.uint16:
        raise ValueError("SUN RGB-D encoded depth must be an HxW uint16 PNG")
    value = encoded.astype(np.uint32)
    meters = (((value >> 3) | (value << 13)) & 0xffff).astype(np.float32) / 1000.0
    meters[meters <= 0] = np.nan
    return meters


def read_scene(entry, root):
    scene = resolve_source(root, entry["sequenceName"])
    image_path = resolve_source(root, entry["rgbpath"])
    raw_depth = resolve_source(root, entry["depthpath"])
    if image_path.parent != scene / "image" or raw_depth.parent != scene / "depth":
        raise ValueError("Metadata RGB/depth path does not belong to its declared scene")
    sensor = scene.relative_to(root).parts[0]
    if sensor not in SENSORS or (entry.get("sensorType") and entry["sensorType"] != sensor):
        raise ValueError("Sensor label and scene path disagree")
    cleaned = scene / "depth_bfx" / raw_depth.name
    depth_path = cleaned if cleaned.is_file() else raw_depth
    matrix = np.loadtxt(scene / "intrinsics.txt")
    k = validate_intrinsics(matrix)
    k["pixel_origin"] = 1
    with Image.open(image_path) as source:
        image = np.asarray(source.convert("RGB"))
    with Image.open(depth_path) as source:
        encoded = np.asarray(source)
    depth = decode_depth(encoded)
    if depth.shape != image.shape[:2]:
        raise ValueError("RGB and depth are not aligned in native resolution")
    return scene, image_path, depth_path, image, depth, k, sensor


def parse_boxes(entry, shape):
    boxes = []
    for index, obj in enumerate(as_records(entry["groundtruth2DBB"])):
        raw = np.asarray(obj["gtBb2D"], dtype=float)
        if raw.shape != (4,) or not np.isfinite(raw).all() or (raw[2:] <= 0).any():
            continue
        x, y, width, height = raw
        try:
            box = clip_box([x - 1, y - 1, x - 1 + width, y - 1 + height], shape)
        except ValueError:
            continue
        source_category = str(obj["classname"]).strip().lower()
        category = ALIASES.get(source_category, source_category)
        boxes.append({"object_id": int(obj.get("objid", index)),
                      "object_category": category, "source_category": source_category,
                      "box_xyxy": box.tolist(), "source_box_xywh": raw.tolist()})
    return boxes


def annotate_box_depths(boxes, depth):
    """Attach a reference to every annotation, including explicit invalid cases."""
    for box in boxes:
        mask, inset = box_mask(box["box_xyxy"], depth.shape)
        box["inset_box_xyxy"] = inset
        try:
            stats, _ = depth_statistics(depth, mask)
            box.update(reference_status="ok",
                       true_distance_m=stats["front_surface_distance_m"],
                       valid_depth_coverage=stats["valid_depth_coverage"])
        except InsufficientDepthError as exc:
            box.update(reference_status="insufficient_depth", true_distance_m=None,
                       reference_reason=str(exc))
    return boxes


def inspect(root):
    print("RAW ROOT:", root)
    for sensor in SENSORS:
        folder = root / sensor
        print(sensor + "/", "MISSING" if not folder.is_dir() else "")
        if not folder.is_dir():
            continue
        print("  children:", [p.name for p in sorted(folder.iterdir())[:5]])
        intrinsics = next(folder.rglob("intrinsics.txt"), None)
        if intrinsics:
            print("  example scene:", intrinsics.parent.relative_to(root))
            print("  contents:", [p.name for p in sorted(intrinsics.parent.iterdir())])
    path = find_metadata(root)
    print("METADATA:", path)
    entries = load_metadata(path, verbose=True)
    counts = Counter(str(obj["classname"]) for entry in entries
                     for obj in as_records(entry["groundtruth2DBB"]))
    print("Graspable source-category counts:",
          {name: counts[name] for name in ALIASES if counts[name]})
    return entries


def select_scenes(entries, root, count=40, seed=42):
    if not 30 <= count <= 50:
        raise ValueError("The benchmark requires 30-50 distinct scenes")
    groups = defaultdict(list)
    for entry in entries:
        sensor = resolve_source(root, entry["sequenceName"]).relative_to(root).parts[0]
        objects = as_records(entry["groundtruth2DBB"])
        categories = [ALIASES.get(str(o["classname"]).strip().lower()) for o in objects]
        for category in sorted(set(categories) - {None}):
            if categories.count(category) == 1 and sensor in SENSORS:
                groups[(category, sensor)].append(entry)
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    selected, used, excluded = [], set(), []
    keys = sorted(groups)
    # Round-robin across category/sensor strata; one target per distinct scene.
    while len(selected) < count:
        progressed = False
        for key in keys:
            if len(selected) >= count:
                break
            group = groups[key]
            while group:
                entry = group.pop()
                if entry["sequenceName"] in used:
                    continue
                try:
                    scene, rgb, dep, image, depth, k, sensor = read_scene(entry, root)
                    boxes = annotate_box_depths(parse_boxes(entry, image.shape), depth)
                    matches = [b for b in boxes if b["object_category"] == key[0]]
                    if len(matches) != 1:
                        raise ValueError("Target box is missing or ambiguous after clipping")
                    target = matches[0]
                    mask, inset = box_mask(target["box_xyxy"], depth.shape)
                    stats, _ = depth_statistics(depth, mask)
                except (ValueError, OSError, InsufficientDepthError) as exc:
                    excluded.append({"scene": entry["sequenceName"], "category": key[0], "reason": str(exc)})
                    continue
                record = {
                    "scene_id": hashlib.sha256(entry["sequenceName"].encode()).hexdigest()[:16],
                    "source_scene": scene.relative_to(root).as_posix(), "sensor_type": sensor,
                    "source_image": rgb.relative_to(root).as_posix(),
                    "source_depth": dep.relative_to(root).as_posix(),
                    "depth_source": dep.parent.name, "intrinsics": k, "boxes": boxes,
                    **target, "inset_box_xyxy": inset,
                    "true_distance_m": stats["front_surface_distance_m"],
                    "valid_depth_coverage": stats["valid_depth_coverage"],
                    "scene_type": "pending_review", "difficulty_reason": "",
                }
                selected.append(record)
                used.add(entry["sequenceName"])
                progressed = True
                break
        if not progressed:
            break
    if len(selected) < 30 or len({r["sensor_type"] for r in selected}) < 2:
        raise ValueError(f"Only {len(selected)} qualifying scenes across "
                         f"{len({r['sensor_type'] for r in selected})} sensors. "
                         "Do not broaden categories automatically; review the selection criteria.")
    return selected, excluded


def make_preview(image, depth, record):
    left = Image.fromarray(image).copy()
    draw = ImageDraw.Draw(left)
    draw.rectangle(record["box_xyxy"], outline="red", width=3)
    draw.rectangle(record["inset_box_xyxy"], outline="lime", width=2)
    mask, _ = box_mask(record["box_xyxy"], depth.shape)
    valid = np.isfinite(depth)
    scaled = np.zeros(depth.shape, dtype=np.uint8)
    high = float(np.percentile(depth[valid], 98)) if valid.any() else 1
    scaled[valid] = np.clip(depth[valid] / max(high, 0.001) * 255, 0, 255).astype(np.uint8)
    right = Image.fromarray(np.stack([scaled, scaled, scaled], axis=-1))
    ImageDraw.Draw(right).rectangle(record["inset_box_xyxy"], outline="lime", width=2)
    width = 520
    panels = []
    for panel in (left, right):
        panel.thumbnail((width, 400))
        panels.append(panel)
    canvas = Image.new("RGB", (width * 2, 520), "white")
    canvas.paste(panels[0], (0, 0))
    canvas.paste(panels[1], (width, 0))
    d = ImageDraw.Draw(canvas)
    k = record["intrinsics"]
    lines = [
        f"{record['scene_id']} | {record['sensor_type']} | query={record['object_category']}",
        f"Z10 reference={record['true_distance_m']:.3f} m | valid coverage={record['valid_depth_coverage']:.1%}",
        f"fx={k['fx']:.4f} fy={k['fy']:.4f} cx={k['cx']:.4f} cy={k['cy']:.4f} | pixel origin=1",
        f"Red: annotation box. Green: inset sampling box. Depth source: {record['depth_source']}",
        f"{record['source_scene']}",
    ]
    for index, line in enumerate(lines):
        d.text((10, 410 + index * 20), line, fill="black")
    return canvas


def preview(root, output, count, seed):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Preview already exists at {output}; review it or choose another --output")
    metadata = find_metadata(root)
    entries = load_metadata(metadata, verbose=True)
    records, excluded = select_scenes(entries, root, count, seed)
    output.mkdir(parents=True)
    (output / "images").mkdir()
    (output / "depth").mkdir()
    (output / "previews").mkdir()
    thumbs = []
    for index, record in enumerate(records):
        rgb_path = root / record["source_image"]
        dep_path = root / record["source_depth"]
        with Image.open(rgb_path) as source:
            image = np.asarray(source.convert("RGB"))
        with Image.open(dep_path) as source:
            depth = decode_depth(np.asarray(source))
        image_rel = f"images/{record['scene_id']}{rgb_path.suffix.lower()}"
        depth_rel = f"depth/{record['scene_id']}.npy"
        shutil.copy2(rgb_path, output / image_rel)
        np.save(output / depth_rel, depth, allow_pickle=False)
        record.update(image_path=image_rel, depth_path=depth_rel)
        record["source_hashes"] = {
            "rgb": sha256(rgb_path), "depth": sha256(dep_path),
            "intrinsics": sha256(root / record["source_scene"] / "intrinsics.txt"),
        }
        record["processed_hashes"] = {"rgb": sha256(output / image_rel),
                                     "depth": sha256(output / depth_rel)}
        panel = make_preview(image, depth, record)
        panel.save(output / "previews" / f"{index + 1:02d}-{record['scene_id']}.jpg")
        thumb = Image.fromarray(image)
        ImageDraw.Draw(thumb).rectangle(record["box_xyxy"], outline="red", width=3)
        thumb.thumbnail((300, 225))
        tile = Image.new("RGB", (310, 265), "white")
        tile.paste(thumb, (0, 0))
        ImageDraw.Draw(tile).text((4, 228), f"{index+1}: {record['object_category']} | {record['sensor_type']}", fill="black")
        thumbs.append(tile)
    sheet = Image.new("RGB", (310 * 5, 265 * ((len(thumbs) + 4) // 5)), "#dddddd")
    for i, thumb in enumerate(thumbs):
        sheet.paste(thumb, ((i % 5) * 310, (i // 5) * 265))
    sheet.save(output / "contact-sheet.jpg")
    manifest = {"version": VERSION, "state": "awaiting_review", "raw_root": str(root),
                "metadata_sha256": sha256(metadata), "seed": seed, "requested_count": count,
                "actual_count": len(records), "aliases": ALIASES, "inset_fraction": 0.05,
                "percentile": 10, "min_samples": 25, "min_coverage": 0.5,
                "depth_encoding": "sunrgbd_rotate16_right3_mm", "exclusions": excluded,
                "records": records}
    dump_json(output / "manifest.json", manifest)
    fields = ["scene_id", "scene_type", "difficulty_reason"]
    with (output / "review.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: r[key] for key in fields} for r in records)
    print(f"Prepared {len(records)} staged scenes at {output}; awaiting visual review and approval.")


def finalize(root, staging, output, approved):
    if not approved:
        raise ValueError("Final export requires --approve-preview after user review")
    staging, output = Path(staging), Path(output)
    manifest = json.loads((staging / "manifest.json").read_text(encoding="utf-8"))
    with (staging / "review.csv").open(encoding="utf-8-sig", newline="") as stream:
        review_rows = list(csv.DictReader(stream))
    review = {r["scene_id"]: r for r in review_rows}
    records = manifest["records"]
    if len(review) != len(review_rows) or set(review) != {r["scene_id"] for r in records}:
        raise ValueError("Review must contain exactly one row per selected scene")
    if sha256(find_metadata(root)) != manifest["metadata_sha256"]:
        raise ValueError("Source metadata changed after preview")
    for record in records:
        row = review[record["scene_id"]]
        if row["scene_type"] not in ("normal", "hard") or not row["difficulty_reason"].strip():
            raise ValueError("Every scene requires a reviewed normal/hard label and reason")
        checks = {
            "rgb": root / record["source_image"], "depth": root / record["source_depth"],
            "intrinsics": root / record["source_scene"] / "intrinsics.txt",
        }
        if any(sha256(path) != record["source_hashes"][key] for key, path in checks.items()):
            raise ValueError("Raw scene changed after preview")
        if any(sha256(staging / record[key + "_path"]) != record["processed_hashes"][hash_key]
               for key, hash_key in (("image", "rgb"), ("depth", "depth"))):
            raise ValueError("Staged RGB/depth changed after preview")
        record.update(scene_type=row["scene_type"], difficulty_reason=row["difficulty_reason"])
    manifest.update(state="approved", review_sha256=sha256(staging / "review.csv"))
    if output.exists():
        previous = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        if previous == manifest:
            for record in records:
                for key, hash_key in (("image", "rgb"), ("depth", "depth")):
                    path = output / record[key + "_path"]
                    if not path.is_file() or sha256(path) != record["processed_hashes"][hash_key]:
                        raise ValueError("Existing processed export is missing or corrupted")
            print("Matching approved export already exists; reusing without conversion.")
            return
        raise FileExistsError("Existing export differs; choose a new output directory for a rebuild")
    temporary = output.with_name(output.name + ".building")
    if temporary.exists():
        raise FileExistsError(f"Previous incomplete export exists: {temporary}; inspect it before retrying")
    shutil.copytree(staging, temporary)
    with (temporary / "annotations.jsonl").open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps({k: record[k] for k in
                                    ("scene_id", "sensor_type", "image_path", "depth_path", "intrinsics", "boxes")}) + "\n")
    rows = []
    for record in records:
        row = {k: record[k] for k in ("scene_id", "sensor_type", "image_path", "depth_path",
                                     "object_id", "object_category", "true_distance_m",
                                     "scene_type", "depth_source", "valid_depth_coverage")}
        row.update(record["intrinsics"])
        row.update(zip(("x1", "y1", "x2", "y2"), record["box_xyxy"]))
        rows.append(row)
    with (temporary / "ground_truth.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    dump_json(temporary / "manifest.json", manifest)
    temporary.rename(output)
    print(f"Approved export written to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inspect", "preview", "finalize"))
    parser.add_argument("--raw-root", type=Path, default=Path("data/sunrgbd-raw"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--staging", type=Path, default=Path("data/sunrgbd-preview"))
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--approve-preview", action="store_true")
    args = parser.parse_args()
    root = find_root(args.raw_root)
    if args.command == "inspect":
        inspect(root)
    elif args.command == "preview":
        preview(root, args.output or args.staging, args.count, args.seed)
    else:
        finalize(root, args.staging, args.output or Path("data/sunrgbd-processed"), args.approve_preview)


if __name__ == "__main__":
    main()
