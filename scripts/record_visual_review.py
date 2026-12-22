"""Record the agent's visual difficulty review; this does NOT grant user approval."""
import hashlib
import csv
import json
from pathlib import Path

stage = Path("data/sunrgbd-preview")
manifest = json.loads((stage / "manifest.json").read_text(encoding="utf-8"))
if hashlib.sha256((stage / "manifest.json").read_bytes()).hexdigest() != "eb47673255080f65a824645814067e44d915299279fed95c45f1389bf5e57794":
    raise ValueError("These visual judgments belong only to the inspected manifest")
# These judgments were made from the rendered contact sheet and full previews.
reviews = [
("hard", "Book partly covered by a transparent bag on the chair."),
("hard", "Small book among desk items and chair-edge clutter."),
("hard", "Tiny book partly hidden behind the sofa near the floor."),
("hard", "Dark book blends into the dark desk surface."),
("normal", "Upright bottle has a clear visible outline on the desk."),
("hard", "Small bottle near the image edge and surrounding desk clutter."),
("normal", "Upright dark bottle is separated from nearby desk objects."),
("hard", "Bottle lies among dense papers and desk objects."),
("normal", "Bowl is clearly visible on the tabletop tray."),
("normal", "Bowl is clearly outlined against the kitchen counter."),
("normal", "Large dark bowl is visible on the kitchen counter."),
("hard", "Bowl contains material and is surrounded by bathroom objects."),
("hard", "Cup is close to the right image boundary amid desk items."),
("hard", "Small distant cup on a cluttered back table."),
("normal", "Mug is visible between monitors with a clear outline."),
("hard", "Small cup sits among items on the rear cabinet."),
("hard", "Target book is one item in a closely stacked group."),
("hard", "Target book is heavily cut off at the left image boundary."),
("hard", "Bright tabletop and small target reduce visible contrast."),
("hard", "Target book is cut off at the lower left image boundary."),
("normal", "Tall bottle is visibly outlined beside the paper towel roll."),
("hard", "Small bottle is among several cluttered desk objects."),
("hard", "Bottle is cut off at the right image boundary."),
("hard", "Small bottle is on a distant crowded kitchen counter."),
("normal", "Large dark bowl is clearly visible on the cabinet."),
("hard", "Bowl is partly cut off at the left image boundary."),
("normal", "White bowl-shaped container is visible on the counter."),
("hard", "Small bowl is among papers and other desk items."),
("hard", "Cup is at the right image edge beside a cluttered desk."),
("hard", "Small cup is near the upper right edge of a crowded desk."),
("hard", "Small cup lies near the upper left image edge."),
("hard", "Cup is surrounded by numerous kitchen-counter objects."),
("normal", "Flat book has a visible outline on the desk."),
("hard", "Book is mostly cut off at the right image boundary."),
("normal", "Book is clearly visible on the coffee table."),
("hard", "Books in a foreground stack have overlapping edges."),
("normal", "Large upright bottle is clearly visible beside desk papers."),
("normal", "Bottle has a distinct outline beside the bed."),
("hard", "Small bottle is backlit and surrounded by table clutter."),
("normal", "Bowl is clearly visible on the tabletop."),
]
if len(reviews) != len(manifest["records"]):
    raise ValueError("Review count does not match the inspected contact sheet")
with (stage / "review.csv").open("w", encoding="utf-8", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["scene_id", "scene_type", "difficulty_reason"])
    for record, (label, reason) in zip(manifest["records"], reviews):
        writer.writerow([record["scene_id"], label, reason])

chosen = [0, 4, 9, 11, 14]
lines = [
    "# Dataset previews awaiting your approval", "",
    "These are staged copies only. The final processed export and full benchmark have not run.",
    "Red marks the source annotation; green marks the inset depth-sampling box.",
    "Depth grayscale is for display; saved .npy arrays contain float32 metric Z.",
    "Raw intrinsics are preserved, with pixel_origin=1 matching the supplied MATLAB toolbox.",
    "The references are box-based proxies; cleaned depth and foreground clutter can affect them.", "",
    "| Scene | Query | Sensor | Z10 (m) | fx | fy | cx | cy | Review |",
    "|---|---|---|---:|---:|---:|---:|---:|---|",
]
for index in chosen:
    r = manifest["records"][index]
    k = r["intrinsics"]
    lines.append(f"| {index+1} | {r['object_category']} | {r['sensor_type']} | {r['true_distance_m']:.3f} "
                 f"| {k['fx']:.4f} | {k['fy']:.4f} | {k['cx']:.4f} | {k['cy']:.4f} | {reviews[index][0]} |")
for index in chosen:
    r = manifest["records"][index]
    lines.extend(["", f"## Scene {index+1}: {r['object_category']} ({r['sensor_type']})",
                  "", reviews[index][1], "",
                  f"![Scene {index+1} with RGB, depth, intrinsics and distance](../data/sunrgbd-preview/previews/{index+1:02d}-{r['scene_id']}.jpg)"])
lines.extend(["", "## All selected scenes", "",
              "![40-scene contact sheet](../data/sunrgbd-preview/contact-sheet.jpg)", "",
              "Difficulty labels are an agent visual review and remain editable in review.csv.",
              "Unique means one annotated instance of the normalized query category; incomplete labels or grouped stacks can still introduce visual ambiguity.",
              "Approval is still pending. No --approve-preview command has been run.", ""])
Path("docs/dataset-preview-review.md").write_text("\n".join(lines), encoding="utf-8")
print("Recorded 40 difficulty labels and five representative previews; user approval remains pending.")


