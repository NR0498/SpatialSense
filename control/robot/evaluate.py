"""Predeclared single-pipeline scene manifest and video-adjudicated results.

No robot control, SmolVLA comparison, or fabricated hardware success rates.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from calibration.cli import write_new
from .profile import load_profile, profile_digest
from .prompt import parse_instruction


def make_manifest(profile, objects, *, seed=20261022):
    development = [o for o in objects if o["split"] == "development"]
    heldout = [o for o in objects if o["split"] == "heldout"]
    if len(development) != 6 or len(heldout) != 2 or len({o["id"] for o in objects}) != 8:
        raise ValueError("Provide six development and two distinct held-out objects")
    bounds = np.asarray(profile["workspace_xy"], float)
    low, high = bounds[:, 0]+.025, bounds[:, 1]-.025
    if np.any(high-low < .08):
        raise ValueError("Measured workspace too small for this reserved-position protocol")
    rng = np.random.default_rng(seed)
    dividing_x = low[0]+.65*(high[0]-low[0])
    scenes = []
    for group in ("familiar", "reserved_positions", "unseen_objects"):
        pool = heldout if group == "unseen_objects" else development
        for index in range(24):
            target = pool[index % len(pool)]
            lo, hi = low.copy(), high.copy()
            if group == "familiar":
                hi[0] = dividing_x-.005
            elif group == "reserved_positions":
                lo[0] = dividing_x+.005
            xy = rng.uniform(lo, hi)
            present = [dict(id=target["id"], xy_m=xy.tolist(), yaw_rad=float(rng.uniform(-np.pi,np.pi)))]
            # Half the scenes are single-object; the rest contain 1-3 distractors.
            count = 1 if index % 2 == 0 else int(rng.integers(2,5))
            distractors = [o for o in development if o["id"] != target["id"]]
            rng.shuffle(distractors)
            for obj in distractors[:count-1]:
                for _ in range(100):
                    pos = rng.uniform(low, high)
                    if all(np.linalg.norm(pos-np.asarray(p["xy_m"])) > .06 for p in present):
                        break
                else:
                    raise ValueError("Cannot place distractors with 6cm separation in measured workspace")
                present.append(dict(id=obj["id"],xy_m=pos.tolist(),yaw_rad=float(rng.uniform(-np.pi,np.pi))))
            scenes.append(dict(scene_id=f"{group}-{index+1:02d}", group=group, target_id=target["id"],
                               prompt=parse_instruction(target["description"])["instruction"], objects=present,
                               reset_reference_photo=None))
    return dict(schema_version=1, seed=seed, profile_sha256=profile_digest(profile), objects=objects,
                development_position_bounds_xy_m=[[low[0],dividing_x-.005],[low[1],high[1]]],
                rule="Do not develop on reserved positions/heldout objects; record actual reset photo and deviations",
                primary_timeout_s=60,recovery_timeout_s=60,max_attempts=2,
                success_rule="Correct target; lift>=5cm for1s; fully inside tray; stable>=3s; no assistance",
                evaluation="our pipeline only; no VLA comparison", scenes=scenes)


def summarize(manifest, reviews):
    scenes = {s["scene_id"]: s for s in manifest["scenes"]}
    rows = []; seen = set()
    required = ("correct_object", "lift_5cm_1s", "inside_tray", "stable_3s")
    for review in reviews:
        scene_id = review["scene_id"]
        if scene_id not in scenes or scene_id in seen:
            raise ValueError("Unknown or duplicate reviewed scene")
        seen.add(scene_id)
        if review.get("reviewed") is not True or not review.get("reviewer"):
            raise ValueError("Scored outcomes require explicit video adjudication and reviewer")
        if not Path(review["video"]).is_file():
            raise ValueError("Reviewed video file missing")
        attempts = review["attempts"]
        if not 1 <= len(attempts) <= 2:
            raise ValueError("Record one or two attempts per scene")
        successes = []
        for i, attempt in enumerate(attempts):
            if not all(type(attempt.get(k)) is bool for k in (*required,"human_assistance")):
                raise ValueError("Each outcome criterion must be explicitly true/false")
            elapsed = attempt["elapsed_s"]
            if not np.isfinite(elapsed) or elapsed < 0:
                raise ValueError("Elapsed time must be nonnegative and finite")
            successes.append(bool(all(attempt[k] for k in required) and not attempt["human_assistance"] and elapsed <= 60))
        final = any(successes)
        category = "success" if final else review["failure_category"]
        if category not in ("success","perception","calibration/reach","grasp-mechanics","execution","abstention","infrastructure"):
            raise ValueError("Unknown failure category")
        rows.append(dict(scene_id=scene_id,group=scenes[scene_id]["group"],
                         first_attempt_success=successes[0],recovery_assisted_success=final,
                         attempts=len(attempts),elapsed_s=sum(a["elapsed_s"] for a in attempts),category=category))
    groups = {}
    for group in ("overall","familiar","reserved_positions","unseen_objects"):
        subset = rows if group == "overall" else [r for r in rows if r["group"] == group]
        n = len(subset); success = sum(r["first_attempt_success"] for r in subset)
        # Wilson interval, suitable for small samples and rates of zero or one.
        if n:
            z=1.96; rate=success/n; denominator=1+z*z/n
            center=(rate+z*z/(2*n))/denominator
            radius=z*np.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/denominator
            interval=[float(center-radius),float(center+radius)]
        else:
            interval=None
        groups[group]=dict(reviewed=n,first_attempt_successes=success,
            recovery_assisted_successes=sum(r["recovery_assisted_success"] for r in subset),
            first_attempt_wilson_95=interval,
            failures={c:sum(r["category"]==c for r in subset) for c in
                      ("perception","calibration/reach","grasp-mechanics","execution","abstention","infrastructure")})
    return dict(planned=len(scenes),reviewed=len(rows),pending=len(scenes)-len(rows),groups=groups,rows=rows,
                note="All reviewed failures/abstentions retained. Unreviewed automatic evidence is not a success.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    create=sub.add_parser("manifest")
    create.add_argument("--profile",type=Path,required=True)
    create.add_argument("--objects",type=Path,required=True)
    create.add_argument("--seed",type=int,default=20261022)
    create.add_argument("--output",type=Path,required=True)
    score=sub.add_parser("summarize")
    score.add_argument("--manifest",type=Path,required=True)
    score.add_argument("--reviews",type=Path,required=True)
    score.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    try:
        if args.command=="manifest":
            result=make_manifest(load_profile(args.profile),json.loads(args.objects.read_text()),seed=args.seed)
        else:
            result=summarize(json.loads(args.manifest.read_text()),json.loads(args.reviews.read_text()))
        write_new(args.output,result)
        if args.command=="summarize" and result["rows"]:
            with args.output.with_suffix('.csv').open('x',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(result['rows'][0]))
                writer.writeheader();writer.writerows(result['rows'])
        print("Saved:",args.output)
    except (ValueError,KeyError,OSError,TypeError) as exc:
        parser.exit(2,f"error: {exc}\n")


if __name__=="__main__":
    main()
