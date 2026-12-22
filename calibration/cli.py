"""Offline physical calibration checks and evidence-based profile updates."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

from .hardware import check_alignment_edges, check_depth_references, fit_handeye, kinematics_signature
from control.robot.profile import CHECKS, ROOT, load_profile, measurement_signature


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, flag in (("depth", "references"), ("alignment", "annotations")):
        cmd = sub.add_parser(name)
        cmd.add_argument("--"+flag, type=Path, required=True)
        cmd.add_argument("--output", type=Path, required=True)
    fit = sub.add_parser("handeye")
    fit.add_argument("--samples", type=Path, required=True, help="Directory containing one folder per stationary sample")
    fit.add_argument("--holdout", type=int, default=5)
    fit.add_argument("--output", type=Path, required=True)
    adopt = sub.add_parser("adopt")
    adopt.add_argument("--profile", type=Path, required=True)
    adopt.add_argument("--check", choices=CHECKS, required=True)
    adopt.add_argument("--evidence", type=Path, required=True)
    adopt.add_argument("--output", type=Path, required=True, help="New profile; never overwrite old calibration")
    args = parser.parse_args()
    try:
        if args.command == "depth":
            result = check_depth_references(json.loads(args.references.read_text()))
        elif args.command == "alignment":
            result = check_alignment_edges(json.loads(args.annotations.read_text()))
        elif args.command == "handeye":
            paths = sorted(args.samples.glob("**/handeye_sample.json"))
            samples = [{**json.loads(p.read_text()), "source": str(p)} for p in paths]
            result = fit_handeye(samples, holdout=args.holdout)
            result["kinematics_signature"] = samples[0]["kinematics_signature"]
            result["intrinsics"] = samples[0]["intrinsics"]
            result["sample_sha256"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        else:
            profile = load_profile(args.profile)
            evidence = json.loads(args.evidence.read_text())
            if evidence.get("check") != args.check or evidence.get("passed") is not True:
                raise ValueError("Evidence must name this check and explicitly pass it")
            if not evidence.get("criteria"):
                raise ValueError("Evidence must document criteria and measured/manual findings")
            if args.check == "handeye":
                if evidence["kinematics_signature"] != kinematics_signature(profile):
                    raise ValueError("Hand-eye evidence uses another joint mapping or URDF")
                if evidence["intrinsics"] != profile["intrinsics"]:
                    raise ValueError("Hand-eye evidence uses another RGB calibration")
                profile["base_from_camera"] = evidence["base_from_camera"]
                profile["verification"]["workspace"]["verified"] = False
            path = args.evidence.resolve()
            try:
                path = path.relative_to(ROOT)
            except ValueError:
                pass
            profile["verification"][args.check] = dict(verified=True, evidence=str(path),
                sha256=hashlib.sha256(args.evidence.read_bytes()).hexdigest(),
                measurement_signature=measurement_signature(profile, args.check))
            profile.pop("_directory", None)
            result = profile
        write_new(args.output, result)
        print("Saved:", args.output)
        if "passed" in result:
            print("Passed:", result["passed"])
            if not result["passed"]:
                parser.exit(3, "Physical check did not pass. Inspect the report; profile remains unchanged.\n")
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
