"""SO-101 readiness audit, offline perception/planning and explicit execution."""
import argparse
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from .artifacts import new_run, provenance, save_observation, write_json
from .profile import ROOT, blockers, calibration_directory, example_profile, load_profile


def doctor(profile):
    dependencies = {}
    for name, package in (("numpy", "numpy"), ("scipy", "scipy"), ("cv2", "opencv-python-headless"),
                          ("torch", "torch"), ("transformers", "transformers"), ("pybullet", "pybullet"),
                          ("serial", "pyserial"), ("lerobot", "lerobot")):
        found = importlib.util.find_spec(name)
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            version = "distribution metadata unavailable"
        dependencies[name] = dict(available=found is not None, version=version)
    calibration = calibration_directory(profile)/(profile["robot_id"]+".json")
    from perception.runtime import MODEL_IDS, MODEL_REVISIONS
    cache = Path(os.environ.get("HF_HUB_CACHE", str(Path(os.environ["HF_HOME"])/"hub")))
    models = {name: {"snapshot": str(cache/("models--"+MODEL_IDS[name].replace("/","--"))/"snapshots"/MODEL_REVISIONS[name]),
                     "weights_present": (cache/("models--"+MODEL_IDS[name].replace("/","--"))/"snapshots"/
                                         MODEL_REVISIONS[name]/"model.safetensors").is_file()} for name in ("detect", "segment")}
    return dict(dependencies=dependencies, model_cache=models,
                camera_bridge_present=(ROOT/"deptrum_stream_aurora900/libdeptrum_bridge_v2.so").is_file(),
                robot_id=profile["robot_id"],
                follower_calibration_exists=calibration.is_file(),
                configured_port_visible=Path(profile["port"]).exists(),
                usb_visibility_note="A sandbox may hide device nodes; verify on the host before concluding disconnected",
                planning_blockers=blockers(profile), execution_blockers=blockers(profile, execution=True),
                action="No hardware opened, no dependencies installed, no calibration flags promoted")


def load_capture(folder):
    folder = Path(folder)
    rgb = np.asarray(Image.open(folder / "rgb.png").convert("RGB"))
    depth = np.load(folder / "depth_m.npy", allow_pickle=False)
    k = json.loads((folder / "intrinsics.json").read_text())
    if "fx" not in k:
        report = json.loads((folder / "report.json").read_text())
        k = report["projection_intrinsics"]
    return rgb, depth, k


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init-profile", help="Write a template with unknown physical values left null")
    init.add_argument("--output", type=Path, default=ROOT/"calibration/so101-hardware.json")
    audit = sub.add_parser("doctor", help="Read-only environment and measurement audit")
    audit.add_argument("--profile", type=Path)
    audit.add_argument("--output", type=Path)
    fk = sub.add_parser("fk", help="Inspect URDF link/TCP pose from measured joint angles; no hardware opened")
    fk.add_argument("--profile", type=Path, required=True)
    fk.add_argument("--joints-deg", type=float, nargs=5, required=True)
    fk.add_argument("--output", type=Path)
    for name in ("inspect", "plan", "run"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--prompt", required=True)
        cmd.add_argument("--profile", type=Path, required=name != "inspect")
        cmd.add_argument("--output", type=Path)
        if name != "run":
            cmd.add_argument("--capture", type=Path, required=True)
        if name == "plan":
            cmd.add_argument("--joints-deg", type=float, nargs=5, required=True)
            cmd.add_argument("--gripper-percent", type=float, required=True)
        if name == "run":
            cmd.add_argument("--execute", action="store_true", help="Allow motor commands after all physical evidence gates")
            cmd.add_argument("--reobservations", type=int, choices=(0, 1), default=1)
    args = parser.parse_args()
    # Do not silently download weights in a user's manually managed environment.
    os.environ.setdefault("SPATIALSENSE_OFFLINE", "1")
    try:
        if args.command == "init-profile":
            from calibration.cli import write_new
            write_new(args.output, example_profile())
            print("Template saved:", args.output, "\nUnknown values must be measured; execution remains disabled.")
            return
        profile = load_profile(args.profile) if args.profile else example_profile()
        if args.command == "doctor":
            result = doctor(profile)
            print(json.dumps(result, indent=2))
            if args.output:
                from calibration.cli import write_new
                write_new(args.output, result)
            return
        if args.command == "fk":
            import copy
            from .kinematics import PlanningModel
            from .profile import to_urdf
            link_profile = copy.deepcopy(profile)
            link_profile["link_from_tcp"] = np.eye(4).tolist()
            with PlanningModel(link_profile) as model:
                link = model.fk(to_urdf(profile, args.joints_deg))
            result = dict(base_from_gripper_link=link.tolist(), units="meters",
                          validated_physical_pose=False,
                          note="URDF prediction using configured signs/zeros, to compare with physical measurements")
            if profile.get("link_from_tcp") is not None:
                result["base_from_tcp"] = (link @ np.array(profile["link_from_tcp"])).tolist()
            print(json.dumps(result, indent=2))
            if args.output:
                from calibration.cli import write_new
                write_new(args.output, result)
            return
        output = args.output or new_run(args.command)
        if args.command == "run":
            from .execution import run
            result = run(profile, args.prompt, output, execute=args.execute, retries=args.reobservations)
            print("Saved:", output)
            print("Automatic evidence:", result["automatic_success"], "; video review required")
            if result.get("error"):
                parser.exit(2, result["error"]+"\n")
            return
        rgb, depth, k = load_capture(args.capture)
        from .pipeline import observe_target, prepare
        if args.command == "inspect" and (not args.profile or blockers(profile)):
            instruction, located = observe_target(rgb, depth, k, args.prompt)
            result = dict(status=located["status"], reason="perception_only; physical calibration incomplete",
                          instruction=instruction, localization=located, planning_blockers=blockers(profile))
        else:
            result = prepare(rgb, depth, k, args.prompt, profile)
        save_observation(output, rgb, depth, k, result,
                         profile=profile if not blockers(profile) else None)
        write_json(output / "provenance.json", provenance())
        if args.command == "plan" and result["status"] == "ok":
            from perception.grasp import masked_cloud
            from .planning import plan_pick_place
            mask = result["localization"]["mask"]
            plan = plan_pick_place(profile, result["geometry"], args.joints_deg, args.gripper_percent,
                object_points=masked_cloud(depth, mask, k, profile["base_from_camera"]),
                obstacle_points=masked_cloud(depth, ~mask, k, profile["base_from_camera"]))
            write_json(output / "plan.json", plan)
            print("Plan:", plan["status"], plan["reason"])
        print("Saved:", output)
        print("Perception:", result["status"], result["reason"])
    except (ValueError, RuntimeError, OSError, KeyError, ImportError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
