"""Read motor calibration registers and raw positions; never write calibration."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from calibration.cli import write_new
from .follower import Follower
from .profile import calibration_directory, load_profile


def audit(profile):
    with Follower(profile, require_matching_calibration=False) as follower:
        bus = follower.robot.bus
        live = {name: asdict(value) for name, value in bus.read_calibration().items()}
        cached = {name: asdict(value) for name, value in follower.robot.calibration.items()}
        raw = bus.sync_read("Present_Position", normalize=False)
        differences = {}
        for name in live:
            fields = {key: dict(file=cached.get(name, {}).get(key), device=value)
                      for key, value in live[name].items() if cached.get(name, {}).get(key) != value}
            if fields:
                differences[name] = fields
        result = dict(port=profile["port"], robot_id=profile["robot_id"],
                      calibration_file=str(calibration_directory(profile)/(profile["robot_id"]+".json")),
                      lerobot_is_calibrated=follower.calibration_matches, cached=cached, live=live,
                      differences=differences, raw_positions=raw,
                      actions="Read only: no configuration, calibration, torque or target writes")
        if follower.calibration_matches:
            arm, grip = follower.read()
            result.update(arm_deg=arm.tolist(), gripper_percent=grip)
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    try:
        result=audit(load_profile(args.profile))
        write_new(args.output,result)
        print(json.dumps(result,indent=2))
    except (ValueError,RuntimeError,OSError) as exc:
        parser.exit(2,f"error: {exc}\n")


if __name__=='__main__':
    main()
