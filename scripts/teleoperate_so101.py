"""Check both SO-101 calibration files, then optionally launch teleoperation.

Paths are anchored to this project, regardless of the terminal working directory.
Default is read-only; --run explicitly starts the standard LeRobot teleoperator.
"""
import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

FOLLOWER_PORT = '/dev/serial/by-id/usb-1a86_USB_Single_Serial_5AE7045188-if00'
LEADER_PORT = '/dev/serial/by-id/usb-1a86_USB_Single_Serial_5AE7045021-if00'


def teleop_command(fps, step):
    return [sys.executable, '-m', 'lerobot.scripts.lerobot_teleoperate',
            '--robot.type=so101_follower', f'--robot.port={FOLLOWER_PORT}',
            '--robot.id=so101_follower',
            f'--robot.calibration_dir={ROOT / "calibration/lerobot/so_follower"}',
            f'--robot.max_relative_target={step}', '--teleop.type=so101_leader',
            f'--teleop.port={LEADER_PORT}', '--teleop.id=my_leader_arm',
            f'--teleop.calibration_dir={ROOT / "calibration/lerobot/so_leader"}',
            f'--fps={fps}']


def check_leader():
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

    class ReadOnlyLeader(SO101Leader):
        def configure(self):
            pass

        def disconnect(self):
            if self.bus.is_connected:
                self.bus.disconnect(disable_torque=False)

    leader = ReadOnlyLeader(SO101LeaderConfig(
        port=LEADER_PORT, id='my_leader_arm', use_degrees=True,
        calibration_dir=ROOT / 'calibration/lerobot/so_leader'))
    try:
        leader.connect(calibrate=False)
        live = {k: asdict(v) for k, v in leader.bus.read_calibration().items()}
        cached = {k: asdict(v) for k, v in leader.calibration.items()}
        return dict(calibration_file=str(leader.calibration_fpath), matches=bool(cached) and live == cached,
                    differences={k: dict(file=cached.get(k), device=v)
                                 for k, v in live.items() if cached.get(k) != v})
    finally:
        leader.disconnect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='Start motion-capable teleoperation after both checks pass')
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--max-relative-target', type=float, default=.5)
    args = parser.parse_args()
    if not 1 <= args.fps <= 60 or not math.isfinite(args.max_relative_target) or not 0 < args.max_relative_target <= 2:
        parser.error('Use fps 1..60 and a finite per-action limit in (0, 2]')
    from control.robot.calibration_audit import audit
    from control.robot.profile import load_profile
    profile = load_profile(ROOT / 'calibration/so101-hardware.json')
    if profile['port'] != FOLLOWER_PORT or profile['robot_id'] != 'so101_follower':
        parser.error('Hardware profile differs from launcher identity; reconcile configuration first')
    try:
        follower = audit(profile)
        leader = check_leader()
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(2, f'Calibration check failed: {exc}\n')
    print(json.dumps(dict(follower_matches=follower['lerobot_is_calibrated'],
                          follower_file=follower['calibration_file'],
                          follower_differences=follower['differences'], leader=leader), indent=2), flush=True)
    if not follower['lerobot_is_calibrated'] or not leader['matches']:
        parser.exit(2, 'Calibration mismatch: teleoperation not started; no calibration written.\n')
    if args.run:
        command = teleop_command(args.fps, args.max_relative_target)
        os.chdir(ROOT)
        os.execv(command[0], command)
    print('Both calibration checks passed. Read-only check complete; use --run to teleoperate.')


if __name__ == '__main__':
    main()
