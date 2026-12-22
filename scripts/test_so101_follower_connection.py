"""Read the SO-101 follower's current joint positions without commanding motion.

Examples:
    .venv-linux/bin/python scripts/test_so101_follower_connection.py --list-ports
    .venv-linux/bin/python scripts/test_so101_follower_connection.py \
        --port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5AE7045188-if00

Choose the follower's port explicitly: leader and follower use similar USB boards.
This script uses the installed LeRobot SO101Follower class, but overrides its
configure/disconnect hooks because their default implementation writes motor
settings and changes torque state even when only positions are requested.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from serial.tools import list_ports


def show_ports() -> None:
    # Ignore the host's built-in ttyS* entries; SO-101 adapters enumerate as USB.
    ports = [info for info in list_ports.comports() if info.vid is not None]
    if not ports:
        print("No USB serial ports are visible to this Python process.")
        return

    by_id = Path("/dev/serial/by-id")
    for info in sorted(ports, key=lambda item: item.device):
        aliases = []
        if by_id.is_dir():
            aliases = [str(path) for path in by_id.iterdir() if path.resolve() == Path(info.device)]
        print(f"{info.device}: {info.description}")
        print(f"  USB ID: {info.vid:04x}:{info.pid:04x}" if info.vid is not None and info.pid is not None else "  USB ID: unknown")
        print(f"  serial: {info.serial_number or 'not reported'}")
        for alias in sorted(aliases):
            print(f"  stable path: {alias}")


def read_follower(port: str, robot_id: str) -> None:
    # LeRobot 0.6.1 exposes the requested aliases in robots.so_follower.
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    class ReadOnlySO101Follower(SO101Follower):
        """Retain LeRobot's bus, handshake and observations; skip motor writes."""

        def configure(self) -> None:
            # The stock configure() disables/enables torque and writes PID/mode.
            pass

        def disconnect(self) -> None:
            # The stock disconnect() disables torque; closing the serial port
            # without a torque command preserves the arm's pre-test state.
            if self.bus.is_connected:
                self.bus.disconnect(disable_torque=False)

    path = Path(port)
    if not path.exists():
        raise SystemExit(f"Port not found: {port}. Run with --list-ports and check the USB cable.")
    if not os.access(path, os.R_OK | os.W_OK):
        raise SystemExit(
            f"No read/write permission for {port}. On Linux, check `id -nG` and "
            "the port's group (`ls -l /dev/ttyACM*`). If it is dialout, add "
            "your user to dialout and sign out/in before retrying."
        )

    robot = ReadOnlySO101Follower(SO101FollowerConfig(port=port, id=robot_id, cameras={}))
    try:
        robot.connect(calibrate=False)
        print(f"Connected to {port} using LeRobot {robot.__class__.__name__}.")
        raw = robot.bus.sync_read("Present_Position", normalize=False)
        print("Current encoder positions (raw ticks):")
        for joint, ticks in raw.items():
            print(f"  {joint:16s} {ticks:>6}")

        if robot.calibration and robot.is_calibrated:
            observed = robot.get_observation()
            print("Calibrated positions (arm joints in degrees; gripper in 0–100% range):")
            for key, value in observed.items():
                if key.endswith(".pos"):
                    print(f"  {key.removesuffix('.pos'):16s} {value:>9.2f}")
        else:
            print(f"No matching calibration for id={robot_id!r}; raw ticks shown above.")
            print(f"LeRobot calibration path checked: {robot.calibration_fpath}")
    finally:
        robot.disconnect()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-ports", action="store_true", help="Show visible USB serial devices without connecting")
    parser.add_argument("--port", help="Explicit follower serial port; prefer /dev/serial/by-id/... on Linux")
    parser.add_argument("--id", default="follower", help="LeRobot calibration ID, default: follower")
    args = parser.parse_args()
    if args.list_ports:
        show_ports()
        return 0
    if not args.port:
        parser.error("--port is required to connect; identify the follower with --list-ports first")
    read_follower(args.port, args.id)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ConnectionError, OSError, RuntimeError) as exc:
        print(f"Connection/read failed: {exc}", file=sys.stderr)
        sys.exit(1)
