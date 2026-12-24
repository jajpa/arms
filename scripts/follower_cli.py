#!/usr/bin/env python3
"""Command-line control for the calibrated SO-101 follower arm.

Body joints are commanded in degrees, relative to each joint's calibrated
mid-range. The gripper is commanded 0..100 (0 = closed, 100 = open).
Targets are clamped to the calibrated mechanical range and interpolated
smoothly over --duration seconds. The arm keeps holding after `move` and `home`;
`relax` takes it Home, lowers the gripper to the table and then turns torque off.

Examples:
    scripts/follower_cli.py state
    scripts/follower_cli.py move shoulder_pan=-20 elbow_flex=35 --duration 2
    scripts/follower_cli.py home
    scripts/follower_cli.py relax
    scripts/follower_cli.py                 # interactive REPL
"""

import argparse
import sys
import time
from pathlib import Path

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_config import (  # noqa: E402
    RELEASE_LOWER_SECONDS,
    RELEASE_SETTLE_SECONDS,
    connect_follower,
    far_from,
    load_config,
    release_seconds,
)

CFG = load_config()
DEFAULT_PORT = CFG["port"]
DEFAULT_ID = CFG["arm_id"]
CALIBRATION_DIR = CFG["calibration_dir"]
HOME = CFG["presets"]["Home"]

BODY = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
JOINTS = BODY + ["gripper"]
ENCODER_MAX = 4095  # 12-bit STS3215


def parse_targets(pairs):
    out = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"expected joint=value, got {pair!r}")
        joint, value = pair.split("=", 1)
        joint = joint.strip()
        if joint not in JOINTS:
            raise ValueError(f"unknown joint {joint!r}; choose from {', '.join(JOINTS)}")
        out[joint] = float(value)
    return out


class Arm:
    def __init__(self, port, arm_id, drive=True):
        """`drive=False` leaves the torque alone, so reading also works while the web console is running."""
        self.robot = SO101Follower(
            SO101FollowerConfig(port=port, id=arm_id, calibration_dir=CALIBRATION_DIR)
        )
        self.limits = self._limits_from_calibration()
        last = None
        for attempt in range(3):
            try:
                if drive:
                    connect_follower(self.robot)
                else:
                    self.robot.bus.connect()
                return
            except Exception as e:  # noqa: BLE001
                last = e
                time.sleep(0.8)
        raise RuntimeError(f"could not connect after 3 attempts: {last}")

    def _calibration(self):
        cal = getattr(self.robot.bus, "calibration", None) or getattr(self.robot, "calibration", None)
        if not cal:
            raise RuntimeError(
                f"no calibration for id {self.robot.id!r}; run scripts/calibrate-follower.sh first"
            )
        return cal

    def _limits_from_calibration(self):
        cal = self._calibration()
        limits = {}
        for joint in BODY:
            c = cal[joint]
            mid = (c.range_min + c.range_max) / 2.0
            lo = (c.range_min - mid) * 360.0 / ENCODER_MAX
            hi = (c.range_max - mid) * 360.0 / ENCODER_MAX
            limits[joint] = (round(lo, 1), round(hi, 1))
        limits["gripper"] = (0.0, 100.0)
        return limits

    def clamp(self, joint, value):
        lo, hi = self.limits[joint]
        clamped = max(lo, min(hi, value))
        if clamped != value:
            print(f"  ! {joint}: {value} outside [{lo}, {hi}], clamped to {clamped}")
        return clamped

    def state(self):
        return self.robot.get_observation()

    def print_state(self):
        obs = self.state()
        print(f"{'JOINT':<15} {'VALUE':>9}  UNIT     LIMITS")
        for joint in JOINTS:
            v = obs.get(f"{joint}.pos")
            unit = "%" if joint == "gripper" else "deg"
            lo, hi = self.limits[joint]
            print(f"{joint:<15} {v:>9.2f}  {unit:<7} [{lo}, {hi}]")

    def move(self, targets, duration=1.5, hz=50):
        targets = {j: self.clamp(j, v) for j, v in targets.items()}
        current = self.state()
        start = {j: current[f"{j}.pos"] for j in targets}
        steps = max(1, int(duration * hz))
        print("  target:", ", ".join(f"{j}={v:.2f}" for j, v in targets.items()))
        for i in range(1, steps + 1):
            a = i / steps
            action = {f"{j}.pos": start[j] + (targets[j] - start[j]) * a for j in targets}
            self.robot.send_action(action)
            time.sleep(1.0 / hz)

    def torque_is_on(self):
        return any(self.robot.bus.sync_read("Torque_Enable", normalize=False, num_retry=3).values())

    def relax(self):
        """Home, stand still, lower the gripper to the table, torque off."""
        if not self.torque_is_on():
            print("  torque is already off")
            return
        home = {j: HOME[j] for j in BODY}
        now = self.state()
        self.move(home, release_seconds({j: now[f"{j}.pos"] for j in BODY}, home))
        time.sleep(RELEASE_SETTLE_SECONDS)
        now = self.state()
        off = far_from(home, {j: now[f"{j}.pos"] for j in BODY})
        if off:
            raise RuntimeError(
                f"not released, still holding: the arm did not reach Home (degrees off: {off}). Clear what is "
                "in the way, or support the arm by hand and run: python -m motor_guard off"
            )
        self.move(CFG["rest_pose"], RELEASE_LOWER_SECONDS)
        time.sleep(RELEASE_SETTLE_SECONDS)
        self.robot.bus.disable_torque()
        print("  torque disabled")

    def close(self):
        """Close the connection. The torque stays as it is; the motor guard keeps watching."""
        try:
            if self.torque_is_on():
                print("The arm is holding. Release it with: scripts/follower_cli.py relax")
            self.robot.bus.disconnect(disable_torque=False)
        except Exception:  # noqa: BLE001
            pass


HELP = """commands:
  state                 print current joint values
  move j=v [j=v ...]    move joints smoothly (deg, gripper 0-100)
  home                  move to the Home preset
  limits                show clamped command ranges
  duration <seconds>    set interpolation time (default 1.5)
  relax                 go Home, lower the gripper, disable torque
  help                  this text
  quit                  the same as relax, then exit
"""


def repl(arm, duration):
    print("SO-101 follower command console. 'help' for commands, 'quit' to exit.")
    arm.print_state()
    while True:
        try:
            raw = input(f"follower[{duration:.1f}s]> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not raw:
            continue
        cmd, _, rest = raw.partition(" ")
        cmd = cmd.lower()
        try:
            if cmd in ("quit", "exit", "q"):
                arm.relax()
                break
            elif cmd in ("state", "s"):
                arm.print_state()
            elif cmd in ("help", "h", "?"):
                print(HELP)
            elif cmd == "limits":
                for joint in JOINTS:
                    print(f"  {joint:<15} {arm.limits[joint]}")
            elif cmd == "duration":
                duration = float(rest)
                print(f"  duration = {duration:.2f}s")
            elif cmd == "relax":
                arm.relax()
            elif cmd == "home":
                arm.move(HOME, duration)
                print("  done")
            elif cmd == "move":
                arm.move(parse_targets(rest.split()), duration)
                print("  done")
            else:
                print(f"  unknown command {cmd!r}; try 'help'")
        except Exception as e:  # noqa: BLE001
            print(f"  error: {type(e).__name__}: {e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", default=DEFAULT_PORT)
    parser.add_argument("--id", default=DEFAULT_ID)
    parser.add_argument("--duration", type=float, default=1.5)
    parser.add_argument("command", nargs="?", default="repl", choices=["repl", "state", "move", "home", "limits", "relax"])
    parser.add_argument("targets", nargs="*")
    args = parser.parse_args()

    if args.command == "limits":
        # Read-only: no serial port is opened.
        robot = SO101Follower(SO101FollowerConfig(port=args.port, id=args.id))
        cal = getattr(robot.bus, "calibration", None) or robot.calibration
        if not cal:
            sys.exit(f"no calibration for id {args.id!r}")
        for joint in BODY:
            c = cal[joint]
            mid = (c.range_min + c.range_max) / 2.0
            lo = (c.range_min - mid) * 360.0 / ENCODER_MAX
            hi = (c.range_max - mid) * 360.0 / ENCODER_MAX
            print(f"  {joint:<15} {lo:8.1f} .. {hi:8.1f} deg")
        print(f"  {'gripper':<15} {0.0:8.1f} .. {100.0:8.1f} %")
        return

    arm = Arm(args.port, args.id, drive=args.command not in ("state", "relax"))
    try:
        if args.command == "state":
            arm.print_state()
        elif args.command == "relax":
            arm.relax()
        elif args.command == "home":
            arm.move(HOME, args.duration)
        elif args.command == "move":
            arm.move(parse_targets(args.targets), args.duration)
        else:
            repl(arm, args.duration)
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        arm.close()


if __name__ == "__main__":
    main()
