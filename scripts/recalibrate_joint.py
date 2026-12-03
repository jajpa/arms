#!/usr/bin/env python3
"""Recalibrate a single joint without redoing the whole arm.

Records the joint's real mechanical range (instead of treating a full-turn
joint as the whole encoder), writes the new homing offset and position limits
to the servo, and updates the saved calibration JSON.

Run with serial access:
    newgrp dialout   # then:
    scripts/recalibrate_joint.py --joint wrist_roll
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from lerobot.motors import Motor, MotorCalibration, MotorNormMode, SerialMotorsBus

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_config import load_config  # noqa: E402

CFG = load_config()
DEV = CFG["port"]
ENCODER_MAX = 4095

JOINTS = {
    "shoulder_pan": 1,
    "shoulder_lift": 2,
    "elbow_flex": 3,
    "wrist_flex": 4,
    "wrist_roll": 5,
    "gripper": 6,
}


def calibration_path(_arm_id=None):
    return Path(CFG["calibration_file"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", default=DEV)
    parser.add_argument("--id", default=CFG["arm_id"])
    parser.add_argument("--joint", default="wrist_roll", choices=list(JOINTS))
    parser.add_argument("--json", dest="json_path", help="calibration JSON (default: config/calibration/<id>.json)")
    args = parser.parse_args()

    path = Path(args.json_path) if args.json_path else calibration_path(args.id)
    if not path.is_file():
        sys.exit(f"calibration file not found: {path}")
    data = json.loads(path.read_text())
    if args.joint not in data:
        sys.exit(f"{args.joint} missing from {path}")
    old = MotorCalibration(**data[args.joint])

    motors = {
        name: Motor(
            motor_id,
            "sts3215",
            MotorNormMode.RANGE_0_100 if name == "gripper" else MotorNormMode.DEGREES,
        )
        for name, motor_id in JOINTS.items()
    }
    bus = SerialMotorsBus(args.port, motors)
    bus.connect()
    try:
        print(f"Recalibrating {args.joint}: current offset={old.homing_offset} range={old.range_min}..{old.range_max}")
        print("Torque will be released; move the joint by hand when prompted.\n")
        try:
            new = bus.record_calibration("position", full_turn_motors=[], motors=[args.joint])
            cal = new[args.joint]
            bus.write_calibration(new)
        except KeyboardInterrupt:
            print("\nAborted — restoring the previous calibration to the servo.")
            bus.write_calibration({args.joint: old})
            raise

        data[args.joint] = asdict(cal)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=4) + "\n")
        os.replace(tmp, path)

        span_deg = (cal.range_max - cal.range_min) * 360.0 / ENCODER_MAX
        mid = (cal.range_min + cal.range_max) / 2.0
        lo = (cal.range_min - mid) * 360.0 / ENCODER_MAX
        hi = (cal.range_max - mid) * 360.0 / ENCODER_MAX
        print(f"\n{args.joint} calibrated:")
        print(f"  homing_offset = {cal.homing_offset}")
        print(f"  range         = {cal.range_min}..{cal.range_max} ({span_deg:.1f} deg of travel)")
        print(f"  commands      = {lo:.1f} .. {hi:.1f} deg")
        print(f"  saved         = {path}")
    finally:
        bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
