#!/usr/bin/env python3
"""Calibrate one replaced joint by hand, then home and record its limits.

The joint's torque is released, so you move it through its full mechanical range
while the script samples the encoder. It then centers the joint, gives it a
half-turn homing offset, writes the measured range to the servo, and updates the
calibration JSON (backup kept).

Run:
    newgrp dialout
    scripts/calibrate_joint_manual.py --joint wrist_roll --seconds 45

The other joints are not touched. Support the arm while the joint is limp.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from lerobot.motors import Motor, MotorCalibration, MotorNormMode, SerialMotorsBus

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_config import load_config  # noqa: E402

CFG = load_config()
ENCODER_MAX = 4096  # wrap period
JOINTS = {
    "shoulder_pan": 1,
    "shoulder_lift": 2,
    "elbow_flex": 3,
    "wrist_flex": 4,
    "wrist_roll": 5,
    "gripper": 6,
}


def unwrap_step(last_raw, last_u, raw):
    if last_raw is None:
        return raw
    delta = raw - last_raw
    if delta > ENCODER_MAX // 2:
        delta -= ENCODER_MAX
    elif delta < -(ENCODER_MAX // 2):
        delta += ENCODER_MAX
    return last_u + delta


def signed_shift(raw_before, raw_after):
    d = raw_after - raw_before
    if d > ENCODER_MAX // 2:
        d -= ENCODER_MAX
    elif d < -(ENCODER_MAX // 2):
        d += ENCODER_MAX
    return d


def restore(bus, name, old):
    bus.write("Homing_Offset", name, old["homing_offset"], normalize=False)
    bus.write("Min_Position_Limit", name, old["range_min"], normalize=False)
    bus.write("Max_Position_Limit", name, old["range_max"], normalize=False)


def selftest() -> None:
    assert unwrap_step(4090, 4090, 5) == 4101
    assert unwrap_step(5, 5, 4090) == -6
    assert signed_shift(4090, 5) == 11
    assert signed_shift(5, 4090) == -11
    print("selftest OK")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", default=CFG["port"])
    parser.add_argument("--baud", type=int, default=1_000_000)
    parser.add_argument("--joint", default="wrist_roll", choices=list(JOINTS))
    parser.add_argument("--seconds", type=float, default=45.0)
    parser.add_argument("--min-span", type=int, default=300)
    parser.add_argument("--max-span", type=int, default=4000)
    parser.add_argument("--calibration", default=CFG["calibration_file"])
    parser.add_argument("--apply", action="store_true", help="write the calibration JSON and servo")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()

    if args.selftest:
        selftest()
        return 0

    name, motor_id = args.joint, JOINTS[args.joint]
    bus = SerialMotorsBus(args.port, {name: Motor(motor_id, "sts3215", MotorNormMode.DEGREES)})
    bus.connect(handshake=False)
    bus.set_baudrate(args.baud)
    if bus.ping(name, num_retry=2) is None:
        bus.disconnect(disable_torque=False)
        sys.exit(f"{name} (id {motor_id}) does not answer; check power and cabling")

    old = {
        "homing_offset": int(bus.read("Homing_Offset", name, normalize=False)),
        "range_min": int(bus.read("Min_Position_Limit", name, normalize=False)),
        "range_max": int(bus.read("Max_Position_Limit", name, normalize=False)),
    }
    print(f"{name} id {motor_id}: start offset {old['homing_offset']} "
          f"limits {old['range_min']}..{old['range_max']}")

    bus.disable_torque(name)
    bus.reset_calibration([name])
    print(f"  reset for free movement: offset 0, limits 0..{ENCODER_MAX - 1}")
    print(f"\nTORQUE IS OFF. Move {name} slowly through its FULL range by hand.")
    print(f"Sampling for {args.seconds:.0f} s; support the arm.\n")

    last_raw = None
    last_u = None
    u_min = u_max = None
    t0 = time.monotonic()
    next_report = t0
    while (elapsed := time.monotonic() - t0) < args.seconds:
        raw = int(bus.read("Present_Position", name, normalize=False, num_retry=1))
        last_u = unwrap_step(last_raw, last_u, raw) if last_raw is not None else raw
        last_raw = raw
        u_min = last_u if u_min is None else min(u_min, last_u)
        u_max = last_u if u_max is None else max(u_max, last_u)
        if time.monotonic() >= next_report:
            next_report += 3.0
            print(f"  t={elapsed:4.1f}s raw {raw:4d}  span so far {u_max - u_min:4d}", flush=True)
        time.sleep(1 / 30)

    span = u_max - u_min
    print(f"\nmeasured span {span} counts ({span * 360.0 / ENCODER_MAX:.1f} deg), "
          f"min {u_min}, max {u_max}")
    if not (args.min_span <= span <= args.max_span):
        restore(bus, name, old)
        bus.disconnect(disable_torque=False)
        sys.exit(f"span outside {args.min_span}..{args.max_span}; servo restored. "
                 "Move the joint through both mechanical stops and retry.")

    mid_u = (u_min + u_max) // 2
    mid_raw = mid_u % ENCODER_MAX
    cur_u = last_u

    # Move to the range midpoint in 10-count steps, following the unwrapped path.
    print(f"moving to midpoint raw {mid_raw} (unwrapped {mid_u})")
    bus.enable_torque(name)
    direction = 1 if mid_u >= cur_u else -1
    u = cur_u
    while abs(mid_u - u) > 5:
        u += direction * min(10, abs(mid_u - u))
        bus.write("Goal_Position", name, u % ENCODER_MAX, normalize=False)
        time.sleep(0.05)
    time.sleep(0.6)
    at_mid = int(bus.read("Present_Position", name, normalize=False))

    print("setting half-turn homing")
    bus.set_half_turn_homings([name])
    new_offset = int(bus.read("Homing_Offset", name, normalize=False))
    after = int(bus.read("Present_Position", name, normalize=False))
    shift = signed_shift(mid_raw, after)
    new_min = (u_min + shift) % ENCODER_MAX
    new_max = (u_max + shift) % ENCODER_MAX
    print(f"  offset {old['homing_offset']} -> {new_offset}; present {at_mid} -> {after}; "
          f"shift {shift:+d}")
    print(f"  new range {new_min}..{new_max} (span {new_max - new_min})")

    if not (0 <= new_min < after < new_max <= ENCODER_MAX - 1):
        print("range would wrap or is not centered; restoring the previous offset")
        restore(bus, name, old)
        bus.disconnect(disable_torque=False)
        sys.exit("calibration aborted; servo restored")

    cal = MotorCalibration(
        id=motor_id,
        drive_mode=0,
        homing_offset=new_offset,
        range_min=new_min,
        range_max=new_max,
    )
    if args.apply:
        bus.write_calibration({name: cal})
        path = Path(args.calibration)
        data = json.loads(path.read_text())
        backup = path.with_suffix(path.suffix + f".bak-{time.strftime('%Y%m%d_%H%M%S')}")
        backup.write_text(path.read_text())
        data[name] = {
            "id": motor_id,
            "drive_mode": 0,
            "homing_offset": new_offset,
            "range_min": new_min,
            "range_max": new_max,
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=4) + "\n")
        tmp.replace(path)
        norm = bus.read("Present_Position", name)
        print(f"\ncalibrated {name}: offset {new_offset}, range {new_min}..{new_max}")
        print(f"  live position now {norm:.1f} deg (mid-range should be ~0)")
        print(f"  saved {path}; backup {backup}")
    else:
        print("\nreport only; pass --apply to write the servo and JSON")

    bus.disconnect(disable_torque=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
