#!/usr/bin/env python3
"""Passively record a joint's manually moved travel.

Torque is forced off for the selected joint; the script only reads the encoder.
Move the joint by hand through the range you want measured. Nothing is written
to the servo except the torque-off request.

    newgrp dialout
    scripts/sample_limits.py --joint shoulder_lift --seconds 120
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_config import load_config  # noqa: E402

CFG = load_config()
ENC = 4096
JOINTS = {
    "shoulder_pan": 1,
    "shoulder_lift": 2,
    "elbow_flex": 3,
    "wrist_flex": 4,
    "wrist_roll": 5,
    "gripper": 6,
}


def unwrap(last_raw, last_u, raw):
    if last_raw is None:
        return raw
    d = raw - last_raw
    if d > ENC // 2:
        d -= ENC
    elif d < -(ENC // 2):
        d += ENC
    return last_u + d


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default=CFG["port"])
    ap.add_argument("--baud", type=int, default=1_000_000)
    ap.add_argument("--joint", default="shoulder_lift", choices=list(JOINTS))
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--start-on-motion", type=int, default=0,
                    help="wait for this many counts of movement before starting the timer")
    ap.add_argument("--rate", type=float, default=30.0)
    ap.add_argument("--out", default="config/calibration/manual_limits.json")
    args = ap.parse_args()

    name = args.joint
    bus = SerialMotorsBus(args.port, {name: Motor(JOINTS[name], "sts3215", MotorNormMode.DEGREES)})
    bus.connect(handshake=False)
    bus.set_baudrate(args.baud)
    if bus.ping(name, num_retry=2) is None:
        sys.exit(f"{name} does not answer")
    bus.disable_torque(name)
    print(f"{name}: torque off, sampling {args.seconds:.0f} s. Move it by hand now.", flush=True)

    if args.start_on_motion > 0:
        first = int(bus.read("Present_Position", name, normalize=False, num_retry=1))
        print(f"waiting for {args.start_on_motion} counts of movement from raw {first} ...", flush=True)
        while True:
            raw = int(bus.read("Present_Position", name, normalize=False, num_retry=1))
            d = raw - first
            if d > ENC // 2:
                d -= ENC
            elif d < -(ENC // 2):
                d += ENC
            if abs(d) >= args.start_on_motion:
                break
            time.sleep(1 / args.rate)
        print("movement detected; timer starts now.", flush=True)

    last_raw = None
    last_u = None
    u_min = u_max = None
    raw_min = raw_max = None
    t0 = time.monotonic()
    next_report = t0
    while (elapsed := time.monotonic() - t0) < args.seconds:
        raw = int(bus.read("Present_Position", name, normalize=False, num_retry=1))
        u = unwrap(last_raw, last_u, raw)
        last_raw, last_u = raw, u
        if u_min is None or u < u_min:
            u_min, raw_min = u, raw
        if u_max is None or u > u_max:
            u_max, raw_max = u, raw
        if time.monotonic() >= next_report:
            next_report += 5.0
            print(f"  t={elapsed:5.1f}s raw {raw:4d}  unwrapped {u:6d}  "
                  f"span {u_max - u_min:4d}", flush=True)
        time.sleep(1.0 / args.rate)

    report = {
        "joint": name,
        "seconds": args.seconds,
        "raw_min": raw_min,
        "raw_max": raw_max,
        "unwrapped_min": u_min,
        "unwrapped_max": u_max,
        "span": u_max - u_min,
        "at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"done: raw {raw_min}..{raw_max}  span {report['span']}  -> {p}", flush=True)
    bus.disconnect(disable_torque=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
