#!/usr/bin/env python3
"""Calibrate one joint by driving it slowly into both mechanical stops.

Unlike a hand sweep this works while the joint is powered: small position steps
are sent until the encoder stops moving and the load rises, then the motor backs
off and the other direction is measured. The path is followed across the encoder
wrap, so a joint whose reachable arc straddles 0/4095 is handled.

The joint is then moved to the middle of the measured arc, given a half-turn
homing offset, and the new ``range_min``/``range_max`` are written to the servo
and to the calibration JSON (backup kept).

Run:
    newgrp dialout
    scripts/calibrate_joint_motorized.py --joint wrist_roll --apply

Only the selected joint is moved. Keep the arm clear of the table and objects;
a stop is detected by load, so external contact looks like an end.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from lerobot.motors import Motor, MotorCalibration, MotorNormMode, SerialMotorsBus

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
ALARM_BITS = 0x04 | 0x08 | 0x20


def shortest(delta: int) -> int:
    delta %= ENC
    return delta - ENC if delta > ENC // 2 else delta


@dataclass
class Params:
    step: int = 8
    period: float = 0.06
    stall_eps: int = 2
    stall_samples: int = 3
    load_pct: float = 15.0
    load_delta: float = 12.0
    load_max: float = 70.0
    backoff: int = 30
    max_travel: int = 4300
    timeout: float = 90.0
    trace: bool = False
    # Load above the free-travel baseline that marks first contact with the stop.
    contact_delta: float = 3.0


class Probe:
    def __init__(self, bus, name: str, p: Params):
        self.bus, self.name, self.p = bus, name, p

    def _read(self, reg):
        return self.bus.read(reg, self.name, normalize=False, num_retry=1)

    def _write(self, value):
        self.bus.write("Goal_Position", self.name, value % ENC, normalize=False)

    def find_end(self, direction: int) -> dict:
        p = self.p
        start = int(self._read("Present_Position"))
        last = start
        goal = start
        still = 0
        reversal = 0
        traveled = 0
        baseline = None
        contact = None
        peak = 0.0
        reason = "timeout"
        t0 = time.monotonic()

        while True:
            goal = (goal + direction * p.step) % ENC
            self._write(goal)
            time.sleep(p.period)

            pos = int(self._read("Present_Position"))
            load = abs(int(self._read("Present_Load"))) / 10.0
            status = int(self._read("Status"))
            delta = shortest(pos - last)
            moved = abs(delta)
            traveled += moved
            peak = max(peak, load)
            last = pos
            if p.trace:
                print(f"    goal {goal:4d} pos {pos:4d} load {load:4.1f}%", flush=True)
            if contact is None and baseline is not None and load >= baseline + p.contact_delta:
                contact = pos

            if status & ALARM_BITS:
                reason = "alarm"
                break
            if load >= p.load_max:
                reason = "load"
                break

            # The servo taking the long way around the wrap shows up as the
            # position moving opposite to the command.
            if delta * direction < 0 and moved > p.step * 1.5:
                reversal += 1
                if reversal >= 3:
                    # Jitter at a stop also reads as a reversal; require load.
                    threshold = max(p.load_pct, (baseline or 0.0) + p.load_delta)
                    reason = "stall" if load >= threshold else "reversal"
                    break
            else:
                reversal = 0

            if traveled < p.backoff:
                # Still breaking static friction, not at a stop. A joint that is blocked
                # from the start ends at load_max instead.
                pass
            elif moved <= p.stall_eps:
                still += 1
                if still >= p.stall_samples:
                    threshold = max(p.load_pct, (baseline or 0.0) + p.load_delta)
                    reason = "stall" if load >= threshold else "stuck"
                    break
            else:
                still = 0
                baseline = load if baseline is None else 0.9 * baseline + 0.1 * load

            if traveled >= p.max_travel:
                reason = "travel"
                break
            if time.monotonic() - t0 >= p.timeout:
                reason = "timeout"
                break

        end = int(self._read("Present_Position"))
        back = (end - direction * p.backoff) % ENC
        self._write(back)
        time.sleep(0.4)
        back_pos = int(self._read("Present_Position"))
        return {
            "end": end,
            "contact": end if contact is None else contact,
            "backoff_pos": back_pos,
            "reason": reason,
            "load_pct": round(peak, 1),
            "baseline_pct": round(baseline, 1) if baseline is not None else None,
            "travel": traveled,
            "seconds": round(time.monotonic() - t0, 2),
            "valid": reason in ("stall", "load", "alarm"),
        }

    def move_to(self, target: int, direction: int, max_steps: int = 600) -> int:
        p = self.p
        # Step the goal, not the present position: a goal only `step` ahead of a
        # joint held by friction (e.g. jaws resting closed) never makes it move.
        goal = int(self._read("Present_Position"))
        for _ in range(max_steps):
            if abs(shortest(target - goal)) <= p.step:
                break
            goal = (goal + direction * p.step) % ENC
            self._write(goal)
            time.sleep(p.period)
            if p.trace:
                pos = int(self._read("Present_Position"))
                print(f"    to {target:4d} goal {goal:4d} pos {pos:4d}", flush=True)
        self._write(target)
        time.sleep(0.5)
        return int(self._read("Present_Position"))


def rehome(bus, name, desired: int) -> int:
    """Torque off and set the homing offset so the joint reads `desired` where it is.

    Position mode cannot cross the 4095/0 wrap (the servo runs the long way round
    into the stop, which reads as a false end), so each sweep starts with the whole
    turn ahead of it. Returns the shift (new reading - old reading)."""
    bus.disable_torque(name)  # the servo ignores calibration writes while torque is on
    before = int(bus.read("Present_Position", name, normalize=False))
    bus.write("Homing_Offset", name, 0, normalize=False)
    bus.write("Min_Position_Limit", name, 0, normalize=False)
    bus.write("Max_Position_Limit", name, ENC - 1, normalize=False)
    time.sleep(0.2)
    raw = int(bus.read("Present_Position", name, normalize=False))
    offset = (raw - desired + ENC // 2) % ENC - ENC // 2
    bus.write("Homing_Offset", name, offset, normalize=False)
    for _ in range(20):
        time.sleep(0.1)
        now = int(bus.read("Present_Position", name, normalize=False))
        if abs(shortest(now - desired)) <= 10:
            # A goal left from the old frame would make the joint jump on torque-on.
            bus.write("Goal_Position", name, now, normalize=False)
            return shortest(now - before)
    raise RuntimeError(f"homing offset did not take effect (reads {now}, wanted {desired})")


def restore(bus, name, old):
    bus.write("Homing_Offset", name, old["homing_offset"], normalize=False)
    bus.write("Min_Position_Limit", name, old["range_min"], normalize=False)
    bus.write("Max_Position_Limit", name, old["range_max"], normalize=False)


class FakeBus:
    """Arc 3800..2000 across the wrap, blocked outside it."""

    def __init__(self):
        self.pos = 3900
        self.blocked = False

    @staticmethod
    def _inside(p):
        return p >= 3800 or p <= 2000

    def read(self, reg, name, normalize=False, num_retry=1):
        if reg == "Present_Position":
            return self.pos
        if reg == "Present_Load":
            return 400 if self.blocked else 0
        if reg == "Status":
            return 0
        raise KeyError(reg)

    def write(self, reg, name, value, normalize=False):
        delta = shortest(value - self.pos)
        cand = (self.pos + delta) % ENC
        if self._inside(cand):
            self.pos = cand
            self.blocked = False
        else:
            self.pos = 2000 if delta > 0 else 3800
            self.blocked = True


def selftest() -> None:
    p = Params(period=0.0, stall_samples=3)
    fake = FakeBus()
    probe = Probe(fake, "test", p)
    a = probe.find_end(+1)
    b = probe.find_end(-1)
    span = p.backoff + b["travel"]
    print("selftest:", a["end"], a["reason"], "|", b["end"], b["reason"], "span", span)
    assert a["valid"] and b["valid"], (a, b)
    assert a["end"] == 2000, a
    assert b["end"] == 3800, b
    assert 2200 <= span <= 2400, span
    print("selftest OK")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default=CFG["port"])
    ap.add_argument("--baud", type=int, default=1_000_000)
    ap.add_argument("--joint", default="wrist_roll", choices=list(JOINTS))
    ap.add_argument("--step", type=int, default=8)
    ap.add_argument("--rate", type=float, default=16.0)
    ap.add_argument("--load-pct", type=float, default=15.0)
    ap.add_argument("--load-delta", type=float, default=12.0)
    ap.add_argument("--load-max", type=float, default=70.0)
    ap.add_argument("--backoff", type=int, default=30)
    ap.add_argument("--timeout", type=float, default=90.0)
    ap.add_argument("--min-span", type=int, default=300)
    ap.add_argument("--max-span", type=int, default=4000)
    ap.add_argument("--calibration", default=CFG["calibration_file"])
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--trace", action="store_true", help="print position and load at every step")
    ap.add_argument("--range-at-contact", action="store_true",
                    help="end the range where the load first rises at each stop, not where it stalls "
                         "(for a compliant stop such as the ParaFlex fins, so 0/100 %% never squeeze)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return 0

    p = Params(
        step=args.step, period=1.0 / args.rate,
        load_pct=args.load_pct, load_delta=args.load_delta, load_max=args.load_max,
        backoff=args.backoff, timeout=args.timeout, trace=args.trace,
    )
    name, motor_id = args.joint, JOINTS[args.joint]
    bus = SerialMotorsBus(args.port, {name: Motor(motor_id, "sts3215", MotorNormMode.DEGREES)})
    bus.connect(handshake=False)
    bus.set_baudrate(args.baud)
    if bus.ping(name, num_retry=2) is None:
        bus.disconnect(disable_torque=False)
        sys.exit(f"{name} (id {motor_id}) does not answer")

    old = {
        "homing_offset": int(bus.read("Homing_Offset", name, normalize=False)),
        "range_min": int(bus.read("Min_Position_Limit", name, normalize=False)),
        "range_max": int(bus.read("Max_Position_Limit", name, normalize=False)),
    }
    print(f"{name} id {motor_id}: offset {old['homing_offset']} "
          f"limits {old['range_min']}..{old['range_max']}")
    probe = Probe(bus, name, p)
    # Leave each sweep the whole turn: read the start near the bottom of the encoder
    # before sweeping +, and the + end near the top before sweeping -.
    edge = p.backoff + 4 * p.step

    try:
        rehome(bus, name, edge)
        bus.enable_torque(name)
        print(f"finding one end at {p.step} counts / {p.period:.3f} s")
        a = probe.find_end(+1)
        print(f"  + stop {a['end']:4d}  {a['reason']:7s} load {a['load_pct']:4.1f}% "
              f"contact {a['contact']:4d} travel {a['travel']:4d} {a['seconds']:5.1f}s")
        shift = rehome(bus, name, ENC - 1 - edge)
        a["end"] = (a["end"] + shift) % ENC
        a["contact"] = (a["contact"] + shift) % ENC
        bus.enable_torque(name)
        b = probe.find_end(-1)
        span = (a["end"] - b["end"]) % ENC
        print(f"  − stop {b['end']:4d}  {b['reason']:7s} load {b['load_pct']:4.1f}% "
              f"contact {b['contact']:4d} travel {b['travel']:4d} {b['seconds']:5.1f}s  arc {span}")

        if not (a["valid"] and b["valid"]):
            raise RuntimeError(f"end not confirmed: {a['reason']} / {b['reason']}")
        if not (args.min_span <= span <= args.max_span):
            raise RuntimeError(f"arc {span} outside {args.min_span}..{args.max_span}")

        mid = int(round((a["end"] - span / 2) % ENC)) % ENC
        mid_dir = 1 if shortest(mid - b["end"]) > 0 else -1
        print(f"moving to arc midpoint {mid} (direction {mid_dir:+d})")
        probe.move_to(mid, direction=mid_dir)
        at_mid = int(bus.read("Present_Position", name, normalize=False))
        print(f"  at {at_mid}")
        bus.disable_torque(name)
        time.sleep(0.2)

        bus.set_half_turn_homings([name])
        new_offset = int(bus.read("Homing_Offset", name, normalize=False))
        # The servo applies the offset a moment after the write; poll for it.
        after = at_mid
        for _ in range(20):
            time.sleep(0.1)
            after = int(bus.read("Present_Position", name, normalize=False))
            if abs(shortest(after - 2047)) <= 10:
                break
        if abs(shortest(after - 2047)) > 10:
            raise RuntimeError(f"homing offset did not take effect (present {after})")
        shift = shortest(after - at_mid)
        key = "contact" if args.range_at_contact else "end"
        new_a = (a[key] + shift) % ENC
        new_b = (b[key] + shift) % ENC
        new_min, new_max = sorted((new_a, new_b))
        print(f"  homing {old['homing_offset']} -> {new_offset}; shift {shift:+d}; "
              f"range {new_min}..{new_max} (span {new_max - new_min})")
        if not (0 < new_min < after < new_max < ENC - 1):
            raise RuntimeError("range would wrap after homing")
        if not args.range_at_contact and abs((new_max - new_min) - span) > 80:
            raise RuntimeError("homing shifted the arc unexpectedly")

        if not args.apply:
            restore(bus, name, old)
            print("report only (servo calibration restored); pass --apply to write")
            return 0

        cal = MotorCalibration(id=motor_id, drive_mode=0, homing_offset=new_offset,
                               range_min=new_min, range_max=new_max)
        bus.write_calibration({name: cal})
        path = Path(args.calibration)
        data = json.loads(path.read_text())
        backup = path.with_suffix(path.suffix + f".bak-{time.strftime('%Y%m%d_%H%M%S')}")
        backup.write_text(path.read_text())
        data[name] = {"id": motor_id, "drive_mode": 0, "homing_offset": new_offset,
                      "range_min": new_min, "range_max": new_max}
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=4) + "\n")
        tmp.replace(path)
        norm = bus.read("Present_Position", name)
        print(f"\ncalibrated {name}: offset {new_offset} range {new_min}..{new_max}")
        print(f"  live {norm:.1f} deg (mid-range ≈ 0); saved {path}; backup {backup}")
        return 0
    except Exception as exc:
        print(f"aborted: {type(exc).__name__}: {exc}; restoring servo")
        restore(bus, name, old)
        return 1
    finally:
        try:
            bus.disable_torque(name)
        except Exception:
            pass
        bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    sys.exit(main())
