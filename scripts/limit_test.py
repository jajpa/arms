#!/usr/bin/env python3
"""Find each servo's mechanical ends by stalling slowly against them.

For every selected joint the script drives the motor in small steps toward one
end of travel, waits for the position to stop changing, and requires the load to
rise before accepting the stop as a mechanical limit. It then backs off, repeats
in the other direction, and records both ends. It never keeps pushing once the
end is detected.

Results are written to ``config/calibration/limits_tested.json``. With
``--apply`` the ``range_min``/``range_max`` fields in the calibration JSON are
updated (a timestamped backup is kept); homing offsets and drive modes are not
touched.

This is a *test*, not the normal calibration path: run it only with the arm free
to travel through its range, and keep a hand near the power switch.

Examples::

    newgrp dialout
    scripts/limit_test.py --selftest              # logic check, no hardware
    scripts/limit_test.py --ids 5                 # one motor
    scripts/limit_test.py                         # all six, report only
    scripts/limit_test.py --apply                 # update the calibration JSON
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_config import load_config  # noqa: E402

CFG = load_config()
ENCODER_MAX = 4095
JOINTS = {
    "shoulder_pan": 1,
    "shoulder_lift": 2,
    "elbow_flex": 3,
    "wrist_flex": 4,
    "wrist_roll": 5,
    "gripper": 6,
}
ALARM_BITS = 0x04 | 0x08 | 0x20  # temperature / voltage / overload flags


def shortest(delta: int) -> int:
    delta %= 4096
    return delta - 4096 if delta > 2048 else delta


def clamp_raw(value: float) -> int:
    return max(0, min(ENCODER_MAX, int(round(value))))


@dataclass
class Params:
    step: int = 10            # encoder counts per tick
    period: float = 0.05      # seconds per tick -> 200 counts/s
    stall_eps: int = 2        # counts considered "not moving"
    stall_samples: int = 3    # consecutive still ticks before a verdict
    load_pct: float = 20.0    # minimum load at a stop
    load_delta: float = 15.0  # ... and this far above the moving baseline
    load_max: float = 80.0    # absolute abort
    backoff: int = 23         # counts to retreat from an end (~2 deg)
    max_travel: int = 4300    # counts per direction
    timeout: float = 40.0     # seconds per direction


class Probe:
    def __init__(self, bus, name: str, params: Params):
        self.bus = bus
        self.name = name
        self.p = params

    def _read(self, reg: str):
        return self.bus.read(reg, self.name, normalize=False, num_retry=1)

    def _write(self, value: int) -> None:
        self.bus.write("Goal_Position", self.name, clamp_raw(value), normalize=False)

    def find_end(self, direction: int) -> dict:
        """Drive toward +1/-1 until the motor stalls under load, then back off."""
        p = self.p
        start = int(self._read("Present_Position"))
        last = start
        goal = start
        still = 0
        traveled = 0
        baseline = None
        peak_load = 0.0
        reason = "timeout"
        t0 = time.monotonic()

        while True:
            goal = clamp_raw(goal + direction * p.step)
            self._write(goal)
            time.sleep(p.period)

            pos = int(self._read("Present_Position"))
            load = abs(int(self._read("Present_Load"))) / 10.0
            status = int(self._read("Status"))

            moved = abs(pos - last)
            traveled += moved
            peak_load = max(peak_load, load)
            last = pos

            if status & ALARM_BITS:
                reason = "alarm"
                break
            if load >= p.load_max:
                reason = "load"
                break

            # The servo cannot be commanded past the encoder ends, so a stop
            # there is a valid boundary even when no extra load appears.
            if direction < 0 and goal == 0 and pos <= p.stall_eps:
                reason = "encoder"
                break
            if direction > 0 and goal == ENCODER_MAX and pos >= ENCODER_MAX - p.stall_eps:
                reason = "encoder"
                break

            if moved <= p.stall_eps:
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
        back = clamp_raw(end - direction * p.backoff)
        self._write(back)
        time.sleep(0.4)
        back_pos = int(self._read("Present_Position"))
        return {
            "end": end,
            "backoff": back,
            "backoff_pos": back_pos,
            "reason": reason,
            "load_pct": round(peak_load, 1),
            "baseline_pct": round(baseline, 1) if baseline is not None else None,
            "travel": traveled,
            "seconds": round(time.monotonic() - t0, 2),
            "valid": reason in ("stall", "load", "alarm", "encoder"),
        }


def prepose_elbow(bus) -> bool:
    """Move elbow_flex to the middle of its calibrated range."""
    try:
        cal = json.loads(Path(CFG["calibration_file"]).read_text())["elbow_flex"]
    except (OSError, KeyError, ValueError) as exc:
        print(f"  no elbow calibration ({exc}); cannot pre-position")
        return False
    mid = (int(cal["range_min"]) + int(cal["range_max"])) // 2
    name = "elbow_flex"
    bus.enable_torque(name)
    pos = int(bus.read("Present_Position", name, normalize=False))
    print(f"  elbow pre-position: {pos} -> {mid}")
    stuck = 0
    for _ in range(600):
        pos = int(bus.read("Present_Position", name, normalize=False))
        delta = shortest(mid - pos)
        if abs(delta) <= 4:
            break
        bus.write("Goal_Position", name, (pos + (8 if delta > 0 else -8)) % 4096,
                  normalize=False)
        time.sleep(0.06)
        new = int(bus.read("Present_Position", name, normalize=False))
        if abs(new - pos) <= 1:
            stuck += 1
            if stuck >= 10:
                print(f"  elbow blocked at {new}; move it by hand")
                return False
        else:
            stuck = 0
    time.sleep(0.3)
    final = int(bus.read("Present_Position", name, normalize=False))
    print(f"  elbow at {final} (mid {mid})")
    return abs(shortest(mid - final)) <= 30


def parse_ids(value: str, names: dict[str, int]) -> list[str]:
    if value in ("all", ""):
        return list(names)
    chosen = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if part in names:
            chosen.append(part)
            continue
        try:
            motor_id = int(part)
        except ValueError:
            sys.exit(f"unknown motor {part!r}; use a name or ID 1-6")
        matches = [name for name, ident in names.items() if ident == motor_id]
        if not matches:
            sys.exit(f"no motor with ID {motor_id}")
        chosen.append(matches[0])
    return chosen


def test_motors(args, params: Params) -> dict:
    selected = parse_ids(args.ids, JOINTS)
    motors = {
        name: Motor(JOINTS[name], "sts3215",
                    MotorNormMode.RANGE_0_100 if name == "gripper" else MotorNormMode.DEGREES)
        for name in selected
    }
    # Probing the shoulder down needs the elbow mid-range (design rule).
    if "shoulder_lift" in selected and "elbow_flex" not in motors:
        motors["elbow_flex"] = Motor(3, "sts3215", MotorNormMode.DEGREES)
    bus = SerialMotorsBus(args.port, motors)
    bus.connect(handshake=False)
    bus.set_baudrate(args.baud)
    print(f"port {args.port} @ {args.baud} bps; motors: {', '.join(selected)}")
    print(f"step {params.step} counts / {params.period:.3f} s  "
          f"({params.step / params.period:.0f} counts/s); load stop "
          f"{params.load_pct:.0f}% +{params.load_delta:.0f}% over baseline\n")

    results: dict[str, dict] = {}
    try:
        for name in selected:
            motor_id = JOINTS[name]
            print(f"── {name} (id {motor_id}) ──")
            model = bus.ping(name, num_retry=2)
            if model is None:
                print("  no response — check the 12 V supply and the 3-pin cable\n")
                results[name] = {"id": motor_id, "error": "no response"}
                continue
            print(f"  model {model}")
            if name == "shoulder_lift":
                if not prepose_elbow(bus):
                    print("  elbow could not reach mid-range; skipping lift\n")
                    results[name] = {"id": motor_id, "error": "elbow not mid"}
                    continue
            probe = Probe(bus, name, params)
            old_limits = None
            if args.free_limits:
                old_limits = (
                    int(bus.read("Min_Position_Limit", name, normalize=False)),
                    int(bus.read("Max_Position_Limit", name, normalize=False)),
                )
                bus.write("Min_Position_Limit", name, 0, normalize=False)
                bus.write("Max_Position_Limit", name, ENCODER_MAX, normalize=False)
            try:
                bus.enable_torque(name, num_retry=2)
                start = int(probe._read("Present_Position"))
                print(f"  start {start}")
                low = probe.find_end(-1)
                print(f"  − end {low['end']:4d}  {low['reason']:7s}  "
                      f"load {low['load_pct']:4.1f}%  travel {low['travel']:4d}  "
                      f"{low['seconds']:5.1f}s  backoff→{low['backoff_pos']}")
                high = probe.find_end(+1)
                print(f"  + end {high['end']:4d}  {high['reason']:7s}  "
                      f"load {high['load_pct']:4.1f}%  travel {high['travel']:4d}  "
                      f"{high['seconds']:5.1f}s  backoff→{high['backoff_pos']}")
            except KeyboardInterrupt:
                print("\n  interrupted")
                results[name] = {"id": motor_id, "aborted": True}
                break
            except Exception as exc:  # noqa: BLE001
                print(f"  error: {type(exc).__name__}: {exc}")
                results[name] = {"id": motor_id, "error": f"{type(exc).__name__}: {exc}"}
                if old_limits:
                    bus.write("Min_Position_Limit", name, old_limits[0], normalize=False)
                    bus.write("Max_Position_Limit", name, old_limits[1], normalize=False)
                continue
            finally:
                if not args.keep_torque:
                    try:
                        bus.disable_torque(name)
                    except Exception:
                        pass

            lo_end, hi_end = low["end"], high["end"]
            raw_min, raw_max = sorted((lo_end, hi_end))
            span = raw_max - raw_min
            record = {
                "id": motor_id,
                "min": raw_min,
                "max": raw_max,
                "span": span,
                "center": (raw_min + raw_max) // 2,
                "min_end": low,
                "max_end": high,
                "valid": bool(low["valid"] and high["valid"] and span >= args.min_span),
            }
            results[name] = record
            if not record["valid"] and old_limits:
                bus.write("Min_Position_Limit", name, old_limits[0], normalize=False)
                bus.write("Max_Position_Limit", name, old_limits[1], normalize=False)
            print(f"  range {raw_min}..{raw_max}  span {span} "
                  f"({span * 360.0 / ENCODER_MAX:.1f} deg)  center {record['center']}"
                  f"{'' if record['valid'] else '  [NOT APPLIED]'}\n")

            if record["valid"]:
                try:
                    bus.enable_torque(name)
                    probe._write(record["center"])
                    time.sleep(0.6)
                finally:
                    if not args.keep_torque:
                        try:
                            bus.disable_torque(name)
                        except Exception:
                            pass
                if args.apply:
                    bus.write("Min_Position_Limit", name, raw_min, normalize=False)
                    bus.write("Max_Position_Limit", name, raw_max, normalize=False)
    finally:
        try:
            bus.disconnect(disable_torque=False)
        except Exception:
            pass

    return results


def write_report(path: Path, args, params: Params, results: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "tested_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "port": args.port,
        "baud": args.baud,
        "params": params.__dict__,
        "motors": results,
    }
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"report: {path}")


def apply_ranges(calibration_path: Path, results: dict) -> None:
    data = json.loads(calibration_path.read_text())
    stamp = time.strftime("%Y%m%d_%H%M%S")
    backup = calibration_path.with_suffix(calibration_path.suffix + f".bak-{stamp}")
    backup.write_text(calibration_path.read_text())
    changed = []
    for name, rec in results.items():
        if not rec.get("valid") or name not in data:
            continue
        data[name]["range_min"] = rec["min"]
        data[name]["range_max"] = rec["max"]
        changed.append(name)
    tmp = calibration_path.with_suffix(calibration_path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=4) + "\n")
    tmp.replace(calibration_path)
    print(f"updated {calibration_path} ({', '.join(changed) or 'nothing'}); backup {backup}")


# --------------------------------------------------------------------------- #
# Self-test: detection logic against a simulated motor with hard stops
# --------------------------------------------------------------------------- #

class FakeBus:
    def __init__(self, low=100, high=2000, start=1200):
        self.low, self.high, self.pos = low, high, start
        self.goal = start

    def read(self, reg, name, normalize=False, num_retry=1):
        if reg == "Present_Position":
            return self.pos
        if reg == "Present_Load":
            excess = max(0, self.goal - self.high, self.low - self.goal)
            return int(min(excess * 10, 1000))
        if reg == "Status":
            return 0
        raise KeyError(reg)

    def write(self, reg, name, value, normalize=False):
        if reg != "Goal_Position":
            raise KeyError(reg)
        self.goal = value
        step = min(abs(value - self.pos), 200)
        if step:
            self.pos += step if value > self.pos else -step
        self.pos = max(self.low, min(self.high, self.pos))


def selftest() -> None:
    params = Params(step=10, period=0.0, stall_samples=3)
    fake = FakeBus(low=100, high=2000, start=1200)
    probe = Probe(fake, "test", params)
    low = probe.find_end(-1)
    high = probe.find_end(+1)
    print("selftest ends:", low["end"], low["reason"], "|", high["end"], high["reason"])
    assert low["valid"] and high["valid"], (low, high)
    assert abs(low["end"] - 100) <= 30, low
    assert abs(high["end"] - 2000) <= 30, high
    assert low["backoff_pos"] > low["end"], low
    assert high["backoff_pos"] < high["end"], high
    assert low["load_pct"] >= params.load_pct, low
    print("selftest OK")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", default=CFG["port"])
    parser.add_argument("--baud", type=int, default=1_000_000)
    parser.add_argument("--ids", default="all", help="comma list of names/IDs, or 'all'")
    parser.add_argument("--step", type=int, default=10, help="encoder counts per tick")
    parser.add_argument("--rate", type=float, default=20.0, help="ticks per second")
    parser.add_argument("--load-pct", type=float, default=20.0)
    parser.add_argument("--load-delta", type=float, default=15.0)
    parser.add_argument("--load-max", type=float, default=80.0)
    parser.add_argument("--backoff", type=int, default=23, help="counts to retreat (~2 deg)")
    parser.add_argument("--stall-samples", type=int, default=3)
    parser.add_argument("--max-travel", type=int, default=4300)
    parser.add_argument("--timeout", type=float, default=40.0)
    parser.add_argument("--min-span", type=int, default=100, help="minimum accepted travel")
    parser.add_argument("--out", default="config/calibration/limits_tested.json")
    parser.add_argument("--calibration", default=CFG["calibration_file"])
    parser.add_argument("--apply", action="store_true", help="write ranges into the calibration JSON")
    parser.add_argument("--free-limits", action="store_true",
                        help="widen the servo position limits before probing (keeps the offset)")
    parser.add_argument("--keep-torque", action="store_true",
                        help="leave each tested joint energized at the end")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()

    if args.selftest:
        selftest()
        return 0

    params = Params(
        step=args.step,
        period=1.0 / args.rate,
        stall_eps=2,
        stall_samples=args.stall_samples,
        load_pct=args.load_pct,
        load_delta=args.load_delta,
        load_max=args.load_max,
        backoff=args.backoff,
        max_travel=args.max_travel,
        timeout=args.timeout,
    )
    results = test_motors(args, params)
    write_report(Path(args.out), args, params, results)
    if args.apply:
        apply_ranges(Path(args.calibration), results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
