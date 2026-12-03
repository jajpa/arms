#!/usr/bin/env python3
"""Local web dashboard for a single Feetech STS3215 on the SO-101 bus.

Reads and drives motor ID 1 (`shoulder_pan`) over the servo bus adapter.
Runs with the standard library only; no web framework needed.

Units (STS3215 control table):
  - position        raw 0..4095 = 0..360 deg (0.088 deg/step)
  - present_speed   encoder steps/second (4096 steps/s = 60 rpm)
  - present_load    signed, magnitude 0..1000 = 0..100% of rated torque
  - present_current raw * 6.5 mA
  - present_voltage raw * 0.1 V
  - temperature     deg C
"""

import json
import math
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_config import load_config  # noqa: E402

DEV = load_config()["port"]
MOTOR_NAME = "shoulder_pan"
MOTOR_ID = 1
MODEL = "sts3215"
RESOLUTION = 4096  # encoder steps per full turn, 0..4095

HOST = "127.0.0.1"
PORT = 8765

MODE_NAMES = {
    0: "position",
    1: "velocity (closed loop)",
    2: "velocity (open loop)",
    3: "step",
}

bus = None
bus_lock = threading.Lock()

sweep = {
    "running": False,
    "stop": False,
    "target": None,
    "start": 0,
    "end": 4095,
    "step": 64,
    "delay": 0.02,
    "progress": 0.0,
}
sweep_thread = None

test = {
    "running": False,
    "stop": False,
    "kind": None,
    "target": None,
    "actual": None,
    "progress": 0.0,
    "result": None,
}
test_thread = None


def open_bus():
    """Open (or reopen) the serial bus. The by-id path follows USB re-enumeration."""
    global bus
    with bus_lock:
        if bus is not None:
            try:
                bus.disconnect(disable_torque=False)
            except Exception:
                pass
        b = SerialMotorsBus(
            DEV,
            {MOTOR_NAME: Motor(MOTOR_ID, MODEL, MotorNormMode.RANGE_M100_100)},
        )
        b.connect(handshake=False)
        bus = b
    return bus


def read_reg(name, default=None):
    if bus is None:
        return default
    try:
        return bus.read(name, MOTOR_NAME, normalize=False)
    except Exception:
        return default


def write_reg(name, value):
    if bus is None:
        raise ConnectionError("bus not open")
    bus.write(name, MOTOR_NAME, int(value), normalize=False)


def _read_pair():
    """Read position and moving flag under the lock; caller holds the lock."""
    return (
        bus.read("present_position", MOTOR_NAME, normalize=False),
        bus.read("moving", MOTOR_NAME, normalize=False),
    )


def get_state():
    """Snapshot of every live register, plus active test status."""
    global bus
    st = {
        "connected": False,
        "port": DEV,
        "motor": MOTOR_NAME,
        "id": None,
        "model": None,
        "firmware": None,
        "mode": None,
        "mode_name": None,
        "torque": None,
        "moving": None,
        "position": None,
        "position_deg": None,
        "speed": None,
        "speed_deg_s": None,
        "speed_rpm": None,
        "load": None,
        "load_pct": None,
        "voltage": None,
        "temperature": None,
        "current": None,
        "current_ma": None,
        "error": None,
    }
    if bus is None:
        st["error"] = "bus not open"
        st.update(_test_state())
        return st

    with bus_lock:
        try:
            st["id"] = bus.read("id", MOTOR_NAME, normalize=False)
            st["model"] = bus.read("model_number", MOTOR_NAME, normalize=False)
            maj = bus.read("firmware_major_version", MOTOR_NAME, normalize=False)
            minr = bus.read("firmware_minor_version", MOTOR_NAME, normalize=False)
            st["firmware"] = f"{maj}.{minr}"
            st["mode"] = bus.read("mode", MOTOR_NAME, normalize=False)
            st["torque"] = bus.read("torque_enable", MOTOR_NAME, normalize=False)
            st["moving"] = bus.read("moving", MOTOR_NAME, normalize=False)
            st["position"] = bus.read("present_position", MOTOR_NAME, normalize=False)
            st["speed"] = bus.read("present_speed", MOTOR_NAME, normalize=False)
            st["load"] = bus.read("present_load", MOTOR_NAME, normalize=False)
            st["voltage"] = bus.read("present_voltage", MOTOR_NAME, normalize=False)
            st["temperature"] = bus.read("present_temperature", MOTOR_NAME, normalize=False)
            st["current"] = bus.read("present_current", MOTOR_NAME, normalize=False)
            st["connected"] = st["id"] == MOTOR_ID and st["model"] == 777
        except Exception as e:  # noqa: BLE001
            st["error"] = f"{type(e).__name__}: {e}"

    if st["mode"] in MODE_NAMES:
        st["mode_name"] = MODE_NAMES[st["mode"]]
    if st["position"] is not None:
        st["position_deg"] = round(st["position"] / RESOLUTION * 360.0, 1)
    if st["speed"] is not None:
        st["speed_deg_s"] = round(st["speed"] / RESOLUTION * 360.0, 1)
        st["speed_rpm"] = round(st["speed"] / RESOLUTION * 60.0, 2)
    if st["load"] is not None:
        st["load_pct"] = round(st["load"] / 10.0, 1)
    if st["voltage"] is not None:
        st["voltage"] = round(st["voltage"] / 10.0, 1)
    if st["current"] is not None:
        st["current_ma"] = round(st["current"] * 6.5, 1)
    st.update(_test_state())
    return st


def _test_state():
    """Unified view over the ramp sweep and the test runner."""
    if sweep["running"]:
        return {
            "test_kind": "ramp",
            "test_running": True,
            "test_target": sweep["target"],
            "test_actual": None,
            "test_progress": sweep["progress"],
            "test_result": None,
        }
    return {
        "test_kind": test["kind"],
        "test_running": test["running"],
        "test_target": test["target"],
        "test_actual": test["actual"],
        "test_progress": test["progress"],
        "test_result": test["result"],
    }


def _wait_settle(timeout=2.0):
    """Wait until the motor reports stationary; return the resting position."""
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        with bus_lock:
            pos, mv = _read_pair()
        last = pos
        if not mv:
            time.sleep(0.03)
            with bus_lock:
                _, mv2 = _read_pair()
            if not mv2:
                return last
        time.sleep(0.02)
    return last


def _sweep_loop(start, end, step, delay):
    global bus
    direction = 1 if end >= start else -1
    total = abs(end - start)
    sweep["running"] = True
    sweep["stop"] = False
    sweep["start"], sweep["end"], sweep["step"], sweep["delay"] = start, end, step, delay
    try:
        with bus_lock:
            write_reg("torque_enable", 1)
        pos = start
        while True:
            if sweep["stop"]:
                break
            with bus_lock:
                write_reg("goal_position", max(0, min(4095, pos)))
            sweep["target"] = pos
            sweep["progress"] = round(abs(pos - start) / total, 3) if total else 1.0
            if pos == end:
                break
            pos += direction * step
            if direction > 0 and pos > end:
                pos = end
            if direction < 0 and pos < end:
                pos = end
            time.sleep(delay)
    except Exception:
        pass
    finally:
        sweep["running"] = False
        sweep["target"] = None


def start_sweep(start, end, step, delay):
    global sweep_thread
    if sweep["running"] or test["running"]:
        return False
    sweep_thread = threading.Thread(
        target=_sweep_loop,
        args=(int(start), int(end), int(step), float(delay)),
        daemon=True,
    )
    sweep_thread.start()
    return True


def _step_test(target, timeout=5.0):
    test.update({"running": True, "stop": False, "kind": "step", "progress": 0.0, "result": None})
    try:
        with bus_lock:
            write_reg("torque_enable", 1)
            start = bus.read("present_position", MOTOR_NAME, normalize=False)
            write_reg("goal_position", max(0, min(4095, target)))
        t0 = time.time()
        samples = []
        peak = start
        while time.time() - t0 < timeout:
            if test["stop"]:
                break
            with bus_lock:
                pos, moving = _read_pair()
            samples.append((time.time() - t0, pos))
            test["target"], test["actual"] = target, pos
            peak = max(peak, pos) if target >= start else min(peak, pos)
            if not moving:
                time.sleep(0.03)
                with bus_lock:
                    _, m2 = _read_pair()
                if not m2:
                    break
            time.sleep(0.02)

        delta = target - start
        final = samples[-1][1] if samples else start
        err_raw = final - target

        rise = None
        if delta:
            t10 = t90 = None
            for ts, p in samples:
                frac = (p - start) / delta
                if t10 is None and frac >= 0.1:
                    t10 = ts
                if frac >= 0.9:
                    t90 = ts
                    break
            if t10 is not None and t90 is not None:
                rise = t90 - t10

        overshoot = 0.0
        if delta > 0:
            overshoot = max(0.0, (peak - target) / delta * 100.0)
        elif delta < 0:
            overshoot = max(0.0, (target - peak) / abs(delta) * 100.0)

        tol = max(8, abs(delta) * 0.05)
        settle = next((ts for ts, p in samples if abs(p - target) <= tol), None)

        test["result"] = {
            "target_deg": round(target / RESOLUTION * 360, 1),
            "start_deg": round(start / RESOLUTION * 360, 1),
            "final_deg": round(final / RESOLUTION * 360, 1),
            "error_deg": round(err_raw / RESOLUTION * 360, 2),
            "rise_ms": round(rise * 1000, 0) if rise is not None else None,
            "settle_ms": round(settle * 1000, 0) if settle is not None else None,
            "overshoot_pct": round(overshoot, 1),
        }
    except Exception as e:  # noqa: BLE001
        test["result"] = {"error": f"{type(e).__name__}: {e}"}
    finally:
        test.update({"running": False, "target": None, "actual": None})


def _repeat_test(a, b, cycles, settle_time):
    test.update({"running": True, "stop": False, "kind": "repeat", "progress": 0.0, "result": None})
    try:
        with bus_lock:
            write_reg("torque_enable", 1)
        errs_a, errs_b = [], []
        for c in range(cycles):
            if test["stop"]:
                break
            with bus_lock:
                write_reg("goal_position", a)
            test["target"] = a
            pa = _wait_settle(settle_time)
            errs_a.append(a - pa)
            test["actual"] = pa
            if test["stop"]:
                break
            with bus_lock:
                write_reg("goal_position", b)
            test["target"] = b
            pb = _wait_settle(settle_time)
            errs_b.append(b - pb)
            test["actual"] = pb
            test["progress"] = round((c + 1) / cycles, 3)

        scale = 360.0 / RESOLUTION

        def stats(vals):
            if not vals:
                return None
            d = [v * scale for v in vals]
            mean = sum(d) / len(d)
            return {
                "mean_deg": round(mean, 2),
                "max_deg": round(max(abs(v) for v in d), 2),
                "rms_deg": round((sum(v * v for v in d) / len(d)) ** 0.5, 2),
                "n": len(d),
            }

        test["result"] = {
            "a_deg": round(a / RESOLUTION * 360, 1),
            "b_deg": round(b / RESOLUTION * 360, 1),
            "cycles": cycles,
            "a": stats(errs_a),
            "b": stats(errs_b),
        }
    except Exception as e:  # noqa: BLE001
        test["result"] = {"error": f"{type(e).__name__}: {e}"}
    finally:
        test.update({"running": False, "target": None, "actual": None})


def _sine_test(center, amp, period, duration):
    test.update({"running": True, "stop": False, "kind": "sine", "progress": 0.0, "result": None})
    try:
        with bus_lock:
            write_reg("torque_enable", 1)
        t0 = time.time()
        errs, n = [], 0
        while time.time() - t0 < duration:
            if test["stop"]:
                break
            t = time.time() - t0
            target = int(round(center + amp * math.sin(2 * math.pi * t / period)))
            target = max(0, min(4095, target))
            with bus_lock:
                write_reg("goal_position", target)
                pos = bus.read("present_position", MOTOR_NAME, normalize=False)
            errs.append(abs(target - pos))
            n += 1
            test["target"], test["actual"] = target, pos
            test["progress"] = round(min(1.0, (time.time() - t0) / duration), 3)
            time.sleep(0.02)

        scale = 360.0 / RESOLUTION
        if errs:
            test["result"] = {
                "center_deg": round(center / RESOLUTION * 360, 1),
                "amp_deg": round(amp / RESOLUTION * 360, 1),
                "period_s": period,
                "mean_err_deg": round(sum(errs) / len(errs) * scale, 2),
                "max_err_deg": round(max(errs) * scale, 2),
                "samples": n,
            }
        else:
            test["result"] = {"error": "no samples"}
    except Exception as e:  # noqa: BLE001
        test["result"] = {"error": f"{type(e).__name__}: {e}"}
    finally:
        test.update({"running": False, "target": None, "actual": None})


def start_test(kind, params):
    global test_thread
    if sweep["running"] or test["running"]:
        return False
    if kind == "ramp":
        return start_sweep(
            int(params.get("start", 0)),
            int(params.get("end", RESOLUTION - 1)),
            max(1, int(params.get("step", 64))),
            max(0.005, float(params.get("delay", 0.02))),
        )
    if kind == "step":
        fn, args = _step_test, (int(params.get("target", 2048)),)
    elif kind == "repeat":
        fn, args = _repeat_test, (
            int(params.get("a", 1024)),
            int(params.get("b", 3072)),
            int(params.get("cycles", 5)),
            float(params.get("settle", 0.8)),
        )
    elif kind == "sine":
        fn, args = _sine_test, (
            int(params.get("center", 2048)),
            int(params.get("amp", 1024)),
            float(params.get("period", 2.0)),
            float(params.get("duration", 10.0)),
        )
    else:
        return False
    test_thread = threading.Thread(target=fn, args=args, daemon=True)
    test_thread.start()
    return True


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SO-101 Servo Lab</title>
<style>
  :root {
    --background: #09090b;
    --foreground: #fafafa;
    --card: #0e0e11;
    --muted: #a1a1aa;
    --muted-foreground: #71717a;
    --border: #27272a;
    --primary: #fafafa;
    --primary-foreground: #09090b;
    --destructive: #f87171;
    --ring: #a1a1aa;
    --radius: 8px;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; }
  body {
    background: var(--background);
    color: var(--foreground);
    font: 14px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    -webkit-font-smoothing: antialiased;
    padding: 32px clamp(16px, 4vw, 48px) 56px;
  }
  header { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; margin-bottom: 24px; }
  header h1 { font-size: 18px; font-weight: 600; margin: 0; letter-spacing: -.01em; }
  header h1 span { color: var(--muted-foreground); }
  .sub { color: var(--muted-foreground); font-size: 12.5px; margin-left: auto; }
  .pill {
    display: inline-flex; align-items: center; gap: 7px; height: 26px;
    padding: 0 11px; border-radius: 999px; font-size: 12px; font-weight: 500;
    border: 1px solid var(--border); background: var(--card); color: var(--muted-foreground);
  }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: #71717a; }
  .pill.on { color: #34d399; border-color: rgba(52,211,153,.3); }
  .pill.on .dot { background: #34d399; }
  .pill.off { color: var(--destructive); border-color: rgba(248,113,113,.3); }
  .pill.off .dot { background: var(--destructive); }
  .banner {
    border: 1px solid rgba(245,158,11,.28); background: rgba(245,158,11,.06);
    color: #fbbf24; border-radius: var(--radius); padding: 10px 14px; font-size: 13px;
    margin-bottom: 20px;
  }
  .grid {
    display: grid; gap: 12px;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    margin-bottom: 16px;
  }
  .card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 16px;
  }
  .card .label {
    color: var(--muted-foreground); font-size: 11.5px; font-weight: 500;
    text-transform: uppercase; letter-spacing: .06em;
  }
  .card .value {
    font-size: 26px; font-weight: 600; margin-top: 8px;
    font-variant-numeric: tabular-nums;
  }
  .card .unit { color: var(--muted); font-size: 12.5px; font-weight: 400; }
  .card .sub2 { color: var(--muted-foreground); font-size: 12px; margin-top: 6px; }
  .card.hero .value { font-size: 38px; color: var(--foreground); }
  .card.hero { grid-column: span 2; }
  @media (max-width: 640px) { .card.hero { grid-column: span 1; } }
  .layout { display: grid; grid-template-columns: 340px 1fr; gap: 12px; align-items: start; }
  @media (max-width: 900px) { .layout { grid-template-columns: 1fr; } }
  .card h2 { margin: 0 0 16px; font-size: 14px; font-weight: 600; }
  .row { display: flex; align-items: center; gap: 10px; margin-bottom: 12px; flex-wrap: wrap; }
  .row label { color: var(--muted-foreground); font-size: 12.5px; min-width: 62px; }
  input[type=range] { flex: 1; accent-color: var(--foreground); height: 18px; }
  input[type=number], input[type=text], select {
    background: var(--background); border: 1px solid var(--border); color: var(--foreground);
    border-radius: var(--radius); height: 36px; padding: 0 10px; font-size: 13.5px;
    font-variant-numeric: tabular-nums;
  }
  input[type=number], input[type=text] { width: 104px; }
  select { min-width: 180px; }
  input:focus-visible, select:focus-visible { outline: 2px solid var(--ring); outline-offset: 1px; border-color: transparent; }
  button {
    display: inline-flex; align-items: center; justify-content: center; gap: 6px;
    height: 36px; padding: 0 14px; border-radius: var(--radius);
    border: 1px solid var(--border); background: transparent; color: var(--foreground);
    font-size: 13.5px; font-weight: 500; cursor: pointer;
    transition: background .15s, border-color .15s;
  }
  button:hover { background: #18181b; border-color: #3f3f46; }
  button:active { background: #1c1c20; }
  button:focus-visible { outline: 2px solid var(--ring); outline-offset: 2px; }
  button.primary { background: var(--primary); color: var(--primary-foreground); border-color: var(--primary); font-weight: 600; }
  button.primary:hover { background: #e4e4e7; border-color: #e4e4e7; }
  button.danger { color: var(--destructive); border-color: rgba(248,113,113,.35); }
  button.danger:hover { background: rgba(248,113,113,.1); border-color: rgba(248,113,113,.5); }
  button:disabled { opacity: .5; cursor: not-allowed; }
  .switch {
    position: relative; width: 38px; height: 20px; flex: none; border-radius: 999px;
    background: #27272a; border: 1px solid #3f3f46; cursor: pointer; transition: background .2s, border-color .2s;
  }
  .switch::after {
    content: ""; position: absolute; top: 1px; left: 1px; width: 16px; height: 16px;
    border-radius: 50%; background: var(--foreground); transition: transform .2s, background .2s;
  }
  .switch.on { background: var(--foreground); border-color: var(--foreground); }
  .switch.on::after { transform: translateX(18px); background: var(--background); }
  .quick { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 4px; }
  .quick button { flex: 1 1 auto; min-width: 56px; padding: 0 10px; }
  .chart-wrap { position: relative; }
  canvas { width: 100%; height: 300px; display: block; }
  .legend { display: flex; gap: 18px; margin-bottom: 10px; font-size: 12px; color: var(--muted-foreground); }
  .legend i { display: inline-block; width: 12px; height: 2px; margin-right: 6px; vertical-align: middle; }
  .params { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 12px; }
  @media (max-width: 700px) { .params { grid-template-columns: 1fr 1fr; } }
  .params .field label { display: block; color: var(--muted-foreground); font-size: 11.5px; margin-bottom: 5px; }
  .params .field input { width: 100%; }
  .hint { color: var(--muted-foreground); font-size: 12px; }
  .progress { height: 6px; background: #27272a; border-radius: 999px; overflow: hidden; margin-top: 14px; }
  .progress > div { height: 100%; width: 0%; background: var(--foreground); transition: width .15s; }
  .err { color: var(--destructive); font-size: 12.5px; margin-top: 10px; white-space: pre-wrap; }
  .results { margin-top: 14px; border-top: 1px solid var(--border); padding-top: 12px; }
  .results table { border-collapse: collapse; width: 100%; font-size: 13px; }
  .results td { padding: 5px 8px; border-bottom: 1px solid #1c1c20; }
  .results td:first-child { color: var(--muted-foreground); }
  .results td:last-child { text-align: right; font-variant-numeric: tabular-nums; }
  .results .desc { color: var(--muted-foreground); font-size: 12px; margin-bottom: 8px; }
</style>
</head>
<body>
  <header>
    <h1>SO-101 <span>Servo Lab</span></h1>
    <div id="status" class="pill off"><span class="dot"></span><span id="status-text">connecting</span></div>
    <div class="sub" id="port-line"></div>
  </header>

  <div class="banner">Test bench only. Ensure the output shaft can rotate freely — remove any horn, load, or attached link before commanding motion or running a test.</div>

  <div class="grid">
    <div class="card hero" title="Output-shaft angle. 4096 encoder steps = one full turn (360°). 1 step = 0.088°.">
      <div class="label">Position</div>
      <div class="value"><span id="pos-deg">—</span><span class="unit">°</span></div>
      <div class="sub2">raw <span id="pos-raw">—</span> / 4095</div>
    </div>
    <div class="card" title="Angular velocity reported by the servo, in encoder steps/second. 4096 steps/s = 1 rev/s = 60 rpm.">
      <div class="label">Speed</div>
      <div class="value"><span id="speed">—</span><span class="unit">°/s</span></div>
      <div class="sub2"><span id="speed-rpm">—</span> rpm · raw <span id="speed-raw">—</span></div>
    </div>
    <div class="card" title="Torque load on the output shaft. 0–1000 = 0–100% of rated torque; the sign is rotation direction.">
      <div class="label">Load</div>
      <div class="value"><span id="load">—</span><span class="unit">%</span></div>
      <div class="sub2">raw <span id="load-raw">—</span> (±1000)</div>
    </div>
    <div class="card" title="Motor current draw. Register value × 6.5 mA.">
      <div class="label">Current</div>
      <div class="value"><span id="current">—</span><span class="unit">mA</span></div>
      <div class="sub2">raw <span id="current-raw">—</span></div>
    </div>
    <div class="card" title="Supply voltage measured at the servo (register × 0.1 V).">
      <div class="label">Voltage</div>
      <div class="value"><span id="voltage">—</span><span class="unit">V</span></div>
      <div class="sub2">bus supply</div>
    </div>
    <div class="card" title="Servo internal temperature. Over-temperature protection trips around 70 °C.">
      <div class="label">Temperature</div>
      <div class="value"><span id="temp">—</span><span class="unit">°C</span></div>
      <div class="sub2">limit 70 °C</div>
    </div>
  </div>

  <div class="layout">
    <div class="card">
      <h2>Control</h2>
      <div class="row">
        <label>Torque</label>
        <div id="torque-switch" class="switch" title="Enable to hold position / respond to targets. Off = limp, movable by hand."></div>
        <span id="torque-label" class="unit" style="min-width:40px; color:var(--muted-foreground)">off</span>
      </div>
      <div class="row">
        <label>Target</label>
        <input id="pos-range" type="range" min="0" max="4095" step="1" value="0" title="Target output-shaft position, 0–4095.">
      </div>
      <div class="row">
        <label>&nbsp;</label>
        <input id="pos-num" type="number" min="0" max="4095" step="1" value="0">
        <span class="unit" id="pos-num-deg" style="color:var(--muted-foreground)">0.0°</span>
      </div>
      <div class="row">
        <label>&nbsp;</label>
        <button id="go" class="primary">Set position</button>
        <button id="stop" class="danger">Release</button>
      </div>
      <div class="quick">
        <button data-deg="0">0°</button>
        <button data-deg="90">90°</button>
        <button data-deg="180">180°</button>
        <button data-deg="270">270°</button>
        <button data-deg="360">360°</button>
      </div>
      <div class="row" style="margin-top:14px">
        <label>Info</label>
        <span class="unit" style="color:var(--muted-foreground)">ID <b style="color:var(--foreground)" id="info-id">—</b> · model <b style="color:var(--foreground)" id="info-model">—</b> · FW <b style="color:var(--foreground)" id="info-fw">—</b> · mode <b style="color:var(--foreground)" id="info-mode">—</b></span>
      </div>
    </div>

    <div class="card">
      <h2>Telemetry</h2>
      <div class="legend">
        <span><i style="background:#60a5fa"></i>position (°)</span>
        <span><i style="background:#fbbf24"></i>speed (°/s)</span>
        <span><i style="background:#a78bfa"></i>load (%)</span>
      </div>
      <div class="chart-wrap"><canvas id="chart" width="900" height="300"></canvas></div>
      <div id="err" class="err"></div>
    </div>
  </div>

  <div class="card" style="margin-top:12px">
    <h2>Tests</h2>
    <div class="row">
      <label>Test</label>
      <select id="test-kind">
        <option value="step">Step response</option>
        <option value="repeat">Repeatability</option>
        <option value="sine">Sine tracking</option>
        <option value="ramp">Ramp (position sweep)</option>
      </select>
      <span class="hint" id="test-desc"></span>
    </div>
    <div class="params" id="test-params"></div>
    <div class="row">
      <button id="test-go" class="primary">Run test</button>
      <button id="test-stop" class="danger">Stop</button>
      <span class="unit" id="test-status" style="color:var(--muted-foreground)">idle</span>
    </div>
    <div class="progress"><div id="test-bar"></div></div>
    <div class="results" id="test-result"></div>
  </div>

<script>
const $ = (id) => document.getElementById(id);
const RES = 4096;
const samples = [];
const MAX_SAMPLES = 700;

const posRange = $("pos-range"), posNum = $("pos-num"), posNumDeg = $("pos-num-deg");

function rawToDeg(r) { return (r / RES) * 360; }
function degToRaw(d) { return Math.round((d / 360) * RES); }

posRange.addEventListener("input", () => { posNum.value = posRange.value; syncDeg(); });
posNum.addEventListener("input", () => { posRange.value = posNum.value; syncDeg(); });
function syncDeg() { posNumDeg.textContent = rawToDeg(+posNum.value || 0).toFixed(1) + "°"; }
document.querySelectorAll(".quick button").forEach(b => {
  b.addEventListener("click", () => {
    const raw = degToRaw(+b.dataset.deg);
    posRange.value = raw; posNum.value = raw; syncDeg();
  });
});

$("go").addEventListener("click", () => {
  const pos = Math.max(0, Math.min(RES - 1, +posNum.value || 0));
  post("/api/go", { position: pos });
});
$("stop").addEventListener("click", () => post("/api/stop", {}));
$("torque-switch").addEventListener("click", () => post("/api/torque", { enable: null }));

const TESTS = {
  step: {
    desc: "Commands one position step and measures rise time, overshoot, settling time, and final error.",
    params: [
      { id: "t-target", label: "Target (raw)", value: 2048, hint: "2048 = 180°" },
    ],
  },
  repeat: {
    desc: "Moves A↔B for N cycles and reports positioning error at each endpoint.",
    params: [
      { id: "t-a", label: "Position A (raw)", value: 1024, hint: "90°" },
      { id: "t-b", label: "Position B (raw)", value: 3072, hint: "270°" },
      { id: "t-cycles", label: "Cycles", value: 5, hint: "" },
      { id: "t-settle", label: "Settle wait (s)", value: 0.8, hint: "" },
    ],
  },
  sine: {
    desc: "Tracks a sinusoidal target and reports mean / max tracking error.",
    params: [
      { id: "t-center", label: "Center (raw)", value: 2048, hint: "180°" },
      { id: "t-amp", label: "Amplitude (raw)", value: 1024, hint: "±90°" },
      { id: "t-period", label: "Period (s)", value: 2, hint: "" },
      { id: "t-duration", label: "Duration (s)", value: 10, hint: "" },
    ],
  },
  ramp: {
    desc: "Ramps position from start to end in fixed steps; good for a full-range motion check.",
    params: [
      { id: "t-start", label: "Start (raw)", value: 0, hint: "0°" },
      { id: "t-end", label: "End (raw)", value: 4095, hint: "360°" },
      { id: "t-step", label: "Step (raw)", value: 64, hint: "" },
      { id: "t-delay", label: "Delay (s)", value: 0.02, hint: "" },
    ],
  },
};

function renderParams(kind) {
  const cfg = TESTS[kind];
  $("test-desc").textContent = cfg.desc;
  $("test-params").innerHTML = cfg.params.map(p => `
    <div class="field">
      <label>${p.label}</label>
      <input id="${p.id}" type="number" value="${p.value}" title="${p.hint}">
    </div>`).join("");
}

$("test-kind").addEventListener("change", () => { renderParams($("test-kind").value); $("test-result").innerHTML = ""; });
renderParams("step");

$("test-go").addEventListener("click", () => {
  const kind = $("test-kind").value;
  const body = { action: "start", kind, params: {} };
  TESTS[kind].params.forEach(p => { body.params[p.id.slice(2)] = +$(p.id).value || 0; });
  post("/api/test", body);
});
$("test-stop").addEventListener("click", () => post("/api/test", { action: "stop" }));

async function post(url, body) {
  try {
    const r = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!r.ok) {
      const t = await r.text();
      $("err").textContent = "request failed: " + t;
    }
  } catch (e) {
    $("err").textContent = "fetch error: " + e;
  }
}

function fmt(v, d = 0) { return v == null ? "—" : (+v).toFixed(d); }
function get(obj, path) {
  return path.split(".").reduce((a, k) => (a == null ? a : a[k]), obj);
}

const RESULT_LABELS = {
  step: [
    ["Target", "target_deg", "°"],
    ["Start", "start_deg", "°"],
    ["Final", "final_deg", "°"],
    ["Position error", "error_deg", "°"],
    ["Rise time (10–90%)", "rise_ms", "ms"],
    ["Settling time (±5%)", "settle_ms", "ms"],
    ["Overshoot", "overshoot_pct", "%"],
  ],
  repeat: [
    ["Endpoint A", "a_deg", "°"],
    ["Endpoint B", "b_deg", "°"],
    ["Cycles", "cycles", ""],
    ["A mean error", "a.mean_deg", "°"],
    ["A max error", "a.max_deg", "°"],
    ["A RMS error", "a.rms_deg", "°"],
    ["B mean error", "b.mean_deg", "°"],
    ["B max error", "b.max_deg", "°"],
    ["B RMS error", "b.rms_deg", "°"],
  ],
  sine: [
    ["Center", "center_deg", "°"],
    ["Amplitude", "amp_deg", "°"],
    ["Period", "period_s", "s"],
    ["Mean tracking error", "mean_err_deg", "°"],
    ["Max tracking error", "max_err_deg", "°"],
    ["Samples", "samples", ""],
  ],
  ramp: [],
};

function renderTestResult(s) {
  const box = $("test-result");
  if (s.test_result && s.test_result.error) {
    box.innerHTML = `<div class="desc" style="color:var(--destructive)">${s.test_result.error}</div>`;
    return;
  }
  if (!s.test_result) { box.innerHTML = ""; return; }
  const labels = RESULT_LABELS[s.test_kind] || [];
  let rows = "";
  labels.forEach(([name, path, unit]) => {
    const v = get(s.test_result, path);
    if (v == null) return;
    rows += `<tr><td>${name}</td><td>${v} ${unit}</td></tr>`;
  });
  box.innerHTML = `<div class="desc">${TESTS[s.test_kind] ? TESTS[s.test_kind].desc : ""}</div>
    <table>${rows}</table>`;
}

async function poll() {
  try {
    const r = await fetch("/api/state");
    const s = await r.json();
    render(s);
    $("err").textContent = s.error || "";
  } catch (e) {
    $("err").textContent = "poll error: " + e;
  }
}

function render(s) {
  const pill = $("status");
  pill.classList.toggle("on", !!s.connected);
  pill.classList.toggle("off", !s.connected);
  $("status-text").textContent = s.connected ? "connected" : (s.error ? "offline" : "no motor");
  $("port-line").textContent = s.port || "";

  $("pos-deg").textContent = fmt(s.position_deg, 1);
  $("pos-raw").textContent = fmt(s.position);
  $("speed").textContent = fmt(s.speed_deg_s, 0);
  $("speed-rpm").textContent = fmt(s.speed_rpm, 1);
  $("speed-raw").textContent = fmt(s.speed);
  $("load").textContent = fmt(s.load_pct, 0);
  $("load-raw").textContent = fmt(s.load);
  $("current").textContent = fmt(s.current_ma, 1);
  $("current-raw").textContent = fmt(s.current);
  $("voltage").textContent = fmt(s.voltage, 1);
  $("temp").textContent = fmt(s.temperature);

  const sw = $("torque-switch");
  sw.classList.toggle("on", !!s.torque);
  $("torque-label").textContent = s.torque ? "on" : "off";

  $("info-id").textContent = fmt(s.id);
  $("info-model").textContent = fmt(s.model);
  $("info-fw").textContent = s.firmware || "—";
  $("info-mode").textContent = s.mode_name || fmt(s.mode);

  if (document.activeElement !== posRange && document.activeElement !== posNum) {
    if (s.position != null) { posRange.value = s.position; posNum.value = s.position; syncDeg(); }
  }

  $("test-go").disabled = !!s.test_running;
  $("test-status").textContent = s.test_running
    ? `${s.test_kind} · target ${s.test_target == null ? "—" : s.test_target}`
    : (s.test_result ? "done" : "idle");
  $("test-bar").style.width = (100 * (s.test_progress || 0)).toFixed(1) + "%";
  renderTestResult(s);

  if (s.position != null) {
    samples.push({ t: performance.now(), pos: s.position_deg, speed: s.speed_deg_s, load: s.load_pct });
    if (samples.length > MAX_SAMPLES) samples.shift();
    draw();
  }
}

function draw() {
  const cv = $("chart");
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth || cv.width;
  const h = cv.clientHeight || cv.height;
  if (cv.width !== w * dpr || cv.height !== h * dpr) { cv.width = w * dpr; cv.height = h * dpr; }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  ctx.strokeStyle = "rgba(113,113,122,.14)";
  ctx.lineWidth = 1;
  for (let gx = 0; gx <= w; gx += w / 8) { ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, h); ctx.stroke(); }
  for (let gy = 0; gy <= h; gy += h / 4) { ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(w, gy); ctx.stroke(); }

  if (samples.length < 2) return;
  const t0 = samples[0].t, t1 = samples[samples.length - 1].t;
  const span = Math.max(1, t1 - t0);
  const series = [
    { key: "pos", min: 0, max: 360, color: "#60a5fa" },
    { key: "speed", min: null, max: null, color: "#fbbf24" },
    { key: "load", min: null, max: null, color: "#a78bfa" },
  ];
  series.forEach(({ key, min, max, color }) => {
    let lo = min, hi = max;
    if (lo == null) {
      lo = Infinity; hi = -Infinity;
      for (const s of samples) { if (s[key] == null) continue; lo = Math.min(lo, s[key]); hi = Math.max(hi, s[key]); }
      if (hi === -Infinity) return;
      if (hi === lo) { hi += 1; lo -= 1; }
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    let started = false;
    for (const s of samples) {
      if (s[key] == null) continue;
      const x = ((s.t - t0) / span) * (w - 8) + 4;
      const y = h - 8 - ((s[key] - lo) / (hi - lo)) * (h - 16);
      if (!started) { ctx.moveTo(x, y); started = true; }
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  });
}

setInterval(poll, 150);
poll();
syncDeg();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    server_version = "ServoLab/1.0"

    def _send_json(self, obj, status=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        length = int(self.headers.get("Content-Length", 0) or 0)
        if not length:
            return {}
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return {}

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = INDEX_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/api/state":
            self._send_json(get_state())
            return
        self._send_json({"error": "not found"}, 404)

    def do_POST(self):
        data = self._body()
        try:
            if self.path == "/api/reconnect":
                open_bus()
                self._send_json(get_state())
                return
            if self.path == "/api/torque":
                enable = data.get("enable")
                if bus is None:
                    open_bus()
                with bus_lock:
                    if enable is None:
                        enable = 0 if read_reg("torque_enable", 1) else 1
                    write_reg("torque_enable", 1 if enable else 0)
                self._send_json(get_state())
                return
            if self.path == "/api/go":
                pos = int(data.get("position", 0))
                pos = max(0, min(RESOLUTION - 1, pos))
                if bus is None:
                    open_bus()
                with bus_lock:
                    write_reg("torque_enable", 1)
                    write_reg("goal_position", pos)
                self._send_json(get_state())
                return
            if self.path == "/api/stop":
                sweep["stop"] = True
                test["stop"] = True
                if bus is not None:
                    with bus_lock:
                        write_reg("torque_enable", 0)
                self._send_json(get_state())
                return
            if self.path == "/api/test":
                action = data.get("action")
                if action == "stop":
                    sweep["stop"] = True
                    test["stop"] = True
                    self._send_json(get_state())
                    return
                if action == "start":
                    kind = data.get("kind", "")
                    params = data.get("params") or {}
                    if not start_test(kind, params):
                        self._send_json({"error": "another test is running or unknown kind"}, 409)
                        return
                    self._send_json(get_state())
                    return
            self._send_json({"error": "not found"}, 404)
        except Exception as e:  # noqa: BLE001
            self._send_json({"error": f"{type(e).__name__}: {e}"}, 500)

    def log_message(self, fmt, *args):  # silence request logging
        pass


def main():
    open_bus()
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Servo Lab listening on http://{HOST}:{PORT}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
