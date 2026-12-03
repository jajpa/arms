#!/usr/bin/env python3
"""Web console for the calibrated SO-101 follower arm (6 joints).

Uses the calibrated `SO101Follower` API, so body joints are commanded in
degrees relative to each joint's calibrated mid-range, and the gripper in
0..100 (0 = closed, 100 = open). Targets are clamped to the recorded
mechanical range and interpolated smoothly.

Run (with serial access):
    newgrp dialout   # then:
    scripts/arm_webapp.py
"""

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from lerobot.motors import Motor, MotorCalibration, MotorNormMode, SerialMotorsBus
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

DEV = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B91029764-if00"
ARM_ID = "follower"
ENCODER_MAX = 4095
HOST = "127.0.0.1"
PORT = 8765

# Safety monitor: release a single motor if it stays overloaded this long.
OVERLOAD_PCT = 80.0       # |present_load| >= 80% of rated torque
OVERLOAD_SECONDS = 10.0   # continuous overload before releasing
SAFETY_INTERVAL = 0.5     # seconds between monitor samples

BODY = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
JOINTS = BODY + ["gripper"]
JOINT_IDS = {
    "shoulder_pan": 1,
    "shoulder_lift": 2,
    "elbow_flex": 3,
    "wrist_flex": 4,
    "wrist_roll": 5,
    "gripper": 6,
}

# Named poses. Body values are degrees around the calibrated mid-range; the
# gripper is 0 (closed) .. 100 (open). All values are clamped server-side.
# Signs follow the calibrated joint axes; flip a joint's sign here if your
# assembly moves it the other way.
PRESETS = {
    "Home": {
        "shoulder_pan": 0, "shoulder_lift": 0, "elbow_flex": 0,
        "wrist_flex": 0, "wrist_roll": 0, "gripper": 50,
    },
    "Compact": {
        "shoulder_pan": 0, "shoulder_lift": -25, "elbow_flex": 65,
        "wrist_flex": -40, "wrist_roll": 0, "gripper": 80,
    },
    "Extended": {
        "shoulder_pan": 0, "shoulder_lift": 25, "elbow_flex": -55,
        "wrist_flex": 20, "wrist_roll": 0, "gripper": 20,
    },
    "Reach Left": {
        "shoulder_pan": 50, "shoulder_lift": 10, "elbow_flex": -25,
        "wrist_flex": 10, "wrist_roll": 0, "gripper": 50,
    },
    "Reach Right": {
        "shoulder_pan": -50, "shoulder_lift": 10, "elbow_flex": -25,
        "wrist_flex": 10, "wrist_roll": 0, "gripper": 50,
    },
    "Wave": {
        "shoulder_pan": 0, "shoulder_lift": 20, "elbow_flex": -40,
        "wrist_flex": 40, "wrist_roll": 60, "gripper": 100,
    },
    "Inspect": {
        "shoulder_pan": 0, "shoulder_lift": 0, "elbow_flex": 30,
        "wrist_flex": 60, "wrist_roll": 90, "gripper": 50,
    },
    "Gripper Open": {
        "shoulder_pan": 0, "shoulder_lift": 0, "elbow_flex": 0,
        "wrist_flex": 0, "wrist_roll": 0, "gripper": 100,
    },
    "Gripper Closed": {
        "shoulder_pan": 0, "shoulder_lift": 0, "elbow_flex": 0,
        "wrist_flex": 0, "wrist_roll": 0, "gripper": 0,
    },
}

robot = None
robot_lock = threading.Lock()
torque_on = False
move_state = {"running": False, "stop": False, "targets": {}}
move_thread = None

safety = {"released": {}, "events": []}
overload_since = {}


def limits_from_calibration(cal, available=JOINTS):
    limits = {}
    for joint in available:
        c = cal[joint]
        if joint == "gripper":
            limits[joint] = (0.0, 100.0)
        else:
            mid = (c.range_min + c.range_max) / 2.0
            lo = round((c.range_min - mid) * 360.0 / ENCODER_MAX, 2)
            hi = round((c.range_max - mid) * 360.0 / ENCODER_MAX, 2)
            limits[joint] = (lo, hi)
    return limits


def clamp(joint, value, limits):
    lo, hi = limits[joint]
    return max(lo, min(hi, float(value)))


def raw_from_normalized(joint, value, cal):
    c = cal[joint]
    if joint == "gripper":
        return round(c.range_min + value / 100.0 * (c.range_max - c.range_min))
    mid = (c.range_min + c.range_max) / 2.0
    return round(value * ENCODER_MAX / 360.0 + mid)


def load_calibration(arm_id):
    home = os.environ.get("HF_LEROBOT_HOME", os.path.expanduser("~/.cache/huggingface/lerobot"))
    path = Path(home) / "calibration" / "robots" / "so_follower" / f"{arm_id}.json"
    data = json.loads(path.read_text())
    return {name: MotorCalibration(**data[name]) for name in JOINTS if name in data}


MOTOR_NORM = {
    name: (MotorNormMode.RANGE_0_100 if name == "gripper" else MotorNormMode.DEGREES)
    for name in JOINTS
}


class PartialArm:
    """Controls whichever joints answer when a full six-joint handshake fails."""

    def __init__(self, port, arm_id):
        self.port = port
        self.id = arm_id
        self.available = []
        self.bus = None
        self.calibration = load_calibration(arm_id)

    @property
    def is_connected(self):
        return self.bus is not None and self.bus.is_connected

    def connect(self):
        motors = {name: Motor(JOINT_IDS[name], "sts3215", MOTOR_NORM[name]) for name in JOINTS}
        bus = SerialMotorsBus(self.port, motors)
        bus.calibration = self.calibration
        bus.connect(handshake=False)
        self.bus = bus
        self.available = [name for name in JOINTS if bus.ping(JOINT_IDS[name]) is not None]
        if not self.available:
            bus.disconnect(disable_torque=False)
            self.bus = None
            raise ConnectionError("no servos answered")
        bus.disable_torque(self.available)
        return self

    def get_observation(self):
        vals = self.bus.sync_read("Present_Position", self.available, normalize=True)
        return {f"{name}.pos": vals[name] for name in self.available}

    def send_action(self, action):
        goals = {k[:-4]: v for k, v in action.items() if k.endswith(".pos") and k[:-4] in self.available}
        if goals:
            self.bus.sync_write("Goal_Position", goals, normalize=True)
        return {f"{name}.pos": value for name, value in goals.items()}

    def disconnect(self):
        if self.bus is None:
            return
        try:
            self.bus.disable_torque(self.available)
        except Exception:
            pass
        try:
            self.bus.disconnect(disable_torque=False)
        finally:
            self.bus = None


def enable_all(r):
    released = safety["released"]
    if isinstance(r, PartialArm):
        motors = [m for m in r.available if m not in released]
    else:
        motors = [m for m in JOINTS if m not in released]
    if motors:
        r.bus.enable_torque(motors)


def disable_all(r):
    if isinstance(r, PartialArm):
        r.bus.disable_torque(r.available)
    else:
        r.bus.disable_torque()


def connect():
    """Connect all six joints, or fall back to a partial bus for whatever answers."""
    global robot, torque_on
    with robot_lock:
        if robot is not None and getattr(robot, "is_connected", False):
            return None
        last = None
        for _ in range(2):
            try:
                if robot is not None:
                    try:
                        robot.disconnect()
                    except Exception:
                        pass
                robot = SO101Follower(SO101FollowerConfig(port=DEV, id=ARM_ID))
                robot.connect(calibrate=False)
                torque_on = True
                return None
            except Exception as e:  # noqa: BLE001
                last = e
                try:
                    if robot is not None:
                        robot.disconnect()
                except Exception:
                    pass
                time.sleep(0.6)

        # Full handshake needs all six; fall back to the joints that answer.
        try:
            robot = PartialArm(DEV, ARM_ID).connect()
            torque_on = False
            return None
        except Exception as e:  # noqa: BLE001
            robot = None
            return (
                f"full connect failed: {type(last).__name__}: {last}; "
                f"partial failed: {type(e).__name__}: {e}"
            )


def reconnect():
    """Drop the current session and scan the bus again (used by Reconnect)."""
    global robot, torque_on
    with robot_lock:
        if robot is not None:
            try:
                robot.disconnect()
            except Exception:
                pass
        robot = None
        torque_on = False
    return connect()


def get_limits():
    if robot is None:
        return None
    cal = getattr(robot.bus, "calibration", None)
    if not cal:
        return None
    available = getattr(robot, "available", JOINTS)
    return limits_from_calibration(cal, available)


def get_state():
    global torque_on
    st = {
        "connected": False,
        "port": DEV,
        "id": ARM_ID,
        "torque_on": False,
        "moving": move_state["running"],
        "error": None,
        "joints": [],
        "presets": PRESETS,
        "available": JOINTS,
        "missing": [],
        "partial": False,
        "safety": {
            "released": sorted(safety["released"]),
            "events": safety["events"][-5:],
        },
    }
    if robot is None:
        st["error"] = "not connected"
        return st
    with robot_lock:
        cal = getattr(robot.bus, "calibration", None)
        if not cal:
            st["error"] = "no calibration loaded"
            return st
        available = getattr(robot, "available", JOINTS)
        limits = limits_from_calibration(cal, available)
        try:
            obs = robot.get_observation()
        except Exception as e:  # noqa: BLE001
            st["error"] = f"{type(e).__name__}: {e}"
            return st
    st["available"] = available
    st["missing"] = [joint for joint in JOINTS if joint not in available]
    st["partial"] = bool(st["missing"])
    for joint in available:
        value = obs.get(f"{joint}.pos")
        lo, hi = limits[joint]
        unit = "%" if joint == "gripper" else "deg"
        raw = None
        if value is not None:
            raw = raw_from_normalized(joint, value, cal)
        st["joints"].append(
            {
                "name": joint,
                "id": JOINT_IDS[joint],
                "value": value,
                "unit": unit,
                "lo": lo,
                "hi": hi,
                "raw": raw,
            }
        )
    st["connected"] = True
    st["torque_on"] = torque_on
    return st


def get_telemetry():
    if robot is None or not getattr(robot.bus, "is_connected", False):
        return {"error": "arm not connected", "joints": {}}
    available = getattr(robot, "available", JOINTS)
    with robot_lock:
        out = {}
        for reg, key in (
            ("present_voltage", "voltage"),
            ("present_temperature", "temperature"),
            ("present_load", "load_pct"),
            ("present_speed", "speed_deg_s"),
            ("present_current", "current_ma"),
            ("torque_enable", "torque"),
            ("moving", "moving"),
            ("status", "status"),
        ):
            try:
                vals = robot.bus.sync_read(reg, available, normalize=False)
            except Exception as e:  # noqa: BLE001
                return {"error": f"{type(e).__name__}: {e}", "joints": {}}
            for joint in available:
                out.setdefault(joint, {})[key] = vals.get(joint)
    # Convert to human units.
    for joint, d in out.items():
        if d.get("voltage") is not None:
            d["voltage"] = round(d["voltage"] / 10.0, 1)
        if d.get("load_pct") is not None:
            d["load_pct"] = round(d["load_pct"] / 10.0, 1)
        if d.get("speed_deg_s") is not None:
            d["speed_deg_s"] = round(d["speed_deg_s"] / ENCODER_MAX * 360.0, 1)
        if d.get("current_ma") is not None:
            d["current_ma"] = round(d["current_ma"] * 6.5, 1)
    return {"error": None, "joints": out}


def _move(targets, duration):
    global torque_on
    move_state.update({"running": True, "stop": False, "targets": targets})
    try:
        with robot_lock:
            enable_all(robot)
            torque_on = True
        obs = robot.get_observation()
        start = {j: obs[f"{j}.pos"] for j in targets}
        steps = max(1, int(duration * 50))
        for i in range(1, steps + 1):
            if move_state["stop"]:
                break
            a = i / steps
            action = {f"{j}.pos": start[j] + (targets[j] - start[j]) * a for j in targets}
            with robot_lock:
                robot.send_action(action)
            time.sleep(1.0 / 50.0)
    except Exception as e:  # noqa: BLE001
        move_state["error"] = f"{type(e).__name__}: {e}"
    finally:
        move_state.update({"running": False, "targets": {}})


def start_move(targets, duration):
    global move_thread
    if move_state["running"]:
        return False
    limits = get_limits()
    if limits is None:
        return False
    targets = {j: v for j, v in targets.items() if j in limits and j not in safety["released"]}
    targets = {j: clamp(j, v, limits) for j, v in targets.items()}
    move_thread = threading.Thread(target=_move, args=(targets, float(duration)), daemon=True)
    move_thread.start()
    return True


def _available(r):
    return getattr(r, "available", JOINTS)


def clear_safety():
    safety["released"].clear()
    safety["events"].clear()
    overload_since.clear()


def safety_loop():
    """Release a single joint if it stays overloaded for OVERLOAD_SECONDS."""
    global torque_on
    while True:
        try:
            r = robot
            if r is not None and getattr(r, "is_connected", False):
                available = [j for j in _available(r) if j not in safety["released"]]
                if available:
                    with robot_lock:
                        loads = r.bus.sync_read("present_load", available, normalize=False)
                        statuses = r.bus.sync_read("status", available, normalize=False)
                        torques = r.bus.sync_read("torque_enable", available, normalize=False)
                    now = time.time()
                    for joint in available:
                        load = abs(loads.get(joint) or 0)
                        status = statuses.get(joint) or 0
                        torque = torques.get(joint) or 0
                        overloaded = bool(torque) and (
                            load >= OVERLOAD_PCT * 10 or (status & (0x04 | 0x08 | 0x20))
                        )
                        if not overloaded:
                            overload_since.pop(joint, None)
                            continue
                        started = overload_since.setdefault(joint, now)
                        if now - started < OVERLOAD_SECONDS:
                            continue
                        try:
                            with robot_lock:
                                r.bus.disable_torque([joint])
                        except Exception as e:  # noqa: BLE001
                            print(f"[safety] failed to release {joint}: {e}", flush=True)
                            continue
                        event = {
                            "joint": joint,
                            "seconds": round(now - started, 1),
                            "load_pct": round(load / 10.0, 1),
                            "status": status,
                            "at": time.strftime("%H:%M:%S"),
                        }
                        safety["released"][joint] = event
                        safety["events"].append(event)
                        safety["events"] = safety["events"][-20:]
                        overload_since.pop(joint, None)
                        torque_on = False
                        print(f"[safety] released {joint}: {event}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[safety] monitor error: {type(e).__name__}: {e}", flush=True)
        time.sleep(SAFETY_INTERVAL)


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SO-101 Follower Console</title>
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
    background: var(--background); color: var(--foreground);
    font: 14px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    -webkit-font-smoothing: antialiased; padding: 28px clamp(16px, 4vw, 48px) 56px;
  }
  header { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; margin-bottom: 20px; }
  header h1 { font-size: 18px; font-weight: 600; margin: 0; letter-spacing: -.01em; }
  header h1 span { color: var(--muted-foreground); }
  .pill {
    display: inline-flex; align-items: center; gap: 7px; height: 26px; padding: 0 11px;
    border-radius: 999px; font-size: 12px; font-weight: 500;
    border: 1px solid var(--border); background: var(--card); color: var(--muted-foreground);
  }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: #71717a; }
  .pill.on { color: #34d399; border-color: rgba(52,211,153,.3); }
  .pill.on .dot { background: #34d399; }
  .pill.off { color: var(--destructive); border-color: rgba(248,113,113,.3); }
  .pill.off .dot { background: var(--destructive); }
  .spacer { margin-left: auto; }
  button {
    display: inline-flex; align-items: center; justify-content: center; gap: 6px;
    height: 34px; padding: 0 13px; border-radius: var(--radius);
    border: 1px solid var(--border); background: transparent; color: var(--foreground);
    font-size: 13px; font-weight: 500; cursor: pointer; transition: background .15s, border-color .15s;
  }
  button:hover { background: #18181b; border-color: #3f3f46; }
  button:focus-visible { outline: 2px solid var(--ring); outline-offset: 2px; }
  button.primary { background: var(--primary); color: var(--primary-foreground); border-color: var(--primary); font-weight: 600; }
  button.primary:hover { background: #e4e4e7; border-color: #e4e4e7; }
  button.danger { color: var(--destructive); border-color: rgba(248,113,113,.35); }
  button.danger:hover { background: rgba(248,113,113,.1); border-color: rgba(248,113,113,.5); }
  .banner {
    border: 1px solid rgba(245,158,11,.28); background: rgba(245,158,11,.06);
    color: #fbbf24; border-radius: var(--radius); padding: 9px 13px; font-size: 12.5px; margin-bottom: 18px;
  }
  .grid { display: grid; gap: 12px; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); margin-bottom: 16px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: var(--radius); padding: 14px 16px; }
  .card h3 { margin: 0 0 10px; font-size: 13px; font-weight: 600; display: flex; align-items: baseline; gap: 8px; }
  .card h3 .val { margin-left: auto; font-size: 20px; font-variant-numeric: tabular-nums; }
  .card h3 .unit { color: var(--muted-foreground); font-size: 12px; font-weight: 400; }
  .joint-row { display: flex; gap: 8px; align-items: center; margin-bottom: 8px; }
  input[type=range] { flex: 1; accent-color: var(--foreground); height: 18px; }
  input[type=number], select {
    background: var(--background); border: 1px solid var(--border); color: var(--foreground);
    border-radius: var(--radius); height: 32px; padding: 0 9px; font-size: 13px; width: 84px;
    font-variant-numeric: tabular-nums;
  }
  input:focus-visible, select:focus-visible { outline: 2px solid var(--ring); outline-offset: 1px; border-color: transparent; }
  .range-note { color: var(--muted-foreground); font-size: 11px; margin-bottom: 8px; }
  .layout { display: grid; grid-template-columns: 1fr; gap: 12px; }
  .toolbar { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
  .toolbar .lbl { color: var(--muted-foreground); font-size: 12.5px; }
  .live-toggle { display: inline-flex; align-items: center; gap: 6px; color: var(--muted-foreground); font-size: 12.5px; }
  .live-toggle input { accent-color: var(--foreground); }
  .presets { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }
  .presets button { height: 32px; padding: 0 11px; font-size: 12.5px; }
  .presets .lbl { color: var(--muted-foreground); font-size: 12.5px; align-self: center; margin-right: 2px; }
  canvas { width: 100%; height: 260px; display: block; }
  .legend { display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 10px; font-size: 12px; color: var(--muted-foreground); }
  .legend i { display: inline-block; width: 12px; height: 2px; margin-right: 6px; vertical-align: middle; }
  table { border-collapse: collapse; width: 100%; font-size: 12.5px; }
  th, td { padding: 5px 8px; border-bottom: 1px solid #1c1c20; text-align: right; font-variant-numeric: tabular-nums; }
  th:first-child, td:first-child { text-align: left; color: var(--muted-foreground); font-weight: 500; }
  th { color: var(--muted-foreground); font-weight: 500; }
  .err { color: var(--destructive); font-size: 12.5px; margin-top: 10px; white-space: pre-wrap; }
  .section { margin-bottom: 20px; }
  .section-head { display: flex; align-items: baseline; gap: 10px; margin: 0 0 12px; }
  .section-head h2 { margin: 0; font-size: 15px; font-weight: 600; letter-spacing: -.01em; }
  .section-head .muted { color: var(--muted-foreground); font-size: 12px; }
  .badge {
    display: inline-flex; align-items: center; padding: 1px 8px; border-radius: 6px;
    font-size: 11px; font-weight: 500; line-height: 1.6;
    border: 1px solid var(--border); color: var(--muted-foreground); background: transparent;
  }
  .badge.ok { color: #34d399; border-color: rgba(52,211,153,.35); }
  .badge.warn { color: #fbbf24; border-color: rgba(245,158,11,.35); }
  .badge.bad { color: var(--destructive); border-color: rgba(248,113,113,.35); }
  #joints { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  @media (max-width: 1000px) { #joints { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  @media (max-width: 640px) { #joints { grid-template-columns: 1fr; } }
  .summary { display: grid; gap: 12px; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); margin-bottom: 16px; }
  .summary .card .value { font-size: 24px; margin-top: 4px; }
  .health-table td:first-child { color: var(--foreground); font-weight: 500; }
  .health-table td { white-space: nowrap; }
  .health-table th { height: 38px; font-size: 12px; }
  .health-table tbody tr { border-bottom: 1px solid #1c1c20; }
  .health-table tbody tr:hover { background: rgba(255,255,255,.02); }
  .card { box-shadow: 0 1px 2px 0 rgb(0 0 0 / 0.05); }
  .card.offline { opacity: .55; border-style: dashed; box-shadow: none; }
</style>
</head>
<body>
  <header>
    <h1>SO-101 <span>Follower Console</span></h1>
    <div id="status" class="pill off"><span class="dot"></span><span id="status-text">connecting</span></div>
    <div id="torque-pill" class="pill off"><span class="dot"></span><span>torque</span></div>
    <span class="spacer"></span>
    <button id="reconnect">Reconnect</button>
    <button id="hold">Hold</button>
    <button id="release" class="danger">Release</button>
  </header>

  <div id="partial-banner" class="banner" style="display:none; border-color:rgba(248,113,113,.35); background:rgba(248,113,113,.06); color:var(--destructive)"></div>
  <div id="safety-banner" class="banner" style="display:none; border-color:rgba(248,113,113,.5); background:rgba(248,113,113,.08); color:var(--destructive)"></div>

  <div class="banner">The arm holds its pose while torque is on. Before moving, ensure the workspace is clear and the arm can travel without obstruction. <b>Release</b> makes all joints limp. Sliders set <b>targets</b>; the large joint value is the <b>live</b> position.</div>

  <div class="section">
    <div class="section-head"><h2>Control</h2><span class="muted">targets, presets, and per-joint moves</span></div>
    <div class="toolbar" style="margin-bottom:16px">
      <span class="lbl">Move duration</span>
      <input id="duration" type="number" value="1.5" min="0.1" step="0.1" style="width:90px"> <span class="lbl">s</span>
      <label class="live-toggle"><input type="checkbox" id="live-sliders" checked> Live sliders</label>
      <button id="apply-all" class="primary">Move all targets</button>
      <button id="sync">Sync to current</button>
      <button id="stop" class="danger">Stop motion</button>
      <button id="clear-safety">Clear safety</button>
      <span class="lbl" id="move-status" style="margin-left:auto">idle</span>
    </div>
    <div class="presets" id="presets"></div>
    <div class="grid" id="joints"></div>
  </div>

  <div class="card" style="margin-bottom:20px">
    <div class="section-head"><h2>Live positions</h2><span class="muted">deg, gripper %</span></div>
    <div class="legend" id="legend"></div>
    <canvas id="chart" width="1000" height="260"></canvas>
    <div id="err" class="err"></div>
  </div>

  <div class="section">
    <div class="section-head"><h2>Servo health</h2><span class="muted">live telemetry, 1 Hz</span></div>
    <div class="summary" id="health-summary"></div>
    <div class="card">
      <table class="health-table" id="health-table">
        <thead><tr>
          <th>Joint</th><th>ID</th><th>Status</th><th>Temp</th><th>Voltage</th>
          <th>Load</th><th>Current</th><th>Speed</th><th>Torque</th><th>Moving</th><th>Position</th>
        </tr></thead>
        <tbody></tbody>
      </table>
      <div id="health-err" class="err"></div>
    </div>
  </div>

<script>
const $ = (id) => document.getElementById(id);
const COLORS = ["#60a5fa", "#fbbf24", "#a78bfa", "#34d399", "#f87171", "#f472b6"];
let joints = [];
let samples = {};
const MAX_SAMPLES = 600;
const pal = {};
const targets = {};   // user targets, independent of live position
const live = {};      // last live position per joint
const liveRaw = {};   // last raw encoder position per joint
const jogTimers = {}, jogLast = {}, jogPending = {};
let presets = {};
let missingJoints = [];
let releasedJoints = [];

function unitFor(j) { return j.name === "gripper" ? "%" : "deg"; }

function setTarget(name, value) {
  targets[name] = value;
  const r = $("rng-" + name), n = $("num-" + name);
  if (r) r.value = value;
  if (n) n.value = value;
}

function syncTargets() {
  joints.forEach(j => {
    const v = live[j.name] == null ? 0 : Math.round(live[j.name] * 100) / 100;
    setTarget(j.name, v);
  });
}

function applyPreset(name) {
  const p = presets[name];
  if (!p) return;
  Object.entries(p).forEach(([k, v]) => setTarget(k, v));
  post("/api/go", { targets: p, duration: durationVal() });
}

function buildPresets(list) {
  presets = list || {};
  const box = $("presets");
  box.innerHTML = '<span class="lbl">Poses</span>';
  Object.keys(presets).forEach(name => {
    const b = document.createElement("button");
    b.textContent = name;
    b.addEventListener("click", () => applyPreset(name));
    box.appendChild(b);
  });
}

async function post(url, body) {
  try {
    const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
    if (!r.ok) { const t = await r.text(); $("err").textContent = "request failed: " + t; }
  } catch (e) { $("err").textContent = "fetch error: " + e; }
}

function buildJoints(list) {
  joints = list;
  $("joints").innerHTML = "";
  $("legend").innerHTML = "";
  list.forEach((j, i) => {
    pal[j.name] = COLORS[i % COLORS.length];
    $("legend").innerHTML += `<span><i style="background:${pal[j.name]}"></i>${j.name}</span>`;
    const step = 0.01;
    const card = document.createElement("div");
    card.className = "card";
    card.innerHTML = `
      <h3>${j.name} <span class="unit" style="color:var(--muted-foreground)">${j.unit}</span>
        <span class="val" id="val-${j.name}">—</span></h3>
      <div class="joint-row">
        <input type="range" id="rng-${j.name}" min="${j.lo}" max="${j.hi}" step="${step}" value="0">
        <input type="number" id="num-${j.name}" step="${step}" value="0">
        <button id="go-${j.name}">Go</button>
      </div>
      <div class="range-note" id="note-${j.name}"></div>`;
    $("joints").appendChild(card);
    const init = j.value == null ? 0 : Math.round(j.value * 100) / 100;
    setTarget(j.name, init);
    const rng = $("rng-" + j.name), num = $("num-" + j.name);
    rng.addEventListener("input", () => {
      targets[j.name] = +rng.value;
      num.value = rng.value;
      if ($("live-sliders").checked) jog(j.name, +rng.value);
    });
    rng.addEventListener("change", () => {
      if ($("live-sliders").checked) jogNow(j.name, +rng.value);
    });
    num.addEventListener("input", () => { targets[j.name] = +num.value; rng.value = num.value; });
    $("go-" + j.name).addEventListener("click", () => {
      post("/api/go", { targets: { [j.name]: targets[j.name] }, duration: durationVal() });
    });
  });
  missingJoints.forEach(name => {
    const card = document.createElement("div");
    card.className = "card offline";
    card.innerHTML = `
      <h3>${name} <span class="unit" style="color:var(--muted-foreground)">offline</span></h3>
      <div class="range-note">Not responding — excluded from targets and telemetry.</div>`;
    $("joints").appendChild(card);
  });
}

function durationVal() { return Math.max(0.1, +$("duration").value || 1.5); }

// Live sliders: throttle to ~20 updates/s per joint, keep only the latest value.
function jogNow(name, value) {
  jogLast[name] = performance.now();
  post("/api/jog", { joint: name, value });
}

function jog(name, value) {
  jogPending[name] = value;
  const now = performance.now();
  const wait = 50 - (now - (jogLast[name] || 0));
  if (wait <= 0) {
    clearTimeout(jogTimers[name]);
    jogTimers[name] = null;
    jogNow(name, value);
  } else if (!jogTimers[name]) {
    jogTimers[name] = setTimeout(() => {
      jogTimers[name] = null;
      jogNow(name, jogPending[name]);
    }, wait);
  }
}

$("apply-all").addEventListener("click", () => {
  const t = {};
  joints.forEach(j => { t[j.name] = targets[j.name] == null ? 0 : targets[j.name]; });
  post("/api/go", { targets: t, duration: durationVal() });
});
$("sync").addEventListener("click", syncTargets);
$("stop").addEventListener("click", () => post("/api/stop"));
$("reconnect").addEventListener("click", () => post("/api/connect", {}));
$("clear-safety").addEventListener("click", () => post("/api/safety/clear", {}));
$("hold").addEventListener("click", () => post("/api/hold"));
$("release").addEventListener("click", () => post("/api/relax"));

function fmt(v, d = 0) { return v == null ? "—" : (+v).toFixed(d); }

async function pollState() {
  try {
    const r = await fetch("/api/state"); const s = await r.json();
    $("err").textContent = s.error || "";
    $("status").classList.toggle("on", !!s.connected); $("status").classList.toggle("off", !s.connected);
    $("status-text").textContent = s.connected ? (s.partial ? "partial" : "connected") : (s.error ? "offline" : "no arm");
    missingJoints = s.missing || [];
    const pb = $("partial-banner");
    if (missingJoints.length) {
      pb.style.display = "block";
      pb.textContent = `Offline joints: ${missingJoints.join(", ")} — controls and telemetry cover the ${(s.available || []).length} responding servo(s).`;
    } else {
      pb.style.display = "none";
    }
    $("torque-pill").classList.toggle("on", !!s.torque_on); $("torque-pill").classList.toggle("off", !s.torque_on);
    $("move-status").textContent = s.moving ? "moving…" : "idle";
    if (!joints.length && s.joints.length) { buildJoints(s.joints); buildPresets(s.presets); }
    s.joints.forEach(j => {
      live[j.name] = j.value;
      liveRaw[j.name] = j.raw;
      const el = $("val-" + j.name); if (el) el.textContent = fmt(j.value, j.name === "gripper" ? 0 : 1);
      const note = $("note-" + j.name);
      if (note) note.textContent = `${fmt(j.lo,1)} … ${fmt(j.hi,1)} ${j.unit} · raw ${fmt(j.raw)}`;
    });

    releasedJoints = (s.safety && s.safety.released) || [];
    const safetyEvents = (s.safety && s.safety.events) || [];
    const sb = $("safety-banner");
    if (safetyEvents.length) {
      const ev = safetyEvents[safetyEvents.length - 1];
      sb.style.display = "block";
      sb.textContent = `Safety release: ${ev.joint} held ≥ ${ev.seconds}s overload (peak ${ev.load_pct}% load, status 0x${ev.status.toString(16)}) at ${ev.at} — torque disabled on that joint. Clear safety, then Hold to re-energize.`;
    } else {
      sb.style.display = "none";
    }
    releasedJoints.forEach(name => {
      if (live[name] != null) setTarget(name, Math.round(live[name] * 100) / 100);
    });

    if (s.connected) {
      s.joints.forEach(j => {
        if (j.value == null) return;
        (samples[j.name] = samples[j.name] || []).push({ t: performance.now(), v: j.value });
        if (samples[j.name].length > MAX_SAMPLES) samples[j.name].shift();
      });
      draw();
    }
  } catch (e) { $("err").textContent = "poll error: " + e; }
}

const STATUS_BITS = [[0x01, "voltage"], [0x02, "sensor"], [0x04, "temperature"], [0x08, "current"], [0x20, "overload"]];

function statusBadge(v) {
  if (v == null) return '<span class="badge">—</span>';
  if (v === 0) return '<span class="badge ok">OK</span>';
  const names = STATUS_BITS.filter(([bit]) => v & bit).map(([, name]) => name);
  return `<span class="badge bad">${names.length ? names.join(", ") : "0x" + v.toString(16)}</span>`;
}
function tempBadge(t) {
  if (t == null) return "—";
  const cls = t >= 60 ? "bad" : t >= 50 ? "warn" : "ok";
  return `<span class="badge ${cls}">${t} °C</span>`;
}
function voltBadge(v) {
  if (v == null) return "—";
  const cls = v < 10.5 ? "bad" : v < 11.2 ? "warn" : v > 13.2 ? "warn" : "ok";
  return `<span class="badge ${cls}">${v.toFixed(1)} V</span>`;
}

function healthCard(label, value, tone) {
  const color = tone === "bad" ? "var(--destructive)" : tone === "warn" ? "#fbbf24" : tone === "ok" ? "#34d399" : "var(--foreground)";
  return `<div class="card"><div class="label">${label}</div><div class="value" style="color:${color}">${value}</div></div>`;
}

function renderHealthSummary(rows) {
  const temps = rows.map(r => r.temp).filter(v => v != null);
  const volts = rows.map(r => r.volt).filter(v => v != null);
  const alarms = rows.filter(r => r.status).length;
  const torque = rows.filter(r => r.torque).length;
  const maxT = temps.length ? Math.max(...temps) : null;
  const minV = volts.length ? Math.min(...volts) : null;
  $("health-summary").innerHTML = [
    healthCard("Hottest servo", maxT == null ? "—" : `${maxT} °C`, maxT == null ? "" : maxT >= 60 ? "bad" : maxT >= 50 ? "warn" : "ok"),
    healthCard("Lowest voltage", minV == null ? "—" : `${minV.toFixed(1)} V`, minV == null ? "" : minV < 10.5 ? "bad" : minV < 11.2 ? "warn" : "ok"),
    healthCard("Alarms", rows.length ? `${alarms} / ${rows.length}` : "—", !rows.length ? "" : alarms ? "bad" : "ok"),
    healthCard("Torque on", rows.length ? `${torque} / ${rows.length}` : "—", rows.length && torque ? "ok" : ""),
    healthCard("Offline joints", missingJoints.length ? `${missingJoints.length}` : "0", missingJoints.length ? "bad" : "ok"),
    healthCard("Safety releases", releasedJoints.length ? `${releasedJoints.length}` : "0", releasedJoints.length ? "bad" : "ok"),
  ].join("");
}

async function pollTelemetry() {
  try {
    const r = await fetch("/api/telemetry"); const t = await r.json();
    const err = $("health-err");
    if (t.error) {
      err.textContent = t.error;
      $("health-table").querySelector("tbody").innerHTML = "";
      renderHealthSummary([]);
      return;
    }
    err.textContent = "";
    if (!joints.length) { renderHealthSummary([]); return; }
    const body = $("health-table").querySelector("tbody");
    const rows = [];
    body.innerHTML = "";
    joints.forEach(j => {
      const d = t.joints[j.name] || {};
      const pos = live[j.name], raw = liveRaw[j.name];
      const posTxt = pos == null ? "—"
        : (j.unit === "%" ? `${pos.toFixed(0)}% / ${fmt(raw)}` : `${pos.toFixed(1)}° / ${fmt(raw)}`);
      rows.push({ temp: d.temperature, volt: d.voltage, status: d.status, torque: d.torque });
      body.insertAdjacentHTML("beforeend", `<tr>
        <td>${j.name}</td>
        <td>${j.id}</td>
        <td>${releasedJoints.includes(j.name) ? '<span class="badge bad">released</span>' : statusBadge(d.status)}</td>
        <td>${tempBadge(d.temperature)}</td>
        <td>${voltBadge(d.voltage)}</td>
        <td>${fmt(d.load_pct, 0)} %</td>
        <td>${fmt(d.current_ma, 1)} mA</td>
        <td>${fmt(d.speed_deg_s, 0)} °/s</td>
        <td>${d.torque ? '<span class="badge ok">on</span>' : '<span class="badge">off</span>'}</td>
        <td>${d.moving ? '<span class="badge warn">moving</span>' : '<span class="badge">idle</span>'}</td>
        <td>${posTxt}</td>
      </tr>`);
    });
    renderHealthSummary(rows);
  } catch (e) { $("health-err").textContent = "telemetry error: " + e; }
}

function draw() {
  const cv = $("chart");
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth || cv.width, h = cv.clientHeight || cv.height;
  if (cv.width !== w * dpr || cv.height !== h * dpr) { cv.width = w * dpr; cv.height = h * dpr; }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const lo = -180, hi = 180;
  const plotLeft = 30, plotRight = w - 8, plotW = plotRight - plotLeft;
  const plotTop = 8, plotH = h - 16;
  ctx.strokeStyle = "rgba(113,113,122,.14)"; ctx.lineWidth = 1;
  for (let i = 0; i <= 8; i++) {
    const gx = plotLeft + (i * plotW / 8);
    ctx.beginPath(); ctx.moveTo(gx, plotTop); ctx.lineTo(gx, plotTop + plotH); ctx.stroke();
  }
  for (let i = 0; i <= 4; i++) {
    const gy = plotTop + (i * plotH / 4);
    ctx.beginPath(); ctx.moveTo(plotLeft, gy); ctx.lineTo(plotRight, gy); ctx.stroke();
  }
  ctx.fillStyle = "#71717a";
  ctx.font = "11px system-ui, sans-serif";
  ctx.textAlign = "left";
  for (let i = 0; i <= 4; i++) {
    const val = hi - i * (hi - lo) / 4;
    const gy = plotTop + (i * plotH / 4);
    ctx.fillText(`${val}°`, 4, gy + 4);
  }
  ctx.textAlign = "left";
  ctx.fillText("-12 s", plotLeft, h - 2);
  ctx.textAlign = "center";
  ctx.fillText("-6 s", plotLeft + plotW / 2, h - 2);
  ctx.textAlign = "right";
  ctx.fillText("now", plotRight, h - 2);
  ctx.textAlign = "left";
  const t0 = performance.now() - 12000; // rolling 12s window
  joints.forEach(j => {
    const arr = samples[j.name]; if (!arr || arr.length < 2) return;
    ctx.strokeStyle = pal[j.name]; ctx.lineWidth = 1.5; ctx.beginPath(); let started = false;
    for (const p of arr) {
      const x = plotLeft + ((p.t - t0) / 12000) * plotW;
      const y = plotTop + plotH - ((p.v - lo) / (hi - lo)) * plotH;
      if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
    }
    ctx.stroke();
  });
}

setInterval(pollState, 150);
setInterval(pollTelemetry, 1000);
pollState();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    server_version = "ArmConsole/1.0"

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
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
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
        if self.path == "/api/telemetry":
            self._send_json(get_telemetry())
            return
        self._send_json({"error": "not found"}, 404)

    def do_POST(self):
        global torque_on
        data = self._body()
        try:
            if self.path == "/api/safety/clear":
                clear_safety()
                self._send_json(get_state())
                return
            if self.path == "/api/connect":
                err = reconnect()
                st = get_state()
                if err:
                    st["error"] = err
                self._send_json(st)
                return
            if self.path in ("/api/go", "/api/jog", "/api/hold", "/api/relax", "/api/stop", "/api/home"):
                err = connect()
                if err:
                    self._send_json({"error": err}, 503)
                    return
            if self.path == "/api/jog":
                joint = data.get("joint")
                if joint not in JOINTS:
                    self._send_json({"error": "unknown joint"}, 400)
                    return
                if joint in safety["released"]:
                    self._send_json({"error": f"{joint} is safety-released"}, 409)
                    return
                limits = get_limits()
                if limits is None or joint not in limits:
                    self._send_json({"error": f"{joint} is offline"}, 409)
                    return
                lo, hi = limits[joint]
                value = max(lo, min(hi, float(data.get("value", 0))))
                move_state["stop"] = True
                with robot_lock:
                    if not torque_on:
                        enable_all(robot)
                        torque_on = True
                    robot.send_action({f"{joint}.pos": value})
                self._send_json({"ok": True})
                return
            if self.path == "/api/go":
                targets = data.get("targets") or {}
                targets = {k: v for k, v in targets.items() if k in JOINTS}
                duration = float(data.get("duration", 1.5))
                if not start_move(targets, duration):
                    self._send_json({"error": "move already running or no calibration"}, 409)
                    return
                self._send_json(get_state())
                return
            if self.path == "/api/hold":
                with robot_lock:
                    enable_all(robot)
                    torque_on = True
                self._send_json(get_state())
                return
            if self.path == "/api/relax":
                with robot_lock:
                    disable_all(robot)
                    torque_on = False
                self._send_json(get_state())
                return
            if self.path == "/api/stop":
                move_state["stop"] = True
                self._send_json(get_state())
                return
            self._send_json({"error": "not found"}, 404)
        except Exception as e:  # noqa: BLE001
            self._send_json({"error": f"{type(e).__name__}: {e}"}, 500)

    def log_message(self, fmt, *args):
        pass


def main():
    connect()
    threading.Thread(target=safety_loop, daemon=True, name="safety").start()
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Follower console listening on http://{HOST}:{PORT}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
