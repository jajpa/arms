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
import math
import os
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import requests

from lerobot.motors import Motor, MotorCalibration, MotorNormMode, SerialMotorsBus
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_config import load_config, load_replays, save_replays  # noqa: E402
from camera import (  # noqa: E402
    CameraOffline,
    CameraService,
    draw_metric_grid,
    pixel_to_table_mm as cam_pixel_to_table_mm,
)
from vlm_agent import (  # noqa: E402
    compile_plan,
    draw_overlay,
    execute_closed_loop,
    execute_plan,
    load_homography,
    plan_from_image,
    save_run_log,
)
from xbox_teleop import Pad  # noqa: E402

CFG = load_config()
DEV = CFG["port"]
ARM_ID = CFG["arm_id"]
CALIBRATION_DIR = CFG["calibration_dir"]
PRESETS = CFG["presets"]
DEFAULT_SIGNS = {"shoulder_pan": 1, "shoulder_lift": -1, "elbow_flex": -1, "wrist_flex": -1, "wrist_roll": 1}
SIGNS_CFG = CFG.get("signs", DEFAULT_SIGNS)
ENCODER_MAX = 4095
HOST = "127.0.0.1"
PORT = 8765
VENDOR_DIR = Path(__file__).resolve().parent / "vendor"

OVERLOAD_PCT = float(CFG["safety"]["overload_pct"])
OVERLOAD_SECONDS = float(CFG["safety"]["overload_seconds"])
OVERLOAD_STATUS_MIN_LOAD_PCT = float(CFG["safety"].get("overload_status_min_load_pct", 50.0))
SAFETY_INTERVAL = float(CFG["safety"]["interval"])

COLLISION = CFG["safety"].get("collision", {})
COLLISION_ENABLED = bool(COLLISION.get("enabled", True))
COLLISION_LOAD_PCT = float(COLLISION.get("load_pct", 35.0))
COLLISION_LOAD_DELTA_PCT = float(COLLISION.get("load_delta_pct", 20.0))
COLLISION_SAMPLES = max(1, int(COLLISION.get("samples", 3)))
COLLISION_INTERVAL = float(COLLISION.get("interval", 0.05))
COLLISION_ACTIVE_SECONDS = float(COLLISION.get("active_seconds", 0.3))
COLLISION_BACKOFF_DEG = float(COLLISION.get("backoff_deg", 2.0))
COLLISION_GRIPPER = bool(COLLISION.get("gripper", False))

# Manual release: move to Home first, then drop torque. Safety releases and
# /api/stop stay immediate.
RELEASE_TOLERANCE_DEG = 4.0
RELEASE_MOVE_SECONDS = 1.5
RELEASE_TIMEOUT_SECONDS = 8.0

BODY = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
JOINTS = BODY + ["gripper"]
# The gripper holds objects, so sustained load is normal: never auto-release it.
OVERLOAD_EXEMPT = {"gripper"}
JOINT_IDS = {
    "shoulder_pan": 1,
    "shoulder_lift": 2,
    "elbow_flex": 3,
    "wrist_flex": 4,
    "wrist_roll": 5,
    "gripper": 6,
}

# Presets come from config/arm.json.

robot = None
robot_lock = threading.Lock()
torque_on = False
move_state = {"running": False, "stop": False, "targets": {}}
move_thread = None

replays_lock = threading.Lock()
REPLAYS = load_replays()
replay_state = {
    "running": False,
    "stop": False,
    "name": None,
    "step_index": 0,
    "step_count": 0,
    "step_label": "",
    "loop": False,
    "speed": 1.0,
    "error": None,
}
last_random_replay = None

safety = {"released": {}, "events": []}
overload_since = {}

# Contact guard: a joint that stalls against an obstacle while pushing is
# frozen at the contact point and can only move away until cleared.
collision_state = {"blocked": {}, "events": []}
collision_streak = {}  # joint -> {"count": int, "load_pct": float}
load_baseline = {}  # joint -> free-motion load % (EWMA), contact adds on top
last_cmd = {}  # joint -> monotonic timestamp of the last position command

PAD = {"connected": False, "name": None, "error": None, "state": None, "updated": 0.0}
PAD_LOCK = threading.Lock()


def find_gamepad():
    """Open the first Xbox/gamepad event device, or return (None, reason)."""
    try:
        import evdev
    except ImportError:
        return None, "evdev is not installed"
    best = None
    for path in evdev.list_devices():
        try:
            dev = evdev.InputDevice(path)
        except OSError:
            continue
        caps = set(dev.capabilities(absinfo=False).get(evdev.ecodes.EV_ABS, []))
        if {evdev.ecodes.ABS_X, evdev.ecodes.ABS_Y, evdev.ecodes.ABS_RX} <= caps:
            if dev.info.vendor == 0x045E:
                if best is not None:
                    best.close()
                return dev, None
            if best is None:
                best = dev
            else:
                dev.close()
        else:
            dev.close()
    if best is None:
        return None, "no gamepad found"
    return best, None


def pad_loop():
    """Read the controller independently of the teleop script."""
    dev = None
    pad = None
    while True:
        if dev is None:
            dev, err = find_gamepad()
            if dev is None:
                with PAD_LOCK:
                    PAD.update({"connected": False, "name": None, "error": err,
                                "state": None, "updated": time.monotonic()})
                time.sleep(2.0)
                continue
            try:
                pad = Pad(dev)
            except Exception as exc:  # noqa: BLE001
                try:
                    dev.close()
                except OSError:
                    pass
                dev = None
                with PAD_LOCK:
                    PAD.update({"connected": False, "name": None,
                                "error": f"{type(exc).__name__}: {exc}",
                                "state": None, "updated": time.monotonic()})
                time.sleep(1.0)
                continue
        try:
            st = pad.poll(0.05)
        except OSError:
            try:
                dev.close()
            except OSError:
                pass
            dev = pad = None
            time.sleep(0.5)
            continue
        snap = {
            "sticks": {k: round(v, 4) for k, v in st.sticks.items()},
            "trigger": round(st.trigger, 4),
            "trigger_left": round(st.trigger_left, 4),
            "hat_x": st.hat_x,
            "hat_y": st.hat_y,
            "deadman": st.deadman,
            "buttons": dict(st.buttons),
        }
        with PAD_LOCK:
            PAD.update({"connected": True, "name": dev.name, "error": None,
                        "state": snap, "updated": time.monotonic()})


def get_pad_state():
    with PAD_LOCK:
        d = dict(PAD)
        state = dict(d["state"] or {})
        updated = d["updated"]
    age = round(time.monotonic() - updated, 2) if updated else None
    return {
        "connected": d["connected"],
        "name": d["name"],
        "error": d["error"],
        "age": age,
        **state,
    }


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


def normalized_from_raw(joint, raw, cal):
    c = cal[joint]
    if joint == "gripper":
        span = c.range_max - c.range_min
        return (raw - c.range_min) / span * 100.0 if span else 0.0
    mid = (c.range_min + c.range_max) / 2.0
    return (raw - mid) * 360.0 / ENCODER_MAX


def load_calibration(_arm_id=None):
    path = Path(CFG["calibration_file"])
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


def hold_pose(r):
    """Set every goal to the present position, then enable torque.

    A servo keeps its last Goal_Position while torque is off. Re-enabling at a
    stale goal makes the arm jump, so re-energizing always holds where it is.
    """
    if r is None:
        return
    available = list(getattr(r, "available", JOINTS))
    if not available:
        return
    with robot_lock:
        try:
            pos = r.bus.sync_read("present_position", available, normalize=False)
            goals = {j: int(pos[j]) for j in available if pos.get(j) is not None}
            if goals:
                r.bus.sync_write("goal_position", goals, normalize=False)
        except Exception as e:  # noqa: BLE001
            print(f"[hold] could not stage present pose: {e}", flush=True)
        enable_all(r)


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
                robot = SO101Follower(
                    SO101FollowerConfig(port=DEV, id=ARM_ID, calibration_dir=CALIBRATION_DIR)
                )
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
        "replay": get_replay_status(),
        "pad": get_pad_state(),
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
        "contact": {
            "enabled": COLLISION_ENABLED,
            "load_pct": COLLISION_LOAD_PCT,
            "load_delta_pct": COLLISION_LOAD_DELTA_PCT,
            "blocked": sorted(collision_state["blocked"]),
            "baselines": {j: round(v, 1) for j, v in load_baseline.items()},
            "events": collision_state["events"][-5:],
        },
        "signs": SIGNS_CFG,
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
            stamp = time.monotonic()
            for joint in targets:
                last_cmd[joint] = stamp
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
    targets = {j: collision_clamp(j, clamp(j, v, limits)) for j, v in targets.items()}
    move_thread = threading.Thread(target=_move, args=(targets, float(duration)), daemon=True)
    move_thread.start()
    return True


def get_replays():
    with replays_lock:
        return json.loads(json.dumps(REPLAYS))


def get_replay_status():
    return {
        "running": bool(replay_state["running"]),
        "name": replay_state["name"],
        "step_index": int(replay_state["step_index"]),
        "step_count": int(replay_state["step_count"]),
        "step_label": replay_state["step_label"] or "",
        "loop": bool(replay_state["loop"]),
        "speed": float(replay_state["speed"]),
        "error": replay_state["error"],
    }


def normalize_replay(raw):
    if not isinstance(raw, dict):
        raise ValueError("replay must be an object")
    name = str(raw.get("name") or "").strip()
    if not name:
        raise ValueError("replay name is required")
    description = str(raw.get("description") or "").strip()
    raw_steps = raw.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        raise ValueError("replay must have at least one step")
    steps = []
    for idx, step in enumerate(raw_steps):
        if not isinstance(step, dict):
            raise ValueError(f"step {idx + 1} must be an object")
        label = str(step.get("label") or f"Step {idx + 1}").strip()
        try:
            duration = float(step.get("duration", 1.0))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"step {idx + 1} has invalid duration") from exc
        try:
            pause = float(step.get("pause", 0.0))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"step {idx + 1} has invalid pause") from exc
        if not math.isfinite(duration) or not math.isfinite(pause):
            raise ValueError(f"step {idx + 1} has non-finite timing")
        duration = max(0.05, min(60.0, round(duration, 3)))
        pause = max(0.0, min(60.0, round(pause, 3)))
        raw_targets = step.get("targets") or {}
        if not isinstance(raw_targets, dict):
            raise ValueError(f"step {idx + 1} targets must be an object")
        targets = {}
        for j, val in raw_targets.items():
            if j not in JOINTS or val is None or val == "":
                continue
            try:
                fval = float(val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"step {idx + 1} joint {j} is not a number") from exc
            if not math.isfinite(fval):
                raise ValueError(f"step {idx + 1} joint {j} is not finite")
            targets[j] = round(fval, 2)
        if not targets and pause <= 0.0:
            raise ValueError(f"step {idx + 1} must set at least one joint target or a pause")
        steps.append({
            "label": label,
            "duration": duration,
            "pause": pause,
            "targets": targets,
        })
    return {"name": name, "description": description, "steps": steps}


def save_replay(raw, original_name=None):
    replay = normalize_replay(raw)
    with replays_lock:
        target_name = (original_name or replay["name"]).strip()
        replaced = False
        for i, existing in enumerate(REPLAYS):
            if existing.get("name") == target_name:
                REPLAYS[i] = replay
                replaced = True
                break
        if not replaced:
            for i, existing in enumerate(REPLAYS):
                if existing.get("name") == replay["name"]:
                    REPLAYS[i] = replay
                    replaced = True
                    break
        if not replaced:
            REPLAYS.append(replay)
        save_replays(REPLAYS)
    return replay


def delete_replay(name):
    target = str(name or "").strip()
    if not target:
        return False
    with replays_lock:
        before = len(REPLAYS)
        REPLAYS[:] = [r for r in REPLAYS if r.get("name") != target]
        removed = len(REPLAYS) < before
        if removed:
            save_replays(REPLAYS)
        return removed


def stop_motion(wait_seconds=0.0):
    move_state["stop"] = True
    replay_state["stop"] = True
    if wait_seconds > 0:
        deadline = time.monotonic() + wait_seconds
        while (move_state["running"] or replay_state["running"]) and time.monotonic() < deadline:
            time.sleep(0.02)


def _run_replay(replay, loop=False, speed=1.0):
    global torque_on
    steps = replay["steps"]
    move_state.update({"running": True, "stop": False, "targets": {}})
    replay_state.update({
        "running": True,
        "stop": False,
        "name": replay["name"],
        "step_index": 0,
        "step_count": len(steps),
        "step_label": "",
        "loop": bool(loop),
        "speed": float(speed),
        "error": None,
    })
    try:
        with robot_lock:
            enable_all(robot)
            torque_on = True
            obs = robot.get_observation()
        current = {}
        for j in JOINTS:
            v = obs.get(f"{j}.pos")
            if v is not None:
                current[j] = float(v)

        while True:
            for idx, step in enumerate(steps):
                if move_state["stop"] or replay_state["stop"]:
                    break
                limits = get_limits()
                if limits is None:
                    raise RuntimeError("no calibration loaded")
                replay_state["step_index"] = idx + 1
                replay_state["step_label"] = step.get("label") or f"Step {idx + 1}"

                step_targets = {
                    j: collision_clamp(j, clamp(j, v, limits))
                    for j, v in (step.get("targets") or {}).items()
                    if j in limits and j not in safety["released"]
                }
                move_state["targets"] = step_targets

                if step_targets:
                    start = {}
                    missing = [j for j in step_targets if j not in current]
                    if missing:
                        with robot_lock:
                            obs = robot.get_observation()
                        for j in missing:
                            if obs.get(f"{j}.pos") is not None:
                                current[j] = float(obs[f"{j}.pos"])
                    for j in step_targets:
                        start[j] = current.get(j, step_targets[j])

                    eff_duration = max(0.05, float(step.get("duration", 1.0)) / speed)
                    n_ticks = max(1, int(round(eff_duration * 50)))
                    for i in range(1, n_ticks + 1):
                        if move_state["stop"] or replay_state["stop"]:
                            break
                        a = i / n_ticks
                        # Cosine ease-in-out gives smooth, lifelike DUM-E motion.
                        eased = 0.5 - 0.5 * math.cos(math.pi * a)
                        action = {}
                        for j, tgt in step_targets.items():
                            if j in safety["released"]:
                                continue
                            val = collision_clamp(j, start[j] + (tgt - start[j]) * eased)
                            action[f"{j}.pos"] = val
                            current[j] = val
                        if action:
                            stamp = time.monotonic()
                            for j in step_targets:
                                if j not in safety["released"]:
                                    last_cmd[j] = stamp
                            with robot_lock:
                                robot.send_action(action)
                        time.sleep(1.0 / 50.0)

                pause = max(0.0, float(step.get("pause", 0.0)) / speed)
                if pause > 0 and not (move_state["stop"] or replay_state["stop"]):
                    pause_end = time.monotonic() + pause
                    while time.monotonic() < pause_end:
                        if move_state["stop"] or replay_state["stop"]:
                            break
                        time.sleep(min(0.02, max(0.0, pause_end - time.monotonic())))

            if not loop or move_state["stop"] or replay_state["stop"]:
                break
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
        replay_state["error"] = err
        move_state["error"] = err
    finally:
        replay_state.update({
            "running": False,
            "stop": False,
            "step_index": 0,
            "step_label": "",
        })
        move_state.update({"running": False, "targets": {}})


def start_replay(replay, loop=False, speed=1.0):
    global move_thread
    if get_limits() is None:
        return False, "arm offline or no calibration"
    if move_state["running"] or replay_state["running"]:
        stop_motion(wait_seconds=1.0)
    if move_state["running"] or replay_state["running"]:
        return False, "another motion is still stopping"
    speed = max(0.25, min(3.0, float(speed or 1.0)))
    move_thread = threading.Thread(
        target=_run_replay,
        args=(replay, bool(loop), speed),
        daemon=True,
        name="replay",
    )
    move_thread.start()
    return True, None


def start_random_replay(loop=False, speed=1.0):
    global last_random_replay
    items = get_replays()
    if not items:
        return None, "no replays available"
    candidates = [r for r in items if r["name"] != last_random_replay] or items
    chosen = random.choice(candidates)
    last_random_replay = chosen["name"]
    ok, err = start_replay(chosen, loop=loop, speed=speed)
    if not ok:
        return None, err
    return chosen, None


def _available(r):
    return getattr(r, "available", JOINTS)


def clear_safety():
    safety["released"].clear()
    safety["events"].clear()
    overload_since.clear()
    clear_collision()


def clear_collision():
    collision_state["blocked"].clear()
    collision_state["events"].clear()
    collision_streak.clear()
    load_baseline.clear()


def pose_reached(pose, tolerance=RELEASE_TOLERANCE_DEG):
    r = robot
    if r is None:
        return False
    try:
        with robot_lock:
            obs = r.get_observation()
    except Exception:  # noqa: BLE001
        return False
    for joint, want in pose.items():
        cur = obs.get(f"{joint}.pos")
        if cur is None or abs(float(cur) - float(want)) > tolerance:
            return False
    return True


def release_arm():
    """Manual release: move to Home first, then disable torque."""
    global torque_on
    limits = get_limits()
    home = PRESETS.get("Home")
    if robot is not None and home and limits:
        targets = {
            j: collision_clamp(j, clamp(j, v, limits))
            for j, v in home.items()
            if j in limits
        }
        if targets and not pose_reached(targets):
            if move_state["running"] or replay_state["running"]:
                stop_motion(wait_seconds=2.0)
            if start_move(targets, RELEASE_MOVE_SECONDS):
                deadline = time.monotonic() + RELEASE_TIMEOUT_SECONDS
                while move_state["running"] and time.monotonic() < deadline:
                    time.sleep(0.05)
    if robot is not None:
        with robot_lock:
            disable_all(robot)
            torque_on = False


def collision_clamp(joint, value):
    """Block travel further into a contacted direction; reverse is always free."""
    block = collision_state["blocked"].get(joint)
    if block is None:
        return value
    limit = block["limit_deg"]
    if block["direction"] > 0:
        return min(float(value), limit)
    return max(float(value), limit)


def _block_joint(r, joint, present_raw, direction, load_pct, error_deg):
    """Retreat off the contact and forbid the contacted direction."""
    cal = getattr(r.bus, "calibration", None) or {}
    margin_raw = round(COLLISION_BACKOFF_DEG * ENCODER_MAX / 360.0)
    goal_raw = int(present_raw) - direction * margin_raw
    try:
        with robot_lock:
            r.bus.write("goal_position", joint, goal_raw, normalize=False)
    except Exception as e:  # noqa: BLE001
        print(f"[contact] failed to hold {joint}: {e}", flush=True)
    limit_deg = normalized_from_raw(joint, goal_raw, cal) if cal else 0.0
    event = {
        "joint": joint,
        "direction": "increase" if direction > 0 else "decrease",
        "load_pct": round(load_pct, 1),
        "baseline_pct": round(load_baseline.get(joint, 0.0), 1),
        "error_deg": round(error_deg, 1),
        "backoff_deg": COLLISION_BACKOFF_DEG,
        "at": time.strftime("%H:%M:%S"),
    }
    collision_state["blocked"][joint] = {
        **event,
        "direction": direction,
        "limit_deg": limit_deg,
    }
    collision_state["events"].append(event)
    collision_state["events"] = collision_state["events"][-20:]
    collision_streak.pop(joint, None)
    load_baseline.pop(joint, None)
    move_state["stop"] = True  # a blocked joint invalidates the rest of the path
    replay_state["stop"] = True
    print(f"[contact] {joint}: {event}", flush=True)


def load_contact(load_pct, baseline):
    """Load-only contact test: absolute floor plus learned free-motion baseline."""
    if baseline is None:
        return False
    return load_pct >= COLLISION_LOAD_PCT and load_pct >= baseline + COLLISION_LOAD_DELTA_PCT


def collision_check():
    """One load sample across the joints currently being commanded."""
    r = robot
    now = time.monotonic()
    if r is None or not getattr(r, "is_connected", False):
        return
    active = [
        j
        for j in _available(r)
        if j not in safety["released"]
        if j not in collision_state["blocked"]
        if COLLISION_GRIPPER or j != "gripper"
        if now - last_cmd.get(j, 0.0) <= COLLISION_ACTIVE_SECONDS
    ]
    for j in list(collision_streak):
        if j not in active:
            collision_streak.pop(j, None)
    if not active:
        return
    with robot_lock:
        pos = r.bus.sync_read("present_position", active, normalize=False)
        goal = r.bus.sync_read("goal_position", active, normalize=False)
        loads = r.bus.sync_read("present_load", active, normalize=False)
    for joint in active:
        if pos.get(joint) is None or goal.get(joint) is None:
            continue
        delta = int(goal[joint]) - int(pos[joint])
        error_deg = abs(delta) * 360.0 / ENCODER_MAX
        load_pct = abs(int(loads.get(joint) or 0)) / 10.0
        base = load_baseline.get(joint)
        if base is None:
            # First sample only seeds the free-motion baseline; never judge it.
            load_baseline[joint] = load_pct
            collision_streak.pop(joint, None)
            continue
        pushing = load_contact(load_pct, base)
        if not pushing:
            collision_streak.pop(joint, None)
            # Learn free-motion gravity/friction load; contact never trains it.
            load_baseline[joint] = (
                load_pct if base is None else 0.8 * base + 0.2 * load_pct
            )
            continue
        prev = collision_streak.get(joint)
        count = 1 if prev is None else prev["count"] + 1
        collision_streak[joint] = {"count": count, "load_pct": load_pct}
        if count >= COLLISION_SAMPLES:
            _block_joint(r, joint, pos[joint], 1 if delta > 0 else -1, load_pct, error_deg)


def collision_loop():
    """Detect contact from servo load while a joint is being commanded.

    Each joint learns the load it carries while moving freely. Contact is a load
    above the absolute `load_pct` floor *and* `load_delta_pct` above that learned
    baseline for `samples` consecutive reads. On contact the joint's goal is set
    to its present position (torque stays on, so the arm does not drop) and
    travel further into the contacted direction is refused until cleared. The
    direction comes from the commanded error, the trigger is load only.
    """
    while True:
        try:
            if COLLISION_ENABLED:
                collision_check()
        except Exception as e:  # noqa: BLE001
            print(f"[contact] monitor error: {type(e).__name__}: {e}", flush=True)
        time.sleep(COLLISION_INTERVAL)


def overloaded(load, status, torque):
    """Load/alarm test; the servo's overload flag alone is not enough."""
    return bool(torque) and bool(
        load >= OVERLOAD_PCT * 10
        or (status & (0x04 | 0x08))  # temperature / current
        or (
            (status & 0x20)  # servo overload flag
            and load >= OVERLOAD_STATUS_MIN_LOAD_PCT * 10
        )
    )


def safety_loop():
    """Release a single joint if it stays overloaded for OVERLOAD_SECONDS."""
    global torque_on
    while True:
        try:
            r = robot
            if r is not None and getattr(r, "is_connected", False):
                available = [
                    j for j in _available(r)
                    if j not in safety["released"] and j not in OVERLOAD_EXEMPT
                ]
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
                        overloaded_now = overloaded(load, status, torque)
                        if not overloaded_now:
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
  a.pill { text-decoration: none; }
  a.pill:hover { border-color: #3f3f46; color: var(--foreground); }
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
  .tabs { display: flex; gap: 4px; margin-bottom: 16px; border-bottom: 1px solid var(--border); }
  .tabs button {
    height: 34px; padding: 0 14px; border: none; border-bottom: 2px solid transparent;
    border-radius: 0; background: transparent; color: var(--muted-foreground);
    font-size: 13px; cursor: pointer;
  }
  .tabs button.active { color: var(--foreground); border-bottom-color: var(--foreground); }
  #arm3d { width: 100%; height: 560px; display: block; border-radius: 8px; touch-action: none; background: #0e0e11; }
  .tab-3d-toolbar { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; margin-bottom: 12px; }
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
  .replay-layout { display: grid; grid-template-columns: minmax(280px, 0.95fr) minmax(360px, 1.25fr); gap: 16px; align-items: start; }
  @media (max-width: 960px) { .replay-layout { grid-template-columns: 1fr; } }
  .replay-list { display: flex; flex-direction: column; gap: 10px; }
  .replay-item {
    border: 1px solid var(--border); border-radius: var(--radius); padding: 12px 14px;
    background: #0b0b0e; transition: border-color .15s, background .15s;
  }
  .replay-item.active { border-color: rgba(52,211,153,.55); background: rgba(52,211,153,.05); }
  .replay-item.editing { border-color: rgba(161,161,170,.65); }
  .replay-item-head { display: flex; align-items: center; gap: 8px; margin-bottom: 4px; flex-wrap: wrap; }
  .replay-item-name { font-weight: 600; font-size: 13.5px; }
  .replay-item-desc { color: var(--muted-foreground); font-size: 12px; margin-bottom: 10px; }
  .replay-item-actions { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
  .replay-item-actions button { height: 28px; padding: 0 10px; font-size: 12px; }
  .field-row { display: grid; grid-template-columns: 1fr; gap: 8px; margin-bottom: 12px; }
  .field-row input[type=text] {
    width: 100%; background: var(--background); border: 1px solid var(--border); color: var(--foreground);
    border-radius: var(--radius); height: 34px; padding: 0 10px; font-size: 13px;
  }
  .step-list { display: flex; flex-direction: column; gap: 10px; margin-top: 12px; }
  .step-card {
    border: 1px solid var(--border); border-radius: var(--radius); padding: 10px 12px; background: #0b0b0e;
  }
  .step-head { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-bottom: 8px; }
  .step-num { font-size: 11.5px; color: var(--muted-foreground); font-variant-numeric: tabular-nums; min-width: 24px; }
  .step-head input[type=text] {
    flex: 1; min-width: 120px; background: var(--background); border: 1px solid var(--border);
    color: var(--foreground); border-radius: var(--radius); height: 30px; padding: 0 8px; font-size: 12.5px;
  }
  .step-head input[type=number] { width: 66px; height: 30px; font-size: 12px; padding: 0 6px; }
  .step-head .mini { height: 28px; padding: 0 8px; font-size: 12px; }
  .step-joints { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 6px; }
  @media (max-width: 640px) { .step-joints { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
  .step-joint { display: flex; flex-direction: column; gap: 2px; }
  .step-joint label { font-size: 10.5px; color: var(--muted-foreground); }
  .step-joint input[type=number] { width: 100%; height: 28px; font-size: 12px; padding: 0 6px; }
  .ok-msg { color: #34d399; font-size: 12.5px; margin-top: 8px; }
</style>
</head>
<body>
  <header>
    <h1>SO-101 <span>Follower Console</span></h1>
    <div id="status" class="pill off"><span class="dot"></span><span id="status-text">connecting</span></div>
    <div id="torque-pill" class="pill off"><span class="dot"></span><span>torque</span></div>
    <a id="pad-pill" class="pill off" href="/controller" target="_blank" rel="noopener" title="Controller"><span class="dot"></span><span id="pad-text">no pad</span></a>
    <span class="spacer"></span>
    <button onclick="window.open('/controller','_blank','noopener')">Controller</button>
    <button id="reconnect">Reconnect</button>
    <button id="hold">Hold</button>
    <button id="release" class="danger">Release</button>
  </header>

  <div class="tabs">
    <button class="tab active" data-tab="control">Control</button>
    <button class="tab" data-tab="replays">Replays</button>
    <button class="tab" data-tab="3d">3D</button>
    <button class="tab" data-tab="vision">Vision</button>
  </div>

  <section id="tab-control">
  <div id="partial-banner" class="banner" style="display:none; border-color:rgba(248,113,113,.35); background:rgba(248,113,113,.06); color:var(--destructive)"></div>
  <div id="safety-banner" class="banner" style="display:none; border-color:rgba(248,113,113,.5); background:rgba(248,113,113,.08); color:var(--destructive)"></div>
  <div id="contact-banner" class="banner" style="display:none; border-color:rgba(245,158,11,.5); background:rgba(245,158,11,.08); color:#fbbf24"></div>

  <div class="banner">The arm holds its pose while torque is on. Before moving, ensure the workspace is clear and the arm can travel without obstruction. <b>Release</b> moves to <b>Home</b>, then makes all joints limp. Sliders set <b>targets</b>; the large joint value is the <b>live</b> position. When contact detection is enabled, a servo whose load spikes above its free-motion level stops at contact and refuses to push further in that direction.</div>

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
      <button id="clear-contact">Clear contact</button>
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
  </section>

  <section id="tab-replays" hidden>
    <div class="banner">Play expressive DUM-E sequences over time or build your own multi-step timelines. Leave a joint blank in a step to keep its previous position. <b>Stop</b> halts playback immediately; <b>Release</b> moves to <b>Home</b> first.</div>

    <div class="toolbar" style="margin-bottom:16px">
      <span class="lbl">Speed</span>
      <select id="replay-speed" style="width:82px">
        <option value="0.5">0.5×</option>
        <option value="0.75">0.75×</option>
        <option value="1" selected>1.0×</option>
        <option value="1.25">1.25×</option>
        <option value="1.5">1.5×</option>
        <option value="2">2.0×</option>
      </select>
      <label class="live-toggle"><input type="checkbox" id="replay-loop"> Loop</label>
      <button id="replay-random" class="primary">Random DUM-E</button>
      <button id="replay-stop" class="danger">Stop replay</button>
      <span class="pill" id="replay-status-pill" style="margin-left:auto"><span class="dot"></span><span id="replay-status">idle</span></span>
    </div>

    <div class="replay-layout">
      <div class="card">
        <div class="section-head">
          <h2>Replay library</h2>
          <span class="muted">DUM-E &amp; custom actions</span>
          <span class="spacer"></span>
          <button id="replay-new" style="height:28px; padding:0 10px; font-size:12px">+ New</button>
        </div>
        <div class="replay-list" id="replay-list"></div>
      </div>

      <div class="card">
        <div class="section-head">
          <h2 id="editor-title">Custom replay editor</h2>
          <span class="spacer"></span>
          <button id="editor-test" style="height:30px; padding:0 11px; font-size:12.5px">Test draft</button>
          <button id="editor-save" class="primary" style="height:30px; padding:0 12px; font-size:12.5px">Save replay</button>
        </div>
        <div class="field-row">
          <input id="editor-name" type="text" placeholder="Replay name (e.g. DUM-E: Hello World)">
          <input id="editor-desc" type="text" placeholder="Short description (optional)">
        </div>
        <div class="toolbar">
          <button id="step-add-live">+ Capture live pose</button>
          <button id="step-add-targets">+ From targets</button>
          <button id="step-add-blank">+ Blank step</button>
        </div>
        <div class="step-list" id="replay-steps"></div>
        <div id="replay-msg" class="ok-msg"></div>
        <div id="replay-err" class="err"></div>
      </div>
    </div>
  </section>

  <section id="tab-3d" hidden>
    <div class="card">
      <div class="section-head"><h2>3D arm</h2><span class="muted">drag the cyan target to pose; three.js from CDN</span></div>
      <div class="tab-3d-toolbar">
        <label class="live-toggle"><input type="checkbox" id="live3d"> Live follow</label>
        <button id="apply3d" class="primary">Apply to arm</button>
        <button id="sync3d">Sync to arm</button>
        <span class="lbl" id="ik-status" style="margin-left:auto">drag the target</span>
      </div>
      <div class="chart-wrap"><canvas id="arm3d" width="1000" height="560"></canvas></div>
      <div id="arm3d-error" class="err"></div>
    </div>
  </section>

  <section id="tab-vision" hidden>
    <style>
      .vision-grid { display: grid; grid-template-columns: minmax(0, 1.5fr) minmax(320px, 1fr); gap: 16px; }
      @media (max-width: 1100px) { .vision-grid { grid-template-columns: 1fr; } }
      .vision-badges { display: flex; gap: 6px; flex-wrap: wrap; margin-left: auto; }
      .vision-frame-wrap { background: var(--background); border: 1px solid var(--border); border-radius: var(--radius); overflow: hidden; }
      #vision-frame { display: block; width: 100%; height: auto; cursor: crosshair; }
      .vision-caption { margin-top: 8px; font-size: 12px; color: var(--muted-foreground); }
      .vision-textarea { width: 100%; box-sizing: border-box; background: var(--background); color: var(--foreground); border: 1px solid var(--border); border-radius: var(--radius); padding: 10px 12px; font-family: inherit; font-size: 14px; line-height: 1.45; resize: vertical; }
      .vision-textarea:focus { outline: 2px solid var(--ring); outline-offset: 1px; }
      .vision-chips { display: flex; gap: 6px; flex-wrap: wrap; margin: 10px 0 12px; }
      .vchip { background: var(--background); color: var(--muted); border: 1px solid var(--border); border-radius: 999px; padding: 4px 10px; font-size: 12px; cursor: pointer; }
      .vchip:hover { color: var(--foreground); border-color: var(--ring); }
      .vision-status { margin-top: 12px; padding: 8px 12px; border-radius: var(--radius); border: 1px solid var(--border); background: var(--background); font-size: 13px; color: var(--muted); }
      .vision-status.work { color: #fbbf24; border-color: rgba(245,158,11,.35); background: rgba(245,158,11,.06); }
      .vision-status.ok { color: #34d399; border-color: rgba(52,211,153,.35); background: rgba(52,211,153,.06); }
      .vision-status.err { color: var(--destructive); border-color: rgba(248,113,113,.35); background: rgba(248,113,113,.06); }
      #vision-plan-card { grid-column: 1 / -1; }
      .vp-summary { font-size: 15px; font-weight: 500; margin-bottom: 12px; }
      .vp-steps { display: flex; flex-direction: column; gap: 8px; }
      .vstep { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; padding: 10px 12px; border: 1px solid var(--border); border-radius: var(--radius); background: var(--background); }
      .vstep-idx { width: 24px; height: 24px; border-radius: 999px; background: var(--border); color: var(--foreground); display: inline-flex; align-items: center; justify-content: center; font-size: 12px; font-weight: 600; flex-shrink: 0; }
      .vstep-tool { font-weight: 600; font-size: 13.5px; }
      .vstep-label { color: var(--muted); font-size: 13px; }
      .vstep-coords { margin-left: auto; font-size: 12px; color: var(--muted-foreground); }
      .vstep-clarify { border-color: rgba(245,158,11,.4); background: rgba(245,158,11,.06); color: #fbbf24; }
      .vp-section-title { margin: 16px 0 8px; font-size: 12px; text-transform: uppercase; letter-spacing: .04em; color: var(--muted-foreground); }
      .vp-targets { display: flex; gap: 8px; flex-wrap: wrap; }
      .vp-history { margin: 0; padding-left: 20px; display: flex; flex-direction: column; gap: 4px; font-size: 12.5px; color: var(--muted); }
      .hist-warn { color: #fbbf24; }
      .hist-ok { color: var(--muted); }
      .vp-raw-details { margin-top: 16px; border-top: 1px solid var(--border); padding-top: 10px; }
      .vp-raw-details summary { cursor: pointer; font-size: 12.5px; color: var(--muted-foreground); user-select: none; }
      .vp-raw-pre { margin: 10px 0 0; padding: 12px; background: var(--background); border: 1px solid var(--border); border-radius: var(--radius); font-size: 12px; white-space: pre-wrap; word-break: break-word; overflow: visible; }
    </style>
    <div class="vision-grid">
      <div class="card">
        <div class="section-head">
          <h2>Camera</h2>
          <div class="vision-badges">
            <span class="badge warn" id="vb-camera">camera: checking</span>
            <span class="badge warn" id="vb-calib">uncalibrated</span>
            <span class="badge bad" id="vb-vlm">vlm: checking</span>
          </div>
        </div>
        <div class="toolbar" style="margin-bottom:12px">
          <button id="vision-refresh">Refresh frame</button>
          <button id="vision-calibrate">Calibrate ArUco</button>
          <label class="live-toggle"><input type="checkbox" id="vision-grid" checked> Metric grid</label>
          <label class="live-toggle"><input type="checkbox" id="vision-overlay" checked> Plan overlay</label>
        </div>
        <div class="vision-frame-wrap">
          <img id="vision-frame" alt="Overhead workspace">
        </div>
        <div id="vision-click-mm" class="vision-caption mono">Click image to read table (X, Y) mm</div>
      </div>

      <div class="card">
        <div class="section-head">
          <h2>Command</h2>
          <span class="muted">Ctrl/Cmd+Enter to plan</span>
        </div>
        <textarea id="vision-prompt" class="vision-textarea" rows="3" placeholder="e.g. Pick up the blue box and put it on the right side"></textarea>
        <div class="vision-chips">
          <button type="button" class="vchip">Pick up the blue box and put it on the right side</button>
          <button type="button" class="vchip">Hover over the blue box</button>
          <button type="button" class="vchip">Wave hello</button>
          <button type="button" class="vchip">Go home</button>
        </div>
        <div class="toolbar" style="margin-bottom:8px">
          <button id="vision-plan" class="primary" style="flex:1">Plan (VLM)</button>
        </div>
        <div id="vision-clarify-wrap" hidden style="margin-bottom:8px">
          <div class="vp-section-title">Clarification</div>
          <div id="vision-clarify-q" class="muted" style="margin-bottom:6px"></div>
          <div style="display:flex; gap:8px">
            <input type="text" id="vision-clarify-a" style="flex:1" placeholder="Your answer to the planner...">
            <button id="vision-clarify-send" class="primary">Respond</button>
          </div>
        </div>
        <div class="toolbar">
          <button id="vision-exec-dry" disabled>Dry-run</button>
          <button id="vision-exec-live" class="primary" disabled>Execute on arm</button>
          <label class="live-toggle"><input type="checkbox" id="vision-verify"> Verify loop</label>
          <button id="vision-stop" class="danger" style="margin-left:auto">Stop</button>
        </div>
        <div id="vision-status" class="vision-status">idle</div>
      </div>

      <div class="card" id="vision-plan-card">
        <div class="section-head">
          <h2>Plan</h2>
          <div class="vision-badges">
            <span class="badge" id="vp-valid">none</span>
            <span class="badge" id="vp-elapsed" hidden></span>
            <span class="badge" id="vp-source" hidden></span>
          </div>
        </div>
        <div id="vp-summary" class="vp-summary muted">No plan yet. Enter a command and click Plan (VLM).</div>
        <div id="vp-steps" class="vp-steps"></div>
        <div id="vp-targets-wrap" hidden>
          <div class="vp-section-title">Targets</div>
          <div id="vp-targets" class="vp-targets"></div>
        </div>
        <div id="vp-history-wrap" hidden>
          <div class="vp-section-title">Execution history</div>
          <ol id="vp-history" class="vp-history mono"></ol>
        </div>
        <details class="vp-raw-details" id="vp-raw-details" hidden>
          <summary>Raw JSON</summary>
          <pre id="vp-raw" class="vp-raw-pre mono"></pre>
        </details>
      </div>
    </div>
  </section>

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
let blockedJoints = [];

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
$("clear-contact").addEventListener("click", () => post("/api/contact/clear", {}));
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
    const pad = s.pad || {};
    const padFresh = !!pad.connected && (pad.age == null || pad.age < 1.0);
    const padPill = $("pad-pill");
    padPill.classList.toggle("on", padFresh);
    padPill.classList.toggle("off", !padFresh);
    padPill.title = pad.name ? `${pad.name}${padFresh ? "" : " (stale)"}` : (pad.error || "no controller");
    $("pad-text").textContent = padFresh
      ? ((pad.name || "").includes("Xbox") ? "Xbox controller" : (pad.name || "controller"))
      : (pad.connected ? "pad stale" : "no pad");
    const rp = s.replay || {};
    updateReplayStatus(rp);
    $("move-status").textContent = rp.running
      ? `replay: ${rp.name} (${rp.step_index}/${rp.step_count})`
      : (s.moving ? "moving…" : "idle");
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

    const contact = s.contact || {};
    blockedJoints = contact.blocked || [];
    const contactEvents = contact.events || [];
    const cb = $("contact-banner");
    if (contactEvents.length) {
      const ev = contactEvents[contactEvents.length - 1];
      cb.style.display = "block";
      cb.textContent = `Contact: ${ev.joint} load hit ${ev.load_pct}% (free-motion ${ev.baseline_pct}%) moving ${ev.direction} at ${ev.at} — held at contact, travel ${ev.direction} is blocked until Clear contact.`;
    } else {
      cb.style.display = "none";
    }
    blockedJoints.forEach(name => {
      if (live[name] != null) setTarget(name, Math.round(live[name] * 100) / 100);
    });

    window.arm = {
      live,
      joints: joints.map(j => ({ name: j.name, lo: j.lo, hi: j.hi, unit: j.unit })),
      partial: !!s.partial,
      signs: s.signs || {},
    };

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
    healthCard("Contacts", blockedJoints.length ? `${blockedJoints.length}` : "0", blockedJoints.length ? "warn" : "ok"),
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
        <td>${blockedJoints.includes(j.name) ? '<span class="badge warn">contact</span>' : releasedJoints.includes(j.name) ? '<span class="badge bad">released</span>' : statusBadge(d.status)}</td>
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

document.querySelectorAll(".tabs .tab").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tabs .tab").forEach(b => b.classList.toggle("active", b === btn));
    $("tab-control").hidden = btn.dataset.tab !== "control";
    $("tab-replays").hidden = btn.dataset.tab !== "replays";
    $("tab-3d").hidden = btn.dataset.tab !== "3d";
    $("tab-vision").hidden = btn.dataset.tab !== "vision";
    if (btn.dataset.tab === "vision") refreshVision();
  });
});

// ---- Replays (DUM-E & custom timelines) ----
const JOINT_META = [
  { key: "shoulder_pan", short: "pan" },
  { key: "shoulder_lift", short: "lift" },
  { key: "elbow_flex", short: "elbow" },
  { key: "wrist_flex", short: "wrist" },
  { key: "wrist_roll", short: "roll" },
  { key: "gripper", short: "grip %" },
];
let replayLibrary = [];
let activeReplayName = null;
let editingOriginalName = null;
let editorSteps = [];

function esc(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function replayTotalSeconds(rp) {
  return (rp.steps || []).reduce((acc, st) => acc + (+st.duration || 0) + (+st.pause || 0), 0);
}

function replaySpeedVal() { return Math.max(0.25, +$("replay-speed").value || 1.0); }
function replayLoopVal() { return !!$("replay-loop").checked; }

function setReplayFeedback(msg, isErr = false) {
  $("replay-msg").textContent = isErr ? "" : (msg || "");
  $("replay-err").textContent = isErr ? (msg || "") : "";
}

function updateReplayStatus(rp) {
  const running = !!(rp && rp.running);
  const nextActive = running ? rp.name : null;
  const pill = $("replay-status-pill");
  if (pill) {
    pill.classList.toggle("on", running);
    pill.classList.toggle("off", false);
  }
  const el = $("replay-status");
  if (el) {
    if (running) {
      const lbl = rp.step_label ? ` · ${rp.step_label}` : "";
      el.textContent = `${rp.name} (${rp.step_index}/${rp.step_count}${lbl})`;
    } else {
      el.textContent = "idle";
    }
  }
  if (rp && rp.error && $("replay-err").textContent !== rp.error) {
    $("replay-err").textContent = rp.error;
  }
  if (nextActive !== activeReplayName) {
    activeReplayName = nextActive;
    renderReplayList();
  }
}

function renderReplayList() {
  const box = $("replay-list");
  if (!box) return;
  if (!replayLibrary.length) {
    box.innerHTML = '<div class="range-note">No saved replays yet. Create one on the right.</div>';
    return;
  }
  box.innerHTML = "";
  replayLibrary.forEach(rp => {
    const item = document.createElement("div");
    item.className = "replay-item"
      + (rp.name === activeReplayName ? " active" : "")
      + (rp.name === editingOriginalName ? " editing" : "");
    const secs = replayTotalSeconds(rp).toFixed(1);
    const nSteps = (rp.steps || []).length;
    item.innerHTML = `
      <div class="replay-item-head">
        <span class="replay-item-name">${esc(rp.name)}</span>
        <span class="badge" style="margin-left:auto">${nSteps} step${nSteps === 1 ? "" : "s"} · ${secs}s</span>
      </div>
      ${rp.description ? `<div class="replay-item-desc">${esc(rp.description)}</div>` : ""}
      <div class="replay-item-actions">
        <button class="primary" data-act="play">Play</button>
        <button data-act="edit">Edit</button>
        <button class="danger" data-act="delete">Delete</button>
      </div>`;
    item.querySelector('[data-act="play"]').addEventListener("click", () => playNamedReplay(rp.name));
    item.querySelector('[data-act="edit"]').addEventListener("click", () => loadIntoEditor(rp));
    item.querySelector('[data-act="delete"]').addEventListener("click", () => removeReplay(rp.name));
    box.appendChild(item);
  });
}

function renderEditorSteps() {
  const box = $("replay-steps");
  if (!box) return;
  if (!editorSteps.length) {
    box.innerHTML = '<div class="range-note">No steps yet. Capture the arm\'s live pose or add a blank step above.</div>';
    return;
  }
  box.innerHTML = "";
  editorSteps.forEach((st, idx) => {
    const card = document.createElement("div");
    card.className = "step-card";
    const jointsHtml = JOINT_META.map(jm => {
      const val = st.targets && st.targets[jm.key] != null ? st.targets[jm.key] : "";
      return `<div class="step-joint">
        <label>${jm.short}</label>
        <input type="number" step="0.5" placeholder="—" data-joint="${jm.key}" value="${val}">
      </div>`;
    }).join("");
    card.innerHTML = `
      <div class="step-head">
        <span class="step-num">#${idx + 1}</span>
        <input type="text" data-field="label" value="${esc(st.label || "")}" placeholder="Step label">
        <span class="lbl" style="font-size:11.5px;color:var(--muted-foreground)">dur</span>
        <input type="number" step="0.05" min="0.05" data-field="duration" value="${st.duration != null ? st.duration : 1.0}" title="Move duration (s)">
        <span class="lbl" style="font-size:11.5px;color:var(--muted-foreground)">hold</span>
        <input type="number" step="0.05" min="0" data-field="pause" value="${st.pause != null ? st.pause : 0}" title="Pause after move (s)">
        <button class="mini" data-act="up" title="Move up">↑</button>
        <button class="mini" data-act="down" title="Move down">↓</button>
        <button class="mini" data-act="dup" title="Duplicate">Dup</button>
        <button class="mini danger" data-act="del" title="Remove">×</button>
      </div>
      <div class="step-joints">${jointsHtml}</div>`;
    card.querySelector('[data-field="label"]').addEventListener("input", (e) => { st.label = e.target.value; });
    card.querySelector('[data-field="duration"]').addEventListener("input", (e) => { st.duration = +e.target.value; });
    card.querySelector('[data-field="pause"]').addEventListener("input", (e) => { st.pause = +e.target.value; });
    card.querySelectorAll("[data-joint]").forEach(inp => {
      inp.addEventListener("input", (e) => {
        st.targets = st.targets || {};
        if (e.target.value === "") delete st.targets[inp.dataset.joint];
        else st.targets[inp.dataset.joint] = +e.target.value;
      });
    });
    card.querySelector('[data-act="up"]').addEventListener("click", () => {
      if (idx > 0) { [editorSteps[idx - 1], editorSteps[idx]] = [editorSteps[idx], editorSteps[idx - 1]]; renderEditorSteps(); }
    });
    card.querySelector('[data-act="down"]').addEventListener("click", () => {
      if (idx < editorSteps.length - 1) { [editorSteps[idx + 1], editorSteps[idx]] = [editorSteps[idx], editorSteps[idx + 1]]; renderEditorSteps(); }
    });
    card.querySelector('[data-act="dup"]').addEventListener("click", () => {
      editorSteps.splice(idx + 1, 0, JSON.parse(JSON.stringify(st)));
      renderEditorSteps();
    });
    card.querySelector('[data-act="del"]').addEventListener("click", () => {
      editorSteps.splice(idx, 1);
      renderEditorSteps();
    });
    box.appendChild(card);
  });
}

function loadIntoEditor(rp) {
  editingOriginalName = rp ? rp.name : null;
  $("editor-title").textContent = rp ? `Edit: ${rp.name}` : "New custom replay";
  $("editor-name").value = rp ? (rp.name || "") : "";
  $("editor-desc").value = rp ? (rp.description || "") : "";
  editorSteps = rp ? JSON.parse(JSON.stringify(rp.steps || [])) : [];
  setReplayFeedback("");
  renderEditorSteps();
  renderReplayList();
}

async function fetchReplays() {
  try {
    const r = await fetch("/api/replays");
    const d = await r.json();
    replayLibrary = d.replays || [];
    renderReplayList();
    if (!editingOriginalName && !editorSteps.length && replayLibrary.length) {
      loadIntoEditor(replayLibrary[0]);
    }
  } catch (e) { setReplayFeedback("Failed to load replays: " + e, true); }
}

async function postReplay(url, body) {
  try {
    const r = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) {
      setReplayFeedback(d.error || ("request failed (" + r.status + ")"), true);
      return null;
    }
    return d;
  } catch (e) {
    setReplayFeedback("request error: " + e, true);
    return null;
  }
}

async function playNamedReplay(name) {
  setReplayFeedback("");
  const d = await postReplay("/api/replays/play", {
    name,
    loop: replayLoopVal(),
    speed: replaySpeedVal(),
  });
  if (d) setReplayFeedback(`Playing "${name}"`);
}

async function removeReplay(name) {
  const d = await postReplay("/api/replays/delete", { name });
  if (!d) return;
  replayLibrary = d.replays || [];
  if (editingOriginalName === name) loadIntoEditor(null);
  else renderReplayList();
  setReplayFeedback(`Deleted "${name}"`);
}

$("replay-random").addEventListener("click", async () => {
  setReplayFeedback("");
  const d = await postReplay("/api/replays/random", {
    loop: replayLoopVal(),
    speed: replaySpeedVal(),
  });
  if (d && d.chosen_replay) setReplayFeedback(`Playing random: "${d.chosen_replay}"`);
});

$("replay-stop").addEventListener("click", async () => {
  const d = await postReplay("/api/replays/stop", {});
  if (d) setReplayFeedback("Stopped replay.");
});

$("replay-new").addEventListener("click", () => {
  loadIntoEditor(null);
  editorSteps = [{ label: "Step 1", duration: 1.0, pause: 0.1, targets: {} }];
  renderEditorSteps();
  $("editor-name").focus();
});

$("step-add-live").addEventListener("click", () => {
  const t = {};
  JOINT_META.forEach(jm => {
    if (live[jm.key] != null) t[jm.key] = Math.round(live[jm.key] * 10) / 10;
  });
  editorSteps.push({
    label: `Pose ${editorSteps.length + 1}`,
    duration: durationVal(),
    pause: 0.1,
    targets: t,
  });
  renderEditorSteps();
});

$("step-add-targets").addEventListener("click", () => {
  const t = {};
  JOINT_META.forEach(jm => {
    if (targets[jm.key] != null) t[jm.key] = Math.round(targets[jm.key] * 10) / 10;
  });
  editorSteps.push({
    label: `Target ${editorSteps.length + 1}`,
    duration: durationVal(),
    pause: 0.1,
    targets: t,
  });
  renderEditorSteps();
});

$("step-add-blank").addEventListener("click", () => {
  editorSteps.push({
    label: `Step ${editorSteps.length + 1}`,
    duration: 0.4,
    pause: 0.05,
    targets: {},
  });
  renderEditorSteps();
});

$("editor-test").addEventListener("click", async () => {
  setReplayFeedback("");
  const d = await postReplay("/api/replays/play", {
    name: $("editor-name").value.trim() || "Custom draft",
    description: $("editor-desc").value.trim(),
    steps: editorSteps,
    loop: replayLoopVal(),
    speed: replaySpeedVal(),
  });
  if (d) setReplayFeedback("Playing draft…");
});

$("editor-save").addEventListener("click", async () => {
  setReplayFeedback("");
  const name = $("editor-name").value.trim();
  const payload = {
    original_name: editingOriginalName,
    replay: {
      name,
      description: $("editor-desc").value.trim(),
      steps: editorSteps,
    },
  };
  const d = await postReplay("/api/replays/save", payload);
  if (!d) return;
  replayLibrary = d.replays || [];
  loadIntoEditor(d.replay);
  setReplayFeedback(`Saved "${d.replay.name}"`);
});

setInterval(pollState, 150);
setInterval(pollTelemetry, 1000);
pollState();
fetchReplays();

// ---- Vision & Plain-Language tab ----
let visionPollTimer = null;
function visionFrameUrl() {
  const g = $("vision-grid").checked ? 1 : 0;
  const o = $("vision-overlay").checked ? 1 : 0;
  return `/api/vision/frame.jpg?grid=${g}&overlay=${o}&t=${Date.now()}`;
}
function setStatus(text, kind = "idle") {
  const el = $("vision-status");
  el.textContent = text;
  el.className = "vision-status" + (kind === "idle" ? "" : " " + kind);
}
function setBadge(el, text, cls) {
  el.textContent = text;
  el.className = "badge" + (cls ? " " + cls : "");
}
function renderHistory(history) {
  const wrap = $("vp-history-wrap");
  const list = $("vp-history");
  list.textContent = "";
  if (!Array.isArray(history) || !history.length) {
    wrap.hidden = true;
    return;
  }
  wrap.hidden = false;
  history.forEach(item => {
    const li = document.createElement("li");
    const act = item.action || "step";
    let detail = "";
    if (act === "monitor") {
      const warn = (item.warnings || []).join("; ");
      detail = item.step ? ` ${item.step}: ${warn || "ok"}` : (warn ? ` ${warn}` : " ok");
      li.className = item.needs_adjustment ? "hist-warn" : "hist-ok";
    } else if (act === "go" && item.targets) {
      const parts = Object.entries(item.targets).map(([k, v]) => `${k.replace("shoulder_", "").replace("_flex", "")}:${v}`);
      detail = ` (${parts.join(", ")})`;
      if (item.status && item.status.warnings && item.status.warnings.length) {
        detail += ` ⚠ ${item.status.warnings.join("; ")}`;
        li.className = "hist-warn";
      }
    } else if (act === "pick" || act === "place") {
      detail = ` (${item.x}, ${item.y}) mm`;
    } else if (act === "move_ee" && item.xyz_mm) {
      detail = ` -> (${item.xyz_mm.join(", ")}) mm`;
    } else if (act === "replay" && item.name) {
      detail = ` "${item.name}"`;
    }
    li.textContent = `${act}${detail}${item.dry_run ? " [dry]" : ""}`;
    list.appendChild(li);
  });
}
function renderPlan(d) {
  const c = d.compiled || {};
  const valid = Boolean(c.valid);
  $("vp-summary").textContent = c.summary || (c.has_clarify ? "Clarification needed" : "Plan");
  $("vp-summary").classList.toggle("muted", !c.summary);
  setBadge($("vp-valid"), valid ? "valid" : (c.has_clarify ? "clarify" : "invalid"), valid ? "ok" : (c.has_clarify ? "warn" : "bad"));
  if (d.elapsed_s != null) {
    $("vp-elapsed").hidden = false;
    setBadge($("vp-elapsed"), `${d.elapsed_s}s`, "");
  } else {
    $("vp-elapsed").hidden = true;
  }
  if (d.homography_source) {
    $("vp-source").hidden = false;
    setBadge($("vp-source"), d.homography_source, "");
  } else {
    $("vp-source").hidden = true;
  }

  const stepsEl = $("vp-steps");
  stepsEl.textContent = "";
  (c.steps || []).forEach((st, i) => {
    const row = document.createElement("div");
    row.className = "vstep" + (st.tool === "clarify" ? " vstep-clarify" : "");

    const idx = document.createElement("span");
    idx.className = "vstep-idx";
    idx.textContent = String(i + 1);
    row.appendChild(idx);

    const tool = document.createElement("span");
    tool.className = "vstep-tool";
    tool.textContent = st.tool || "step";
    row.appendChild(tool);

    const lbl = document.createElement("span");
    lbl.className = "vstep-label";
    if (st.tool === "run_replay") lbl.textContent = st.name || "";
    else if (st.tool === "clarify") lbl.textContent = st.question || "";
    else lbl.textContent = st.label || "";
    row.appendChild(lbl);

    const coords = document.createElement("span");
    coords.className = "vstep-coords mono";
    const parts = [];
    if (Array.isArray(st.xy_mm)) parts.push(`(${st.xy_mm[0]}, ${st.xy_mm[1]}) mm`);
    if (Array.isArray(st.px)) parts.push(`[${st.px[0]}, ${st.px[1]} px]`);
    if (st.ik_preview && st.ik_preview.pitch_used_deg != null) parts.push(`pitch ${st.ik_preview.pitch_used_deg}°`);
    coords.textContent = parts.join("  ");
    row.appendChild(coords);

    const badge = document.createElement("span");
    if (st.tool === "clarify") setBadge(badge, "ask", "warn");
    else if (st.valid) setBadge(badge, "ok", "ok");
    else setBadge(badge, st.error || "invalid", "bad");
    row.appendChild(badge);

    stepsEl.appendChild(row);
  });

  const targetsWrap = $("vp-targets-wrap");
  const targetsEl = $("vp-targets");
  targetsEl.textContent = "";
  const targetsList = c.targets || [];
  if (targetsList.length) {
    targetsWrap.hidden = false;
    targetsList.forEach(t => {
      const b = document.createElement("span");
      const xy = Array.isArray(t.xy_mm) ? ` (${t.xy_mm[0]}, ${t.xy_mm[1]}) mm` : "";
      setBadge(b, `${t.label || "target"}${xy}`, "");
      targetsEl.appendChild(b);
    });
  } else {
    targetsWrap.hidden = true;
  }

  $("vp-raw").textContent = JSON.stringify(c, null, 2);
  $("vp-raw-details").hidden = false;
  $("vision-exec-dry").disabled = !valid;
  $("vision-exec-live").disabled = !valid;

  // Show the clarification response box when the planner asks a question.
  const clarifyWrap = $("vision-clarify-wrap");
  if (c.has_clarify) {
    const q = (c.steps || []).find(s => s.tool === "clarify");
    $("vision-clarify-q").textContent = q ? (q.question || "") : "";
    clarifyWrap.hidden = false;
  } else {
    clarifyWrap.hidden = true;
  }
}
async function refreshVision(refreshFrame = true) {
  if (refreshFrame) $("vision-frame").src = visionFrameUrl();
  try {
    const r = await fetch("/api/vision/status");
    const s = await r.json();
    const cam = s.camera || {};
    setBadge($("vb-camera"), `camera: ${cam.mode || "?"}`, cam.mode === "live" ? "ok" : "warn");
    setBadge($("vb-calib"), cam.calibrated ? `calibrated (${cam.reproj_error_mm ?? 0} mm)` : "uncalibrated", cam.calibrated ? "ok" : "warn");
    setBadge($("vb-vlm"), `vlm: ${s.vlm_online ? "online" : "offline"}`, s.vlm_online ? "ok" : "bad");
    if (s.running) setStatus("executing...", "work");
    else if (s.error) setStatus("error: " + s.error, "err");
    if (!s.running && Array.isArray(s.last_history) && s.last_history.length) {
      renderHistory(s.last_history);
    }
    return s;
  } catch (e) {
    setBadge($("vb-camera"), "vision offline", "bad");
    return null;
  }
}
document.querySelectorAll(".vchip").forEach(btn => {
  btn.addEventListener("click", () => {
    $("vision-prompt").value = btn.textContent;
    $("vision-prompt").focus();
  });
});
$("vision-prompt").addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    $("vision-plan").click();
  }
});
$("vision-refresh").addEventListener("click", () => refreshVision(true));
$("vision-grid").addEventListener("change", () => { $("vision-frame").src = visionFrameUrl(); });
$("vision-overlay").addEventListener("change", () => { $("vision-frame").src = visionFrameUrl(); });
$("vision-calibrate").addEventListener("click", async () => {
  const btn = $("vision-calibrate");
  btn.disabled = true;
  setStatus("calibrating ArUco...", "work");
  try {
    const r = await fetch("/api/vision/calibrate", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    const d = await r.json();
    setStatus(r.ok ? `calibrated (reproj=${d.reproj_error_mm} mm)` : `calibration failed: ${d.error}`, r.ok ? "ok" : "err");
  } catch (e) {
    setStatus("calibration request failed: " + e.message, "err");
  } finally {
    btn.disabled = false;
    refreshVision(true);
  }
});
$("vision-frame").addEventListener("click", async (e) => {
  const img = $("vision-frame");
  const rect = img.getBoundingClientRect();
  if (!rect.width || !rect.height || !img.naturalWidth) return;
  const u = (e.clientX - rect.left) * (img.naturalWidth / rect.width);
  const v = (e.clientY - rect.top) * (img.naturalHeight / rect.height);
  const r = await fetch("/api/vision/pixel_to_mm", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ u, v }),
  });
  const d = await r.json();
  $("vision-click-mm").textContent = r.ok
    ? `(${u.toFixed(0)}, ${v.toFixed(0)}) px -> (${d.x_mm}, ${d.y_mm}) mm [${d.source}]`
    : (d.error || "projection error");
});
$("vision-plan").addEventListener("click", async () => {
  const instruction = $("vision-prompt").value.trim();
  if (!instruction) return;
  const btn = $("vision-plan");
  btn.disabled = true;
  btn.textContent = "Planning…";
  $("vision-exec-dry").disabled = true;
  $("vision-exec-live").disabled = true;
  renderHistory([]);
  setStatus("Planning with Qwen3-VL…", "work");
  try {
    const r = await fetch("/api/vision/plan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ instruction }),
    });
    const d = await r.json();
    if (!r.ok) {
      setStatus("plan failed: " + (d.error || r.status), "err");
      return;
    }
    renderPlan(d);
    const valid = Boolean(d.compiled && d.compiled.valid);
    setStatus(valid ? `Planned in ${d.elapsed_s}s — ready to execute` : `Planned in ${d.elapsed_s}s (${d.compiled && d.compiled.has_clarify ? "clarification needed" : "invalid plan"})`, valid ? "ok" : "err");
    $("vision-frame").src = visionFrameUrl();
  } catch (e) {
    setStatus("plan request failed: " + e.message, "err");
  } finally {
    btn.disabled = false;
    btn.textContent = "Plan (VLM)";
  }
});
$("vision-clarify-send").addEventListener("click", async () => {
  const response = $("vision-clarify-a").value.trim();
  if (!response) return;
  setStatus("Re-planning with your answer…", "work");
  try {
    const r = await fetch("/api/vision/clarify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ response }),
    });
    const d = await r.json();
    if (!r.ok) {
      setStatus("clarify failed: " + (d.error || r.status), "err");
      return;
    }
    renderPlan(d);
    $("vision-clarify-a").value = "";
    const valid = Boolean(d.compiled && d.compiled.valid);
    setStatus(valid
      ? `Re-planned in ${d.elapsed_s}s — ready to execute`
      : `Re-planned (${d.compiled && d.compiled.has_clarify ? "still needs clarification" : "invalid"})`, valid ? "ok" : "warn");
  } catch (e) {
    setStatus("clarify request failed: " + e.message, "err");
  }
});
async function pollVisionExec() {
  if (visionPollTimer) clearInterval(visionPollTimer);
  let failures = 0;
  visionPollTimer = setInterval(async () => {
    const s = await refreshVision(false);
    if (!s) {
      // A dropped status request does not mean the run finished.
      if (++failures >= 6) setStatus("status unavailable; the run may still be active", "err");
      return;
    }
    failures = 0;
    if (!s.running) {
      clearInterval(visionPollTimer);
      visionPollTimer = null;
      if (!s.error) setStatus("Done", "ok");
      $("vision-frame").src = visionFrameUrl();
    }
  }, 500);
}
async function runVisionExec(dryRun) {
  const verify = $("vision-verify").checked;
  setStatus(dryRun ? "Running dry-run…" : "Executing on arm…", "work");
  try {
    const r = await fetch("/api/vision/execute", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dry_run: dryRun, verify }),
    });
    const d = await r.json();
    if (!r.ok) {
      setStatus(d.error || "execute failed", "err");
      return;
    }
  } catch (e) {
    setStatus("execute request failed: " + e.message, "err");
    return;
  }
  pollVisionExec();
}
$("vision-exec-dry").addEventListener("click", () => runVisionExec(true));
$("vision-exec-live").addEventListener("click", () => runVisionExec(false));
$("vision-stop").addEventListener("click", async () => {
  if (visionPollTimer) { clearInterval(visionPollTimer); visionPollTimer = null; }
  await fetch("/api/vision/stop", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
  setStatus("stopped", "err");
});
setInterval(() => {
  if (!$("tab-vision").hidden) refreshVision(false);
}, 5000);
</script>

<script type="importmap">
{ "imports": {
  "three": "/vendor/three/three.module.js",
  "three/addons/": "/vendor/three/"
} }
</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const $ = (id) => document.getElementById(id);
const errBox = $('arm3d-error');
const statusEl = $('ik-status');
const D2R = Math.PI / 180, R2D = 180 / Math.PI;

const BODY = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll'];
const SIGNS = { shoulder_pan: 1, shoulder_lift: -1, elbow_flex: -1, wrist_flex: -1, wrist_roll: 1 };
const FALLBACK = { shoulder_pan: [-110, 110], shoulder_lift: [-100, 100], elbow_flex: [-97, 97], wrist_flex: [-95, 95], wrist_roll: [-165, 165] };

function limits(name) {
  const arm = window.arm;
  const j = arm && arm.joints && arm.joints.find(x => x.name === name);
  return j ? [j.lo, j.hi] : FALLBACK[name];
}

let renderer, camera, controls, scene, root, pan, lift, elbow, wristFlex, wristRoll, gripper, jaw1, jaw2, endTip, target;
const joints = [];

try {
  const canvas = $('arm3d');
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(canvas.width || 1000, canvas.height || 560, false);

  scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0e0e11);
  camera = new THREE.PerspectiveCamera(50, (canvas.width || 1000) / (canvas.height || 560), 0.005, 5);
  camera.position.set(0.8, 0.55, 0.8);
  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.target.set(0, 0.0, 0);
  controls.update();

  scene.add(new THREE.AmbientLight(0xffffff, 0.75));
  const key = new THREE.DirectionalLight(0xffffff, 1.1); key.position.set(1, 2, 1.2); scene.add(key);
  const rim = new THREE.DirectionalLight(0xffffff, 0.35); rim.position.set(-1, 0.4, -0.8); scene.add(rim);

  const grid = new THREE.GridHelper(0.6, 20, 0x27272a, 0x1c1c20);
  grid.position.y = -0.004; scene.add(grid);

  const linkMat = new THREE.MeshStandardMaterial({ color: 0xe4e4e7, roughness: 0.55, metalness: 0.1 });
  const accentMat = new THREE.MeshStandardMaterial({ color: 0x22d3ee, roughness: 0.3, metalness: 0.1 });
  const servoMat = new THREE.MeshStandardMaterial({ color: 0x3f3f46, roughness: 0.45, metalness: 0.4 });
  const targetMat = new THREE.MeshBasicMaterial({ color: 0x22d3ee });

  function box(w, h, d, mat, x, y, z) { const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat); m.position.set(x, y, z); return m; }
  function cyl(r, h, mat, x, y, z, ax) { const m = new THREE.Mesh(new THREE.CylinderGeometry(r, r, h, 20), mat); m.position.set(x, y, z); if (ax) m.rotation[ax] = Math.PI / 2; return m; }

  const L = { shoulder: 0.06, upper: 0.116, fore: 0.135, wrist: 0.075, gripper: 0.055 };
  const REACH = L.upper + L.fore + L.wrist + L.gripper;
  const MIN_REACH = 0.04;

  root = new THREE.Group(); scene.add(root);
  root.add(box(0.09, 0.012, 0.09, servoMat, 0, 0.006, 0));
  root.add(box(0.05, 0.046, 0.05, linkMat, 0, 0.035, 0));

  pan = new THREE.Group(); pan.position.set(0, L.shoulder, 0); root.add(pan);
  pan.add(cyl(0.02, 0.03, servoMat, 0, -0.015, 0, 'x'));

  lift = new THREE.Group(); pan.add(lift);
  lift.add(box(0.028, 0.028, L.upper, linkMat, 0, 0, L.upper / 2));

  elbow = new THREE.Group(); elbow.position.set(0, 0, L.upper); lift.add(elbow);
  elbow.add(cyl(0.024, 0.034, servoMat, 0, 0, 0, 'x'));
  elbow.add(box(0.026, 0.026, L.fore, linkMat, 0, 0, L.fore / 2));

  wristFlex = new THREE.Group(); wristFlex.position.set(0, 0, L.fore); elbow.add(wristFlex);
  wristFlex.add(box(0.022, 0.022, L.wrist, linkMat, 0, 0, L.wrist / 2));

  wristRoll = new THREE.Group(); wristRoll.position.set(0, 0, L.wrist); wristFlex.add(wristRoll);
  wristRoll.add(cyl(0.02, 0.02, servoMat, 0, 0, 0, 'z'));

  gripper = new THREE.Group(); gripper.position.set(0, 0, L.gripper * 0.4); wristRoll.add(gripper);
  jaw1 = box(0.012, 0.006, L.gripper, linkMat, 0, 0.008, L.gripper / 2); gripper.add(jaw1);
  jaw2 = box(0.012, 0.006, L.gripper, linkMat, 0, -0.008, L.gripper / 2); gripper.add(jaw2);

  endTip = new THREE.Group(); endTip.position.set(0, 0, L.gripper); gripper.add(endTip);

  target = new THREE.Mesh(new THREE.SphereGeometry(0.026, 28, 18), targetMat); scene.add(target);
  target.renderOrder = 999;
  target.material.depthTest = false;
  window.arm3dTarget = target;
  window.arm3dCam = camera;
  window.arm3dRenderer = renderer;
  target.add(new THREE.Mesh(new THREE.SphereGeometry(0.055, 16, 12), new THREE.MeshBasicMaterial({ transparent: true, opacity: 0 })));

  joints.push(
    { name: 'shoulder_pan', group: pan, axis: new THREE.Vector3(0, 1, 0), deg: 0 },
    { name: 'shoulder_lift', group: lift, axis: new THREE.Vector3(1, 0, 0), deg: 0 },
    { name: 'elbow_flex', group: elbow, axis: new THREE.Vector3(1, 0, 0), deg: 0 },
    { name: 'wrist_flex', group: wristFlex, axis: new THREE.Vector3(1, 0, 0), deg: 0 },
    { name: 'wrist_roll', group: wristRoll, axis: new THREE.Vector3(0, 0, 1), deg: 0 },
  );

  function applyAngles() {
    const a = {};
    joints.forEach(j => { a[j.name] = j.deg; });
    const S = (window.arm && window.arm.signs) || SIGNS;
    pan.rotation.y = a.shoulder_pan * (S.shoulder_pan != null ? S.shoulder_pan : 1) * D2R;
    lift.rotation.x = a.shoulder_lift * (S.shoulder_lift != null ? S.shoulder_lift : -1) * D2R;
    elbow.rotation.x = a.elbow_flex * (S.elbow_flex != null ? S.elbow_flex : -1) * D2R;
    wristFlex.rotation.x = a.wrist_flex * (S.wrist_flex != null ? S.wrist_flex : -1) * D2R;
    wristRoll.rotation.z = a.wrist_roll * (S.wrist_roll != null ? S.wrist_roll : 1) * D2R;
    root.updateMatrixWorld(true);
  }

  function syncFromLive() {
    const arm = window.arm;
    if (!arm) return;
    joints.forEach(j => { const v = arm.live[j.name]; if (v != null) j.deg = v; });
    const g = arm.live.gripper;
    if (g != null) { const open = 0.004 + (g / 100) * 0.014; jaw1.position.y = open; jaw2.position.y = -open; }
    applyAngles();
    endTip.getWorldPosition(target.position);
  }

  function solveIK(t) {
    const end = new THREE.Vector3();
    for (let iter = 0; iter < 40; iter++) {
      endTip.getWorldPosition(end);
      if (end.distanceTo(t) < 1e-4) break;
      for (let i = joints.length - 1; i >= 0; i--) {
        const j = joints[i];
        const jp = j.group.getWorldPosition(new THREE.Vector3());
        const axis = j.axis.clone().transformDirection(j.group.matrixWorld).normalize();
        const toEnd = end.clone().sub(jp);
        const toTgt = t.clone().sub(jp);
        const pe = toEnd.clone().addScaledVector(axis, -toEnd.dot(axis));
        const pt = toTgt.clone().addScaledVector(axis, -toTgt.dot(axis));
        if (pe.lengthSq() < 1e-9 || pt.lengthSq() < 1e-9) continue;
        let ang = pe.angleTo(pt);
        const cross = new THREE.Vector3().crossVectors(pe, pt);
        if (cross.dot(axis) < 0) ang = -ang;
        ang = Math.max(-0.5, Math.min(0.5, ang));
        const lim = limits(j.name);
        j.deg = Math.max(lim[0], Math.min(lim[1], j.deg + ang * R2D));
        applyAngles();
        endTip.getWorldPosition(end);
      }
    }
  }

  const jogLast = { t: 0 };
  const prevDeg = {};
  function liveJog() {
    const now = performance.now();
    if (now - jogLast.t < 60) return;
    const dt = Math.min(0.5, (now - jogLast.t) / 1000);
    jogLast.t = now;
    const step = 45 * dt; // deg per tick, eases toward the solved pose
    const targets = {};
    joints.forEach(j => {
      const liveVal = window.arm && window.arm.live ? window.arm.live[j.name] : null;
      const prev = prevDeg[j.name] != null ? prevDeg[j.name] : (liveVal != null ? liveVal : j.deg);
      const next = Math.max(prev - step, Math.min(prev + step, j.deg));
      prevDeg[j.name] = next;
      targets[j.name] = Math.round(next * 100) / 100;
    });
    fetch('/api/jog', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ targets }) }).catch(() => {});
  }

  let dragging = false, pinned = false;
  const ray = new THREE.Raycaster();
  const ndc = new THREE.Vector2();
  const plane = new THREE.Plane();
  const dragPoint = new THREE.Vector3();

  function setNDC(e) {
    const r = canvas.getBoundingClientRect();
    ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  }

  canvas.addEventListener('pointerdown', (e) => {
    setNDC(e); ray.setFromCamera(ndc, camera);
    if (ray.intersectObject(target, true).length) {
      dragging = true; controls.enabled = false;
      canvas.setPointerCapture(e.pointerId);
      statusEl.textContent = 'dragging target';
    }
  });
  canvas.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    setNDC(e); ray.setFromCamera(ndc, camera);
    plane.setFromNormalAndCoplanarPoint(camera.getWorldDirection(new THREE.Vector3()), target.position);
    if (ray.ray.intersectPlane(plane, dragPoint)) {
      const base = pan.getWorldPosition(new THREE.Vector3());
      const delta = dragPoint.clone().sub(base);
      let d = delta.length();
      if (d > REACH) { delta.multiplyScalar(REACH / d); d = REACH; }
      if (d < MIN_REACH) {
        if (d < 1e-6) { delta.set(0, 0, MIN_REACH); }
        else { delta.multiplyScalar(MIN_REACH / d); }
      }
      dragPoint.copy(base).add(delta);
      target.position.copy(dragPoint);
      solveIK(target.position);
      const tip = endTip.getWorldPosition(new THREE.Vector3());
      if (tip.distanceTo(target.position) > 0.025) {
        target.position.copy(tip);
        statusEl.textContent = 'reach limit';
      } else {
        statusEl.textContent = joints.map(j => Math.round(j.deg) + '°').join('  ');
      }
      if ($('live3d').checked) liveJog();
    }
  });
  function endDrag() { if (dragging) { dragging = false; controls.enabled = true; statusEl.textContent = $('live3d').checked ? 'following' : 'pose ready'; if (!$('live3d').checked) pinned = true; } }
  canvas.addEventListener('pointerup', endDrag);
  canvas.addEventListener('pointercancel', endDrag);

  $('apply3d').addEventListener('click', () => {
    const targets = {};
    joints.forEach(j => { targets[j.name] = Math.round(j.deg * 100) / 100; });
    fetch('/api/go', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ targets, duration: 1.5 }) }).catch(() => {});
    pinned = false;
    statusEl.textContent = 'applied';
  });
  $('sync3d').addEventListener('click', () => { pinned = false; dragging = false; syncFromLive(); statusEl.textContent = 'synced'; });
  $('live3d').addEventListener('change', () => { for (const k in prevDeg) delete prevDeg[k]; });

  let lastW = 0, lastH = 0;
  function fit() {
    const w = canvas.clientWidth || canvas.width || 1000;
    const h = canvas.clientHeight || canvas.height || 560;
    if (w !== lastW || h !== lastH) {
      lastW = w; lastH = h;
      renderer.setSize(w, h, false);
      camera.aspect = w / h; camera.updateProjectionMatrix();
    }
  }
  window.addEventListener('resize', fit);

  function tick() {
    fit();
    if (!dragging && !pinned) syncFromLive();
    controls.update();
    renderer.render(scene, camera);
    requestAnimationFrame(tick);
  }
  tick();
  window.arm3dReady = true;
} catch (e) {
  window.arm3dError = e.message;
  errBox.textContent = '3D failed to load: ' + e.message;
}
</script>
</body>
</html>
"""


CONTROLLER_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Xbox Controller — SO-101</title>
<style>
  :root {
    --background: #09090b;
    --foreground: #fafafa;
    --card: #0e0e11;
    --muted: #a1a1aa;
    --muted-foreground: #71717a;
    --border: #27272a;
    --accent: #22d3ee;
    --ok: #34d399;
    --warn: #fbbf24;
    --bad: #f87171;
    --radius: 8px;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; }
  body {
    background: var(--background); color: var(--foreground);
    font: 14px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    -webkit-font-smoothing: antialiased;
    padding: 28px clamp(16px, 4vw, 48px) 56px;
    max-width: 1080px; margin: 0 auto;
  }
  a { color: inherit; }
  header { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; margin-bottom: 18px; }
  header h1 { font-size: 18px; font-weight: 600; margin: 0; letter-spacing: -.01em; }
  header h1 span { color: var(--muted-foreground); }
  .back {
    color: var(--muted); text-decoration: none; font-size: 13px;
    height: 30px; display: inline-flex; align-items: center; gap: 6px;
    padding: 0 10px; border: 1px solid var(--border); border-radius: var(--radius);
  }
  .back:hover { color: var(--foreground); border-color: #3f3f46; }
  .pill {
    display: inline-flex; align-items: center; gap: 7px; height: 26px; padding: 0 11px;
    border-radius: 999px; font-size: 12px; font-weight: 500;
    border: 1px solid var(--border); background: var(--card); color: var(--muted-foreground);
  }
  .pill .dot { width: 7px; height: 7px; border-radius: 50%; background: #71717a; }
  .pill.on { color: var(--ok); border-color: rgba(52,211,153,.3); }
  .pill.on .dot { background: var(--ok); }
  .pill.off { color: var(--bad); border-color: rgba(248,113,113,.3); }
  .pill.off .dot { background: var(--bad); }
  .spacer { margin-left: auto; }
  .device { color: var(--muted-foreground); font-size: 12px; }
  .banner {
    border: 1px solid var(--border); background: var(--card); color: var(--muted);
    border-radius: var(--radius); padding: 9px 13px; font-size: 12.5px; margin-bottom: 16px;
  }
  .grid { display: grid; grid-template-columns: 1.15fr .85fr; gap: 12px; }
  @media (max-width: 880px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 16px; box-shadow: 0 1px 2px 0 rgb(0 0 0 / .05);
  }
  .card h2 {
    margin: 0 0 14px; font-size: 13px; font-weight: 600;
    display: flex; align-items: baseline; gap: 8px;
  }
  .card h2 .note { margin-left: auto; color: var(--muted-foreground); font-size: 11.5px; font-weight: 400; }
  .sticks { display: flex; gap: 32px; justify-content: center; padding: 4px 0 12px; }
  .stick-wrap { text-align: center; }
  .stick {
    position: relative; width: 148px; height: 148px; margin: 0 auto 10px;
    border-radius: 50%; border: 1px solid var(--border); background: #0b0b0e;
  }
  .stick::before, .stick::after { content: ""; position: absolute; background: #1c1c20; }
  .stick::before { left: 50%; top: 14px; bottom: 14px; width: 1px; }
  .stick::after { top: 50%; left: 14px; right: 14px; height: 1px; }
  .stick .dot {
    position: absolute; left: 50%; top: 50%; width: 20px; height: 20px;
    border-radius: 50%; background: var(--accent);
    box-shadow: 0 0 0 5px rgba(34,211,238,.12);
    transform: translate(-50%, -50%); will-change: transform;
  }
  .stick-label { font-size: 12px; color: var(--muted); }
  .stick-sub { font-size: 11px; color: var(--muted-foreground); }
  .triggers { display: grid; gap: 10px; margin: 6px 0 2px; }
  .trigger {
    display: grid; grid-template-columns: 28px 1fr 42px; gap: 10px;
    align-items: center; font-size: 12px; color: var(--muted);
  }
  .trigger .val { text-align: right; font-variant-numeric: tabular-nums; color: var(--muted-foreground); }
  .bar { height: 8px; border-radius: 999px; background: #18181b; border: 1px solid var(--border); overflow: hidden; }
  .bar > i { display: block; height: 100%; width: 0; background: var(--accent); }
  .dpad-row { display: flex; gap: 22px; align-items: center; margin-bottom: 16px; }
  .dpad { display: grid; grid-template-columns: repeat(3, 30px); grid-template-rows: repeat(3, 30px); gap: 4px; }
  .dpad div {
    display: flex; align-items: center; justify-content: center;
    border: 1px solid var(--border); border-radius: 6px; background: #0b0b0e;
    color: #52525b; font-size: 14px;
  }
  .dpad div.on { border-color: rgba(34,211,238,.55); background: rgba(34,211,238,.12); color: var(--accent); }
  .dpad .hub { border-style: dashed; background: transparent; }
  .dpad-note { color: var(--muted-foreground); font-size: 12px; line-height: 1.7; }
  .buttons { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; }
  .chip {
    min-width: 36px; height: 34px; padding: 0 10px;
    display: inline-flex; align-items: center; justify-content: center;
    border: 1px solid var(--border); border-radius: 8px;
    font-size: 12px; font-weight: 600; color: var(--muted);
  }
  .chip.on { color: var(--accent); border-color: rgba(34,211,238,.5); background: rgba(34,211,238,.10); }
  .chip.wide { min-width: 64px; }
  .deadman-row { display: flex; align-items: center; gap: 10px; }
  .deadman-row .hint { color: var(--muted-foreground); font-size: 11.5px; }
  table { border-collapse: collapse; width: 100%; font-size: 12.5px; margin-top: 2px; }
  th, td { padding: 7px 8px; border-bottom: 1px solid #1c1c20; text-align: left; }
  th { color: var(--muted-foreground); font-weight: 500; font-size: 11.5px; text-transform: uppercase; letter-spacing: .04em; }
  td:first-child { color: var(--foreground); font-weight: 500; width: 38%; }
  td:last-child { color: var(--muted); }
  tr:last-child td { border-bottom: none; }
  .foot { color: var(--muted-foreground); font-size: 12px; margin-top: 16px; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }
</style>
</head>
<body>
  <header>
    <a class="back" href="/">← Console</a>
    <h1>Xbox <span>Controller</span></h1>
    <div id="conn" class="pill off"><span class="dot"></span><span id="conn-text">connecting</span></div>
    <span class="spacer"></span>
    <span class="device" id="device"></span>
  </header>

  <div class="banner">
    This screen reads the pad directly, so it works whether or not the teleop script is running.
    Motion is only sent by <span class="mono">scripts/xbox_teleop.py</span>, and only while the deadman (LB) is held.
  </div>

  <div class="grid">
    <div class="card">
      <h2>Sticks <span class="note">left: pan / lift · right: elbow / wrist</span></h2>
      <div class="sticks">
        <div class="stick-wrap">
          <div class="stick"><div id="dot-left" class="dot"></div></div>
          <div class="stick-label">Left stick</div>
          <div class="stick-sub">shoulder pan · lift</div>
        </div>
        <div class="stick-wrap">
          <div class="stick"><div id="dot-right" class="dot"></div></div>
          <div class="stick-label">Right stick</div>
          <div class="stick-sub">wrist flex · elbow</div>
        </div>
      </div>
      <div class="triggers">
        <div class="trigger"><span>LT</span><div class="bar"><i id="lt-bar"></i></div><span class="val" id="lt-val">0%</span></div>
        <div class="trigger"><span>RT</span><div class="bar"><i id="rt-bar"></i></div><span class="val" id="rt-val">0%</span></div>
      </div>
    </div>

    <div class="card">
      <h2>Buttons</h2>
      <div class="dpad-row">
        <div class="dpad">
          <div></div><div id="dpad-up">↑</div><div></div>
          <div id="dpad-left">←</div><div class="hub"></div><div id="dpad-right">→</div>
          <div></div><div id="dpad-down">↓</div><div></div>
        </div>
        <div class="dpad-note">D-pad ← / →<br><span class="mono">wrist_roll</span></div>
      </div>
      <div class="buttons">
        <div id="b-lb" class="chip wide">LB</div>
        <div id="b-rb" class="chip wide">RB</div>
        <div id="b-a" class="chip">A</div>
        <div id="b-b" class="chip">B</div>
        <div id="b-x" class="chip">X</div>
        <div id="b-y" class="chip">Y</div>
        <div id="b-start" class="chip wide">Start</div>
        <div id="b-back" class="chip wide">Back</div>
      </div>
      <div class="deadman-row">
        <div id="deadman" class="pill"><span class="dot"></span><span id="deadman-text">deadman released</span></div>
        <span class="hint" id="deadman-hint">hold LB to allow motion</span>
      </div>
    </div>
  </div>

  <div class="card" style="margin-top:12px">
    <h2>Mapping</h2>
    <table>
      <thead><tr><th>Input</th><th>Action</th></tr></thead>
      <tbody>
        <tr><td>Left stick X</td><td>shoulder_pan</td></tr>
        <tr><td>Left stick Y</td><td>shoulder_lift (inverted: up = lower)</td></tr>
        <tr><td>Right stick Y</td><td>elbow_flex (inverted)</td></tr>
        <tr><td>Right stick X</td><td>wrist_flex</td></tr>
        <tr><td>D-pad ← / →</td><td>wrist_roll</td></tr>
        <tr><td>Right trigger</td><td>tap to toggle gripper open/closed (hold LB)</td></tr>
        <tr><td>LB (hold)</td><td>deadman — no motion is sent while released</td></tr>
        <tr><td>A</td><td>Home preset (LB + RB + A)</td></tr>
        <tr><td>B</td><td>Move to Home, then release (hold LB)</td></tr>
        <tr><td>X</td><td>Hold pose (hold LB)</td></tr>
        <tr><td>Y</td><td>Center the elbow at 0° (hold LB)</td></tr>
        <tr><td>Back / Start</td><td>Quit the teleop script</td></tr>
      </tbody>
    </table>
  </div>

  <div class="foot">
    Targets are integrated at ~35°/s, clamped to the calibrated limits, and ignored for joints the
    safety monitor has released. If the arm shows a <span class="mono">contact</span> badge, clear it in
    the console before pushing that joint again.
  </div>

<script>
  const $ = (s) => document.querySelector(s);
  const clamp01 = (v) => Math.max(0, Math.min(1, Number(v) || 0));

  function place(sel, x, y) {
    const el = $(sel);
    el.style.transform =
      "translate(calc(-50% + " + (x * 52) + "px), calc(-50% + " + (-y * 52) + "px))";
  }
  function setOn(sel, on) { $(sel).classList.toggle("on", !!on); }

  function render(p) {
    const st = p.sticks || {};
    // STICK_MAP is inverted on both sticks; negate here so the dots still show
    // the physical stick direction while the arm moves the opposite way.
    place("#dot-left", -(st.shoulder_pan || 0), -(st.shoulder_lift || 0));
    place("#dot-right", -(st.wrist_flex || 0), -(st.elbow_flex || 0));

    const lt = clamp01(p.trigger_left), rt = clamp01(p.trigger);
    $("#lt-bar").style.width = (lt * 100) + "%";
    $("#rt-bar").style.width = (rt * 100) + "%";
    $("#lt-val").textContent = Math.round(lt * 100) + "%";
    $("#rt-val").textContent = Math.round(rt * 100) + "%";

    const hx = p.hat_x || 0, hy = p.hat_y || 0;
    setOn("#dpad-left", hx < 0); setOn("#dpad-right", hx > 0);
    setOn("#dpad-up", hy < 0); setOn("#dpad-down", hy > 0);

    const b = p.buttons || {};
    setOn("#b-lb", p.deadman); setOn("#b-rb", !!b.rb);
    setOn("#b-a", !!b.home); setOn("#b-b", !!b.relax);
    setOn("#b-x", !!b.hold); setOn("#b-y", !!b.y);
    setOn("#b-start", !!b.quit); setOn("#b-back", !!b.quit);

    const dm = $("#deadman");
    dm.classList.toggle("on", !!p.deadman);
    $("#deadman-text").textContent = p.deadman ? "deadman held" : "deadman released";
    $("#deadman-hint").textContent = p.deadman ? "motion enabled" : "hold LB to allow motion";
  }

  async function tick() {
    try {
      const r = await fetch("/api/pad", { cache: "no-store" });
      const p = await r.json();
      const fresh = p.connected && (p.age == null || p.age < 1.0);
      const pill = $("#conn");
      pill.className = "pill " + (fresh ? "on" : "off");
      $("#conn-text").textContent = fresh ? "controller connected"
        : (p.connected ? "stale" : "no controller");
      $("#device").textContent = p.name || p.error || "";
      if (fresh) render(p);
    } catch (e) {
      const pill = $("#conn");
      pill.className = "pill off";
      $("#conn-text").textContent = "console offline";
    }
    setTimeout(tick, 50);
  }
  tick();
</script>
</body>
</html>
"""


VISION_LOCK = threading.Lock()
VISION_STATE = {
    "camera": None,
    # The approved plan and the frame/VLM response it was made from.
    "plan_frame": None,
    "plan_live": False,
    "plan_vlm": None,
    "plan_h_src": "",
    "last_instruction": "",
    "last_compiled": None,
    "last_history": [],
    "running": False,
    "error": None,
}
# Set by any stop / manual override; a running vision plan aborts before its next move.
VISION_CANCEL = threading.Event()
VLM_BASE_URL = os.environ.get("VLM_BASE_URL", "http://127.0.0.1:8080")
VLM_CHAT_URL = f"{VLM_BASE_URL.rstrip('/')}/v1/chat/completions"


def _get_camera_service():
    with VISION_LOCK:
        if VISION_STATE["camera"] is None:
            VISION_STATE["camera"] = CameraService()
        return VISION_STATE["camera"]


def _vlm_online() -> bool:
    try:
        r = requests.get(f"{VLM_BASE_URL.rstrip('/')}/health", timeout=0.6)
        return r.status_code == 200
    except Exception:  # noqa: BLE001
        return False


def _vision_status() -> dict:
    cam = _get_camera_service().status()
    vlm_online = _vlm_online()
    with VISION_LOCK:
        compiled = VISION_STATE["last_compiled"]
        return {
            "camera": cam,
            "vlm_online": vlm_online,
            "running": bool(VISION_STATE["running"]),
            "error": VISION_STATE["error"],
            "last_instruction": VISION_STATE["last_instruction"],
            "last_plan": compiled,
            "last_history": VISION_STATE["last_history"],
        }


def _vision_frame_jpeg(show_grid: bool = True, show_overlay: bool = True) -> bytes:
    cam = _get_camera_service()
    vis = cam.grab_frame()
    with VISION_LOCK:
        compiled = VISION_STATE["last_compiled"] if show_overlay else None
    if show_grid:
        H, _ = load_homography(vis.shape[1], vis.shape[0])
        vis = draw_metric_grid(vis, H)
    if compiled is not None:
        vis = draw_overlay(vis, compiled)
    ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return buf.tobytes() if ok else b""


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
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)
        if path in ("/", "/index.html"):
            body = INDEX_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/api/state":
            self._send_json(get_state())
            return
        if path == "/controller":
            body = CONTROLLER_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/api/pad":
            self._send_json(get_pad_state())
            return
        if path == "/api/telemetry":
            self._send_json(get_telemetry())
            return
        if path == "/api/replays":
            self._send_json({"replays": get_replays(), "state": get_replay_status()})
            return
        if path == "/api/vision/status":
            self._send_json(_vision_status())
            return
        if path == "/api/vision/frame.jpg":
            show_grid = qs.get("grid", ["1"])[0] != "0"
            show_overlay = qs.get("overlay", ["1"])[0] != "0"
            body = _vision_frame_jpeg(show_grid=show_grid, show_overlay=show_overlay)
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path.startswith("/vendor/"):
            rel = path[len("/vendor/"):]
            if ".." in rel:
                self._send_json({"error": "not found"}, 404)
                return
            fp = VENDOR_DIR / rel
            if fp.is_file():
                body = fp.read_bytes()
                ctype = "application/javascript" if fp.suffix == ".js" else "application/octet-stream"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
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
            if self.path == "/api/contact/clear":
                clear_collision()
                self._send_json(get_state())
                return
            if self.path == "/api/connect":
                err = reconnect()
                st = get_state()
                if err:
                    st["error"] = err
                self._send_json(st)
                return
            if self.path == "/api/replays/save":
                try:
                    saved = save_replay(data.get("replay") if isinstance(data.get("replay"), dict) else data,
                                        original_name=data.get("original_name"))
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, 400)
                    return
                self._send_json({"ok": True, "replay": saved, "replays": get_replays()})
                return
            if self.path == "/api/replays/delete":
                removed = delete_replay(data.get("name"))
                if not removed:
                    self._send_json({"error": "replay not found"}, 404)
                    return
                self._send_json({"ok": True, "replays": get_replays()})
                return
            if self.path == "/api/replays/stop":
                stop_motion()
                self._send_json(get_state())
                return
            if self.path == "/api/vision/calibrate":
                try:
                    res = _get_camera_service().calibrate(persist=True)
                except (ValueError, CameraOffline) as exc:
                    self._send_json({"error": str(exc)}, 400)
                    return
                self._send_json(res)
                return
            if self.path == "/api/vision/pixel_to_mm":
                u = float(data.get("u", 0.0))
                v = float(data.get("v", 0.0))
                frame = _get_camera_service().grab_frame()
                H, src = load_homography(frame.shape[1], frame.shape[0])
                x_mm, y_mm = cam_pixel_to_table_mm(H, u, v)
                self._send_json({"x_mm": x_mm, "y_mm": y_mm, "source": src})
                return
            if self.path == "/api/vision/plan":
                instruction = str(data.get("instruction") or "").strip()
                if not instruction:
                    self._send_json({"error": "instruction is required"}, 400)
                    return
                cam = _get_camera_service()
                frame = cam.grab_frame()
                live = cam.mode == "live"
                H, src = load_homography(frame.shape[1], frame.shape[0])
                vlm_res = plan_from_image(frame, instruction, vlm_url=VLM_CHAT_URL)
                compiled = compile_plan(vlm_res["plan"], frame.shape, H)
                with VISION_LOCK:
                    VISION_STATE.update({
                        "plan_frame": frame,
                        "plan_live": live,
                        "plan_vlm": vlm_res,
                        "plan_h_src": src,
                        "last_instruction": instruction,
                        "last_compiled": compiled,
                        "error": None,
                    })
                self._send_json({"elapsed_s": vlm_res["elapsed_s"], "compiled": compiled, "homography_source": src})
                return
            if self.path == "/api/vision/clarify":
                response = str(data.get("response") or "").strip()
                if not response:
                    self._send_json({"error": "response is required"}, 400)
                    return
                with VISION_LOCK:
                    instruction = VISION_STATE["last_instruction"]
                    frame = VISION_STATE["plan_frame"]
                    compiled = VISION_STATE["last_compiled"]
                if not instruction or frame is None or not (compiled or {}).get("has_clarify"):
                    self._send_json({"error": "no clarification pending"}, 400)
                    return
                question = ""
                for s in (compiled or {}).get("steps", []):
                    if s.get("tool") == "clarify":
                        question = str(s.get("question") or "")
                        break
                followup = (
                    f'The planner previously asked: "{question}"\n'
                    f'The user answered: "{response}"\n'
                    "Re-plan now using the user's answer. Do not ask for clarification again."
                )
                H, src = load_homography(frame.shape[1], frame.shape[0])
                vlm_res = plan_from_image(frame, instruction, vlm_url=VLM_CHAT_URL, followup=followup)
                compiled = compile_plan(vlm_res["plan"], frame.shape, H)
                with VISION_LOCK:
                    VISION_STATE.update({"plan_vlm": vlm_res, "plan_h_src": src, "last_compiled": compiled, "error": None})
                self._send_json({"elapsed_s": vlm_res["elapsed_s"], "compiled": compiled, "homography_source": src})
                return
            if self.path == "/api/vision/execute":
                dry_run = bool(data.get("dry_run", True))
                verify = bool(data.get("verify", False))
                if not dry_run:
                    err = connect()
                    if err:
                        self._send_json({"error": err}, 503)
                        return
                with VISION_LOCK:
                    if VISION_STATE["running"]:
                        self._send_json({"error": "vision execution already running"}, 409)
                        return
                    compiled = VISION_STATE["last_compiled"]
                    if not compiled or not compiled.get("valid"):
                        self._send_json({"error": "no valid compiled plan to execute"}, 400)
                        return
                    if not dry_run and not VISION_STATE["plan_live"]:
                        self._send_json({"error": "plan was made from a synthetic frame (camera offline); re-plan with the live camera"}, 409)
                        return
                    instruction = VISION_STATE["last_instruction"]
                    plan_frame = VISION_STATE["plan_frame"]
                    plan_vlm = VISION_STATE["plan_vlm"]
                    h_src = VISION_STATE["plan_h_src"]
                    VISION_STATE.update({"running": True, "error": None, "last_history": []})
                    VISION_CANCEL.clear()

                def _worker():
                    H, _ = load_homography(plan_frame.shape[1], plan_frame.shape[0])
                    svc = _get_camera_service()
                    # A live run must never localize or verify on the synthetic fallback frame.
                    frame_provider = lambda: svc.grab_frame(require_live=not dry_run)  # noqa: E731
                    arm_url = f"http://{HOST}:{PORT}"
                    hist: list = []
                    extra: dict = {}
                    error = None
                    try:
                        if verify:
                            res = execute_closed_loop(
                                instruction, compiled, frame_provider, H,
                                arm_url=arm_url, vlm_url=VLM_CHAT_URL, dry_run=dry_run,
                                regrasp=True, cancel=VISION_CANCEL,
                            )
                            hist = res["history"]
                            extra = {k: res[k] for k in ("verifications", "aborted", "abort_reason")}
                            if res["aborted"]:
                                error = f"aborted: {res['abort_reason']}"
                        else:
                            cam = {"frame_provider": frame_provider, "vlm_url": VLM_CHAT_URL, "H": H}
                            hist = execute_plan(compiled, arm_url=arm_url, dry_run=dry_run, cam=cam, cancel=VISION_CANCEL)
                    except Exception as exc:  # noqa: BLE001
                        error = f"{type(exc).__name__}: {exc}"
                    finally:
                        with VISION_LOCK:
                            VISION_STATE.update({"running": False, "error": error, "last_history": hist})
                    try:
                        save_run_log(instruction, plan_frame, plan_vlm, compiled, hist, h_src,
                                     extra={**extra, "dry_run": dry_run, "error": error})
                    except OSError as exc:
                        print(f"[vision] failed to save run log: {exc}", flush=True)

                threading.Thread(target=_worker, daemon=True).start()
                self._send_json({"ok": True, "dry_run": dry_run, "verify": verify})
                return
            if self.path == "/api/vision/stop":
                VISION_CANCEL.set()
                stop_motion()
                self._send_json({"ok": True})
                return
            if self.path in (
                "/api/go", "/api/jog", "/api/hold", "/api/relax", "/api/stop", "/api/home",
                "/api/replays/play", "/api/replays/random",
            ):
                err = connect()
                if err:
                    self._send_json({"error": err}, 503)
                    return
            if self.path == "/api/replays/play":
                loop = bool(data.get("loop", False))
                speed = float(data.get("speed", 1.0))
                if isinstance(data.get("steps"), list):
                    try:
                        replay = normalize_replay({
                            "name": data.get("name") or "Custom draft",
                            "description": data.get("description") or "",
                            "steps": data["steps"],
                        })
                    except ValueError as exc:
                        self._send_json({"error": str(exc)}, 400)
                        return
                else:
                    name = str(data.get("name") or "").strip()
                    matches = [r for r in get_replays() if r.get("name") == name]
                    if not matches:
                        self._send_json({"error": f"replay not found: {name}"}, 404)
                        return
                    replay = matches[0]
                ok, err = start_replay(replay, loop=loop, speed=speed)
                if not ok:
                    self._send_json({"error": err or "unable to start replay"}, 409)
                    return
                self._send_json(get_state())
                return
            if self.path == "/api/replays/random":
                loop = bool(data.get("loop", False))
                speed = float(data.get("speed", 1.0))
                chosen, err = start_random_replay(loop=loop, speed=speed)
                if err or chosen is None:
                    self._send_json({"error": err or "unable to start random replay"}, 409)
                    return
                st = get_state()
                st["chosen_replay"] = chosen["name"]
                self._send_json(st)
                return
            if self.path == "/api/jog":
                limits = get_limits()
                if limits is None:
                    self._send_json({"error": "arm offline"}, 409)
                    return
                if "targets" in data and isinstance(data["targets"], dict):
                    raw = data["targets"]
                else:
                    joint = data.get("joint")
                    raw = {joint: data.get("value", 0)} if joint else {}
                targets = {}
                for joint, value in raw.items():
                    if joint not in JOINTS or joint not in limits or joint in safety["released"]:
                        continue
                    lo, hi = limits[joint]
                    targets[joint] = collision_clamp(joint, max(lo, min(hi, float(value))))
                if not targets:
                    self._send_json({"error": "no valid joint targets"}, 409)
                    return
                if not torque_on:
                    # Never re-energize from a jog: the servo would jump to a
                    # stale goal. Hold first, which stages the present pose.
                    self._send_json({"error": "torque off; press Hold"}, 409)
                    return
                VISION_CANCEL.set()  # manual control overrides a running vision plan
                move_state["stop"] = True
                replay_state["stop"] = True
                with robot_lock:
                    robot.send_action({f"{j}.pos": v for j, v in targets.items()})
                stamp = time.monotonic()
                for joint in targets:
                    last_cmd[joint] = stamp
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
                VISION_CANCEL.set()
                hold_pose(robot)
                torque_on = True
                self._send_json(get_state())
                return
            if self.path == "/api/relax":
                VISION_CANCEL.set()
                release_arm()
                self._send_json(get_state())
                return
            if self.path == "/api/stop":
                VISION_CANCEL.set()
                move_state["stop"] = True
                replay_state["stop"] = True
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
    threading.Thread(target=collision_loop, daemon=True, name="contact").start()
    threading.Thread(target=pad_loop, daemon=True, name="pad").start()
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
