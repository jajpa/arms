#!/usr/bin/env python3
"""Drive the follower arm from an Xbox controller.

The script reads a gamepad through Linux evdev and sends absolute joint
targets to the running arm console (``scripts/arm_webapp.py``).  All motion is
gated by the left bumper (deadman): releasing it stops sending commands and the
arm holds its pose.  Joint targets are integrated at a fixed rate and clamped to
the calibrated limits, so the arm never gets a jump command.

Controls (Xbox layout on Linux):

    Left stick X      shoulder_pan
    Left stick Y      shoulder_lift (up = raise)
    Right stick Y     elbow_flex
    Right stick X     wrist_flex
    D-pad left/right  wrist_roll
    Right trigger     toggle gripper open/closed (tap)
    LB (hold)         deadman: required for any motion
    A                 home pose
    B                 release all joints (limp)
    X                 hold pose (torque on)
    Back / Start      quit

Examples::

    # list detected gamepads
    python scripts/xbox_teleop.py --list

    # print targets without touching the arm
    python scripts/xbox_teleop.py --dry-run

    # drive the arm (web console must be running)
    python scripts/xbox_teleop.py

On Linux the input devices belong to the ``input`` group; add yourself once
with ``sudo usermod -aG input "$USER"`` and log back in (or run the script under
``newgrp input``).  Wireless Xbox One/Series pads need a working Bluetooth
driver (``xpadneo`` is the reliable option); wired pads use the in-kernel
``xpad`` driver and work out of the box.
"""

from __future__ import annotations

import argparse
import json
import math
import select
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
ARM_JOINTS = JOINTS[:-1]

# axis -> joint, with the sign that makes "up / right" positive in joint space
# (inverted on both sticks: pushing up/right now drives negative joint motion)
STICK_MAP = {
    "ABS_X": ("shoulder_pan", -1.0),
    "ABS_Y": ("shoulder_lift", 1.0),    # Linux reports up as negative
    "ABS_RY": ("elbow_flex", 1.0),
    "ABS_RX": ("wrist_flex", -1.0),
}
HAT_X_JOINT = "wrist_roll"

BUTTONS = {
    "BTN_TL": "deadman",
    "BTN_SOUTH": "home",
    "BTN_EAST": "relax",
    "BTN_WEST": "hold",
    "BTN_TR": "rb",
    "BTN_START": "quit",
    "BTN_SELECT": "quit",
}

DEFAULT_LIMITS = {name: (-90.0, 90.0) for name in ARM_JOINTS}
DEFAULT_LIMITS["gripper"] = (0.0, 100.0)

# Design rule: lowering shoulder_lift with the elbow near a limit jams the arm
# against its own links. Keep the elbow near mid-range before moving the
# shoulder down.
ELBOW_MID_DEG = 30.0


# --------------------------------------------------------------------------- #
# Pure helpers (unit-tested by --selftest, no hardware needed)
# --------------------------------------------------------------------------- #

def normalize_axis(value: int, lo: int, hi: int) -> float:
    """Map a raw stick value onto [-1, 1]."""
    if hi <= lo:
        return 0.0
    return max(-1.0, min(1.0, (value - lo) / (hi - lo) * 2.0 - 1.0))


def normalize_trigger(value: int, lo: int, hi: int) -> float:
    """Map a raw trigger value onto [0, 1]."""
    if hi <= lo:
        return 0.0
    return max(0.0, min(1.0, (value - lo) / (hi - lo)))


def apply_deadzone(value: float, deadzone: float) -> float:
    """Zero small deflections and rescale so full stick still means 1.0."""
    if abs(value) <= deadzone:
        return 0.0
    return math.copysign((abs(value) - deadzone) / (1.0 - deadzone), value)


def clamp(value: float, limits: tuple[float, float]) -> float:
    return max(limits[0], min(limits[1], value))


def step_targets(
    current: dict[str, float],
    sticks: dict[str, float],
    gripper_target: float,
    limits: dict[str, tuple[float, float]],
    dt: float,
    speed: float,
    deadman: bool,
    elbow_mid: bool = True,
) -> dict[str, float]:
    """Advance joint targets by one tick.

    ``sticks`` holds a signed command per arm joint in [-1, 1].  With the
    deadman released nothing changes, so the arm simply holds.  ``gripper_target``
    is the latched gripper position (0 = closed, 100 = open).
    """
    out = dict(current)
    if not deadman:
        return out
    for joint, command in sticks.items():
        if joint not in limits:
            continue
        if joint == "shoulder_lift" and command < 0 and not elbow_mid:
            continue
        lo, hi = limits[joint]
        out[joint] = clamp(out.get(joint, 0.0) + command * speed * dt, (lo, hi))
    if "gripper" in limits:
        lo, hi = limits["gripper"]
        out["gripper"] = clamp(gripper_target, (lo, hi))
    return out


def changed_enough(before: dict[str, float], after: dict[str, float], eps: float = 0.05) -> bool:
    return any(abs(after[k] - before.get(k, 0.0)) > eps for k in after)


# --------------------------------------------------------------------------- #
# Web console client
# --------------------------------------------------------------------------- #

class Console:
    def __init__(self, url: str, timeout: float = 1.0):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def _request(self, path: str, payload: dict | None = None, timeout: float | None = None) -> dict:
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode()
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self.url + path, data=data, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
            return json.loads(resp.read().decode())

    def state(self) -> dict:
        return self._request("/api/state")

    def jog(self, targets: dict[str, float]) -> dict:
        return self._request("/api/jog", {"targets": targets})

    def action(self, path: str, timeout: float | None = None) -> dict:
        return self._request(path, {}, timeout=timeout)

    def go(self, targets: dict[str, float], duration: float = 1.5) -> dict:
        return self._request("/api/go", {"targets": targets, "duration": duration})


def limits_from_state(state: dict) -> dict[str, tuple[float, float]]:
    limits = {}
    for joint in state.get("joints", []):
        name = joint.get("name")
        if name in JOINTS and "lo" in joint and "hi" in joint:
            limits[name] = (float(joint["lo"]), float(joint["hi"]))
    if not limits:
        return dict(DEFAULT_LIMITS)
    return limits


def live_from_state(state: dict) -> dict[str, float]:
    live = {}
    for joint in state.get("joints", []):
        name = joint.get("name")
        value = joint.get("value")
        if name in JOINTS and value is not None:
            live[name] = float(value)
    return live


# --------------------------------------------------------------------------- #
# evdev gamepad
# --------------------------------------------------------------------------- #

def _evdev():
    try:
        import evdev  # noqa: PLC0415
    except ImportError:
        sys.exit(
            "evdev is not installed. Install it with:\n"
            "  uv pip install --python .venv/bin/python evdev"
        )
    return evdev


def is_gamepad(dev) -> bool:
    caps = dev.capabilities(absinfo=False)
    axes = caps.get(3, [])  # EV_ABS
    return 0 in axes and 1 in axes and 3 in axes  # ABS_X, ABS_Y, ABS_RX


def list_devices() -> None:
    evdev = _evdev()
    found = False
    for path in evdev.list_devices():
        try:
            dev = evdev.InputDevice(path)
        except (OSError, PermissionError):
            continue
        try:
            mark = "gamepad" if is_gamepad(dev) else "other"
            print(f"{path:24} {mark:8} {dev.name}  "
                  f"[{dev.info.vendor:04x}:{dev.info.product:04x}]")
            found = True
        finally:
            dev.close()
    if not found:
        print("No input devices readable. Add yourself to the input group:")
        print('  sudo usermod -aG input "$USER"   # then log out and back in')


def open_gamepad(path: str | None):
    evdev = _evdev()
    if path:
        try:
            return evdev.InputDevice(path)
        except PermissionError:
            sys.exit(f"Permission denied reading {path}; add yourself to the input group.")
        except OSError as exc:
            sys.exit(f"Cannot open {path}: {exc}")

    candidates = []
    for dev_path in evdev.list_devices():
        try:
            dev = evdev.InputDevice(dev_path)
        except (OSError, PermissionError):
            continue
        if is_gamepad(dev):
            candidates.append((0 if dev.info.vendor == 0x045E else 1, dev.name, dev))
        else:
            dev.close()
    if not candidates:
        sys.exit(
            "No gamepad found. Check the connection (USB or Bluetooth) and run:\n"
            "  python scripts/xbox_teleop.py --list\n"
            "If the device is listed but unreadable, add yourself to the input group."
        )
    candidates.sort(key=lambda c: (c[0], c[1]))
    return candidates[0][2]


@dataclass
class PadState:
    sticks: dict[str, float] = field(default_factory=dict)
    trigger: float = 0.0          # right trigger, 0 = released
    trigger_left: float = 0.0
    hat_x: float = 0.0
    hat_y: float = 0.0
    deadman: bool = False
    buttons: dict[str, bool] = field(default_factory=dict)  # level state
    pressed: set[str] = field(default_factory=set)          # edge state


class Pad:
    def __init__(self, dev):
        import evdev  # local import keeps --selftest hardware-free

        self.dev = dev
        self.ranges = {}
        self.initial = {}
        for code in ("ABS_X", "ABS_Y", "ABS_RX", "ABS_RY", "ABS_Z", "ABS_RZ",
                     "ABS_HAT0X", "ABS_HAT0Y"):
            try:
                info = dev.absinfo(getattr(evdev.ecodes, code))
                self.ranges[code] = (info.min, info.max)
                self.initial[code] = info.value
            except (AttributeError, OSError):
                pass
        self.state = PadState()
        # Start from the device's current values so a reader that never sees an
        # event still gets a valid resting state.
        for code, (joint, sign) in STICK_MAP.items():
            if code in self.ranges:
                lo, hi = self.ranges[code]
                value = normalize_axis(self.initial[code], lo, hi) * sign
                self.state.sticks[joint] = apply_deadzone(value, DEADZONE)
        if "ABS_RZ" in self.ranges:
            lo, hi = self.ranges["ABS_RZ"]
            self.state.trigger = normalize_trigger(self.initial["ABS_RZ"], lo, hi)
        if "ABS_Z" in self.ranges:
            lo, hi = self.ranges["ABS_Z"]
            self.state.trigger_left = normalize_trigger(self.initial["ABS_Z"], lo, hi)
        if "ABS_HAT0X" in self.ranges:
            self.state.hat_x = float(self.initial["ABS_HAT0X"])
        if "ABS_HAT0Y" in self.ranges:
            self.state.hat_y = float(self.initial["ABS_HAT0Y"])

    def poll(self, timeout: float) -> PadState:
        # Read whatever is queued, then return the accumulated state.
        ready, _, _ = select.select([self.dev.fd], [], [], timeout)
        if ready:
            try:
                events = self.dev.read()
            except OSError:
                raise
            for event in events:
                self._apply(event)
        return self.state

    def _apply(self, event) -> None:
        import evdev  # local import keeps --selftest hardware-free

        # bytype maps a code to one name, or to a tuple of aliases (for example
        # BTN_SOUTH is also BTN_A and BTN_GAMEPAD).
        raw = evdev.ecodes.bytype.get(event.type, {}).get(event.code)
        if raw is None:
            return
        names = (raw,) if isinstance(raw, str) else raw

        if event.type == evdev.ecodes.EV_ABS:
            name = next(
                (n for n in names if n in STICK_MAP
                 or n in ("ABS_Z", "ABS_RZ", "ABS_HAT0X", "ABS_HAT0Y")),
                names[0],
            )
            lo, hi = self.ranges.get(name, (event.value, event.value))
            if name in STICK_MAP:
                joint, sign = STICK_MAP[name]
                value = normalize_axis(event.value, lo, hi) * sign
                self.state.sticks[joint] = apply_deadzone(value, DEADZONE)
            elif name == "ABS_RZ":
                self.state.trigger = normalize_trigger(event.value, lo, hi)
            elif name == "ABS_Z":
                self.state.trigger_left = normalize_trigger(event.value, lo, hi)
            elif name == "ABS_HAT0X":
                self.state.hat_x = float(event.value)
            elif name == "ABS_HAT0Y":
                self.state.hat_y = float(event.value)
            return

        if event.type == evdev.ecodes.EV_KEY:
            action = next((BUTTONS[n] for n in names if n in BUTTONS), None)
            if action is None:
                return
            down = event.value == 1
            if action == "deadman":
                self.state.deadman = down
            else:
                self.state.buttons[action] = down
            if down:
                self.state.pressed.add(action)


DEADZONE = 0.12  # overwritten by --deadzone in main


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #

def run(args) -> int:
    global DEADZONE
    DEADZONE = args.deadzone

    console = Console(args.url)
    state = None
    try:
        state = console.state()
    except (urllib.error.URLError, OSError) as exc:
        if not args.dry_run:
            print(f"Arm console not reachable at {args.url}: {exc}")
            print("Start it with: ./.venv/bin/python scripts/arm_webapp.py")
            return 2
        print("Arm console offline; dry run uses default limits.")

    limits = limits_from_state(state) if state else dict(DEFAULT_LIMITS)
    live = live_from_state(state) if state else {}
    presets = (state or {}).get("presets") or {}
    targets = {j: live.get(j, sum(limits[j]) / 2.0) for j in JOINTS if j in limits}
    g_lo, g_hi = limits.get("gripper", (0.0, 100.0))
    gripper_target = clamp(live.get("gripper", (g_lo + g_hi) / 2.0), (g_lo, g_hi))

    dev = open_gamepad(args.device)
    print(f"Controller: {dev.name} ({dev.path})")
    print(f"Arm console: {args.url}  speed={args.speed:.0f} deg/s  deadzone={DEADZONE:.2f}")
    print("Hold LB for motion. A=home (LB+RB)  B=Compact+release  X=hold  Start/Back=quit")

    pad = Pad(dev)
    last = time.monotonic()
    last_post = 0.0
    last_refresh = 0.0
    last_status = 0.0
    last_log = 0.0
    last_warn = 0.0
    last_torque_warn = 0.0
    error_shown = False
    released: set[str] = set()
    prev_rt = False
    prev_deadman = False
    console_torque = True

    def send(fn, label: str) -> None:
        """Run a console action without letting an HTTP error kill the loop."""
        try:
            fn()
        except urllib.error.HTTPError as exc:
            print(f"\n{label} failed: HTTP {exc.code} {exc.reason}")
        except (urllib.error.URLError, OSError) as exc:
            print(f"\n{label} failed: {exc}")

    try:
        while True:
            now = time.monotonic()
            dt = min(0.1, now - last)
            last = now

            try:
                pad_state = pad.poll(0.02)
            except OSError:
                print("\nController disconnected; waiting for it to come back...")
                try:
                    dev.close()
                except OSError:
                    pass
                time.sleep(1.0)
                dev = open_gamepad(args.device)
                pad = Pad(dev)
                last = time.monotonic()
                continue

            if "quit" in pad_state.pressed:
                pad_state.pressed.discard("quit")
                print("\nBye.")
                return 0

            # Refresh limits / live pose once per second so safety releases and
            # reconnects are picked up.
            if not args.dry_run and now - last_refresh > 1.0:
                last_refresh = now
                try:
                    fresh = console.state()
                except (urllib.error.URLError, OSError):
                    if not error_shown:
                        print("WARNING: lost the console; still sending jogs.")
                        error_shown = True
                    fresh = None
                if fresh:
                    error_shown = False
                    limits = limits_from_state(fresh)
                    live = live_from_state(fresh)
                    presets = fresh.get("presets") or presets
                    released = set(fresh.get("safety", {}).get("released", []))
                    console_torque = bool(fresh.get("torque_on"))
                    for joint in JOINTS:
                        if joint in live and joint not in targets:
                            targets[joint] = live[joint]
                        if joint in targets and joint in limits:
                            targets[joint] = clamp(targets[joint], limits[joint])
                        # A joint released by the safety monitor is limp; do not
                        # keep integrating a target that would jump when cleared.
                        if joint in released and joint in live:
                            targets[joint] = live[joint]
                    if "gripper" in limits:
                        gripper_target = clamp(gripper_target, limits["gripper"])
                    if "gripper" in released and "gripper" in live:
                        gripper_target = live["gripper"]
                    # While torque is off (or the deadman is released) nothing
                    # is being driven, so follow any UI move or gravity settle
                    # instead of caching a target that would jump when enabled.
                    if not pad_state.deadman or not console_torque:
                        for joint in JOINTS:
                            if joint in live and joint not in released:
                                targets[joint] = live[joint]
                        if "gripper" in live and "gripper" not in released:
                            gripper_target = live["gripper"]

            if "relax" in pad_state.pressed:
                pad_state.pressed.discard("relax")
                if not pad_state.deadman:
                    print("\nHold LB to move to Compact and release.")
                else:
                    print("\nCompact, then release.")
                    if not args.dry_run:
                        send(lambda: console.action("/api/relax", timeout=12.0), "Release")
            if "hold" in pad_state.pressed:
                pad_state.pressed.discard("hold")
                if not pad_state.deadman:
                    print("\nHold LB to hold the pose.")
                else:
                    print("\nHold (torque on).")
                    if not args.dry_run:
                        send(lambda: console.action("/api/hold"), "Hold")
                        console_torque = True
            if "home" in pad_state.pressed:
                pad_state.pressed.discard("home")
                if not pad_state.deadman:
                    print("\nHold LB + RB + A for Home.")
                elif not pad_state.buttons.get("rb"):
                    print("\nHold RB as well: LB + RB + A for Home.")
                else:
                    home_pose = next(
                        (pose for name, pose in presets.items() if str(name).lower() == "home"),
                        None,
                    )
                    if home_pose is None:
                        print("\nNo Home preset in the console; skipping.")
                    else:
                        print("\nHome.")
                        if not args.dry_run:
                            send(lambda: console.go(home_pose, 1.5), "Home")

            # Right trigger tap toggles the gripper; it latches between moves.
            rt_down = pad_state.trigger >= 0.5
            if rt_down and not prev_rt and "gripper" in limits and "gripper" not in released:
                if not pad_state.deadman:
                    print("\nHold LB to toggle the gripper.")
                else:
                    g_lo, g_hi = limits["gripper"]
                    gripper_target = g_lo if gripper_target > (g_lo + g_hi) / 2.0 else g_hi
                    print("\nGripper " + ("open." if gripper_target == g_hi else "closed."))
            prev_rt = rt_down

            # On the deadman press, re-read the live pose so the first command
            # cannot jump to a target cached before a UI move.
            if pad_state.deadman and not prev_deadman:
                fresh = None
                if not args.dry_run:
                    try:
                        fresh = console.state()
                    except (urllib.error.URLError, OSError):
                        fresh = None
                snap = live_from_state(fresh) if fresh else live
                for joint in JOINTS:
                    if joint in snap and joint not in released:
                        targets[joint] = snap[joint]
                if "gripper" in snap and "gripper" not in released:
                    gripper_target = snap["gripper"]
            prev_deadman = pad_state.deadman

            sticks = {j: v for j, v in pad_state.sticks.items() if j not in released}
            if HAT_X_JOINT not in released:
                sticks[HAT_X_JOINT] = pad_state.hat_x
            # A joint with a centered stick whose target is far from its live
            # position was moved elsewhere (UI or gravity); follow live rather
            # than jumping the arm back to a stale target.
            for joint in JOINTS:
                if (joint in live and joint in targets and joint not in released
                        and abs(sticks.get(joint, 0.0)) < 0.05
                        and abs(targets[joint] - live[joint]) > 8.0):
                    targets[joint] = live[joint]
            before = dict(targets)
            elbow = live.get("elbow_flex")
            elbow_mid = elbow is None or abs(elbow) <= ELBOW_MID_DEG
            targets = step_targets(
                targets, sticks, gripper_target, limits, dt, args.speed,
                pad_state.deadman, elbow_mid,
            )
            if (pad_state.deadman and sticks.get("shoulder_lift", 0.0) < -0.1
                    and not elbow_mid and now - last_warn > 2.0):
                last_warn = now
                print(f"\nElbow at {elbow:+.0f} deg — move it toward 0 "
                      f"(|x| <= {ELBOW_MID_DEG:.0f}) before lowering the shoulder.")

            if pad_state.deadman and changed_enough(before, targets):
                if args.dry_run:
                    if now - last_status > 0.2:
                        last_status = now
                        shown = " ".join(f"{j}={targets[j]:.1f}" for j in JOINTS if j in targets)
                        print("\r" + shown, end="", flush=True)
                elif not console_torque:
                    if now - last_torque_warn > 2.0:
                        last_torque_warn = now
                        print("\nTorque is off — hold LB and press X to hold before moving.")
                elif now - last_post > 1.0 / 25.0:
                    last_post = now
                    payload = {j: round(v, 2) for j, v in targets.items()}
                    try:
                        console.jog(payload)
                        if now - last_log > 0.5:
                            last_log = now
                            print("jog " + " ".join(
                                f"{j}={payload[j]:.1f}" for j in JOINTS if j in payload
                            ), flush=True)
                    except urllib.error.HTTPError as exc:
                        if exc.code == 409:
                            console_torque = False
                        if not error_shown:
                            print(f"\nJog rejected ({exc.code}): {exc.read().decode(errors='replace')}")
                            error_shown = True
                    except (urllib.error.URLError, OSError):
                        if not error_shown:
                            print("\nWARNING: console unreachable; holding targets.")
                            error_shown = True
    except KeyboardInterrupt:
        print("\nBye.")
        return 0
    finally:
        try:
            dev.close()
        except OSError:
            pass


def selftest() -> None:
    limits = {"shoulder_pan": (-90.0, 90.0), "gripper": (0.0, 100.0)}
    assert normalize_axis(0, 0, 255) == -1.0
    assert normalize_axis(255, 0, 255) == 1.0
    assert abs(normalize_axis(128, 0, 255)) < 0.01
    assert normalize_trigger(0, 0, 255) == 0.0
    assert normalize_trigger(255, 0, 255) == 1.0
    assert apply_deadzone(0.05, 0.12) == 0.0
    assert apply_deadzone(1.0, 0.12) == 1.0

    # Deadman released: nothing moves.
    t = {"shoulder_pan": 0.0, "gripper": 10.0}
    assert step_targets(t, {"shoulder_pan": 1.0}, 10.0, limits, 0.1, 30, False) == t

    # Deadman held: integrates at the requested rate.
    moved = step_targets(t, {"shoulder_pan": 1.0}, 10.0, limits, 0.1, 30, True)
    assert abs(moved["shoulder_pan"] - 3.0) < 1e-9

    # Clamped at the joint limit.
    near = {"shoulder_pan": 89.0, "gripper": 0.0}
    assert step_targets(near, {"shoulder_pan": 1.0}, 0.0, limits, 1.0, 30, True)["shoulder_pan"] == 90.0

    # Gripper is a latched target, not a trigger position.
    assert step_targets({"gripper": 0.0}, {}, 50.0, limits, 0.1, 30, True)["gripper"] == 50.0
    assert step_targets({"gripper": 50.0}, {}, 100.0, limits, 0.1, 30, True)["gripper"] == 100.0

    # Lowering the shoulder is blocked while the elbow is away from mid; raising
    # it is always allowed.
    lift_limits = {"shoulder_lift": (-90.0, 90.0)}
    assert step_targets({"shoulder_lift": 0.0}, {"shoulder_lift": -1.0}, 0.0,
                        lift_limits, 1.0, 30, True, False)["shoulder_lift"] == 0.0
    assert step_targets({"shoulder_lift": 0.0}, {"shoulder_lift": 1.0}, 0.0,
                        lift_limits, 1.0, 30, True, False)["shoulder_lift"] == 30.0
    assert step_targets({"shoulder_lift": 0.0}, {"shoulder_lift": -1.0}, 0.0,
                        lift_limits, 1.0, 30, True, True)["shoulder_lift"] == -30.0
    assert changed_enough(t, moved)
    assert not changed_enough(t, dict(t))
    print("selftest OK")


def main() -> int:
    parser = argparse.ArgumentParser(description="Drive the SO-101 arm with an Xbox controller")
    parser.add_argument("--url", default="http://127.0.0.1:8765", help="arm console base URL")
    parser.add_argument("--device", help="event device path (default: first gamepad found)")
    parser.add_argument("--speed", type=float, default=35.0, help="arm joint speed, deg/s")
    parser.add_argument("--gripper-rate", type=float, default=80.0, help="gripper percent/s (reserved)")
    parser.add_argument("--deadzone", type=float, default=0.12, help="stick deadzone (0-1)")
    parser.add_argument("--dry-run", action="store_true", help="print targets, do not move the arm")
    parser.add_argument("--list", action="store_true", help="list input devices and exit")
    parser.add_argument("--selftest", action="store_true", help="run the logic self-test and exit")
    args = parser.parse_args()

    if args.selftest:
        selftest()
        return 0
    if args.list:
        list_devices()
        return 0
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
