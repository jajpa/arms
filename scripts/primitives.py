#!/usr/bin/env python3
"""Safe high-level motion primitives for the SO-101 arm via arm_webapp.py."""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_config import load_config, load_replays  # noqa: E402
from camera import fingertip_gap_px  # noqa: E402
from kinematics import (  # noqa: E402
    BODY_JOINTS,
    FIN_TIP_BELOW_TCP_MM,
    IKError,
    forward_kinematics,
    inverse_kinematics,
    load_dims,
    load_limits,
    gripper_pct_for_gap,
    load_signs,
    lowest_gripper_z,
    plan_grasp,
    tip_z_for_fingertip,
)

# Post-move monitoring tolerances (deg). STS3215 resolution is ~0.09 deg, so a
# gap > JOINT_TOL_DEG after the move settles indicates limit saturation, a stall,
# or a missed target rather than normal servo settle.
JOINT_TOL_DEG = 3.0
NEAR_LIMIT_DEG = 3.0

# Bus servos track a ramped Goal_Position with a small lag; a very fast ramp
# (large joint travel in a short duration) leaves them several degrees short when
# the ramp ends. Cap the ramp rate and let the servo settle onto the final goal
# before reading the achieved pose back.
MAX_JOINT_SPEED_DEG_S = 40.0
# Average speeds (deg/s, gripper % per second) that hold even when motion_duration_scale
# speeds the arm up. The elbow reads 31 % load at 40 deg/s and 41 % at 60, and the arm
# stops itself at contact_load_pct (40).
LOADED_SPEED_LIMITS = {"elbow_flex": 50.0, "shoulder_lift": 60.0, "gripper": 50.0}
# Straight-down paths: spacing of the waypoints, and the least time one way takes.
PATH_STEP_MM = 5.0
PATH_SECONDS = 2.0
# Lifts do not run faster than this motion_duration_scale. From 25 cm out the shoulder
# peaks at 47 % at 0.5 and touches contact_load_pct (40) at 0.8.
MIN_LIFT_SCALE = 1.0
# Speed of the jaws (% of their range per second): opening, closing, and squeezing an
# object. Opening at 90 already peaks at 48 % load.
OPEN_SPEED_PCT_S = 50.0
GRIP_SPEED_PCT_S = 40.0
SQUEEZE_SPEED_PCT_S = 15.0
SQUEEZE_PCT = 25.0  # load to squeeze a small object to: firm enough, gentler than a normal grip
# Fingertips squeezed together that stay this far apart in the gripper camera's picture
# hold something. Measured: 6-14 px empty, 34-44 px around a 17 mm object, 28 px when only
# its narrow head is held. What shows between the tips does not tell: an object left on the
# mat shows there too.
HELD_GAP_PX = 20.0
# A wide object can hide the fingertips from the camera. It also stops the jaws well open
# and keeps pushing back (29 % open at 10 % load around a 34 mm box); empty jaws close
# to about 0 % and show less than 5 %.
HELD_OPEN_PCT = 15.0
HELD_OPEN_LOAD_PCT = 8.0
# The elbow-centering step before a big shoulder_lift drop keeps the gripper this high.
ELBOW_CENTER_MIN_Z_MM = 40.0
# From a folded pose (shoulder_lift below this) the gripper is raised to this elbow/wrist
# pose, then turned and opened up there, before it reaches out (see _unfold).
FOLDED_LIFT_DEG = -70.0
RAISED_ELBOW_DEG = 80.0
RAISED_WRIST_DEG = 16.0
# Folding back Home from a pose with the gripper this far (mm) out from the shoulder: the
# shoulder's average speed (deg/s), at any motion_duration_scale. At 40 deg/s it peaks at
# 28 % from 250 mm (21 cm out, tilted) and at 36 % from 320 mm (29 cm out).
FAR_LEVER_MM = 290.0
FAR_FOLD_SPEED_DEG_S = 25.0
# Gripper height kept at Home while an object is held (see home()).
CARRY_MIN_Z_MM = 60.0
# Largest wrist_flex at the observe pose while an object is held (see observe()).
CARRY_OBSERVE_WRIST_DEG = 75.0
SETTLE_S = 0.3
# During a move: pause between load reads, and between looks at whether it has ended.
LOAD_POLL_S = 0.1
MOVE_POLL_S = 0.02
# Consecutive over-limit load reads (~0.15 s each) that count as pushing on an obstacle.
CONTACT_POLLS = 3


class MotionAborted(RuntimeError):
    """A stop request or an active safety/contact release ended the motion sequence."""


class ArmPrimitives:
    """High-level Cartesian and replay primitives backed by the running web console."""

    def __init__(
        self,
        url: str = "http://127.0.0.1:8765",
        dry_run: bool = False,
        cancel: threading.Event | None = None,
    ):
        self.url = url.rstrip("/")
        self.dry_run = dry_run
        self.cancel = cancel
        self.cfg = load_config()
        self.limits = load_limits(self.cfg)
        self.signs = load_signs(self.cfg)
        self.dims = load_dims(self.cfg)
        self.history: list[dict] = []
        self._sim_joints: dict[str, float] = dict(self.cfg["presets"]["Home"])
        self._sim_torque: bool = True
        # Grasp of the object currently held (set by pick): its width and the jaws'
        # closing axis, which place keeps.
        self.held: dict | None = None

    def _get(self, path: str, timeout: float = 5.0) -> dict:
        resp = requests.get(f"{self.url}{path}", timeout=timeout)
        resp.raise_for_status()
        return resp.json()

    def _post(self, path: str, payload: dict | None = None, timeout: float = 10.0) -> dict:
        resp = requests.post(f"{self.url}{path}", json=payload or {}, timeout=timeout)
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("error", resp.text)
            except Exception:  # noqa: BLE001
                detail = resp.text
            raise RuntimeError(f"POST {path} failed ({resp.status_code}): {detail}")
        return resp.json()

    def _record(self, action: str, **details) -> dict:
        entry = {"action": action, "dry_run": self.dry_run, **details}
        self.history.append(entry)
        return entry

    def state(self) -> dict:
        """Fetch live arm state, or return synthetic state in dry_run when offline."""
        if self.dry_run:
            try:
                return self._get("/api/state", timeout=1.0)
            except Exception:  # noqa: BLE001
                return {
                    "connected": True,
                    "torque_on": self._sim_torque,
                    "moving": False,
                    "replay": {"running": False},
                    "joints": [
                        {"name": j, "value": v, "position": v} for j, v in self._sim_joints.items()
                    ],
                }
        return self._get("/api/state")

    def _joints_from_state(self, st: dict) -> dict[str, float]:
        """Extract joint positions (deg / 0-100 gripper) from a /api/state payload."""
        out = {}
        for j in st.get("joints", []):
            val = j.get("value")
            if val is None:
                val = j.get("position")
            if val is not None:
                out[j["name"]] = float(val)
        return out

    def live_joints(self) -> dict[str, float]:
        """Return current joint positions (deg / 0-100 gripper)."""
        out = self._joints_from_state(self.state())
        if not out and self.dry_run:
            return dict(self._sim_joints)
        return out

    def current_pose_mm(self) -> dict:
        """Compute current gripper pose (mm) via Forward Kinematics."""
        return forward_kinematics(self.live_joints(), signs=self.signs, dims=self.dims)

    def _guard(self) -> None:
        """Refuse to start motion after a stop request or during a safety/contact release.

        The console's Stop only halts the move in flight; without this check the next
        primitive of a sequence would start a fresh /api/go and re-energize the arm.
        """
        if self.cancel is not None and self.cancel.is_set():
            raise MotionAborted("motion sequence stopped")
        if self.dry_run:
            return
        st = self._get("/api/state")
        released = (st.get("safety") or {}).get("released") or []
        if released:
            raise MotionAborted(f"safety release active on {released}; resolve it before re-energizing")
        blocked = (st.get("contact") or {}).get("blocked") or []
        if blocked:
            raise MotionAborted(f"contact guard blocked {blocked}; resolve it before moving again")

    def wait_idle(self, timeout: float = 20.0, poll_s: float = 0.15) -> dict:
        """Wait until both /api/go moves and /api/replays/play finish."""
        if self.dry_run:
            return self.state()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.cancel is not None and self.cancel.is_set():
                raise MotionAborted("motion sequence stopped")
            st = self._get("/api/state")
            moving = bool(st.get("moving"))
            replay_running = bool((st.get("replay") or {}).get("running"))
            if not moving and not replay_running:
                return st
            time.sleep(poll_s)
        raise TimeoutError(f"arm did not become idle within {timeout:.1f}s")

    def _clamp_targets(self, targets: dict[str, float]) -> dict[str, float]:
        clamped: dict[str, float] = {}
        for j, val in targets.items():
            if j not in self.limits:
                continue
            lo, hi = self.limits[j]
            clamped[j] = round(max(lo, min(hi, float(val))), 2)
        return clamped

    def _check_achieved(self, st: dict, targets: dict[str, float]) -> dict:
        """Compare live joints against commanded targets after a move settles.

        Returns {"ok", "deltas", "warnings"}. Warnings flag joints that missed
        their target or sit near a calibrated limit (e.g. wrist_flex saturating).
        """
        live = self._joints_from_state(st)
        deltas: dict[str, float] = {}
        warnings: list[str] = []
        for j, t in targets.items():
            if j not in self.limits:
                continue
            a = live.get(j)
            if a is None:
                continue
            d = round(a - float(t), 2)
            deltas[j] = d
            if j in BODY_JOINTS:
                lo, hi = self.limits[j]
                if a >= hi - NEAR_LIMIT_DEG or a <= lo + NEAR_LIMIT_DEG:
                    warnings.append(f"{j} at {a:.1f}° near limit [{lo:.1f}, {hi:.1f}]")
            if abs(d) > JOINT_TOL_DEG:
                warnings.append(f"{j} missed target by {d:+.1f}° (wanted {t:.1f}°, got {a:.1f}°)")
        return {"ok": not warnings, "deltas": deltas, "warnings": warnings}

    def _send_go(self, targets: dict[str, float], duration: float, wait: bool,
                 stop_load_pct: float | None = None) -> dict:
        self._guard()
        if self.dry_run:
            self._sim_joints.update(targets)
            self._sim_torque = True
            return self._record("go", targets=dict(targets), duration=duration)
        scale = float(self.dims["motion_duration_scale"])
        if set(targets) == {"gripper"}:
            scale = max(1.0, scale)  # jaws in a hurry load up as if they held something
        cur = self.live_joints()
        duration = max(duration * scale, *(abs(targets[j] - cur[j]) / v for j, v in LOADED_SPEED_LIMITS.items()
                                           if j in targets and j in cur), 0.0)
        body = {"targets": targets, "duration": duration}
        if stop_load_pct is not None:
            body["stop_load_pct"] = stop_load_pct
        res = self._post("/api/go", body)
        entry = self._record("go", targets=dict(targets), duration=duration)
        if wait:
            entry["peak_load_pct"] = self._wait_watching_load(timeout=max(10.0, duration + 10.0))
            if stop_load_pct is None:  # else it is meant to stop early
                entry["status"] = self._await_arrival(targets)
        return res

    def _await_arrival(self, targets: dict[str, float]) -> dict:
        """The servos trail the end of a move: go on once they are there, at most SETTLE_S later."""
        deadline = time.monotonic() + SETTLE_S
        while True:
            status = self._check_achieved(self._get("/api/state"), targets)
            if all(abs(d) <= JOINT_TOL_DEG for d in status["deltas"].values()) or time.monotonic() >= deadline:
                return status
            time.sleep(MOVE_POLL_S)

    def _loads(self) -> dict[str, float]:
        """Absolute load (%) of every motor, gripper included."""
        try:
            joints = (self._get("/api/telemetry", timeout=2.0).get("joints") or {})
        except Exception:  # noqa: BLE001
            return {}
        return {j: abs(float(v["load_pct"])) for j, v in joints.items()
                if isinstance(v, dict) and v.get("load_pct") is not None}

    def _wait_watching_load(self, timeout: float) -> dict[str, float]:
        """Wait for the move to finish while reading joint loads.

        A body joint above `contact_load_pct` on CONTACT_POLLS consecutive reads means
        the arm is pushing against something it cannot move (table, object, itself):
        the move is stopped at once and MotionAborted raised. A torque cut by the motor
        guard or a contact stop also ends the sequence here, with its event in the
        history. Returns every motor's peak load so normal levels can be reviewed there.
        """
        limit = float(self.dims["contact_load_pct"])
        peaks: dict[str, float] = {}
        over = 0
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.cancel is not None and self.cancel.is_set():
                raise MotionAborted("motion sequence stopped")
            loads = self._loads()
            for j, v in loads.items():
                peaks[j] = max(peaks.get(j, 0.0), round(v, 1))
            hot = {j: v for j, v in loads.items() if v > limit and j in BODY_JOINTS}
            over = over + 1 if hot else 0
            if over >= CONTACT_POLLS:
                self._post("/api/stop")
                self._record("contact_stop", loads=hot)
                raise MotionAborted(f"stopped: joints pushing against an obstacle {hot}")
            st = self._get("/api/state")
            safety = st.get("safety") or {}
            if safety.get("released"):
                self._record("torque_cut", released=safety["released"], events=safety.get("events"), peaks=peaks)
                raise MotionAborted(f"motor guard cut the torque of {safety['released']}")
            contact = st.get("contact") or {}
            if contact.get("blocked"):
                self._record("load_stop", blocked=contact["blocked"], events=contact.get("events"), peaks=peaks)
                raise MotionAborted(f"stopped and backed off {contact['blocked']}")
            if not st.get("moving") and not (st.get("replay") or {}).get("running"):
                if st.get("move_error"):
                    raise MotionAborted(st["move_error"])
                return peaks
            next_loads = time.monotonic() + LOAD_POLL_S
            while time.monotonic() < next_loads and self._get("/api/state").get("moving"):
                time.sleep(MOVE_POLL_S)
        raise TimeoutError(f"arm did not become idle within {timeout:.1f}s")

    def move_joints(self, targets: dict[str, float], duration: float = 1.5, wait: bool = True) -> dict:
        """Clamp targets and move joints, guarding shoulder_lift drops when elbow is folded."""
        clamped = self._clamp_targets(targets)
        if not clamped:
            raise ValueError("no valid joint targets supplied")

        cur = self.live_joints()
        max_travel = max(
            (abs(clamped[j] - cur[j]) for j in clamped if j in cur and j in BODY_JOINTS),
            default=0.0,
        )
        if max_travel > 0.0:
            duration = max(duration, max_travel / MAX_JOINT_SPEED_DEG_S)

        cur_lift = cur.get("shoulder_lift")
        cur_elbow = cur.get("elbow_flex")
        new_lift = clamped.get("shoulder_lift")

        # Design rule (README.md): keep elbow_flex near 0 deg before lowering shoulder_lift
        if (
            cur_lift is not None
            and cur_elbow is not None
            and new_lift is not None
            and (new_lift - cur_lift) < -25.0
            and abs(cur_elbow) > 55.0
        ):
            safe_elbow = round(max(-20.0, min(20.0, clamped.get("elbow_flex", 0.0))), 2)
            # Unfolding the elbow alone from a table pose swings the gripper down into the
            # table (from a hover at z=80 it lands at z~0), so raise shoulder_lift with it.
            lift = self._lift_for_elbow_center(cur, safe_elbow, new_lift)
            self._record("safety_elbow_center", from_elbow=cur_elbow, to_elbow=safe_elbow,
                         from_lift=cur_lift, to_lift=lift)
            self._send_go({"shoulder_lift": lift, "elbow_flex": safe_elbow}, duration=1.2, wait=True)

        return self._send_go(clamped, duration=duration, wait=wait)

    def _lift_for_elbow_center(self, cur: dict[str, float], safe_elbow: float, new_lift: float) -> float:
        """shoulder_lift for the elbow-centering step that keeps the gripper clear.

        Scans from the current lift toward `new_lift` (raising the arm) for the first
        value whose straight joint-space path from `cur` keeps the lowest fingertip at
        least ELBOW_CENTER_MIN_Z_MM above the table (or no lower than it starts).
        """
        cur_lift = cur["shoulder_lift"]
        grip = cur.get("gripper", float(self.dims["gripper_close"]))

        def lowest(j: dict[str, float]) -> float:
            return lowest_gripper_z(j, grip, self.signs, self.dims)

        floor = min(ELBOW_CENTER_MIN_Z_MM, lowest(cur))
        step = -2.0 if new_lift < cur_lift else 2.0
        lift = cur_lift
        while (lift - new_lift) * step < 0:
            ok = True
            for t in np.linspace(0.0, 1.0, 9)[1:]:
                j = dict(cur)
                j["shoulder_lift"] = cur_lift + t * (lift - cur_lift)
                j["elbow_flex"] = cur["elbow_flex"] + t * (safe_elbow - cur["elbow_flex"])
                if lowest(j) < floor:
                    ok = False
                    break
            if ok:
                return round(lift, 2)
            lift += step
        return round(new_lift, 2)

    def _unfold(self, targets: dict[str, float]) -> None:
        """Raise, turn and open the gripper over the base before a folded arm reaches out.

        Going straight from Home to a hover swings the opening jaws low across the near
        half of the mat, through an object lying there.
        """
        cur = self.live_joints()
        if cur.get("shoulder_lift", 0.0) > FOLDED_LIFT_DEG or targets["shoulder_lift"] < FOLDED_LIFT_DEG:
            return
        self.move_joints({"elbow_flex": min(cur["elbow_flex"], RAISED_ELBOW_DEG), "wrist_flex": RAISED_WRIST_DEG})
        self.move_joints({j: v for j, v in targets.items() if j in ("shoulder_pan", "wrist_roll", "gripper")})

    def move_ee(
        self,
        x: float,
        y: float,
        z: float,
        pitch_deg: float = -90.0,
        roll_deg: float = 0.0,
        gripper: float | None = None,
        duration: float = 1.5,
        allow_pitch_relax: bool = True,
        wait: bool = True,
    ) -> dict:
        """Solve IK for (x, y, z) mm and move the arm safely."""
        sol = inverse_kinematics(
            x, y, z,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            allow_pitch_relax=allow_pitch_relax,
            limits=self.limits,
            signs=self.signs,
            dims=self.dims,
        )
        targets = dict(sol["targets"])
        if gripper is not None:
            targets["gripper"] = float(gripper)
        self._record(
            "move_ee",
            xyz_mm=(round(x, 1), round(y, 1), round(z, 1)),
            pitch_used_deg=sol["pitch_used_deg"],
            fk_error_mm=sol["fk_error_mm"],
        )
        self._unfold(targets)
        self.move_joints(targets, duration=duration, wait=wait)
        return sol

    def hover(
        self,
        x: float,
        y: float,
        z: float | None = None,
        pitch_deg: float | None = None,
        roll_deg: float = 0.0,
        gripper: float | None = None,
        duration: float = 1.5,
    ) -> dict:
        """Move gripper to a safe hover height above (x, y) mm."""
        if z is None:
            z = float(self.dims["hover_z_mm"])
        if pitch_deg is None:
            pitch_deg = float(self.dims["grasp_pitch_deg"])
        return self.move_ee(x, y, z, pitch_deg=pitch_deg, roll_deg=roll_deg, gripper=gripper, duration=duration)

    def open_gripper(self, value: float | None = None, duration: float = 0.5) -> dict:
        if value is None:
            value = float(self.dims["gripper_open"])
        travel = abs(value - self.live_joints().get("gripper", value))
        return self.move_joints({"gripper": value}, duration=max(duration, travel / OPEN_SPEED_PCT_S), wait=True)

    def close_gripper(self, value: float | None = None, duration: float = 0.7) -> dict:
        if value is None:
            value = float(self.dims["gripper_close"])
        return self.move_joints({"gripper": value}, duration=duration, wait=True)

    def gripper_load_pct(self) -> float | None:
        """Read the gripper's live load (0-100%), or None when unavailable."""
        try:
            t = self._get("/api/telemetry", timeout=2.0)
            g = (t.get("joints") or {}).get("gripper") or {}
            v = g.get("load_pct")
            return abs(float(v)) if v is not None else None
        except Exception:  # noqa: BLE001
            return None

    def close_gripper_force_limited(self, threshold_pct: float | None = None, close_val: float | None = None,
                                    squeeze_pct: float | None = None) -> dict:
        """Close in one motion until the gripper load reaches `threshold_pct`.

        A stiff object stops the jaws on the way. The soft fins bend around others and
        meet with little load, so once closed they squeeze on: until the threshold when
        the load shows an object, else gently to SQUEEZE_PCT, as they may be empty or
        around a light object. Only then can is_holding tell which. `squeeze_pct` sets
        the load to squeeze to in any case.
        """
        threshold = float(self.dims["gripper_load_threshold_pct"]) if threshold_pct is None else float(threshold_pct)
        if close_val is None:
            close_val = float(self.dims["gripper_close"])
        if self.dry_run:
            self.close_gripper(value=close_val)
            self._record("close_force_limited", threshold_pct=threshold, load_pct=0.0, gripper_pos=close_val,
                         holding=True)
            return {"gripper_pos": close_val, "load_pct": 0.0, "holding": True}

        travel = max(0.0, self.live_joints()["gripper"] - close_val)
        self._send_go({"gripper": close_val}, duration=travel / GRIP_SPEED_PCT_S, wait=True, stop_load_pct=threshold)
        stopped_at = self._get("/api/state").get("load_stop_pct")
        closed_load = self._settled_load()
        if stopped_at is None:
            if squeeze_pct is None:
                loaded = closed_load >= float(self.dims["gripper_hold_load_pct"])
                squeeze_pct = threshold if loaded else SQUEEZE_PCT
            end = self.limits["gripper"][0]
            self._send_go({"gripper": end}, duration=(close_val - end) / SQUEEZE_SPEED_PCT_S, wait=True,
                          stop_load_pct=squeeze_pct)
            stopped_at = self._get("/api/state").get("load_stop_pct")
        holding, load, gap = self.is_holding()
        live_pos = round(self.live_joints()["gripper"], 2)
        self._record("close_force_limited", threshold_pct=threshold, stopped_at_pct=stopped_at,
                     closed_load_pct=closed_load, load_pct=load, gap_px=gap, gripper_pos=live_pos, holding=holding)
        return {"gripper_pos": live_pos, "load_pct": load, "holding": holding}

    def fingertip_gap(self) -> float | None:
        """Gap between the fingertips seen by the gripper camera; None when it cannot tell."""
        resp = requests.get(f"{self.url}/api/vision/gripper.jpg", timeout=10.0)
        if resp.status_code == 503:  # the camera is offline
            return None
        resp.raise_for_status()
        return fingertip_gap_px(cv2.imdecode(np.frombuffer(resp.content, np.uint8), cv2.IMREAD_COLOR))

    def _settled_load(self) -> float:
        """Gripper load (%) once it has settled after the last move."""
        time.sleep(0.35)
        reads = [v for v in (self.gripper_load_pct() for _ in range(3)) if v is not None]
        if not reads:
            raise MotionAborted("gripper load unreadable; cannot tell whether an object is held")
        return sorted(reads)[len(reads) // 2]

    def is_holding(self) -> tuple[bool, float, float | None]:
        """Whether something is between the squeezed jaws, the settled load, and the fingertip gap.

        A small or light object barely loads the soft fins. When the load is low, jaws
        stopped well open tell, and else the gripper camera decides by the gap; without
        its picture the object counts as not held.
        """
        load = self._settled_load()
        if load >= float(self.dims["gripper_hold_load_pct"]):
            return True, load, None
        if load >= HELD_OPEN_LOAD_PCT and self.live_joints()["gripper"] >= HELD_OPEN_PCT:
            return True, load, None
        gap = self.fingertip_gap()
        return gap is not None and gap >= HELD_GAP_PX, load, gap

    def _aim(self, x: float, y: float) -> tuple[float, float]:
        """Where to send the TCP so that it ends up at (x, y) as the overhead camera sees it.

        The arm ends up a constant `aim_offset_mm` beside where it is sent (measured from
        logged targets and landings of low objects, which the camera sees undistorted).
        """
        dx, dy = self.dims["aim_offset_mm"]
        return x - dx, y - dy

    def pick(
        self,
        x: float,
        y: float,
        z_grasp: float | None = None,
        z_hover: float | None = None,
        pitch_deg: float | None = None,
        open_val: float | None = None,
        close_val: float | None = None,
        width_mm: float | None = None,
        closing_axis_deg: float | None = None,
        squeeze_pct: float | None = None,
    ) -> dict:
        """Pick the object centred at (x, y): hover open -> descend -> force-limited close -> lift.

        The TCP sits between the parallel jaws, so it goes on the centre (wrist rolled
        to `closing_axis_deg` when given) and, unless `open_val` is given, the jaws
        open only to `width_mm + 2 * grasp_clearance_mm`. Unknown width: they open
        as far as the gripper allows.

        With `squeeze_pct` (see close_gripper_force_limited) the load does not decide
        whether the object is held: it is treated as held, and the caller has to look.
        """
        if z_grasp is None:
            z_grasp = float(self.dims["grasp_z_mm"])
        if z_hover is None:
            z_hover = float(self.dims["hover_z_mm"])
        if pitch_deg is None:
            pitch_deg = float(self.dims["grasp_pitch_deg"])
        if close_val is None:
            close_val = float(self.dims["gripper_close"])

        if z_hover <= z_grasp:
            raise ValueError(f"z_hover ({z_hover}) must be above z_grasp ({z_grasp})")
        clearance = float(self.dims["grasp_clearance_mm"])
        if width_mm is None:
            width_mm = float(self.dims["gripper_max_span_mm"]) - 2.0 * clearance
        if open_val is None:
            open_val = gripper_pct_for_gap(width_mm + 2.0 * clearance, self.dims)
        g = plan_grasp(*self._aim(x, y), z_grasp + FIN_TIP_BELOW_TCP_MM, pitch_deg, closing_axis_deg=closing_axis_deg,
                       limits=self.limits, signs=self.signs, dims=self.dims)
        tx, ty = g["tip_xy"]
        roll = g["roll_deg"]
        z_tip = tip_z_for_fingertip(tx, ty, z_grasp, pitch_deg, roll, open_val,
                                    limits=self.limits, signs=self.signs, dims=self.dims)
        self._record("pick", x=x, y=y, z_grasp=z_grasp, z_tip=z_tip, z_hover=z_hover, pitch_deg=pitch_deg,
                     width_mm=round(width_mm, 1), open_val=open_val, **g)
        path = self._vertical_path(tx, ty, z_hover, z_tip, pitch_deg, roll)
        self._go_above(path, gripper=open_val)
        self._descend(path)
        holding = self.close_gripper_force_limited(close_val=close_val, squeeze_pct=squeeze_pct)["holding"]
        self._follow(path[::-1], lifting=True)
        if not self.dry_run:
            # The object can slip out during the lift, and on the mat the tips may drag
            # apart, so the reading up here decides.
            holding, load, gap = self.is_holding()
            self._record("hold_check", holding=holding, load_pct=load, gap_px=gap)
        self.held = {"width_mm": width_mm, "closing_deg": g["closing_deg"]}
        if not holding and squeeze_pct is None:
            self.held = None
        return {"holding": holding, "grasp_plan": g}

    def _vertical_path(self, tx: float, ty: float, z_top: float, z_low: float, pitch_deg: float,
                       roll: float) -> list[dict[str, float]]:
        """Joint waypoints straight down from z_top to z_low (follow it reversed to go up).

        The steepest reachable pitch grows towards the table, so it is blended from the
        one at the top to the one at the bottom instead of jumping on the way.
        """
        def solve(z: float, pitch: float, relax: bool) -> dict:
            return inverse_kinematics(tx, ty, z, pitch_deg=pitch, roll_deg=roll, allow_pitch_relax=relax,
                                      limits=self.limits, signs=self.signs, dims=self.dims)

        top, low = solve(z_top, pitch_deg, True), solve(z_low, pitch_deg, True)
        steps = max(1, math.ceil((z_top - z_low) / PATH_STEP_MM))
        between = []
        for i in range(1, steps):
            f = i / steps
            pitch = top["pitch_used_deg"] + (low["pitch_used_deg"] - top["pitch_used_deg"]) * f
            between.append(solve(z_top + (z_low - z_top) * f, pitch, False)["targets"])
        return [dict(top["targets"]), *between, dict(low["targets"])]

    def _go_above(self, path: list[dict[str, float]], gripper: float | None = None) -> None:
        """Move to the top of a vertical path."""
        targets = dict(path[0]) if gripper is None else {**path[0], "gripper": float(gripper)}
        self._unfold(targets)
        self.move_joints(targets, duration=1.5)

    def _descend(self, path: list[dict[str, float]]) -> None:
        """Follow a vertical path down; lift again when the arm cannot be held up."""
        try:
            self._follow(path)
        except MotionAborted as exc:
            if str(exc).startswith("DroopError"):
                self.move_joints(path[0])
            raise

    def _follow(self, path: list[dict[str, float]], lifting: bool = False) -> None:
        """Follow joint waypoints in one motion; the console corrects droop on the way."""
        self._guard()
        if self.dry_run:
            self._sim_joints.update(path[-1])
            self._record("path", points=len(path), to=dict(path[-1]))
            return
        scale = float(self.dims["motion_duration_scale"])
        if lifting:
            scale = max(MIN_LIFT_SCALE, scale)
        self._post("/api/path", {"points": path, "duration": PATH_SECONDS * scale,
                                 "max_speed_deg_s": min(MAX_JOINT_SPEED_DEG_S / scale,
                                                        LOADED_SPEED_LIMITS["shoulder_lift"])})
        entry = self._record("path", points=len(path), to=dict(path[-1]))
        entry["peak_load_pct"] = self._wait_watching_load(timeout=20.0 * max(1.0, scale))
        want = forward_kinematics(path[-1], signs=self.signs, dims=self.dims)
        got = self.current_pose_mm()
        entry["error_mm"] = [round(got[k] - want[k], 1) for k in ("x", "y", "z")]

    def place(
        self,
        x: float,
        y: float,
        z_drop: float | None = None,
        z_hover: float | None = None,
        pitch_deg: float | None = None,
        open_val: float | None = None,
    ) -> dict:
        """Put the held object's centre on (x, y): hover -> descend -> release -> lift.

        The object is held centred between the jaws, so the TCP goes on the target,
        with the jaws on the same closing axis as at pick. Without an explicit
        `open_val`, the jaws open only `gripper_release_pct` past their current
        (holding) position, slowly.
        """
        if z_drop is None:
            z_drop = float(self.dims["drop_z_mm"])
        if z_hover is None:
            z_hover = float(self.dims["hover_z_mm"])
        if pitch_deg is None:
            pitch_deg = float(self.dims["grasp_pitch_deg"])
        if z_hover <= z_drop:
            raise ValueError(f"z_hover ({z_hover}) must be above z_drop ({z_drop})")
        closing = self.held["closing_deg"] if self.held is not None else None
        g = plan_grasp(*self._aim(x, y), z_drop + FIN_TIP_BELOW_TCP_MM, pitch_deg, closing_axis_deg=closing,
                       limits=self.limits, signs=self.signs, dims=self.dims)
        tx, ty = g["tip_xy"]
        roll = g["roll_deg"]
        held = self.live_joints().get("gripper", float(self.dims["gripper_close"]))
        z_tip = tip_z_for_fingertip(tx, ty, z_drop, pitch_deg, roll, held,
                                    limits=self.limits, signs=self.signs, dims=self.dims)
        self._record("place", x=x, y=y, z_drop=z_drop, z_tip=z_tip, z_hover=z_hover, pitch_deg=pitch_deg, **g)
        path = self._vertical_path(tx, ty, z_hover, z_tip, pitch_deg, roll)
        self._go_above(path)
        self._descend(path)
        if open_val is None:
            # Open past the holding position, and at least far enough that the fins,
            # whose gripping faces splay ~10 mm outward toward their roots, clear the
            # object's top edges before the arm lifts.
            open_val = held + float(self.dims["gripper_release_pct"])
            if self.held is not None:
                clear_gap = self.held["width_mm"] + 4.0 * float(self.dims["grasp_clearance_mm"])
                open_val = max(open_val, gripper_pct_for_gap(clear_gap, self.dims))
            open_val = min(float(self.dims["gripper_open"]), open_val)
        self.open_gripper(value=open_val, duration=1.0)
        self.held = None
        self._follow(path[::-1], lifting=True)
        return {"grasp_plan": g}

    def _fold_seconds(self, cur: dict[str, float], lift: float) -> float:
        """Least move duration for folding the shoulder from `cur` back to `lift`."""
        pose = forward_kinematics(cur, signs=self.signs, dims=self.dims)
        shoulder = pose["joints_xyz"]["shoulder_lift"]
        if math.hypot(pose["x"] - shoulder[0], pose["y"] - shoulder[1]) <= FAR_LEVER_MM:
            return 0.0
        # _send_go multiplies durations by this scale; the limit holds without it.
        scale = float(self.dims["motion_duration_scale"])
        return abs(cur["shoulder_lift"] - lift) / FAR_FOLD_SPEED_DEG_S / scale

    def home(self, duration: float = 2.0, keep_gripper: bool = False) -> dict:
        """Move to the Home preset from config/arm.json and wait until idle.

        `keep_gripper=True` leaves the jaws where they are: the preset closes them
        fully, which would crush a held object and stall the gripper servo. While an
        object is held, the elbow also stays raised until the fingertips are
        CARRY_MIN_Z_MM up: the preset leaves them ~15 mm above the table, which
        pushes a hanging object into it.
        """
        home_pose = dict(self.cfg["presets"]["Home"])
        if keep_gripper:
            home_pose.pop("gripper", None)
        if keep_gripper and self.held is not None:
            grip = self.live_joints().get("gripper", float(self.dims["gripper_close"]))
            pose = self._clamp_targets(home_pose)
            while (lowest_gripper_z(pose, grip, self.signs, self.dims) < CARRY_MIN_Z_MM
                   and pose["elbow_flex"] > 0.0):
                pose["elbow_flex"] -= 1.0
            home_pose["elbow_flex"] = round(pose["elbow_flex"], 2)
        self._record("home", duration=duration, keep_gripper=keep_gripper, elbow_flex=home_pose.get("elbow_flex"))
        cur = self.live_joints()
        if cur.get("shoulder_lift", 0.0) > FOLDED_LIFT_DEG:
            # The way out in reverse (_unfold): fold up high, then lower over the base.
            self.move_joints({"shoulder_lift": home_pose["shoulder_lift"], "wrist_flex": RAISED_WRIST_DEG,
                              "elbow_flex": min(float(home_pose["elbow_flex"]), RAISED_ELBOW_DEG)},
                             duration=max(duration, self._fold_seconds(cur, home_pose["shoulder_lift"])))
        return self.move_joints(home_pose, duration=duration, wait=True)

    def observe(self, duration: float = 1.5) -> dict:
        """Clear the overhead camera's view: Home, then raise the forearm and pull the
        gripper back over the base (`observe_pose`). Jaws keep their state.

        Routed through Home so the arm never swings from a table pose straight up
        under the camera; leave with home(keep_gripper=True). A held object is pulled
        back less: its rear end would come within 1 cm of the arm's base.
        """
        self.home(keep_gripper=True)
        self._record("observe", duration=duration)
        pose = dict(self.dims["observe_pose"])
        if self.held is not None:
            pose["wrist_flex"] = min(float(pose["wrist_flex"]), CARRY_OBSERVE_WRIST_DEG)
        return self.move_joints(pose, duration=duration, wait=True)

    def safe_release(self) -> dict:
        """Move to Home, wait for moving=False, then release (AGENTS.md).

        The console's release lowers the gripper to the table before the torque goes.
        """
        self.home(duration=2.0, keep_gripper=True)
        self.wait_idle(timeout=15.0)
        if self.dry_run:
            self._sim_torque = False
            return self._record("relax")
        res = self._post("/api/relax", timeout=20.0)
        self._record("relax")
        return res

    def stop(self) -> dict:
        """Immediate stop (never delayed)."""
        if self.dry_run:
            return self._record("stop")
        res = self._post("/api/stop")
        self._record("stop")
        return res

    def run_replay(self, name: str, speed: float = 1.0, wait: bool = True) -> dict:
        """Validate a named replay in config/replays.json and play it."""
        replays = load_replays()
        names = [r.get("name") for r in replays]
        if name not in names:
            raise ValueError(f"unknown replay '{name}'; available: {names}")
        self._guard()
        if self.dry_run:
            return self._record("replay", name=name, speed=speed)
        res = self._post("/api/replays/play", {"name": name, "speed": float(speed), "loop": False})
        self._record("replay", name=name, speed=speed)
        if wait:
            self.wait_idle(timeout=60.0)
        return res


def run_selftest(url: str) -> int:
    """Run dry-run self-tests verifying primitives, Home-before-relax, and IK rejections."""
    arm = ArmPrimitives(url=url, dry_run=True)

    arm.hover(200.0, 0.0, z=70.0)
    arm.pick(180.0, 80.0, z_grasp=20.0, z_hover=80.0)
    arm.place(200.0, -80.0, z_drop=25.0, z_hover=80.0)
    arm.run_replay("DUM-E: Excited Wave")
    arm.safe_release()

    actions = [h["action"] for h in arm.history]
    relax_idx = actions.index("relax")
    home_indices = [i for i, a in enumerate(actions) if a == "home"]
    assert home_indices and home_indices[-1] < relax_idx, f"home must precede relax: {actions}"
    assert actions[relax_idx - 1] == "go", f"expected Home /api/go right before relax: {actions}"

    for bad in [(200.0, 0.0, -10.0), (500.0, 0.0, 80.0)]:
        try:
            arm.hover(*bad)
        except IKError as exc:
            print(f"Rejected unsafe target {bad}: {exc}")
        else:
            raise AssertionError(f"Expected IKError for {bad}")

    print(f"Recorded {len(arm.history)} dry-run history entries:")
    for i, item in enumerate(arm.history, 1):
        print(f"  {i:2d}. {item['action']} -> { {k: v for k, v in item.items() if k not in ('action', 'dry_run')} }")

    print("\nPRIMITIVES SELFTEST PASSED")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="SO-101 safe motion primitives CLI.")
    parser.add_argument("--url", default="http://127.0.0.1:8765", help="Web console base URL")
    parser.add_argument("--dry-run", action="store_true", help="Plan and validate without moving servos")

    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest", help="Run dry-run primitive suite")

    p_ik = sub.add_parser("ik", help="Solve IK only")
    p_ik.add_argument("x", type=float)
    p_ik.add_argument("y", type=float)
    p_ik.add_argument("z", type=float)
    p_ik.add_argument("--pitch", type=float, default=-90.0)
    p_ik.add_argument("--roll", type=float, default=0.0)

    p_hov = sub.add_parser("hover", help="Hover above (x, y, z) mm")
    p_hov.add_argument("x", type=float)
    p_hov.add_argument("y", type=float)
    p_hov.add_argument("--z", type=float, default=70.0)

    p_pick = sub.add_parser("pick", help="Pick at (x, y) mm")
    p_pick.add_argument("x", type=float)
    p_pick.add_argument("y", type=float)
    p_pick.add_argument("--z-grasp", type=float, default=20.0)
    p_pick.add_argument("--z-hover", type=float, default=80.0)

    p_place = sub.add_parser("place", help="Place at (x, y) mm")
    p_place.add_argument("x", type=float)
    p_place.add_argument("y", type=float)
    p_place.add_argument("--z-drop", type=float, default=25.0)
    p_place.add_argument("--z-hover", type=float, default=80.0)

    sub.add_parser("home", help="Move to Home pose")
    sub.add_parser("release", help="Move to Home, wait, then disable torque")

    p_rep = sub.add_parser("replay", help="Play a named replay from config/replays.json")
    p_rep.add_argument("name")

    args = parser.parse_args()
    if args.cmd == "selftest":
        return run_selftest(args.url)

    arm = ArmPrimitives(url=args.url, dry_run=args.dry_run)
    if args.cmd == "ik":
        sol = inverse_kinematics(args.x, args.y, args.z, pitch_deg=args.pitch, roll_deg=args.roll)
        print(json.dumps(sol, indent=2))
    elif args.cmd == "hover":
        sol = arm.hover(args.x, args.y, z=args.z)
        print(json.dumps(sol, indent=2))
    elif args.cmd == "pick":
        res = arm.pick(args.x, args.y, z_grasp=args.z_grasp, z_hover=args.z_hover)
        print(json.dumps(res, indent=2))
    elif args.cmd == "place":
        res = arm.place(args.x, args.y, z_drop=args.z_drop, z_hover=args.z_hover)
        print(json.dumps(res, indent=2))
    elif args.cmd == "home":
        arm.home()
    elif args.cmd == "release":
        arm.safe_release()
    elif args.cmd == "replay":
        arm.run_replay(args.name)

    if args.dry_run:
        print(json.dumps(arm.history, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
