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

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_config import load_config, load_replays  # noqa: E402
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
# Largest sideways and downward correction for the measured tip error (see _descend).
MAX_SAG_CORRECTION_MM = 15.0
# Largest upward correction. The arm droops 5-18 mm on the way down and up to 33 mm when it
# lifts at 250 mm reach; aiming too high is safe, too low presses on the table.
MAX_SAG_LIFT_MM = 40.0
# _descend pauses this far above the final target to measure the error in free air.
PRE_CONTACT_MM = 8.0
# _descend repeats its last move once when it ends further than this from the target height.
HEIGHT_TOL_MM = 1.5
# Height between the stops at which _descend re-measures the error on the way down.
DESCEND_STEP_MM = 25.0
# The elbow-centering step before a big shoulder_lift drop keeps the gripper this high.
ELBOW_CENTER_MIN_Z_MM = 40.0
# From a folded pose (shoulder_lift below this) the gripper is raised to this elbow/wrist
# pose, then turned and opened up there, before it reaches out (see _unfold).
FOLDED_LIFT_DEG = -70.0
RAISED_ELBOW_DEG = 80.0
RAISED_WRIST_DEG = 16.0
# Gripper height kept at Home while an object is held (see home()).
CARRY_MIN_Z_MM = 60.0
# Largest wrist_flex at the observe pose while an object is held (see observe()).
CARRY_OBSERVE_WRIST_DEG = 75.0
SETTLE_S = 0.3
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
        # Tip error (mm) that _descend and _ascend add to their targets.
        self._corr = [0.0, 0.0, 0.0]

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
                 settle_s: float = SETTLE_S) -> dict:
        self._guard()
        if self.dry_run:
            self._sim_joints.update(targets)
            self._sim_torque = True
            return self._record("go", targets=dict(targets), duration=duration)
        duration = duration * float(self.dims["motion_duration_scale"])
        res = self._post("/api/go", {"targets": targets, "duration": duration})
        entry = self._record("go", targets=dict(targets), duration=duration)
        if wait:
            entry["peak_load_pct"] = self._wait_watching_load(timeout=max(10.0, duration + 10.0))
            if settle_s > 0:
                time.sleep(settle_s)
            entry["status"] = self._check_achieved(self._get("/api/state"), targets)
        return res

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
                return peaks
            time.sleep(0.1)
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
        return self.move_joints({"gripper": value}, duration=duration, wait=True)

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

    def close_gripper_force_limited(self, threshold_pct: float | None = None, close_val: float | None = None) -> dict:
        """Close in small steps until the gripper load reaches `threshold_pct`.

        The goal never runs far ahead of the jaws, so the grip settles near the
        threshold instead of stalling the servo. `holding` is judged by the settled
        load alone (`gripper_hold_load_pct`): jaws that meet empty read only friction.
        """
        threshold = float(self.dims["gripper_load_threshold_pct"]) if threshold_pct is None else float(threshold_pct)
        if close_val is None:
            close_val = float(self.dims["gripper_close"])
        if self.dry_run:
            self.close_gripper(value=close_val)
            self._record("close_force_limited", threshold_pct=threshold, load_pct=0.0, gripper_pos=close_val,
                         holding=True)
            return {"gripper_pos": close_val, "load_pct": 0.0, "holding": True}

        step = float(self.dims["gripper_close_step_pct"])
        goal = self.live_joints()["gripper"]
        trace: list[tuple[float, float | None]] = []
        while goal > close_val:
            goal = max(close_val, goal - step)
            self._send_go({"gripper": round(goal, 2)}, duration=0.06, wait=True, settle_s=0.05)
            load = self.gripper_load_pct()
            trace.append((round(goal, 1), load))
            if load is not None and load >= threshold:
                break
        holding, load = self.is_holding()
        live_pos = self.live_joints().get("gripper", goal)
        self._record("close_force_limited", threshold_pct=threshold, load_pct=load, gripper_pos=round(goal, 2),
                     live_pos=round(live_pos, 2), holding=holding, trace=trace)
        return {"gripper_pos": round(goal, 2), "load_pct": load, "holding": holding}

    def is_holding(self) -> tuple[bool, float]:
        """Whether the settled gripper load says something is between the jaws."""
        time.sleep(0.35)  # let the load settle after the last move
        reads = [v for v in (self.gripper_load_pct() for _ in range(3)) if v is not None]
        if not reads:
            raise MotionAborted("gripper load unreadable; cannot tell whether an object is held")
        load = sorted(reads)[len(reads) // 2]
        return load >= float(self.dims["gripper_hold_load_pct"]), load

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
    ) -> dict:
        """Pick the object centred at (x, y): hover open -> descend -> force-limited close -> lift.

        The TCP sits between the parallel jaws, so it goes on the centre (wrist rolled
        to `closing_axis_deg` when given) and, unless `open_val` is given, the jaws
        open only to `width_mm + 2 * grasp_clearance_mm`. Unknown width: they open
        as far as the gripper allows.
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
        g = plan_grasp(x, y, z_grasp + FIN_TIP_BELOW_TCP_MM, pitch_deg, closing_axis_deg=closing_axis_deg,
                       limits=self.limits, signs=self.signs, dims=self.dims)
        tx, ty = g["tip_xy"]
        roll = g["roll_deg"]
        z_tip = tip_z_for_fingertip(tx, ty, z_grasp, pitch_deg, roll, open_val,
                                    limits=self.limits, signs=self.signs, dims=self.dims)
        self._record("pick", x=x, y=y, z_grasp=z_grasp, z_tip=z_tip, z_hover=z_hover, pitch_deg=pitch_deg,
                     width_mm=round(width_mm, 1), open_val=open_val, **g)
        sol_hover = self.hover(tx, ty, z=z_hover, pitch_deg=pitch_deg, roll_deg=roll, gripper=open_val, duration=1.5)
        sol_grasp = self._descend(tx, ty, z_hover, z_tip, pitch_deg, roll, gripper=open_val)
        holding = self.close_gripper_force_limited(close_val=close_val)["holding"]
        self._ascend(tx, ty, z_tip, z_hover, pitch_deg, roll)
        if holding and not self.dry_run:
            # The object can slip out during the lift; the load drops when it does.
            holding, load = self.is_holding()
            self._record("hold_check", holding=holding, load_pct=load)
        self.held = {"width_mm": width_mm, "closing_deg": g["closing_deg"]} if holding else None
        return {"hover": sol_hover, "grasp": sol_grasp, "holding": holding, "grasp_plan": g}

    def _descend(self, tx: float, ty: float, z_hover: float, z_tip: float, pitch_deg: float,
                 roll: float, gripper: float | None = None) -> dict:
        """Descend from the hover to z_tip, correcting the servos' steady-state error.

        At long reach the arm settles up to ~15 mm short of its commanded tip position
        (gravity against the shoulder/elbow position loops): sideways that is more than
        the clearance between a fin and the object, and downwards it drives the fingers,
        or a held object, into the table. So the tip error is measured from the live
        joints at the hover, where the arm already is, then at stops every
        DESCEND_STEP_MM and twice PRE_CONTACT_MM above the target. Each move carries the
        latest correction, capped at MAX_SAG_LIFT_MM upwards and MAX_SAG_CORRECTION_MM
        otherwise. If the upward cap is reached just above the target, the arm droops more
        than can be corrected: it lifts again and MotionAborted is raised rather than going
        down too low. A last check at the bottom repeats the move once when the height is
        still off, so that a held object is set down rather than dropped.
        """
        pre_z = z_tip + PRE_CONTACT_MM
        steps = max(1, math.ceil((z_hover - pre_z) / DESCEND_STEP_MM))
        levels = [z_hover + (pre_z - z_hover) * i / steps for i in range(1, steps + 1)]
        self._corr = [0.0, 0.0, 0.0]
        self._measure_error(tx, ty, z_hover)
        for z in [*levels, pre_z]:
            self._corrected_move(tx, ty, z, pitch_deg, roll, gripper)
        self._record("sag_correction", mm=[round(c, 2) for c in self._corr])
        if self._corr[2] >= MAX_SAG_LIFT_MM:
            self._ascend(tx, ty, z_tip, z_hover, pitch_deg, roll)
            raise MotionAborted(f"the arm droops more than the {MAX_SAG_LIFT_MM:.0f} mm that can be corrected; "
                                "lifted again instead of going down")
        for _ in range(2):
            sol, off = self._corrected_move(tx, ty, z_tip, pitch_deg, roll, gripper)
            if self.dry_run or abs(off) <= HEIGHT_TOL_MM:
                break
        return sol

    def _ascend(self, tx: float, ty: float, z_tip: float, z_hover: float, pitch_deg: float, roll: float) -> dict:
        """Lift straight up from where _descend ended, still correcting the error.

        One move to the hover tilts the gripper and drifts sideways by several mm on the
        way, and the droop reverses as the lift starts: the open fins then knock the
        object that was just set down.
        """
        first = min(z_hover, z_tip + PRE_CONTACT_MM)
        steps = max(1, math.ceil((z_hover - first) / DESCEND_STEP_MM))
        for i in range(steps + 1):
            sol, _ = self._corrected_move(tx, ty, first + (z_hover - first) * i / steps, pitch_deg, roll, None)
        return sol

    def _corrected_move(self, tx: float, ty: float, z: float, pitch_deg: float, roll: float,
                        gripper: float | None) -> tuple[dict, float]:
        """Move the tip to (tx, ty, z) with the current correction, then update it."""
        cx, cy, cz = self._corr
        sol = self.move_ee(tx + cx, ty + cy, z + cz, pitch_deg=pitch_deg, roll_deg=roll,
                           gripper=gripper, duration=0.8)
        return sol, self._measure_error(tx, ty, z)

    def _measure_error(self, tx: float, ty: float, z: float) -> float:
        """Add the live tip error to the correction; return the height error (mm)."""
        if self.dry_run:
            return 0.0  # nothing moves, so the live pose says nothing about this target
        fk = self.current_pose_mm()
        caps = (MAX_SAG_CORRECTION_MM, MAX_SAG_CORRECTION_MM, MAX_SAG_LIFT_MM)
        self._corr = [max(-MAX_SAG_CORRECTION_MM, min(cap, k + c - a))
                      for cap, k, c, a in zip(caps, self._corr, (tx, ty, z), (fk["x"], fk["y"], fk["z"]))]
        return fk["z"] - z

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
        g = plan_grasp(x, y, z_drop + FIN_TIP_BELOW_TCP_MM, pitch_deg, closing_axis_deg=closing,
                       limits=self.limits, signs=self.signs, dims=self.dims)
        tx, ty = g["tip_xy"]
        roll = g["roll_deg"]
        held = self.live_joints().get("gripper", float(self.dims["gripper_close"]))
        z_tip = tip_z_for_fingertip(tx, ty, z_drop, pitch_deg, roll, held,
                                    limits=self.limits, signs=self.signs, dims=self.dims)
        self._record("place", x=x, y=y, z_drop=z_drop, z_tip=z_tip, z_hover=z_hover, pitch_deg=pitch_deg, **g)
        sol_hover = self.hover(tx, ty, z=z_hover, pitch_deg=pitch_deg, roll_deg=roll, duration=1.5)
        sol_drop = self._descend(tx, ty, z_hover, z_tip, pitch_deg, roll)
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
        self._ascend(tx, ty, z_tip, z_hover, pitch_deg, roll)
        return {"hover": sol_hover, "drop": sol_drop, "grasp_plan": g}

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
        if self.live_joints().get("shoulder_lift", 0.0) > FOLDED_LIFT_DEG:
            # The way out in reverse (_unfold): fold up high, then lower over the base.
            self.move_joints({"shoulder_lift": home_pose["shoulder_lift"], "wrist_flex": RAISED_WRIST_DEG,
                              "elbow_flex": min(float(home_pose["elbow_flex"]), RAISED_ELBOW_DEG)}, duration=duration)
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
