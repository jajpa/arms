#!/usr/bin/env python3
"""Safe high-level motion primitives for the SO-101 arm via arm_webapp.py."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_config import load_config, load_replays  # noqa: E402
from kinematics import (  # noqa: E402
    BODY_JOINTS,
    IKError,
    forward_kinematics,
    inverse_kinematics,
    load_dims,
    load_limits,
    load_signs,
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
SETTLE_S = 0.3


class ArmPrimitives:
    """High-level Cartesian and replay primitives backed by the running web console."""

    def __init__(self, url: str = "http://127.0.0.1:8765", dry_run: bool = False):
        self.url = url.rstrip("/")
        self.dry_run = dry_run
        self.cfg = load_config()
        self.limits = load_limits(self.cfg)
        self.signs = load_signs(self.cfg)
        self.dims = load_dims(self.cfg)
        self.history: list[dict] = []
        self._sim_joints: dict[str, float] = dict(self.cfg["presets"]["Home"])
        self._sim_torque: bool = True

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

    def wait_idle(self, timeout: float = 20.0, poll_s: float = 0.15) -> dict:
        """Wait until both /api/go moves and /api/replays/play finish."""
        if self.dry_run:
            return self.state()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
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

    def _send_go(self, targets: dict[str, float], duration: float, wait: bool) -> dict:
        if self.dry_run:
            self._sim_joints.update(targets)
            self._sim_torque = True
            return self._record("go", targets=dict(targets), duration=duration)
        res = self._post("/api/go", {"targets": targets, "duration": duration})
        entry = self._record("go", targets=dict(targets), duration=duration)
        if wait:
            self.wait_idle(timeout=max(10.0, duration + 10.0))
            if SETTLE_S > 0:
                time.sleep(SETTLE_S)
            entry["status"] = self._check_achieved(self._get("/api/state"), targets)
        return res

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
            self._record("safety_elbow_center", from_elbow=cur_elbow, to_elbow=safe_elbow)
            self._send_go({"elbow_flex": safe_elbow}, duration=0.8, wait=True)

        return self._send_go(clamped, duration=duration, wait=wait)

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
            z = float(self.dims.get("hover_z_mm", 80.0))
        if pitch_deg is None:
            pitch_deg = float(self.dims.get("grasp_pitch_deg", -102.0))
        return self.move_ee(x, y, z, pitch_deg=pitch_deg, roll_deg=roll_deg, gripper=gripper, duration=duration)

    def open_gripper(self, value: float | None = None, duration: float = 0.5) -> dict:
        if value is None:
            value = float(self.dims.get("gripper_open", 92.0))
        return self.move_joints({"gripper": value}, duration=duration, wait=True)

    def close_gripper(self, value: float | None = None, duration: float = 0.7) -> dict:
        if value is None:
            value = float(self.dims.get("gripper_close", 0.0))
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
        """Close the gripper, then loosen very gently until the load drops to ~zero.

        Closing fully onto an object stalls the servo and overheats it. When the
        load exceeds `threshold_pct`, the jaws are opened `loosen_step` at a time
        (0.1 by default), checking the load after each step, until the load falls
        to ~zero (the object is just released). Then the jaws are closed back by
        `reverse` (0.5 by default) so they re-grapple with a light grip.
        """
        threshold = float(self.dims.get("gripper_load_threshold_pct", 20.0)) if threshold_pct is None else float(threshold_pct)
        if close_val is None:
            close_val = float(self.dims.get("gripper_close", 0.0))
        loosen_step = float(self.dims.get("gripper_loosen_step_pct", 0.1))
        reverse = float(self.dims.get("gripper_regrasp_reverse_pct", 0.5))
        zero_load = float(self.dims.get("gripper_zero_load_pct", 1.0))

        self.close_gripper(value=close_val, duration=0.7)
        if self.dry_run:
            return {"gripper_pos": close_val, "load_pct": 0.0, "backed_off": False}

        time.sleep(0.35)  # let the stall load register
        load = self.gripper_load_pct()
        pos = self.live_joints().get("gripper", close_val)
        loosened = False
        if load is not None and load > threshold:
            # Loosen very slowly, checking the load each step, until it drops to ~zero.
            for _ in range(200):
                pos = min(100.0, pos + loosen_step)
                self.move_joints({"gripper": round(pos, 2)}, duration=0.05, wait=True)
                time.sleep(0.05)
                load = self.gripper_load_pct()
                loosened = True
                if load is None or load <= zero_load:
                    break
            # Reverse slightly so the jaws re-grapple the object.
            pos = max(close_val, pos - reverse)
            self.move_joints({"gripper": round(pos, 2)}, duration=0.1, wait=True)
            time.sleep(0.1)
            load = self.gripper_load_pct()
        self._record("close_force_limited", threshold_pct=threshold, load_pct=load, gripper_pos=round(pos, 2), loosened=loosened)
        return {"gripper_pos": round(pos, 2), "load_pct": load, "backed_off": loosened}

    def pick(
        self,
        x: float,
        y: float,
        z_grasp: float | None = None,
        z_hover: float | None = None,
        pitch_deg: float | None = None,
        roll_deg: float = 0.0,
        open_val: float | None = None,
        close_val: float | None = None,
    ) -> dict:
        """Execute 4-step pick: hover open -> descend -> close -> lift."""
        if z_grasp is None:
            z_grasp = float(self.dims.get("grasp_z_mm", 2.0))
        if z_hover is None:
            z_hover = float(self.dims.get("hover_z_mm", 80.0))
        if pitch_deg is None:
            pitch_deg = float(self.dims.get("grasp_pitch_deg", -102.0))
        if open_val is None:
            open_val = float(self.dims.get("gripper_open", 92.0))
        if close_val is None:
            close_val = float(self.dims.get("gripper_close", 0.0))

        if z_hover <= z_grasp:
            raise ValueError(f"z_hover ({z_hover}) must be above z_grasp ({z_grasp})")
        self._record("pick", x=x, y=y, z_grasp=z_grasp, z_hover=z_hover, pitch_deg=pitch_deg)
        sol_hover = self.hover(x, y, z=z_hover, pitch_deg=pitch_deg, roll_deg=roll_deg, gripper=open_val, duration=1.5)
        sol_grasp = self.move_ee(x, y, z_grasp, pitch_deg=pitch_deg, roll_deg=roll_deg, duration=1.0)
        self.close_gripper(value=close_val, duration=0.7)
        if not self.dry_run:
            time.sleep(0.25)
        self.hover(x, y, z=z_hover, pitch_deg=pitch_deg, roll_deg=roll_deg, duration=1.0)
        return {"hover": sol_hover, "grasp": sol_grasp}

    def place(
        self,
        x: float,
        y: float,
        z_drop: float | None = None,
        z_hover: float | None = None,
        pitch_deg: float | None = None,
        roll_deg: float = 0.0,
        open_val: float | None = None,
    ) -> dict:
        """Execute 4-step place: hover -> descend -> open -> lift."""
        if z_drop is None:
            z_drop = float(self.dims.get("drop_z_mm", 8.0))
        if z_hover is None:
            z_hover = float(self.dims.get("hover_z_mm", 80.0))
        if pitch_deg is None:
            pitch_deg = float(self.dims.get("grasp_pitch_deg", -102.0))
        if open_val is None:
            open_val = float(self.dims.get("gripper_open", 92.0))

        if z_hover <= z_drop:
            raise ValueError(f"z_hover ({z_hover}) must be above z_drop ({z_drop})")
        self._record("place", x=x, y=y, z_drop=z_drop, z_hover=z_hover, pitch_deg=pitch_deg)
        sol_hover = self.hover(x, y, z=z_hover, pitch_deg=pitch_deg, roll_deg=roll_deg, duration=1.5)
        sol_drop = self.move_ee(x, y, z_drop, pitch_deg=pitch_deg, roll_deg=roll_deg, duration=1.0)
        self.open_gripper(value=open_val, duration=0.5)
        self.hover(x, y, z=z_hover, pitch_deg=pitch_deg, roll_deg=roll_deg, duration=1.0)
        return {"hover": sol_hover, "drop": sol_drop}

    def home(self, duration: float = 2.0) -> dict:
        """Move to the Home preset from config/arm.json and wait until idle."""
        home_pose = self.cfg["presets"]["Home"]
        self._record("home", duration=duration)
        return self.move_joints(home_pose, duration=duration, wait=True)

    def safe_release(self) -> dict:
        """Move to Home, wait for moving=False, then disable torque (AGENTS.md)."""
        self.home(duration=2.0)
        self.wait_idle(timeout=15.0)
        if self.dry_run:
            self._sim_torque = False
            return self._record("relax")
        res = self._post("/api/relax")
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
