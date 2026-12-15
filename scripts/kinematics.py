#!/usr/bin/env python3
"""Forward and inverse kinematics for the SO-101 arm using the official URDF chain."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_config import ROOT, load_config  # noqa: E402

ENCODER_MAX = 4095
BODY_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
POS_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"]

DEFAULT_URDF_SIGNS = {
    "shoulder_pan": 1,
    "shoulder_lift": 1,
    "elbow_flex": 1,
    "wrist_flex": 1,
    "wrist_roll": 1,
}

DEFAULT_DIMS = {
    "base_offset_mm": [0.0, 0.0, 0.0],
    "z_floor_mm": -5.0,
    "min_reach_mm": 60.0,
    "max_reach_mm": 420.0,
    "grasp_z_mm": 2.0,
    "drop_z_mm": 8.0,
    "hover_z_mm": 80.0,
    "grasp_pitch_deg": -97.0,
    "gripper_open": 92.0,
    "gripper_close": 0.0,
    "gripper_max_span_mm": 50.0,
    "grasp_open_margin_mm": 8.0,
    "wrist_flex_offset_deg": 0.0,
    "wrist_roll_deg": 0.0,
    "gripper_load_threshold_pct": 20.0,
    "gripper_loosen_step_pct": 0.1,
    "gripper_regrasp_reverse_pct": 1.0,
    "gripper_zero_load_pct": 1.0,
}

# Exact transform chain from TheRobotStudio/SO-ARM100 Simulation/SO101/so101_new_calib.urdf
# (xyz in meters, rpy in radians, all revolute axes = [0, 0, 1])
URDF_CHAIN = [
    ("shoulder_pan",  [0.0388, 0.0, 0.0624],         [math.pi, 0.0, -math.pi]),
    ("shoulder_lift", [-0.0304, -0.0183, -0.0542],   [-math.pi / 2.0, -math.pi / 2.0, 0.0]),
    ("elbow_flex",    [-0.11257, -0.028, 0.0],       [0.0, 0.0, math.pi / 2.0]),
    ("wrist_flex",    [-0.1349, 0.0052, 0.0],        [0.0, 0.0, -math.pi / 2.0]),
    ("wrist_roll",    [0.0, -0.0611, 0.0181],        [math.pi / 2.0, 0.0486795, math.pi]),
    (None,            [-0.0079, -0.0002, -0.09813],  [0.0, math.pi, 0.0]),
]


class IKError(ValueError):
    """Raised when a Cartesian target is unreachable or violates safety bounds."""


def load_dims(cfg: dict | None = None) -> dict:
    """Return workspace bounds and base_offset_mm, with optional arm.json overrides."""
    cfg = cfg or load_config()
    dims = dict(DEFAULT_DIMS)
    overrides = cfg.get("kinematics") or {}
    for k, v in overrides.items():
        if k in dims:
            dims[k] = v
    return dims


def load_signs(cfg: dict | None = None) -> dict[str, int]:
    """Return URDF joint sign multipliers (defaults to +1 matching LeRobot calibration)."""
    cfg = cfg or load_config()
    signs = dict(DEFAULT_URDF_SIGNS)
    overrides = (cfg.get("kinematics") or {}).get("urdf_joint_signs") or {}
    for j, s in overrides.items():
        if j in signs:
            signs[j] = int(s)
    return signs


def load_limits(cfg: dict | None = None) -> dict[str, tuple[float, float]]:
    """Compute per-joint degree limits from config/calibration/follower.json."""
    cfg = cfg or load_config()
    cal_dir = Path(cfg.get("calibration_dir", "config/calibration"))
    if not cal_dir.is_absolute():
        cal_dir = ROOT / cal_dir
    cal_path = cal_dir / f"{cfg.get('arm_id', 'follower')}.json"
    cal = json.loads(cal_path.read_text())

    limits: dict[str, tuple[float, float]] = {}
    for joint, c in cal.items():
        if joint == "gripper":
            limits[joint] = (0.0, 100.0)
        else:
            mid = (c["range_min"] + c["range_max"]) / 2.0
            lo = round((c["range_min"] - mid) * 360.0 / ENCODER_MAX, 2)
            hi = round((c["range_max"] - mid) * 360.0 / ENCODER_MAX, 2)
            limits[joint] = (lo, hi)
    return limits


def _within_limits(targets: dict[str, float], limits: dict[str, tuple[float, float]]) -> bool:
    for j, val in targets.items():
        if j not in limits:
            continue
        lo, hi = limits[j]
        if val < lo - 1e-6 or val > hi + 1e-6:
            return False
    return True


def _rpy_matrix(r: float, p: float, y: float) -> np.ndarray:
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return rz @ ry @ rx


# Precompute static 4x4 origin transforms for speed
_STATIC_TFS = []
for _name, _xyz, _rpy in URDF_CHAIN:
    _t = np.eye(4)
    _t[:3, :3] = _rpy_matrix(*_rpy)
    _t[:3, 3] = _xyz
    _STATIC_TFS.append((_name, _t))


def _fk_raw(
    joints_deg: dict[str, float],
    signs: dict[str, int],
    dims: dict,
) -> tuple[np.ndarray, float, dict[str, tuple[float, float, float]], np.ndarray]:
    """Return (tip_xyz_mm, pitch_deg, joints_xyz_mm, tip_rot3x3)."""
    ox, oy, oz = [float(v) for v in dims.get("base_offset_mm", [0.0, 0.0, 0.0])]
    offset = np.array([ox, oy, oz], dtype=np.float64)

    T = np.eye(4)
    joints_xyz: dict[str, tuple[float, float, float]] = {
        "base": (round(ox, 3), round(oy, 3), round(oz, 3)),
    }

    for name, static_tf in _STATIC_TFS:
        T = T @ static_tf
        if name is not None:
            q_rad = math.radians(float(joints_deg.get(name, 0.0)) * signs.get(name, 1))
            cq, sq = math.cos(q_rad), math.sin(q_rad)
            Rz = np.array([
                [cq, -sq, 0.0, 0.0],
                [sq,  cq, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ])
            T = T @ Rz
            key = name
        else:
            key = "tip"
        pt = T[:3, 3] * 1000.0 + offset
        joints_xyz[key] = (round(float(pt[0]), 3), round(float(pt[1]), 3), round(float(pt[2]), 3))

    tip = T[:3, 3] * 1000.0 + offset
    # Gripper +Z axis projected onto the radial vertical plane along the arm's pan direction
    pan_world = -math.radians(float(joints_deg.get("shoulder_pan", 0.0)) * signs.get("shoulder_pan", 1))
    g = T[:3, 2]
    g_r = float(g[0] * math.cos(pan_world) + g[1] * math.sin(pan_world))
    g_z = float(g[2])
    pitch_deg = math.degrees(math.atan2(g_z, g_r))
    return tip, pitch_deg, joints_xyz, T[:3, :3]


def forward_kinematics(
    joints_deg: dict[str, float],
    signs: dict[str, int] | None = None,
    dims: dict | None = None,
) -> dict:
    """Compute 3D end-effector position (mm) and pitch/roll from joint angles (deg)."""
    signs = signs or load_signs()
    dims = dims or load_dims()
    tip, pitch_deg, joints_xyz, _rot = _fk_raw(joints_deg, signs, dims)
    return {
        "x": round(float(tip[0]), 3),
        "y": round(float(tip[1]), 3),
        "z": round(float(tip[2]), 3),
        "pitch_deg": round(float(pitch_deg), 3),
        "roll_deg": round(float(joints_deg.get("wrist_roll", 0.0)), 3),
        "joints_xyz": joints_xyz,
    }


def wrist_roll_for_jaw_direction(
    joints_deg: dict[str, float],
    direction_xy: tuple[float, float],
    limits: dict[str, tuple[float, float]] | None = None,
    signs: dict[str, int] | None = None,
    dims: dict | None = None,
) -> float:
    """Return the wrist_roll (deg) that aligns the gripper jaw axis with `direction_xy`.

    The SO-101 parallel gripper closes along its local +Y axis (the tip-frame Y
    column). At wrist_roll=0 the jaw axis is Y0; wrist_roll rotates it about the
    approach axis, so Y(r) = cos(r)*Y0 + sin(r)*X0. Forcing the in-plane cross
    product against `direction_xy` to zero gives the exact roll up to the 180°
    jaw symmetry:

        r = atan2(-(Y0p x d), X0p x d)

    The result is wrapped into the wrist_roll limits; the +180° partner is an
    equivalent grasp (the jaws close along the same line), so either is valid.
    """
    signs = signs or load_signs()
    dims = dims or load_dims()
    limits = limits or load_limits()

    joints = dict(joints_deg)
    joints["wrist_roll"] = 0.0
    _, _, _, rot = _fk_raw(joints, signs, dims)
    x0 = rot[:, 0]
    y0 = rot[:, 1]

    dx = float(direction_xy[0])
    dy = float(direction_xy[1])
    y_cross = y0[0] * dy - y0[1] * dx
    x_cross = x0[0] * dy - x0[1] * dx
    if abs(x_cross) < 1e-9 and abs(y_cross) < 1e-9:
        return 0.0  # degenerate direction; keep roll 0

    roll = math.degrees(math.atan2(-y_cross, x_cross))
    roll = (roll + 180.0) % 360.0 - 180.0

    lo, hi = limits["wrist_roll"]
    for candidate in (roll, roll + 180.0, roll - 180.0):
        if lo - 1e-6 <= candidate <= hi + 1e-6:
            return round(candidate, 2)
    return round(max(lo, min(hi, roll)), 2)


def _dls_solve_for_pitch(
    target_xyz: np.ndarray,
    target_pitch_deg: float,
    roll_deg: float,
    z_floor_mm: float,
    limits: dict[str, tuple[float, float]],
    signs: dict[str, int],
    dims: dict,
) -> dict | None:
    """Solve 4-joint damped least squares IK for (x, y, z, pitch_deg)."""
    ox, oy, _ = [float(v) for v in dims.get("base_offset_mm", [0.0, 0.0, 0.0])]
    pan_seed = -math.degrees(math.atan2(target_xyz[1] - oy, target_xyz[0] - ox)) * signs["shoulder_pan"]
    pan_lo, pan_hi = limits["shoulder_pan"]
    pan_seed = max(pan_lo, min(pan_hi, pan_seed))

    seeds = [
        np.array([pan_seed, -15.0, 15.0, 90.0], dtype=np.float64),
        np.array([pan_seed,  10.0, -25.0, 95.0], dtype=np.float64),
        np.array([pan_seed,  30.0, -30.0, 95.0], dtype=np.float64),
        np.array([pan_seed, -35.0,  35.0, 80.0], dtype=np.float64),
    ]

    lo_vec = np.array([limits[j][0] for j in POS_JOINTS], dtype=np.float64)
    hi_vec = np.array([limits[j][1] for j in POS_JOINTS], dtype=np.float64)

    w_pitch = 2.0  # mm per deg weight
    eps = 1e-2
    lam = 1e-2

    best_sol = None
    best_elbow_z = -1e9

    for seed in seeds:
        q = np.clip(seed.copy(), lo_vec, hi_vec)
        for _ in range(45):
            jdict = {POS_JOINTS[i]: float(q[i]) for i in range(4)}
            jdict["wrist_roll"] = roll_deg
            tip, pitch, _, _ = _fk_raw(jdict, signs, dims)
            err_vec = np.array([
                target_xyz[0] - tip[0],
                target_xyz[1] - tip[1],
                target_xyz[2] - tip[2],
                w_pitch * (target_pitch_deg - pitch),
            ])
            pos_err = float(np.linalg.norm(err_vec[:3]))
            pitch_err = abs(target_pitch_deg - pitch)
            if pos_err < 0.05 and pitch_err < 0.2:
                break

            J = np.zeros((4, 4), dtype=np.float64)
            for k in range(4):
                qp = q.copy()
                qp[k] += eps
                jd_p = {POS_JOINTS[i]: float(qp[i]) for i in range(4)}
                jd_p["wrist_roll"] = roll_deg
                tip_p, pitch_p, _, _ = _fk_raw(jd_p, signs, dims)
                J[:3, k] = (tip_p - tip) / eps
                J[3, k] = w_pitch * (pitch_p - pitch) / eps

            dq = np.linalg.solve(J.T @ J + lam * np.eye(4), J.T @ err_vec)
            dq = np.clip(dq, -15.0, 15.0)
            q = np.clip(q + dq, lo_vec, hi_vec)

        jdict = {POS_JOINTS[i]: round(float(q[i]), 2) for i in range(4)}
        jdict["wrist_roll"] = round(float(roll_deg), 2)
        tip, pitch, jxyz, _ = _fk_raw(jdict, signs, dims)
        pos_err = float(np.linalg.norm(target_xyz - tip))
        pitch_err = abs(target_pitch_deg - pitch)

        if pos_err > 1.0 or pitch_err > 3.0:
            continue
        if not _within_limits(jdict, limits):
            continue
        link_floor = max(15.0, z_floor_mm)
        if jxyz["elbow_flex"][2] < link_floor or jxyz["wrist_flex"][2] < link_floor:
            continue

        elbow_z = jxyz["elbow_flex"][2]
        if best_sol is None or elbow_z > best_elbow_z:
            best_elbow_z = elbow_z
            best_sol = {
                "targets": jdict,
                "pitch_used_deg": round(float(pitch), 2),
                "elbow_up": elbow_z > jxyz["shoulder_lift"][2],
                "fk_mm": (round(float(tip[0]), 3), round(float(tip[1]), 3), round(float(tip[2]), 3)),
                "fk_error_mm": round(pos_err, 3),
            }

    return best_sol


def inverse_kinematics(
    x: float,
    y: float,
    z: float,
    pitch_deg: float = -90.0,
    roll_deg: float = 0.0,
    prefer_elbow_up: bool = True,
    allow_pitch_relax: bool = True,
    z_floor_mm: float | None = None,
    limits: dict[str, tuple[float, float]] | None = None,
    signs: dict[str, int] | None = None,
    dims: dict | None = None,
) -> dict:
    """Solve SO-101 IK for target (x, y, z) in robot base mm coordinates."""
    del prefer_elbow_up  # DLS seeds favor elbow-up tabletop poses
    signs = signs or load_signs()
    dims = dims or load_dims()
    limits = limits or load_limits()

    if z_floor_mm is None:
        z_floor_mm = float(dims.get("z_floor_mm", 5.0))
    ox, oy, oz = [float(v) for v in dims.get("base_offset_mm", [0.0, 0.0, 0.0])]

    lx = float(x) - ox
    ly = float(y) - oy
    lz = float(z) - oz

    if lz < z_floor_mm:
        raise IKError(f"target z={z:.1f} mm is below safety floor z_floor={z_floor_mm:.1f} mm")

    r = math.hypot(lx, ly)
    min_reach = float(dims.get("min_reach_mm", 60.0))
    max_reach = float(dims.get("max_reach_mm", 420.0))
    if r < min_reach:
        raise IKError(f"target radial distance r={r:.1f} mm is inside min_reach={min_reach:.1f} mm")
    if math.hypot(r, lz - 62.4) > max_reach:
        raise IKError(f"target ({x:.1f}, {y:.1f}, {z:.1f}) mm is beyond max_reach={max_reach:.1f} mm")

    roll_lo, roll_hi = limits["wrist_roll"]
    if roll_deg < roll_lo - 1e-6 or roll_deg > roll_hi + 1e-6:
        raise IKError(f"wrist_roll={roll_deg:.1f} deg outside limits [{roll_lo}, {roll_hi}]")

    target_xyz = np.array([float(x), float(y), float(z)], dtype=np.float64)
    pitch_offsets = [0.0]
    if allow_pitch_relax:
        for delta in range(5, 70, 5):
            pitch_offsets.append(float(delta))
            pitch_offsets.append(float(-delta))

    for off in pitch_offsets:
        cand_pitch = pitch_deg + off
        if cand_pitch < -115.0 or cand_pitch > 30.0:
            continue
        sol = _dls_solve_for_pitch(target_xyz, cand_pitch, roll_deg, z_floor_mm, limits, signs, dims)
        if sol is not None:
            return sol

    raise IKError(
        f"no valid IK solution within joint limits and z_floor={z_floor_mm:.1f} mm "
        f"for ({x:.1f}, {y:.1f}, {z:.1f}) mm at pitch={pitch_deg:.1f} deg"
    )


def run_selftest() -> int:
    """Verify exact URDF FK on presets, IK->FK round-trip on tabletop grid, and safety rejections."""
    cfg = load_config()
    limits = load_limits(cfg)
    signs = load_signs(cfg)
    dims = load_dims(cfg)

    print("Calibrated limits (deg):")
    for j, (lo, hi) in limits.items():
        print(f"  {j:14s}: [{lo:7.2f}, {hi:7.2f}]")

    print("\nPreset URDF FK (mm):")
    for name in ["Home", "Extended", "Reach Left", "Reach Right", "Wave", "Inspect"]:
        fk = forward_kinematics(cfg["presets"][name], signs=signs, dims=dims)
        print(f"  {name:12s}: x={fk['x']:6.1f}, y={fk['y']:6.1f}, z={fk['z']:6.1f}, pitch={fk['pitch_deg']:6.1f}")

    home_fk = forward_kinematics(cfg["presets"]["Home"], signs=signs, dims=dims)
    assert 0.0 <= home_fk["z"] <= 25.0, f"Unexpected Home z: {home_fk}"
    insp_fk = forward_kinematics(cfg["presets"]["Inspect"], signs=signs, dims=dims)
    assert abs(insp_fk["pitch_deg"] + 90.0) < 2.0, f"Unexpected Inspect pitch: {insp_fk}"

    grid = [
        (160, 0, 25, -90),
        (205, 0, 25, -90),
        (240, 0, 25, -90),
        (180, 90, 25, -90),
        (180, -90, 25, -90),
        (205, 60, 90, -90),
        (205, -60, 90, -90),
        (220, 110, 70, -90),
        (220, -110, 70, -90),
        (260, 0, 110, -45),
        (220, 100, 110, -45),
        (280, 0, 70, -45),
    ]

    max_err = 0.0
    print("\nIK -> FK tabletop grid:")
    for x, y, z, pitch in grid:
        sol = inverse_kinematics(x, y, z, pitch_deg=pitch, limits=limits, signs=signs, dims=dims)
        fk = forward_kinematics(sol["targets"], signs=signs, dims=dims)
        err = sol["fk_error_mm"]
        max_err = max(max_err, err)
        assert err < 0.5, f"FK error {err} mm too high for {(x, y, z)}"
        assert _within_limits(sol["targets"], limits), f"Limits exceeded: {sol['targets']}"
        assert fk["joints_xyz"]["elbow_flex"][2] >= dims["z_floor_mm"], f"Elbow below floor: {fk['joints_xyz']}"
        print(
            f"  ({x:3d},{y:4d},{z:3d}) p={pitch:3d} -> p_used={sol['pitch_used_deg']:5.1f} "
            f"err={err:.3f}mm pan={sol['targets']['shoulder_pan']:6.1f} "
            f"lift={sol['targets']['shoulder_lift']:6.1f} elbow={sol['targets']['elbow_flex']:6.1f} "
            f"wrist={sol['targets']['wrist_flex']:6.1f}"
        )

    ox, oy, _ = [float(v) for v in dims.get("base_offset_mm", [0.0, 0.0, 0.0])]
    for bad_args in [(200, 0, -10), (500, 0, 100), (ox + 10, oy, 50)]:
        try:
            inverse_kinematics(*bad_args, limits=limits, signs=signs, dims=dims)
        except IKError as exc:
            print(f"  Rejected {bad_args}: {exc}")
        else:
            raise AssertionError(f"Expected IKError for {bad_args}")

    print(f"\nSELFTEST PASSED (max round-trip error = {max_err:.3f} mm)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="SO-101 URDF forward and inverse kinematics.")
    parser.add_argument("--selftest", action="store_true", help="Run FK/IK self-tests")
    parser.add_argument("--ik", nargs=3, type=float, metavar=("X", "Y", "Z"), help="Solve IK for (X, Y, Z) mm")
    parser.add_argument("--pitch", type=float, default=-90.0, help="Desired gripper pitch in deg (default -90)")
    parser.add_argument("--roll", type=float, default=0.0, help="Desired wrist roll in deg (default 0)")
    args = parser.parse_args()

    if args.selftest:
        return run_selftest()
    if args.ik:
        sol = inverse_kinematics(args.ik[0], args.ik[1], args.ik[2], pitch_deg=args.pitch, roll_deg=args.roll)
        print(json.dumps(sol, indent=2))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
