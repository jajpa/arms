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
    # Heights of the LOWEST FINGERTIP (not the IK tip) above the table when
    # grasping and when releasing at place (tip_z_for_fingertip).
    "grasp_z_mm": 2.0,
    "drop_z_mm": 5.0,
    "hover_z_mm": 80.0,
    "grasp_pitch_deg": -97.0,
    "gripper_open": 92.0,
    "gripper_close": 0.0,
    "gripper_max_span_mm": 50.0,
    # Gap left between the object and each jaw before closing (plan_grasp, pick).
    "grasp_clearance_mm": 6.0,
    # Every arm move's duration is multiplied by this (2 = half speed while testing).
    "motion_duration_scale": 1.0,
    # Body-joint load (%) that, held for a few reads during a move, means the arm is
    # (free-air moves at 2x duration peak at 25%)
    # pressing on something; the move is stopped (ArmPrimitives._wait_watching_load).
    "contact_load_pct": 40.0,
    # Gripper % -> URDF `gripper` joint: calibration spans 1532 raw ticks (134.6 deg)
    # over 0-100 %, and the meshes' jaws touch at -11.5 deg.
    "gripper_closed_deg": -11.5,
    "gripper_deg_per_pct": 1.346,
    # Jaw gap 20-30 mm above the fingertips vs gripper %, from the SO-101 meshes:
    # gap ~= gripper_gap_at_zero_mm + gripper_gap_per_pct * pct (0-40 %). The moving
    # jaw pivots ~75 mm above the tips, so the gap narrows with height.
    "gripper_gap_at_zero_mm": 8.0,
    "gripper_gap_per_pct": 1.25,
    "wrist_roll_deg": 0.0,
    "gripper_load_threshold_pct": 20.0,
    "gripper_loosen_step_pct": 0.1,
    "gripper_regrasp_reverse_pct": 1.0,
    "gripper_zero_load_pct": 1.0,
    # Live gripper position at or below which a force-limited close counts as empty.
    "gripper_empty_max_pct": 3.0,
    # Place releases by opening this much beyond the holding position, slowly, instead
    # of snapping fully open. Unvalidated: live places drifted 18-67 mm, and whether
    # the release or a grasp/tracking offset causes that is not yet isolated.
    "gripper_release_pct": 20.0,
    # A place is verified when the object is seen within this distance of its target.
    "place_tolerance_mm": 25.0,
    # Verification pose reached from Home: Home's shoulder, forearm raised and the
    # gripper pulled back over the base (tip ~(97, -21, 116) mm), clear of the mat
    # and of the table so the overhead camera sees the scene without the arm or
    # a held object. Gripper omitted: the jaws keep their state.
    "observe_pose": {
        "shoulder_pan": -0.31,
        "shoulder_lift": -103.69,
        "elbow_flex": 50.0,
        "wrist_flex": 96.0,
        "wrist_roll": 0.09,
    },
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

# Jaw geometry measured from the SO-101 meshes (same repo/URDF as URDF_CHAIN), in mm.
# The IK tip (gripper_frame) is the fixed jaw's inner face, 6.3 mm ABOVE that jaw's
# lowest point; the moving jaw's fingertip swings around the `gripper` joint and,
# partly open, reaches lower still. Grasp heights are therefore set by the lowest
# fingertip (fingertip_z), not by the tip.
FIXED_FINGERTIP_LINK_MM = (-8.9, -0.2, -104.4)  # lowest point of wrist_roll_follower, gripper_link frame
MOVING_FINGERTIP_JAW_MM = (-11.5, -82.0, 18.9)  # moving jaw fingertip, `gripper` joint frame
_GRIPPER_JOINT_TF = np.eye(4)
_GRIPPER_JOINT_TF[:3, :3] = _rpy_matrix(math.pi / 2.0, 0.0, 0.0)
_GRIPPER_JOINT_TF[:3, 3] = [0.0202, 0.0188, -0.0234]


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


def _gripper_link_T(joints_deg: dict[str, float], signs: dict[str, int]) -> np.ndarray:
    T = np.eye(4)
    for name, static_tf in _STATIC_TFS:
        if name is None:
            break
        q = math.radians(float(joints_deg.get(name, 0.0)) * signs.get(name, 1))
        rz = np.eye(4)
        rz[:2, :2] = [[math.cos(q), -math.sin(q)], [math.sin(q), math.cos(q)]]
        T = T @ static_tf @ rz
    return T


def gripper_joint_deg(pct: float, dims: dict) -> float:
    """URDF `gripper` joint angle for a gripper % (0 % = jaws touching)."""
    return float(dims["gripper_closed_deg"]) + float(pct) * float(dims["gripper_deg_per_pct"])


def lowest_fingertip_z(
    joints_deg: dict[str, float],
    gripper_pct: float,
    signs: dict[str, int] | None = None,
    dims: dict | None = None,
) -> float:
    """Height (mm, table frame) of the lower of the two fingertips."""
    signs = signs or load_signs()
    dims = dims or load_dims()
    T = _gripper_link_T(joints_deg, signs)
    q = math.radians(gripper_joint_deg(gripper_pct, dims))
    rz = np.eye(4)
    rz[:2, :2] = [[math.cos(q), -math.sin(q)], [math.sin(q), math.cos(q)]]
    fixed = T @ np.array([*FIXED_FINGERTIP_LINK_MM, 1000.0]) / 1000.0
    moving = T @ _GRIPPER_JOINT_TF @ rz @ np.array([*MOVING_FINGERTIP_JAW_MM, 1000.0]) / 1000.0
    oz = float(dims.get("base_offset_mm", [0.0, 0.0, 0.0])[2])
    return min(float(fixed[2]), float(moving[2])) * 1000.0 + oz


def tip_z_for_fingertip(
    x: float,
    y: float,
    fingertip_z: float,
    pitch_deg: float,
    roll_deg: float,
    gripper_pct: float,
    limits: dict[str, tuple[float, float]] | None = None,
    signs: dict[str, int] | None = None,
    dims: dict | None = None,
) -> float:
    """IK tip height that keeps both fingertips at least `fingertip_z` above the table
    while the jaws close from `gripper_pct` to shut (the moving tip dips as it closes)."""
    signs = signs or load_signs()
    dims = dims or load_dims()
    limits = limits or load_limits()
    sweep = np.linspace(float(dims["gripper_close"]), float(gripper_pct), 8)
    z = float(fingertip_z) + 6.3
    for _ in range(4):
        sol = inverse_kinematics(x, y, z, pitch_deg=pitch_deg, roll_deg=roll_deg,
                                 limits=limits, signs=signs, dims=dims)
        low = min(lowest_fingertip_z(sol["targets"], float(p), signs, dims) for p in sweep)
        err = float(fingertip_z) - low
        if abs(err) < 0.2:
            break
        z += err
    return round(z, 2)


def jaw_closing_angle_deg(
    joints_deg: dict[str, float],
    signs: dict[str, int] | None = None,
    dims: dict | None = None,
) -> float:
    """Table-plane angle (deg, atan2(y, x)) from the fixed jaw toward the moving jaw.

    The IK "tip" is the URDF gripper_frame: the inner face of the FIXED jaw at the
    fingertip, not the middle of the jaw gap. In the SO-101 meshes the moving jaw
    swings in gripper_link's X-Z plane, so the jaws close along gripper_link +X,
    which is the tip frame's -X (gripper_frame_joint is rotated pi about Y).
    """
    signs = signs or load_signs()
    dims = dims or load_dims()
    rot = _fk_raw(joints_deg, signs, dims)[3]
    return math.degrees(math.atan2(-rot[1, 0], -rot[0, 0]))


def gripper_pct_for_gap(gap_mm: float, dims: dict | None = None) -> float:
    """Gripper % that opens the jaws to `gap_mm` (see gripper_gap_* in DEFAULT_DIMS)."""
    dims = dims or load_dims()
    pct = (float(gap_mm) - float(dims["gripper_gap_at_zero_mm"])) / float(dims["gripper_gap_per_pct"])
    return round(min(float(dims["gripper_open"]), max(float(dims["gripper_close"]), pct)), 1)


def plan_grasp(
    cx: float,
    cy: float,
    z: float,
    pitch_deg: float,
    width_mm: float,
    closing_axis_deg: float | None = None,
    clearance_mm: float = 6.0,
    limits: dict[str, tuple[float, float]] | None = None,
    signs: dict[str, int] | None = None,
    dims: dict | None = None,
) -> dict:
    """Centre the jaw gap, not the fixed jaw, on an object centred at (cx, cy).

    The fixed jaw's inner face (the IK tip) goes `width_mm / 2 + clearance_mm` from
    the centre on the side opposite the moving jaw. Opened to `width_mm + 2 *
    clearance_mm` (gripper_pct_for_gap), the jaws straddle the object with equal
    clearance on both sides, so the gap's middle is the object's middle.
    With `closing_axis_deg` (table frame, mod 180) the wrist rolls so the jaws close
    along that line; of the two equivalent rolls the one nearer 0 that IK accepts
    wins. Without it the roll stays at `dims["wrist_roll_deg"]`.

    Returns {"tip_xy", "roll_deg", "closing_deg", "offset_mm"}; raises IKError.
    """
    signs = signs or load_signs()
    dims = dims or load_dims()
    limits = limits or load_limits()
    offset = float(width_mm) / 2.0 + float(clearance_mm)
    lo, hi = limits["wrist_roll"]
    base_roll = float(dims.get("wrist_roll_deg", 0.0))

    def solve(roll: float, want: float | None):
        tip = (float(cx), float(cy))
        for _ in range(6):
            sol = inverse_kinematics(tip[0], tip[1], z, pitch_deg=pitch_deg, roll_deg=roll,
                                     limits=limits, signs=signs, dims=dims)
            ang = jaw_closing_angle_deg(sol["targets"], signs, dims)
            if want is not None:
                err = (want - ang + 180.0) % 360.0 - 180.0
                if abs(err) > 0.5:
                    roll = roll + err
                    if not lo <= roll <= hi:
                        raise IKError(f"wrist_roll {roll:.1f} deg outside limits [{lo}, {hi}]")
            a = math.radians(ang)
            new_tip = (cx - offset * math.cos(a), cy - offset * math.sin(a))
            if want is None or abs(err) <= 0.5:
                if math.hypot(new_tip[0] - tip[0], new_tip[1] - tip[1]) < 0.3:
                    return {"tip_xy": [round(tip[0], 2), round(tip[1], 2)], "roll_deg": round(roll, 2),
                            "closing_deg": round(ang, 2), "offset_mm": round(offset, 2)}
            tip = new_tip
        raise IKError("grasp plan did not converge")

    if closing_axis_deg is None:
        return solve(base_roll, None)

    errors: list[str] = []
    candidates = []
    for want in (closing_axis_deg % 180.0, closing_axis_deg % 180.0 - 180.0):
        # Seed the roll from the roll-0 closing direction at the centre.
        seed = inverse_kinematics(cx, cy, z, pitch_deg=pitch_deg, roll_deg=0.0,
                                  limits=limits, signs=signs, dims=dims)
        ang0 = jaw_closing_angle_deg(seed["targets"], signs, dims)
        roll0 = (want - ang0 + 180.0) % 360.0 - 180.0
        try:
            candidates.append(solve(roll0, want))
        except IKError as exc:
            errors.append(str(exc))
    if not candidates:
        raise IKError("; ".join(errors))
    return min(candidates, key=lambda c: abs(c["roll_deg"]))


def _refine_position(
    q: np.ndarray,
    target_xyz: np.ndarray,
    roll_deg: float,
    lo_vec: np.ndarray,
    hi_vec: np.ndarray,
    signs: dict[str, int],
    dims: dict,
    iters: int = 30,
) -> np.ndarray:
    """Drive the tip exactly onto target_xyz, letting pitch drift.

    When a joint saturates (typically wrist_flex at its limit for steep pitches),
    the weighted (position, pitch) solve settles on a compromise that leaves the
    tip up to ~1 mm off target. Position matters more than a fraction of a degree
    of pitch, so finish with a position-only DLS step over the joints that are
    not pinned at a limit.
    """
    eps = 1e-2
    for _ in range(iters):
        jd = {POS_JOINTS[i]: float(q[i]) for i in range(4)}
        jd["wrist_roll"] = roll_deg
        tip = _fk_raw(jd, signs, dims)[0]
        err = target_xyz - tip
        if float(np.linalg.norm(err)) < 0.02:
            break
        free = (q > lo_vec + 1e-6) & (q < hi_vec - 1e-6)
        if not free.any():
            break
        J = np.zeros((3, 4), dtype=np.float64)
        for k in np.flatnonzero(free):
            qp = q.copy()
            qp[k] += eps
            jp = {POS_JOINTS[i]: float(qp[i]) for i in range(4)}
            jp["wrist_roll"] = roll_deg
            J[:, k] = (_fk_raw(jp, signs, dims)[0] - tip) / eps
        Jf = J[:, free]
        dq = np.zeros(4, dtype=np.float64)
        dq[free] = Jf.T @ np.linalg.solve(Jf @ Jf.T + 1e-3 * np.eye(3), err)
        q = np.clip(q + np.clip(dq, -5.0, 5.0), lo_vec, hi_vec)
    return q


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

        q = _refine_position(q, target_xyz, roll_deg, lo_vec, hi_vec, signs, dims)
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
