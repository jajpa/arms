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
    # URDF joint angle = calibrated (LeRobot) angle + this. LeRobot puts 0 at the
    # middle of the measured travel, which is not the URDF's zero for every joint
    # (elbow: ~-7 deg, github.com/TheRobotStudio/SO-ARM100/issues/199).
    "joint_zero_deg": {},
    # Planned targets stay this far inside the calibrated stops.
    "limit_margin_deg": 5.0,
    "z_floor_mm": -5.0,
    "min_reach_mm": 60.0,
    "max_reach_mm": 420.0,
    # Heights of the LOWEST FINGERTIP (not the IK tip) above the table when
    # grasping and when releasing at place (tip_z_for_fingertip).
    "grasp_z_mm": 2.0,
    "drop_z_mm": 3.0,
    "hover_z_mm": 105.0,
    "grasp_pitch_deg": -97.0,
    "gripper_open": 92.0,
    # Gripper % at which the fin tips just touch. Closing further squeezes the fins
    # into each other (no object: load without a grasp), so a force-limited close
    # targets this and an empty close ends here.
    "gripper_close": 7.0,
    "gripper_max_span_mm": 50.0,
    # Gap left between the object and each jaw before closing (plan_grasp, pick).
    "grasp_clearance_mm": 8.0,
    # Every arm move's duration is multiplied by this (2 = half speed while testing).
    "motion_duration_scale": 1.0,
    # Where the arm ends up beside where it is sent, seen by the overhead camera (x, y).
    "aim_offset_mm": [0.0, 0.0],
    # A placed object seen further than this from its target is picked up again and moved.
    # The arm repeats to about 2 mm, so a smaller value only shuffles the object around.
    "place_precision_mm": 2.5,
    # Body-joint load (%) that, held for a few reads during a move, means the arm is
    # (free-air moves at 2x duration peak at 25%)
    # pressing on something; the move is stopped (ArmPrimitives._wait_watching_load).
    "contact_load_pct": 40.0,
    # ParaFlex fin-tip gap vs gripper %: gap = gripper_gap_at_zero_mm +
    # gripper_gap_per_pct * pct (rack and pinion, linear; negative = the soft fin
    # tips pressed into each other). Calibrated range: 0 % where closing loads up,
    # 100 % at the open stop. Measured overhead: tips meet at ~7 %, 50 mm at 100 %.
    "gripper_gap_at_zero_mm": -4.0,
    "gripper_gap_per_pct": 0.54,
    "wrist_roll_deg": 0.0,
    # The jaws stop closing at this load. The motor guard cuts the torque at 50 % held for 1 s.
    "gripper_load_threshold_pct": 40.0,
    # Settled gripper load at or above which the jaws hold something. Position cannot
    # tell: the soft fins wrap an object and let the tips close almost fully. Measured: 4-6 %
    # empty, 10 % around a box on its narrow side, 14-18 % around heavier ones. Below it
    # the gripper camera decides (ArmPrimitives.is_holding).
    "gripper_hold_load_pct": 9.0,
    # Place releases by opening this much beyond the holding position, slowly, instead
    # of snapping fully open. Unvalidated: live places drifted 18-67 mm, and whether
    # the release or a grasp/tracking offset causes that is not yet isolated.
    "gripper_release_pct": 20.0,
    # Where the centre of an object may be set down (table mm). Nearer than x = 190 the
    # gripper parks beside it at Home; farther than 290 is untested.
    "drop_area_mm": {"x": [190.0, 290.0], "y": [-75.0, 75.0]},
    # A place is verified when the object is seen within this distance of its target.
    "place_tolerance_mm": 25.0,
    # Verification pose reached from Home: Home's shoulder, forearm raised and the
    # gripper pulled back over the base, clear of the mat
    # and of the table so the overhead camera sees the scene without the arm or
    # a held object. Gripper omitted: the jaws keep their state.
    "observe_pose": {
        "shoulder_pan": 0.0,
        "shoulder_lift": -95.5,
        "elbow_flex": 43.1,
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
    # Tip = ParaFlex TCP (gripper_frame in paraflex-gripper's so101_paraflex.urdf):
    # on the roll axis, centred between the fins, 9.3 mm above the fin tips.
    (None,            [0.0, 0.0, -0.118775],         [-math.pi, 0.0, -3.09291]),
]


# Farther than this (mm) from the base's turning axis the arm cannot hold the gripper
# upright, so it is leaned outwards by a fixed angle: the least of GRASP_TILTS_DEG that is
# in reach with TILT_SPARE_DEG to spare. Tested to 29 cm in front of the base's edge.
TILT_BEYOND_MM = 310.0
GRASP_TILTS_DEG = (30.0, 40.0)
TILT_SPARE_DEG = 5.0
# Leaning fins hold an object this far (mm) above their tips, so behind them.
TILT_GRIP_HEIGHT_MM = 12.5
TILTED_HOVER_Z_MM = 90.0
# Steepest closing direction (sine of its angle to the table). An object lying across the
# reach would put one leaning fin far above the other.
MAX_JAW_SLOPE = 0.25
# Up to this reach an object that rules out a lean is still gripped from above.
UPRIGHT_LIMIT_MM = 320.0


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
    """Per-joint degree limits for planned moves: the calibrated travel in
    config/calibration/follower.json, less `limit_margin_deg` at each body-joint stop."""
    cfg = cfg or load_config()
    margin = float(load_dims(cfg)["limit_margin_deg"])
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
            lo = round((c["range_min"] - mid) * 360.0 / ENCODER_MAX + margin, 2)
            hi = round((c["range_max"] - mid) * 360.0 / ENCODER_MAX - margin, 2)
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

# ParaFlex gripper geometry (github.com/FrederikHasecke/paraflex-gripper, simulation/
# so101_paraflex.urdf and its meshes), in the TCP frame, mm: +z points along the
# fingers, the two jaws translate along +-y (parallel, symmetric about the TCP).
# Each part is reduced to its mesh's extreme points along 26 directions, enough to
# find the lowest point of the gripper in any pose. The +y fin and holder are
# listed with the fin tips touching (opening 0); the -y ones are them rotated pi
# about z. Grasp heights are set by the lowest point (fingertip_z), not by the TCP.
FIN_TIP_BELOW_TCP_MM = 9.3
_FIN_MM = np.array([
    (-6.0, 4.1, 5.0), (-5.5, 0.1, 9.3), (-6.9, 0.1, -5.5), (-11.5, 32.0, -48.6),
    (-11.5, 32.0, -49.0), (5.7, 0.1, 9.3), (7.2, 0.1, -5.5), (6.2, 4.1, 5.0),
    (12.2, 31.9, -49.0), (12.4, 31.0, -51.1), (12.3, 11.2, -55.0), (12.3, 11.9, -55.3),
    (12.4, 30.8, -51.3), (-11.7, 30.9, -51.3), (-11.8, 12.0, -55.3), (-11.8, 11.3, -55.0),
    (-11.8, 11.0, -54.5),
])
_FIN_HOLDER_MM = np.array([
    (-16.6, -32.7, -71.9), (-16.6, -32.7, -64.6), (31.8, 6.6, -69.2), (-13.6, -32.7, -71.9),
    (-9.6, -32.7, -70.1), (22.0, 15.6, -72.4), (-9.6, -32.7, -63.4), (-27.5, 29.1, -70.4),
    (-26.7, 30.0, -69.6), (28.0, 29.0, -70.4), (27.3, 29.8, -69.6), (-21.5, 29.1, -72.4),
    (-31.3, 3.6, -69.2), (31.8, 3.4, -69.2), (31.8, 3.4, -58.5), (19.6, 26.9, -46.1),
    (-19.1, 27.1, -46.1), (-19.1, 29.1, -46.9), (19.6, 29.0, -46.9),
])
_BODY_MM = np.array([
    (-23.4, 53.2, -63.5), (23.5, 53.0, -63.5), (-17.0, 53.1, -62.0), (-23.7, -52.8, -63.5),
    (23.2, -53.0, -65.9), (23.2, -53.0, -63.5), (16.8, -53.0, -62.0), (-17.3, -52.9, -62.0),
    (-22.1, 19.0, -113.7), (37.2, 18.3, -113.7), (11.4, 3.6, -119.7), (-23.4, 53.2, -77.0),
    (10.6, -21.3, -117.0), (-10.2, 23.3, -113.7), (37.1, -18.4, -113.7), (-23.7, -52.8, -77.0),
    (37.2, 18.3, -72.7), (-22.2, -18.7, -113.7),
])
_JAW_MM = np.vstack([_FIN_MM, _FIN_HOLDER_MM])
_JAW_MIRROR = np.array([-1.0, -1.0, 1.0])


def _fk_raw(
    joints_deg: dict[str, float],
    signs: dict[str, int],
    dims: dict,
) -> tuple[np.ndarray, float, dict[str, tuple[float, float, float]], np.ndarray]:
    """Return (tip_xyz_mm, pitch_deg, joints_xyz_mm, tip_rot3x3)."""
    ox, oy, oz = [float(v) for v in dims.get("base_offset_mm", [0.0, 0.0, 0.0])]
    offset = np.array([ox, oy, oz], dtype=np.float64)
    zeros = dims.get("joint_zero_deg") or {}

    T = np.eye(4)
    joints_xyz: dict[str, tuple[float, float, float]] = {
        "base": (round(ox, 3), round(oy, 3), round(oz, 3)),
    }

    for name, static_tf in _STATIC_TFS:
        T = T @ static_tf
        if name is not None:
            q_rad = math.radians((float(joints_deg.get(name, 0.0)) + float(zeros.get(name, 0.0))) * signs.get(name, 1))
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
    pan_world = -math.radians((float(joints_deg.get("shoulder_pan", 0.0)) + float(zeros.get("shoulder_pan", 0.0)))
                              * signs.get("shoulder_pan", 1))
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


def gripper_gap_mm(pct: float, dims: dict) -> float:
    """Fin-tip gap (mm) at a gripper % (negative = fins squeezed into each other)."""
    return float(dims["gripper_gap_at_zero_mm"]) + float(pct) * float(dims["gripper_gap_per_pct"])


def lowest_gripper_z(
    joints_deg: dict[str, float],
    gripper_pct: float,
    signs: dict[str, int] | None = None,
    dims: dict | None = None,
) -> float:
    """Height (mm, table frame) of the lowest point of the gripper: fins, fin holders, body."""
    signs = signs or load_signs()
    dims = dims or load_dims()
    tip, _pitch, _joints, rot = _fk_raw(joints_deg, signs, dims)
    q = max(0.0, gripper_gap_mm(gripper_pct, dims) / 2.0)
    shift = np.array([0.0, q, 0.0])
    z_row = rot[2]
    low = min(
        float(np.min((_JAW_MM + shift) @ z_row)),
        float(np.min(((_JAW_MM + shift) * _JAW_MIRROR) @ z_row)),
        float(np.min(_BODY_MM @ z_row)),
    )
    return float(tip[2]) + low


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
    """TCP height that keeps the gripper at least `fingertip_z` above the table while
    the jaws close from `gripper_pct` to `gripper_close`. The jaws translate, so each
    point's height is linear in the opening and both ends of the sweep bound it."""
    signs = signs or load_signs()
    dims = dims or load_dims()
    limits = limits or load_limits()
    sweep = (float(dims["gripper_close"]), float(gripper_pct))
    z = float(fingertip_z) + FIN_TIP_BELOW_TCP_MM
    for _ in range(4):
        sol = inverse_kinematics(x, y, z, pitch_deg=pitch_deg, roll_deg=roll_deg,
                                 limits=limits, signs=signs, dims=dims)
        low = min(lowest_gripper_z(sol["targets"], p, signs, dims) for p in sweep)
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
    """Table-plane angle (deg, atan2(y, x)) of the jaws' closing axis (TCP-frame +y).

    The axis is a line: an angle and that angle +- 180 describe the same grasp.
    """
    signs = signs or load_signs()
    dims = dims or load_dims()
    rot = _fk_raw(joints_deg, signs, dims)[3]
    return math.degrees(math.atan2(rot[1, 1], rot[0, 1]))


def gripper_pct_for_gap(gap_mm: float, dims: dict | None = None) -> float:
    """Gripper % that opens the fin tips to `gap_mm` (see gripper_gap_* in DEFAULT_DIMS)."""
    dims = dims or load_dims()
    pct = (float(gap_mm) - float(dims["gripper_gap_at_zero_mm"])) / float(dims["gripper_gap_per_pct"])
    return round(min(float(dims["gripper_open"]), max(float(dims["gripper_close"]), pct)), 1)


def plan_grasp(
    cx: float,
    cy: float,
    z: float,
    pitch_deg: float,
    closing_axis_deg: float | None = None,
    limits: dict[str, tuple[float, float]] | None = None,
    signs: dict[str, int] | None = None,
    dims: dict | None = None,
) -> dict:
    """Grasp (or set down) an object centred at (cx, cy).

    The ParaFlex jaws are parallel and symmetric about the TCP, so the TCP goes on
    the object's centre. With `closing_axis_deg` (table frame, mod 180) the wrist
    rolls so the jaws close along that line; of the two equivalent rolls the one
    nearer 0 that IK accepts wins. Without it the roll stays at
    `dims["wrist_roll_deg"]`.

    Returns {"tip_xy", "roll_deg", "closing_deg"}; raises IKError.
    """
    signs = signs or load_signs()
    dims = dims or load_dims()
    limits = limits or load_limits()
    lo, hi = limits["wrist_roll"]
    base_roll = float(dims.get("wrist_roll_deg", 0.0))

    def solve(roll: float, want: float | None):
        for _ in range(6):
            sol = inverse_kinematics(cx, cy, z, pitch_deg=pitch_deg, roll_deg=roll,
                                     limits=limits, signs=signs, dims=dims)
            ang = jaw_closing_angle_deg(sol["targets"], signs, dims)
            err = 0.0 if want is None else (want - ang + 180.0) % 360.0 - 180.0
            if abs(err) <= 0.5:
                return {"tip_xy": [round(float(cx), 2), round(float(cy), 2)], "roll_deg": round(roll, 2),
                        "closing_deg": round(ang, 2)}
            roll += err
            if not lo <= roll <= hi:
                raise IKError(f"wrist_roll {roll:.1f} deg outside limits [{lo}, {hi}]")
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


def plan_approach(
    x: float,
    y: float,
    fin_z: float,
    closing_axis_deg: float | None = None,
    min_tilt_deg: float = 0.0,
    limits: dict[str, tuple[float, float]] | None = None,
    signs: dict[str, int] | None = None,
    dims: dict | None = None,
) -> dict:
    """How to grasp, or set down, an object that the overhead camera sees (or shall see) at (x, y).

    Near the arm the gripper points down; beyond TILT_BEYOND_MM it leans outwards. A held
    object leans with it, so a pick and its set-down need the same lean to keep the object
    level: `min_tilt_deg` is the one the other end needs. Allows for `aim_offset_mm`. Returns plan_grasp's result with "tilt_deg", "pitch_deg" and
    "z_hover"; raises IKError when it is out of reach or lies the wrong way for a lean.
    """
    signs = signs or load_signs()
    dims = dims or load_dims()
    limits = limits or load_limits()
    kw = {"limits": limits, "signs": signs, "dims": dims}
    z_low = float(fin_z) + FIN_TIP_BELOW_TCP_MM
    tx, ty = float(x) - float(dims["aim_offset_mm"][0]), float(y) - float(dims["aim_offset_mm"][1])
    axis = np.array([dims["base_offset_mm"][i] + 1000.0 * URDF_CHAIN[0][1][i] for i in (0, 1)])
    out = np.array([tx, ty]) - axis
    reach = float(np.hypot(*out))

    def from_above() -> dict:
        pitch, z_hover = float(dims["grasp_pitch_deg"]), float(dims["hover_z_mm"])
        inverse_kinematics(tx, ty, z_hover, pitch_deg=pitch, **kw)
        g = plan_grasp(tx, ty, z_low, pitch, closing_axis_deg=closing_axis_deg, **kw)
        return {**g, "tilt_deg": 0.0, "pitch_deg": pitch, "z_hover": z_hover}

    if reach <= TILT_BEYOND_MM and min_tilt_deg <= 0.0:
        return from_above()

    for tilt in (t for t in GRASP_TILTS_DEG if t >= min_tilt_deg):
        cx, cy = np.array([tx, ty]) + out / reach * TILT_GRIP_HEIGHT_MM * math.sin(math.radians(tilt))
        try:
            for spare in (TILT_SPARE_DEG, 0.0):
                for z in (z_low, TILTED_HOVER_Z_MM):
                    inverse_kinematics(cx, cy, z, pitch_deg=tilt - spare - 90.0, allow_pitch_relax=False, **kw)
        except IKError:
            continue
        pitch = tilt - 90.0
        g = plan_grasp(cx, cy, z_low, pitch, closing_axis_deg=closing_axis_deg, **kw)
        sol = inverse_kinematics(cx, cy, z_low, pitch_deg=pitch, roll_deg=g["roll_deg"], **kw)
        if abs(_fk_raw(sol["targets"], signs, dims)[3][2, 1]) > MAX_JAW_SLOPE:
            if reach <= UPRIGHT_LIMIT_MM and min_tilt_deg <= 0.0:
                return from_above()
            raise IKError(f"at ({x:.0f}, {y:.0f}) mm the gripper has to lean, and then it cannot grip an object lying "
                          "across; turn the object to point away from the arm, or bring it closer")
        return {**g, "tilt_deg": tilt, "pitch_deg": pitch, "z_hover": TILTED_HOVER_Z_MM}
    raise IKError(f"({x:.0f}, {y:.0f}) mm is out of reach, even with the gripper leaning {GRASP_TILTS_DEG[-1]:.0f} deg")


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

    if float(z) < z_floor_mm:  # table frame, like the link floor in _dls_solve_for_pitch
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
    for name, preset in cfg["presets"].items():
        fk = forward_kinematics(preset, signs=signs, dims=dims)
        low = lowest_gripper_z(preset, preset.get("gripper", 0.0), signs=signs, dims=dims)
        print(f"  {name:14s}: x={fk['x']:6.1f}, y={fk['y']:6.1f}, z={fk['z']:6.1f}, pitch={fk['pitch_deg']:6.1f}, "
              f"lowest={low:6.1f}")
        assert low >= 20.0, f"preset {name} brings the gripper to {low:.1f} mm above the table"

    home = cfg["presets"]["Home"]
    home_low = lowest_gripper_z(home, home.get("gripper", 0.0), signs=signs, dims=dims)
    assert 20.0 <= home_low <= 70.0, f"Home leaves the gripper {home_low:.1f} mm above the table"
    rest = {**home, **cfg["rest_pose"]}
    rest_low = lowest_gripper_z(rest, home.get("gripper", 0.0), signs=signs, dims=dims)
    assert 0.0 <= rest_low <= 15.0, f"rest_pose leaves the gripper {rest_low:.1f} mm above the table"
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
