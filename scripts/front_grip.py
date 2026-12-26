"""Carry a tall standing object with a grip from the front.

From above the gripper would hit the top of a bottle, so it leans back FRONT_PITCH_DEG,
drives in at the object from the arm's side, closes around it, lifts it a little, takes
it to the drop spot at that height, sets it down and backs out the way it came. The
whole route is planned, and checked in the model of the arm, before anything moves.

The gripper drives in as deep as its palm and camera allow (_deepest). The fins flare
towards their roots, where they are wide and stiff, so an object back there is held over
their whole width and squeezed inwards; the thin tips only pinch it and let it slip out
forwards, as a 16 cm bottle did gripped 8 mm past its centre.
It can still swing between the two fins, so it is gripped above its middle, where it hangs
straight: held too low, the bottle swung 30 deg over and fell when it was let go. The
overhead camera watches for that, and a leaning object is never let go.
"""

import math
import time
from collections.abc import Callable
from functools import lru_cache

import numpy as np

from kinematics import (
    _BODY_MM,
    _FIN_HOLDER_MM,
    _FIN_MM,
    _JAW_MIRROR,
    URDF_CHAIN,
    IKError,
    _fk_raw,
    gripper_gap_mm,
    gripper_pct_for_gap,
    inverse_kinematics,
    lowest_gripper_z,
)
from primitives import RAISED_ELBOW_DEG, RAISED_WRIST_DEG, ArmPrimitives, MotionAborted

FRONT_PITCH_DEG = -30.0  # flatter does not reach the mat
FRONT_OPEN_PCT = 96.0
# How far the TCP, between the fin tips, may go beyond the object's centre.
PAST_CENTER_MM = (8.0, 40.0)
APPROACH_MM = 60.0  # it starts this far before the centre
HOLD_SHARE = 0.62  # the fins hold the object at this share of its height
SQUEEZE_MM = 10.0  # each soft fin gives way this much at most when the jaws close
LIFT_MM = 30.0
LIFT_CHECKS_MM = (5.0, 15.0, 30.0)  # the lift pauses here to check the grip and the lean
MAX_LEAN_DEG = 8.0  # set down leaning more, it tips over instead of standing up
SET_DOWN_MM = 3.0  # the arm sags less without a load, so it aims this much below the grip height
MAX_HEIGHT_MM = 180.0
# The gripper camera and its bracket in the TCP frame (mm; -x is up in this grip), read off side
# pictures with the bottle as scale: good to about 5 mm.
_CAMERA_MM = np.array([(x, y, z) for x in (-105.0, -73.0) for y in (-20.0, 20.0) for z in (-90.0, -51.0)])
CAMERA_GAP_MM = 8.0
MIN_GAP_MM = 3.0  # between the open gripper and the object, on the way in and out
MIN_LOW_MM = 10.0  # lowest point of the gripper above the mat
OTHERS_GAP_MM = 12.0  # between the carried object and others on the mat
# The jaws have no strength to spare on a full bottle: carry at the speeds tested.
CARRY_DEG_S, CARRY_MM_S = 6.0, 15.0
SLOW_SCALE = 1.5  # motion_duration_scale, at least
FOLD_SPEED_DEG_S = 30.0
SLOPE = math.tan(math.radians(-FRONT_PITCH_DEG))  # of the fins, up towards the palm


@lru_cache(maxsize=1)
def _gripper_points() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Points filling one fin, its holder, the body and the camera, which are given by their corners."""
    rng = np.random.default_rng(0)

    def fill(corners: np.ndarray, n: int = 4000) -> np.ndarray:
        weights = rng.dirichlet((1.0, 1.0, 1.0), n)
        return np.vstack([corners, (corners[rng.integers(0, len(corners), (n, 3))] * weights[..., None]).sum(axis=1)])

    return fill(_FIN_MM), fill(_FIN_HOLDER_MM), fill(_BODY_MM), fill(_CAMERA_MM)


def gap_to_object(joints: dict[str, float], gripper_pct: float, xy: np.ndarray, radius: float, height: float,
                  signs: dict, dims: dict, fins: bool = True) -> float:
    """Distance (mm) from the gripper to a standing cylinder; negative when they overlap.

    The camera, whose place is known less well, counts as CAMERA_GAP_MM - MIN_GAP_MM closer.
    `fins=False` leaves out the fins, which touch a held object.
    """
    tip, _pitch, _joints, rot = _fk_raw(joints, signs, dims)
    fin, holder, body, camera = _gripper_points()
    jaw = np.vstack([fin, holder]) if fins else holder
    jaw = jaw + (0.0, max(0.0, gripper_gap_mm(gripper_pct, dims) / 2.0), 0.0)
    aim = (*dims["aim_offset_mm"], 0.0)

    def nearest(points: np.ndarray) -> float:
        p = points @ rot.T + tip + aim
        return float(np.maximum(np.hypot(*(p[:, :2] - xy).T) - radius, p[:, 2] - height).min())

    return min(nearest(np.vstack([jaw, jaw * _JAW_MIRROR, body])), nearest(camera) - CAMERA_GAP_MM + MIN_GAP_MM)


def _deepest(at_center: dict[str, float], outward: np.ndarray, xy: tuple[float, float], diameter: float,
             height: float, signs: dict, dims: dict) -> float:
    """How far beyond the object's centre the TCP can go before palm or camera touch the object.

    `at_center` is the pose with the TCP on its centre at the hold height. Going deeper the
    TCP also goes down, so that the fins, which slope up towards the palm, hold at that height.
    """
    closed = gripper_pct_for_gap(diameter - 2.0 * SQUEEZE_MM, dims)
    for depth in np.arange(PAST_CENTER_MM[1], PAST_CENTER_MM[0] - 0.1, -1.0):
        # Moving the object the other way is the same as moving the gripper.
        spot, top = np.array(xy) - depth * outward, height + depth * SLOPE
        if (gap_to_object(at_center, FRONT_OPEN_PCT, spot, diameter / 2.0, top, signs, dims) >= MIN_GAP_MM
                and gap_to_object(at_center, closed, spot, diameter / 2.0, top, signs, dims, fins=False) >= 0.0):
            return float(depth)
    raise ValueError(f"the open gripper does not fit around it: it is {diameter:.0f} mm wide")


def plan_front(xy: tuple[float, float], diameter: float, height: float, target: tuple[float, float],
               home: dict[str, float], limits: dict, signs: dict, dims: dict,
               others: list[dict] | None = None) -> dict:
    """Joint waypoints that take the object standing at `xy` to `target` (mm).

    `others` are the other objects on the mat (placement.find_objects); the carried one
    must stay clear of them. Raises ValueError (IKError when out of reach) when it cannot be done safely.
    """
    if height > MAX_HEIGHT_MM:
        raise ValueError(f"it is about {height:.0f} mm tall; the front grip is made for up to {MAX_HEIGHT_MM:.0f} mm")
    axis = np.array([dims["base_offset_mm"][i] + 1000.0 * URDF_CHAIN[0][1][i] for i in (0, 1)])
    aim = np.array(dims["aim_offset_mm"], dtype=float)

    def polar(spot: tuple[float, float]) -> tuple[float, float]:
        out = np.subtract(spot, axis)
        return float(np.hypot(*out)), math.atan2(out[1], out[0])

    def pose(reach: float, turn: float, ahead: float, z: float) -> dict[str, float]:
        x, y = axis + (reach + ahead) * np.array([math.cos(turn), math.sin(turn)]) - aim
        return inverse_kinematics(x, y, z, pitch_deg=FRONT_PITCH_DEG, roll_deg=0.0, allow_pitch_relax=False,
                                  limits=limits, signs=signs, dims=dims)["targets"]

    def in_reach(name: str, spot: tuple[float, float], make) -> list[dict[str, float]]:
        try:
            return make()
        except IKError as exc:
            raise IKError(f"the arm cannot grip a tall object from the front at the {name} "
                          f"({spot[0]:.0f}, {spot[1]:.0f}) mm") from exc

    (r0, a0), (r1, a1) = polar(xy), polar(target)
    hold_z = HOLD_SHARE * height
    center = in_reach("pick spot", xy, lambda: [pose(r0, a0, 0.0, hold_z)])[0]
    past = _deepest(center, np.array([math.cos(a0), math.sin(a0)]), xy, diameter, height, signs, dims)
    grip_z = hold_z - past * SLOPE
    drive = np.linspace(-APPROACH_MM, past, math.ceil((APPROACH_MM + past) / 4.0) + 1)
    rise = np.arange(0.0, LIFT_MM + 0.1, 5.0)
    drop = [*rise[::-1], -SET_DOWN_MM]
    approach = in_reach("pick spot", xy, lambda: [pose(r0, a0, d, grip_z) for d in drive])
    lift = in_reach("pick spot", xy, lambda: [pose(r0, a0, past, grip_z + z) for z in rise])
    steps = max(2, math.ceil(max(abs(math.degrees(a1 - a0)) / 3.0, abs(r1 - r0) / 5.0)) + 1)
    way = [(r0 + (r1 - r0) * f, a0 + (a1 - a0) * f) for f in np.linspace(0.0, 1.0, steps)]
    lower = in_reach("drop spot", target, lambda: [pose(r1, a1, past, grip_z + z) for z in drop])
    leave = in_reach("drop spot", target, lambda: [pose(r1, a1, d, grip_z) for d in drive[::-1]])
    carry = in_reach("drop spot", target, lambda: [pose(r, a, past, grip_z + LIFT_MM) for r, a in way])

    raised = {"shoulder_lift": home["shoulder_lift"], "elbow_flex": RAISED_ELBOW_DEG, "wrist_flex": RAISED_WRIST_DEG,
              "wrist_roll": 0.0}
    before = {**raised, "shoulder_pan": approach[0]["shoulder_pan"]}
    after = {**raised, "shoulder_pan": leave[-1]["shoulder_pan"]}

    for name, spot, poses in (("in", xy, [before, *approach]), ("out", target, [*leave, after])):
        for a, b in zip(poses, poses[1:]):
            for f in np.linspace(0.0, 1.0, 12 if after in (a, b) or before in (a, b) else 3):
                at = {j: a[j] + (b[j] - a[j]) * f for j in b}
                if gap_to_object(at, FRONT_OPEN_PCT, np.array(spot), diameter / 2.0, height, signs, dims) < MIN_GAP_MM:
                    raise ValueError(f"the open gripper would touch the object on the way {name}: it is "
                                     f"{diameter:.0f} mm wide, or stands too close to the arm")
                if lowest_gripper_z(at, FRONT_OPEN_PCT, signs, dims) < MIN_LOW_MM:
                    raise ValueError(f"the gripper would come too close to the mat on the way {name}")
    held_at = [axis + r * np.array([math.cos(a), math.sin(a)]) for r, a in way]
    for o in others or []:
        room = diameter / 2.0 + o["length"] / 2.0 + OTHERS_GAP_MM
        if min(float(np.hypot(*(p - o["xy"]))) for p in held_at) < room:
            raise ValueError(f"another object at ({o['xy'][0]:.0f}, {o['xy'][1]:.0f}) mm is in the way of a tall one")
    seconds = max(3.0, abs(math.degrees(a1 - a0)) / CARRY_DEG_S, abs(r1 - r0) / CARRY_MM_S)
    return {"before": before, "approach": approach, "lift": lift, "carry": carry, "lower": lower, "leave": leave,
            "after": after, "carry_seconds": seconds, "hold_z": hold_z, "past_center": past, "from": tuple(xy), "to": tuple(target)}


def _go(arm: ArmPrimitives, targets: dict[str, float], seconds: float) -> None:
    targets = arm._clamp_targets(targets)
    cur = arm.live_joints()
    seconds = max(seconds, *(abs(targets[j] - cur[j]) / FOLD_SPEED_DEG_S for j in targets if j != "gripper" and j in cur))
    arm._send_go(targets, duration=seconds, wait=True)


def _held(arm: ArmPrimitives, when: str) -> bool:
    if arm.dry_run:
        return True
    holding, load, gap = arm.is_holding()
    arm._record("hold_check", when=when, holding=holding, load_pct=load, gap_px=gap)
    return holding


def carry_front(arm: ArmPrimitives, plan: dict, lean: Callable[[tuple, float, float], float | None] | None) -> None:
    """Run a plan_front route from Home to Home.

    `lean(xy, lift, pivot)` measures how far the held object leans (tall_objects.lean_deg);
    None does without. Raises RuntimeError when the grip fails, with the object back on its
    spot. When the object leans or is lost, the arm stays where it is and keeps its grip
    (MotionAborted): letting go or folding back could knock it over.
    """
    dims = arm.dims
    arm.dims = {**dims, "motion_duration_scale": max(SLOW_SCALE, float(dims["motion_duration_scale"]))}
    home = {j: v for j, v in arm.cfg["presets"]["Home"].items() if j != "gripper"}

    def check_upright(when: str, xy: tuple[float, float], lift: float) -> None:
        if lean is None or arm.dry_run:
            return
        time.sleep(0.8)  # let it stop swinging, and the camera catch up
        deg = lean(xy, lift, plan["hold_z"])
        arm._record("lean_check", when=when, lean_deg=None if deg is None else round(deg, 1))
        if deg is None or deg > MAX_LEAN_DEG:
            how = "is not seen upright" if deg is None else f"leans {deg:.0f} deg"
            raise MotionAborted(f"the tall object {how} in the grip ({when}), so the arm holds it still. Take hold of "
                                "it first, then open the gripper")

    def back_out(path: list[dict[str, float]], raised: dict[str, float]) -> None:
        arm.open_gripper(value=FRONT_OPEN_PCT, duration=2.5)
        if not arm.dry_run:
            time.sleep(0.3)  # let a rocking object settle
        arm._follow(path)
        _go(arm, raised, 3.0)
        _go(arm, home, 2.0)

    try:
        arm._record("front_grip", hold_z=round(plan["hold_z"], 1), past_center=plan["past_center"], carry_seconds=round(plan["carry_seconds"], 1))
        _go(arm, {**plan["before"], "gripper": FRONT_OPEN_PCT}, 2.0)
        _go(arm, plan["approach"][0], 3.0)
        arm._follow(plan["approach"])
        arm.close_gripper_force_limited()
        if not _held(arm, "closed"):
            back_out(plan["approach"][::-1], plan["before"])
            raise RuntimeError("the gripper closed on nothing in front of the tall object; press Plan again to retry")
        done = 0
        for up in LIFT_CHECKS_MM:
            step = round(up / 5.0)
            arm._follow(plan["lift"][done:step + 1], lifting=True)
            if not _held(arm, f"lifted {up:.0f} mm"):
                if done:
                    raise MotionAborted("the tall object slipped while it was lifted; the arm holds still, look at it "
                                        "before moving on")
                arm._follow(plan["lift"][:step + 1][::-1])
                back_out(plan["approach"][::-1], plan["before"])
                raise RuntimeError("the tall object did not come up with the grip, so it was left where it stands; "
                                   "it may be too heavy")
            check_upright(f"lifted {up:.0f} mm", plan["from"], up)
            done = step
        arm._follow(plan["carry"], lifting=True, seconds=plan["carry_seconds"])
        if not _held(arm, "carried"):
            raise MotionAborted("the tall object slipped on the way; the arm holds still, look at it before moving on")
        check_upright("carried", plan["to"], LIFT_MM)
        arm._follow(plan["lower"])
        check_upright("set down", plan["to"], 0.0)
        back_out(plan["leave"], plan["after"])
    finally:
        arm.dims = dims
