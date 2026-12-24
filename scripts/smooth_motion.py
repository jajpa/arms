"""Follow a joint path in one continuous motion, correcting droop on the way.

The servos hold position with a proportional loop only, so gravity and friction leave
them a few degrees short of every goal, by a different amount going up than going down.
Here each joint's error against the path is integrated into a trim that is added to its
goal while the arm moves, so the arm need not stop to be measured.

Joint signs: a sagging arm reads positive shoulder_lift and elbow_flex errors, so
negative trim holds it up.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable

RATE_HZ = 50.0
# How far the servos trail a moving goal; the path is compared with its own past by this much.
SERVO_LAG_S = 0.1
TRIM_GAIN_PER_S = 3.0
# Error below which the trim rests, so it does not hunt across the servo's friction band.
TRIM_DEADBAND_DEG = 0.25
# Trim limits (deg). Holding up needs up to 6; pushing down is kept small, because an arm
# that rests on something reads as "too high" and would otherwise press harder and harder.
HOLD_UP_DEG = 9.0
PUSH_DOWN_DEG = 3.0
SIDE_TRIM_DEG = 3.0
LIFTING_JOINTS = ("shoulder_lift", "elbow_flex")
# Trim stuck at its hold-up limit for this long: more droop than can be corrected.
OVERLOAD_S = 0.4
# After the path ends: wait until every joint is this close, at most SETTLE_MAX_S.
SETTLE_TOL_DEG = 0.5
SETTLE_MAX_S = 1.2
# The first path point must be about where the arm was sent last (deg).
START_TOL_DEG = 12.0


class DroopError(RuntimeError):
    """The arm sags more than the trim may correct."""


def _limits(joint: str) -> tuple[float, float]:
    return (-HOLD_UP_DEG, PUSH_DOWN_DEG) if joint in LIFTING_JOINTS else (-SIDE_TRIM_DEG, SIDE_TRIM_DEG)


def _clip(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


class Path:
    """Joint waypoints timed by joint travel, easing in and out."""

    def __init__(self, points: list[dict[str, float]], duration: float, max_speed_deg_s: float):
        if len(points) < 2 or any(p.keys() != points[0].keys() for p in points):
            raise ValueError("a path needs at least two points with the same joints")
        self.points = points
        travel = [max(abs(b[j] - a[j]) for j in a) for a, b in zip(points, points[1:])]
        # A floor keeps stretches where the joints barely turn from being skipped over.
        floor = max(sum(travel) / len(travel) * 0.5, 1e-6)
        self.ends = [0.0]
        for t in travel:
            self.ends.append(self.ends[-1] + max(t, floor))
        # The easing below peaks at 1.5 times the average speed.
        self.duration = max(float(duration), 1.5 * self.ends[-1] / max_speed_deg_s)

    def at(self, t: float) -> dict[str, float]:
        u = _clip(t / self.duration, 0.0, 1.0)
        s = u * u * (3.0 - 2.0 * u) * self.ends[-1]
        i = 1
        while i < len(self.ends) - 1 and self.ends[i] < s:
            i += 1
        f = (s - self.ends[i - 1]) / (self.ends[i] - self.ends[i - 1])
        a, b = self.points[i - 1], self.points[i]
        return {j: a[j] + (b[j] - a[j]) * f for j in a}


def follow(
    path: Path,
    last_goal: dict[str, float],
    read: Callable[[], dict[str, float]],
    send: Callable[[dict[str, float]], bool],
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, float]:
    """Run `path`; return each joint's final error (deg).

    `last_goal` is where the arm was last sent: the trim it already carries is kept, so
    the motion starts without a jump. `send` returns False to stop. Raises DroopError
    when the arm cannot be held up; it is then still holding its last goal.
    """
    first = path.points[0]
    far = {j: round(last_goal[j] - first[j], 1) for j in first if abs(last_goal[j] - first[j]) > START_TOL_DEG}
    if far:
        raise ValueError(f"the arm is not at the start of the path (degrees off: {far})")
    trim = {j: _clip(last_goal[j] - first[j], *_limits(j)) for j in first}

    start = last = clock()
    past: deque[tuple[float, dict[str, float]]] = deque([(0.0, first)])
    overloaded_since = None
    while True:
        now = clock()
        t, dt, last = now - start, min(now - last, 0.1), now
        while len(past) > 1 and past[1][0] <= t - SERVO_LAG_S:
            past.popleft()
        pos = read()
        error = {j: pos[j] - past[0][1][j] for j in first}
        for j, e in error.items():
            if abs(e) > TRIM_DEADBAND_DEG:
                trim[j] = _clip(trim[j] - TRIM_GAIN_PER_S * e * dt, *_limits(j))
        stuck = any(trim[j] <= -HOLD_UP_DEG and error[j] > SETTLE_TOL_DEG for j in LIFTING_JOINTS if j in trim)
        overloaded_since = (overloaded_since if overloaded_since is not None else now) if stuck else None
        if overloaded_since is not None and now - overloaded_since >= OVERLOAD_S:
            raise DroopError(f"the arm sags more than the {HOLD_UP_DEG:.0f} degrees that can be corrected")

        ref = path.at(t)
        past.append((t, ref))
        if not send({j: ref[j] + trim[j] for j in ref}):
            return error
        over = t - path.duration
        if over >= SERVO_LAG_S and all(abs(e) <= SETTLE_TOL_DEG for e in error.values()) or over >= SETTLE_MAX_S:
            return error
        sleep(max(0.0, 1.0 / RATE_HZ - (clock() - now)))


class _FakeArm:
    """Joints with lag, friction and gravity: they stop short by a different amount each way."""

    def __init__(self, goal: dict[str, float], gravity: dict[str, float], friction: float):
        self.goal, self.gravity, self.friction = dict(goal), gravity, friction
        self.pos, self.now, self.trace = dict(goal), 0.0, []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        for j, goal in self.goal.items():
            pull = goal + self.gravity.get(j, 0.0) - self.pos[j]
            if abs(pull) > self.friction:
                self.pos[j] += (pull - (self.friction if pull > 0 else -self.friction)) * min(1.0, seconds / 0.08)

    def send(self, goal: dict[str, float]) -> bool:
        self.trace.append((self.now, dict(goal), dict(self.pos)))
        self.goal = dict(goal)
        return True


def run_selftest() -> int:
    top = {"shoulder_pan": -2.0, "shoulder_lift": 16.0, "elbow_flex": -43.0, "wrist_flex": 95.0}
    low = {"shoulder_pan": -2.0, "shoulder_lift": 46.0, "elbow_flex": -57.0, "wrist_flex": 98.0}
    points = [{j: top[j] + (low[j] - top[j]) * i / 10 for j in top} for i in range(11)]

    def run(arm, pts, seconds=2.0):
        arm.trace.clear()
        return follow(Path(pts, seconds, 40.0), arm.goal, lambda: dict(arm.pos), arm.send, arm.clock, arm.sleep)

    for gravity in (0.0, 1.5, 3.5):
        arm = _FakeArm(top, {"shoulder_lift": gravity, "elbow_flex": gravity / 2}, friction=1.5)
        for pts in (points, points[::-1]):
            left = run(arm, pts)
            assert max(abs(e) for e in left.values()) <= 0.8, (gravity, left)
            for (t0, g0, _), (t1, g1, _) in zip(arm.trace, arm.trace[1:]):
                # Path speed plus the trim's: no jump anywhere, the start included.
                assert max(abs(g1[j] - g0[j]) for j in g0) <= 0.8 + 3.0 * 0.03 * 6, (gravity, t1)
            # Never sagging far below the path near the table.
            assert max(p["shoulder_lift"] for _, _, p in arm.trace) <= low["shoulder_lift"] + 1.5

    arm = _FakeArm(top, {"shoulder_lift": 15.0}, friction=1.0)
    try:
        run(arm, points)
    except DroopError:
        pass
    else:
        raise AssertionError("an arm that cannot be held up must stop")

    # Blocked from below: the goal must not run away downwards.
    arm = _FakeArm(top, {}, friction=0.5)
    arm_read = lambda: {**arm.pos, "shoulder_lift": min(arm.pos["shoulder_lift"], 35.0)}  # noqa: E731
    follow(Path(points, 2.0, 40.0), arm.goal, arm_read, arm.send, arm.clock, arm.sleep)
    assert arm.goal["shoulder_lift"] <= low["shoulder_lift"] + PUSH_DOWN_DEG

    try:
        follow(Path(points[::-1], 2.0, 40.0), top, lambda: top, arm.send, arm.clock, arm.sleep)
    except ValueError:
        pass
    else:
        raise AssertionError("a path that starts elsewhere must be refused")
    print("SMOOTH MOTION SELFTEST PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_selftest())
