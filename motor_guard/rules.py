"""The protection rules, as plain logic: no serial port, no clock, no threads.

The torque of an energized motor is cut when

1. its load stays at or above `load_limit_pct` for `load_seconds`: it is stalled;
2. its temperature is above `temperature_limit_c`;
3. the servo itself reports overheating or overcurrent for `alarm_seconds`.
"""

import json
from dataclasses import dataclass, field, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "motor_guard.json"

ALARM_BITS = 0x04 | 0x08  # servo status register: temperature, current


@dataclass(frozen=True)
class Limits:
    motors: dict[str, int] = field(default_factory=dict)
    load_limit_pct: float = 50.0
    load_seconds: float = 1.0
    temperature_limit_c: float = 40.0
    alarm_seconds: float = 10.0
    # A stalled servo's load flickers: a dip shorter than this does not restart the timer.
    dip_seconds: float = 0.3
    # Consecutive reads. About 1 in 100 temperatures from the wrist and gripper motors is
    # wrong by up to 20 C, sometimes two in a row; real heat is there in every read.
    temperature_samples: int = 5
    # Every goal is refused for this long after a torque cut, which ends a running motion loop.
    hold_seconds: float = 1.0
    # A motor whose load has not been read for this long may not be driven.
    blind_seconds: float = 1.0
    interval: float = 0.1


def load_limits(path: Path = CONFIG_PATH) -> Limits:
    data = json.loads(path.read_text())
    unknown = set(data) - {f.name for f in fields(Limits)}
    if unknown:
        raise ValueError(f"unknown settings in {path}: {sorted(unknown)}")
    return Limits(**data)


@dataclass(frozen=True)
class Verdict:
    """Cut the torque of this motor, now."""

    reason: str  # "load", "temperature" or "alarm"
    seconds: float


class MotorWatch:
    """Timers of one motor. Feed it every sample; it says when to cut the torque."""

    def __init__(self, limits: Limits):
        self.limits = limits
        self.reset()

    def reset(self) -> None:
        self.over_since = None
        self.last_over = 0.0
        self.hot_samples = 0
        self.alarm_since = None

    def judge(self, now: float, load_pct: float, temperature_c: float, status: int = 0) -> Verdict | None:
        lim = self.limits

        self.hot_samples = self.hot_samples + 1 if temperature_c > lim.temperature_limit_c else 0
        if self.hot_samples >= lim.temperature_samples:
            return Verdict("temperature", 0.0)

        if not status & ALARM_BITS:
            self.alarm_since = None
        elif self.alarm_since is None:
            self.alarm_since = now
        elif now - self.alarm_since >= lim.alarm_seconds:
            return Verdict("alarm", now - self.alarm_since)

        if abs(load_pct) < lim.load_limit_pct:
            return None
        if self.over_since is None or now - self.last_over > lim.dip_seconds:
            self.over_since = now
        self.last_over = now
        held = now - self.over_since
        return Verdict("load", held) if held >= lim.load_seconds else None
