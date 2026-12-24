#!/usr/bin/env python3
"""Shared loader for the repository's arm configuration.

Every Python tool reads config/arm.json so a clone carries the same port,
arm id, calibration directory, presets, and safety thresholds. Importing this also
routes the tool's motor access through the motor guard.
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import motor_guard.hook  # noqa: E402, F401

# Letting the arm go: Home, stand still, lower to `rest_pose`, torque off.
RELEASE_SPEED_DEG_S = 40.0
RELEASE_LOWER_SECONDS = 2.0
RELEASE_SETTLE_SECONDS = 0.5
# Joints hold up to ~4 deg short of their goal under the arm's own weight.
RELEASE_TOLERANCE_DEG = 6.0

CONFIG_PATH = ROOT / "config" / "arm.json"
REPLAYS_PATH = ROOT / "config" / "replays.json"


def load_config():
    data = json.loads(CONFIG_PATH.read_text())
    data["port"] = os.path.expanduser(data["port"])
    cal_dir = Path(os.path.expanduser(data.get("calibration_dir", "config/calibration")))
    if not cal_dir.is_absolute():
        cal_dir = ROOT / cal_dir
    data["calibration_dir"] = cal_dir
    data["calibration_file"] = str(cal_dir / f"{data['arm_id']}.json")
    data.setdefault("safety", {})
    data["safety"].setdefault("collision", {})
    collision = data["safety"]["collision"]
    collision.setdefault("enabled", True)
    collision.setdefault("load_pct", 35.0)
    collision.setdefault("load_delta_pct", 20.0)
    collision.setdefault("samples", 3)
    collision.setdefault("interval", 0.05)
    collision.setdefault("active_seconds", 0.3)
    collision.setdefault("backoff_deg", 2.0)
    collision.setdefault("gripper", False)
    return data


def connect_follower(robot):
    """Connect without dropping an arm that is already held.

    LeRobot's own connect() turns the torque off while it writes the motor settings.
    Those settings are stored in the motors, so a held arm does not need them again.
    It also turns the torque off when the object is garbage collected, as on exit.
    """
    robot.config.disable_torque_on_disconnect = False
    robot.bus.connect()
    if not any(robot.bus.sync_read("Torque_Enable", normalize=False, num_retry=3).values()):
        robot.configure()


def release_seconds(start, targets):
    """Duration of the move to Home, at RELEASE_SPEED_DEG_S for the joint with the longest way."""
    return max([1.5, *(abs(v - start[j]) / RELEASE_SPEED_DEG_S for j, v in targets.items())])


def far_from(pose, joints):
    """{joint: error} for the joints of `pose` that are not where it wants them."""
    off = {j: round(joints[j] - v, 1) for j, v in pose.items()}
    return {j: d for j, d in off.items() if abs(d) > RELEASE_TOLERANCE_DEG}


def load_replays():
    if not REPLAYS_PATH.is_file():
        return []
    data = json.loads(REPLAYS_PATH.read_text())
    return data if isinstance(data, list) else []


def save_replays(replays):
    REPLAYS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = REPLAYS_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(replays, indent=2) + "\n")
    tmp.replace(REPLAYS_PATH)
