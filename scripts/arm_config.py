#!/usr/bin/env python3
"""Shared loader for the repository's arm configuration.

Every Python tool reads config/arm.json so a clone carries the same port,
arm id, calibration directory, presets, and safety thresholds.
"""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "arm.json"
REPLAYS_PATH = ROOT / "config" / "replays.json"


def load_config():
    data = json.loads(CONFIG_PATH.read_text())
    data["port"] = os.path.expanduser(data["port"])
    cal_dir = Path(os.path.expanduser(data.get("calibration_dir", "config/calibration")))
    if not cal_dir.is_absolute():
        cal_dir = ROOT / cal_dir
    data["calibration_dir"] = str(cal_dir)
    data["calibration_file"] = str(cal_dir / f"{data['arm_id']}.json")
    data.setdefault("safety", {})
    data["safety"].setdefault("overload_pct", 80.0)
    data["safety"].setdefault("overload_seconds", 10.0)
    data["safety"].setdefault("overload_status_min_load_pct", 50.0)
    data["safety"].setdefault("interval", 0.5)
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
