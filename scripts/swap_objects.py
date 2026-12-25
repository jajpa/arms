#!/usr/bin/env python3
"""Exchange the places of the two objects lying on the mat.

    scripts/swap_objects.py            # show what would be done
    scripts/swap_objects.py --execute  # do it (the web console must be running)

The first object waits at PARK_MM while the second takes its place. The gripper load
cannot tell whether a small light object is held, so every transfer is judged by the
overhead camera: the object must be seen at its new place before the next one starts.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import requests

from kinematics import plan_grasp
from primitives import ArmPrimitives
from vlm_agent import load_homography

CAMERA_CONFIG = Path(__file__).resolve().parent.parent / "config" / "camera.json"
URL = "http://127.0.0.1:8765"
PARK_MM = (215.0, 0.0)
MARKER_HALF_MM = 21.0  # printed square and a margin
SEARCH_MM = (160.0, 285.0, -120.0, 120.0)  # x, y range: the mat clear of the folded gripper and the captions
PX_PER_MM = 4
MIN_AREA_MM2 = 120.0
COLOUR_DIFF = 6.0  # Lab chroma distance from the paper; shadows stay below it
DARK_DIFF = 90.0  # Lab lightness below the paper, for black objects
PLACED_MM = 15.0  # an object seen this close to its target has arrived
ATTEMPTS = 2
SQUEEZE_PCT = 25.0  # firm enough for a small object, gentler than a normal grip


def grab_frame() -> np.ndarray:
    data = requests.get(f"{URL}/api/vision/frame.jpg?grid=0&overlay=0", timeout=10)
    data.raise_for_status()
    status = requests.get(f"{URL}/api/vision/status", timeout=10).json()
    if status["camera"]["mode"] != "live":
        raise RuntimeError("the overhead camera is offline")
    return cv2.imdecode(np.frombuffer(data.content, np.uint8), cv2.IMREAD_COLOR)


def markers_mm(H: np.ndarray) -> list[tuple[float, float]]:
    """Centres of the printed markers in the arm's table frame."""
    px = json.loads(CAMERA_CONFIG.read_text())["markers_px"].values()
    seen = [H @ [u, v, 1.0] for u, v in px]
    return [(p[0] / p[2], p[1] / p[2]) for p in seen]


def find_objects(frame: np.ndarray) -> list[dict]:
    """Objects on the mat, largest first: centre, size (mm), long axis (deg), mean colour."""
    x0, x1, y0, y1 = SEARCH_MM
    H, _ = load_homography(frame.shape[1], frame.shape[0])
    to_top = np.array([[0, PX_PER_MM, -y0 * PX_PER_MM], [PX_PER_MM, 0, -x0 * PX_PER_MM], [0, 0, 1.0]])
    size = (int((y1 - y0) * PX_PER_MM), int((x1 - x0) * PX_PER_MM))
    top = cv2.warpPerspective(frame, to_top @ H, size)  # rows: x, columns: y
    lab = cv2.cvtColor(cv2.GaussianBlur(top, (5, 5), 0).astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    paper = cv2.blur(cv2.medianBlur(cv2.resize(top, None, fx=0.25, fy=0.25), 91), (31, 31))
    paper = cv2.cvtColor(cv2.resize(paper, size).astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    diff = lab - paper
    mask = ((np.hypot(diff[..., 1], diff[..., 2]) > COLOUR_DIFF) | (diff[..., 0] < -DARK_DIFF * 0.5)).astype(np.uint8)
    for mx, my in markers_mm(H):
        a = [int((v - o) * PX_PER_MM) for v, o in ((my - MARKER_HALF_MM, y0), (mx - MARKER_HALF_MM, x0))]
        b = [int((v - o) * PX_PER_MM) for v, o in ((my + MARKER_HALF_MM, y0), (mx + MARKER_HALF_MM, x0))]
        cv2.rectangle(mask, a, b, 0, -1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    found = []
    for blob in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        if cv2.contourArea(blob) < MIN_AREA_MM2 * PX_PER_MM**2:
            continue
        inside = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(inside, [blob], -1, 1, -1)
        mm = np.argwhere(inside).astype(np.float64) / PX_PER_MM + (x0, y0)
        _, axes = np.linalg.eigh(np.cov((mm - mm.mean(axis=0)).T))
        spans = mm @ axes  # columns: across the object, along it
        low, high = spans.min(axis=0), spans.max(axis=0)
        found.append({"xy": tuple(float(v) for v in axes @ ((low + high) / 2.0)),
                      "width": float(high[0] - low[0]), "length": float(high[1] - low[1]),
                      "axis": math.degrees(math.atan2(axes[1, 1], axes[0, 1])) % 180.0,
                      "colour": [float(v) for v in cv2.mean(lab, inside)[1:3]]})
    return sorted(found, key=lambda o: -o["length"] * o["width"])


def same_object(obj: dict, seen: list[dict]) -> dict:
    """The one in `seen` that looks like `obj` (colour)."""
    if not seen:
        raise RuntimeError("no object is visible on the mat")
    best = min(seen, key=lambda o: math.dist(o["colour"], obj["colour"]))
    if math.dist(best["colour"], obj["colour"]) > 10.0:
        raise RuntimeError(f"an object is no longer visible on the mat: {describe(obj)}")
    return best


def describe(obj: dict) -> str:
    return (f"({obj['xy'][0]:.0f}, {obj['xy'][1]:.0f}) mm, {obj['length']:.0f} x {obj['width']:.0f} mm, "
            f"colour a/b {obj['colour'][0]:.0f}/{obj['colour'][1]:.0f}")


def check(arm: ArmPrimitives, obj: dict, places: list[tuple[float, float]]) -> None:
    """Raise before anything moves when the object is too wide or a place is out of reach."""
    room = float(arm.dims["gripper_max_span_mm"]) - 2.0 * float(arm.dims["grasp_clearance_mm"])
    if obj["width"] > room:
        raise ValueError(f"object {describe(obj)} is too wide for the gripper ({room:.0f} mm)")
    for x, y in places:
        plan_grasp(*arm._aim(x, y), float(arm.dims["hover_z_mm"]), float(arm.dims["grasp_pitch_deg"]),
                   closing_axis_deg=obj["axis"] + 90.0, limits=arm.limits, signs=arm.signs, dims=arm.dims)


def transfer(arm: ArmPrimitives, obj: dict, target: tuple[float, float]) -> dict:
    """Move `obj` to `target` and return it as the camera sees it there."""
    for attempt in range(1, ATTEMPTS + 1):
        print(f"  attempt {attempt}: {describe(obj)} -> ({target[0]:.0f}, {target[1]:.0f})", flush=True)
        arm.pick(*obj["xy"], width_mm=obj["width"], closing_axis_deg=(obj["axis"] + 90.0) % 180.0,
                 squeeze_pct=SQUEEZE_PCT)
        arm.place(*target)
        arm.home(keep_gripper=True)
        obj = same_object(obj, find_objects(grab_frame()))
        off = math.dist(obj["xy"], target)
        print(f"    now at ({obj['xy'][0]:.0f}, {obj['xy'][1]:.0f}), {off:.1f} mm off", flush=True)
        if off <= PLACED_MM:
            return obj
    raise RuntimeError(f"the object did not reach ({target[0]:.0f}, {target[1]:.0f}) in {ATTEMPTS} attempts")


def swap(execute: bool) -> None:
    objects = find_objects(grab_frame())
    print("found:", *(f"  {describe(o)}" for o in objects), sep="\n")
    if len(objects) != 2:
        raise RuntimeError(f"need exactly two objects on the mat, found {len(objects)}")
    large, small = objects
    if math.dist(large["colour"], small["colour"]) < 10.0:
        raise RuntimeError("the two objects look too much alike to tell them apart")
    if min(math.dist(o["xy"], PARK_MM) for o in objects) < 60.0:
        raise RuntimeError(f"the waiting place {PARK_MM} is taken")
    place_large, place_small = large["xy"], small["xy"]
    arm = ArmPrimitives(url=URL)
    check(arm, small, [place_small, PARK_MM, place_large])
    check(arm, large, [place_large, place_small])
    if not execute:
        print("both can be gripped and every place is in reach; run with --execute to swap them")
        return
    try:
        print("1/3 small object to the waiting place")
        small = transfer(arm, small, PARK_MM)
        print("2/3 large object to the small one's place")
        transfer(arm, same_object(large, find_objects(grab_frame())), place_small)
        print("3/3 small object to the large one's place")
        transfer(arm, same_object(small, find_objects(grab_frame())), place_large)
    except Exception:
        arm.stop()
        raise
    finally:
        for e in arm.history:
            peaks = e.get("peak_load_pct")
            if peaks and max(peaks.values()) > 38.0:
                print("  high load:", e["action"], peaks)
    arm.safe_release()
    print("done: the objects have changed places")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--execute", action="store_true", help="move the arm")
    try:
        swap(parser.parse_args().execute)
    except (RuntimeError, ValueError, TimeoutError, requests.RequestException) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
