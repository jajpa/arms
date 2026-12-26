#!/usr/bin/env python3
"""Exchange the places of the two objects lying on the mat.

    scripts/swap_objects.py            # show what would be done
    scripts/swap_objects.py --execute  # do it (the web console must be running)

The first object waits at PARK_MM while the second takes its place. The gripper load
cannot tell whether a small light object is held, so every transfer is judged by the
overhead camera: the object must be seen at its new place before the next one starts.
"""

import argparse
import math
import sys

import cv2
import numpy as np
import requests

from kinematics import plan_approach
from placement import correct_placement, find_objects
from primitives import SQUEEZE_PCT, ArmPrimitives
from vlm_agent import load_homography

URL = "http://127.0.0.1:8765"
PARK_MM = (215.0, 0.0)
PLACED_MM = 15.0  # an object seen this close to its target has arrived
ATTEMPTS = 2


def grab_frame() -> np.ndarray:
    data = requests.get(f"{URL}/api/vision/frame.jpg?grid=0&overlay=0", timeout=10)
    data.raise_for_status()
    status = requests.get(f"{URL}/api/vision/status", timeout=10).json()
    if status["camera"]["mode"] != "live":
        raise RuntimeError("the overhead camera is offline")
    return cv2.imdecode(np.frombuffer(data.content, np.uint8), cv2.IMREAD_COLOR)


def look() -> list[dict]:
    frame = grab_frame()
    return find_objects(frame, homography(frame))


def homography(frame: np.ndarray) -> np.ndarray:
    return load_homography(frame.shape[1], frame.shape[0])[0]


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
        plan_approach(x, y, float(arm.dims["grasp_z_mm"]), closing_axis_deg=obj["axis"] + 90.0,
                      limits=arm.limits, signs=arm.signs, dims=arm.dims)


def transfer(arm: ArmPrimitives, obj: dict, target: tuple[float, float], exact: bool = True) -> dict:
    """Move `obj` to `target` and return it as the camera sees it there; `exact` also corrects a small miss."""
    for attempt in range(1, ATTEMPTS + 1):
        print(f"  attempt {attempt}: {describe(obj)} -> ({target[0]:.0f}, {target[1]:.0f})", flush=True)
        closing = (obj["axis"] + 90.0) % 180.0
        arm.pick(*obj["xy"], width_mm=obj["width"], closing_axis_deg=closing, squeeze_pct=SQUEEZE_PCT,
                 min_tilt_deg=arm.tilt_to_place(*target, closing))
        arm.place(*target)
        arm.home(keep_gripper=True)
        obj = same_object(obj, look())
        off = math.dist(obj["xy"], target)
        print(f"    now at ({obj['xy'][0]:.0f}, {obj['xy'][1]:.0f}), {off:.1f} mm off", flush=True)
        if off > PLACED_MM:
            continue
        if exact:
            obj = correct_placement(arm, target, grab_frame, homography(grab_frame())) or obj
            for e in arm.history:
                if e["action"] == "placement_check" and e["target"] == [round(v, 1) for v in target]:
                    print(f"    check: seen {e['seen']}, {e.get('off_mm')} mm off, correcting: {e.get('correcting')}")
        return obj
    raise RuntimeError(f"the object did not reach ({target[0]:.0f}, {target[1]:.0f}) in {ATTEMPTS} attempts")


def swap(execute: bool) -> None:
    objects = look()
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
        small = transfer(arm, small, PARK_MM, exact=False)
        print("2/3 large object to the small one's place")
        transfer(arm, same_object(large, look()), place_small)
        print("3/3 small object to the large one's place")
        transfer(arm, same_object(small, look()), place_large)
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
