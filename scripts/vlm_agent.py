#!/usr/bin/env python3
"""Stateless plain-language VLM planner for the SO-101 arm (human-in-the-loop)."""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import math
import re
import sys
import threading
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_config import ROOT, load_config, load_replays  # noqa: E402
from front_grip import carry_front, plan_front  # noqa: E402
from kinematics import (  # noqa: E402
    IKError,
    load_dims,
    load_limits,
    load_signs,
    plan_approach,
)
from placement import SEARCH_MM, correct_placement, find_objects, object_near  # noqa: E402
from primitives import ArmPrimitives  # noqa: E402
from tall_objects import drawn_outline, find_tall, lean_deg, top_in_view  # noqa: E402
from test_vlm import make_synthetic_desk, strip_code_fences  # noqa: E402

CAMERA_CFG_PATH = ROOT / "config" / "camera.json"
LOGS_DIR = ROOT / ".vlm_logs"
MARKER_MM = 32.0  # printed marker size on the mat (camera.py --generate-mat)
DROP_MARGIN_MM = 5.0  # kept free between a set-down object and a marker
TALL_MOVED_MM = 15.0  # a tall object found further than this from its place in the plan was moved
# Less free memory than this and no run starts: when it ran out (0.6 GB left), the console
# froze, lost the motors and the arm sagged on restart, which would drop a held object.
MIN_FREE_MEMORY_GB = 3.0
UNKNOWN_DROP_MM = 75.0  # side of the square assumed for an object that could not be measured
AREAS_Y_MM = {"left": (-math.inf, -25.0), "middle": (-25.0, 25.0), "right": (25.0, math.inf)}  # as the camera sees the mat
_AREA_WORDS = {"left": "left", "middle": "middle|cent(?:er|re)", "right": "right"}
_PUT = r"\b(?:put|place|move|drop|set|bring|carry|lay|slide|push)\b"
_BY_OBJECT = r"\b(?:next to|beside|near|close to|between|behind|in front of|on top of)\b"
AREA_STEP_MM = 5.0  # grid on which a free spot in a named part of the mat is looked for
AREA_RETRY_MM = 20.0  # after a spot the arm cannot serve, the next one tried is at least this far from it (a try takes up to 1 s)
NEIGHBOUR_GAP_MM = 30.0  # room for the opening jaws between a set-down object and the others


def load_homography(width: int, height: int) -> tuple[np.ndarray, str]:
    """Load homography from config/camera.json, or build a synthetic 1280x720 tabletop map."""
    if CAMERA_CFG_PATH.is_file():
        data = json.loads(CAMERA_CFG_PATH.read_text())
        if isinstance(data, dict) and isinstance(data.get("homography"), list):
            H = np.array(data["homography"], dtype=np.float64)
            if H.shape == (3, 3):
                return H, "config/camera.json"

    sx = width / 1280.0
    sy = height / 720.0
    src_pts = np.array(
        [
            [40.0 * sx, 40.0 * sy],
            [1240.0 * sx, 40.0 * sy],
            [1240.0 * sx, 680.0 * sy],
            [40.0 * sx, 680.0 * sy],
        ],
        dtype=np.float32,
    )
    dst_pts = np.array(
        [
            [270.0, 110.0],
            [270.0, -110.0],
            [140.0, -110.0],
            [140.0, 110.0],
        ],
        dtype=np.float32,
    )
    H, _ = cv2.findHomography(src_pts, dst_pts)
    return H, "synthetic_default"


def pixel_to_table_mm(H: np.ndarray, u_px: float, v_px: float) -> tuple[float, float]:
    """Project image pixel (u_px, v_px) onto table (x_mm, y_mm)."""
    vec = np.array([float(u_px), float(v_px), 1.0], dtype=np.float64)
    out = H @ vec
    if abs(out[2]) < 1e-9:
        raise ValueError("homography projection divided by zero")
    return round(float(out[0] / out[2]), 2), round(float(out[1] / out[2]), 2)


def _resize_for_vlm(img: np.ndarray, max_w: int = 1280, max_h: int = 720) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(1.0, max_w / w, max_h / h)
    if scale >= 1.0:
        return img
    return cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)


def _build_system_prompt(replay_names: list[str]) -> str:
    replays_str = ", ".join(f'"{n}"' for n in replay_names) if replay_names else "(none)"
    return (
        "You are a robot manipulation planner looking down at a tabletop workspace.\n"
        "Given an image of the table and a user instruction, return ONLY a valid JSON object "
        "(no markdown prose) matching this schema:\n"
        "{\n"
        '  "summary": "short 1-sentence plan",\n'
        '  "targets": [{"label": "name", "point": [x, y], "bbox_2d": [x1, y1, x2, y2]}],\n'
        '  "steps": [\n'
        '    {"tool": "hover", "point": [x, y], "label": "..."},\n'
        '    {"tool": "pick", "point": [x, y], "label": "..."},\n'
        '    {"tool": "place", "point": [x, y], "label": "..."},\n'
        '    {"tool": "open_gripper"},\n'
        '    {"tool": "close_gripper"},\n'
        '    {"tool": "home"},\n'
        '    {"tool": "run_replay", "name": "<exact replay name>"},\n'
        '    {"tool": "clarify", "question": "<why clarification is needed>"}\n'
        "  ]\n"
        "}\n\n"
        "Rules:\n"
        "1. All coordinates MUST use 0-1000 normalized [x, y] where (0, 0) is top-left and (1000, 1000) is bottom-right.\n"
        "2. For pick/hover, set \"point\" to the center/base grasp point of the target object. "
        "For place \"next to\" an object, pick an empty table spot beside it (do not drop directly on top of it).\n"
        f"3. For expressive gestures (wave, nod, dance, shake head, yawn, idle, startled, etc.), "
        f"use \"run_replay\" with an exact name from: [{replays_str}]. Do NOT use pick/place for gestures.\n"
        "4. CRITICAL: If the requested object is NOT visible in the image, or the command is ambiguous, "
        "return ONLY a single {\"tool\": \"clarify\", \"question\": \"...\"} step and an empty \"targets\": [] list. "
        "NEVER guess or substitute a different object.\n"
        "5. The arm's parallel-jaw gripper opens its jaws before lowering onto an object, then closes with "
        "force-limited control (it backs off when the gripper load exceeds a threshold so the servo does not "
        "stall or overheat). The wrist does NOT rotate during a grasp (wrist_roll stays 0), so the gripper "
        "always approaches straight down. Plan a single hover + pick for a grasp; do not add extra orientation steps."
    )


def names_area(text: str, area: str) -> bool:
    """Whether `text` asks to put something down in a part of the mat itself ("on the left side"),
    not beside an object ("left of the box"). The model is not asked: it mixes these up."""
    part = (rf"\b(?:{_AREA_WORDS[area]})(?:[ -](?:hand|side|corner|edge|part|half|cent(?:er|re)))*\s*"
            r"(?:$|[.,;!?\"]|(?:and|then|please)\b|of (?:the |my )?(?:mat|table|desk|paper|workspace)\b)")
    return any(re.search(part, said) and not re.search(_BY_OBJECT, said)
               for said in re.split(_PUT, text.lower())[1:])


def plan_from_image(
    img: np.ndarray,
    instruction: str,
    vlm_url: str = "http://127.0.0.1:8081/v1/chat/completions",
    timeout: int = 120,
    followup: str | None = None,
) -> dict:
    """Send a stateless VLM request to plan robot steps from a camera frame.

    `followup` appends extra context (e.g. a clarification question the planner
    asked plus the user's answer) so a multi-turn clarification conversation can
    re-plan with the same image and original instruction.
    """
    resized = _resize_for_vlm(img)
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError("failed to JPEG-encode image")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    replay_names = [r.get("name", "") for r in load_replays() if r.get("name")]
    sys_prompt = _build_system_prompt(replay_names)

    user_text = f"Instruction: {instruction}"
    if followup:
        user_text += f"\n\n{followup}"

    payload = {
        "model": "qwen3-vl-8b",
        "temperature": 0.0,
        "max_tokens": 768,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": user_text},
                ],
            },
        ],
    }

    t0 = time.monotonic()
    resp = requests.post(vlm_url, json=payload, timeout=timeout)
    elapsed = time.monotonic() - t0
    resp.raise_for_status()
    data = resp.json()

    raw = data["choices"][0]["message"]["content"]
    cleaned = strip_code_fences(raw)
    parsed = json.loads(cleaned)
    if isinstance(parsed, dict) and "steps" not in parsed and "tool" in parsed:
        summary = parsed.get("question") or parsed.get("name") or parsed.get("tool", "")
        parsed = {"summary": str(summary), "targets": [], "steps": [parsed]}
    areas = [a for a in AREAS_Y_MM if names_area(f"{instruction}. {followup or ''}", a)]
    if len(areas) == 1 and isinstance(parsed, dict):
        for step in parsed.get("steps") or []:
            if step.get("tool") == "place":
                step["area"] = areas[0]

    return {
        "plan": parsed,
        "raw": raw,
        "elapsed_s": round(elapsed, 3),
        "usage": data.get("usage") or {},
        "timings": data.get("timings") or {},
    }


def _norm_to_px(pt: list | tuple, width: int, height: int) -> tuple[float, float]:
    return (float(pt[0]) / 1000.0) * width, (float(pt[1]) / 1000.0) * height


def marker_rects_mm() -> dict[str, tuple]:
    """The mat's markers in the arm's table frame, as cv2 rotated rectangles."""
    cfg = json.loads(CAMERA_CFG_PATH.read_text()) if CAMERA_CFG_PATH.is_file() else {}
    reg = np.asarray(cfg.get("arm_registration") or np.eye(3), dtype=np.float64)
    r = MARKER_MM / 2.0
    out = {}
    for name, (x, y) in (cfg.get("world_corners_mm") or {}).items():
        corners = np.array([[x - r, y - r, 1], [x - r, y + r, 1], [x + r, y + r, 1], [x + r, y - r, 1]]) @ reg.T
        out[name] = cv2.minAreaRect((corners[:, :2] / corners[:, 2:3]).astype(np.float32))
    return out


def drop_footprint(x: float, y: float, geom: dict | None) -> tuple:
    """Rotated rectangle (mm) an object covers when set down at (x, y): a place keeps its
    orientation. Without a measured outline it is taken as a UNKNOWN_DROP_MM square."""
    if geom is None:
        return (float(x), float(y)), (UNKNOWN_DROP_MM, UNKNOWN_DROP_MM), 0.0
    return (float(x), float(y)), (geom["length_mm"], geom["span_mm"]), geom["long_axis_deg"]


def check_drop_spot(x: float, y: float, geom: dict | None, dims: dict) -> None:
    """Raise ValueError when an object must not be set down with its centre at (x, y)."""
    area = dims["drop_area_mm"]
    if not (area["x"][0] <= x <= area["x"][1] and area["y"][0] <= y <= area["y"][1]):
        raise ValueError(f"drop spot ({x:.0f}, {y:.0f}) mm is outside the safe area "
                         f"(x {area['x'][0]:.0f} to {area['x'][1]:.0f}, y {area['y'][0]:.0f} to {area['y'][1]:.0f})")
    center, (length, width), angle = drop_footprint(x, y, geom)
    grown = (center, (length + 2 * DROP_MARGIN_MM, width + 2 * DROP_MARGIN_MM), angle)
    if cv2.boxPoints(grown)[:, 0].max() > SEARCH_MM[1]:
        raise ValueError("the object would reach the far edge of the mat, where the camera cannot measure it")
    for name, rect in marker_rects_mm().items():
        if cv2.rotatedRectangleIntersection(grown, rect)[0] != cv2.INTERSECT_NONE:
            raise ValueError(f"the object would cover marker ID {name}, which the camera needs")


def with_drop_point(plan: dict, point: list[float]) -> dict:
    """Copy of a raw VLM plan whose object is set down at `point` (normalized 0-1000).

    Moves the plan's place step, or adds one after the pick when there is none.
    """
    steps = [dict(s) for s in plan.get("steps") or []]
    tools = [s.get("tool") for s in steps]
    if tools.count("pick") != 1 or tools.count("place") > 1:
        raise ValueError("a drop spot needs a plan that picks up exactly one object")
    if "place" in tools:
        place = steps[tools.index("place")]
    else:
        place = {"tool": "place"}
        steps.insert(tools.index("pick") + 1, place)
    place.update(point=[float(v) for v in point], label="chosen drop spot")
    place.pop("area", None)
    return {**plan, "steps": steps}


def _tall_on_mat(frame: np.ndarray, H: np.ndarray, point_mm: tuple[float, float] | None,
                 ) -> tuple[list[dict], dict | None, list[dict]]:
    """Tall objects standing on the mat, the one drawn at `point_mm`, and the other objects around that one."""
    tall = find_tall(frame, H)
    aimed = None
    if point_mm is not None:
        aimed = next((t for t in tall if cv2.pointPolygonTest(drawn_outline(t), point_mm, True) >= -8.0), None)
    if aimed is None:
        return tall, None, []
    outline = drawn_outline(aimed)
    others = [o for o in find_objects(frame, H) if cv2.pointPolygonTest(outline, o["xy"], True) < -15.0]
    others += [{"xy": t["xy"], "length": t["diameter"]} for t in tall if t is not aimed]
    return tall, aimed, others


def _clear_of(at: tuple[float, float], geom: dict | None, neighbours: list[dict]) -> bool:
    """Whether an object set down at `at` leaves the opening jaws room next to every neighbour."""
    center, (length, width), angle = drop_footprint(*at, geom)
    grown = (center, (length + 2 * NEIGHBOUR_GAP_MM, width + 2 * NEIGHBOUR_GAP_MM), angle)
    return all(cv2.rotatedRectangleIntersection(grown, (o["xy"], (o["length"], o["width"]), o["axis"]))[0]
               == cv2.INTERSECT_NONE for o in neighbours)


def _best_in_area(area: str, distance: float, drop_area: dict,
                  free: Callable[[tuple[float, float]], bool],
                  in_reach: Callable[[tuple[float, float]], bool]) -> tuple[float, float] | None:
    """The best spot in a named part of the mat that is `free` and `in_reach`, the slow check.

    Best is closest to the outer end of the left or right part, or halfway across for the
    middle, at `distance` (x) from the arm.
    """
    low, high = AREAS_Y_MM[area]
    (x0, x1), (y0, y1) = drop_area["x"], drop_area["y"]
    wanted = (distance, {"left": y0, "middle": (y0 + y1) / 2.0, "right": y1}[area])
    spots = [(float(x), float(y)) for x in np.arange(x0, x1 + 0.1, AREA_STEP_MM)
             for y in np.arange(max(y0, low), min(y1, high) + 0.1, AREA_STEP_MM)]
    tried: list[tuple[float, float]] = []
    for spot in sorted(spots, key=lambda s: math.dist(s, wanted)):
        if all(math.dist(spot, t) >= AREA_RETRY_MM for t in tried) and free(spot):
            if in_reach(spot):
                return spot
            tried.append(spot)
    return None


def _round_geom(tall: dict) -> dict:
    return {"length_mm": tall["diameter"], "span_mm": tall["diameter"], "long_axis_deg": 0.0}


def compile_plan(plan: dict, img_shape: tuple[int, ...], H: np.ndarray, frame: np.ndarray | None = None) -> dict:
    """Convert normalized VLM coordinates to table mm and pre-validate IK & replay names.

    With the camera `frame` the plan was made from, place targets are also checked against
    the safe area and the mat's markers, using the picked object's measured outline. A place
    step with an `area` (a part of the mat, AREAS_Y_MM) goes to the best spot there that
    passes these checks and is clear of the other objects.
    """
    h, w = img_shape[:2]
    cfg = load_config()
    limits = load_limits(cfg)
    signs = load_signs(cfg)
    dims = load_dims(cfg)
    replay_names = {r.get("name") for r in load_replays()}

    compiled_targets = []
    for t in plan.get("targets") or []:
        entry = dict(t)
        pt = t.get("point")
        if isinstance(pt, list) and len(pt) == 2:
            u, v = _norm_to_px(pt, w, h)
            x_mm, y_mm = pixel_to_table_mm(H, u, v)
            entry["px"] = [round(u, 1), round(v, 1)]
            entry["xy_mm"] = [x_mm, y_mm]
        compiled_targets.append(entry)

    compiled_steps = []
    all_valid = True
    has_clarify = False

    raw_steps = _drop_hover_before_pick(plan.get("steps") or [])
    if not raw_steps:
        all_valid = False

    picked = next((s for s in raw_steps if s.get("tool") == "pick"), None)
    tall, aimed, others = [], None, []
    aim = (picked or {}).get("point")
    aim = pixel_to_table_mm(H, *_norm_to_px(aim, w, h)) if isinstance(aim, list) and len(aim) == 2 else None
    if frame is not None:
        tall, aimed, others = _tall_on_mat(frame, H, aim)
    geom = _picked_footprint(plan, picked, frame, H) if frame is not None and picked and aimed is None else None
    # Outline of the picked object, unless it was measured too far from where the plan aims.
    measured = geom if geom is not None and aim is not None and _plausible(geom, *aim) else None
    pick_at = measured["center_mm"] if measured is not None else aim

    def front_route(target: tuple[float, float]) -> dict:
        return plan_front(aimed["xy"], aimed["diameter"], aimed["height"], target, cfg["presets"]["Home"],
                          limits, signs, dims, others)

    def approach(at: tuple[float, float], fin_z: str, measured: dict | None, min_tilt: float = 0.0) -> dict:
        return plan_approach(*at, float(dims[fin_z]), min_tilt_deg=min_tilt, limits=limits, signs=signs, dims=dims,
                             closing_axis_deg=_grip_across(measured)[1] if measured is not None else None)

    def check_spot(at: tuple[float, float]) -> None:
        """Raise ValueError when the mat or the camera rule out setting the picked object down at `at`."""
        if aimed is not None:
            check_drop_spot(*at, _round_geom(aimed), dims)
            if not top_in_view(H, frame.shape, at, aimed):
                raise ValueError(f"the camera could not see the top of the object at ({at[0]:.0f}, {at[1]:.0f}) "
                                 "mm; choose a spot closer to the arm")
        elif frame is not None:
            check_drop_spot(*at, geom, dims)

    def set_down(at: tuple[float, float], min_tilt: float) -> float:
        """Lean of the gripper when it sets the picked object down at `at`; raises ValueError when it must not."""
        check_spot(at)
        if aimed is not None:
            front_route(at)
            return 0.0
        return approach(at, "drop_z_mm", geom, min_tilt)["tilt_deg"]

    def passes(check: Callable[[], object]) -> bool:
        try:
            check()
        except ValueError:
            return False
        return True

    def spot_in_area(area: str, distance: float) -> tuple[float, float]:
        neighbours = []  # a tall object's route keeps clear of the others itself
        if aimed is None:
            found = sorted(find_objects(frame, H), key=lambda o: math.dist(o["xy"], pick_at))
            neighbours = [o for i, o in enumerate(found) if i > 0 or math.dist(o["xy"], pick_at) > MAX_RECENTER_MM]

        def carry_to(at: tuple[float, float]) -> None:
            lean = set_down(at, 0.0)
            if aimed is None:
                pick_lean = approach(pick_at, "grasp_z_mm", measured, lean)["tilt_deg"]
                if pick_lean > lean:
                    set_down(at, pick_lean)

        spot = _best_in_area(area, distance, dims["drop_area_mm"],
                             lambda at: _clear_of(at, geom, neighbours) and passes(lambda: check_spot(at)),
                             lambda at: passes(lambda: carry_to(at)))
        if spot is None:
            raise ValueError(f"there is no free spot for the object in the {area} part of the mat")
        return spot

    no_spot = None
    tools = [s.get("tool") for s in raw_steps]
    if aimed is not None and "place" in tools:  # the set-down opens the jaws itself; the model likes to add it again
        i = tools.index("place") + 1
        raw_steps[i:] = [s for s in raw_steps[i:] if s.get("tool") not in ("open_gripper", "close_gripper")]
        tools = [s.get("tool") for s in raw_steps]
    if frame is not None and pick_at is not None and tools.count("pick") == tools.count("place") == 1 \
            and (aimed is not None or not tall):
        i = tools.index("place")
        place, point = raw_steps[i], raw_steps[i].get("point")
        can_pick = partial(front_route, aimed["xy"]) if aimed is not None else partial(approach, pick_at, "grasp_z_mm", measured)
        if place.get("area") in AREAS_Y_MM and isinstance(point, list) and len(point) == 2 and passes(can_pick):
            try:
                spot = spot_in_area(place["area"], pixel_to_table_mm(H, *_norm_to_px(point, w, h))[0])
                u, v = pixel_to_table_mm(np.linalg.inv(H), *spot)
                raw_steps[i] = {**place, "point": [u / w * 1000.0, v / h * 1000.0], "free_spot_in": place["area"]}
            except ValueError as exc:
                no_spot = str(exc)

    carry_tilt = 0.0  # lean of the last pick; its place keeps it
    for i, step in enumerate(raw_steps):
        cstep = dict(step)
        tool = str(step.get("tool") or "").strip()
        cstep["valid"] = True
        cstep["error"] = None

        try:
            if tool == "clarify":
                has_clarify = True
            elif tool in ("hover", "pick", "place"):
                pt = step.get("point")
                if not (isinstance(pt, list) and len(pt) == 2):
                    raise ValueError(f"{tool} missing [x, y] point")
                u, v = _norm_to_px(pt, w, h)
                x_mm, y_mm = pixel_to_table_mm(H, u, v)
                cstep["px"] = [round(u, 1), round(v, 1)]
                cstep["xy_mm"] = [x_mm, y_mm]

                if aimed is not None:
                    tools = [s.get("tool") for s in raw_steps if s.get("tool") != "home"]
                    if tool == "pick":
                        cstep["xy_mm"] = [round(v, 1) for v in aimed["xy"]]
                        cstep["tall"] = aimed
                        cstep["footprint_mm"] = drawn_outline(aimed).tolist()
                        front_route(aimed["xy"])
                        if tools == ["pick"]:
                            raise ValueError("a tall object also needs a place to go: press Set drop spot")
                    if tools != ["pick", "place"]:
                        raise ValueError("a tall object can only be picked up and set down, nothing else in one plan")
                    if tool == "place":
                        cstep["footprint_mm"] = [[x_mm + aimed["diameter"] / 2.0 * math.cos(a),
                                                  y_mm + aimed["diameter"] / 2.0 * math.sin(a)]
                                                 for a in np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)]
                        if no_spot:
                            raise ValueError(no_spot)
                        set_down((x_mm, y_mm), 0.0)
                elif tall:
                    x_t, y_t = tall[0]["xy"]
                    raise ValueError(f"something tall stands at ({x_t:.0f}, {y_t:.0f}) mm, which the arm could knock "
                                     "over; move it or take it away first")
                elif tool == "hover":
                    cstep["tilt_deg"] = approach((x_mm, y_mm), "grasp_z_mm", None)["tilt_deg"]
                elif tool == "pick":
                    at, outline = (x_mm, y_mm), None
                    if step is picked and measured is not None:
                        if max(c[0] for c in measured["corners_mm"]) > SEARCH_MM[1] - 1.0:
                            raise ValueError("the object reaches the far edge of the mat, where the camera cannot "
                                             "measure it; move it closer to the arm")
                        cstep["object"] = measured  # measured already: run_regrasp need not look again
                        at, outline = measured["center_mm"], measured
                    place = next((s for s in raw_steps[i + 1:] if s.get("tool") in ("pick", "place")), {})
                    needed = 0.0
                    if place.get("tool") == "place" and len(place.get("point") or []) == 2:
                        try:
                            needed = approach(pixel_to_table_mm(H, *_norm_to_px(place["point"], w, h)),
                                              "drop_z_mm", outline)["tilt_deg"]
                        except IKError:
                            pass  # reported at the place step
                    carry_tilt = cstep["tilt_deg"] = approach(at, "grasp_z_mm", outline, needed)["tilt_deg"]
                elif tool == "place":
                    if frame is not None:
                        cstep["footprint_mm"] = cv2.boxPoints(drop_footprint(x_mm, y_mm, geom)).tolist()
                    if no_spot:
                        raise ValueError(no_spot)
                    cstep["tilt_deg"] = set_down((x_mm, y_mm), carry_tilt)
            elif tool == "run_replay":
                name = str(step.get("name") or "")
                if name not in replay_names:
                    raise ValueError(f"unknown replay '{name}'")
            elif tool in ("open_gripper", "close_gripper", "home"):
                pass
            else:
                raise ValueError(f"unknown tool '{tool}'")
        except (IKError, ValueError, TypeError) as exc:
            cstep["valid"] = False
            cstep["error"] = str(exc)
            all_valid = False

        compiled_steps.append(cstep)

    return {
        "summary": str(plan.get("summary") or ""),
        "valid": all_valid and not has_clarify,
        "has_clarify": has_clarify,
        "targets": compiled_targets,
        "steps": compiled_steps,
    }


def _drop_hover_before_pick(steps: list[dict]) -> list[dict]:
    """Leave out a hover directly followed by a pick of the same object.

    The pick hovers over the object itself, and with the camera it first moves out of
    the view to locate the object again, so the arm would make the trip twice.
    """
    def redundant(step: dict, following: dict) -> bool:
        return (step.get("tool") == "hover" and following.get("tool") == "pick"
                and (step.get("point") == following.get("point")
                     or bool(step.get("label")) and step.get("label") == following.get("label")))

    return [s for s, following in zip(steps, [*steps[1:], {}]) if not redundant(s, following)]


def _grip_across(geom: dict) -> tuple[float, float | None]:
    """Width between the jaws and their closing axis for a measured object.

    An elongated object is gripped across its short axis; a roundish one from any side
    (None) and is treated as wide as its longest side.
    """
    if geom["length_mm"] >= ELONGATED_RATIO * geom["span_mm"]:
        return geom["span_mm"], (geom["long_axis_deg"] + 90.0) % 180.0
    return geom["length_mm"], None


def _picked_footprint(plan: dict, pick: dict, frame: np.ndarray, H: np.ndarray) -> dict | None:
    """Measured outline of the object a pick step aims at, from the target box around its point."""
    px, py = pick.get("point") or (-1, -1)
    for t in plan.get("targets") or []:
        box = t.get("bbox_2d")
        if isinstance(box, list) and len(box) == 4 and box[0] <= px <= box[2] and box[1] <= py <= box[3]:
            geom = measure_footprint(frame, box, H)
            if geom is not None and geom["span_mm"] <= MAX_PLAUSIBLE_SPAN_MM:
                return geom
    return None


def draw_mm_polygon(vis: np.ndarray, H: np.ndarray, corners_mm: list, color: tuple[int, int, int]) -> None:
    """Outline a table-mm polygon on a camera frame."""
    p = np.column_stack([np.asarray(corners_mm, dtype=np.float64), np.ones(len(corners_mm))]) @ np.linalg.inv(H).T
    cv2.polylines(vis, [np.round(p[:, :2] / p[:, 2:3]).astype(np.int32)], True, color, 2, cv2.LINE_AA)


def draw_overlay(img: np.ndarray, compiled: dict) -> np.ndarray:
    """Return a copy of img with target boxes, step crosshairs, pick->place arrows, and plan banner."""
    vis = img.copy()
    h, w = vis.shape[:2]
    H, _ = load_homography(w, h)

    for t in compiled.get("targets") or []:
        bbox = t.get("bbox_2d")
        if isinstance(bbox, list) and len(bbox) == 4:
            x1, y1 = _norm_to_px((bbox[0], bbox[1]), w, h)
            x2, y2 = _norm_to_px((bbox[2], bbox[3]), w, h)
            cv2.rectangle(vis, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), (255, 200, 0), 2)

    pick_px = None
    for idx, step in enumerate(compiled.get("steps") or [], 1):
        px = step.get("px")
        if not px:
            continue
        ix, iy = int(round(px[0])), int(round(px[1]))
        tool = step.get("tool", "")
        xy = step.get("xy_mm", ["?", "?"])
        color = (0, 255, 0) if step.get("valid") else (0, 0, 255)
        if step.get("footprint_mm"):
            draw_mm_polygon(vis, H, step["footprint_mm"], color)
        cv2.drawMarker(vis, (ix, iy), (0, 0, 0), cv2.MARKER_CROSS, 24, 4)
        cv2.drawMarker(vis, (ix, iy), color, cv2.MARKER_CROSS, 22, 2)
        tag = f"{idx}:{tool} ({xy[0]:.0f},{xy[1]:.0f}mm)"
        cv2.putText(vis, tag, (ix + 10, max(38, iy - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(vis, tag, (ix + 10, max(38, iy - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        if tool == "pick":
            pick_px = (ix, iy)
        elif tool == "place" and pick_px is not None:
            cv2.arrowedLine(vis, pick_px, (ix, iy), (0, 220, 255), 2, tipLength=0.04)

    banner = compiled.get("summary") or ("CLARIFY NEEDED" if compiled.get("has_clarify") else "Plan")
    cv2.rectangle(vis, (0, 0), (w, 32), (25, 25, 28), -1)
    cv2.putText(vis, banner[:100], (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 2)
    return vis


def save_run_log(
    instruction: str,
    img: np.ndarray,
    vlm_res: dict,
    compiled: dict,
    history: list[dict],
    homography_source: str,
    extra: dict | None = None,
) -> Path:
    """Save frame, overlay, and JSON plan/history (plus optional `extra` fields) under .vlm_logs/."""
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = re.sub(r"[^a-z0-9]+", "_", instruction.lower()).strip("_")[:32] or "cmd"
    run_dir = LOGS_DIR / f"run_{stamp}_{slug}"
    run_dir.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(run_dir / "frame.jpg"), img)
    cv2.imwrite(str(run_dir / "overlay.jpg"), draw_overlay(img, compiled))
    record = {
        "instruction": instruction,
        "homography_source": homography_source,
        "elapsed_s": vlm_res["elapsed_s"],
        "usage": vlm_res["usage"],
        "timings": vlm_res["timings"],
        "raw": vlm_res["raw"],
        "compiled": compiled,
        "history": history,
        **(extra or {}),
    }
    (run_dir / "plan.json").write_text(json.dumps(record, indent=2) + "\n")
    return run_dir


def _require_memory() -> None:
    """Raise RuntimeError when the computer is so short of memory that it could freeze during a run."""
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            free = int(line.split()[1]) / 1e6
            if free < MIN_FREE_MEMORY_GB:
                raise RuntimeError(f"only {free:.1f} GB of memory is free and the computer could freeze while the arm "
                                   f"moves; close other programs until {MIN_FREE_MEMORY_GB:.0f} GB is free")


def _carries_tall(compiled: dict) -> bool:
    return any(s.get("tall") for s in compiled["steps"])


def _run_tall(arm: ArmPrimitives, compiled: dict, cam: dict | None) -> None:
    """Carry the plan's tall object to its drop spot with a front grip, looking before and after.

    Raises RuntimeError when it is not where the plan saw it, or not standing at the drop spot in the end.
    """
    pick = next(s for s in compiled["steps"] if s["tool"] == "pick")
    place = next(s for s in compiled["steps"] if s["tool"] == "place")
    tall, target, others = pick["tall"], tuple(place["xy_mm"]), []
    start = len(arm.history)
    look = cam is not None and not arm.dry_run
    if look:
        arm.observe()
        frame = cam["frame_provider"]()
        arm.home(keep_gripper=True)
        _, seen, others = _tall_on_mat(frame, cam["H"], tuple(tall["rim"][0]))
        if seen is None or math.dist(seen["xy"], tall["xy"]) > TALL_MOVED_MM:
            raise RuntimeError("the tall object is not where the plan saw it; press Plan again")
        tall = seen
    arm._record("tall_object", xy=list(tall["xy"]), diameter_mm=round(tall["diameter"], 1), height_mm=tall["height"])
    carry_front(arm, plan_front(tall["xy"], tall["diameter"], tall["height"], target, arm.cfg["presets"]["Home"],
                                arm.limits, arm.signs, arm.dims, others),
                None if not look else
                lambda xy, lift, pivot: lean_deg(cam["frame_provider"](), cam["H"], xy, tall, lift, pivot))
    monitor_step(arm, pick, arm.history[start:])
    if look:
        arm.observe()
        frame = cam["frame_provider"]()
        arm.home(keep_gripper=True)
        seen = min(find_tall(frame, cam["H"]), key=lambda t: math.dist(t["xy"], target), default=None)
        off = math.dist(seen["xy"], target) if seen else None
        arm._record("placement_check", target=list(target), seen=list(seen["xy"]) if seen else None, off_mm=off)
        if off is None or off > float(arm.dims["place_tolerance_mm"]):
            raise RuntimeError("the camera does not see the tall object standing at the drop spot; have a look at it")


def _run_monitored(arm: ArmPrimitives, step: dict, cam: dict | None) -> None:
    start = len(arm.history)
    _run_single_step(arm, step, cam=cam)
    monitor_step(arm, step, arm.history[start:])


def _stop_if_missed(arm: ArmPrimitives, step: dict, start: int, cam: dict | None) -> None:
    """Raise RuntimeError when the pick recorded from history index `start` left its object behind.

    The hold check can be wrong about a light object, so when it says the jaws are empty
    the overhead camera decides: the object is still near the pick spot, or it is held.
    """
    checks = [e for e in arm.history[start:] if e["action"] == "hold_check"]
    if not checks or checks[-1]["holding"]:
        return
    if cam is None:
        arm.home(keep_gripper=True)
        raise RuntimeError("the gripper seems empty and there is no camera to check; stopped at Home")
    arm.observe()
    geom = step.get("object")
    spot = geom["center_mm"] if geom else step["xy_mm"]
    left = object_near(cam["frame_provider"](), cam["H"], spot, geom["span_mm"] if geom else None)
    arm.home(keep_gripper=True)
    arm._record("missed_pick_check", spot=list(spot), still_there=left["xy"] if left else None)
    if left is not None:
        raise RuntimeError(f"the gripper missed the object: it is still at ({left['xy'][0]:.0f}, {left['xy'][1]:.0f}) mm. "
                           "Press Plan again to retry")


def execute_plan(
    compiled: dict,
    arm_url: str = "http://127.0.0.1:8765",
    dry_run: bool = True,
    cam: dict | None = None,
    cancel: threading.Event | None = None,
) -> list[dict]:
    """Execute a compiled plan through ArmPrimitives (refuses clarify or invalid plans).

    `cam` enables edge-grasp pick steps: {"frame_provider": callable, "vlm_url": str,
    "H": 3x3 homography}. Without it, pick falls back to the center-point primitive.
    With `cam`, a placed object is looked at from above afterwards and moved again when it
    missed its target (correct_placement). A pick that missed its object ends the plan with
    RuntimeError, at Home, instead of going on to the drop spot.
    A tall object is carried with a front grip instead (_run_tall).
    `cancel` aborts the sequence (MotionAborted) before its next move once set.
    """
    if compiled.get("has_clarify"):
        for step in compiled.get("steps") or []:
            if step.get("tool") == "clarify":
                print(f"Clarification needed: {step.get('question')}")
        return []
    if not compiled.get("valid"):
        raise RuntimeError("refusing to execute invalid compiled plan")

    if not dry_run:
        _require_memory()
    arm = ArmPrimitives(url=arm_url, dry_run=dry_run, cancel=cancel)
    if _carries_tall(compiled):
        _run_tall(arm, compiled, cam)
        return arm.history
    for step in compiled["steps"]:
        start = len(arm.history)
        _run_monitored(arm, step, cam)
        if step["tool"] == "pick":
            _stop_if_missed(arm, step, start, cam)
    # Always end at Home; the jaws stay as they are so a held object is not crushed.
    if not compiled["steps"] or compiled["steps"][-1]["tool"] != "home":
        arm.home(keep_gripper=True)
    if cam is not None and not dry_run and [s["tool"] for s in compiled["steps"]].count("place") == 1:
        step = next(s for s in compiled["steps"] if s["tool"] == "place")
        correct_placement(arm, tuple(step["xy_mm"]), cam["frame_provider"], cam["H"])
    return arm.history


def verify_step(
    img_after: np.ndarray,
    step: dict,
    vlm_url: str = "http://127.0.0.1:8081/v1/chat/completions",
    timeout: int = 120,
    object_label: str | None = None,
    H: np.ndarray | None = None,
    place_tolerance_mm: float = 25.0,
) -> dict:
    """Stateless post-action VLM verification (frame taken at the observe pose) returning done | retry.

    `object_label` names the object being moved; a place step's own label usually
    describes the destination instead. A pick is done when the object is no longer
    on the table. A place is done when the VLM sees the object within
    `place_tolerance_mm` of the step's commanded `xy_mm` (mapped through `H`); the
    VLM only locates the object, it does not judge the destination. `adjusted_point`
    is where the object was seen on the table when the step must be retried.
    """
    tool = str(step.get("tool") or "")
    if tool == "place" and (H is None or not step.get("xy_mm")):
        raise ValueError("place verification needs the homography and the step's xy_mm target")
    resized = _resize_for_vlm(img_after)
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError("failed to JPEG-encode verification frame")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    label = str(object_label or step.get("label") or "target object")
    if tool == "pick":
        prompt = (
            "Look at this overhead tabletop image (the robot arm has moved clear of the table).\n"
            f"Question: Is '{label}' still lying on the table surface?\n"
            "Ignore the robot arm and anything it is holding in the air; only report the object "
            "if it is resting on the table.\n"
            "Return ONLY valid JSON:\n"
            '{"object_present": true | false, "reason": "<short observation>", '
            '"point": [x, y] | null}\n'
            "If object_present is true, set \"point\" to its 0-1000 normalized [x, y] center. "
            "If object_present is false, set \"point\" to null."
        )
    else:
        prompt = (
            "Look at this overhead tabletop image (the robot arm has moved clear of the table).\n"
            f"Question: Where is '{label}' lying on the table?\n"
            "Return ONLY valid JSON:\n"
            '{"point": [x, y] | null, "reason": "<short observation>"}\n'
            f"where \"point\" is the 0-1000 normalized [x, y] center of '{label}', or null if it "
            "is not on the table."
        )

    payload = {
        "model": "qwen3-vl-8b",
        "temperature": 0.0,
        "max_tokens": 256,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }

    t0 = time.monotonic()
    resp = requests.post(vlm_url, json=payload, timeout=timeout)
    elapsed = time.monotonic() - t0
    resp.raise_for_status()
    data = resp.json()
    raw = data["choices"][0]["message"]["content"]
    parsed = json.loads(strip_code_fences(raw))

    point = parsed.get("point")
    if not (isinstance(point, list) and len(point) == 2):
        point = None
    reason = str(parsed.get("reason") or "")
    error_mm = None
    if tool == "pick":
        status = "retry" if parsed.get("object_present") else "done"
    elif point is None:
        status = "retry"
    else:
        h, w = img_after.shape[:2]
        seen = pixel_to_table_mm(H, *_norm_to_px(point, w, h))
        tx, ty = step["xy_mm"]
        error_mm = round(math.hypot(seen[0] - tx, seen[1] - ty), 1)
        status = "done" if error_mm <= place_tolerance_mm else "retry"
        reason = f"seen at ({seen[0]:.0f}, {seen[1]:.0f}) mm, {error_mm} mm from target; {reason}"

    return {
        "status": status,
        "reason": reason,
        "adjusted_point": point if status == "retry" else None,
        "error_mm": error_mm,
        "elapsed_s": round(elapsed, 3),
        "raw": raw,
    }


def _run_single_step(arm: ArmPrimitives, step: dict, cam: dict | None = None) -> None:
    tool = step["tool"]
    if tool == "hover":
        x, y = step["xy_mm"]
        arm.hover(x, y, z=step.get("z"))
    elif tool == "pick":
        x, y = step["xy_mm"]
        if cam is not None and callable(cam.get("frame_provider")):
            run_regrasp(arm, step, cam["frame_provider"], cam["vlm_url"], cam["H"])
        else:
            arm.pick(x, y, min_tilt_deg=step.get("tilt_deg", 0.0))
    elif tool == "place":
        x, y = step["xy_mm"]
        arm.place(x, y)
    elif tool == "open_gripper":
        arm.open_gripper()
    elif tool == "close_gripper":
        arm.close_gripper()
    elif tool == "home":
        arm.home(keep_gripper=True)
    elif tool == "run_replay":
        arm.run_replay(step["name"])


def points_to_table_mm(points_norm: list, img_shape: tuple[int, ...], H: np.ndarray) -> dict:
    """Map ordered outline points (0-1000 normalized) to table-mm grasp geometry.

    `points_norm` is a list of 2+ [x, y] outline points (e.g. a bbox's 4 corners or
    a VLM-reported quad). Returns the mapped corners, refined center, object length
    and span (its "depth" across the narrow axis), and the long/short axis angles in
    the arm table frame. The short axis is the direction the gripper should close
    along. PCA is run on the mapped corners so a rotated object's true orientation
    is recovered rather than only an axis-aligned bbox's 0/90 degrees.
    """
    h, w = img_shape[:2]
    corners_px = [_norm_to_px((float(p[0]), float(p[1])), w, h) for p in points_norm]
    corners_mm = [list(pixel_to_table_mm(H, u, v)) for (u, v) in corners_px]
    pts = np.array(corners_mm, dtype=np.float64)
    mean = pts.mean(axis=0)
    cov = (pts - mean).T @ (pts - mean) / max(len(pts), 1)
    vals, vecs = np.linalg.eigh(cov)
    i_long = int(np.argmax(vals))
    i_short = 1 - i_long
    long_dir = vecs[:, i_long]
    short_dir = vecs[:, i_short]

    proj_long = (pts - mean) @ long_dir
    proj_short = (pts - mean) @ short_dir
    length_mm = round(float(proj_long.max() - proj_long.min()), 2)
    span_mm = round(float(proj_short.max() - proj_short.min()), 2)

    long_axis_deg = round(math.degrees(math.atan2(long_dir[1], long_dir[0])) % 180.0, 2)
    short_axis_deg = round((long_axis_deg + 90.0) % 180.0, 2)

    return {
        "corners_mm": corners_mm,
        "center_mm": [round(float(mean[0]), 2), round(float(mean[1]), 2)],
        "length_mm": length_mm,
        "span_mm": span_mm,
        "long_axis_deg": long_axis_deg,
        "short_axis_deg": short_axis_deg,
    }


def bbox_to_table_mm(bbox_2d: list, img_shape: tuple[int, ...], H: np.ndarray) -> dict:
    """Convert a normalized [x1, y1, x2, y2] bbox to table-mm grasp geometry."""
    x1, y1, x2, y2 = [float(v) for v in bbox_2d]
    return points_to_table_mm([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], img_shape, H)


def measure_footprint(frame: np.ndarray, bbox_norm: list, H: np.ndarray) -> dict | None:
    """Measure the table footprint of the object a VLM box points at.

    The VLM box only says roughly where the object is; its quad is unreliable for size
    and rotation. The object itself is found by its colour or darkness against the mat
    (find_objects). Returns geometry like `points_to_table_mm` (source "segment"), or
    None when nothing is found around the box.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) / 1000.0 for v in bbox_norm]
    px = np.array([[x1 * w, y1 * h, 1.0], [x2 * w, y1 * h, 1.0], [x2 * w, y2 * h, 1.0], [x1 * w, y2 * h, 1.0]])
    mm = px @ H.T
    mm = mm[:, :2] / mm[:, 2:3]
    low, high = mm.min(axis=0) - BOX_SLACK_MM, mm.max(axis=0) + BOX_SLACK_MM
    center = mm.mean(axis=0)
    near = [o for o in find_objects(frame, H) if np.all(low <= o["xy"]) and np.all(o["xy"] <= high)]
    if not near:
        return None
    obj = min(near, key=lambda o: math.dist(o["xy"], center))
    (cx, cy), length, span, axis = obj["xy"], obj["length"], obj["width"], obj["axis"]
    corners = cv2.boxPoints(((cx, cy), (length, span), axis)).tolist()
    return {
        "corners_mm": [[round(float(a), 2), round(float(b), 2)] for a, b in corners],
        "center_mm": [round(cx, 2), round(cy, 2)],
        "length_mm": round(length, 2),
        "span_mm": round(span, 2),
        "long_axis_deg": round(axis % 180.0, 2),
        "short_axis_deg": round((axis + 90.0) % 180.0, 2),
        "source": "segment",
    }


def detect_long_axis_deg(frame: np.ndarray, bbox_norm: list, H: np.ndarray):
    """Estimate an object's long-axis angle (deg, table-mm frame) from its edges.

    A VLM's 4-corner "quad" is unreliable for orientation (it routinely over-rotates
    a nearly-axis-aligned object), so orientation is measured deterministically:
    Canny edges + Hough lines inside the bounding box, histogrammed to the dominant
    direction, then mapped through the homography to the arm table frame.

    Returns (long_axis_deg_mm, n_lines) or (None, 0) when no reliable lines exist.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox_norm]
    px1, py1 = int(x1 / 1000.0 * w), int(y1 / 1000.0 * h)
    px2, py2 = int(x2 / 1000.0 * w), int(y2 / 1000.0 * h)
    pad = max(15, (px2 - px1) // 6)
    crop = frame[max(0, py1 - pad):py2 + pad, max(0, px1 - pad):px2 + pad]
    if crop.size == 0:
        return None, 0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=40, minLineLength=40, maxLineGap=8)
    if lines is None:
        return None, 0
    angles = []
    for line in lines:
        a = math.degrees(math.atan2(float(line[0][3]) - line[0][1], float(line[0][2]) - line[0][0])) % 180.0
        angles.append(a)
    hist, bins = np.histogram(angles, bins=36, range=(0.0, 180.0))
    peak = float(bins[int(np.argmax(hist))]) + 2.5  # center of the dominant bin
    n_lines = int(hist.max())

    cx = (px1 + px2) / 2.0
    cy = (py1 + py2) / 2.0
    u = math.cos(math.radians(peak))
    v = math.sin(math.radians(peak))
    step = float(max(px2 - px1, py2 - py1, 1))
    p0 = H @ np.array([cx, cy, 1.0])
    p1 = H @ np.array([cx + step * u, cy + step * v, 1.0])
    dx = p1[0] / p1[2] - p0[0] / p0[2]
    dy = p1[1] / p1[2] - p0[1] / p0[2]
    mm_deg = math.degrees(math.atan2(dy, dx)) % 180.0
    return round(mm_deg, 2), n_lines


def localize_object(
    img: np.ndarray,
    label: str,
    vlm_url: str = "http://127.0.0.1:8081/v1/chat/completions",
    timeout: int = 120,
) -> dict:
    """Re-observe a single object while the gripper hovers above it.

    Returns a tight 0-1000 normalized bbox + center so the grasp can be replanned
    at hover time instead of trusting the original plan's center point.
    """
    resized = _resize_for_vlm(img)
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError("failed to JPEG-encode localization frame")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    prompt = (
        "You are looking straight down at a tabletop while a robot gripper hovers "
        f"above the target object '{label}'.\n"
        "Return ONLY valid JSON:\n"
        '{"point": [x, y], "bbox_2d": [x1, y1, x2, y2], "quad": [[x, y], [x, y], [x, y], [x, y]], "reason": "<short>"}\n'
        'where "point" is the 0-1000 normalized [x, y] center, "bbox_2d" is its tight '
        '0-1000 normalized axis-aligned box [left, top, right, bottom], and "quad" is '
        "the object's four corners in 0-1000 normalized coordinates, traced in order "
        "around the object's rotated outline (this captures its orientation).\n"
        'If the object is not visible, return {"point": null, "bbox_2d": null, "quad": null, "reason": "not visible"}.'
    )

    payload = {
        "model": "qwen3-vl-8b",
        "temperature": 0.0,
        "max_tokens": 256,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }

    t0 = time.monotonic()
    resp = requests.post(vlm_url, json=payload, timeout=timeout)
    elapsed = time.monotonic() - t0
    resp.raise_for_status()
    data = resp.json()
    raw = data["choices"][0]["message"]["content"]
    parsed = json.loads(strip_code_fences(raw))
    return {
        "point": parsed.get("point"),
        "bbox_2d": parsed.get("bbox_2d"),
        "quad": parsed.get("quad"),
        "reason": str(parsed.get("reason") or ""),
        "elapsed_s": round(elapsed, 3),
        "raw": raw,
    }


BOX_SLACK_MM = 10.0  # a measured object may lie this far outside the VLM's box
MAX_PLAUSIBLE_SPAN_MM = 80.0  # a grippable object is narrower than this across its grasp axis
MAX_RECENTER_MM = 25.0  # a re-localized center must stay near the plan/hover center
ELONGATED_RATIO = 1.3  # length/span above which the jaws close across the short axis


def _localize_geometry(frame: np.ndarray, label: str, vlm_url: str, H: np.ndarray):
    """Localize one object and map its outline to table-mm geometry.

    Returns (loc, geom); `geom` is None when no outline was reported.
    """
    loc = localize_object(frame, label, vlm_url=vlm_url)
    quad = loc.get("quad")
    bbox = loc.get("bbox_2d")
    if isinstance(bbox, list) and len(bbox) == 4:
        geom = measure_footprint(frame, bbox, H)
        if geom is not None:
            return loc, geom
    if isinstance(quad, list) and len(quad) >= 3 and all(isinstance(p, list) and len(p) == 2 for p in quad):
        geom = points_to_table_mm(quad, frame.shape, H)
        geom["source"] = "quad"
    elif isinstance(bbox, list) and len(bbox) == 4:
        geom = bbox_to_table_mm(bbox, frame.shape, H)
        geom["source"] = "bbox"
    else:
        return loc, None
    return loc, geom


def _plausible(geom: dict, ref_x: float, ref_y: float) -> bool:
    """True if a localized geometry looks like a real grippable object near (ref_x, ref_y).

    Rejects the common failure where the overhead camera sees the whole mat (or the
    gripper itself) once it is directly above the object, yielding a huge span or a
    center that jumps far from the planned point.
    """
    if not (0.0 < geom["span_mm"] <= MAX_PLAUSIBLE_SPAN_MM):
        return False
    return math.hypot(geom["center_mm"][0] - ref_x, geom["center_mm"][1] - ref_y) <= MAX_RECENTER_MM


def _look_for_object(arm: ArmPrimitives, label: str, x: float, y: float, frame_provider, vlm_url: str,
                     H: np.ndarray) -> dict | None:
    """Move out of the camera's view, take a new picture and measure the object near (x, y).

    When the clear view gives no clean outline, the object is looked at again from the
    hover. That view is validated and, if implausible (occluded), the clear-view result
    is used instead. None when neither works.
    """
    # The arm may still be above the table from the
    #    previous step (e.g. a hover over this very object), so take the frame
    #    from the observe pose and come back through Home.
    arm.observe()
    pre_frame = frame_provider()
    arm.home(keep_gripper=True)
    pre_loc, pre_geom = _localize_geometry(pre_frame, label, vlm_url, H)
    if pre_geom is not None and not _plausible(pre_geom, x, y):
        pre_geom = None
    arm._record("localize_clear_view", bbox=pre_loc.get("bbox_2d"), usable=pre_geom is not None,
                center_mm=pre_geom["center_mm"] if pre_geom is not None else None)

    hover_x, hover_y = pre_geom["center_mm"] if pre_geom is not None else [x, y]

    # A clear-view segmentation fixes width, axis and centre, and the pick can go
    #    straight there. Without one, open the jaws, hover and look again.
    if pre_geom is not None and pre_geom.get("source") == "segment":
        loc, geom = pre_loc, pre_geom
    else:
        arm.hover(hover_x, hover_y, roll_deg=0.0, gripper=float(arm.dims["gripper_open"]))
        loc, geom = _localize_geometry(frame_provider(), label, vlm_url, H)
        if geom is not None and not _plausible(geom, hover_x, hover_y):
            geom = None
            arm._record("regrasp_occluded", bbox=loc.get("bbox_2d"), reason="hover localization implausible; using clear-view")

    if geom is None and pre_geom is not None:
        geom = pre_geom
    if geom is None:
        arm._record("regrasp_fallback", reason=loc.get("reason") or "no usable localization")
        return None

    # Measure the orientation deterministically from the clear-view edges: the
    # VLM quad is unreliable for rotation, so Hough lines win when they are present.
    bbox_for_ori = (pre_loc.get("bbox_2d") if isinstance(pre_loc.get("bbox_2d"), list) and len(pre_loc["bbox_2d"]) == 4
                    else (loc.get("bbox_2d") if isinstance(loc.get("bbox_2d"), list) and len(loc["bbox_2d"]) == 4 else None))
    ori_deg, n_lines = (None, 0)
    if bbox_for_ori is not None:
        ori_deg, n_lines = detect_long_axis_deg(pre_frame, bbox_for_ori, H)
    if geom.get("source") != "segment" and ori_deg is not None and n_lines >= 3:
        geom["long_axis_deg"] = ori_deg
        geom["short_axis_deg"] = round((ori_deg + 90.0) % 180.0, 2)
        geom["source"] = f"{geom.get('source')}+hough({n_lines} lines)"
    return geom


def run_regrasp(
    arm: ArmPrimitives,
    step: dict,
    frame_provider,
    vlm_url: str,
    H: np.ndarray,
) -> dict:
    """Pick with the jaws fitted to the object's outline: descend around it (see
    `plan_grasp`), close until the load limit, lift.

    The outline is the one measured in the picture the plan was made from (the step's
    `object`): nothing moves between planning and picking. Without it (not measurable
    there, or a retry after the object may have been nudged) the arm looks again. If
    that fails too, it picks at the planned point. The object's span is checked against
    `gripper_max_span_mm`; its long axis sets the wrist roll so the jaws close across an
    elongated object.
    """
    dims = arm.dims

    max_span_mm = float(dims["gripper_max_span_mm"])

    label = str(step.get("label") or "target object")
    x, y = step["xy_mm"]
    geom = step.get("object")
    tilt = float(step.get("tilt_deg") or 0.0)  # the lean that suits the pick and where it goes next
    arm._record("regrasp", label=label, plan_xy_mm=[x, y], measured_in_plan=geom is not None)
    if geom is None:
        geom = _look_for_object(arm, label, x, y, frame_provider, vlm_url, H)
    if geom is None:
        res = arm.pick(x, y, min_tilt_deg=tilt)
        return {"fallback": True, "center_mm": [x, y], "roll_deg": res["grasp_plan"]["roll_deg"]}

    arm._record(
        "localize",
        label=label,
        source=geom.get("source"),
        center_mm=geom["center_mm"],
        span_mm=geom["span_mm"],
        length_mm=geom["length_mm"],
        long_axis_deg=geom["long_axis_deg"],
    )

    # Plan the grasp from the measured boundaries. The TCP sits between the
    #    parallel jaws, so it goes on the object's centre.
    cx, cy = geom["center_mm"]
    width, closing_axis = _grip_across(geom)

    warnings: list[str] = []
    if width > max_span_mm:
        warnings.append(f"object width {width:.1f} mm exceeds gripper max span {max_span_mm:.1f} mm")
    arm._record("grasp_plan", center_mm=[cx, cy], width_mm=round(width, 1),
                closing_axis_deg=closing_axis, warnings=warnings)

    # Lower the open jaws around the object, close, and lift.
    res = arm.pick(cx, cy, width_mm=width, closing_axis_deg=closing_axis, min_tilt_deg=tilt)
    return {"fallback": False, "center_mm": [cx, cy], "roll_deg": res["grasp_plan"]["roll_deg"],
            "width_mm": width, "warnings": warnings}


def monitor_step(arm: ArmPrimitives, step: dict, step_entries: list[dict]) -> dict:
    """Analyze arm status after one plan step and record findings in history.

    Aggregates the per-move achievement warnings captured by ArmPrimitives._send_go
    (each `go` entry carries a `status`) and the final live FK pose, then appends a
    `monitor` history entry with a plain-language adjustment suggestion — e.g.
    wrist_flex saturating its mechanical limit during a grasp.
    """
    warnings: list[str] = []
    peaks: dict[str, float] = {}
    for e in step_entries:
        for j, v in (e.get("peak_load_pct") or {}).items():
            peaks[j] = max(peaks.get(j, 0.0), v)
        st = e.get("status") if isinstance(e.get("status"), dict) else None
        if st and isinstance(st.get("warnings"), list):
            warnings.extend(st["warnings"])

    deduped: list[str] = []
    seen: set[str] = set()
    for w in warnings:
        if w not in seen:
            seen.add(w)
            deduped.append(w)

    fk = arm.current_pose_mm()

    wrist_warn = [w for w in deduped if "wrist_flex" in w]
    if wrist_warn:
        suggestion = (
            "wrist_flex is near its mechanical limit during this step; reduce "
            f"grasp_pitch_deg in config/arm.json (currently {arm.dims['grasp_pitch_deg']}°) "
            "or move the grasp target closer to the arm base"
        )
    elif deduped:
        suggestion = "a joint missed its commanded target; check for collision, overload, or an out-of-reach target"
    else:
        suggestion = "pose reached as commanded"

    return arm._record(
        "monitor",
        step=step.get("tool"),
        warnings=deduped,
        needs_adjustment=bool(deduped),
        suggestion=suggestion,
        peak_load_pct=peaks,
        fk_mm=[fk["x"], fk["y"], fk["z"]],
        pitch_deg=fk["pitch_deg"],
    )


def _retry_target(arm: ArmPrimitives, adjusted_point: list, img_shape: tuple[int, ...], H: np.ndarray) -> dict:
    """Map a verifier's normalized point to a pick-able table target, or raise IKError."""
    u, v = _norm_to_px(adjusted_point, img_shape[1], img_shape[0])
    x_mm, y_mm = pixel_to_table_mm(H, u, v)
    plan_approach(x_mm, y_mm, float(arm.dims["grasp_z_mm"]), limits=arm.limits, signs=arm.signs, dims=arm.dims)
    return {"px": [round(u, 1), round(v, 1)], "xy_mm": [x_mm, y_mm]}


def execute_closed_loop(
    instruction: str,
    compiled: dict,
    frame_provider,
    H: np.ndarray,
    arm_url: str = "http://127.0.0.1:8765",
    vlm_url: str = "http://127.0.0.1:8081/v1/chat/completions",
    dry_run: bool = True,
    max_retries: int = 2,
    regrasp: bool = False,
    cancel: threading.Event | None = None,
) -> dict:
    """Execute an already-compiled (approved) plan, verifying pick/place steps with bounded retry.

    After each pick/place the arm moves through Home to the observe pose (jaws kept
    as they are) so neither the arm nor a held object is in the camera's view of
    the table, the VLM checks the result, and the arm returns Home. A pick whose
    jaws closed empty fails regardless of the VLM's answer. A failed
    pick is retried at the point where the object was seen. A failed place
    re-picks the object where it was seen and places it at the original target;
    if the object is not seen, the place cannot be retried and the run aborts.
    `regrasp=True` re-localizes each pick target from the camera (run_regrasp).
    `cancel` aborts the sequence (MotionAborted) before its next move once set.
    """
    if not compiled.get("valid") or compiled.get("has_clarify"):
        raise RuntimeError("refusing to execute invalid compiled plan")

    if not dry_run:
        _require_memory()
    arm = ArmPrimitives(url=arm_url, dry_run=dry_run, cancel=cancel)
    if _carries_tall(compiled):  # checks its own result, without the VLM
        _run_tall(arm, compiled, {"frame_provider": frame_provider, "H": H})
        return {"ok": True, "aborted": False, "abort_reason": "", "verifications": [], "history": arm.history}
    cam = {"frame_provider": frame_provider, "vlm_url": vlm_url, "H": H} if regrasp else None
    verifications: list[dict] = []
    aborted = False
    abort_reason = ""
    at_home = False
    held_label: str | None = None

    for idx, step in enumerate(compiled["steps"]):
        cur_step = dict(step)
        tool = cur_step["tool"]
        if tool not in ("pick", "place"):
            _run_monitored(arm, cur_step, cam)
            at_home = tool == "home"
            continue

        obj_label = cur_step.get("label") if tool == "pick" else (held_label or cur_step.get("label"))
        recovery: dict | None = None  # re-pick of a misplaced object before re-placing it
        step_done = False
        for attempt in range(max_retries + 1):
            if attempt:
                cur_step.pop("object", None)  # the failed attempt may have nudged it: look again
            if recovery is not None:
                _run_monitored(arm, recovery, cam)
            start = len(arm.history)
            _run_monitored(arm, cur_step, cam)
            grips = [h for h in arm.history[start:] if h["action"] in ("close_force_limited", "hold_check")]
            arm.observe()
            img_after = frame_provider()
            arm.home(keep_gripper=True)
            at_home = True
            ver = verify_step(img_after, cur_step, vlm_url=vlm_url, object_label=obj_label, H=H,
                              place_tolerance_mm=float(arm.dims["place_tolerance_mm"]))
            if tool == "pick" and grips and not grips[-1]["holding"]:
                ver["status"] = "retry"
                ver["reason"] = f"gripper is empty (load {grips[-1]['load_pct']}%); {ver['reason']}"
            ver["step_index"] = idx
            ver["attempt"] = attempt
            verifications.append(ver)

            if ver["status"] == "done":
                step_done = True
                break
            if attempt >= max_retries:
                abort_reason = ver["reason"] or f"{tool} failed verification"
                break

            adj = ver["adjusted_point"]
            if adj is None:
                if tool == "place":
                    abort_reason = f"'{obj_label}' not seen on the table; cannot retry the place"
                    break
                continue  # pick: retry at the same point
            try:
                target = _retry_target(arm, adj, img_after.shape, H)
            except IKError as exc:
                abort_reason = f"adjusted retry target invalid: {exc}"
                break
            if tool == "pick":
                cur_step.update(target)
            else:
                recovery = {"tool": "pick", "label": obj_label, "tilt_deg": cur_step.get("tilt_deg", 0.0), **target}

        if not step_done:
            aborted = True
            break
        if tool == "pick":
            held_label = obj_label

    # Always end at Home (success or abort); keep the jaws so a held object is not crushed.
    if not at_home:
        arm.home(keep_gripper=True)

    return {
        "ok": not aborted,
        "aborted": aborted,
        "abort_reason": abort_reason,
        "verifications": verifications,
        "history": arm.history,
    }


def run_closed_loop(
    instruction: str,
    frame_provider,
    arm_url: str = "http://127.0.0.1:8765",
    vlm_url: str = "http://127.0.0.1:8081/v1/chat/completions",
    dry_run: bool = True,
    max_retries: int = 2,
    H: np.ndarray | None = None,
    regrasp: bool = False,
) -> dict:
    """Plan from a fresh frame, then execute_closed_loop and save the run log."""
    img_before = frame_provider()
    if H is None:
        H, h_src = load_homography(img_before.shape[1], img_before.shape[0])
    else:
        h_src = "provided"

    vlm_res = plan_from_image(img_before, instruction, vlm_url=vlm_url)
    compiled = compile_plan(vlm_res["plan"], img_before.shape, H, frame=img_before)

    if compiled.get("has_clarify") or not compiled.get("valid"):
        run_dir = save_run_log(instruction, img_before, vlm_res, compiled, [], h_src)
        return {
            "ok": False,
            "aborted": False,
            "clarify": bool(compiled.get("has_clarify")),
            "compiled": compiled,
            "verifications": [],
            "history": [],
            "run_dir": str(run_dir),
        }

    res = execute_closed_loop(
        instruction, compiled, frame_provider, H,
        arm_url=arm_url, vlm_url=vlm_url, dry_run=dry_run,
        max_retries=max_retries, regrasp=regrasp,
    )
    run_dir = save_run_log(
        instruction, img_before, vlm_res, compiled, res["history"], h_src,
        extra={k: res[k] for k in ("verifications", "aborted", "abort_reason")},
    )
    return {**res, "compiled": compiled, "run_dir": str(run_dir)}


def _render_scene(objects: list[dict]) -> np.ndarray:
    img = np.full((720, 1280, 3), (225, 225, 222), dtype=np.uint8)
    cv2.rectangle(img, (40, 40), (1240, 680), (185, 185, 180), 3)
    for obj in objects:
        cx, cy = obj["center"]
        if obj["kind"] == "rect":
            w, h = obj["size"]
            cv2.rectangle(img, (cx - w // 2, cy - h // 2), (cx + w // 2, cy + h // 2), obj["color"], -1)
            cv2.rectangle(img, (cx - w // 2, cy - h // 2), (cx + w // 2, cy + h // 2), (40, 40, 40), 2)
        else:
            r = obj["radius"]
            cv2.circle(img, (cx, cy), r, obj["color"], -1)
            cv2.circle(img, (cx, cy), r, (40, 40, 40), 2)
            cv2.circle(img, (cx, cy), int(r * 0.65), (160, 70, 20), 2)
    return img


def run_verify_benchmark(vlm_url: str, arm_url: str) -> int:
    """Test Phase 4 closed-loop verification: success, retry->success, and abort->Home."""
    red_obj = {"name": "red square block", "center": (320, 260), "kind": "rect", "color": (40, 40, 220), "size": (90, 90)}
    red_shifted = {"name": "red square block", "center": (420, 260), "kind": "rect", "color": (40, 40, 220), "size": (90, 90)}
    blue_obj = {"name": "blue round cup", "center": (660, 440), "kind": "circle", "color": (220, 100, 30), "radius": 55}
    green_obj = {"name": "green rectangle marker", "center": (980, 230), "kind": "rect", "color": (50, 185, 60), "size": (130, 70)}

    f_before = _render_scene([red_obj, blue_obj, green_obj])
    f_shifted = _render_scene([red_shifted, blue_obj, green_obj])
    f_picked = _render_scene([blue_obj, green_obj])

    # 1. Success on first attempt
    print("\n=== Verify Benchmark 1: Pick succeeds -> done ===")
    frames_1 = iter([f_before, f_picked])
    res1 = run_closed_loop(
        "Pick up the red square block",
        lambda: next(frames_1, f_picked),
        arm_url=arm_url,
        vlm_url=vlm_url,
        dry_run=True,
        max_retries=2,
    )
    print(f"  ok={res1['ok']} verifications={[(v['status'], v['reason']) for v in res1['verifications']]}")
    assert res1["ok"] and res1["verifications"][0]["status"] == "done", f"Expected done: {res1}"

    # 2. Missed grasp (shifted 100px) -> retry -> success
    print("\n=== Verify Benchmark 2: Missed grasp -> retry -> done ===")
    frames_2 = iter([f_before, f_shifted, f_picked])
    res2 = run_closed_loop(
        "Pick up the red square block",
        lambda: next(frames_2, f_picked),
        arm_url=arm_url,
        vlm_url=vlm_url,
        dry_run=True,
        max_retries=2,
    )
    print(f"  ok={res2['ok']} verifications={[(v['status'], v['adjusted_point'], v['reason']) for v in res2['verifications']]}")
    assert res2["ok"] and len(res2["verifications"]) == 2, f"Expected 2 verifications (retry then done): {res2}"
    assert res2["verifications"][0]["status"] == "retry"
    assert res2["verifications"][1]["status"] == "done"

    # 3. Exhausted retries -> safe Home fallback
    print("\n=== Verify Benchmark 3: Exhausted retries -> safe Home abort ===")
    frames_3 = iter([f_before, f_before, f_before, f_before])
    res3 = run_closed_loop(
        "Pick up the red square block",
        lambda: next(frames_3, f_before),
        arm_url=arm_url,
        vlm_url=vlm_url,
        dry_run=True,
        max_retries=1,
    )
    actions3 = [h["action"] for h in res3["history"]]
    print(f"  aborted={res3['aborted']} last_action={actions3[-2:] if len(actions3) >= 2 else actions3}")
    assert res3["aborted"] and not res3["ok"], f"Expected abort: {res3}"
    assert "home" in actions3, f"Expected safe Home fallback in history: {actions3}"

    print("\nCLOSED-LOOP VERIFICATION BENCHMARK PASSED (3/3)")
    return 0


def run_benchmark(vlm_url: str, arm_url: str) -> int:
    """Run 4 end-to-end dry-run prompts against local Qwen3-VL-8B on the synthetic desk."""
    img, _ = make_synthetic_desk(LOGS_DIR / "synthetic_desk.jpg")
    H, h_src = load_homography(img.shape[1], img.shape[0])

    cases = [
        ("Pick up the red square block and place it next to the blue cup", "pick_place"),
        ("Hover over the green rectangle marker", "hover"),
        ("Wave hello to me", "replay"),
        ("Pick up the yellow banana", "clarify"),
    ]

    for prompt, kind in cases:
        print(f"\n=== Benchmark [{kind}]: {prompt!r} ===")
        vlm_res = plan_from_image(img, prompt, vlm_url=vlm_url)
        compiled = compile_plan(vlm_res["plan"], img.shape, H)
        history = execute_plan(compiled, arm_url=arm_url, dry_run=True)
        run_dir = save_run_log(prompt, img, vlm_res, compiled, history, h_src)

        print(f"  Elapsed: {vlm_res['elapsed_s']}s | Valid: {compiled['valid']} | Clarify: {compiled['has_clarify']}")
        print(f"  Summary: {compiled['summary']}")
        for i, st in enumerate(compiled["steps"], 1):
            print(f"    {i}. {st.get('tool')} px={st.get('px')} xy_mm={st.get('xy_mm')} name={st.get('name')} valid={st.get('valid')}")
        print(f"  Saved log: {run_dir}")

        if kind == "pick_place":
            assert compiled["valid"], f"Expected valid plan: {compiled}"
            tools = [s["tool"] for s in compiled["steps"]]
            assert "pick" in tools and "place" in tools, f"Expected pick & place, got {tools}"
            pick_step = next(s for s in compiled["steps"] if s["tool"] == "pick")
            err = math.hypot(pick_step["px"][0] - 320.0, pick_step["px"][1] - 260.0)
            print(f"  Pick pixel error vs red block (320, 260): {err:.1f} px")
            assert err < 25.0, f"Pick grounding error {err:.1f} px >= 25 px"
            assert len(history) > 0, "Expected dry-run history"
        elif kind == "hover":
            assert compiled["valid"], f"Expected valid plan: {compiled}"
            hov = next(s for s in compiled["steps"] if s["tool"] == "hover")
            err = math.hypot(hov["px"][0] - 980.0, hov["px"][1] - 230.0)
            print(f"  Hover pixel error vs green marker (980, 230): {err:.1f} px")
            assert err < 25.0, f"Hover grounding error {err:.1f} px >= 25 px"
            assert len(history) > 0, "Expected dry-run history"
        elif kind == "replay":
            assert compiled["valid"], f"Expected valid plan: {compiled}"
            rep = next((s for s in compiled["steps"] if s["tool"] == "run_replay"), None)
            assert rep is not None and rep.get("name") == "DUM-E: Excited Wave", f"Unexpected replay step: {compiled['steps']}"
            assert any(h["action"] == "replay" for h in history)
        elif kind == "clarify":
            assert compiled["has_clarify"], f"Expected clarify for missing banana, got {compiled}"
            assert not compiled["valid"]
            assert history == []

    print("\nVLM AGENT BENCHMARK PASSED (4/4)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Plain-language VLM planner for the SO-101 arm.")
    parser.add_argument("--prompt", help="Plain-language instruction")
    parser.add_argument("--image", type=Path, default=None, help="Input image path (defaults to synthetic 1280x720 desk)")
    parser.add_argument("--vlm-url", default="http://127.0.0.1:8081/v1/chat/completions")
    parser.add_argument("--arm-url", default="http://127.0.0.1:8765")
    parser.add_argument("--execute", action="store_true", help="Send approved commands to live arm_webapp.py")
    parser.add_argument("--yes", action="store_true", help="Skip interactive confirmation when --execute is set")
    parser.add_argument("--benchmark", action="store_true", help="Run 4-prompt dry-run benchmark")
    parser.add_argument("--verify-benchmark", action="store_true", help="Run 3-case closed-loop verification benchmark")
    args = parser.parse_args()

    if args.benchmark:
        return run_benchmark(args.vlm_url, args.arm_url)
    if args.verify_benchmark:
        return run_verify_benchmark(args.vlm_url, args.arm_url)
    if not args.prompt:
        parser.error("--prompt or --benchmark is required")

    if args.image is None:
        img, _ = make_synthetic_desk(LOGS_DIR / "synthetic_desk.jpg")
    else:
        img = cv2.imread(str(args.image))
        if img is None:
            print(f"error: failed to read image: {args.image}", file=sys.stderr)
            return 1

    H, h_src = load_homography(img.shape[1], img.shape[0])
    vlm_res = plan_from_image(img, args.prompt, vlm_url=args.vlm_url)
    compiled = compile_plan(vlm_res["plan"], img.shape, H, frame=img if args.image else None)

    print(f"Summary: {compiled['summary']} ({vlm_res['elapsed_s']}s, homography={h_src})")
    print(json.dumps(compiled, indent=2))

    dry_run = not args.execute
    if args.execute and compiled["valid"] and not args.yes:
        ans = input("Approve & execute on live arm? [y/N] ").strip().lower()
        if ans not in ("y", "yes"):
            print("Aborted by user; running dry-run log only.")
            dry_run = True

    history = execute_plan(compiled, arm_url=args.arm_url, dry_run=dry_run)
    run_dir = save_run_log(args.prompt, img, vlm_res, compiled, history, h_src)
    print(f"Saved run log & overlay: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
