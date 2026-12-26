"""See where objects lie on the mat, and correct a placement that missed its target."""

import json
import math
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from primitives import SQUEEZE_PCT, ArmPrimitives

CAMERA_CONFIG = Path(__file__).resolve().parent.parent / "config" / "camera.json"
MARKER_HALF_MM = 21.0  # printed square and a margin
SEARCH_MM = (160.0, 304.0, -120.0, 120.0)  # x, y range: the mat clear of the folded gripper, captions and far edge
PX_PER_MM = 4
MIN_AREA_MM2 = 120.0
COLOUR_DIFF = 6.0  # Lab chroma distance from the paper; shadows stay below it
DARK_DIFF = 45.0  # Lab lightness below the paper, for black objects
# A tall object looks further from the point below the camera than it stands, by up to
# this share of the distance (4.7 % measured for a 5 cm stapler, 0 for 2.5 cm figures).
MAX_PERSPECTIVE = 0.06
# Pieces of one colour (Lab chroma) this close together are one object: a white top looks
# like the paper and leaves only the coloured edges of a box.
SAME_COLOUR = 10.0
PIECE_GAP_MM = 25.0
SEEN_NEAR_MM = 40.0  # how far from its target a placed object is looked for
MAX_CORRECTIONS = 2
# What is seen must be about as wide as what was set down, or only a part of it is seen.
WIDTH_MATCH = (0.6, 1.5)


def markers_mm(H: np.ndarray) -> list[tuple[float, float]]:
    """Centres of the printed markers in the arm's table frame."""
    px = json.loads(CAMERA_CONFIG.read_text())["markers_px"].values()
    seen = [H @ [u, v, 1.0] for u, v in px]
    return [(p[0] / p[2], p[1] / p[2]) for p in seen]


def _measure(lab: np.ndarray, blobs: list[np.ndarray], x0: float, y0: float) -> dict:
    """Centre, size, long axis and mean colour of the object made up of `blobs`."""
    inside = np.zeros(lab.shape[:2], np.uint8)
    cv2.drawContours(inside, blobs, -1, 1, -1)
    if len(blobs) == 1:
        mm = np.argwhere(inside).astype(np.float64) / PX_PER_MM + (x0, y0)
        _, axes = np.linalg.eigh(np.cov((mm - mm.mean(axis=0)).T))
    else:  # the weight of the pieces says nothing about the whole: take its tightest box
        mm = np.concatenate(blobs)[:, 0, ::-1].astype(np.float64) / PX_PER_MM + (x0, y0)
        side = np.diff(cv2.boxPoints(cv2.minAreaRect(mm.astype(np.float32))), axis=0)[:2].astype(np.float64)
        side = side[np.argsort(np.hypot(*side.T))]
        axes = (side / np.hypot(*side.T)[:, None]).T
    spans = mm @ axes  # columns: across the object, along it
    low, high = spans.min(axis=0), spans.max(axis=0)
    return {"xy": tuple(float(v) for v in axes @ ((low + high) / 2.0)),
            "width": float(high[0] - low[0]), "length": float(high[1] - low[1]),
            "axis": math.degrees(math.atan2(axes[1, 1], axes[0, 1])) % 180.0,
            "colour": [float(v) for v in cv2.mean(lab, inside)[1:3]]}


def _one_object(a: tuple[np.ndarray, dict], b: tuple[np.ndarray, dict]) -> bool:
    if math.dist(a[1]["colour"], b[1]["colour"]) > SAME_COLOUR:
        return False
    p, q = (blob[::4, 0].astype(np.float64) for blob in (a[0], b[0]))
    return float(np.hypot(*(p[:, None] - q[None]).transpose(2, 0, 1)).min()) <= PIECE_GAP_MM * PX_PER_MM


def find_objects(frame: np.ndarray, H: np.ndarray) -> list[dict]:
    """Objects on the mat, largest first: centre, size (mm), long axis (deg), mean colour."""
    x0, x1, y0, y1 = SEARCH_MM
    to_top = np.array([[0, PX_PER_MM, -y0 * PX_PER_MM], [PX_PER_MM, 0, -x0 * PX_PER_MM], [0, 0, 1.0]])
    size = (int((y1 - y0) * PX_PER_MM), int((x1 - x0) * PX_PER_MM))
    top = cv2.warpPerspective(frame, to_top @ H, size)  # rows: x, columns: y
    lab = cv2.cvtColor(cv2.GaussianBlur(top, (5, 5), 0).astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    paper = cv2.blur(cv2.medianBlur(cv2.resize(top, None, fx=0.25, fy=0.25), 91), (31, 31))
    paper = cv2.cvtColor(cv2.resize(paper, size).astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    diff = lab - paper
    mask = ((np.hypot(diff[..., 1], diff[..., 2]) > COLOUR_DIFF) | (diff[..., 0] < -DARK_DIFF)).astype(np.uint8)
    for mx, my in markers_mm(H):
        a = [int((v - o) * PX_PER_MM) for v, o in ((my - MARKER_HALF_MM, y0), (mx - MARKER_HALF_MM, x0))]
        b = [int((v - o) * PX_PER_MM) for v, o in ((my + MARKER_HALF_MM, y0), (mx + MARKER_HALF_MM, x0))]
        cv2.rectangle(mask, a, b, 0, -1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # Closing up to the border of the picture would stretch an object near it out to the border.
    mask = cv2.copyMakeBorder(mask, 21, 21, 21, 21, cv2.BORDER_CONSTANT, value=0)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))[21:-21, 21:-21].copy()
    groups: list[list[tuple[np.ndarray, dict]]] = []
    for blob in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        if cv2.contourArea(blob) < MIN_AREA_MM2 * PX_PER_MM**2:
            continue
        piece = (blob, _measure(lab, [blob], x0, y0))
        joined = [g for g in groups if any(_one_object(piece, other) for other in g)]
        groups = [g for g in groups if not any(g is j for j in joined)] + [[piece, *(p for g in joined for p in g)]]
    found = [g[0][1] if len(g) == 1 else _measure(lab, [blob for blob, _ in g], x0, y0) for g in groups]
    return sorted(found, key=lambda o: -o["length"] * o["width"])


def object_near(frame: np.ndarray, H: np.ndarray, spot: tuple[float, float], width: float | None) -> dict | None:
    """The object closest to `spot`, within SEEN_NEAR_MM and about `width` wide when that is known."""
    near = [o for o in find_objects(frame, H) if math.dist(o["xy"], spot) <= SEEN_NEAR_MM
            and (width is None or WIDTH_MATCH[0] <= o["width"] / width <= WIDTH_MATCH[1])]
    return min(near, key=lambda o: math.dist(o["xy"], spot), default=None)


def unexplained_miss(seen: tuple[float, float], target: tuple[float, float], below_camera: np.ndarray) -> np.ndarray:
    """How far (mm, x and y) `seen` is from `target`, less what the object's height can explain."""
    miss = np.subtract(seen, target)
    outward = np.subtract(target, below_camera)
    share = float(miss @ outward) / max(float(outward @ outward), 1.0)
    return miss - min(max(share, 0.0), MAX_PERSPECTIVE) * outward


def correct_placement(arm: ArmPrimitives, target: tuple[float, float], look: Callable[[], np.ndarray],
                      H: np.ndarray) -> dict | None:
    """Look at an object just placed at `target` and move it when it missed.

    The arm must be Home, out of the camera's view. Misses up to `place_precision_mm` are
    left alone, and so is an object of another width than the one set down. Picking the object up again where it is seen cancels its offset along the
    jaws; across them it always ends up between the jaws, so there the arm is sent
    as far to the other side as it missed. Returns the object as last seen, or None
    when it is not near the target. Every look is recorded as `placement_check`.
    """
    precision = float(arm.dims["place_precision_mm"])
    room = float(arm.dims["gripper_max_span_mm"]) - 2.0 * float(arm.dims["grasp_clearance_mm"])
    sent = np.array(target, dtype=float)
    placed_width = next((e["width_mm"] for e in reversed(arm.history) if e["action"] == "pick"), None)
    for left in range(MAX_CORRECTIONS, -1, -1):
        frame = look()
        h, w = frame.shape[:2]
        below = H @ np.array([w / 2.0, h / 2.0, 1.0])
        near = [o for o in find_objects(frame, H) if math.dist(o["xy"], target) <= SEEN_NEAR_MM]
        if not near:
            arm._record("placement_check", target=list(target), seen=None)
            return None
        obj = min(near, key=lambda o: math.dist(o["xy"], target))
        miss = unexplained_miss(obj["xy"], target, below[:2] / below[2])
        off = float(np.hypot(*miss))
        whole = placed_width is None or WIDTH_MATCH[0] <= obj["width"] / placed_width <= WIDTH_MATCH[1]
        correct = off > precision and left > 0 and obj["width"] <= room and whole
        arm._record("placement_check", target=[round(float(v), 1) for v in target],
                    seen=[round(v, 1) for v in obj["xy"]], miss_mm=[round(float(v), 1) for v in miss],
                    off_mm=round(off, 1), width_mm=round(obj["width"], 1), correcting=correct)
        if not correct:
            return obj
        across = math.radians(obj["axis"] + 90.0)
        across = np.array([math.cos(across), math.sin(across)])
        sent = sent - across * float(miss @ across)
        closing = (obj["axis"] + 90.0) % 180.0
        grip = arm.pick(*obj["xy"], width_mm=obj["width"], closing_axis_deg=closing, squeeze_pct=SQUEEZE_PCT,
                        min_tilt_deg=arm.tilt_to_place(float(sent[0]), float(sent[1]), closing))
        if not grip["holding"]:  # going down again with empty jaws would push the object away
            arm.home(keep_gripper=True)
            return obj
        arm.place(float(sent[0]), float(sent[1]))
        arm.home(keep_gripper=True)
    return None
