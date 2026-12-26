#!/usr/bin/env python3
"""Find tall round objects standing on the mat (bottles, cans) in the overhead picture.

The camera looks down, so the top of a standing object is drawn larger than its base and
further from the point below the camera, both by H / (H - height). A round rim in the
picture, the arc of its base and the straight sides between them therefore give where the
object stands, how wide it is and how tall. Too tall to be gripped from above, such an
object is carried with a front grip (front_grip.py).
"""

import math
import sys

import cv2
import numpy as np

# The overhead camera's lens in pixels of a 1920 px wide picture (focal length, centre),
# fitted to a 16 cm bottle at two known spots. Heights are good to about 5 %.
FOCAL_PX, CENTER_PX = 1416.0, (926.0, 511.0)
PX_PER_MM = 4
VIEW_MM = (110.0, 370.0, -200.0, 200.0)  # x, y range searched for rims, beyond the mat too
EDGE = 6.0  # grey levels per pixel; the edges of shadows stay below it
EDGE_NEAR_MM = 1.0
RIM_DIAMETER_MM = (30.0, 110.0)  # as drawn on the mat, so larger than it is
DIAMETER_MM = 22.0  # narrowest object looked for
RIM_SEEN, BASE_SEEN, SIDE_SEEN = 0.85, 0.5, 0.4  # share of each outline that has to show as an edge
CLEAR_RING, RING_APART_MM = 0.8, 8.0
PAPER_SEEN = 0.8  # share of bare mat just outside the base; a longer object goes on there
TALL_MM, MAX_HEIGHT_MM = 60.0, 200.0
# While it is held the gripper may cover some of the rim, and only leans up to this are looked for.
HELD_RIM_SEEN, HELD_RIM_IN_VIEW, LEAN_SEEN_DEG = 0.7, 0.4, 20.0


def camera_position(H: np.ndarray, width: int) -> np.ndarray:
    """The overhead camera's lens in the table frame (mm), from the picture-to-mat homography `H`."""
    s = width / 1920.0
    K = np.array([[FOCAL_PX * s, 0, CENTER_PX[0] * s], [0, FOCAL_PX * s, CENTER_PX[1] * s], [0, 0, 1.0]])
    m = np.linalg.inv(K) @ np.linalg.inv(H)
    m *= 2.0 / (np.linalg.norm(m[:, 0]) + np.linalg.norm(m[:, 1])) * np.sign(m[2, 2])
    u, _, vt = np.linalg.svd(np.column_stack([m[:, 0], m[:, 1], np.cross(m[:, 0], m[:, 1])]))
    return -(u @ vt).T @ m[:, 2]


def _circle(center: np.ndarray, radius: float, angles: np.ndarray) -> np.ndarray:
    return center + radius * np.column_stack([np.cos(angles), np.sin(angles)])


def _seen(mask: np.ndarray, points_mm: np.ndarray) -> float:
    """Share of the points (mm) at which `mask`, a view of the mat from above, is set."""
    rows = np.round((points_mm[:, 0] - VIEW_MM[0]) * PX_PER_MM).astype(int)
    cols = np.round((points_mm[:, 1] - VIEW_MM[2]) * PX_PER_MM).astype(int)
    inside = (rows >= 0) & (rows < mask.shape[0]) & (cols >= 0) & (cols < mask.shape[1])
    return float(mask[rows[inside], cols[inside]].sum()) / len(points_mm)


def _fit_circle(points: np.ndarray) -> tuple[np.ndarray, float]:
    a = np.column_stack([2.0 * points, np.ones(len(points))])
    s = np.linalg.lstsq(a, (points**2).sum(axis=1), rcond=None)[0]
    return s[:2], math.sqrt(max(s[2] + s[0] ** 2 + s[1] ** 2, 0.0))


def _stand(near_edge: np.ndarray, paper: np.ndarray, below: np.ndarray, cam_z: float, rim: np.ndarray, radius: float) -> dict | None:
    """The base that a rim belongs to: its centre, diameter and height below the rim."""
    away = rim - below
    dist = float(np.hypot(*away))
    fits: list[dict] = []
    rings: list[dict] = []  # every height looked at, with how clearly the ring shows
    for height in np.arange(TALL_MM, MAX_HEIGHT_MM + 1.0, 2.0):
        shrink = 1.0 - height / cam_z
        base, r = below + away * shrink, radius * shrink
        if 2 * r < DIAMETER_MM:
            break
        # The base shows on the side facing the camera, where the rim does not cover it.
        facing = math.atan2(*-away[::-1])
        angles = np.linspace(facing - 1.2, facing + 1.2, 60)
        arc = _circle(base, r, angles)
        arc = arc[np.hypot(*(arc - rim).T) > radius + 2.0]
        apart = dist * (1.0 - shrink)
        if len(arc) < 30 or apart <= radius - r + 5.0:
            continue
        # Both circles touch the sides at the same angle from the line between their centres.
        lean = math.acos((radius - r) / apart)
        out = math.atan2(*away[::-1])
        sides = []
        for a in (out + lean, out - lean):
            n = np.array([math.cos(a), math.sin(a)])
            line = (base + r * n) + np.linspace(0.05, 0.95, 40)[:, None] * ((rim + radius * n) - (base + r * n))
            sides.append(_seen(near_edge, line))
        seen = _seen(near_edge, arc)
        rings.append({"xy": tuple(base.tolist()), "diameter": 2.0 * r, "height": float(height),
                      "seen": (round(seen, 2), round(min(sides), 2))})
        if ((seen >= CLEAR_RING or (seen >= BASE_SEEN and min(sides) >= SIDE_SEEN))
                and _seen(paper, np.vstack([_circle(base, r + d, angles) for d in (4.0, 7.0)])) >= PAPER_SEEN):
            fits.append(rings[-1])
    # Rings higher up on the object fit as well: the base is the lowest one that stands out.
    clearest = [a for a in fits if all(a["seen"][0] >= b["seen"][0] for b in fits
                                       if abs(a["height"] - b["height"]) <= RING_APART_MM)]
    # Close to the point below the camera the sides are short and faint. The object shows
    # there all the same, by two clear rings one below the other.
    clear = [c for c in clearest if c["seen"][0] >= CLEAR_RING]
    stacked = bool(clear) and clear[-1]["height"] - clear[0]["height"] > 2.0 * RING_APART_MM
    if not stacked and not any(f["seen"][1] >= SIDE_SEEN for f in fits):
        return None
    # The edge of the base is blurred over 1-2 cm of height; its lower end is the mat.
    base = clearest[-1]
    for ring in rings[rings.index(base) + 1:]:
        if ring["seen"][0] < clearest[-1]["seen"][0] - 0.1:
            break
        base = ring
    return base


def _view(frame: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The mat from above (rows: x, columns: y): in grey, near an edge, on an edge, bare paper."""
    x0, x1, y0, y1 = VIEW_MM
    to_top = np.array([[0, PX_PER_MM, -y0 * PX_PER_MM], [PX_PER_MM, 0, -x0 * PX_PER_MM], [0, 0, 1.0]])
    size = (int((y1 - y0) * PX_PER_MM), int((x1 - x0) * PX_PER_MM))
    top = cv2.GaussianBlur(cv2.warpPerspective(frame, to_top @ H, size), (5, 5), 0)  # rows: x, columns: y
    grey = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY)
    darkest = top.min(axis=2)  # colour channel: low for anything coloured or black, not for a shadow
    paper = (darkest > 0.5 * np.median(darkest)).astype(np.uint8)
    slope = np.hypot(cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1)) / 4.0
    edges = (slope > EDGE).astype(np.uint8)
    reach = int(2 * EDGE_NEAR_MM * PX_PER_MM) + 1
    return grey, cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach))), edges, paper


def find_tall(frame: np.ndarray, H: np.ndarray) -> list[dict]:
    """Standing round objects: base centre `xy`, `diameter` and `height` (mm), and the `rim` as drawn."""
    grey, near_edge, edges, paper = _view(frame, H)
    *below, cam_z = camera_position(H, frame.shape[1])

    low, high = (int(d / 2.0 * PX_PER_MM) for d in RIM_DIAMETER_MM)
    circles = cv2.HoughCircles(grey, cv2.HOUGH_GRADIENT, 1.5, 24, param1=60, param2=45, minRadius=low, maxRadius=high)
    around = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False)
    rows, cols = np.nonzero(edges)
    edge_mm = np.column_stack([rows / PX_PER_MM + VIEW_MM[0], cols / PX_PER_MM + VIEW_MM[2]])
    found: list[dict] = []
    for col, row, r in ([] if circles is None else circles[0][:20]):
        rim, radius = np.array([row / PX_PER_MM + VIEW_MM[0], col / PX_PER_MM + VIEW_MM[2]]), r / PX_PER_MM
        for slack in (3.0, 1.5, 1.0):  # settle on the edge points along the circle
            on = edge_mm[np.abs(np.hypot(*(edge_mm - rim).T) - radius) < slack]
            if len(on) < 50:
                break
            rim, radius = _fit_circle(on)
        if _seen(near_edge, _circle(rim, radius, around)) < RIM_SEEN:
            continue
        stand = _stand(near_edge, paper, np.array(below), float(cam_z), rim, radius)
        if stand is not None:
            found.append({**stand, "rim": (tuple(rim.tolist()), float(radius))})
    # Inner rings of one object give several finds around the same base: keep the widest.
    kept: list[dict] = []
    for o in sorted(found, key=lambda o: -o["rim"][1]):
        if all(math.dist(o["xy"], k["xy"]) > max(o["diameter"], k["diameter"]) for k in kept):
            kept.append(o)
    return kept


def _drawn_rim(H: np.ndarray, width: int, xy: tuple[float, float], tall: dict, lift: float) -> tuple[np.ndarray, float]:
    """Where the rim of an object upright at `xy` is drawn, `lift` mm up, and its growth against the object."""
    *below, cam_z = camera_position(H, width)
    grown = float(1.0 / (1.0 - (tall["height"] + lift) / cam_z))
    return np.array(below) + (np.array(xy) - below) * grown, grown


def _in_picture(H: np.ndarray, shape: tuple[int, ...], points_mm: np.ndarray, margin: float = 6.0) -> np.ndarray:
    p = np.concatenate([points_mm, np.ones((*points_mm.shape[:-1], 1))], axis=-1) @ np.linalg.inv(H).T
    u, v = p[..., 0] / p[..., 2], p[..., 1] / p[..., 2]
    return (u > margin) & (u < shape[1] - margin) & (v > margin) & (v < shape[0] - margin)


def top_in_view(H: np.ndarray, shape: tuple[int, ...], xy: tuple[float, float], tall: dict) -> bool:
    """Whether the camera sees the whole rim of the object when it stands at `xy`."""
    rim, grown = _drawn_rim(H, shape[1], xy, tall, 0.0)
    ring = _circle(rim, tall["diameter"] / 2.0 * grown, np.linspace(0.0, 2.0 * math.pi, 60, endpoint=False))
    return bool(_in_picture(H, shape, ring).all())


def lean_deg(frame: np.ndarray, H: np.ndarray, xy: tuple[float, float], tall: dict, lift: float,
             pivot: float) -> tuple[float, float] | None:
    """How far a held object leans towards +x and +y (deg), from where its rim shows instead of straight above `xy`.

    `tall` is it as find_tall saw it standing, `lift` its height above the mat and `pivot`
    the height at which it is gripped, both mm. None when the rim does not show near there:
    then it leans more than about LEAN_SEEN_DEG, or something covers it.
    """
    near_edge = _view(frame, H)[1]
    rim, grown = _drawn_rim(H, frame.shape[1], xy, tall, lift)
    lever = tall["height"] - pivot
    window = lever * math.sin(math.radians(LEAN_SEEN_DEG)) * grown
    around = np.linspace(0.0, 2.0 * math.pi, 120, endpoint=False)
    steps = np.arange(-window, window + 0.1, 1.0)
    dx, dy = (g.ravel() for g in np.meshgrid(steps, steps, indexing="ij"))
    best, off = 0.0, np.zeros(2)  # share of the rim seen, how far off it is
    for size in (0.94, 0.97, 1.0, 1.03, 1.06):
        ring = _circle(rim, tall["diameter"] / 2.0 * grown * size, around)
        points = np.stack([ring[:, 0] + dx[:, None], ring[:, 1] + dy[:, None]], axis=-1)
        rows = np.round((points[..., 0] - VIEW_MM[0]) * PX_PER_MM).astype(int)
        cols = np.round((points[..., 1] - VIEW_MM[2]) * PX_PER_MM).astype(int)
        inside = (rows >= 0) & (rows < near_edge.shape[0]) & (cols >= 0) & (cols < near_edge.shape[1])
        inside &= _in_picture(H, frame.shape, points)
        on_edge = np.where(inside, near_edge[np.where(inside, rows, 0), np.where(inside, cols, 0)], 0).sum(axis=1)
        # A lifted rim can reach out of the picture: judge the part that is in it.
        seen = np.where(inside.mean(axis=1) >= HELD_RIM_IN_VIEW, on_edge / np.maximum(inside.sum(axis=1), 1), 0.0)
        if seen.max() > best:
            best = float(seen.max())
            fits = seen >= best - 0.01  # the edges are a few mm wide: take the middle of all that fit
            off = np.array([dx[fits].mean(), dy[fits].mean()])
    if best < HELD_RIM_SEEN:
        return None
    x, y = np.degrees(np.arcsin(np.clip(off / grown / lever, -1.0, 1.0)))
    return float(x), float(y)


def drawn_outline(tall: dict) -> np.ndarray:
    """Outline (mm, on the mat) that a find_tall object covers in the picture: from its base to its rim."""
    around = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
    (rim, radius), base = tall["rim"], np.array(tall["xy"])
    points = np.vstack([_circle(np.array(rim), radius, around), _circle(base, tall["diameter"] / 2.0, around)])
    return cv2.convexHull(points.astype(np.float32))[:, 0]


def main() -> int:
    from vlm_agent import load_homography

    for path in sys.argv[1:]:
        frame = cv2.imread(path)
        if frame is None:
            print(f"{path}: cannot be read", file=sys.stderr)
            return 1
        tall = find_tall(frame, load_homography(frame.shape[1], frame.shape[0])[0])
        print(path, [f"({o['xy'][0]:.0f}, {o['xy'][1]:.0f}) mm, {o['diameter']:.0f} wide, {o['height']:.0f} tall, "
                     f"seen {o['seen']}" for o in tall])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
