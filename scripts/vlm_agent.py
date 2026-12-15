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
import time
from pathlib import Path

import cv2
import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_config import ROOT, load_config, load_replays  # noqa: E402
from kinematics import (  # noqa: E402
    IKError,
    forward_kinematics,
    inverse_kinematics,
    load_dims,
    load_limits,
    load_signs,
    wrist_roll_for_jaw_direction,
)
from primitives import ArmPrimitives  # noqa: E402
from test_vlm import make_synthetic_desk, strip_code_fences  # noqa: E402

CAMERA_CFG_PATH = ROOT / "config" / "camera.json"
LOGS_DIR = ROOT / ".vlm_logs"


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


def plan_from_image(
    img: np.ndarray,
    instruction: str,
    vlm_url: str = "http://127.0.0.1:8080/v1/chat/completions",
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

    return {
        "plan": parsed,
        "raw": raw,
        "elapsed_s": round(elapsed, 3),
        "usage": data.get("usage") or {},
        "timings": data.get("timings") or {},
    }


def _norm_to_px(pt: list | tuple, width: int, height: int) -> tuple[float, float]:
    return (float(pt[0]) / 1000.0) * width, (float(pt[1]) / 1000.0) * height


def compile_plan(plan: dict, img_shape: tuple[int, ...], H: np.ndarray) -> dict:
    """Convert normalized VLM coordinates to table mm and pre-validate IK & replay names."""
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

    raw_steps = plan.get("steps") or []
    if not raw_steps:
        all_valid = False

    for step in raw_steps:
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

                pitch_deg = float(dims.get("grasp_pitch_deg", -102.0))
                z_hover = float(dims.get("hover_z_mm", 80.0))
                z_grasp = float(dims.get("grasp_z_mm", 2.0))
                z_drop = float(dims.get("drop_z_mm", 8.0))

                if tool == "hover":
                    z = float(step.get("z", z_hover))
                    sol = inverse_kinematics(x_mm, y_mm, z, pitch_deg=pitch_deg, limits=limits, signs=signs, dims=dims)
                    cstep["ik_preview"] = {"z": sol["targets"], "pitch_used_deg": sol["pitch_used_deg"]}
                elif tool == "pick":
                    sol_h = inverse_kinematics(x_mm, y_mm, z_hover, pitch_deg=pitch_deg, limits=limits, signs=signs, dims=dims)
                    sol_g = inverse_kinematics(x_mm, y_mm, z_grasp, pitch_deg=pitch_deg, limits=limits, signs=signs, dims=dims)
                    cstep["ik_preview"] = {"hover": sol_h["targets"], "grasp": sol_g["targets"], "pitch_used_deg": sol_g["pitch_used_deg"]}
                elif tool == "place":
                    sol_h = inverse_kinematics(x_mm, y_mm, z_hover, pitch_deg=pitch_deg, limits=limits, signs=signs, dims=dims)
                    sol_d = inverse_kinematics(x_mm, y_mm, z_drop, pitch_deg=pitch_deg, limits=limits, signs=signs, dims=dims)
                    cstep["ik_preview"] = {"hover": sol_h["targets"], "drop": sol_d["targets"], "pitch_used_deg": sol_d["pitch_used_deg"]}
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


def render_overlay(img: np.ndarray, compiled: dict, out_path: Path) -> None:
    """Draw target boxes, step crosshairs, pick->place arrows, and plan banner."""
    vis = img.copy()
    h, w = vis.shape[:2]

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

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)


def save_run_log(
    instruction: str,
    img: np.ndarray,
    vlm_res: dict,
    compiled: dict,
    history: list[dict],
    homography_source: str,
) -> Path:
    """Save frame, overlay, and JSON plan/history under .vlm_logs/."""
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = re.sub(r"[^a-z0-9]+", "_", instruction.lower()).strip("_")[:32] or "cmd"
    run_dir = LOGS_DIR / f"run_{stamp}_{slug}"
    run_dir.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(run_dir / "frame.jpg"), img)
    render_overlay(img, compiled, run_dir / "overlay.jpg")
    record = {
        "instruction": instruction,
        "homography_source": homography_source,
        "elapsed_s": vlm_res["elapsed_s"],
        "usage": vlm_res["usage"],
        "timings": vlm_res["timings"],
        "raw": vlm_res["raw"],
        "compiled": compiled,
        "history": history,
    }
    (run_dir / "plan.json").write_text(json.dumps(record, indent=2) + "\n")
    return run_dir


def execute_plan(
    compiled: dict,
    arm_url: str = "http://127.0.0.1:8765",
    dry_run: bool = True,
    cam: dict | None = None,
) -> list[dict]:
    """Execute a compiled plan through ArmPrimitives (refuses clarify or invalid plans).

    `cam` enables edge-grasp pick steps: {"frame_provider": callable, "vlm_url": str,
    "H": 3x3 homography}. Without it, pick falls back to the center-point primitive.
    """
    if compiled.get("has_clarify"):
        for step in compiled.get("steps") or []:
            if step.get("tool") == "clarify":
                print(f"Clarification needed: {step.get('question')}")
        return []
    if not compiled.get("valid"):
        raise RuntimeError("refusing to execute invalid compiled plan")

    arm = ArmPrimitives(url=arm_url, dry_run=dry_run)
    for step in compiled["steps"]:
        start = len(arm.history)
        _run_single_step(arm, step, cam=cam)
        monitor_step(arm, step, arm.history[start:])
    return arm.history


def verify_step(
    img_after: np.ndarray,
    step: dict,
    instruction: str,
    vlm_url: str = "http://127.0.0.1:8080/v1/chat/completions",
    timeout: int = 120,
) -> dict:
    """Stateless post-action VLM verification returning done | retry | abort."""
    resized = _resize_for_vlm(img_after)
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError("failed to JPEG-encode verification frame")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    tool = str(step.get("tool") or "")
    label = str(step.get("label") or "target object")
    if tool == "pick":
        prompt = (
            "Look at this overhead tabletop image.\n"
            f"Question: Is '{label}' currently visible lying on the table?\n"
            "Return ONLY valid JSON:\n"
            '{"object_present": true | false, "reason": "<short observation>", '
            '"point": [x, y] | null}\n'
            "If object_present is true, set \"point\" to its 0-1000 normalized [x, y] center. "
            "If object_present is false, set \"point\" to null."
        )
    else:
        prompt = (
            "You are verifying a robot PLACE step from an overhead tabletop image.\n"
            f"Overall instruction: {instruction}\n"
            f"Question: Is '{label}' resting at the intended destination on the table?\n"
            "Return ONLY valid JSON:\n"
            '{"object_present": true | false, "reason": "<short observation>", '
            '"point": [x, y] | null}'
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

    present = bool(parsed.get("object_present"))
    if tool == "pick":
        status = "retry" if present else "done"
    else:
        status = "done" if present else "retry"

    adj = parsed.get("point") if status == "retry" else None
    if not (isinstance(adj, list) and len(adj) == 2):
        adj = None

    return {
        "status": status,
        "reason": str(parsed.get("reason") or ""),
        "adjusted_point": adj,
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
            arm.pick(x, y)
    elif tool == "place":
        x, y = step["xy_mm"]
        arm.place(x, y)
    elif tool == "open_gripper":
        arm.open_gripper()
    elif tool == "close_gripper":
        arm.close_gripper()
    elif tool == "home":
        arm.home()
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
    vlm_url: str = "http://127.0.0.1:8080/v1/chat/completions",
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


MAX_PLAUSIBLE_SPAN_MM = 80.0  # a grippable object is narrower than this across its grasp axis
MAX_RECENTER_MM = 25.0  # a re-localized center must stay near the plan/hover center


def _localize_geometry(frame: np.ndarray, label: str, vlm_url: str, H: np.ndarray):
    """Localize one object and map its outline to table-mm geometry.

    Returns (loc, geom); `geom` is None when no outline was reported.
    """
    loc = localize_object(frame, label, vlm_url=vlm_url)
    quad = loc.get("quad")
    bbox = loc.get("bbox_2d")
    outline = quad if (isinstance(quad, list) and len(quad) >= 3) else (bbox if (isinstance(bbox, list) and len(bbox) == 4) else None)
    if outline is None:
        return loc, None
    geom = points_to_table_mm(outline, frame.shape, H)
    geom["source"] = "quad" if (isinstance(quad, list) and len(quad) >= 3) else "bbox"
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


def run_regrasp(
    arm: ArmPrimitives,
    step: dict,
    frame_provider,
    vlm_url: str,
    H: np.ndarray,
    on_step=None,
) -> dict:
    """Edge-grasp a pick step: hover open -> re-observe -> descend with a sized
    wrist roll and open jaws -> close -> lift.

    The gripper jaws close across the object's narrow axis (its "depth"), rotating
    the wrist so they pinch the two easiest-to-grip edges rather than the center.

    Localization runs twice: once from the clear view before the gripper occludes
    the object, and again while hovering (the requested hover-time detection). The
    hover view is validated and, if implausible (occluded), the clear-view result
    is used instead; only if neither works does it fall back to the plan center
    with roll 0.
    """
    cfg = arm.cfg
    limits = load_limits(cfg)
    signs = load_signs(cfg)
    dims = load_dims(cfg)

    z_hover = float(dims.get("hover_z_mm", 80.0))
    z_grasp = float(dims.get("grasp_z_mm", 2.0))
    pitch = float(dims.get("grasp_pitch_deg", -102.0))
    open_val = float(dims.get("gripper_open", 92.0))
    close_val = float(dims.get("gripper_close", 0.0))
    max_span_mm = float(dims.get("gripper_max_span_mm", 50.0))

    label = str(step.get("label") or "target object")
    x, y = step["xy_mm"]
    arm._record("regrasp", label=label, plan_xy_mm=[x, y])

    # 0. Clear-view localization before the gripper occludes the object.
    pre_frame = frame_provider()
    pre_loc, pre_geom = _localize_geometry(pre_frame, label, vlm_url, H)
    if pre_geom is not None and not _plausible(pre_geom, x, y):
        pre_geom = None

    hover_x, hover_y = pre_geom["center_mm"] if pre_geom is not None else [x, y]

    # 1. Open the jaws and hover above the (best-known) center.
    arm.hover(hover_x, hover_y, z=z_hover, pitch_deg=pitch, roll_deg=0.0, gripper=open_val, duration=1.5)
    if on_step:
        on_step("hover")

    # 2. Re-perceive the object while hovering (the requested hover-time detection).
    loc, geom = _localize_geometry(frame_provider(), label, vlm_url, H)
    if geom is not None and not _plausible(geom, hover_x, hover_y):
        geom = None
        arm._record("regrasp_occluded", bbox=loc.get("bbox_2d"), reason="hover localization implausible; using clear-view")

    if geom is None and pre_geom is not None:
        geom = pre_geom
    if geom is None:
        arm._record("regrasp_fallback", reason=loc.get("reason") or "no usable localization")
        sol = inverse_kinematics(x, y, z_grasp, pitch_deg=pitch, limits=limits, signs=signs, dims=dims)
        arm.move_ee(x, y, z_grasp, pitch_deg=pitch, roll_deg=0.0, duration=1.0)
        arm.close_gripper_force_limited(close_val=close_val)
        if not arm.dry_run:
            time.sleep(0.25)
        arm.hover(x, y, z=z_hover, pitch_deg=pitch, roll_deg=0.0, duration=1.0)
        return {"fallback": True, "reason": loc.get("reason"), "center_mm": [x, y], "roll_deg": 0.0}

    # 2b. Measure the orientation deterministically from the clear-view edges: the
    # VLM quad is unreliable for rotation, so Hough lines win when they are present.
    bbox_for_ori = (pre_loc.get("bbox_2d") if isinstance(pre_loc.get("bbox_2d"), list) and len(pre_loc["bbox_2d"]) == 4
                    else (loc.get("bbox_2d") if isinstance(loc.get("bbox_2d"), list) and len(loc["bbox_2d"]) == 4 else None))
    ori_deg, n_lines = (None, 0)
    if bbox_for_ori is not None:
        ori_deg, n_lines = detect_long_axis_deg(pre_frame, bbox_for_ori, H)
    if ori_deg is not None and n_lines >= 3:
        geom["long_axis_deg"] = ori_deg
        geom["short_axis_deg"] = round((ori_deg + 90.0) % 180.0, 2)
        geom["source"] = f"{geom.get('source')}+hough({n_lines} lines)"

    arm._record(
        "localize",
        label=label,
        source=geom.get("source"),
        center_mm=geom["center_mm"],
        span_mm=geom["span_mm"],
        length_mm=geom["length_mm"],
        long_axis_deg=geom["long_axis_deg"],
    )

    # 3. Replan the grasp from the measured boundaries. The wrist is NOT rotated
    #    for the grasp (wrist_roll_deg=0 is the reliable pick-up orientation).
    cx, cy = geom["center_mm"]
    roll = float(dims.get("wrist_roll_deg", 0.0))

    # Grasp pose with the fixed roll, plus any configured wrist-flex offset.
    sol = inverse_kinematics(cx, cy, z_grasp, pitch_deg=pitch, roll_deg=roll, limits=limits, signs=signs, dims=dims)
    grasp_targets = dict(sol["targets"])
    wf_offset = float(dims.get("wrist_flex_offset_deg", 0.0))
    wf_lo, wf_hi = limits["wrist_flex"]
    raw_wf = grasp_targets.get("wrist_flex", 0.0)
    if wf_offset:
        grasp_targets["wrist_flex"] = round(max(wf_lo, min(wf_hi, raw_wf + wf_offset)), 2)
    grasp_targets["gripper"] = open_val

    warnings: list[str] = []
    if geom["span_mm"] > max_span_mm:
        warnings.append(f"object span {geom['span_mm']:.1f} mm exceeds gripper max span {max_span_mm:.1f} mm")
    arm._record(
        "grasp_plan",
        center_mm=[cx, cy],
        roll_deg=roll,
        span_mm=geom["span_mm"],
        open_val=open_val,
        wrist_flex=raw_wf,
        wrist_flex_offset=wf_offset,
        wrist_flex_applied=grasp_targets["wrist_flex"],
        warnings=warnings,
    )

    # 4. Always open the jaws, then lower them onto the object, close, and lift.
    arm.open_gripper(value=open_val, duration=0.4)
    if on_step:
        on_step("open")
    arm.move_joints(grasp_targets, duration=1.0)
    if on_step:
        on_step("descend")
    arm.close_gripper_force_limited(close_val=close_val)
    if on_step:
        on_step("close")
    if not arm.dry_run:
        time.sleep(0.25)
    arm.hover(cx, cy, z=z_hover, pitch_deg=pitch, roll_deg=roll, duration=1.0)
    if on_step:
        on_step("lift")
    return {"fallback": False, "center_mm": [cx, cy], "roll_deg": roll, "span_mm": geom["span_mm"], "warnings": warnings}


def monitor_step(arm: ArmPrimitives, step: dict, step_entries: list[dict]) -> dict:
    """Analyze arm status after one plan step and record findings in history.

    Aggregates the per-move achievement warnings captured by ArmPrimitives._send_go
    (each `go` entry carries a `status`) and the final live FK pose, then appends a
    `monitor` history entry with a plain-language adjustment suggestion — e.g.
    wrist_flex saturating its mechanical limit during a grasp.
    """
    warnings: list[str] = []
    for e in step_entries:
        st = e.get("status") if isinstance(e.get("status"), dict) else None
        if st and isinstance(st.get("warnings"), list):
            warnings.extend(st["warnings"])

    deduped: list[str] = []
    seen: set[str] = set()
    for w in warnings:
        if w not in seen:
            seen.add(w)
            deduped.append(w)

    live = arm.live_joints()
    fk = forward_kinematics(live, signs=load_signs(arm.cfg), dims=load_dims(arm.cfg))

    wrist_warn = [w for w in deduped if "wrist_flex" in w]
    if wrist_warn:
        suggestion = (
            "wrist_flex is near its mechanical limit during this step; reduce "
            "grasp_pitch_deg in config/arm.json (currently -102°) or move the "
            "grasp target closer to the arm base"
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
        fk_mm=[fk["x"], fk["y"], fk["z"]],
        pitch_deg=fk["pitch_deg"],
    )


def run_closed_loop(
    instruction: str,
    frame_provider,
    arm_url: str = "http://127.0.0.1:8765",
    vlm_url: str = "http://127.0.0.1:8080/v1/chat/completions",
    dry_run: bool = True,
    max_retries: int = 2,
    H: np.ndarray | None = None,
    regrasp: bool = False,
) -> dict:
    """Plan, execute, and verify pick/place steps with bounded retry and Home fallback.

    `regrasp=True` re-observes each pick target while the gripper hovers above it
    and grasps along the object's narrow axis (edge grasp) instead of its center.
    """
    img_before = frame_provider()
    if H is None:
        H, h_src = load_homography(img_before.shape[1], img_before.shape[0])
    else:
        h_src = "provided"

    vlm_res = plan_from_image(img_before, instruction, vlm_url=vlm_url)
    compiled = compile_plan(vlm_res["plan"], img_before.shape, H)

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

    arm = ArmPrimitives(url=arm_url, dry_run=dry_run)
    cfg = load_config()
    limits = load_limits(cfg)
    signs = load_signs(cfg)
    dims = load_dims(cfg)
    cam = {"frame_provider": frame_provider, "vlm_url": vlm_url, "H": H} if regrasp else None
    verifications: list[dict] = []
    aborted = False
    abort_reason = ""

    for idx, step in enumerate(compiled["steps"]):
        cur_step = dict(step)
        if cur_step["tool"] not in ("pick", "place"):
            start = len(arm.history)
            _run_single_step(arm, cur_step, cam=cam)
            monitor_step(arm, cur_step, arm.history[start:])
            continue

        step_done = False
        for attempt in range(max_retries + 1):
            start = len(arm.history)
            _run_single_step(arm, cur_step, cam=cam)
            monitor_step(arm, cur_step, arm.history[start:])
            img_after = frame_provider()
            ver = verify_step(img_after, cur_step, instruction, vlm_url=vlm_url)
            ver["step_index"] = idx
            ver["attempt"] = attempt
            verifications.append(ver)

            if ver["status"] == "done":
                step_done = True
                break
            if ver["status"] == "abort" or attempt >= max_retries:
                aborted = True
                abort_reason = ver["reason"] or f"{cur_step['tool']} failed verification"
                break

            # Retry with adjusted point if provided and IK-valid
            if ver["adjusted_point"] is not None:
                u, v = _norm_to_px(ver["adjusted_point"], img_after.shape[1], img_after.shape[0])
                x_mm, y_mm = pixel_to_table_mm(H, u, v)
                z_check = float(dims.get("grasp_z_mm", 2.0)) if cur_step["tool"] == "pick" else float(dims.get("drop_z_mm", 8.0))
                pitch_deg = float(dims.get("grasp_pitch_deg", -102.0))
                try:
                    inverse_kinematics(x_mm, y_mm, z_check, pitch_deg=pitch_deg, limits=limits, signs=signs, dims=dims)
                    cur_step["px"] = [round(u, 1), round(v, 1)]
                    cur_step["xy_mm"] = [x_mm, y_mm]
                except IKError as exc:
                    aborted = True
                    abort_reason = f"adjusted retry target invalid: {exc}"
                    break

        if aborted or not step_done:
            arm.home()
            break

    run_dir = save_run_log(instruction, img_before, vlm_res, compiled, arm.history, h_src)
    plan_json_path = run_dir / "plan.json"
    record = json.loads(plan_json_path.read_text())
    record["verifications"] = verifications
    record["aborted"] = aborted
    record["abort_reason"] = abort_reason
    plan_json_path.write_text(json.dumps(record, indent=2) + "\n")

    return {
        "ok": not aborted,
        "aborted": aborted,
        "abort_reason": abort_reason,
        "compiled": compiled,
        "verifications": verifications,
        "history": arm.history,
        "run_dir": str(run_dir),
    }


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
    parser.add_argument("--vlm-url", default="http://127.0.0.1:8080/v1/chat/completions")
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
    compiled = compile_plan(vlm_res["plan"], img.shape, H)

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
