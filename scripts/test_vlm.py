#!/usr/bin/env python3
"""Smoke test for the local Qwen3-VL-8B llama-server endpoint (2D grounding + JSON)."""

import argparse
import base64
import json
import math
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import requests

ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = ROOT / ".vlm_logs"

SYNTHETIC_OBJECTS = [
    {"name": "red square block", "center": (320, 260), "kind": "rect", "color": (40, 40, 220), "size": (90, 90)},
    {"name": "blue round cup", "center": (660, 440), "kind": "circle", "color": (220, 100, 30), "radius": 55},
    {"name": "green rectangle marker", "center": (980, 230), "kind": "rect", "color": (50, 185, 60), "size": (130, 70)},
]

DEFAULT_PROMPT = (
    "You are a robot vision grounding assistant looking down at a tabletop.\n"
    "Locate every object on the table and return ONLY a valid JSON object (no prose) "
    "matching this exact schema:\n"
    '{"objects": [{"label": "<short object name>", '
    '"bbox_2d": [x1, y1, x2, y2], "point": [x, y]}]}\n'
    "Use 0-1000 normalized coordinates where (0, 0) is top-left and (1000, 1000) is bottom-right. "
    '"point" must be the center grasp point of the object.'
)


def make_synthetic_desk(path: Path) -> tuple[np.ndarray, list[dict]]:
    """Create a 1280x720 tabletop test image with 3 distinct objects at known centers."""
    img = np.full((720, 1280, 3), (225, 225, 222), dtype=np.uint8)
    # Subtle table border
    cv2.rectangle(img, (40, 40), (1240, 680), (185, 185, 180), 3)

    for obj in SYNTHETIC_OBJECTS:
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

    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)
    return img, SYNTHETIC_OBJECTS


def strip_code_fences(text: str) -> str:
    """Strip optional markdown ```json ... ``` fences from model output."""
    cleaned = text.strip()
    m = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return cleaned


def norm_to_px(x: float, y: float, width: int, height: int) -> tuple[float, float]:
    return (float(x) / 1000.0) * width, (float(y) / 1000.0) * height


def draw_overlay(img: np.ndarray, objects: list[dict], out_path: Path) -> None:
    """Draw predicted bounding boxes and center crosshairs onto a copy of img."""
    vis = img.copy()
    h, w = vis.shape[:2]
    for obj in objects:
        label = str(obj.get("label", "object"))
        bbox = obj.get("bbox_2d")
        pt = obj.get("point")

        if isinstance(bbox, list) and len(bbox) == 4:
            x1, y1 = norm_to_px(bbox[0], bbox[1], w, h)
            x2, y2 = norm_to_px(bbox[2], bbox[3], w, h)
            cv2.rectangle(vis, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), (0, 200, 255), 2)

        if isinstance(pt, list) and len(pt) == 2:
            px, py = norm_to_px(pt[0], pt[1], w, h)
            ix, iy = int(round(px)), int(round(py))
            cv2.drawMarker(vis, (ix, iy), (0, 0, 0), cv2.MARKER_CROSS, 24, 4)
            cv2.drawMarker(vis, (ix, iy), (0, 255, 255), cv2.MARKER_CROSS, 22, 2)
            cv2.putText(vis, label, (ix + 10, max(25, iy - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 3)
            cv2.putText(vis, label, (ix + 10, max(25, iy - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test local Qwen3-VL-8B llama-server grounding.")
    parser.add_argument("--url", default="http://127.0.0.1:8081/v1/chat/completions", help="OpenAI-compatible chat completions URL")
    parser.add_argument("--image", type=Path, default=None, help="Optional input image path (defaults to synthetic 1280x720 desk)")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Prompt sent to the VLM")
    parser.add_argument("--out", type=Path, default=LOGS_DIR / "test_overlay.jpg", help="Output overlay image path")
    args = parser.parse_args()

    synthetic_gt = None
    if args.image is None:
        synth_path = LOGS_DIR / "synthetic_desk.jpg"
        img, synthetic_gt = make_synthetic_desk(synth_path)
        print(f"Created synthetic test image: {synth_path} ({img.shape[1]}x{img.shape[0]})")
        for gt in synthetic_gt:
            print(f"  GT {gt['name']}: center={gt['center']} px")
    else:
        img = cv2.imread(str(args.image))
        if img is None:
            print(f"error: failed to read image: {args.image}", file=sys.stderr)
            return 1

    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        print("error: failed to JPEG-encode image", file=sys.stderr)
        return 1
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    payload = {
        "model": "qwen3-vl-8b",
        "temperature": 0.0,
        "max_tokens": 512,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": args.prompt},
                ],
            }
        ],
    }

    t0 = time.monotonic()
    resp = requests.post(args.url, json=payload, timeout=120)
    elapsed = time.monotonic() - t0
    resp.raise_for_status()
    data = resp.json()

    content = data["choices"][0]["message"]["content"]
    usage = data.get("usage") or {}
    timings = data.get("timings") or {}

    print(f"\nElapsed: {elapsed:.2f}s")
    if usage:
        print(
            f"Tokens: prompt={usage.get('prompt_tokens')}, "
            f"completion={usage.get('completion_tokens')}, "
            f"total={usage.get('total_tokens')}"
        )
    if timings:
        print(
            f"Timings: prompt_per_s={timings.get('prompt_per_second')}, "
            f"predicted_per_s={timings.get('predicted_per_second')}"
        )

    cleaned = strip_code_fences(content)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        print(f"\nerror: failed to parse JSON: {exc}\nRaw output:\n{content}", file=sys.stderr)
        return 1

    print("\nParsed JSON:")
    print(json.dumps(parsed, indent=2))

    objects = parsed.get("objects", [])
    draw_overlay(img, objects, args.out)
    print(f"\nSaved overlay: {args.out}")

    if synthetic_gt is not None and objects:
        h, w = img.shape[:2]
        print("\nPixel error vs synthetic ground truth (nearest GT match):")
        for obj in objects:
            pt = obj.get("point")
            if not (isinstance(pt, list) and len(pt) == 2):
                continue
            px, py = norm_to_px(pt[0], pt[1], w, h)
            best_gt = min(synthetic_gt, key=lambda g: math.hypot(px - g["center"][0], py - g["center"][1]))
            err = math.hypot(px - best_gt["center"][0], py - best_gt["center"][1])
            print(
                f"  '{obj.get('label')}' -> ({px:.1f}, {py:.1f}) px | "
                f"nearest GT '{best_gt['name']}' {best_gt['center']} | err = {err:.1f} px"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
