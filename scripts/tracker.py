#!/usr/bin/env python3
"""Fast CPU object tracker (Phase 5) seeded from a Qwen3-VL bounding box."""

from __future__ import annotations

import argparse
import math
import time

import cv2
import numpy as np


class FastObjectTracker:
    """30+ FPS local-window normalized cross-correlation tracker (zero VRAM)."""

    def __init__(self, search_pad_px: int = 80, min_conf: float = 0.45):
        self.search_pad_px = int(search_pad_px)
        self.min_conf = float(min_conf)
        self.template: np.ndarray | None = None
        self.bbox: tuple[int, int, int, int] | None = None  # (x1, y1, x2, y2)

    def init(self, frame: np.ndarray, bbox_xyxy: tuple[int, int, int, int]) -> None:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]
        x1 = max(0, min(w - 2, x1))
        y1 = max(0, min(h - 2, y1))
        x2 = max(x1 + 2, min(w, x2))
        y2 = max(y1 + 2, min(h, y2))
        self.template = frame[y1:y2, x1:x2].copy()
        self.bbox = (x1, y1, x2, y2)

    def update(self, frame: np.ndarray) -> tuple[bool, tuple[int, int, int, int], float]:
        if self.template is None or self.bbox is None:
            raise RuntimeError("tracker must be initialized before update()")
        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = self.bbox
        tw, th = x2 - x1, y2 - y1

        sx1 = max(0, x1 - self.search_pad_px)
        sy1 = max(0, y1 - self.search_pad_px)
        sx2 = min(fw, x2 + self.search_pad_px)
        sy2 = min(fh, y2 + self.search_pad_px)

        roi = frame[sy1:sy2, sx1:sx2]
        if roi.shape[0] < th or roi.shape[1] < tw:
            return False, self.bbox, 0.0

        res = cv2.matchTemplate(roi, self.template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        conf = float(max_val)
        if conf < self.min_conf:
            return False, self.bbox, conf

        nx1 = sx1 + int(max_loc[0])
        ny1 = sy1 + int(max_loc[1])
        self.bbox = (nx1, ny1, nx1 + tw, ny1 + th)
        return True, self.bbox, conf

    def center_px(self) -> tuple[float, float]:
        if self.bbox is None:
            raise RuntimeError("tracker not initialized")
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def run_selftest() -> int:
    """Track a moving object across 60 synthetic 1280x720 frames and verify accuracy & FPS."""
    frames = []
    gt_centers = []
    w_box, h_box = 90, 90

    for i in range(60):
        cx = int(round(260 + i * 11.5))
        cy = int(round(360 + 110 * math.sin(i * 0.12)))
        img = np.full((720, 1280, 3), (225, 225, 222), dtype=np.uint8)
        cv2.rectangle(img, (40, 40), (1240, 680), (185, 185, 180), 3)
        cv2.rectangle(img, (cx - w_box // 2, cy - h_box // 2), (cx + w_box // 2, cy + h_box // 2), (40, 40, 220), -1)
        cv2.rectangle(img, (cx - w_box // 2, cy - h_box // 2), (cx + w_box // 2, cy + h_box // 2), (30, 30, 30), 2)
        frames.append(img)
        gt_centers.append((cx, cy))

    tracker = FastObjectTracker(search_pad_px=60)
    cx0, cy0 = gt_centers[0]
    tracker.init(frames[0], (cx0 - w_box // 2, cy0 - h_box // 2, cx0 + w_box // 2, cy0 + h_box // 2))

    errors = []
    t0 = time.monotonic()
    for i in range(1, len(frames)):
        ok, _, conf = tracker.update(frames[i])
        assert ok, f"tracker lost target at frame {i} (conf={conf:.2f})"
        px, py = tracker.center_px()
        gx, gy = gt_centers[i]
        errors.append(math.hypot(px - gx, py - gy))
    elapsed = time.monotonic() - t0

    fps = (len(frames) - 1) / max(1e-6, elapsed)
    mean_err = sum(errors) / len(errors)
    max_err = max(errors)
    print(f"Tracked 59 frames in {elapsed:.3f}s ({fps:.1f} FPS) | mean_err={mean_err:.2f} px | max_err={max_err:.2f} px")
    assert mean_err < 8.0, f"mean error {mean_err:.2f} >= 8.0 px"
    assert max_err < 15.0, f"max error {max_err:.2f} >= 15.0 px"
    assert fps >= 30.0, f"FPS {fps:.1f} < 30.0"
    print("TRACKER SELFTEST PASSED")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Fast CPU object tracker for SO-101.")
    parser.add_argument("--selftest", action="store_true", help="Run 60-frame tracking selftest")
    args = parser.parse_args()
    if args.selftest:
        return run_selftest()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
