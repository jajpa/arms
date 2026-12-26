#!/usr/bin/env python3
"""Overhead camera capture, ArUco marker generation, and table homography calibration."""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_config import ROOT  # noqa: E402
from test_vlm import make_synthetic_desk  # noqa: E402

CAMERA_CFG_PATH = ROOT / "config" / "camera.json"
ARUCO_DICT = cv2.aruco.DICT_4X4_50
DEFAULT_WORLD_CORNERS_MM = {
    "0": [270.0, 110.0],
    "1": [270.0, -110.0],
    "2": [140.0, -110.0],
    "3": [140.0, 110.0],
}
PAPER_SIZES_MM = {
    "letter": (279.4, 215.9),  # 11 x 8.5 in landscape
    "legal": (355.6, 215.9),   # 14 x 8.5 in landscape
}


def generate_aruco_sheet(out_dir: Path, marker_px: int = 240) -> Path:
    """Generate individual aruco_0..3.png and a printable 2x2 sheet aruco_sheet.png."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    pad = 50
    cell = marker_px + 2 * pad
    sheet = np.full((cell * 2 + 60, cell * 2 + 60, 3), 255, dtype=np.uint8)
    positions = [(0, 0), (0, 1), (1, 1), (1, 0)]  # IDs 0..3: TL, TR, BR, BL

    for mid in range(4):
        marker = cv2.aruco.generateImageMarker(dictionary, mid, marker_px)
        cv2.imwrite(str(out_dir / f"aruco_{mid}.png"), marker)

        row, col = positions[mid]
        x0 = 30 + col * cell + pad
        y0 = 30 + row * cell + pad
        bgr = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
        sheet[y0 : y0 + marker_px, x0 : x0 + marker_px] = bgr
        cv2.putText(
            sheet,
            f"ID {mid} {DEFAULT_WORLD_CORNERS_MM[str(mid)]}mm",
            (x0, y0 + marker_px + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (20, 20, 20),
            2,
        )

    sheet_path = out_dir / "aruco_sheet.png"
    cv2.imwrite(str(sheet_path), sheet)
    return sheet_path


def generate_printable_mat(
    out_dir: Path,
    paper: str = "letter",
    dpi: int = 300,
    marker_mm: float = 32.0,
    bottom_edge_x_mm: float = 100.0,
    world_corners_mm: dict | None = None,
) -> tuple[Path, Path]:
    """Generate a 1:1 scale printable calibration mat (PDF + PNG) with pre-spaced ArUco markers."""
    key = paper.lower().strip()
    if key not in PAPER_SIZES_MM:
        raise ValueError(f"unsupported paper '{paper}'; choose from {sorted(PAPER_SIZES_MM)}")

    w_mm, h_mm = PAPER_SIZES_MM[key]
    px_per_mm = dpi / 25.4
    w_px = int(round(w_mm * px_per_mm))
    h_px = int(round(h_mm * px_per_mm))
    marker_px = int(round(marker_mm * px_per_mm))
    corners = world_corners_mm or DEFAULT_WORLD_CORNERS_MM

    def mm_to_px(x_mm: float, y_mm: float) -> tuple[int, int]:
        u = int(round((w_mm / 2.0 - y_mm) * px_per_mm))
        v = int(round((h_mm - (x_mm - bottom_edge_x_mm)) * px_per_mm))
        return u, v

    canvas = np.full((h_px, w_px, 3), 255, dtype=np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)

    # Light workspace rectangle connecting marker centers
    centers_px = [mm_to_px(*corners[str(mid)]) for mid in (0, 1, 2, 3)]
    for i in range(4):
        cv2.line(canvas, centers_px[i], centers_px[(i + 1) % 4], (215, 215, 215), 2)

    # Render markers and keep labels outside the ~10 mm quiet zone
    half = marker_px // 2
    margin_px = int(round(10.0 * px_per_mm))
    for mid in (0, 1, 2, 3):
        cx, cy = centers_px[mid]
        x0, y0 = cx - half, cy - half
        if x0 < margin_px or y0 < margin_px or (x0 + marker_px) > (w_px - margin_px) or (y0 + marker_px) > (h_px - margin_px):
            raise ValueError(f"marker ID {mid} does not fit inside {paper} ({w_mm}x{h_mm} mm) with 10mm margin")
        marker = cv2.aruco.generateImageMarker(dictionary, mid, marker_px)
        canvas[y0 : y0 + marker_px, x0 : x0 + marker_px] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)

        wx, wy = corners[str(mid)]
        lbl = f"ID {mid} ({int(wx)}, {int(wy):+d} mm)"
        lx = x0
        ly = (y0 - int(round(8.0 * px_per_mm))) if mid in (0, 1) else (y0 + marker_px + int(round(12.0 * px_per_mm)))
        cv2.putText(canvas, lbl, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (40, 40, 40), 2, cv2.LINE_AA)

    # 100 mm scale verification bar near top center
    bar_len_px = int(round(100.0 * px_per_mm))
    bx1 = w_px // 2 - bar_len_px // 2
    bx2 = bx1 + bar_len_px
    by = int(round(12.0 * px_per_mm))
    cv2.line(canvas, (bx1, by), (bx2, by), (30, 30, 30), 4)
    for bx in (bx1, bx2):
        cv2.line(canvas, (bx, by - 16), (bx, by + 16), (30, 30, 30), 4)
    cv2.putText(
        canvas,
        "100 mm",
        (w_px // 2 - int(round(8.0 * px_per_mm)), by + int(round(8.0 * px_per_mm))),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (30, 30, 30),
        2,
        cv2.LINE_AA,
    )

    # Base alignment centerline tick at bottom edge
    cx_mid = w_px // 2
    cv2.arrowedLine(canvas, (cx_mid, h_px - 4), (cx_mid, h_px - int(round(18.0 * px_per_mm))), (40, 40, 40), 4, tipLength=0.25)
    cv2.putText(
        canvas,
        f"{int(bottom_edge_x_mm)} mm",
        (cx_mid - int(round(8.0 * px_per_mm)), h_px - int(round(22.0 * px_per_mm))),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (40, 40, 40),
        2,
        cv2.LINE_AA,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"aruco_mat_{key}.png"
    pdf_path = out_dir / f"aruco_mat_{key}.pdf"
    cv2.imwrite(str(png_path), canvas)
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb).save(str(pdf_path), "PDF", resolution=float(dpi))
    return pdf_path, png_path


def make_synthetic_aruco_frame(
    width: int = 1280,
    height: int = 720,
    objects: list[dict] | None = None,
) -> np.ndarray:
    """Build a synthetic 1280x720 tabletop image with 4 ArUco corner markers and objects."""
    if objects is None:
        img, _ = make_synthetic_desk(ROOT / ".vlm_logs" / "synthetic_desk.jpg")
        if (img.shape[1], img.shape[0]) != (width, height):
            img = cv2.resize(img, (width, height))
    else:
        img = np.full((height, width, 3), (225, 225, 222), dtype=np.uint8)
        cv2.rectangle(img, (40, 40), (width - 40, height - 40), (185, 185, 180), 3)
        for obj in objects:
            cx, cy = obj["center"]
            if obj.get("kind", "rect") == "rect":
                w, h = obj["size"]
                cv2.rectangle(img, (cx - w // 2, cy - h // 2), (cx + w // 2, cy + h // 2), obj["color"], -1)
                cv2.rectangle(img, (cx - w // 2, cy - h // 2), (cx + w // 2, cy + h // 2), (40, 40, 40), 2)
            else:
                r = obj["radius"]
                cv2.circle(img, (cx, cy), r, obj["color"], -1)
                cv2.circle(img, (cx, cy), r, (40, 40, 40), 2)

    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    m_size = 76
    sx, sy = width / 1280.0, height / 720.0
    centers = {
        0: (int(round(100 * sx)), int(round(100 * sy))),
        1: (int(round(1180 * sx)), int(round(100 * sy))),
        2: (int(round(1180 * sx)), int(round(620 * sy))),
        3: (int(round(100 * sx)), int(round(620 * sy))),
    }
    for mid, (cx, cy) in centers.items():
        marker = cv2.aruco.generateImageMarker(dictionary, mid, m_size)
        bgr = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
        x0 = cx - m_size // 2
        y0 = cy - m_size // 2
        cv2.rectangle(img, (x0 - 6, y0 - 6), (x0 + m_size + 6, y0 + m_size + 6), (255, 255, 255), -1)
        img[y0 : y0 + m_size, x0 : x0 + m_size] = bgr
    return img


def marker_center_px(quad: np.ndarray) -> np.ndarray:
    """Image position of a square marker's center: the intersection of its diagonals.

    Perspective maps the physical center to the diagonals' intersection, not to the
    mean of the four corners, which drifts toward the nearer edge on a tilted view.
    """
    p0, p1, p2, p3 = (np.asarray(p, dtype=np.float64) for p in quad)
    d1, d2 = p2 - p0, p3 - p1
    denom = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(denom) < 1e-9:
        return np.mean(np.asarray(quad, dtype=np.float64), axis=0)
    w = p1 - p0
    t = (w[0] * d2[1] - w[1] * d2[0]) / denom
    return p0 + t * d1


def detect_aruco_homography(
    frame: np.ndarray,
    world_corners_mm: dict | None = None,
) -> dict:
    """Detect DICT_4X4_50 markers 0..3 and compute pixel->table homography."""
    corners_mm = world_corners_mm or DEFAULT_WORLD_CORNERS_MM
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(gray)

    found: dict[int, np.ndarray] = {}
    if ids is not None:
        for i, mid in enumerate(ids.flatten()):
            if int(mid) in (0, 1, 2, 3):
                found[int(mid)] = marker_center_px(corners[i][0])

    missing = [mid for mid in (0, 1, 2, 3) if mid not in found]
    if missing:
        raise ValueError(f"missing ArUco marker IDs: {missing} (detected: {sorted(found)})")

    img_pts = np.array([found[mid] for mid in (0, 1, 2, 3)], dtype=np.float32)
    world_pts = np.array([corners_mm[str(mid)] for mid in (0, 1, 2, 3)], dtype=np.float32)
    H, _ = cv2.findHomography(img_pts, world_pts)
    if H is None:
        raise ValueError("cv2.findHomography failed")

    max_err = 0.0
    for mid in (0, 1, 2, 3):
        u, v = found[mid]
        px, py = pixel_to_table_mm(H, u, v)
        wx, wy = corners_mm[str(mid)]
        max_err = max(max_err, math.hypot(px - wx, py - wy))

    h, w = frame.shape[:2]
    return {
        "homography": H.tolist(),
        "markers_px": {str(mid): [round(float(found[mid][0]), 2), round(float(found[mid][1]), 2)] for mid in (0, 1, 2, 3)},
        "world_corners_mm": {str(k): [float(v[0]), float(v[1])] for k, v in corners_mm.items()},
        "reproj_error_mm": round(max_err, 4),
        "image_size": [int(w), int(h)],
    }


def save_camera_config(data: dict, path: Path = CAMERA_CFG_PATH) -> Path:
    """Persist camera calibration JSON atomically (unique temp file, then rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(json.dumps(data, indent=2) + "\n")
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return path


def load_camera_config(path: Path = CAMERA_CFG_PATH) -> dict | None:
    """Load camera calibration JSON if present."""
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def pixel_to_table_mm(H: np.ndarray, u: float, v: float) -> tuple[float, float]:
    """Project image pixel (u, v) to table (x, y) in mm."""
    vec = np.array([float(u), float(v), 1.0], dtype=np.float64)
    out = np.asarray(H, dtype=np.float64) @ vec
    if abs(out[2]) < 1e-9:
        raise ValueError("homography division by zero")
    return round(float(out[0] / out[2]), 2), round(float(out[1] / out[2]), 2)


def table_mm_to_pixel(H: np.ndarray, x: float, y: float) -> tuple[float, float]:
    """Project table (x, y) in mm back to image pixel (u, v)."""
    H_inv = np.linalg.inv(np.asarray(H, dtype=np.float64))
    vec = np.array([float(x), float(y), 1.0], dtype=np.float64)
    out = H_inv @ vec
    if abs(out[2]) < 1e-9:
        raise ValueError("inverse homography division by zero")
    return round(float(out[0] / out[2]), 2), round(float(out[1] / out[2]), 2)


def draw_metric_grid(frame: np.ndarray, H: np.ndarray, step_mm: float = 20.0) -> np.ndarray:
    """Draw a calibrated metric workspace grid (x=140..270, y=-110..110 mm) onto a copy of frame."""
    vis = frame.copy()
    x_min, x_max = 140.0, 270.0
    y_min, y_max = -110.0, 110.0

    x = x_min
    while x <= x_max + 1e-6:
        u1, v1 = table_mm_to_pixel(H, x, y_min)
        u2, v2 = table_mm_to_pixel(H, x, y_max)
        cv2.line(vis, (int(round(u1)), int(round(v1))), (int(round(u2)), int(round(v2))), (180, 220, 120), 1)
        x += step_mm

    y = y_min
    while y <= y_max + 1e-6:
        u1, v1 = table_mm_to_pixel(H, x_min, y)
        u2, v2 = table_mm_to_pixel(H, x_max, y)
        cv2.line(vis, (int(round(u1)), int(round(v1))), (int(round(u2)), int(round(v2))), (180, 220, 120), 1)
        y += step_mm

    for label, (wx, wy) in [("Far-L", (x_max, y_max)), ("Far-R", (x_max, y_min)), ("Near-R", (x_min, y_min)), ("Near-L", (x_min, y_max))]:
        u, v = table_mm_to_pixel(H, wx, wy)
        cv2.circle(vis, (int(round(u)), int(round(v))), 5, (0, 200, 255), -1)
        cv2.putText(vis, f"{label} ({int(wx)},{int(wy)})", (int(round(u)) + 8, int(round(v)) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)
    return vis


class CameraOffline(RuntimeError):
    """No live camera frame is available (only the synthetic fallback)."""


OVERHEAD_CAMERA_LABEL = "PhoneCam"  # card_label phonecam gives v4l2loopback
GRIPPER_CAMERA_LABEL = "Gripper Camera"  # CONFIG_TUSB_PRODUCT in firmware/gripper_camera
SIDE_CAMERA_LABEL = "Lenovo FHD"


def _v4l2_name(path: str) -> str:
    try:
        return (Path("/sys/class/video4linux") / Path(path).name / "name").read_text().strip()
    except OSError:
        return ""


def _video_devices() -> list[str]:
    return sorted(glob.glob("/dev/video*"), key=lambda p: (len(p), p))


class CameraService:
    """Thread-safe overhead camera service with automatic synthetic fallback.

    The synthetic frame is for UI previews and dry-runs only: anything that moves
    the arm or persists a calibration must call grab_frame(require_live=True).
    """

    REPROBE_S = 5.0  # minimum interval between /dev/video* probes while offline
    FRESH_WAIT_S = 0.005  # a grab that took longer had to wait for a new frame
    MAX_QUEUED = 16  # more than any V4L2 queue OpenCV asks for
    FOURCC: str | None = None  # pixel format to ask the camera for

    def __init__(self, device: int | str | None = None, width: int = 1280, height: int = 720):
        env_dev = os.environ.get("CAMERA_DEVICE")
        if device is None and env_dev:
            device = int(env_dev) if env_dev.isdigit() else env_dev
        self.requested_device = device
        self.device = device
        self.width = width
        self.height = height
        self._cap = None
        self._lock = threading.Lock()
        self.mode = "synthetic"
        self._next_probe = 0.0
        self._synthetic: np.ndarray | None = None
        self._try_open()

    def _candidate_devices(self) -> list[int | str]:
        if self.requested_device is not None:
            return [self.requested_device]
        paths = [p for p in _video_devices()
                 if not any(label in _v4l2_name(p) for label in (GRIPPER_CAMERA_LABEL, SIDE_CAMERA_LABEL))]
        # The homography belongs to the overhead PhoneCam (v4l2loopback). When it
        # exists, never fall back to another webcam: its frames would be read through
        # the wrong calibration.
        overhead = [p for p in paths if OVERHEAD_CAMERA_LABEL in _v4l2_name(p)]
        return overhead or paths

    def _try_open(self) -> None:
        for dev in self._candidate_devices():
            cap = cv2.VideoCapture(dev)
            if cap is not None and cap.isOpened():
                if self.FOURCC is not None:
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.FOURCC))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
                # Keep at most one queued frame so reads reflect the current scene.
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                ok, frame = cap.read()
                if ok and frame is not None:
                    self._cap = cap
                    self.device = dev
                    self.mode = "live"
                    return
            if cap is not None:
                cap.release()
        self._cap = None
        self.mode = "synthetic"
        self._next_probe = time.monotonic() + self.REPROBE_S

    def status(self) -> dict:
        cfg = load_camera_config()
        with self._lock:
            mode, device = self.mode, self.device
        return {
            "mode": mode,
            "device": device,
            "calibrated": bool(cfg and cfg.get("homography")),
            "reproj_error_mm": cfg.get("reproj_error_mm") if cfg else None,
        }

    def grab_frame(self, require_live: bool = False) -> np.ndarray:
        """Return the current camera frame, or the synthetic fallback when offline.

        With `require_live=True`, raise CameraOffline instead of falling back.
        """
        with self._lock:
            if (self._cap is None or not self._cap.isOpened()) and time.monotonic() >= self._next_probe:
                self._try_open()
            if self._cap is not None and self._cap.isOpened():
                # The driver keeps several frames queued since the last read, which may be
                # hours old. Those return at once; the first one waited for is current.
                for _ in range(self.MAX_QUEUED):
                    asked = time.monotonic()
                    ok = self._cap.grab()
                    if not ok or time.monotonic() - asked > self.FRESH_WAIT_S:
                        break
                frame = self._cap.retrieve()[1] if ok else None
                if frame is not None:
                    self.mode = "live"
                    return frame
                self._cap.release()
                self._cap = None
                self._next_probe = 0.0
            self.mode = "synthetic"
            if require_live:
                raise CameraOffline(f"camera {self.device!r} is offline; refusing to use a synthetic frame")
            if self._synthetic is None:
                self._synthetic = make_synthetic_aruco_frame(self.width, self.height)
            return self._synthetic.copy()

    def calibrate(self, world_corners_mm: dict | None = None, persist: bool = True) -> dict:
        """Re-detect the mat markers. A saved `arm_registration` (3x3, mat mm -> the
        arm's table frame, fitted from fingertip positions seen overhead) is kept and
        composed in, so `homography` keeps mapping pixels to where the arm reaches."""
        frame = self.grab_frame(require_live=persist)
        res = detect_aruco_homography(frame, world_corners_mm=world_corners_mm)
        res["mode"] = self.mode
        reg = (load_camera_config() or {}).get("arm_registration")
        if reg is not None:
            res["mat_homography"] = res["homography"]
            res["homography"] = (np.asarray(reg, dtype=np.float64) @ np.asarray(res["homography"])).tolist()
            res["arm_registration"] = reg
        if persist:
            save_camera_config(res)
        return res

    def release(self) -> None:
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None


class ViewCamera(CameraService):
    """A camera found by its name that only gives a view, without table calibration.

    It is closed when nobody has asked for a picture for a while.
    """

    LABEL: str
    SIZE: tuple[int, int]
    IDLE_CLOSE_S = 5.0
    DARK_FRAMES = 5  # the exposure settles during the first frames after opening

    def __init__(self):
        self._idle_timer: threading.Timer | None = None
        super().__init__(width=self.SIZE[0], height=self.SIZE[1])

    def _candidate_devices(self) -> list[int | str]:
        return [p for p in _video_devices() if self.LABEL in _v4l2_name(p)]

    def _try_open(self) -> None:
        super()._try_open()
        if self._cap is not None:
            for _ in range(self.DARK_FRAMES):
                self._cap.grab()

    def grab_frame(self, require_live: bool = True) -> np.ndarray:
        try:
            return super().grab_frame(require_live=require_live)
        finally:
            with self._lock:
                if self._idle_timer is not None:
                    self._idle_timer.cancel()
                self._idle_timer = threading.Timer(self.IDLE_CLOSE_S, self.release)
                self._idle_timer.daemon = True
                self._idle_timer.start()


class GripperCamera(ViewCamera):
    """The camera on the gripper: a view of the grasp. Its board gets hot while it streams."""

    LABEL = GRIPPER_CAMERA_LABEL
    SIZE = (640, 480)

    def grab_frame(self, require_live: bool = True) -> np.ndarray:
        # The camera is mounted sideways: turn the picture so that the fingers point up.
        return cv2.rotate(super().grab_frame(require_live=require_live), cv2.ROTATE_90_COUNTERCLOCKWISE)


class SideCamera(ViewCamera):
    """The webcam beside the mat: it shows heights, which the overhead camera cannot."""

    LABEL = SIDE_CAMERA_LABEL
    SIZE = (1280, 720)
    FOURCC = "MJPG"  # uncompressed, USB limits the frame rate


# Rows of the upright gripper picture that cross both fingertips, and the columns around
# the place where they meet.
TIP_ROWS = range(368, 384, 3)
TIP_COLS = (200, 345)


def fingertip_gap_px(frame: np.ndarray) -> float | None:
    """Distance between the green fingertips in a gripper camera picture, jaws closed.

    An object between the tips keeps them apart, whatever is in the background. None when
    the tips cannot be told from what is around them.
    """
    b, g, r = (c.astype(np.float32) for c in cv2.split(cv2.GaussianBlur(frame, (5, 5), 0)))
    green = (g > 1.05 * r) & (g > b)  # ratios, because the fins are often in shadow
    gaps = []
    for y in TIP_ROWS:
        cols = np.flatnonzero(green[y, TIP_COLS[0]:TIP_COLS[1]])
        if len(cols) > 1:
            gaps.append(int(np.diff(cols).max()))
    if len(gaps) < len(TIP_ROWS) / 2:
        return None
    return float(np.median(gaps))


def run_selftest() -> int:
    """Verify ArUco generation, homography detection, round-trip accuracy, and grid rendering."""
    logs_dir = ROOT / ".vlm_logs"
    sheet_path = generate_aruco_sheet(logs_dir / "aruco")
    assert sheet_path.is_file(), "aruco_sheet.png not created"

    frame = make_synthetic_aruco_frame(1280, 720)
    cal = detect_aruco_homography(frame)
    H = np.array(cal["homography"], dtype=np.float64)
    print(f"Detected 4 ArUco markers; reproj_error_mm = {cal['reproj_error_mm']}")
    assert cal["reproj_error_mm"] <= 0.5, f"reproj_error_mm too high: {cal['reproj_error_mm']}"

    test_points_mm = [
        (205.0, 0.0),
        (250.0, 80.0),
        (250.0, -80.0),
        (160.0, 60.0),
        (160.0, -60.0),
    ]
    max_rt_err = 0.0
    for wx, wy in test_points_mm:
        u, v = table_mm_to_pixel(H, wx, wy)
        rx, ry = pixel_to_table_mm(H, u, v)
        err = math.hypot(rx - wx, ry - wy)
        max_rt_err = max(max_rt_err, err)
        assert err <= 1.0, f"round-trip error {err} > 1.0 mm at ({wx}, {wy})"

    grid_vis = draw_metric_grid(frame, H)
    grid_path = logs_dir / "camera_grid_test.jpg"
    cv2.imwrite(str(grid_path), grid_vis)
    print(f"Round-trip max error: {max_rt_err:.4f} mm | Saved grid: {grid_path}")
    print("CAMERA SELFTEST PASSED")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="SO-101 overhead camera & ArUco calibration.")
    parser.add_argument("--generate-markers", action="store_true", help="Generate printable ArUco sheet")
    parser.add_argument("--generate-mat", action="store_true", help="Generate 1:1 printable calibration mat (PDF + PNG)")
    parser.add_argument("--paper", choices=sorted(PAPER_SIZES_MM), default="letter", help="Paper size for --generate-mat (default letter)")
    parser.add_argument("--out", type=Path, default=ROOT / ".vlm_logs" / "aruco", help="Marker output directory")
    parser.add_argument("--calibrate", action="store_true", help="Detect ArUco markers and save config/camera.json")
    parser.add_argument("--device", default="0", help="Camera index or path (default 0)")
    parser.add_argument("--selftest", action="store_true", help="Run synthetic ArUco calibration selftest")
    args = parser.parse_args()

    if args.selftest:
        return run_selftest()
    if args.generate_markers:
        p = generate_aruco_sheet(args.out)
        print(f"Generated ArUco sheet: {p}")
        return 0
    if args.generate_mat:
        pdf_p, png_p = generate_printable_mat(args.out, paper=args.paper)
        print(f"Generated 1:1 {args.paper} mat:\n  PDF: {pdf_p}\n  PNG: {png_p}")
        return 0
    if args.calibrate:
        dev: int | str = int(args.device) if str(args.device).isdigit() else args.device
        svc = CameraService(device=dev)
        try:
            res = svc.calibrate(persist=True)
            print(json.dumps(res, indent=2))
        finally:
            svc.release()
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
