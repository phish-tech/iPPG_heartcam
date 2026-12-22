"""Dark-theme HUD overlay rendered on the camera view.

Layout::

    +--------------------------------+
    | camera (mirrored) | side panel |
    |  face box + ROI   | HR, SNR,   |
    |                   | LF/HF,     |
    |                   | stress     |
    +--------------------------------+
    | rPPG waveform (last ~15 s)     |
    +--------------------------------+
    | status bar: fps / face% / keys |
    +--------------------------------+

Only OpenCV drawing primitives are used; colours are BGR. All text is
ASCII so Hershey fonts render correctly on every platform.
"""

from __future__ import annotations

import cv2
import numpy as np

from ippg_heartcam.session.monitor import LiveMetrics

BG = (18, 18, 24)
FG = (235, 235, 235)
DIM = (120, 120, 130)
GREEN = (90, 220, 90)
AMBER = (60, 180, 240)
RED = (70, 70, 235)
ACCENT = (220, 160, 90)

STRESS_COLORS = {
    "normal": GREEN,
    "mild": AMBER,
    "moderate": (60, 120, 230),
    "high": RED,
}

SIDEBAR_W = 260
WAVE_H = 110
STATUS_H = 26
PAD = 12


def _quality_color(metrics: LiveMetrics) -> tuple[int, int, int]:
    if metrics.hr_bpm is None:
        return DIM
    return GREEN if metrics.snr_db > 6.0 else (AMBER if metrics.snr_db > 3.0 else RED)


def _put(img, text, org, scale, color, thickness=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _waveform(img, rppg: np.ndarray, x: int, y: int, w: int, h: int, color) -> None:
    cv2.rectangle(img, (x, y), (x + w, y + h), (30, 30, 38), -1)
    if rppg is None or len(rppg) < 2:
        _put(img, "acquiring signal...", (x + 10, y + h // 2), 0.45, DIM)
        return
    span = float(np.max(rppg) - np.min(rppg))
    if span < 1e-12:
        span = 1.0
    n = len(rppg)
    pts = np.empty((n, 2), dtype=np.int32)
    pts[:, 0] = np.linspace(x + 4, x + w - 4, n)
    norm = (rppg - np.mean(rppg)) / span  # centre vertically
    pts[:, 1] = (y + h / 2 - norm * (h / 2 - 6)).astype(np.int32)
    cv2.polylines(img, [pts], False, color, 1, cv2.LINE_AA)
    cv2.line(img, (x, y + h // 2), (x + w, y + h // 2), (50, 50, 60), 1)


def _sidebar(img, metrics: LiveMetrics, x: int, y: int, w: int, h: int) -> None:
    cv2.rectangle(img, (x, y), (x + w, y + h), BG, -1)
    cv2.line(img, (x, y), (x, y + h), (50, 50, 62), 1)

    hr_color = _quality_color(metrics)
    hr_text = f"{metrics.hr_bpm:5.1f}" if metrics.hr_bpm is not None else " -- "
    _put(img, "HEART RATE", (x + 14, y + 30), 0.42, DIM)
    _put(img, f"{hr_text} BPM", (x + 14, y + 66), 1.15, hr_color, 2)

    rows = [
        ("SNR", f"{metrics.snr_db:5.1f} dB" if metrics.hr_bpm is not None else "  --  "),
        ("LF/HF", f"{metrics.lf_hf:5.2f}" if metrics.lf_hf is not None else "  --  "),
        ("RMSSD", f"{metrics.rmssd_ms:4.0f} ms" if metrics.rmssd_ms is not None else "  --  "),
    ]
    ry = y + 104
    for name, value in rows:
        _put(img, name, (x + 14, ry), 0.42, DIM)
        _put(img, value, (x + w - 14 - 78, ry), 0.42, FG)
        ry += 24

    # Stress gauge
    gy = y + h - 118
    _put(img, "STRESS", (x + 14, gy), 0.42, DIM)
    level_color = STRESS_COLORS.get(metrics.stress_level, GREEN)
    _put(img, metrics.stress_level.upper(), (x + 14, gy + 26), 0.55, level_color, 1)
    bar_x, bar_w = x + 14, w - 28
    bar_y = gy + 42
    cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + 8), (40, 40, 50), -1)
    fill = int(bar_w * min(metrics.stress_score, 1.0))
    if fill > 0:
        cv2.rectangle(img, (bar_x, bar_y), (bar_x + fill, bar_y + 8), level_color, -1)

    # Session stats
    sy = y + h - 52
    _put(img, f"elapsed {metrics.elapsed_sec:5.0f}s", (x + 14, sy), 0.42, DIM)
    _put(img, f"samples {metrics.samples}", (x + 14, sy + 18), 0.42, DIM)


def draw_hud(
    frame_bgr: np.ndarray,
    metrics: LiveMetrics,
    rppg: np.ndarray | None,
    face_rect: tuple[int, int, int, int] | None = None,
    roi_rect: tuple[int, int, int, int] | None = None,
    status_text: str = "",
) -> np.ndarray:
    """Render the full HUD; returns a new image (input untouched)."""
    view = cv2.flip(frame_bgr, 1)
    fh, fw = view.shape[:2]

    canvas_w = fw + SIDEBAR_W
    canvas_h = fh + WAVE_H + STATUS_H
    canvas = np.empty((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[:] = BG
    canvas[0:fh, 0:fw] = view

    # Face + ROI boxes (mirror-corrected x coordinate).
    if face_rect is not None:
        x, y, w, h = face_rect
        mx = fw - (x + w)
        cv2.rectangle(canvas, (mx, y), (mx + w, y + h), (70, 190, 90), 1)
        if roi_rect is not None:
            rx, ry, rw, rh = roi_rect
            mrx = fw - (rx + rw)
            cv2.rectangle(canvas, (mrx, ry), (mrx + rw, ry + rh), ACCENT, 1)

    _sidebar(canvas, metrics, fw, 0, SIDEBAR_W, fh)
    _waveform(canvas, rppg, PAD, fh + 2, canvas_w - 2 * PAD, WAVE_H - 8, _quality_color(metrics))
    _put(
        canvas,
        "rPPG waveform",
        (PAD + 4, fh + 2 + 16),
        0.38,
        DIM,
    )
    if status_text:
        _put(canvas, status_text, (PAD, canvas_h - 8), 0.42, DIM)
    _put(canvas, "q: quit", (canvas_w - 70, canvas_h - 8), 0.42, DIM)
    return canvas
