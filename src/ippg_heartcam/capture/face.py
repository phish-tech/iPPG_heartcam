"""Face tracking with Haar cascades and frame-to-frame position memory.

Detection strategy per frame:
1. If a face was found recently, re-detect inside an enlarged window
   around the last position (cheap, avoids box jitter).
2. Otherwise fall back to full-frame detection with progressively
   relaxed parameters.

Only face *localisation* is performed - no identity recognition.
"""

from __future__ import annotations

import cv2
import numpy as np

FaceRect = tuple[int, int, int, int]  # x, y, w, h

MAX_TRACKED_LOST_FRAMES = 30  # ~1 s at 30 fps; covers periodic Haar misses


class FaceTracker:
    """Track the largest face across frames."""

    def __init__(self, max_lost_frames: int = MAX_TRACKED_LOST_FRAMES) -> None:
        cascade = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._cascade = cv2.CascadeClassifier(cascade)
        if self._cascade.empty():
            raise RuntimeError("Failed to load Haar cascade (broken OpenCV install?)")
        self._last_rect: FaceRect | None = None
        self._lost_frames = max_lost_frames
        self._max_lost_frames = max_lost_frames

    def reset(self) -> None:
        self._last_rect = None
        self._lost_frames = self._max_lost_frames

    def update(self, frame_bgr: np.ndarray) -> FaceRect | None:
        """Detect the face; returns the tracked rect or ``None``."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        rect = self._track_near_last(gray)
        if rect is None:
            rect = self._detect_full(gray)
        return rect

    def _track_near_last(self, gray: np.ndarray) -> FaceRect | None:
        if self._last_rect is None or self._lost_frames >= self._max_lost_frames:
            return None
        x, y, w, h = self._last_rect
        margin = int(w * 0.3)
        sx = max(0, x - margin)
        sy = max(0, y - margin)
        ex = min(gray.shape[1], x + w + margin)
        ey = min(gray.shape[0], y + h + margin)
        roi = gray[sy:ey, sx:ex]
        if roi.size == 0:
            self._lost_frames = self._max_lost_frames
            return None

        faces = self._cascade.detectMultiScale(
            roi, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40)
        )
        if len(faces) == 0:
            faces = self._cascade.detectMultiScale(
                roi, scaleFactor=1.2, minNeighbors=2, minSize=(30, 30)
            )
        if len(faces) > 0:
            fx, fy, fw, fh = faces[0]
            rect = (sx + int(fx), sy + int(fy), int(fw), int(fh))
            self._lost_frames = 0
            self._last_rect = rect
            return rect

        self._lost_frames += 1
        return None

    def _detect_full(self, gray: np.ndarray) -> FaceRect | None:
        attempts = (
            dict(scaleFactor=1.1, minNeighbors=5, minSize=(70, 70)),
            dict(scaleFactor=1.15, minNeighbors=3, minSize=(50, 50)),
            dict(scaleFactor=1.2, minNeighbors=2, minSize=(30, 30)),
        )
        faces: np.ndarray = np.array([])
        for params in attempts:
            faces = self._cascade.detectMultiScale(gray, **params)
            if len(faces) > 0:
                break
        if len(faces) == 0:
            return None

        largest = max(faces, key=lambda f: f[2] * f[3])
        rect = (int(largest[0]), int(largest[1]), int(largest[2]), int(largest[3]))
        self._last_rect = rect
        self._lost_frames = 0
        return rect
