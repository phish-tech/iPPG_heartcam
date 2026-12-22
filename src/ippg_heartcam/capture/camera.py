"""Camera sources: live webcam or offline video file, behind one API.

On Windows the DirectShow backend is preferred (cv2.CAP_DSHOW): it
delivers far more stable frame rates than the default MSMF backend
(~30 vs ~17 fps in practice). A list of indices is probed until one
opens successfully.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ippg_heartcam.config import CameraConfig


class CameraOpenError(RuntimeError):
    """Raised when no camera backend could be opened."""


@dataclass(frozen=True)
class Frame:
    """One acquired frame with wall-clock capture metadata."""

    image: np.ndarray
    timestamp: float
    index: int


class CameraSource:
    """Context-manageable frame source (webcam or video file).

    Webcam mode drops to fallback indices when the configured one is
    unavailable. Video-file mode replays frames at capture speed by
    default, or as fast as possible with ``realtime=False`` (offline
    analysis); timestamps are then synthesised from the nominal frame
    rate.
    """

    def __init__(
        self,
        config: CameraConfig | None = None,
        video_path: str | Path | None = None,
        realtime: bool = True,
    ) -> None:
        self.config = config or CameraConfig()
        self.video_path = Path(video_path) if video_path else None
        self.realtime = realtime
        self._cap: cv2.VideoCapture | None = None
        self._frame_index = 0
        self._last_read_time: float | None = None
        self._video_fps: float | None = None
        self._synthetic_t0: float | None = None
        self.actual_index: int | None = None

    # -- lifecycle ---------------------------------------------------------

    def open(self) -> None:
        if self._cap is not None:
            return
        if self.video_path is not None:
            if not self.video_path.exists():
                raise CameraOpenError(f"Video file not found: {self.video_path}")
            cap = cv2.VideoCapture(str(self.video_path))
            if not cap.isOpened():
                raise CameraOpenError(f"Cannot open video: {self.video_path}")
            fps = cap.get(cv2.CAP_PROP_FPS)
            self._video_fps = fps if fps and fps > 1 else 30.0
            self._cap = cap
            return

        candidates = list(dict.fromkeys([self.config.index, *self.config.fallback_indices]))
        for index in candidates:
            cap = self._open_index(index)
            if cap is not None:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.frame_width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.frame_height)
                cap.set(cv2.CAP_PROP_FPS, self.config.target_fps)
                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except cv2.error:
                    pass
                self._cap = cap
                self.actual_index = index
                return
        raise CameraOpenError(f"Cannot open camera; tried indices {candidates}")

    def _open_index(self, index: int) -> cv2.VideoCapture | None:
        backends = [cv2.CAP_DSHOW] if os.name == "nt" else []
        backends.append(cv2.CAP_ANY)
        for backend in backends:
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                return cap
            cap.release()
        return None

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> CameraSource:
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- frame access ------------------------------------------------------

    @property
    def is_video(self) -> bool:
        return self.video_path is not None

    @property
    def video_fps(self) -> float | None:
        return self._video_fps

    def read(self) -> Frame | None:
        """Read the next frame, or ``None`` at end-of-stream."""
        if self._cap is None:
            raise RuntimeError("CameraSource is not open; call open() or use a with-block")
        ok, image = self._cap.read()
        if not ok or image is None:
            return None

        if self.is_video:
            if not self.realtime:
                if self._synthetic_t0 is None:
                    self._synthetic_t0 = 0.0
                timestamp = self._synthetic_t0 + self._frame_index / float(self._video_fps or 30.0)
            else:
                now = time.time()
                if self._last_read_time is not None:
                    target_gap = 1.0 / float(self._video_fps or 30.0)
                    delay = self._last_read_time + target_gap - now
                    if delay > 0:
                        time.sleep(delay)
                timestamp = time.time()
                self._last_read_time = timestamp
        else:
            timestamp = time.time()

        frame = Frame(image=image, timestamp=timestamp, index=self._frame_index)
        self._frame_index += 1
        return frame
