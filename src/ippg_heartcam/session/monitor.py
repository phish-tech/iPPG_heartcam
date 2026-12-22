"""Live physiological monitor.

``LiveMonitor`` owns the data path of a measurement session:

    frames -> face tracking -> forehead ROI RGB -> ring buffers
           -> background thread: POS -> HR (FFT) / LF-HF / RMSSD

The camera loop calls :meth:`process_frame` (fast, thread-safe); a
background thread periodically converts the buffer into smoothed
metrics, snapshot-able at any time via :meth:`snapshot`.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ippg_heartcam.capture.face import FaceRect, FaceTracker
from ippg_heartcam.capture.roi import ForeheadSampler
from ippg_heartcam.config import HeartCamConfig
from ippg_heartcam.signal.hr import estimate_hr
from ippg_heartcam.signal.hrv import compute_rmssd, lf_hf_ratio
from ippg_heartcam.signal.pos import pos
from ippg_heartcam.stress.detector import StressDetector


@dataclass
class LiveMetrics:
    """Point-in-time snapshot of the monitor state."""

    elapsed_sec: float = 0.0
    hr_bpm: float | None = None
    snr_db: float = 0.0
    lf_hf: float | None = None
    rmssd_ms: float | None = None
    stress_level: str = "normal"
    stress_score: float = 0.0
    face_rate: float = 0.0
    sample_rate: float = 0.0
    luminance: float | None = None
    samples: int = 0


@dataclass
class _MonitorState:
    rgb: deque = field(default_factory=lambda: deque(maxlen=30 * 600))
    timestamps: deque = field(default_factory=lambda: deque(maxlen=30 * 600))
    luminance: deque = field(default_factory=lambda: deque(maxlen=30 * 600))
    hr_history: list = field(default_factory=list)
    lf_hf_history: list = field(default_factory=list)
    metrics_history: list = field(default_factory=list)


class LiveMonitor:
    """Thread-safe live rPPG monitor."""

    def __init__(self, config: HeartCamConfig | None = None) -> None:
        self.config = config or HeartCamConfig()
        self._tracker = FaceTracker()
        self._sampler = ForeheadSampler(self.config.quality)
        self._stress = StressDetector(self.config.stress)
        self._state = _MonitorState()
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._t0: float | None = None
        self._face_detected = 0
        self._total_frames = 0
        self._last_face_rect: FaceRect | None = None
        self._last_luminance: float | None = None

        # Snapshot-able outputs (written by the analysis thread only).
        self._hr: float | None = None
        self._snr: float = 0.0
        self._lf_hf: float | None = None
        self._rmssd: float | None = None

    # -- lifecycle ---------------------------------------------------------

    def start(self, baseline_sec: float = 0.0) -> None:
        self._t0 = time.time()
        self._running = True
        self._thread = threading.Thread(target=self._processing_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    @property
    def stress_detector(self) -> StressDetector:
        return self._stress

    @property
    def last_face_rect(self) -> FaceRect | None:
        return self._last_face_rect

    # -- data path (camera thread) ----------------------------------------

    def process_frame(self, frame_bgr: np.ndarray) -> FaceRect | None:
        """Feed one BGR frame; returns the detected face rect."""
        self._total_frames += 1
        rect = self._tracker.update(frame_bgr)
        if rect is not None:
            self._face_detected += 1
            self._last_face_rect = rect
            sample = self._sampler.sample(frame_bgr, rect)
            self._last_luminance = sample.luminance
            if sample.valid:
                with self._lock:
                    self._state.rgb.append([sample.r, sample.g, sample.b])
                    self._state.timestamps.append(time.time())
                    self._state.luminance.append(sample.luminance)
        return rect

    # -- quality metrics ---------------------------------------------------

    @property
    def face_rate(self) -> float:
        return self._face_detected / max(self._total_frames, 1) * 100.0

    @property
    def sample_rate(self) -> float:
        """Effective ROI sampling rate over the last ~2 s."""
        with self._lock:
            ts = list(self._state.timestamps)[-30:]
        if len(ts) < 2:
            return 0.0
        span = ts[-1] - ts[0]
        return (len(ts) - 1) / span if span > 0 else 0.0

    @property
    def n_samples(self) -> int:
        with self._lock:
            return len(self._state.rgb)

    @property
    def elapsed_sec(self) -> float:
        return time.time() - self._t0 if self._t0 else 0.0

    # -- analysis outputs --------------------------------------------------

    def get_rppg_window(self, window_sec: float | None = None) -> np.ndarray | None:
        """POS rPPG over the most recent window (or all data)."""
        fs = self.config.signal.sampling_rate
        if window_sec is None:
            window_sec = self.config.signal.hrv_window_sec
        with self._lock:
            n = len(self._state.rgb)
            win = min(n, int(window_sec * fs))
            if win < fs * 8:
                return None
            rgb = np.array(list(self._state.rgb)[-win:])
        return pos(rgb)

    def snapshot(self) -> LiveMetrics:
        """Consistent point-in-time metrics for display/recording."""
        level, score = self._stress.current_level, self._stress.current_score
        metrics = LiveMetrics(
            elapsed_sec=self.elapsed_sec,
            hr_bpm=self._hr,
            snr_db=self._snr,
            lf_hf=self._lf_hf,
            rmssd_ms=self._rmssd,
            stress_level=level,
            stress_score=score,
            face_rate=round(self.face_rate, 1),
            sample_rate=round(self.sample_rate, 1),
            luminance=self._last_luminance,
            samples=self.n_samples,
        )
        self._state.metrics_history.append(
            {"time": round(metrics.elapsed_sec, 1), **metrics.__dict__}
        )
        return metrics

    # -- background analysis -----------------------------------------------

    def _processing_loop(self) -> None:
        cfg = self.config.signal
        fs = cfg.sampling_rate
        while self._running:
            time.sleep(cfg.update_interval_sec)
            with self._lock:
                n = len(self._state.rgb)
                if n < fs * 8:
                    continue
                win = min(n, int(cfg.hrv_window_sec * fs))
                rgb = np.array(list(self._state.rgb)[-win:])

            rppg = pos(rgb)

            hr_result = estimate_hr(rppg, fs=fs, low=cfg.bandpass_low, high=cfg.bandpass_high)
            if hr_result.valid and hr_result.snr_db > cfg.snr_gate_db:
                self._push_median(self._state.hr_history, hr_result.hr_bpm, cfg.smoothing_len)
                self._hr = float(np.median(self._state.hr_history))
                self._snr = hr_result.snr_db

            ratio, _, _ = lf_hf_ratio(rppg, fs=fs)
            if ratio is not None:
                self._state.lf_hf_history.append(ratio)
                if len(self._state.lf_hf_history) > cfg.smoothing_len:
                    self._state.lf_hf_history.pop(0)
                self._lf_hf = float(np.median(self._state.lf_hf_history))

            if len(rppg) >= fs * 45:
                rmssd = compute_rmssd(rppg, fs=fs)
                if rmssd is not None:
                    self._rmssd = rmssd

            if self._hr is not None and self._lf_hf is not None:
                if self._stress.baseline is None:
                    self._stress.set_baseline(self._hr, self._lf_hf, self._rmssd)
                else:
                    self._stress.update(self._hr, self._lf_hf, self._rmssd)

    @staticmethod
    def _push_median(history: list, value: float, max_len: int) -> None:
        history.append(value)
        if len(history) > max_len:
            history.pop(0)

    # -- session data export ----------------------------------------------

    def export_buffers(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(rgb, timestamps, luminance)`` arrays (copies)."""
        with self._lock:
            rgb = np.array(list(self._state.rgb)) if self._state.rgb else np.empty((0, 3))
            ts = np.array(list(self._state.timestamps)) if self._state.timestamps else np.empty(0)
            lum = np.array(list(self._state.luminance)) if self._state.luminance else np.empty(0)
        return rgb, ts, lum

    def metrics_history(self) -> list[dict]:
        return list(self._state.metrics_history)
