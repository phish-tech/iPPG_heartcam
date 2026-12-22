"""Systolic peak detection for PPG/rPPG waveforms.

Adaptive-threshold detection with minimum-distance filtering, local
maximum refinement and parabolic sub-sample interpolation.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

DEFAULT_FS = 30.0
MIN_HR = 40.0
MAX_HR = 200.0


class PeakDetector:
    """Detect per-beat peaks in a band-passed PPG/rPPG signal."""

    def __init__(self, fs: float = DEFAULT_FS, min_hr: float = MIN_HR, max_hr: float = MAX_HR):
        self.fs = fs
        self.min_hr = min_hr
        self.max_hr = max_hr
        self.min_distance = max(1, int(fs * 60.0 / max_hr))

    def detect(self, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(peaks, peaks_interpolated)`` (sample indices / floats).

        Requires at least 10 s of signal; shorter inputs yield empty arrays.
        """
        signal = np.asarray(signal, dtype=np.float64)
        if len(signal) < self.fs * 10:
            return np.array([]), np.array([])

        peaks_raw = self._adaptive_threshold_peaks(signal)
        peaks_filtered = self._filter_by_distance(peaks_raw, signal)
        peaks_refined = self._refine_peaks(signal, peaks_filtered)
        peaks_interp = self._interpolate_peak_positions(signal, peaks_refined)
        return peaks_refined, peaks_interp

    def _adaptive_threshold_peaks(self, signal: np.ndarray) -> np.ndarray:
        signal_range = np.max(signal) - np.min(signal)
        if signal_range < 1e-10:
            return np.array([])
        # Low threshold ratio (0.05) suits weak rPPG amplitudes.
        threshold = np.median(signal) + 0.05 * signal_range
        peaks, _ = find_peaks(
            signal,
            height=threshold,
            distance=self.min_distance,
            prominence=0.05 * signal_range,
        )
        return peaks

    def _filter_by_distance(self, peaks: np.ndarray, signal: np.ndarray) -> np.ndarray:
        if len(peaks) < 2:
            return peaks
        keep = [0]
        for i in range(1, len(peaks)):
            if peaks[i] - peaks[keep[-1]] < self.min_distance:
                # Too close: keep the larger amplitude.
                if signal[peaks[i]] > signal[peaks[keep[-1]]]:
                    keep[-1] = i
            else:
                keep.append(i)
        return peaks[keep]

    def _refine_peaks(self, signal: np.ndarray, peaks: np.ndarray) -> np.ndarray:
        if len(peaks) == 0:
            return peaks
        half_win = int(self.fs * 0.3)
        refined = []
        for p in peaks:
            start = max(0, p - half_win)
            end = min(len(signal), p + half_win)
            refined.append(start + int(np.argmax(signal[start:end])))
        return np.array(refined)

    def _interpolate_peak_positions(self, signal: np.ndarray, peaks: np.ndarray) -> np.ndarray:
        if len(peaks) < 2:
            return peaks.astype(float)
        interpolated = []
        for p in peaks:
            if p == 0 or p == len(signal) - 1:
                interpolated.append(float(p))
                continue
            y0, y1, y2 = signal[p - 1], signal[p], signal[p + 1]
            denom = 2.0 * (2.0 * y1 - y0 - y2)
            if abs(denom) > 1e-10:
                offset = float(np.clip((y0 - y2) / denom, -0.5, 0.5))
                interpolated.append(p + offset)
            else:
                interpolated.append(float(p))
        return np.array(interpolated)
