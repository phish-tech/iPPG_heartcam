"""Tests for peak detection, RMSSD and LF/HF estimation."""

from __future__ import annotations

import numpy as np

from ippg_heartcam.signal.hrv import compute_rmssd, extract_hrv, lf_hf_ratio
from ippg_heartcam.signal.peaks import PeakDetector

FS = 30.0


def synthetic_ibi_signal(
    mean_hr: float, rmssd_ms: float, duration_sec: float, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Build a PPG-like waveform with controlled IBI variability.

    Returns ``(signal, true_rmssd_ms)``.
    """
    rng = np.random.default_rng(seed)
    t_beats = np.arange(0.0, duration_sec, 60.0 / mean_hr)
    # Successive IBI differences ~ N(0, rmssd/sqrt(2)) so that the RMS
    # of successive differences equals rmssd_ms.
    diffs = rng.normal(0.0, (rmssd_ms / 1000.0) / np.sqrt(2), size=len(t_beats) - 1)
    ibi = np.diff(t_beats)
    ibi = ibi[0] + np.cumsum(diffs)
    beat_times = t_beats[0] + np.concatenate([[0.0], np.cumsum(ibi)])

    n = int(duration_sec * FS)
    sig = np.zeros(n)
    width = int(0.15 * FS)
    for bt in beat_times:
        center = int(bt * FS)
        lo = max(0, center - width)
        hi = min(n, center + width)
        if hi <= lo:
            continue
        x = np.arange(hi - lo) - (center - lo)
        pulse = np.exp(-((x / (width / 2.0)) ** 2))
        sig[lo:hi] += pulse
    sig += 0.02 * rng.standard_normal(n)
    true_rmssd = float(np.sqrt(np.mean(np.diff(ibi) ** 2)) * 1000.0)
    return sig, true_rmssd


def test_peak_detection_beat_count() -> None:
    sig, _ = synthetic_ibi_signal(60.0, 30.0, 30.0, seed=1)
    detector = PeakDetector(fs=FS)
    peaks, peaks_interp = detector.detect(sig)
    expected = 60.0 * 30.0 / 60.0  # 30 beats in 30 s
    assert abs(len(peaks) - expected) <= 3
    assert len(peaks_interp) == len(peaks)


def test_rmssd_close_to_ground_truth() -> None:
    sig, true_rmssd = synthetic_ibi_signal(60.0, 35.0, 60.0, seed=2)
    measured = compute_rmssd(sig, fs=FS)
    assert measured is not None
    assert abs(measured - true_rmssd) < 8.0  # ms tolerance


def test_rmssd_requires_long_window() -> None:
    sig, _ = synthetic_ibi_signal(60.0, 30.0, 30.0, seed=3)  # < 45 s
    assert compute_rmssd(sig, fs=FS) is None


def test_lf_hf_ratio_reasonable_range() -> None:
    rng = np.random.default_rng(4)
    t = np.arange(int(60 * FS)) / FS
    # Strong LF-band (0.1 Hz) amplitude modulation on a 1.2 Hz pulse.
    am = 0.5 * np.sin(2 * np.pi * 0.1 * t)
    rppg = (1.0 + am) * np.sin(2 * np.pi * 1.2 * t) + 0.05 * rng.standard_normal(len(t))
    ratio, lf, hf = lf_hf_ratio(rppg, fs=FS)
    assert ratio is not None
    assert lf > hf  # LF-band modulation dominates
    assert np.isfinite(ratio) and ratio > 1.0


def test_lf_hf_short_segment_returns_none() -> None:
    rng = np.random.default_rng(5)
    rppg = np.sin(2 * np.pi * 1.2 * np.arange(int(10 * FS)) / FS) + 0.05 * rng.standard_normal(
        int(10 * FS)
    )
    assert lf_hf_ratio(rppg, fs=FS)[0] is None


def test_extract_hrv_wrapper() -> None:
    sig, true_rmssd = synthetic_ibi_signal(60.0, 30.0, 60.0, seed=6)
    features = extract_hrv(sig, fs=FS)
    assert features.rmssd_ms is not None
    assert abs(features.rmssd_ms - true_rmssd) < 10.0
