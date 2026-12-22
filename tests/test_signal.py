"""Synthetic-signal tests: POS extraction and HR estimation.

A synthetic "recording" is generated at a known heart rate; the
pipeline (POS -> band-pass -> FFT peak with harmonic rejection) must
recover the rate within a tight tolerance.
"""

from __future__ import annotations

import numpy as np
import pytest

import ippg_heartcam
from ippg_heartcam.signal.filters import bandpass
from ippg_heartcam.signal.hr import estimate_hr
from ippg_heartcam.signal.pos import pos, pos_sliding

FS = 30.0


def synthetic_rgb(hr_bpm: float, duration_sec: float = 60.0, seed: int = 0) -> np.ndarray:
    """Simulate forehead RGB traces with physiologically-shaped pulses.

    Green channel pulsatility is strongest, red moderate, blue weak and
    phase-inverted - matching real skin optics. Adds respiration drift
    and measurement noise.
    """
    rng = np.random.default_rng(seed)
    n = int(duration_sec * FS)
    t = np.arange(n) / FS
    f = hr_bpm / 60.0
    pulse = np.sin(2 * np.pi * f * t) + 0.25 * np.sin(2 * np.pi * 2 * f * t + 0.7)
    resp = 0.6 * np.sin(2 * np.pi * 0.25 * t)
    base = np.array([180.0, 150.0, 130.0])
    amps = np.array([0.6, 1.0, -0.4])
    noise = 0.3 * rng.standard_normal((n, 3))
    drift = 3.0 * np.sin(2 * np.pi * 0.05 * t)[:, None] * np.ones((1, 3))
    return base[None, :] + (pulse + resp)[:, None] * amps[None, :] + noise + drift


@pytest.mark.parametrize("hr", [50.0, 60.0, 72.0, 90.0, 120.0])
def test_hr_estimation_accuracy(hr: float) -> None:
    rgb = synthetic_rgb(hr, seed=42)
    rppg = pos(rgb)
    result = estimate_hr(rppg, fs=FS)
    assert result.valid
    assert result.snr_db > 3.0
    assert abs(result.hr_bpm - hr) < 2.0, f"expected ~{hr} BPM, got {result.hr_bpm:.1f}"


def test_sliding_pos_recovers_hr() -> None:
    rgb = synthetic_rgb(75.0, duration_sec=40.0, seed=1)
    rppg = pos_sliding(rgb, fs=FS)
    result = estimate_hr(rppg, fs=FS)
    assert result.valid
    assert abs(result.hr_bpm - 75.0) < 2.0


def test_pos_output_length_and_finiteness() -> None:
    rgb = synthetic_rgb(70.0, duration_sec=20.0, seed=2)
    rppg = pos(rgb)
    assert len(rppg) == len(rgb)
    assert np.all(np.isfinite(rppg))


def test_pos_accepts_frame_stack() -> None:
    """(N,3) ROI means and (N,H,W,3) frame stacks must agree."""
    rgb = synthetic_rgb(70.0, duration_sec=20.0, seed=3)
    frames = np.repeat(np.repeat(rgb[:, None, None, :], 8, axis=1), 8, axis=2)
    np.testing.assert_allclose(pos(frames), pos(rgb), rtol=1e-10)


def test_short_segment_returns_invalid() -> None:
    rgb = synthetic_rgb(70.0, duration_sec=5.0, seed=4)  # < 8 s minimum
    result = estimate_hr(pos(rgb), fs=FS)
    assert not result.valid


def test_harmonic_rejection() -> None:
    """A signal dominated by the 2nd harmonic must not double the HR."""
    rng = np.random.default_rng(5)
    n = int(60 * FS)
    t = np.arange(n) / FS
    f = 1.2  # 72 BPM fundamental
    # Fundamental above the 0.5 detection ratio, but weaker than the
    # 2nd harmonic so the naive argmax lands on 144 BPM.
    sig = 0.6 * np.sin(2 * np.pi * f * t) + 1.0 * np.sin(2 * np.pi * 2 * f * t + 0.3)
    sig += 0.05 * rng.standard_normal(n)
    result = estimate_hr(bandpass(sig, fs=FS), fs=FS)
    assert result.valid
    assert abs(result.hr_bpm - 72.0) < 3.0


def test_public_api_exports() -> None:
    for name in ("pos", "pos_sliding", "estimate_hr", "lf_hf_ratio", "compute_rmssd"):
        assert hasattr(ippg_heartcam, name)
