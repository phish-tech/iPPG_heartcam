"""HRV features: LF/HF ratio (envelope-spectrum method) and RMSSD.

The envelope-spectrum approach estimates the modulation of beat-to-beat
intervals without explicit peak picking: the rPPG envelope carries the
IBI modulation, so its low-band power spectrum yields LF/HF directly.
Validated on the SCAMPS synthetic dataset in the original research code.

RMSSD is computed from detected peaks with FFT-HR anchoring and
physiological gates to reject motion artefacts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import butter, filtfilt, hilbert, welch

from ippg_heartcam.signal.filters import bandpass
from ippg_heartcam.signal.hr import estimate_hr
from ippg_heartcam.signal.peaks import PeakDetector

LF_BAND = (0.04, 0.15)
HF_BAND = (0.15, 0.4)
MIN_LFHF_SEC = 30.0
MIN_SEGMENT_SEC = 8.0
RMSSD_MIN_IBI_SEC = 0.3
RMSSD_MAX_IBI_SEC = 2.0
RMSSD_MAX_STEP_MS = 150.0
RMSSD_PHYS_MAX_MS = 200.0
RMSSD_MIN_WINDOW_SEC = 45.0


@dataclass(frozen=True)
class HRVFeatures:
    """HRV summary for one rPPG segment."""

    lf_hf_ratio: float | None
    lf_power: float | None
    hf_power: float | None
    rmssd_ms: float | None


def lf_hf_ratio(
    rppg: np.ndarray, fs: float = 30.0
) -> tuple[float | None, float | None, float | None]:
    """Estimate ``(lf_hf, lf_power, hf_power)`` via the envelope spectrum.

    The rPPG is band-passed around the heart band, its analytic
    envelope extracted, slow envelope fluctuations isolated below
    0.5 Hz, and Welch power integrated over LF and HF bands.
    Segments under 30 s return ``None`` (LF resolution needs long
    windows; ~60 s is recommended for quantitative use).
    """
    rppg = np.asarray(rppg, dtype=np.float64)
    if len(rppg) < fs * MIN_LFHF_SEC:
        return None, None, None

    filtered = bandpass(rppg, fs=fs)
    nyq = fs / 2.0

    b_env, a_env = butter(4, [0.5 / nyq, 5.0 / nyq], btype="band")
    envelope = np.abs(hilbert(filtfilt(b_env, a_env, filtered)))

    b_slow, a_slow = butter(4, [0.01 / nyq, 0.5 / nyq], btype="band")
    env_slow = filtfilt(b_slow, a_slow, envelope - np.mean(envelope))

    # LF (0.04-0.15 Hz) resolution needs >=60 s windows; the 15 s
    # variant underestimates LF/HF by ~30-40%.
    nperseg = min(len(env_slow), int(fs * 60))
    if nperseg < 16:
        return None, None, None

    freqs, psd = welch(env_slow, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, nfft=nperseg * 4)
    lf_mask = (freqs >= LF_BAND[0]) & (freqs <= LF_BAND[1])
    hf_mask = (freqs >= HF_BAND[0]) & (freqs <= HF_BAND[1])

    lf_power = trapezoid(psd[lf_mask], freqs[lf_mask]) if np.any(lf_mask) else 0.0
    hf_power = trapezoid(psd[hf_mask], freqs[hf_mask]) if np.any(hf_mask) else 0.0
    ratio = float(lf_power / max(hf_power, 1e-10))
    return ratio, float(lf_power), float(hf_power)


def compute_rmssd(rppg: np.ndarray, fs: float = 30.0) -> float | None:
    """RMSSD (ms) from peak-based IBIs with artefact rejection.

    Pipeline: band-pass -> peak detection -> sub-sample peak positions
    -> IBI gating (0.3-2.0 s) -> FFT-HR anchored rejection (IBIs more
    than 35 % off the expected period dropped) -> successive-difference
    gating (<=150 ms). Returns ``None`` when too few beats survive.
    """
    rppg = np.asarray(rppg, dtype=np.float64)
    if len(rppg) < fs * RMSSD_MIN_WINDOW_SEC:
        return None

    filtered = bandpass(rppg, fs=fs)
    detector = PeakDetector(fs=fs)
    peaks, peaks_interp = detector.detect(filtered)
    peaks_idx = peaks_interp if len(peaks_interp) > 0 else peaks
    if len(peaks_idx) < 5:
        return None

    ibi = np.diff(peaks_idx / float(fs))
    ibi = ibi[(ibi >= RMSSD_MIN_IBI_SEC) & (ibi <= RMSSD_MAX_IBI_SEC)]

    hr = estimate_hr(rppg, fs=fs)
    if hr.valid:
        expected = 60.0 / (hr.hr_bpm or 60.0)
        ibi = ibi[np.abs(ibi - expected) / expected < 0.35]
    if len(ibi) < 3:
        return None

    diffs = np.diff(ibi)
    good = np.abs(diffs) <= RMSSD_MAX_STEP_MS / 1000.0
    if good.sum() < 2:
        return None
    rmssd = float(np.sqrt(np.mean(diffs[good] ** 2)) * 1000.0)
    if 0.0 < rmssd <= RMSSD_PHYS_MAX_MS:
        return rmssd
    return None


def extract_hrv(rppg: np.ndarray, fs: float = 30.0) -> HRVFeatures:
    """Convenience wrapper returning all HRV features for a segment."""
    ratio, lf, hf = lf_hf_ratio(rppg, fs=fs)
    return HRVFeatures(
        lf_hf_ratio=ratio, lf_power=lf, hf_power=hf, rmssd_ms=compute_rmssd(rppg, fs=fs)
    )
