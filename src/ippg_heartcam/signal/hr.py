"""Heart-rate estimation from an rPPG waveform via FFT peak picking.

Includes harmonic rejection: if a strong peak exists at half the
candidate frequency, the candidate is likely the second harmonic and
the sub-harmonic is used as the true fundamental.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ippg_heartcam.signal.filters import bandpass

HR_FREQ_LOW = 0.7  # Hz  (~42 BPM)
HR_FREQ_HIGH = 4.0  # Hz  (~240 BPM)
HARMONIC_TOLERANCE_HZ = 0.05
HARMONIC_RATIO = 0.5
PAD_FACTOR = 10


@dataclass(frozen=True)
class HeartRateResult:
    """Heart-rate estimate plus spectrum-quality diagnostics."""

    hr_bpm: float | None
    snr_db: float
    freqs: np.ndarray | None = None
    magnitude: np.ndarray | None = None

    @property
    def valid(self) -> bool:
        return self.hr_bpm is not None


def estimate_hr(
    rppg: np.ndarray,
    fs: float = 30.0,
    low: float = HR_FREQ_LOW,
    high: float = HR_FREQ_HIGH,
) -> HeartRateResult:
    """Estimate heart rate (BPM) from an rPPg segment.

    The segment is band-passed, zero-meaned, and FFT-analysed with
    zero padding for sub-bin resolution. Returns the dominant
    fundamental frequency in the HR band together with a peak-to-mean
    SNR figure (dB).
    """
    rppg = np.asarray(rppg, dtype=np.float64)
    if len(rppg) < fs * 8:
        return HeartRateResult(None, 0.0)

    filtered = bandpass(rppg, low, high, fs=fs)
    n = len(filtered)
    n_padded = n * PAD_FACTOR
    spectrum = np.abs(np.fft.rfft(filtered - np.mean(filtered), n=n_padded))
    freqs = np.fft.rfftfreq(n_padded, d=1.0 / fs)

    mask = (freqs >= low) & (freqs <= high)
    if not np.any(mask):
        return HeartRateResult(None, 0.0)

    fft_hr = spectrum[mask]
    freqs_hr = freqs[mask]

    peak_idx = int(np.argmax(fft_hr))
    f1 = freqs_hr[peak_idx]

    # Harmonic rejection: a strong half-frequency peak means the
    # dominant peak is the 2nd harmonic of the true fundamental.
    if f1 > 0.9:
        half_mask = (freqs_hr >= f1 / 2 - HARMONIC_TOLERANCE_HZ) & (
            freqs_hr <= f1 / 2 + HARMONIC_TOLERANCE_HZ
        )
        if np.any(half_mask):
            half_peak = np.max(fft_hr[half_mask])
            if half_peak > HARMONIC_RATIO * fft_hr[peak_idx]:
                f1 = freqs_hr[half_mask][int(np.argmax(fft_hr[half_mask]))]

    signal_power = fft_hr[peak_idx]
    noise_power = np.mean(fft_hr)
    snr_db = 10.0 * np.log10(signal_power / max(noise_power, 1e-12) + 1e-12)

    return HeartRateResult(float(f1 * 60.0), float(snr_db), freqs, spectrum)
