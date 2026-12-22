"""Filtering helpers shared across the signal pipeline."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt

DEFAULT_LOW = 0.7
DEFAULT_HIGH = 4.0
DEFAULT_ORDER = 4


def bandpass(
    sig: np.ndarray,
    low: float = DEFAULT_LOW,
    high: float = DEFAULT_HIGH,
    fs: float = 30.0,
    order: int = DEFAULT_ORDER,
) -> np.ndarray:
    """Zero-phase Butterworth band-pass filter.

    Returns the input unchanged when too short for ``filtfilt``.
    """
    sig = np.asarray(sig, dtype=np.float64)
    nyq = fs / 2.0
    low = max(low, 1e-6)
    high = min(high, nyq - 1e-6)
    if high <= low:
        return sig
    if len(sig) < max(order * 3, 15):
        return sig
    b, a = butter(order, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, sig)
