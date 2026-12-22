"""Plane-Orthogonal-to-Skin (POS) rPPG extraction.

Two variants are provided:

``pos``        Whole-signal POS projection (fast, good for short windows).
``pos_sliding``  Sliding-window POS following Wang et al., IEEE TBME 2017
              (Algorithm 1) with overlap-add; more robust on long records.

Input is an ``(N, 3)`` array of per-frame ROI mean RGB values, or an
``(N, H, W, 3)`` frame stack which is reduced to ROI means first.
"""

from __future__ import annotations

import numpy as np

POS_MATRIX = np.array([[0, 1, -1], [-2, 1, 1]], dtype=np.float64)


def _as_rgb_matrix(frames_rgb: np.ndarray) -> np.ndarray:
    if frames_rgb.ndim == 4:
        r = np.mean(frames_rgb[:, :, :, 0], axis=(1, 2))
        g = np.mean(frames_rgb[:, :, :, 1], axis=(1, 2))
        b = np.mean(frames_rgb[:, :, :, 2], axis=(1, 2))
        return np.column_stack([r, g, b])
    if frames_rgb.ndim == 2 and frames_rgb.shape[1] == 3:
        return np.asarray(frames_rgb, dtype=np.float64)
    raise ValueError(f"Unexpected shape {frames_rgb.shape}: need (N,3) or (N,H,W,3)")


def pos(frames_rgb: np.ndarray) -> np.ndarray:
    """Whole-signal POS projection.

    Channel-normalised signals are projected onto the plane orthogonal
    to the dominant skin tone direction, then combined into a single
    rPPG waveform.
    """
    rgb = _as_rgb_matrix(frames_rgb)
    if len(rgb) == 0:
        return np.empty(0)
    cn = rgb / (np.mean(rgb, axis=1, keepdims=True) + 1e-10)
    s = cn @ POS_MATRIX.T
    alpha = np.std(s[:, 0]) / (np.std(s[:, 1]) + 1e-10)
    return s[:, 0] - alpha * s[:, 1]


def pos_sliding(frames_rgb: np.ndarray, fs: float = 30.0, window_sec: float = 1.6) -> np.ndarray:
    """Sliding-window POS with overlap-add (Wang 2017, Algorithm 1).

    Each window is temporally normalised per channel, projected with
    ``P = [[0,1,-1],[-2,1,1]]``, tuned as ``h = S1 + std(S1)/std(S2) * S2``
    and mean-removed; contributions are accumulated per sample and
    divided by overlap counts.
    """
    rgb = _as_rgb_matrix(frames_rgb)
    n = rgb.shape[0]
    window = int(np.ceil(window_sec * fs))
    if n <= window or window < 2:
        return np.zeros(n)

    h_acc = np.zeros(n)
    counts = np.zeros(n)
    # Cumulative sums give per-window channel means in O(1) each.
    cs = np.concatenate([np.zeros((1, 3)), np.cumsum(rgb, axis=0)], axis=0)
    for k in range(0, n - window + 1):
        mean = (cs[k + window] - cs[k]) / window
        cn = rgb[k : k + window] / (mean + 1e-9)
        s = POS_MATRIX @ cn.T
        s1, s2 = s[0], s[1]
        s2_std = np.std(s2)
        h = s1 + (np.std(s1) / s2_std) * s2 if s2_std > 1e-9 else s1
        h_acc[k : k + window] += h - np.mean(h)
        counts[k : k + window] += 1
    return h_acc / np.maximum(counts, 1)
