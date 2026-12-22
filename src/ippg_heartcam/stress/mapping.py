"""Map physiological features (HR, LF/HF, RMSSD) to stress levels.

Modes:
- ``delta``        HR rise + LF/HF rise (legacy; blind to LF/HF drops).
- ``bidir``        HR rise + bidirectional LF/HF deviation.
- ``bidir_rmssd``  ``bidir`` + RMSSD drop (vagal withdrawal); the
                   default. Degrades to ``bidir`` when RMSSD is absent.
- ``absolute``     Absolute thresholds; no baseline needed.

Level thresholds on the composite score: 0.15 / 0.3 / 0.6.
"""

from __future__ import annotations

import numpy as np

LEVEL_ORDER = ["normal", "mild", "moderate", "high"]

MODES = ("delta", "bidir", "bidir_rmssd", "absolute")


def level_from_score(score: float) -> str:
    if score > 0.6:
        return "high"
    if score > 0.3:
        return "moderate"
    if score > 0.15:
        return "mild"
    return "normal"


def map_stress(
    hr: float | None,
    lf_hf: float | None,
    rmssd: float | None = None,
    base_hr: float | None = None,
    base_lf: float | None = None,
    base_rmssd: float | None = None,
    mode: str = "bidir_rmssd",
) -> tuple[str, float]:
    """Return ``(level, score)`` for the given features.

    ``delta``/``bidir`` modes require baseline values; without them the
    score degrades gracefully to 0.
    """
    if hr is None or lf_hf is None:
        return "normal", 0.0
    if mode not in MODES:
        raise ValueError(f"Unknown stress mapping mode: {mode}")

    if mode == "absolute":
        hr_score = 0.0
        if hr >= 100:
            hr_score = 1.0
        elif hr >= 90:
            hr_score = 0.6
        elif hr >= 82:
            hr_score = 0.3
        lf_score = 0.0
        if lf_hf >= 2.5:
            lf_score = 1.0
        elif lf_hf >= 2.0:
            lf_score = 0.6
        elif lf_hf >= 1.5:
            lf_score = 0.3
        score = float(max(hr_score, lf_score))
    else:
        hr_up = float(np.clip((hr - base_hr) / 15.0, 0, 1)) if base_hr else 0.0
        lf_dev = (
            float(np.clip(abs(lf_hf - base_lf) / max(base_lf, 0.001), 0, 1)) if base_lf else 0.0
        )

        if mode == "delta":
            lf_rel = (lf_hf - base_lf) / max(base_lf, 0.001) if base_lf else 0.0
            score = 0.4 * hr_up + 0.6 * float(np.clip(lf_rel, 0, 1))
        elif mode == "bidir":
            score = 0.5 * hr_up + 0.5 * lf_dev
        else:  # bidir_rmssd
            if rmssd is not None and base_rmssd:
                rmssd_down = float(np.clip((base_rmssd - rmssd) / max(base_rmssd, 0.001), 0, 1))
                score = 0.4 * hr_up + 0.4 * lf_dev + 0.2 * rmssd_down
            else:
                score = 0.5 * hr_up + 0.5 * lf_dev

    return level_from_score(score), float(score)
