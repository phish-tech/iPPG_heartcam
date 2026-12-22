"""Stateful stress detector with hysteresis.

Wraps :func:`heartcam.stress.mapping.map_stress` with a baseline and a
sustain counter so transient threshold crossings do not flip the level,
and sustained activations escalate it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from ippg_heartcam.config import StressConfig
from ippg_heartcam.stress.mapping import LEVEL_ORDER, map_stress


@dataclass
class StressBaseline:
    hr: float
    lf_hf: float
    rmssd: float | None = None


class StressDetector:
    """Track stress state relative to a recorded baseline."""

    def __init__(self, config: StressConfig | None = None) -> None:
        self.config = config or StressConfig()
        self.baseline: StressBaseline | None = None
        self._consecutive = 0
        self.current_level: str = "normal"
        self.current_score: float = 0.0
        self.history: list[dict] = []

    def set_baseline(self, hr: float, lf_hf: float, rmssd: float | None = None) -> None:
        self.baseline = StressBaseline(hr=hr, lf_hf=lf_hf, rmssd=rmssd)

    def update(
        self, hr: float | None, lf_hf: float | None, rmssd: float | None = None
    ) -> tuple[str, float]:
        """Feed current features; return ``(level, score)``."""
        if self.baseline is None:
            return "normal", 0.0

        level, score = map_stress(
            hr,
            lf_hf,
            rmssd,
            base_hr=self.baseline.hr,
            base_lf=self.baseline.lf_hf,
            base_rmssd=self.baseline.rmssd,
            mode=self.config.mode,
        )

        if score > self.config.threshold:
            self._consecutive += 1
        else:
            self._consecutive = max(0, self._consecutive - 1)

        if self._consecutive >= self.config.sustain_count * 3:
            level = "high"
        elif self._consecutive >= self.config.sustain_count:
            if LEVEL_ORDER.index(level) < LEVEL_ORDER.index("moderate"):
                level = "moderate"

        self.current_level = level
        self.current_score = score
        self.history.append(
            {
                "time": time.time(),
                "hr": hr,
                "lf_hf": lf_hf,
                "rmssd": rmssd,
                "score": score,
                "level": level,
            }
        )
        return level, score
