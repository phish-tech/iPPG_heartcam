"""Tests for stress mapping, ROI sampling and face-tracker fallbacks."""

from __future__ import annotations

import numpy as np

from ippg_heartcam.capture.roi import ForeheadSampler
from ippg_heartcam.stress.detector import StressDetector
from ippg_heartcam.stress.mapping import level_from_score, map_stress

# -- stress mapping ------------------------------------------------------


def test_level_thresholds() -> None:
    assert level_from_score(0.05) == "normal"
    assert level_from_score(0.2) == "mild"
    assert level_from_score(0.35) == "moderate"
    assert level_from_score(0.7) == "high"


def test_map_stress_bidir_rmssd() -> None:
    # HR +20, LF/HF doubled, RMSSD halved -> strong activation.
    level, score = map_stress(
        hr=80.0,
        lf_hf=2.0,
        rmssd=20.0,
        base_hr=60.0,
        base_lf=1.0,
        base_rmssd=40.0,
        mode="bidir_rmssd",
    )
    assert score > 0.5
    assert level in ("moderate", "high")


def test_map_stress_degrades_without_baseline() -> None:
    level, score = map_stress(hr=80.0, lf_hf=2.0, mode="bidir")
    assert level == "normal"
    assert score == 0.0


def test_map_stress_rmssd_missing_falls_back() -> None:
    """Without RMSSD the weights re-normalise to 0.5/0.5 (score 1.0
    here); with weak vagal withdrawal evidence the score is lower."""
    with_rmssd = map_stress(
        80.0, 2.0, rmssd=20.0, base_hr=60.0, base_lf=1.0, base_rmssd=40.0, mode="bidir_rmssd"
    )
    without = map_stress(80.0, 2.0, rmssd=None, base_hr=60.0, base_lf=1.0, mode="bidir_rmssd")
    assert with_rmssd[1] == 0.9
    assert without[1] == 1.0
    assert with_rmssd[0] == without[0] == "high"


def test_map_stress_absolute_mode() -> None:
    level, _ = map_stress(hr=105.0, lf_hf=1.0, mode="absolute")
    assert level == "high"
    level, _ = map_stress(hr=60.0, lf_hf=1.0, mode="absolute")
    assert level == "normal"


def test_map_stress_invalid_mode_raises() -> None:
    import pytest

    with pytest.raises(ValueError):
        map_stress(60.0, 1.0, mode="nope")


def test_stress_detector_hysteresis() -> None:
    from ippg_heartcam.config import StressConfig

    det = StressDetector(StressConfig(threshold=0.3, sustain_count=3))
    det.set_baseline(hr=60.0, lf_hf=1.0, rmssd=40.0)
    # Moderate activation: score ~0.56 (moderate) from a single update
    # must stay moderate - no escalation without sustained evidence.
    det.update(70.0, 1.6, 30.0)
    assert det.current_level == "moderate"
    # Sustained activation (>= 3 * sustain_count consecutive) escalates.
    for _ in range(10):
        det.update(70.0, 1.6, 30.0)
    assert det.current_level == "high"
    assert len(det.history) == 11


# -- ROI sampling ---------------------------------------------------------


def _face_frame(frame_shape=(480, 640, 3), fill=(120, 140, 160)):
    frame = np.empty(frame_shape, dtype=np.uint8)
    frame[:] = fill
    return frame


def test_forehead_rect_geometry() -> None:
    sampler = ForeheadSampler()
    rect = sampler.forehead_rect((100, 100, 200, 200), (480, 640, 3))
    assert rect == (120, 100, 160, 70)  # inset 10% sides, top 35%


def test_roi_sample_valid() -> None:
    sampler = ForeheadSampler()
    frame = _face_frame()
    # Non-uniform ROI so the channel-std gate passes.
    frame[100:170, 120:280, 2] = 190
    sample = sampler.sample(frame, (100, 100, 200, 200))
    assert sample.valid
    assert 0.0 < sample.luminance < 255.0


def test_roi_sample_rejects_dark() -> None:
    sampler = ForeheadSampler()
    frame = _face_frame(fill=(5, 5, 5))
    assert not sampler.sample(frame, (100, 100, 200, 200)).valid


def test_roi_sample_rejects_flat() -> None:
    sampler = ForeheadSampler()
    frame = _face_frame(fill=(100, 100, 100))
    assert not sampler.sample(frame, (100, 100, 200, 200)).valid


def test_roi_rect_out_of_bounds_returns_invalid() -> None:
    sampler = ForeheadSampler()
    # Face box near the bottom edge -> forehead rect height <= 1.
    frame = _face_frame()
    sample = sampler.sample(frame, (0, 478, 200, 4))
    assert not sample.valid
