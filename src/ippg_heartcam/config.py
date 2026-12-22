"""Central configuration for HeartCam."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class CameraConfig:
    """Camera acquisition parameters."""

    index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    target_fps: int = 30
    fallback_indices: tuple[int, ...] = (0, 1, 2)


@dataclass(frozen=True)
class SignalConfig:
    """Signal-processing parameters.

    Band 0.7-4.0 Hz covers 42-240 BPM, the physiologically plausible
    heart-rate band. The sliding-window POS follows Wang et al. 2017.
    """

    sampling_rate: float = 30.0
    bandpass_low: float = 0.7
    bandpass_high: float = 4.0
    pos_window_sec: float = 1.6
    hr_window_sec: float = 10.0
    hrv_window_sec: float = 60.0
    update_interval_sec: float = 1.0
    snr_gate_db: float = 3.0
    smoothing_len: int = 5


@dataclass(frozen=True)
class CaptureQualityConfig:
    """Quality gates for accepted ROI samples."""

    min_luminance: float = 10.0
    min_channel_std: float = 1.0


@dataclass(frozen=True)
class StressConfig:
    """Stress-mapping parameters (features -> levels)."""

    mode: str = "bidir_rmssd"
    threshold: float = 0.3
    sustain_count: int = 3


@dataclass(frozen=True)
class OutputConfig:
    """Where session artefacts are written."""

    sessions_dir: Path = field(default_factory=lambda: Path("heartcam_sessions"))


@dataclass(frozen=True)
class HeartCamConfig:
    """Top-level configuration object.

    Immutable; use ``dataclasses.replace`` to derive modified copies:
    ``replace(cfg, signal=replace(cfg.signal, sampling_rate=25))``.
    """

    camera: CameraConfig = field(default_factory=CameraConfig)
    signal: SignalConfig = field(default_factory=SignalConfig)
    quality: CaptureQualityConfig = field(default_factory=CaptureQualityConfig)
    stress: StressConfig = field(default_factory=StressConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
