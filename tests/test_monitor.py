"""Integration tests: LiveMonitor pipeline and session recording.

Face detection is stubbed (a fixed rect) so these tests run headless
without a camera. Frames carry a synthetic pulsating forehead colour,
so the full chain ROI -> POS -> FFT HR must recover the true rate.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ippg_heartcam.config import HeartCamConfig, SignalConfig
from ippg_heartcam.session.monitor import LiveMonitor
from ippg_heartcam.session.recorder import save_session

FACE_RECT = (220, 140, 200, 120)
FS = 30.0


def synthetic_rgb(hr_bpm: float, duration_sec: float = 60.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(duration_sec * FS)
    t = np.arange(n) / FS
    f = hr_bpm / 60.0
    pulse = np.sin(2 * np.pi * f * t) + 0.25 * np.sin(2 * np.pi * 2 * f * t + 0.7)
    resp = 0.4 * np.sin(2 * np.pi * 0.25 * t)
    base = np.array([180.0, 150.0, 130.0])
    amps = np.array([0.6, 1.0, -0.4])
    noise = 0.25 * rng.standard_normal((n, 3))
    return base[None, :] + (pulse + resp)[:, None] * amps[None, :] + noise


def _frame_from_rgb(rgb_row: np.ndarray) -> np.ndarray:
    frame = np.empty((480, 640, 3), dtype=np.uint8)
    frame[:, :] = (rgb_row[2], rgb_row[1], rgb_row[0])  # BGR order
    return frame


def _stubbed_monitor(monkeypatch, update_sec: float = 0.2, window_sec: float = 60.0) -> LiveMonitor:
    cfg = HeartCamConfig(
        signal=SignalConfig(
            update_interval_sec=update_sec, hrv_window_sec=window_sec, smoothing_len=3
        )
    )
    monitor = LiveMonitor(cfg)
    monkeypatch.setattr(monitor._tracker, "update", lambda frame: FACE_RECT)
    return monitor


def test_monitor_recovers_hr(monkeypatch) -> None:
    monitor = _stubbed_monitor(monkeypatch)
    monitor.start()
    try:
        for row in synthetic_rgb(72.0, seed=11):
            monitor.process_frame(_frame_from_rgb(row))
        deadline = time.time() + 5.0
        while time.time() < deadline:
            metrics = monitor.snapshot()
            if metrics.hr_bpm is not None:
                break
            time.sleep(0.2)
        assert metrics.hr_bpm is not None, "monitor never produced an HR estimate"
        assert abs(metrics.hr_bpm - 72.0) < 3.0
        assert metrics.snr_db > 3.0
        assert metrics.face_rate == 100.0
    finally:
        monitor.stop()


def test_monitor_baseline_stress_activation(monkeypatch) -> None:
    """After a calm baseline, a hot phase must raise HR and stress level."""
    # Short (30 s) analysis windows so each phase fills the window
    # without waiting a full minute per phase.
    monitor = _stubbed_monitor(monkeypatch, window_sec=30.0)
    monitor.start()
    try:
        for row in synthetic_rgb(60.0, duration_sec=40.0, seed=12):  # calm phase
            monitor.process_frame(_frame_from_rgb(row))
        deadline = time.time() + 5.0
        while time.time() < deadline and monitor.snapshot().hr_bpm is None:
            time.sleep(0.2)
        assert monitor.snapshot().hr_bpm is not None

        for row in synthetic_rgb(120.0, duration_sec=40.0, seed=13):  # stress phase
            monitor.process_frame(_frame_from_rgb(row))
        deadline = time.time() + 5.0
        while time.time() < deadline:
            metrics = monitor.snapshot()
            if metrics.hr_bpm and metrics.hr_bpm > 100.0:
                break
            time.sleep(0.3)
        assert metrics.hr_bpm > 100.0
        assert metrics.stress_level != "normal"
    finally:
        monitor.stop()


def test_save_session_artifacts(monkeypatch, tmp_path: Path) -> None:
    monitor = _stubbed_monitor(monkeypatch)
    for row in synthetic_rgb(66.0, duration_sec=20.0, seed=14):
        monitor.process_frame(_frame_from_rgb(row))
    monitor.start()
    time.sleep(0.5)
    monitor.snapshot()
    monitor.stop()

    out_dir = tmp_path / "session_x"
    save_session(monitor, out_dir, monitor.config, label="unit-test", status="complete")

    assert (out_dir / "rgb_signal.npy").exists()
    assert (out_dir / "rppg.npy").exists()
    assert (out_dir / "timestamps.npy").exists()
    assert (out_dir / "luminance.npy").exists()
    summary = json.loads((out_dir / "session.json").read_text(encoding="utf-8"))
    assert summary["label"] == "unit-test"
    assert summary["status"] == "complete"
    assert summary["n_samples"] == 600
    assert summary["heartcam_version"]
    rgb = np.load(out_dir / "rgb_signal.npy")
    assert rgb.shape == (600, 3)


def test_camera_source_video_mode(tmp_path: Path) -> None:
    """CameraSource must replay a video file end-to-end."""
    import cv2
    import pytest

    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"XVID"), 30.0, (320, 240))
    if not writer.isOpened():
        pytest.skip("XVID video codec unavailable on this platform")
    for i in range(30):
        frame = np.empty((240, 320, 3), dtype=np.uint8)
        frame[:] = (i * 4, 100, 200)
        writer.write(frame)
    writer.release()

    from ippg_heartcam.capture.camera import CameraSource

    with CameraSource(video_path=path, realtime=False) as source:
        assert source.is_video
        assert source.video_fps == 30.0
        frames = [f for f in iter(source.read, None)]
    assert len(frames) == 30
    assert frames[0].index == 0
    assert frames[-1].index == 29
    assert frames[-1].timestamp == pytest.approx(29.0 / 30.0, abs=0.2)


def test_camera_source_open_twice_is_idempotent(tmp_path: Path) -> None:
    from ippg_heartcam.capture.camera import CameraSource

    path = tmp_path / "clip.avi"
    import cv2
    import pytest

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"XVID"), 30.0, (320, 240))
    if not writer.isOpened():
        pytest.skip("XVID video codec unavailable on this platform")
    writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()

    source = CameraSource(video_path=path)
    source.open()
    cap_before = source._cap
    source.open()
    assert source._cap is cap_before
    source.close()
