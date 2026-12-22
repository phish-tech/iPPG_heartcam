"""Minimal library pipeline on synthetic data (no camera needed).

Run:  python examples/library_usage.py
"""

import numpy as np

import ippg_heartcam
from ippg_heartcam.config import HeartCamConfig
from ippg_heartcam.session.monitor import LiveMonitor

FS = 30.0


def synthetic_rgb(hr_bpm: float, duration_sec: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(duration_sec * FS)
    t = np.arange(n) / FS
    f = hr_bpm / 60.0
    pulse = np.sin(2 * np.pi * f * t) + 0.25 * np.sin(2 * np.pi * 2 * f * t + 0.7)
    base = np.array([180.0, 150.0, 130.0])
    amps = np.array([0.6, 1.0, -0.4])
    return base[None, :] + pulse[:, None] * amps[None, :] + 0.3 * rng.standard_normal((n, 3))


# 1. One-shot: raw RGB -> HR
rgb = synthetic_rgb(hr_bpm=78.0, duration_sec=60.0)
result = ippg_heartcam.estimate_hr(ippg_heartcam.pos(rgb), fs=FS)
print(f"one-shot:     {result.hr_bpm:.1f} BPM (SNR {result.snr_db:.1f} dB)")

# 2. The same, with the sliding-window POS variant
result = ippg_heartcam.estimate_hr(ippg_heartcam.pos_sliding(rgb, fs=FS), fs=FS)
print(f"sliding POS:  {result.hr_bpm:.1f} BPM (SNR {result.snr_db:.1f} dB)")

# 3. Streaming: feed frames into a live monitor (face tracker stubbed)
cfg = HeartCamConfig()
monitor = LiveMonitor(cfg)
monitor.start()
try:
    for row in rgb:
        frame = np.empty((480, 640, 3), dtype=np.uint8)
        frame[:, :] = (row[2], row[1], row[0])  # BGR
        monitor._tracker.update = lambda f: (220, 140, 200, 120)  # stub
        monitor.process_frame(frame)
finally:
    import time

    time.sleep(1.0)
    monitor.stop()

metrics = monitor.snapshot()
print(f"live monitor: {metrics.hr_bpm:.1f} BPM, LF/HF {metrics.lf_hf}, "
      f"RMSSD {metrics.rmssd_ms} ms")
