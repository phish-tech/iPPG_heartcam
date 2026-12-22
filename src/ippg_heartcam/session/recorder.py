"""Session recording: persist raw signals, rPPG and a JSON summary.

Layout of one session directory::

    <sessions_dir>/<name>/
        rgb_signal.npy        (N, 3) per-frame forehead ROI mean RGB
        timestamps.npy        (N,)   wall-clock capture timestamps
        luminance.npy         (N,)   ROI luminance (QA proxy)
        rppg.npy              (N,)   POS waveform over the whole record
        session.json          summary: metrics, quality, versions, config
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import ippg_heartcam
from ippg_heartcam.config import HeartCamConfig
from ippg_heartcam.session.monitor import LiveMonitor
from ippg_heartcam.signal.pos import pos


def default_session_name(prefix: str = "session") -> str:
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def save_session(
    monitor: LiveMonitor,
    output_dir: Path,
    config: HeartCamConfig,
    label: str = "live",
    status: str = "complete",
    extra: dict | None = None,
) -> Path:
    """Write all session artefacts; returns the session directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rgb, ts, lum = monitor.export_buffers()

    if len(rgb) > 0:
        np.save(output_dir / "rgb_signal.npy", rgb)
        np.save(output_dir / "rppg.npy", pos(rgb))
    if len(ts) > 0:
        np.save(output_dir / "timestamps.npy", ts)
    if len(lum) > 0:
        np.save(output_dir / "luminance.npy", lum)

    summary = {
        "heartcam_version": ippg_heartcam.__version__,
        "python": f"{platform.python_implementation()} {sys.version.split()[0]}",
        "platform": platform.platform(),
        "label": label,
        "status": status,
        "started_utc": datetime.fromtimestamp(float(ts[0]), tz=timezone.utc).isoformat()
        if len(ts)
        else None,
        "duration_sec": round(float(monitor.elapsed_sec), 1),
        "n_samples": int(len(rgb)),
        "face_rate_pct": round(monitor.face_rate, 1),
        "quality": {
            "luminance_mean": round(float(np.mean(lum)), 1) if len(lum) else None,
            "luminance_std": round(float(np.std(lum)), 2) if len(lum) else None,
        },
        "metrics_history": monitor.metrics_history(),
        "stress_baseline": monitor.stress_detector.baseline.__dict__
        if monitor.stress_detector.baseline
        else None,
        "config": {
            "signal": config.signal.__dict__,
            "quality": config.quality.__dict__,
            "stress": config.stress.__dict__,
        },
    }
    if extra:
        summary.update(extra)

    (output_dir / "session.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return output_dir
