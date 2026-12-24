# iPPG-HeartCam

**Camera-based heart rate measurement — no wearables, no extra hardware.**

[![CI](https://github.com/phish-tech/iPPG_heartcam/actions/workflows/ci.yml/badge.svg)](https://github.com/phish-tech/iPPG_heartcam/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)

**English** | [简体中文](README.zh-CN.md)

iPPG-HeartCam measures heart rate (HR), heart-rate variability (HRV) and a
stress index from ordinary webcam video using remote
photoplethysmography (rPPG/iPPG): subtle, periodic colour changes of
facial skin caused by blood flow.

```
webcam ──▶ face tracking ──▶ forehead ROI RGB ──▶ POS rPPG ──▶ FFT heart rate
                                                        │
                                                        ├──▶ LF/HF (HRV)
                                                        └──▶ RMSSD ──▶ stress level
```

> [!IMPORTANT]
> iPPG-HeartCam is a research and education tool. It is **not a medical
> device** and must not be used for diagnosis or clinical decisions.

## Highlights

- **Real-time**: live HUD with heart rate, SNR, rPPG waveform and a
  stress gauge while you measure.
- **Validated pipeline**: POS (Wang et al., 2017) projection, FFT peak
  picking with harmonic rejection, envelope-spectrum LF/HF, artefact
  rejected RMSSD.
- **No camera? No problem**: analyse video files offline, or run the
  synthetic demo (`heartcam demo`) to see the estimator in action.
- **Headless-friendly**: every component is importable as a library;
  nothing requires a display.
- **Quality-aware**: built-in pre-check (frame rate, face detection
  rate, ROI luminance) and SNR gating keep bad data out.

## Install

Requires Python 3.10+.

```bash
pip install iPPG_heartcam       # from PyPI (once published)
# or from source:
git clone https://github.com/phish-tech/iPPG_heartcam
pip install ./iPPG_heartcam
```

## Quickstart

```bash
heartcam demo                    # synthetic signal, no camera needed
heartcam check                   # camera + signal quality diagnostics
heartcam run                     # live session (q to quit)
heartcam run --video face.mp4    # offline: analyse a video file
heartcam run --duration 60 --no-display   # headless 60 s recording
```

Each session is saved under `heartcam_sessions/`:

```
rgb_signal.npy   per-frame forehead ROI mean RGB
timestamps.npy   wall-clock capture timestamps
luminance.npy    ROI luminance (quality proxy)
rppg.npy         POS waveform for the whole record
session.json     metrics history, quality summary, config snapshot
```

## Library usage

```python
import numpy as np
from ippg_heartcam import pos, estimate_hr

fs = 30.0
# rgb: (N, 3) array of per-frame forehead ROI mean RGB
rppg = pos(rgb)
result = estimate_hr(rppg, fs=fs)
print(f"{result.hr_bpm:.1f} BPM (SNR {result.snr_db:.1f} dB)")
```

The full live pipeline is also available:

```python
from ippg_heartcam.config import HeartCamConfig
from ippg_heartcam.session.monitor import LiveMonitor

monitor = LiveMonitor(HeartCamConfig())
monitor.start()
for frame in frames:                  # your camera loop
    monitor.process_frame(frame)      # BGR np.ndarray
metrics = monitor.snapshot()          # hr_bpm, snr_db, lf_hf, rmssd_ms, ...
monitor.stop()
```

## How it works

1. **Face & ROI** — a Haar-cascade tracker follows the largest face and
   samples the forehead region (top 35 % of the face box); frames that
   are too dark or colour-flat are rejected.
2. **rPPG extraction** — per-frame RGB means are channel-normalised and
   projected onto the plane orthogonal to the skin-tone direction
   (POS), isolating the pulsatile component.
3. **Heart rate** — a 0.7–4 Hz band-pass, zero-padded FFT and peak
   picking with half-frequency harmonic rejection; estimates are SNR
   gated and median smoothed.
4. **HRV** — LF/HF ratio via the envelope spectrum (beat-to-beat
   modulation of the rPPG envelope), RMSSD from sub-sample peak
   interpolation with physiological gates.
5. **Stress index** — deviations of HR / LF-HF / RMSSD from a recorded
   baseline are combined into a 4-level index with hysteresis.

## Tips for good measurements

- Sit still, face the camera, keep the face well and evenly lit
  (daylight in front of you is ideal; avoid strong backlight).
- The first reliable HR estimate needs ~10 s; HRV needs ~60 s.
- Higher SNR = more trust: values above ~6 dB are solid, below 3 dB the
  estimate is suppressed.

## Limitations

- Motion artefacts (talking, head movement) degrade accuracy.
- Very low light, strong makeup or occlusions (fringe, glasses brims)
  reduce signal quality.
- Accuracy is consumer-webcam grade (typically a few BPM under good
  conditions), not clinical grade.

## Development

```bash
pip install -e ".[dev]"
pytest                 # 34 tests, no camera required
ruff check src tests
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow. Unit tests use
synthetic physiological signals, so the whole suite runs headless in CI
and on machines without cameras.

## Roadmap

- [ ] Web dashboard (FastAPI + WebSocket) as an alternative to the
      OpenCV HUD
- [ ] Optional LLM dialogue plug-in (physiology-aware agents)
- [ ] Migrate face detection from Haar cascades to FaceDetectorYN
      (YuNet) and support OpenCV >= 5.1
- [ ] Additional rPPG algorithms (CHROM, Green/ICA) behind one interface
- [ ] Benchmark harness on public datasets (UBFC-rPPG, PURE)

## Citing

If you use iPPG-HeartCam in research, please cite the software, and the
iPPG research it builds on:

**Software** — cite via [CITATION.cff](CITATION.cff):

```bibtex
@software{ippg_heartcam,
  author = {phish-tech},
  title  = {iPPG-HeartCam: Camera-based heart rate (rPPG/iPPG) measurement
            and stress monitoring toolkit},
  year   = {2026},
  url    = {https://github.com/phish-tech/iPPG_heartcam},
  license = {Apache-2.0}
}
```

**Related publication** (contactless iPPG research from the authors):

![Laboratory setup for signal acquisition from Gu et al. 2026](docs/assets/paper_fig1.png)

*Laboratory setup for signal acquisition: (a) high-precision camera for
iPPG, (b) mmWave radar, (c) CNAP for reference BP. Fig. 1 from
Gu et al. 2026, IEEE Sensors Journal, © 2026 IEEE.*

```bibtex
@article{gu2026synergistic,
  author  = {Gu, Boyuan and Sun, Haiyang and Liu, Yongjie and Ma, Guangji
             and Sun, Guanghao and Ding, Xiaorong},
  title   = {Synergistic Blood Pressure Estimation via Contactless mmWave
             Radar and Imaging Photoplethysmography: A Feasibility Study},
  journal = {IEEE Sensors Journal},
  volume  = {26},
  number  = {17},
  pages   = {26607--26617},
  year    = {2026},
  doi     = {10.1109/JSEN.2026.3706110}
}
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
