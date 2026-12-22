# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-22

### Added

- POS rPPG extraction (whole-signal and sliding-window Wang 2017).
- FFT heart-rate estimation with harmonic rejection and SNR gating.
- Envelope-spectrum LF/HF ratio and artefact-rejected RMSSD.
- Haar-cascade face tracking with frame-to-frame memory.
- Forehead ROI sampling with skin-validity gates.
- Baseline-relative 4-level stress index with hysteresis.
- `LiveMonitor` threaded session pipeline with quality metrics.
- CLI: `run` (webcam / video file), `check`, `demo`, `version`.
- OpenCV HUD overlay with live waveform and stress gauge.
- Session recording (`rgb_signal.npy`, `rppg.npy`, `session.json`, ...).
- Headless test suite on synthetic physiological signals (34 tests).
- CI (lint + test matrix + package build) and pre-commit hooks.
