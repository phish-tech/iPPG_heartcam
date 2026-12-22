# iPPG-HeartCam documentation

Start with the [README](https://github.com/phish-tech/iPPG_heartcam#readme)
for installation and quickstart. This directory will host the full docs
site (planned: mkdocs-material with API reference and tutorials).

- [CLI reference](#cli-reference)
- [Session output format](#session-output-format)
- [FAQ](#faq)

## CLI reference

| Command | Purpose |
|---------|---------|
| `heartcam run` | Live measurement session (webcam or `--video file`). |
| `heartcam check` | Camera / signal-quality diagnostics. |
| `heartcam demo` | Synthetic demo, no camera required. |
| `heartcam version` | Print the version. |

`heartcam run` options:

| Flag | Default | Meaning |
|------|---------|---------|
| `--camera/-c` | 0 | Camera index. |
| `--video/-v` | - | Analyse a video file instead of the webcam. |
| `--duration/-d` | 0 | Stop after N seconds (0 = until quit / EOF). |
| `--output/-o` | `heartcam_sessions` | Session output root directory. |
| `--no-display` | off | Headless mode: no GUI window. |
| `--fast` | off | Video mode: replay as fast as possible. |
| `--skip-check` | off | Skip the 4 s quality pre-check. |

## Session output format

```
<session dir>/
    rgb_signal.npy    (N, 3)   per-frame forehead ROI mean RGB
    timestamps.npy    (N,)     wall-clock capture timestamps
    luminance.npy     (N,)     ROI luminance (quality proxy)
    rppg.npy          (N,)     POS waveform over the whole record
    session.json                summary (see below)
```

`session.json` records: versions, platform, duration, sample count,
face-detection rate, luminance statistics, the full metrics history
(1 Hz snapshots of HR / SNR / LF-HF / RMSSD / stress), the stress
baseline and the effective config snapshot.

## FAQ

**The HR stays at `--`.** Sit still under good, frontal lighting; the
first estimate needs ~10 s of accepted samples. If SNR stays below the
gate, reposition and check the luminance hints from `heartcam check`.

**HR looks doubled / halved.** Usually the harmonic-rejection picked a
sub-harmonic on very noisy input - move to better lighting or hold
still; SNR gating will suppress low-quality estimates.

**Can I use it for health monitoring?** No. iPPG-HeartCam is a research and
education tool, not a medical device.

**Linux camera fails to open.** Check `ls /dev/video*` and pass the
right index (`--camera 1`); make sure no other app holds the device.
