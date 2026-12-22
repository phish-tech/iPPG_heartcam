"""Re-analyse a saved iPPG-HeartCam session.

Recomputes HR / HRV from the stored RGB signal - useful to verify the
live pipeline or to try different parameters offline.

Run:  python examples/analyze_session.py heartcam_sessions/session_XXX
"""

import sys
from pathlib import Path

import numpy as np

import ippg_heartcam

FS = 30.0


def main() -> None:
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    session_dir = Path(sys.argv[1])
    rgb_path = session_dir / "rgb_signal.npy"
    if not rgb_path.exists():
        print(f"error: {rgb_path} not found")
        sys.exit(1)

    rgb = np.load(rgb_path)
    rppg = ippg_heartcam.pos(rgb)
    result = ippg_heartcam.estimate_hr(rppg, fs=FS)
    ratio, lf, hf = ippg_heartcam.lf_hf_ratio(rppg, fs=FS)
    rmssd = ippg_heartcam.compute_rmssd(rppg, fs=FS)

    print(f"samples:  {len(rgb)}  ({len(rgb) / FS:.0f} s @ {FS:.0f} fps)")
    if result.valid:
        print(f"HR:       {result.hr_bpm:.1f} BPM (SNR {result.snr_db:.1f} dB)")
    else:
        print("HR:       n/a")
    print(f"LF/HF:    {ratio if ratio is None else f'{ratio:.2f}'}")
    print(f"RMSSD:    {rmssd if rmssd is None else f'{rmssd:.1f} ms'}")

    # Rolling 30 s HR curve
    window = int(30 * FS)
    print("\nrolling 30 s HR:")
    for start in range(0, max(len(rppg) - window, 1), window // 2):
        seg = rppg[start : start + window]
        if len(seg) < FS * 10:
            break
        r = ippg_heartcam.estimate_hr(seg, fs=FS)
        t0 = start / FS
        value = f"{r.hr_bpm:5.1f} BPM" if r.valid else "  n/a"
        print(f"  t={t0:5.0f}s  {value}")


if __name__ == "__main__":
    main()
