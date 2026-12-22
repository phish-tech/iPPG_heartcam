"""iPPG-HeartCam command-line interface.

Commands:
    heartcam run     Live measurement session (webcam or video file).
    heartcam check   Camera / signal-quality diagnostics.
    heartcam demo    Offline synthetic demo (no camera required).
    heartcam version Print the installed version.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import typer
from rich.console import Console
from rich.table import Table

import ippg_heartcam
from ippg_heartcam.capture.camera import CameraOpenError, CameraSource
from ippg_heartcam.config import CameraConfig, HeartCamConfig
from ippg_heartcam.session.monitor import LiveMonitor
from ippg_heartcam.session.recorder import default_session_name, save_session

app = typer.Typer(
    name="heartcam",
    help="Camera-based heart rate (rPPG) measurement and stress monitoring.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()

BANNER = "[bold cyan]iPPG-HeartCam[/] [dim]rPPG heart-rate toolkit[/]"


# ----------------------------------------------------------------------
# heartcam run
# ----------------------------------------------------------------------
@app.command()
def run(
    camera: int = typer.Option(0, "--camera", "-c", help="Camera index."),
    video: Path = typer.Option(None, "--video", "-v", help="Analyse a video file instead."),
    duration: float = typer.Option(
        0, "--duration", "-d", help="Stop after N seconds (0 = until quit / end of video)."
    ),
    output: Path = typer.Option(None, "--output", "-o", help="Output directory."),
    label: str = typer.Option("live", help="Session label stored in the summary."),
    no_display: bool = typer.Option(
        False, "--no-display", help="Headless: do not open the GUI window."
    ),
    skip_check: bool = typer.Option(False, "--skip-check", help="Skip the 4 s quality pre-check."),
    realtime: bool = typer.Option(
        True,
        "--realtime/--fast",
        help="Video mode: replay at real time or as fast as possible.",
    ),
) -> None:
    """Run a measurement session and save the results."""

    cfg = HeartCamConfig(camera=CameraConfig(index=camera))
    console.print(BANNER)

    try:
        source = CameraSource(cfg.camera, video_path=video, realtime=realtime)
        source.open()
    except CameraOpenError as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(1) from exc

    source_desc = (
        f"video {video.name} @ {source.video_fps:.1f} fps"
        if source.is_video
        else f"camera index {source.actual_index}"
    )
    console.print(f"source: [bold]{source_desc}[/]")

    monitor = LiveMonitor(cfg)
    with source:
        if not skip_check and not source.is_video:
            if not _precheck(source, monitor):
                console.print(
                    "[red]Quality pre-check failed; aborting.[/] "
                    "Adjust lighting/pose and retry, or pass --skip-check."
                )
                raise typer.Exit(1)
            monitor = LiveMonitor(cfg)

        try:
            monitor.start()
            _run_loop(source, monitor, cfg, duration, not no_display, label)
        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupted.[/]")
            out_dir = _finalise(monitor, cfg, output, label, status="interrupted")
            console.print(f"session saved to [bold]{out_dir}[/]")
            raise typer.Exit(0) from None
    out_dir = _finalise(monitor, cfg, output, label, status="complete")
    console.print(f"session saved to [bold]{out_dir}[/]")


def _precheck(source: CameraSource, monitor: LiveMonitor, seconds: float = 4.0) -> bool:
    """Quick quality gate: FPS, face detection, ROI luminance."""
    console.print(f"quality pre-check ({seconds:.0f} s): face the camera and hold still...")
    t0 = time.time()
    import cv2

    while time.time() - t0 < seconds:
        frame = source.read()
        if frame is None:
            continue
        monitor.process_frame(frame.image)
    cv2.destroyAllWindows()

    fps = monitor.sample_rate
    face = monitor.face_rate
    _, _, lum = monitor.export_buffers()
    lum_mean = float(np.mean(lum)) if len(lum) else None

    table = Table(title="Pre-check", show_header=False, box=None)
    table.add_column(style="dim")
    table.add_column()
    checks = [
        ("sampling rate", f"{fps:.1f} fps", fps >= 20),
        ("face detection", f"{face:.0f} %", face >= 70),
        (
            "ROI luminance",
            "N/A" if lum_mean is None else f"{lum_mean:.0f}",
            lum_mean is not None and 40 <= lum_mean <= 200,
        ),
    ]
    for name, value, ok in checks:
        table.add_row(name, f"{'[green]' if ok else '[red]'}{value}")
    console.print(table)
    return all(ok for _, _, ok in checks)


def _run_loop(
    source: CameraSource,
    monitor: LiveMonitor,
    cfg: HeartCamConfig,
    duration: float,
    show_window: bool,
    label: str,
) -> None:
    import cv2

    from ippg_heartcam.capture.roi import ForeheadSampler
    from ippg_heartcam.ui.overlay import draw_hud

    sampler = ForeheadSampler(cfg.quality)
    window = "iPPG-HeartCam"
    if show_window:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    max_frame = None
    if duration > 0 and source.is_video:
        max_frame = int(duration * (source.video_fps or 30.0))

    last_render = 0.0
    last_snapshot = 0.0
    try:
        while True:
            frame = source.read()
            if frame is None:
                break
            rect = monitor.process_frame(frame.image)

            if show_window and time.time() - last_render >= 0.05:
                last_render = time.time()
                metrics = monitor.snapshot()
                rppg = monitor.get_rppg_window(15.0)
                roi_rect = sampler.forehead_rect(rect, frame.image.shape) if rect else None
                canvas = draw_hud(
                    frame.image,
                    metrics,
                    rppg,
                    rect,
                    roi_rect,
                    status_text=f"fps {metrics.sample_rate:.0f} | face {metrics.face_rate:.0f}%",
                )
                cv2.imshow(window, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
            elif not show_window and time.time() - last_snapshot >= 1.0:
                last_snapshot = time.time()
                monitor.snapshot()

            if max_frame is not None and frame.index >= max_frame:
                break
            if duration > 0 and not source.is_video and monitor.elapsed_sec >= duration:
                break
    finally:
        if show_window:
            cv2.destroyAllWindows()


def _finalise(
    monitor: LiveMonitor, cfg: HeartCamConfig, output: Path | None, label: str, status: str
) -> Path:
    monitor.stop()
    metrics = monitor.snapshot()
    root = Path(output) if output else cfg.output.sessions_dir
    out_dir = root / default_session_name(label)
    save_session(monitor, out_dir, cfg, label=label, status=status)

    table = Table(title="Session summary", show_header=False, box=None)
    table.add_column(style="dim")
    table.add_column()
    table.add_row("duration", f"{metrics.elapsed_sec:.0f} s")
    table.add_row("samples", str(metrics.samples))
    table.add_row("face rate", f"{metrics.face_rate:.0f} %")
    hr = f"{metrics.hr_bpm:.1f} BPM" if metrics.hr_bpm is not None else "n/a"
    table.add_row("[bold]final HR[/]", f"[bold green]{hr}[/]" if metrics.hr_bpm else hr)
    console.print(table)
    return out_dir


# ----------------------------------------------------------------------
# heartcam check
# ----------------------------------------------------------------------
@app.command()
def check(
    camera: int = typer.Option(0, "--camera", "-c"),
    seconds: float = typer.Option(6.0, help="Diagnostics duration."),
) -> None:
    """Report camera, face-detection and signal-quality diagnostics."""
    cfg = HeartCamConfig(camera=CameraConfig(index=camera))
    console.print(BANNER)
    try:
        source = CameraSource(cfg.camera)
        source.open()
    except CameraOpenError as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(1) from exc

    console.print(f"camera index: [bold]{source.actual_index}[/]")
    monitor = LiveMonitor(cfg)
    with source:
        t0 = time.time()
        while time.time() - t0 < seconds:
            frame = source.read()
            if frame is not None:
                monitor.process_frame(frame.image)

    rgb, _, lum = monitor.export_buffers()
    table = Table(title="Diagnostics", show_header=False, box=None)
    table.add_column(style="dim")
    table.add_column()
    table.add_row("requested resolution", f"{cfg.camera.frame_width}x{cfg.camera.frame_height}")
    table.add_row("effective sampling", f"{monitor.sample_rate:.1f} fps")
    table.add_row("face detection", f"{monitor.face_rate:.0f} %")
    table.add_row("valid ROI samples", f"{monitor.n_samples}")
    if len(lum):
        table.add_row("luminance mean/std", f"{np.mean(lum):.0f} / {np.std(lum):.1f}")
    if len(rgb) >= int(8 * cfg.signal.sampling_rate):
        rppg = ippg_heartcam.pos(rgb)
        result = ippg_heartcam.estimate_hr(rppg, fs=cfg.signal.sampling_rate)
        hr = f"{result.hr_bpm:.1f} BPM (SNR {result.snr_db:.1f} dB)" if result.valid else "n/a"
        table.add_row("[bold]measured HR[/]", f"[bold green]{hr}[/]" if result.valid else hr)
    else:
        table.add_row("measured HR", "n/a (not enough samples)")
    console.print(table)


# ----------------------------------------------------------------------
# heartcam demo
# ----------------------------------------------------------------------
@app.command()
def demo() -> None:
    """Synthetic-signal demo: estimate HR from a simulated rPPG (no camera)."""
    console.print(BANNER)
    rng = np.random.default_rng(7)
    fs = 30.0
    duration = 60.0
    t = np.arange(int(fs * duration)) / fs
    true_hr = 72.0
    pulse = np.sin(2 * np.pi * (true_hr / 60.0) * t)
    pulse += 0.25 * np.sin(2 * np.pi * (true_hr / 60.0) * 2 * t + 0.7)
    pulse += 0.3 * rng.standard_normal(len(t))
    pulse += 0.2 * np.sin(2 * np.pi * 0.1 * t)  # respiration-band drift

    rppg = ippg_heartcam.pos_sliding(_synthetic_rgb(pulse, rng), fs=fs)
    result = ippg_heartcam.estimate_hr(rppg, fs=fs)

    table = Table(title="Synthetic demo", show_header=False, box=None)
    table.add_column(style="dim")
    table.add_column()
    table.add_row("ground truth", f"{true_hr:.1f} BPM")
    est = f"{result.hr_bpm:.1f} BPM" if result.valid else "n/a"
    table.add_row("[bold]estimated[/]", f"[bold green]{est}[/]" if result.valid else est)
    table.add_row("SNR", f"{result.snr_db:.1f} dB")
    if result.valid:
        err = abs(result.hr_bpm - true_hr)
        table.add_row("absolute error", f"{err:.2f} BPM")
    console.print(table)


def _synthetic_rgb(pulse: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate per-frame forehead RGB from a pulsatile waveform.

    Physiological colouring: the green channel carries the strongest
    pulsatile component, red moderate, blue weak and inverted.
    """
    n = len(pulse)
    base = np.array([180.0, 150.0, 130.0])
    amps = np.array([0.6, 1.0, -0.4])
    noise = 0.35 * rng.standard_normal((n, 3))
    drift = 2.0 * np.sin(2 * np.pi * 0.05 * np.arange(n) / 30.0)[:, None] * np.ones((1, 3))
    rgb = base[None, :] + pulse[:, None] * amps[None, :] + noise + drift
    return rgb


# ----------------------------------------------------------------------
# heartcam version
# ----------------------------------------------------------------------
@app.command()
def version() -> None:
    """Print the iPPG-HeartCam version."""
    console.print(f"heartcam {ippg_heartcam.__version__}")


if __name__ == "__main__":
    app()
