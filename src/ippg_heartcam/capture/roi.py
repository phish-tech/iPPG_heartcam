"""Forehead ROI sampling with skin-validity checks.

The forehead (top 35 % of the face box, 10 % side inset) is the
canonical iPPG measurement site: thin skin, dense capillaries and
minimal motion relative to other facial regions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ippg_heartcam.config import CaptureQualityConfig

FOREHEAD_HEIGHT_FRACTION = 0.35
FOREHEAD_SIDE_INSET_FRACTION = 0.10


@dataclass(frozen=True)
class ROISample:
    """One forehead ROI observation."""

    r: float
    g: float
    b: float
    luminance: float
    valid: bool

    @property
    def rgb(self) -> tuple[float, float, float]:
        return (self.r, self.g, self.b)


class ForeheadSampler:
    """Extract mean RGB from the forehead region of a detected face."""

    def __init__(self, config: CaptureQualityConfig | None = None) -> None:
        self.config = config or CaptureQualityConfig()

    def forehead_rect(
        self, face_rect: tuple[int, int, int, int], frame_shape: tuple[int, ...]
    ) -> tuple[int, int, int, int] | None:
        """Map a face rect to the forehead rect within frame bounds."""
        x, y, w, h = face_rect
        fh = int(h * FOREHEAD_HEIGHT_FRACTION)
        inset = int(w * FOREHEAD_SIDE_INSET_FRACTION)
        fx = x + inset
        fy = y
        fw = w - 2 * inset
        fh = min(fh, frame_shape[0] - fy)
        if fh <= 1 or fw <= 1:
            return None
        return (fx, fy, fw, fh)

    def sample(self, frame_bgr: np.ndarray, face_rect: tuple[int, int, int, int]) -> ROISample:
        """Sample the forehead ROI mean colour with validity gating."""
        rect = self.forehead_rect(face_rect, frame_bgr.shape)
        if rect is None:
            return ROISample(0.0, 0.0, 0.0, 0.0, valid=False)
        fx, fy, fw, fh = rect
        roi = frame_bgr[fy : fy + fh, fx : fx + fw]
        if roi.size == 0:
            return ROISample(0.0, 0.0, 0.0, 0.0, valid=False)

        b_ch = float(np.mean(roi[:, :, 0]))
        g_ch = float(np.mean(roi[:, :, 1]))
        r_ch = float(np.mean(roi[:, :, 2]))
        luminance = (r_ch + g_ch + b_ch) / 3.0

        # Loose skin-validity gates: reject near-black regions
        # (background/occlusion) and flat responses (solid colour).
        if luminance < self.config.min_luminance:
            return ROISample(r_ch, g_ch, b_ch, luminance, valid=False)
        if float(np.std([r_ch, g_ch, b_ch])) < self.config.min_channel_std:
            return ROISample(r_ch, g_ch, b_ch, luminance, valid=False)
        return ROISample(r_ch, g_ch, b_ch, luminance, valid=True)
