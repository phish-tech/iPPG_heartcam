"""iPPG-HeartCam: camera-based heart rate (rPPG/iPPG) measurement toolkit.

Measures heart rate and HRV from a plain webcam by analysing subtle
colour changes in facial skin video (remote photoplethysmography).

DISCLAIMER: research/education tool, NOT a medical device.
"""

from ippg_heartcam.config import HeartCamConfig
from ippg_heartcam.signal.hr import estimate_hr
from ippg_heartcam.signal.hrv import compute_rmssd, lf_hf_ratio
from ippg_heartcam.signal.pos import pos, pos_sliding

__version__ = "0.1.0"
__all__ = [
    "HeartCamConfig",
    "pos",
    "pos_sliding",
    "estimate_hr",
    "lf_hf_ratio",
    "compute_rmssd",
    "__version__",
]
