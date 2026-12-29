"""Robust coordinate-domain mitigation for sparse channel impulses.

MAD-calibrated winsorization is useful only when a channel produces a small
number of extreme coordinate outliers. It is not an AWGN denoiser or an
authentication mechanism. Calibrate the threshold for the intended channel.
"""
import math

import numpy as np


def winsorize_channel_impulses(vector: np.ndarray, sigma_limit: float = 4.0) -> np.ndarray:
    """Clip extreme coordinates using median/MAD scale; return a new float64 vector.

    The operation is robust to sparse high-amplitude impulses. It can remove
    legitimate signal energy when the coordinate distribution is heavy-tailed,
    so use only after validating against clean and diffuse-noise baselines.
    """
    x = np.asarray(vector)
    if x.ndim != 1 or x.size < 4 or x.dtype.kind not in "fiub":
        raise ValueError("vector must be a real one-dimensional array")
    if not np.all(np.isfinite(x)):
        raise ValueError("vector must contain only finite values")
    if not math.isfinite(sigma_limit) or sigma_limit <= 0:
        raise ValueError("sigma_limit must be finite and positive")
    x = x.astype(np.float64, copy=False)
    center = float(np.median(x))
    robust_sigma = 1.4826 * float(np.median(np.abs(x - center)))
    if robust_sigma <= np.finfo(np.float64).eps:
        return x.copy()
    return np.clip(x, center - sigma_limit * robust_sigma,
                   center + sigma_limit * robust_sigma)
