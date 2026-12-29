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


def decode_capsule_robust(
    capsule,
    names,
    codebook,
    roles=None,
    *,
    sigma_limit: float = 4.0,
    refine_passes: int = 0,
    restarts: int = 0,
    min_cosine=None,
):
    """MAD winsorize ``capsule.psi`` then decode all roles jointly.

    This is the receiver-side pipeline measured in
    ``benchmarks/space_joint_receiver.py``: 4-sigma winsorization followed by
    ``decode_all_residual``. On synthetic sparse-impulse and 16-sample-burst
    channels at d=1024/K=48 it reached 1.000 Top-1 in 50/50 trials, versus
    0.967/0.916 for winsorized single-role decoding. It is not a diffuse-noise
    solution: under AWGN 0 dB it gives ~0.85-0.89 vs ~0.73 single-role, and at
    -10 dB the joint decoder is *worse* than single-role decoding. Returns the
    same mapping as ``decode_all_residual`` (or the gated checked mapping when
    ``min_cosine`` is given).
    """
    from .unitary_hrr import HolographicThoughtCapsule

    clean = HolographicThoughtCapsule(dim=capsule.dim, namespace_seed=capsule.namespace_seed)
    clean.psi = winsorize_channel_impulses(capsule.psi, sigma_limit)
    clean.manifest_roles = list(capsule.manifest_roles)
    role_list = list(roles) if roles is not None else list(capsule.manifest_roles)
    if min_cosine is None:
        return clean.decode_all_residual(
            role_list, names, codebook, refine_passes=refine_passes, restarts=restarts
        )
    return clean.decode_all_residual_checked(
        role_list, names, codebook, min_cosine=min_cosine,
        refine_passes=refine_passes, restarts=restarts,
    )
