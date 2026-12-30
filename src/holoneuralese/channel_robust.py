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
    energy_fallback_margin=None,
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

    ``energy_fallback_margin`` (optional, finite in [0, 1]; disabled by
    default) adds an energy-gated low-SNR fallback. The capsule is first
    decoded jointly and its explained-energy fraction is compared with
    ``min(1, noise_floor + margin)`` where
    ``noise_floor = min(1, K * log2(max(2, M)) / dim)`` estimates the
    selection-overfitting energy fraction of the counting-bound ratio. If the
    fraction is below the threshold, the receiver ranks each role
    independently on the same winsorized vector (the single-role baseline).
    In synthetic AWGN sweeps this recovered single-role accuracy in the
    low-SNR regime where joint cancellation compounds wrong-branch errors and
    preserved joint gains in clean/sparse channels; it is a heuristic switch,
    not noise correction and not a universal low-SNR guarantee. In
    ``benchmarks/adaptive_energy_receiver.py`` the calibration grid selected
    margin 0.15, while held-out validation was nearly flat for 0.10-0.15 and
    0.10-0.12 avoided false fallback at M=256/K=48 AWGN 0 dB; tune and
    validate the margin for other codebooks, weights, and channels.
    """
    from .unitary_hrr import HolographicThoughtCapsule

    if energy_fallback_margin is not None:
        if (isinstance(energy_fallback_margin, bool)
                or not isinstance(energy_fallback_margin, (int, float))
                or not math.isfinite(float(energy_fallback_margin))
                or not 0.0 <= float(energy_fallback_margin) <= 1.0):
            raise ValueError("energy_fallback_margin must be finite and in [0, 1]")
    clean = HolographicThoughtCapsule(dim=capsule.dim, namespace_seed=capsule.namespace_seed)
    clean.psi = winsorize_channel_impulses(capsule.psi, sigma_limit)
    clean.manifest_roles = list(capsule.manifest_roles)
    role_list = list(roles) if roles is not None else list(capsule.manifest_roles)
    if energy_fallback_margin is None:
        if min_cosine is None:
            return clean.decode_all_residual(
                role_list, names, codebook, refine_passes=refine_passes, restarts=restarts
            )
        return clean.decode_all_residual_checked(
            role_list, names, codebook, min_cosine=min_cosine,
            refine_passes=refine_passes, restarts=restarts,
        )

    fallback_margin = float(energy_fallback_margin)
    checked_min = float(min_cosine) if min_cosine is not None else 0.0
    report = clean.decode_all_residual_report(
        role_list, names, codebook,
        min_cosine=checked_min,
        refine_passes=refine_passes,
        restarts=restarts,
        energy_tolerance=0.99,
    )
    names_list = list(names)
    noise_floor = 0.0
    if role_list and names_list:
        noise_floor = min(
            1.0,
            len(role_list) * math.log2(max(2, len(names_list))) / clean.dim,
        )
    threshold = min(1.0, noise_floor + fallback_margin)
    use_single = bool(role_list) and report["explained_energy_fraction"] < threshold
    if not use_single:
        joint = report["decoded"]
        if min_cosine is None:
            return {
                role: (joint[role]["concept"], joint[role]["cosine"])
                for role in role_list
            }
        return joint

    single_out = {}
    for role in role_list:
        items = clean.decode_against_codebook(role, names, codebook)
        if min_cosine is None:
            single_out[role] = items[0] if items else (None, 0.0)
            continue
        name, cos = items[0] if items else (None, 0.0)
        single_out[role] = {
            "concept": name,
            "cosine": float(cos),
            "accepted": bool(abs(cos) >= checked_min),
            "runner_up": items[1][0] if len(items) > 1 else None,
            "runner_up_cosine": float(items[1][1]) if len(items) > 1 else None,
        }
    return single_out
