"""Robust coordinate-domain mitigation for sparse channel impulses.

MAD-calibrated winsorization is useful only when a channel produces a small
number of extreme coordinate outliers. It is not an AWGN denoiser or an
authentication mechanism. Calibrate the threshold for the intended channel.
"""
import math

import numpy as np


def _positive_finite(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be finite and positive")
    try:
        numeric = float(value)
    except (OverflowError, TypeError, ValueError):
        raise ValueError(f"{name} must be finite and positive") from None
    if not math.isfinite(numeric) or numeric <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return numeric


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
    sigma_limit = _positive_finite(sigma_limit, "sigma_limit")
    x = x.astype(np.float64, copy=False)
    center = float(np.median(x))
    robust_sigma = 1.4826 * float(np.median(np.abs(x - center)))
    if robust_sigma <= np.finfo(np.float64).eps:
        return x.copy()
    return np.clip(x, center - sigma_limit * robust_sigma,
                   center + sigma_limit * robust_sigma)


def validate_energy_fallback_margin(margin) -> None:
    """Validate an optional energy-fallback margin (None or finite in [0, 1])."""
    if margin is not None:
        if isinstance(margin, bool) or not isinstance(margin, (int, float)):
            raise ValueError("energy_fallback_margin must be finite and in [0, 1]")
        try:
            numeric = float(margin)
        except (OverflowError, TypeError, ValueError):
            raise ValueError(
                "energy_fallback_margin must be finite and in [0, 1]"
            ) from None
        if not math.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
            raise ValueError("energy_fallback_margin must be finite and in [0, 1]")


def decode_roles_with_energy_fallback(
    capsule,
    names,
    codebook,
    roles,
    *,
    min_cosine: float = 0.5,
    refine_passes: int = 0,
    restarts: int = 0,
    energy_fallback_margin=None,
):
    """Decode checked roles with the optional energy-gated single-role fallback.

    Returns ``(checked, explained_energy_fraction, used_single_role_fallback)``.
    The capsule must already be winsorized/prepared by the caller. When the
    margin is set and the joint decode's explained-energy fraction is below
    ``min(1, K*log2(max(2,M))/dim + margin)``, every role is ranked
    independently on the same capsule vector; ``explained_energy_fraction`` is
    then recomputed for the returned single-role concepts. This helper is
    shared by the robust receiver and the CLI/MCP decode-all paths so the gate
    behaves identically across interfaces.
    """
    validate_energy_fallback_margin(energy_fallback_margin)
    role_list = list(roles)
    names_list = list(names)
    checked = capsule.decode_all_residual_checked(
        role_list, names_list, codebook,
        min_cosine=min_cosine, refine_passes=refine_passes, restarts=restarts,
    )
    energy = 0.0
    if role_list and all(checked[r]["concept"] is not None for r in role_list):
        energy = capsule.explained_energy_fraction(
            role_list, names_list, codebook,
            [checked[r]["concept"] for r in role_list],
        )
    if energy_fallback_margin is None:
        return checked, float(energy), False
    noise_floor = 0.0
    if role_list and names_list:
        noise_floor = min(
            1.0,
            len(role_list) * math.log2(max(2, len(names_list))) / capsule.dim,
        )
    threshold = min(1.0, noise_floor + float(energy_fallback_margin))
    if not role_list or float(energy) >= threshold:
        return checked, float(energy), False
    checked_min = float(min_cosine)
    single = {}
    for role in role_list:
        items = capsule.decode_against_codebook(role, names_list, codebook)
        name, cos = items[0] if items else (None, 0.0)
        single[role] = {
            "concept": name,
            "cosine": float(cos),
            "accepted": bool(abs(cos) >= checked_min),
            "runner_up": items[1][0] if len(items) > 1 else None,
            "runner_up_cosine": float(items[1][1]) if len(items) > 1 else None,
        }
    energy = 0.0
    if role_list and all(single[r]["concept"] is not None for r in role_list):
        energy = capsule.explained_energy_fraction(
            role_list, names_list, codebook,
            [single[r]["concept"] for r in role_list],
        )
    return single, float(energy), True


def _validate_auto_gap_factor(value) -> float:
    return _positive_finite(value, "auto_gap_factor")


def _validate_polarities(polarities, count: int):
    if polarities is None:
        return None
    if not isinstance(polarities, (list, tuple)) or len(polarities) != count:
        raise ValueError("polarities must match the number of capsules")
    out = []
    for value in polarities:
        if type(value) is not int or value not in (-1, 1):
            raise ValueError("polarities entries must be 1 or -1")
        out.append(value)
    return out


def combine_diverse_capsules(
    capsules,
    method: str = "mean",
    *,
    winsorize_each_sigma=None,
    auto_gap_factor: float = 8.0,
    polarities=None,
):
    """Combine independently received capsule copies coordinate-wise.

    Parameters
    ----------
    capsules:
        One or more decoded ``HolographicThoughtCapsule`` copies with matching
        ``dim``, ``namespace_seed`` and ``manifest_roles`` (for example copies
        of one transmitted capsule received over independent channel uses).
    method:
        ``"mean"`` averages coordinates; ``"median"`` takes the coordinate-wise
        median, which rejects sparse outliers/bursts when fewer than half the
        copies are corrupted at that coordinate; ``"auto"`` (for >= 3 copies)
        chooses per coordinate between median and mean. It computes sorted
        coordinate gaps across copies and uses median where the largest gap
        exceeds ``auto_gap_factor * median(all gaps)``, otherwise mean. This
        keeps mean's lower variance on Gaussian noise while using median at
        detected outlier coordinates.
    winsorize_each_sigma:
        Optional MAD winsorization threshold applied to each copy before
        combining (e.g. 4.0). ``None`` combines raw received vectors.
    auto_gap_factor:
        Gap-ratio threshold for ``method="auto"`` (default 8.0). Must be finite
        and positive; tuning it changes the false-median rate on Gaussian noise.
    polarities:
        Optional sequence of 1/-1 per capsule (for example from decoded NTP1
        metadata ``pol``). Required for ``method="polarity_mean"``, which uses
        positive weights summing to one with zero signed sum (positive weights
        ``1/(2*n_positive)`` and negative ``1/(2*n_negative)``) so a common-mode
        additive component cancels exactly when both signs are present (uniform
        weights otherwise). Mixed polarities are rejected with ``method="auto"``
        because gap-based median selection is not common-mode aware.

    Returns a new capsule whose ``psi`` is the combined vector and whose
    metadata comes from the first copy. Does not mutate inputs.
    """
    from .unitary_hrr import HolographicThoughtCapsule

    caps = list(capsules)
    if not caps:
        raise ValueError("capsules must be nonempty")
    if method not in ("mean", "median", "auto", "polarity_mean"):
        raise ValueError(
            "method must be 'mean', 'median', 'auto', or 'polarity_mean'"
        )
    auto_gap_factor = _validate_auto_gap_factor(auto_gap_factor)
    polarities = _validate_polarities(polarities, len(caps))
    if method == "polarity_mean" and polarities is None:
        raise ValueError("polarity_mean requires polarities")
    if (
        method == "auto"
        and polarities is not None
        and len(set(polarities)) > 1
    ):
        raise ValueError(
            "auto is not polarity-aware for mixed polarities; "
            "use method='polarity_mean' or 'mean'"
        )
    first = caps[0]
    if not isinstance(first, HolographicThoughtCapsule):
        raise ValueError("capsules must contain HolographicThoughtCapsule objects")
    dim = first.dim
    seed = first.namespace_seed
    roles = list(first.manifest_roles)
    rows = []
    for cap in caps:
        if not isinstance(cap, HolographicThoughtCapsule):
            raise ValueError("capsules must contain HolographicThoughtCapsule objects")
        if (cap.dim != dim or cap.namespace_seed != seed
                or list(cap.manifest_roles) != roles):
            raise ValueError("capsules must have matching dim, namespace_seed, and manifest_roles")
        psi = np.asarray(cap.psi, dtype=np.float64)
        if winsorize_each_sigma is not None:
            psi = winsorize_channel_impulses(psi, winsorize_each_sigma)
        rows.append(psi)
    stacked = np.vstack(rows)
    if method == "mean":
        combined = np.mean(stacked, axis=0)
    elif method == "median":
        combined = np.median(stacked, axis=0)
    elif method == "polarity_mean":
        positives = sum(1 for value in polarities if value == 1)
        negatives = len(polarities) - positives
        if positives and negatives:
            w_pos = 1.0 / (2.0 * positives)
            w_neg = 1.0 / (2.0 * negatives)
            weights = np.asarray(
                [w_pos if value == 1 else w_neg for value in polarities],
                dtype=np.float64,
            )
        else:
            weights = np.full(len(polarities), 1.0 / len(polarities))
        combined = weights @ stacked
    else:
        mean = np.mean(stacked, axis=0)
        if stacked.shape[0] < 3:
            combined = mean
        else:
            median = np.median(stacked, axis=0)
            sorted_vals = np.sort(stacked, axis=0)
            gaps = np.diff(sorted_vals, axis=0)
            typical_gap = float(np.median(gaps))
            max_gap = np.max(gaps, axis=0)
            if not np.isfinite(typical_gap) or typical_gap <= 0.0:
                outlier_coords = max_gap > 0.0
            else:
                outlier_coords = max_gap > auto_gap_factor * typical_gap
            combined = np.where(outlier_coords, median, mean)
    out = HolographicThoughtCapsule(dim=dim, namespace_seed=seed)
    out.psi = combined
    out.manifest_roles = roles
    return out


def decode_capsule_diverse(
    capsules,
    names,
    codebook,
    roles=None,
    *,
    method: str = "mean",
    winsorize_each_sigma=4.0,
    refine_passes: int = 0,
    restarts: int = 0,
    min_cosine=None,
    energy_fallback_margin=None,
    auto_gap_factor: float = 8.0,
    polarities=None,
):
    """Combine diverse capsule copies then jointly decode all roles.

    A repetition-diversity receiver for low-bit quantized capsules: each copy
    is independently received, optionally winsorized, combined coordinate-wise
    (``mean``, ``median``, hybrid ``auto``, or ``polarity_mean`` with
    ``polarities``), and passed to the joint residual decoder (with the
    optional energy fallback). Defaults to per-copy 4-sigma winsorization;
    pass ``winsorize_each_sigma=None`` to disable. Returns the same mapping as
    ``decode_all_residual`` when ``min_cosine`` is None (or checked mapping
    when given), following ``decode_capsule_robust``'s conventions.
    """
    combined = combine_diverse_capsules(
        capsules, method=method, winsorize_each_sigma=winsorize_each_sigma,
        auto_gap_factor=auto_gap_factor, polarities=polarities,
    )
    role_list = list(roles) if roles is not None else list(combined.manifest_roles)
    if min_cosine is None and energy_fallback_margin is None:
        return combined.decode_all_residual(
            role_list, names, codebook,
            refine_passes=refine_passes, restarts=restarts,
        )
    checked_min = float(min_cosine) if min_cosine is not None else 0.0
    checked, _energy, _used = decode_roles_with_energy_fallback(
        combined, names, codebook, role_list,
        min_cosine=checked_min, refine_passes=refine_passes,
        restarts=restarts, energy_fallback_margin=energy_fallback_margin,
    )
    if min_cosine is None:
        return {
            role: (checked[role]["concept"], checked[role]["cosine"])
            for role in role_list
        }
    return checked


def combine_diversity_frames(
    frames,
    method: str = "mean",
    *,
    winsorize_each_sigma=None,
    auto_gap_factor: float = 8.0,
):
    """Combine ``(capsule, metadata)`` pairs from decoded diversity frames.

    Extracts ``meta["pol"]`` (default 1) from each pair and delegates to
    ``combine_diverse_capsules`` with the recorded polarities, so
    ``method="polarity_mean"`` balances alternating-polarity copies and
    ``method="auto"`` fails closed on mixed polarities. Each item must be a
    2-tuple/list ``(HolographicThoughtCapsule, metadata_dict)``; invalid
    metadata polarity raises ``ValueError``.
    """
    from .unitary_hrr import HolographicThoughtCapsule

    if not isinstance(frames, (list, tuple)) or not frames:
        raise ValueError("frames must be a nonempty list or tuple")
    capsules = []
    polarities = []
    for item in frames:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("each frame must be (capsule, metadata)")
        cap, meta = item
        if not isinstance(cap, HolographicThoughtCapsule):
            raise ValueError("frame capsule must be a HolographicThoughtCapsule")
        if not isinstance(meta, dict):
            raise ValueError("frame metadata must be a dict")
        pol = meta.get("pol", 1)
        if type(pol) is not int or pol not in (-1, 1):
            raise ValueError("frame metadata pol must be 1 or -1")
        capsules.append(cap)
        polarities.append(pol)
    if method == "auto" and len(set(polarities)) > 1:
        raise ValueError(
            "auto is not polarity-aware for mixed polarities; "
            "use method='polarity_mean' or 'mean'"
        )
    return combine_diverse_capsules(
        capsules, method=method,
        winsorize_each_sigma=winsorize_each_sigma,
        auto_gap_factor=auto_gap_factor,
        polarities=polarities,
    )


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

    validate_energy_fallback_margin(energy_fallback_margin)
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

    checked_min = float(min_cosine) if min_cosine is not None else 0.0
    checked, _energy, _used_fallback = decode_roles_with_energy_fallback(
        clean, names, codebook, role_list,
        min_cosine=checked_min, refine_passes=refine_passes,
        restarts=restarts, energy_fallback_margin=energy_fallback_margin,
    )
    if min_cosine is None:
        return {
            role: (checked[role]["concept"], checked[role]["cosine"])
            for role in role_list
        }
    return checked
