"""Regularized rank-truncated canonical correlation bridge for paired spaces.

Given paired sender/receiver anchors, the bridge fits centered, ridge-regularized
covariances, whitens them, and takes the leading canonical directions up to a
requested rank. Both sender and receiver embeddings are then projected into the
same normalized canonical coordinate bus (zero-padded to ``d_bus``), so cosine
similarity in that bus compares canonical coordinates directly.

This is a library port of the paired-anchor CCA subspace used in
``benchmarks/canonical_cca_subspace_transfer.py`` with two deliberate
differences: dimensions are general (padded to an optional even bus width like
``ProcrustesHeterogeneousBridge``) and an exact ``rank`` plus optional
``shrinkage``/``sample_weight``/``robust`` are explicit fit parameters. It is a
data-dependent fitted map, not a universal cross-model translator.

``fit(..., robust=True)`` iteratively drops anchors with the lowest canonical
sender/receiver cosine and refits on the remaining rows (keeping at least
``rank`` rows), analogous to the Procrustes bridge's trimmed fit. Measured in
``benchmarks/robust_cca_bridge.py`` on synthetic poisoned anchors.
"""
from dataclasses import dataclass
import math
from typing import Optional
import numpy as np

from .procrustes_bridge import _pad_and_normalize, _relative_sample_weights


def _validate_rank(rank, max_rank: int) -> int:
    if type(rank) is not int or not 1 <= rank <= max_rank:
        raise ValueError(f"rank must be an integer in [1, {max_rank}]")
    return rank


def _validate_shrinkage(shrinkage) -> float:
    if isinstance(shrinkage, bool) or not isinstance(shrinkage, (int, float)):
        raise ValueError("shrinkage must be finite and nonnegative")
    try:
        numeric = float(shrinkage)
    except (OverflowError, TypeError, ValueError):
        raise ValueError("shrinkage must be finite and nonnegative") from None
    if not math.isfinite(numeric) or numeric < 0.0:
        raise ValueError("shrinkage must be finite and nonnegative")
    return numeric


def _validate_sample_weight(sample_weight, n: int):
    if sample_weight is None:
        return None
    weights = np.asarray(sample_weight, dtype=np.float64)
    if (
        weights.ndim != 1
        or weights.shape[0] != n
        or not np.all(np.isfinite(weights))
        or np.any(weights <= 0.0)
    ):
        raise ValueError(
            "sample_weight must contain positive finite weights matching anchors"
        )
    return weights


def _validate_trim_fraction(trim_fraction) -> float:
    if isinstance(trim_fraction, bool) or not isinstance(
        trim_fraction, (int, float)
    ):
        raise ValueError("trim_fraction must be finite and in [0, 1)")
    try:
        numeric = float(trim_fraction)
    except (OverflowError, TypeError, ValueError):
        raise ValueError("trim_fraction must be finite and in [0, 1)") from None
    if not math.isfinite(numeric) or not 0.0 <= numeric < 1.0:
        raise ValueError("trim_fraction must be finite and in [0, 1)")
    return numeric


def _validate_trim_iters(trim_iters) -> int:
    if type(trim_iters) is not int or trim_iters < 0:
        raise ValueError("trim_iters must be a nonnegative integer")
    return trim_iters


def _symmetric_power(matrix: np.ndarray, exponent: float) -> np.ndarray:
    symmetric = (matrix + matrix.T) * 0.5
    if not np.all(np.isfinite(symmetric)):
        raise ValueError("regularized covariance is not finite")
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    if not np.all(np.isfinite(eigenvalues)) or np.min(eigenvalues) <= 0.0:
        raise ValueError("regularized covariance is not positive definite")
    return (eigenvectors * np.power(eigenvalues, exponent)[None, :]) @ eigenvectors.T


@dataclass
class CCAHeterogeneousBridge:
    """Rank-truncated regularized CCA map between padded sender/receiver spaces.

    ``sender_to_bus`` and ``receiver_to_bus`` both return unit-norm vectors in
    the same ``d_bus``-dimensional canonical coordinate space: the first
    ``rank`` coordinates are canonical projections and the rest are zero.
    Cosines between the two buses compare those canonical projections. The
    map is fitted from paired anchors only and is sensitive to anchor quality,
    rank and shrinkage.
    """

    d_sender: int
    d_receiver: int
    d_bus: int
    rank: int
    source_basis: Optional[np.ndarray] = None
    target_basis: Optional[np.ndarray] = None
    source_mean: Optional[np.ndarray] = None
    target_mean: Optional[np.ndarray] = None
    canonical_correlations: Optional[np.ndarray] = None
    shrinkage: float = 0.05
    robust: bool = False
    inlier_fraction: float = 1.0

    @classmethod
    def _fit_core(
        cls,
        a_pad: np.ndarray,
        b_pad: np.ndarray,
        weights,
        rank: int,
        target_bus: int,
        shrinkage: float,
    ):
        count = a_pad.shape[0]
        if weights is None:
            total = float(count)
            source_mean = a_pad.mean(axis=0)
            target_mean = b_pad.mean(axis=0)
            a_centered = a_pad - source_mean
            b_centered = b_pad - target_mean
            source_cov = (a_centered.T @ a_centered) / total
            target_cov = (b_centered.T @ b_centered) / total
            cross_cov = (a_centered.T @ b_centered) / total
        else:
            weights = _relative_sample_weights(weights)
            total = float(np.sum(weights))
            source_mean = (weights @ a_pad) / total
            target_mean = (weights @ b_pad) / total
            a_centered = a_pad - source_mean
            b_centered = b_pad - target_mean
            a_weighted = a_centered * weights[:, None]
            b_weighted = b_centered * weights[:, None]
            source_cov = (a_weighted.T @ a_centered) / total
            target_cov = (b_weighted.T @ b_centered) / total
            cross_cov = (a_weighted.T @ b_centered) / total

        source_scale = float(np.trace(source_cov) / target_bus)
        target_scale = float(np.trace(target_cov) / target_bus)
        if (
            not math.isfinite(source_scale)
            or not math.isfinite(target_scale)
            or source_scale <= 0.0
            or target_scale <= 0.0
        ):
            raise ValueError("anchors must have positive finite variance")
        source_reg = source_cov + shrinkage * source_scale * np.eye(target_bus)
        target_reg = target_cov + shrinkage * target_scale * np.eye(target_bus)
        source_inv_sqrt = _symmetric_power(source_reg, -0.5)
        target_inv_sqrt = _symmetric_power(target_reg, -0.5)
        whitened_cross = source_inv_sqrt @ cross_cov @ target_inv_sqrt
        source_u, canonical_correlations, target_vt = np.linalg.svd(
            whitened_cross, full_matrices=False
        )
        source_basis = source_inv_sqrt @ source_u[:, :rank]
        target_basis = target_inv_sqrt @ target_vt.T[:, :rank]
        return {
            "source_basis": source_basis,
            "target_basis": target_basis,
            "source_mean": source_mean,
            "target_mean": target_mean,
            "canonical_correlations": canonical_correlations,
        }

    @staticmethod
    def _project_padded(
        padded: np.ndarray,
        mean: np.ndarray,
        basis: np.ndarray,
        rank: int,
        target_bus: int,
    ) -> np.ndarray:
        canonical = (padded - mean) @ basis
        out = np.zeros((padded.shape[0], target_bus), dtype=np.float64)
        out[:, :rank] = canonical
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / (norms + 1e-15)

    @classmethod
    def fit(
        cls,
        anchors_sender: np.ndarray,
        anchors_receiver: np.ndarray,
        d_bus: Optional[int] = None,
        *,
        rank: Optional[int] = None,
        shrinkage: float = 0.05,
        sample_weight=None,
        robust: bool = False,
        trim_fraction: float = 0.25,
        trim_iters: int = 4,
    ) -> "CCAHeterogeneousBridge":
        """Fit a regularized CCA bridge on paired anchor rows.

        Anchor rows are zero-padded to ``d_bus`` (default ``max(d_a, d_b)``
        rounded up to even) and normalized like the Procrustes bridge, then
        centered. Covariances are averaged over the anchor weight sum (``n``
        for uniform weights) and regularized with
        ``shrinkage * trace(cov) / d_bus * I``; ``shrinkage`` must be finite
        nonnegative. ``rank`` must lie in ``[1, min(n, d_sender,
        d_receiver)]`` and defaults to that maximum. ``sample_weight`` accepts
        optional positive finite per-anchor weights matching the anchor rows;
        uniform weights reproduce the unweighted fit.

        With ``robust=True``, each of ``trim_iters`` passes ranks anchors by
        residual ``1 - <sender_bus, receiver_bus>`` and refits on the best
        ``1 - trim_fraction`` fraction (or at least ``rank`` anchors). Outlier
        selection is unweighted; sample weights are subset to kept rows.
        ``trim_fraction`` must be finite in ``[0, 1)`` and ``trim_iters`` a
        nonnegative integer; ``robust=False`` leaves behavior unchanged.
        """
        a_raw = np.asarray(anchors_sender, dtype=np.float64)
        b_raw = np.asarray(anchors_receiver, dtype=np.float64)
        if (
            a_raw.ndim != 2
            or b_raw.ndim != 2
            or a_raw.shape[0] == 0
            or b_raw.shape[0] == 0
        ):
            raise ValueError("Anchors must be nonempty 2-D arrays")
        if not np.all(np.isfinite(a_raw)) or not np.all(np.isfinite(b_raw)):
            raise ValueError("Anchors must contain only finite values")
        if a_raw.shape[0] != b_raw.shape[0]:
            raise ValueError("Sender and Receiver anchor counts must match")
        if a_raw.shape[1] < 1 or b_raw.shape[1] < 1:
            raise ValueError("Anchor dimensions must be positive")
        if d_bus is not None and (type(d_bus) is not int or d_bus < 1):
            raise ValueError("d_bus must be a positive integer or None")
        if not isinstance(robust, bool):
            raise ValueError("robust must be a bool")
        trim_fraction = _validate_trim_fraction(trim_fraction)
        trim_iters = _validate_trim_iters(trim_iters)

        d_a, d_b = a_raw.shape[1], b_raw.shape[1]
        target_bus = d_bus if d_bus is not None else max(d_a, d_b)
        if target_bus % 2 != 0:
            target_bus += 1
        if d_a > target_bus or d_b > target_bus:
            raise ValueError("Input dim exceeds bus dim")
        shrinkage = _validate_shrinkage(shrinkage)
        n = a_raw.shape[0]
        max_rank = min(n, d_a, d_b, target_bus)
        rank = max_rank if rank is None else _validate_rank(rank, max_rank)
        weights = _validate_sample_weight(sample_weight, n)

        a_pad = _pad_and_normalize(a_raw, target_bus)
        b_pad = _pad_and_normalize(b_raw, target_bus)
        fitted = cls._fit_core(
            a_pad, b_pad, weights, rank, target_bus, shrinkage
        )
        inlier_fraction = 1.0
        if robust and trim_fraction > 0.0 and trim_iters > 0 and n > 1:
            keep = np.ones(n, dtype=bool)
            min_keep = min(n, max(1, rank))
            for _ in range(trim_iters):
                sender_bus = cls._project_padded(
                    a_pad, fitted["source_mean"], fitted["source_basis"],
                    rank, target_bus,
                )
                receiver_bus = cls._project_padded(
                    b_pad, fitted["target_mean"], fitted["target_basis"],
                    rank, target_bus,
                )
                residual = 1.0 - np.sum(sender_bus * receiver_bus, axis=1)
                n_keep = max(
                    min_keep,
                    int(math.ceil((1.0 - trim_fraction) * n)),
                )
                n_keep = min(n_keep, n)
                if n_keep >= n:
                    keep[:] = True
                else:
                    ix = np.argpartition(residual, n_keep - 1)[:n_keep]
                    keep[:] = False
                    keep[ix] = True
                subset_weights = (
                    None if weights is None else weights[keep]
                )
                fitted = cls._fit_core(
                    a_pad[keep], b_pad[keep], subset_weights,
                    rank, target_bus, shrinkage,
                )
            inlier_fraction = float(np.mean(keep))
        return cls(
            d_sender=d_a,
            d_receiver=d_b,
            d_bus=target_bus,
            rank=rank,
            source_basis=fitted["source_basis"],
            target_basis=fitted["target_basis"],
            source_mean=fitted["source_mean"],
            target_mean=fitted["target_mean"],
            canonical_correlations=fitted["canonical_correlations"],
            shrinkage=shrinkage,
            robust=bool(robust),
            inlier_fraction=inlier_fraction,
        )

    def _project(
        self,
        values: np.ndarray,
        *,
        expected_dim: int,
        mean: Optional[np.ndarray],
        basis: Optional[np.ndarray],
        label: str,
    ) -> np.ndarray:
        if mean is None or basis is None:
            raise ValueError("bridge must be fitted before use")
        arr = np.asarray(values, dtype=np.float64)
        single = arr.ndim == 1
        if arr.ndim not in (1, 2) or arr.shape[-1] != expected_dim:
            raise ValueError(f"Expected {label} dimension {expected_dim}")
        padded = _pad_and_normalize(arr, self.d_bus)
        out = self._project_padded(
            padded, mean, basis, self.rank, self.d_bus
        )
        return out[0] if single else out

    def sender_to_bus(self, h_sender: np.ndarray) -> np.ndarray:
        """Project sender vector(s) onto the rank-truncated canonical bus."""
        return self._project(
            h_sender,
            expected_dim=self.d_sender,
            mean=self.source_mean,
            basis=self.source_basis,
            label="sender",
        )

    def receiver_to_bus(self, h_receiver: np.ndarray) -> np.ndarray:
        """Project receiver vector(s) onto the same canonical bus."""
        return self._project(
            h_receiver,
            expected_dim=self.d_receiver,
            mean=self.target_mean,
            basis=self.target_basis,
            label="receiver",
        )
