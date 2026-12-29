"""Orthogonal Procrustes fitting for paired vector spaces.

Given matched anchor vectors, the implementation fits a square orthogonal map
after padding and normalizing both spaces. Fitting uses no gradient steps, but
it is data-dependent. The receiver projection truncates and renormalizes the
bus vector, so the full sender-to-receiver path is not an exact isometry or an
inverse. Results depend on the anchors and do not establish general semantic
compatibility between models.
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np


def _pad_and_normalize(x: np.ndarray, d_bus: int) -> np.ndarray:
    """Zero-pad [N, d] -> [N, d_bus] and normalize rows onto the unit sphere."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim not in (1, 2):
        raise ValueError("Embeddings must be one- or two-dimensional")
    if x.ndim == 1:
        x = x[None, :]
    n, d = x.shape
    if n == 0 or not np.all(np.isfinite(x)):
        raise ValueError("Embeddings must be nonempty and finite")
    if d > d_bus:
        raise ValueError(f"Input dim {d} exceeds bus dim {d_bus}")
    norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    xn = x / norms
    if d == d_bus:
        return xn
    out = np.zeros((n, d_bus), dtype=np.float64)
    out[:, :d] = xn
    return out


@dataclass
class ProcrustesHeterogeneousBridge:
    """
    Closed-form orthogonal Procrustes map fitted to paired anchor rows:
      W* = argmin_{W^T W = I} || A_pad @ W - B_pad ||_F  =  U @ V^T
    where A_pad^T @ B_pad = U @ Sigma @ V^T.

    The fitted bus-space transform is orthogonal. Input rows are normalized,
    and ``bus_to_receiver`` truncates and renormalizes, so end-to-end norms and
    inner products are not guaranteed to be preserved.
    """
    d_sender: int
    d_receiver: int
    d_bus: int
    w_ortho: Optional[np.ndarray] = None
    alignment_cosine: float = 0.0

    @classmethod
    def fit(cls, anchors_sender: np.ndarray, anchors_receiver: np.ndarray, d_bus: Optional[int] = None) -> "ProcrustesHeterogeneousBridge":
        a_raw = np.asarray(anchors_sender, dtype=np.float64)
        b_raw = np.asarray(anchors_receiver, dtype=np.float64)
        if a_raw.ndim != 2 or b_raw.ndim != 2 or a_raw.shape[0] == 0:
            raise ValueError("Anchors must be nonempty 2-D arrays")
        if not np.all(np.isfinite(a_raw)) or not np.all(np.isfinite(b_raw)):
            raise ValueError("Anchors must contain only finite values")
        if a_raw.shape[0] != b_raw.shape[0]:
            raise ValueError("Sender and Receiver anchor counts must match")

        d_a, d_b = a_raw.shape[1], b_raw.shape[1]
        target_bus = d_bus if d_bus is not None else max(d_a, d_b)
        if target_bus % 2 != 0:
            target_bus += 1

        a_pad = _pad_and_normalize(a_raw, target_bus)
        b_pad = _pad_and_normalize(b_raw, target_bus)

        cross_cov = a_pad.T @ b_pad  # [d_bus, d_bus]
        u, _, vt = np.linalg.svd(cross_cov, full_matrices=True)
        w_opt = u @ vt

        aligned = a_pad @ w_opt
        cos_mean = float(np.mean(np.sum(aligned * b_pad, axis=1)))
        return cls(
            d_sender=d_a,
            d_receiver=d_b,
            d_bus=target_bus,
            w_ortho=w_opt,
            alignment_cosine=cos_mean,
        )

    def sender_to_bus(self, h_sender: np.ndarray) -> np.ndarray:
        """Maps sender hidden state(s) onto the aligned normalized shared bus."""
        arr = np.asarray(h_sender, dtype=np.float64)
        single = arr.ndim == 1
        if arr.ndim not in (1, 2) or arr.shape[-1] != self.d_sender:
            raise ValueError(f"Expected sender dimension {self.d_sender}")
        a_pad = _pad_and_normalize(arr, self.d_bus)
        bus = a_pad @ self.w_ortho
        return bus[0] if single else bus

    def bus_to_receiver(self, h_bus: np.ndarray) -> np.ndarray:
        """Truncates bus vector(s) to receiver width and normalizes each row."""
        arr = np.asarray(h_bus, dtype=np.float64)
        single = arr.ndim == 1
        if arr.ndim not in (1, 2) or arr.shape[-1] != self.d_bus:
            raise ValueError(f"Expected bus dimension {self.d_bus}")
        b = arr.reshape(-1, self.d_bus)[:, : self.d_receiver]
        b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
        return b[0] if single else b
