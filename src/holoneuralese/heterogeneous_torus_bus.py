"""
HoloNeuralese v2.0.0 — Universal Heterogeneous Unitary Torus Bus (`d_A != d_B -> U(D_bus)`).

Connects heterogeneous LLM architectures (e.g., Qwen2.5 896-D, SmolLM2 576-D, Llama-3 2048-D)
onto a single shared power-of-two Unitary Fourier Torus U(D_bus) via Stiefel Semi-Isometries
learned by Orthogonal Procrustes alignment + exact Fourier phase projection, enabling cross-family
Byzantine Riemannian Swarm Consensus and shared-key authenticated `ntp1-keyed://` thought exchange (legacy `ntp1-zk://` accepted).
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple
import numpy as np

from .swarm_consensus import RiemannianSwarmConsensus, SwarmConsensusResult, project_to_unitary_torus
from .unitary_hrr import cosine_similarity


class UniversalTorusBus:
    """
    Shared D_bus-dimensional Unitary Fourier Torus bus across heterogeneous agent dimensions.
    """

    def __init__(self, bus_dim: int = 256):
        if type(bus_dim) is not int or bus_dim < 4 or bus_dim % 2 != 0:
            raise ValueError("bus_dim must be an even integer >= 4")
        self.bus_dim = bus_dim
        self._encoders: Dict[str, np.ndarray] = {}  # agent_family -> [bus_dim, d_m]
        self._decoders: Dict[str, np.ndarray] = {}  # agent_family -> [d_m, bus_dim]

    def register_model_family(
        self, family_name: str, anchor_states: np.ndarray, bus_targets: np.ndarray
    ) -> float:
        """
        Fits an orthogonal/ridge Stiefel bridge mapping `anchor_states [N, d_m]` <-> `bus_targets [N, bus_dim]`
        via SVD Orthogonal Procrustes on zero-padded / truncated Stiefel coordinates.
        Returns alignment cosine on training anchors.
        """
        x = np.asarray(anchor_states, dtype=np.float64)
        y = np.asarray(bus_targets, dtype=np.float64)
        if x.ndim != 2 or y.ndim != 2 or x.shape[0] == 0 or x.shape[0] != y.shape[0]:
            raise ValueError("Anchor states and bus targets must be nonempty 2-D arrays with equal rows")
        if x.shape[1] > self.bus_dim or y.shape[1] != self.bus_dim:
            raise ValueError("Model dimension must not exceed bus_dim and targets must match bus_dim")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError("Anchors must contain only finite values")
        if np.any(np.linalg.norm(x, axis=-1) < 1e-12) or np.any(np.linalg.norm(y, axis=-1) < 1e-12):
            raise ValueError("Anchors must have nonzero norms")
        x = x / np.linalg.norm(x, axis=-1, keepdims=True)
        y = y / np.linalg.norm(y, axis=-1, keepdims=True)

        # Solve regularized map W_enc: R^{d_m} -> R^{bus_dim} via SVD Procrustes when d_m <= bus_dim
        # M = Y^T X in R^{bus_dim x d_m}; thin SVD M = U S V^T => W_enc = U V^T has orthonormal columns!
        m_cross = y.T @ x  # [bus_dim, d_m]
        u, _, vt = np.linalg.svd(m_cross, full_matrices=False)
        w_enc = u @ vt  # [bus_dim, d_m] semi-orthogonal!
        self._encoders[family_name] = w_enc
        self._decoders[family_name] = w_enc.T

        mapped = x @ w_enc.T
        cos = float(np.mean([cosine_similarity(mapped[i], y[i]) for i in range(x.shape[0])]))
        return cos

    def lift_to_torus(self, family_name: str, hidden_state: np.ndarray) -> np.ndarray:
        w_enc = self._encoders[family_name]
        hidden = np.asarray(hidden_state, dtype=np.float64)
        if hidden.ndim != 1 or hidden.shape[0] != w_enc.shape[1] or not np.all(np.isfinite(hidden)):
            raise ValueError("Hidden state has invalid shape or values")
        raw_bus = w_enc @ hidden
        u_bus, _ = project_to_unitary_torus(raw_bus)
        return u_bus

    def project_to_family(self, family_name: str, bus_vector: np.ndarray) -> np.ndarray:
        w_dec = self._decoders[family_name]
        bus = np.asarray(bus_vector, dtype=np.float64)
        if bus.ndim != 1 or bus.shape[0] != self.bus_dim or not np.all(np.isfinite(bus)):
            raise ValueError("Bus vector has invalid shape or values")
        return w_dec @ bus

    def heterogeneous_byzantine_consensus(
        self, packets: Sequence[Tuple[str, np.ndarray]]
    ) -> SwarmConsensusResult:
        """
        Aggregates thoughts from heterogeneous model families on the Universal Unitary Torus,
        isolating Byzantine poisoned agents regardless of their native dimensionality!
        """
        lifted = [self.lift_to_torus(fam, vec) for fam, vec in packets]
        engine = RiemannianSwarmConsensus(weiszfeld_iters=25, mad_z_threshold=2.8)
        return engine.aggregate(lifted)
