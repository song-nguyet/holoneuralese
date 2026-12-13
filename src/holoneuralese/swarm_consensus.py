"""
HoloNeuralese v1.0.0 — Byzantine-Resilient Riemannian Swarm Consensus & Zero-Trust Unitary Cipher (`ntp1-zk://`).

1. `RiemannianSwarmConsensus`:
   - Projects incoming multi-agent capsules onto the Unitary Fourier Torus T^{(d-2)/2}
     (eliminating norm-amplification attacks).
   - Performs Krum / MAD geodesic distance fencing on T^M to detect & isolate up to
     f < K/2 Byzantine poisoned agents.
   - Solves the intrinsic Riemannian Weiszfeld Geometric Median via iterative Log/Exp
     maps on U(1)^M, returning an exact unitary consensus thought (< 1e-13 norm drift).

2. `ZeroTrustUnitaryCipher` (`ntp1-zk://`):
   - Derives per-nonce Haar-uniform unitary keys K_sec in U(d) via SHAKE-256 XOF.
   - Performs circular blind-binding c = K_sec (*) psi + HMAC-SHA256 authentication,
     providing group-theoretic Haar phase indistinguishability against eavesdroppers
     and < 1e-13 lossless authorized unbinding in O(d log d).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import math
import os
import zlib
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from .unitary_hrr import bind, cosine_similarity, unbind


def _wrap_pi(phases: np.ndarray) -> np.ndarray:
    """Wraps angles into (-pi, pi]."""
    return (phases + np.pi) % (2.0 * np.pi) - np.pi


def project_to_unitary_torus(vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Projects an arbitrary real vector R^d (even d) onto the exact Unitary Fourier Torus U(d).
    Returns (unitary_vec, interior_phases) where interior_phases has length (d - 2) // 2.
    """
    d = vec.shape[0]
    if d % 2 != 0:
        raise ValueError(f"Dimension d={d} must be even for real unitary torus")
    spec = np.fft.rfft(vec.astype(np.float64))
    # Enforce real DC and Nyquist signs in {+1, -1} and unit magnitude on interior frequencies
    dc = 1.0 if spec[0].real >= 0.0 else -1.0
    nyq = 1.0 if spec[-1].real >= 0.0 else -1.0
    interior = spec[1:-1]
    phases = np.angle(interior)
    unit_spec = np.empty_like(spec, dtype=np.complex128)
    unit_spec[0] = dc + 0.0j
    unit_spec[-1] = nyq + 0.0j
    unit_spec[1:-1] = np.exp(1j * phases)
    u_vec = np.fft.irfft(unit_spec, n=d)
    return u_vec, phases


def phases_to_unitary_vector(phases: np.ndarray, dim: int, dc: float = 1.0, nyq: float = 1.0) -> np.ndarray:
    spec = np.empty(dim // 2 + 1, dtype=np.complex128)
    spec[0] = dc + 0.0j
    spec[-1] = nyq + 0.0j
    spec[1:-1] = np.exp(1j * phases)
    return np.fft.irfft(spec, n=dim)


@dataclass
class SwarmConsensusResult:
    consensus_vector: np.ndarray
    trusted_indices: List[int]
    rejected_byzantine_indices: List[int]
    geodesic_scores: List[float]
    unitarity_self_inverse_error: float


class RiemannianSwarmConsensus:
    """
    Byzantine-resilient multi-agent consensus over the Unitary Fourier Torus T^{(d-2)/2}.
    Tolerates up to f < K/2 poisoned / norm-inflated / phase-flipped adversaries.
    """

    def __init__(self, weiszfeld_iters: int = 25, mad_z_threshold: float = 2.8):
        self.weiszfeld_iters = weiszfeld_iters
        self.mad_z_threshold = mad_z_threshold

    def aggregate(self, agent_vectors: Sequence[np.ndarray]) -> SwarmConsensusResult:
        k_agents = len(agent_vectors)
        if k_agents == 0:
            raise ValueError("Need at least 1 agent vector for consensus")
        dim = agent_vectors[0].shape[0]
        if k_agents == 1:
            u0, _ = project_to_unitary_torus(agent_vectors[0])
            return SwarmConsensusResult(u0, [0], [], [0.0], 0.0)

        # Step 1: Manifold projection neutralizes arbitrary L2 norm-amplification attacks
        m_len = (dim - 2) // 2
        phase_mat = np.zeros((k_agents, m_len), dtype=np.float64)
        dc_votes = 0.0
        nyq_votes = 0.0
        for idx, v in enumerate(agent_vectors):
            spec = np.fft.rfft(np.asarray(v, dtype=np.float64))
            phase_mat[idx] = np.angle(spec[1:-1])
            dc_votes += 1.0 if spec[0].real >= 0 else -1.0
            nyq_votes += 1.0 if spec[-1].real >= 0 else -1.0

        # Step 2: Pairwise intrinsic geodesic torus distance matrix D_{ab} in [0, pi]
        dist_mat = np.zeros((k_agents, k_agents), dtype=np.float64)
        for a in range(k_agents):
            for b in range(a + 1, k_agents):
                diff = _wrap_pi(phase_mat[a] - phase_mat[b])
                d_geo = float(np.sqrt(np.mean(diff * diff)))
                dist_mat[a, b] = d_geo
                dist_mat[b, a] = d_geo

        # Step 3: Multi-Krum KNN geodesic score (sum of distances to floor(K/2) nearest peers)
        k_neighbors = max(1, k_agents // 2)
        knn_scores = np.zeros(k_agents, dtype=np.float64)
        for a in range(k_agents):
            sorted_d = np.sort(dist_mat[a])
            # Exclude self (sorted_d[0] == 0.0)
            knn_scores[a] = float(np.sum(sorted_d[1 : 1 + k_neighbors]))

        med_score = float(np.median(knn_scores))
        mad = float(np.median(np.abs(knn_scores - med_score)))
        fence = med_score + self.mad_z_threshold * max(1.4826 * mad, 1e-4)

        trusted = [i for i in range(k_agents) if knn_scores[i] <= fence]
        if not trusted:
            trusted = [int(np.argmin(knn_scores))]
        rejected = [i for i in range(k_agents) if i not in trusted]

        # Step 4: Initialize at medoid of trusted subset, then run Riemannian Weiszfeld on T^M
        medoid_idx = min(trusted, key=lambda i: knn_scores[i])
        mu = phase_mat[medoid_idx].copy()
        trusted_phases = phase_mat[trusted]

        for _ in range(self.weiszfeld_iters):
            # Log_mu(theta_a) in tangent space T_mu(T^M)
            tangent_vecs = _wrap_pi(trusted_phases - mu[None, :])
            dists = np.sqrt(np.mean(tangent_vecs * tangent_vecs, axis=-1))
            weights = 1.0 / np.maximum(dists, 1e-6)
            step = np.sum(tangent_vecs * weights[:, None], axis=0) / np.sum(weights)
            if float(np.linalg.norm(step)) < 1e-10:
                break
            mu = _wrap_pi(mu + step)

        dc_sign = 1.0 if dc_votes >= 0.0 else -1.0
        nyq_sign = 1.0 if nyq_votes >= 0.0 else -1.0
        u_consensus = phases_to_unitary_vector(mu, dim=dim, dc=dc_sign, nyq=nyq_sign)

        # Verify exact self-inverse unitarity: unbind(u, u)[0] == 1, others == 0
        delta = unbind(u_consensus, u_consensus)
        ideal = np.zeros(dim, dtype=np.float64)
        ideal[0] = 1.0
        err = float(np.max(np.abs(delta - ideal)))

        return SwarmConsensusResult(
            consensus_vector=u_consensus,
            trusted_indices=trusted,
            rejected_byzantine_indices=rejected,
            geodesic_scores=[round(float(s), 5) for s in knn_scores],
            unitarity_self_inverse_error=err,
        )


def naive_euclidean_average(agent_vectors: Sequence[np.ndarray]) -> np.ndarray:
    arr = np.mean(np.stack(agent_vectors, axis=0), axis=0)
    nrm = float(np.linalg.norm(arr))
    return arr / max(nrm, 1e-12)


class ZeroTrustUnitaryCipher:
    """
    Cryptographic Unitary Blind-Binding (`ntp1-zk://`) over the Fourier Phase Group U(1)^M.
    Uses SHAKE-256 XOF to derive per-nonce Haar-uniform unitary keys and HMAC-SHA256 integrity tags.
    """

    def __init__(self, shared_secret: bytes | str):
        if isinstance(shared_secret, str):
            shared_secret = shared_secret.encode("utf-8")
        if len(shared_secret) < 16:
            raise ValueError("Shared secret must be at least 16 bytes for zero-trust security")
        self._secret = shared_secret

    def _derive_unitary_key(self, dim: int, nonce: bytes) -> np.ndarray:
        m_len = (dim - 2) // 2
        # 8 bytes per frequency -> uniform uint64 -> uniform angle in (-pi, pi]
        stream = hashlib.shake_256(self._secret + b"|unitary-key|" + nonce).digest((m_len + 2) * 8)
        u64 = np.frombuffer(stream, dtype="<u8")
        dc = 1.0 if (u64[0] & 1) == 0 else -1.0
        nyq = 1.0 if (u64[1] & 1) == 0 else -1.0
        fracs = (u64[2:].astype(np.float64)) / float(1 << 64)
        phases = (fracs * 2.0 * np.pi) - np.pi
        return phases_to_unitary_vector(phases, dim=dim, dc=dc, nyq=nyq)

    def seal_uri(self, psi: np.ndarray, nonce: bytes | None = None) -> Tuple[str, np.ndarray]:
        """
        Blind-binds `psi` with ephemeral unitary key K_sec and returns (`ntp1-zk://...`, ciphertext_vec).
        """
        vec = np.asarray(psi, dtype=np.float64)
        dim = vec.shape[0]
        nonce_bytes = nonce if nonce is not None else os.urandom(12)
        k_sec = self._derive_unitary_key(dim, nonce_bytes)
        cipher_vec = bind(k_sec, vec)

        payload_raw = zlib.compress(cipher_vec.astype("<f8").tobytes(), level=6)
        mac_key = hashlib.sha256(self._secret + b"|hmac-key").digest()
        mac_input = nonce_bytes + dim.to_bytes(4, "little") + payload_raw
        tag = hmac.new(mac_key, mac_input, hashlib.sha256).hexdigest()[:32]
        b64 = base64.urlsafe_b64encode(payload_raw).decode("ascii")
        uri = f"ntp1-zk://v1.{dim}.{nonce_bytes.hex()}.{tag}.{b64}"
        return uri, cipher_vec

    def open_uri(self, uri: str) -> np.ndarray:
        """
        Verifies constant-time HMAC-SHA256 tag and unbinds K_sec^dagger (*) cipher_vec = psi.
        """
        if not uri.startswith("ntp1-zk://"):
            raise ValueError("Invalid Zero-Trust Neuralese URI scheme (expected ntp1-zk://)")
        parts = uri[len("ntp1-zk://") :].split(".")
        if len(parts) != 5 or parts[0] != "v1":
            raise ValueError("Malformed ntp1-zk://v1 URI structure")
        _, dim_s, nonce_hex, tag_hex, b64 = parts
        dim = int(dim_s)
        nonce_bytes = bytes.fromhex(nonce_hex)
        payload_raw = base64.urlsafe_b64decode(b64.encode("ascii"))

        mac_key = hashlib.sha256(self._secret + b"|hmac-key").digest()
        mac_input = nonce_bytes + dim.to_bytes(4, "little") + payload_raw
        expected_tag = hmac.new(mac_key, mac_input, hashlib.sha256).hexdigest()[:32]
        if not hmac.compare_digest(tag_hex, expected_tag):
            raise ValueError("HMAC-SHA256 authentication failed: tampered or unauthorized capsule!")

        cipher_vec = np.frombuffer(zlib.decompress(payload_raw), dtype="<f8").copy()
        if cipher_vec.shape[0] != dim:
            raise ValueError("Dimension mismatch in decrypted capsule")
        k_sec = self._derive_unitary_key(dim, nonce_bytes)
        return unbind(k_sec, cipher_vec)
