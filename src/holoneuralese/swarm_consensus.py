"""Experimental phase-torus outlier filtering and legacy shared-key masking.

The outlier filter covers selected synthetic perturbations and has no general
Byzantine-tolerance guarantee. ``SharedKeyUnitaryCipher`` is a custom symmetric
compatibility construction with HMAC authentication; it is not standard AEAD.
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

from ._wire import MAX_VECTOR_DIM, decode_base64url, decompress_frame, validate_dimension
from .unitary_hrr import bind, unbind

_LEGACY_MAX_NONCE_BYTES = 64
_LEGACY_MAX_COMPRESSED_BYTES = 8 * MAX_VECTOR_DIM + 1024


def _consensus_vector(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec)
    if arr.ndim != 1 or arr.size < 4 or arr.size % 2 or arr.dtype.kind not in "fiub":
        raise ValueError("Expected a real 1-D vector of even dimension >= 4")
    arr = arr.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Vector must contain finite values")
    return arr


def _wrap_pi(phases: np.ndarray) -> np.ndarray:
    """Wraps angles into (-pi, pi]."""
    return (phases + np.pi) % (2.0 * np.pi) - np.pi


def project_to_unitary_torus(vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Projects an arbitrary real vector R^d (even d) onto the exact Unitary Fourier Torus U(d).
    Returns (unitary_vec, interior_phases) where interior_phases has length (d - 2) // 2.
    """
    vec = _consensus_vector(vec)
    d = vec.size
    spec = np.fft.rfft(vec)
    if not np.all(np.isfinite(spec)):
        raise ValueError("Vector magnitude exceeds FFT range")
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
    Experimental phase-torus outlier filtering with a Weiszfeld-style update.

    This heuristic is not a guarantee against arbitrary malicious inputs,
    collusion, or adaptive attacks.
    """

    def __init__(self, weiszfeld_iters: int = 25, mad_z_threshold: float = 2.8):
        if type(weiszfeld_iters) is not int or weiszfeld_iters < 0:
            raise ValueError("weiszfeld_iters must be a nonnegative integer")
        if not math.isfinite(mad_z_threshold) or mad_z_threshold <= 0:
            raise ValueError("mad_z_threshold must be finite and positive")
        self.weiszfeld_iters = weiszfeld_iters
        self.mad_z_threshold = mad_z_threshold

    def aggregate(self, agent_vectors: Sequence[np.ndarray]) -> SwarmConsensusResult:
        k_agents = len(agent_vectors)
        if k_agents == 0:
            raise ValueError("Need at least 1 agent vector for consensus")
        vectors = [_consensus_vector(v) for v in agent_vectors]
        dim = vectors[0].size
        if any(v.size != dim for v in vectors):
            raise ValueError("All agent vectors must have the same dimension")
        if k_agents == 1:
            u0, _ = project_to_unitary_torus(vectors[0])
            return SwarmConsensusResult(u0, [0], [], [0.0], 0.0)

        # Step 1: projection removes scale differences before phase-distance scoring.
        m_len = (dim - 2) // 2
        phase_mat = np.zeros((k_agents, m_len), dtype=np.float64)
        dc_signs = np.empty(k_agents)
        nyq_signs = np.empty(k_agents)
        for idx, v in enumerate(vectors):
            spec = np.fft.rfft(v)
            if not np.all(np.isfinite(spec)):
                raise ValueError("Agent vector magnitude exceeds FFT range")
            phase_mat[idx] = np.angle(spec[1:-1])
            dc_signs[idx] = 1.0 if spec[0].real >= 0 else -1.0
            nyq_signs[idx] = 1.0 if spec[-1].real >= 0 else -1.0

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

        dc_sign = 1.0 if np.sum(dc_signs[trusted]) >= 0.0 else -1.0
        nyq_sign = 1.0 if np.sum(nyq_signs[trusted]) >= 0.0 else -1.0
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


_KEYED_URI_SCHEME = "ntp1-keyed://"
_LEGACY_URI_SCHEME = "ntp1-zk://"
_MAX_CIPHER_DIM = 1 << 20
_MAX_URI_PAYLOAD_BYTES = 16 * 1024 * 1024


def _validate_cipher_dim(dim: int) -> None:
    if dim < 4 or dim % 2 != 0 or dim > _MAX_CIPHER_DIM:
        raise ValueError(
            f"Dimension must be an even integer in [4, {_MAX_CIPHER_DIM}], got {dim}"
        )


class SharedKeyUnitaryCipher:
    """
    Shared-key authenticated unitary phase masking (`ntp1-keyed://`) over U(1)^M.

    The pre-shared secret and a unique 96-bit nonce seed a SHAKE-256 pseudorandom
    unitary mask; the ciphertext is authenticated by a 128-bit HMAC-SHA256 tag.
    This is symmetric keyed transport, not zero-knowledge, asymmetric key exchange,
    or forward-secret AEAD.
    """

    security_semantics = "shared_key_authenticated_keyed_commit_not_zero_knowledge_or_asymmetric"
    uri_scheme = _KEYED_URI_SCHEME
    legacy_uri_scheme = _LEGACY_URI_SCHEME
    requires_pre_shared_secret = True
    provides_zero_knowledge_proof = False
    provides_asymmetric_key_exchange = False
    provides_forward_secrecy = False

    def __init__(self, shared_secret: bytes | str):
        if isinstance(shared_secret, str):
            shared_secret = shared_secret.encode("utf-8")
        elif isinstance(shared_secret, (bytes, bytearray, memoryview)):
            shared_secret = bytes(shared_secret)
        else:
            raise ValueError("Shared secret must be bytes or a string")
        if len(shared_secret) < 16:
            raise ValueError(
                "Shared secret must be at least 16 bytes for keyed authenticated transport"
            )
        self._secret = shared_secret

    @classmethod
    def security_metadata(cls) -> dict:
        return {
            "cipher": cls.__name__,
            "semantics": cls.security_semantics,
            "uri_scheme": cls.uri_scheme,
            "legacy_uri_scheme": cls.legacy_uri_scheme,
            "key_exchange": "pre_shared_secret_required",
            "key_derivation": "SHAKE-256(PSK || nonce)",
            "authentication": "HMAC-SHA256-128",
            "requires_unique_nonce": True,
            "nonce_reuse_disclosure": "reveals_relative_plaintexts",
            "provides_zero_knowledge_proof": cls.provides_zero_knowledge_proof,
            "provides_asymmetric_key_exchange": cls.provides_asymmetric_key_exchange,
            "provides_forward_secrecy": cls.provides_forward_secrecy,
        }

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

    def seal_uri(
        self,
        psi: np.ndarray,
        nonce: bytes | None = None,
        *,
        legacy_scheme: bool = False,
    ) -> Tuple[str, np.ndarray]:
        """
        Masks `psi` with a per-nonce shared-key unitary mask and returns the URI plus ciphertext.

        `legacy_scheme=True` emits the old `ntp1-zk://` prefix for compatibility. New
        integrations should keep the default `ntp1-keyed://` scheme.
        """
        vec = np.asarray(psi, dtype=np.float64)
        if vec.ndim != 1:
            raise ValueError("Capsule vector must be one-dimensional")
        dim = int(vec.shape[0])
        _validate_cipher_dim(dim)
        if not np.all(np.isfinite(vec)):
            raise ValueError("Capsule vector must contain only finite values")

        nonce_bytes = os.urandom(12) if nonce is None else None
        if nonce_bytes is None:
            if not isinstance(nonce, (bytes, bytearray, memoryview)):
                raise ValueError("Nonce must be bytes-like")
            nonce_bytes = bytes(nonce)
        if not 12 <= len(nonce_bytes) <= 64:
            raise ValueError("Nonce must be between 12 and 64 bytes")

        k_sec = self._derive_unitary_key(dim, nonce_bytes)
        cipher_vec = bind(k_sec, vec)

        payload_raw = zlib.compress(cipher_vec.astype("<f8").tobytes(), level=6)
        if len(payload_raw) > _MAX_URI_PAYLOAD_BYTES:
            raise ValueError("Encoded capsule payload exceeds size limit")
        mac_key = hashlib.sha256(self._secret + b"|hmac-key").digest()
        mac_input = nonce_bytes + dim.to_bytes(4, "little") + payload_raw
        tag = hmac.new(mac_key, mac_input, hashlib.sha256).hexdigest()[:32]
        b64 = base64.urlsafe_b64encode(payload_raw).decode("ascii")
        scheme = self.legacy_uri_scheme if legacy_scheme else self.uri_scheme
        uri = f"{scheme}v1.{dim}.{nonce_bytes.hex()}.{tag}.{b64}"
        return uri, cipher_vec

    def open_uri(self, uri: str) -> np.ndarray:
        """
        Verifies the 128-bit HMAC-SHA256 tag and unmasks the capsule.

        Accepts canonical `ntp1-keyed://` URIs and legacy `ntp1-zk://` URIs.
        """
        if not isinstance(uri, str):
            raise ValueError(
                "Invalid keyed Neuralese URI scheme "
                "(expected ntp1-keyed:// or legacy ntp1-zk://)"
            )
        if uri.startswith(self.uri_scheme):
            scheme = self.uri_scheme
        elif uri.startswith(self.legacy_uri_scheme):
            scheme = self.legacy_uri_scheme
        else:
            raise ValueError(
                "Invalid keyed Neuralese URI scheme "
                "(expected ntp1-keyed:// or legacy ntp1-zk://)"
            )
        if len(uri) > len(scheme) + 4 * ((_MAX_URI_PAYLOAD_BYTES + 2) // 3) + 512:
            raise ValueError("Keyed capsule URI exceeds size limit")

        parts = uri[len(scheme) :].split(".")
        if len(parts) != 5 or parts[0] != "v1":
            raise ValueError("Malformed keyed Neuralese v1 URI structure")
        _, dim_s, nonce_hex, tag_hex, b64 = parts
        try:
            dim = int(dim_s)
        except ValueError as exc:
            raise ValueError("Malformed capsule dimension") from exc
        _validate_cipher_dim(dim)

        if len(nonce_hex) > 128:
            raise ValueError("Malformed capsule nonce")
        try:
            nonce_bytes = bytes.fromhex(nonce_hex)
        except ValueError as exc:
            raise ValueError("Malformed capsule nonce") from exc
        if not 12 <= len(nonce_bytes) <= 64:
            raise ValueError("Nonce must be between 12 and 64 bytes")
        if len(tag_hex) != 32:
            raise ValueError("Malformed 128-bit HMAC-SHA256 tag")

        try:
            payload_raw = base64.b64decode(b64.encode("ascii"), altchars=b"-_", validate=True)
        except Exception as exc:
            raise ValueError("Malformed base64 capsule payload") from exc
        if len(payload_raw) > _MAX_URI_PAYLOAD_BYTES:
            raise ValueError("Encoded capsule payload exceeds size limit")

        mac_key = hashlib.sha256(self._secret + b"|hmac-key").digest()
        mac_input = nonce_bytes + dim.to_bytes(4, "little") + payload_raw
        expected_tag = hmac.new(mac_key, mac_input, hashlib.sha256).hexdigest()[:32]
        if not hmac.compare_digest(tag_hex, expected_tag):
            raise ValueError("HMAC-SHA256 authentication failed: tampered or unauthorized capsule!")

        expected_bytes = dim * 8
        decoder = zlib.decompressobj()
        try:
            raw = decoder.decompress(payload_raw, expected_bytes + 1)
        except zlib.error as exc:
            raise ValueError("Malformed compressed capsule payload") from exc
        if (
            len(raw) > expected_bytes
            or decoder.unconsumed_tail
            or decoder.unused_data
            or not decoder.eof
        ):
            raise ValueError("Compressed capsule payload exceeds declared dimension or is malformed")
        if len(raw) != expected_bytes:
            raise ValueError("Dimension mismatch in decrypted capsule")

        cipher_vec = np.frombuffer(raw, dtype="<f8").copy()
        k_sec = self._derive_unitary_key(dim, nonce_bytes)
        return unbind(k_sec, cipher_vec)


class ZeroTrustUnitaryCipher(SharedKeyUnitaryCipher):
    """
    Backward-compatible legacy name for `SharedKeyUnitaryCipher`.

    The implementation uses a pre-shared symmetric secret and does not provide a
    zero-knowledge proof, asymmetric key exchange, or forward secrecy.
    """
