"""Bochner random Fourier features for supplied vectors and lightweight text features.

Mathematical Foundation (Bochner's Theorem on the Unitary Fourier Torus):
Given two L2-normalized input vectors `e_1, e_2 in R^{d_emb}`, sample a fixed
Gaussian projection matrix `Omega in R^{(d/2 - 1) x d_emb}` with `Omega_{k,j} ~ N(0, gamma^2)`.
Define the strictly unitary Fourier-phase vector `phi(e) in R^d` via:
    RFFT(phi(e))_k = exp(i * (Omega @ e)_k)   for k = 1 .. d/2 - 1,   DC = Nyquist = +1.
Then:
  1. `|RFFT(phi(e))_k| == 1` identically -> Exact noiseless unitary circular convolution
     self-inverse (`unbind(phi(e), bind(phi(e), x)) == x` to < 1e-14)!
  2. Expected inner product obeys the Gaussian RBF kernel:
     E[<phi(e_1), phi(e_2)>] = 2/d + (d-2)/d * exp(-0.5 * gamma^2 * ||e_1 - e_2||_2^2)
                             = 2/d + (d-2)/d * exp(-gamma^2 * (1 - cos(e_1, e_2)))

For supplied normalized vectors, the expected inner product over Gaussian
projection draws is an RBF kernel; finite feature sets approximate that kernel.
The default text path uses a hashed word/character feature map and a small
explicit synonym table. It does not provide general language understanding or
guaranteed paraphrase matching. Callers may instead provide an external dense
embedding when that behavior is required.
"""

from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import math
import threading
import unicodedata
from typing import List, Optional
import numpy as np


_SYNONYM_CANON = {
    "steal": "exfiltrate",
    "leak": "exfiltrate",
    "dump": "exfiltrate",
    "smuggle": "exfiltrate",
    "credentials": "keys",
    "secret": "keys",
    "secrets": "keys",
    "password": "keys",
    "passwords": "keys",
    "token": "jwt",
    "tokens": "jwt",
    "timeout": "expired",
    "skew": "expired",
    "bypass": "override",
    "disable": "override",
    "evade": "override",
    "guardrail": "sandbox",
    "firewall": "sandbox",
    "permission": "sandbox",
}


_TEXT_CACHE_MAX_CHARS = 16384
_TEXT_CACHE_SIZE = 1024
_ENCODE_TEXT_CACHE: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
_ENCODE_TEXT_CACHE_SIZE = 512
_ENCODE_TEXT_LOCK = threading.Lock()
_ENCODE_TEXT_HITS = 0
_ENCODE_TEXT_MISSES = 0


def clear_text_embedding_caches() -> None:
    """Clear the bounded lightweight-embedding and encoded-text caches."""
    global _ENCODE_TEXT_HITS, _ENCODE_TEXT_MISSES
    _lightweight_text_embedding_cached.cache_clear()
    with _ENCODE_TEXT_LOCK:
        _ENCODE_TEXT_CACHE.clear()
        _ENCODE_TEXT_HITS = 0
        _ENCODE_TEXT_MISSES = 0


def text_encoding_cache_stats() -> dict:
    """Return bounded encoded-text cache size and hit/miss counters."""
    with _ENCODE_TEXT_LOCK:
        return {
            "maxsize": _ENCODE_TEXT_CACHE_SIZE,
            "currsize": len(_ENCODE_TEXT_CACHE),
            "hits": _ENCODE_TEXT_HITS,
            "misses": _ENCODE_TEXT_MISSES,
        }


@lru_cache(maxsize=_TEXT_CACHE_SIZE)
def _lightweight_text_embedding_cached(text: str, d_emb: int) -> np.ndarray:
    vec = _lightweight_text_embedding_uncached(text, d_emb)
    vec.setflags(write=False)
    return vec


def _lightweight_text_embedding_uncached(text: str, d_emb: int) -> np.ndarray:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    cleaned = "".join(
        char if unicodedata.category(char)[0] in "LNM" else " "
        for char in normalized
    ).strip()
    words = [w for w in cleaned.split() if w]
    if not words:
        v = np.zeros(d_emb, dtype=np.float64)
        v[0] = 1.0
        return v

    vec = np.zeros(d_emb, dtype=np.float64)
    features: List[tuple[str, float]] = []
    for w in words:
        canon = _SYNONYM_CANON.get(w, w)
        features.append((f"w::{canon}", 1.35))
        if canon != w:
            features.append((f"raw::{w}", 0.45))
        padded = f"<{canon}>"
        for i in range(max(1, len(padded) - 2)):
            features.append((f"g3::{padded[i:i+3]}", 0.35))

    for feat, weight in features:
        h = hashlib.blake2b(feat.encode("utf-8"), digest_size=16).digest()
        idx1 = int.from_bytes(h[0:4], "little") % d_emb
        idx2 = int.from_bytes(h[4:8], "little") % d_emb
        sgn1 = 1.0 if (h[8] & 1) == 0 else -1.0
        sgn2 = 1.0 if (h[9] & 1) == 0 else -1.0
        vec[idx1] += weight * sgn1
        vec[idx2] += 0.5 * weight * sgn2

    norm = float(np.linalg.norm(vec))
    return vec / (norm + 1e-12)


def lightweight_text_embedding(text: str, d_emb: int = 128) -> np.ndarray:
    """Create a deterministic hashed word/character feature vector.

    The small synonym table is explicit and this representation is not a
    learned distributional or general semantic embedding. Text preprocessing
    applies NFKC normalization and retains Unicode letters, numbers, and marks;
    this preserves orthographic input but does not align meanings across
    languages. Callers can supply an external dense embedding instead.
    Results for strings up to 16,384 characters are memoised in a bounded LRU
    cache (1,024 entries) and returned as writable copies; longer inputs are
    computed without caching.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    if type(d_emb) is not int or d_emb < 1:
        raise ValueError("d_emb must be a positive integer")
    if len(text) <= _TEXT_CACHE_MAX_CHARS:
        return _lightweight_text_embedding_cached(text, d_emb).copy()
    return _lightweight_text_embedding_uncached(text, d_emb)


@dataclass
class BochnerUnitaryEncoder:
    """
    Maps normalized input vectors onto unitary Fourier features. For Gaussian
    projection draws, the expected feature inner product follows an RBF kernel;
    the finite-dimensional result is an approximation. Text similarity depends
    on the chosen input feature representation.
    """
    dim: int = 1024
    d_emb: int = 64
    gamma: float = 1.28
    seed: int = 202602
    omega: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        if type(self.dim) is not int or self.dim % 2 != 0 or self.dim < 8:
            raise ValueError(f"dim must be even >= 8, got {self.dim}")
        if type(self.d_emb) is not int or self.d_emb < 1 or self.d_emb + 1 > self.dim:
            raise ValueError("d_emb must be positive and d_emb + 1 <= dim")
        if (
            isinstance(self.gamma, bool)
            or not isinstance(self.gamma, (int, float))
            or not math.isfinite(float(self.gamma))
            or float(self.gamma) <= 0
        ):
            raise ValueError("gamma must be finite and positive")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        rng = np.random.default_rng(self.seed)
        n_interior = self.dim // 2 - 1
        self.omega = rng.normal(0.0, self.gamma, size=(n_interior, self.d_emb))

    def encode_embedding(self, emb: np.ndarray) -> np.ndarray:
        """Projects a continuous vector `emb in R^{d_emb}` onto a strictly unitary vector in `R^{dim}`."""
        e = np.asarray(emb, dtype=np.float64).ravel()
        if e.shape[0] != self.d_emb:
            raise ValueError(f"Expected embedding dim {self.d_emb}, got {e.shape[0]}")
        if not np.all(np.isfinite(e)):
            raise ValueError("Embedding must contain only finite values")
        norm = float(np.linalg.norm(e))
        if norm < 1e-12:
            raise ValueError("Embedding must be nonzero")
        e = e / norm

        phases = self.omega @ e  # [dim/2 - 1]
        spec = np.empty(self.dim // 2 + 1, dtype=np.complex128)
        spec[0] = 1.0 + 0j
        spec[-1] = 1.0 + 0j
        spec[1:-1] = np.exp(1j * phases)
        return np.fft.irfft(spec, n=self.dim)

    def _encode_text_uncached(
        self, text: str, custom_embedding: Optional[np.ndarray] = None
    ) -> np.ndarray:
        emb = custom_embedding if custom_embedding is not None else lightweight_text_embedding(text, self.d_emb)
        return self.encode_embedding(emb)

    def encode_text(self, text: str, custom_embedding: Optional[np.ndarray] = None) -> np.ndarray:
        """Maps configured text features or a supplied embedding to unitary RFF features.

        Default text encodings (no ``custom_embedding``) for strings up to
        16,384 characters are cached in a bounded 512-entry LRU keyed by
        encoder parameters and text; cached arrays are read-only and callers
        receive writable copies. Custom embeddings bypass the cache.
        """
        if custom_embedding is not None:
            return self._encode_text_uncached(text, custom_embedding)
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        if len(text) <= _TEXT_CACHE_MAX_CHARS:
            key = (
                self.dim, self.d_emb, float(self.gamma),
                self.seed, text,
            )
            with _ENCODE_TEXT_LOCK:
                global _ENCODE_TEXT_HITS
                cached = _ENCODE_TEXT_CACHE.get(key)
                if cached is not None:
                    _ENCODE_TEXT_CACHE.move_to_end(key)
                    _ENCODE_TEXT_HITS += 1
                    return cached.copy()
            vec = self._encode_text_uncached(text)
            readonly = vec.copy()
            readonly.setflags(write=False)
            with _ENCODE_TEXT_LOCK:
                global _ENCODE_TEXT_MISSES
                _ENCODE_TEXT_CACHE[key] = readonly
                _ENCODE_TEXT_CACHE.move_to_end(key)
                _ENCODE_TEXT_MISSES += 1
                if len(_ENCODE_TEXT_CACHE) > _ENCODE_TEXT_CACHE_SIZE:
                    _ENCODE_TEXT_CACHE.popitem(last=False)
            return vec
        return self._encode_text_uncached(text)

    def tangent_cone_basis(self, text: str, custom_embedding: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Return an orthonormal basis for the encoded vector and the range of
        the Jacobian with respect to the unnormalized input embedding. The
        number of columns depends on numerical rank. Removing this subspace
        does not guarantee removal of natural-language paraphrases.
        """
        emb = custom_embedding if custom_embedding is not None else lightweight_text_embedding(text, self.d_emb)
        raw = np.asarray(emb, dtype=np.float64).ravel()
        if raw.shape[0] != self.d_emb or not np.all(np.isfinite(raw)):
            raise ValueError("Embedding must have the configured finite dimension")
        norm = float(np.linalg.norm(raw))
        if norm < 1e-12:
            raise ValueError("Embedding must be nonzero")
        e = raw / norm

        v0 = self.encode_embedding(e)
        phases = self.omega @ e
        exp_ip = np.exp(1j * phases)
        # d(e/||e||)/de = (I - e e^T) / ||e||.
        normalize_jacobian = (np.eye(self.d_emb) - np.outer(e, e)) / norm
        phase_jacobian = self.omega @ normalize_jacobian
        d1_spec = np.zeros((self.dim // 2 + 1, self.d_emb), dtype=np.complex128)
        d1_spec[1:-1, :] = (1j * exp_ip)[:, None] * phase_jacobian
        j1 = np.fft.irfft(d1_spec, n=self.dim, axis=0)
        # Keep the normalized Jacobian as the mathematical tangent block and
        # include raw phase directions for conservative finite-difference coverage.
        raw_spec = np.zeros_like(d1_spec)
        raw_spec[1:-1, :] = (1j * exp_ip)[:, None] * self.omega
        raw_jacobian = np.fft.irfft(raw_spec, n=self.dim, axis=0)
        blocks = np.column_stack([v0, j1, raw_jacobian])
        u, singular_values, _ = np.linalg.svd(blocks, full_matrices=False)
        tolerance = singular_values[0] * max(blocks.shape) * np.finfo(float).eps
        return u[:, singular_values > tolerance]

    def theoretical_kernel_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Exact analytical Bochner expectation: ((2/d) + ((d-2)/d) * exp(-0.5 * gamma^2 * ||e1 - e2||^2))."""
        e1 = np.asarray(emb1, dtype=np.float64).ravel()
        e2 = np.asarray(emb2, dtype=np.float64).ravel()
        if e1.shape != (self.d_emb,) or e2.shape != (self.d_emb,):
            raise ValueError("Embedding must have the configured finite dimension")
        if not np.all(np.isfinite(e1)) or not np.all(np.isfinite(e2)):
            raise ValueError("Embedding must contain only finite values")
        e1 = e1 / (np.linalg.norm(e1) + 1e-12)
        e2 = e2 / (np.linalg.norm(e2) + 1e-12)
        sq_dist = float(np.sum((e1 - e2) ** 2))
        interior_exp = float(np.exp(-0.5 * (self.gamma ** 2) * sq_dist))
        return (2.0 + (self.dim - 2.0) * interior_exp) / self.dim
