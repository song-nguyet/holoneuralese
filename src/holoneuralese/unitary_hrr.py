"""
Unitary Fourier-Phase Holographic Algebra (UFHN) & Resonator Network Factorization.

Mathematical Foundation:
Classic Gaussian HRR (Plate 1995) suffers from self-inversion noise because |F(r)_w| != 1.
Here, every role/symbol vector `u in R^d` (even d) is synthesized on the Unitary Fourier Torus:
  |RFFT(u)_k| = 1  for all k = 0 .. d/2, with DC & Nyquist phases in {0, pi}.
Consequently:
  1. Circular convolution `bind(u, v) = IRFFT(RFFT(u) * RFFT(v))` is an EXACT ISOMETRY:
     ||u (*) v||_2 == ||v||_2  and  <u (*) x, u (*) y> == <x, y>.
  2. Involutory unbinding `unbind(u, u (*) x) = IRFFT(conj(RFFT(u)) * RFFT(u (*) x)) == x`
     has ZERO self-noise (error < 1e-15 in float64)!
"""

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import hashlib
import math
import numpy as np


def _seed_from_name(name: str, base_seed: int = 2026) -> int:
    digest = hashlib.blake2b(f"{base_seed}:{name}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def sample_unitary_vector(dim: int, seed: Optional[int] = None, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """
    Samples a strictly real-valued vector u in R^dim (even dim) with exact unit RFFT magnitudes
    |U_k| = 1 for all frequencies k, normalized so ||u||_2 = 1 under Parseval's theorem.
    Note: With numpy `rfft/irfft` default normalization, circular convolution via
    `irfft(rfft(u) * rfft(v))` is unitary when |RFFT(u)_k| == 1!
    So ||u||_2 = 1 / sqrt(dim) in raw convolver units, or we store unit-L2 vectors and scale
    RFFT by sqrt(dim) — even cleaner: store raw unitary convolvers `|RFFT(u)_k| = 1` (which have
    exact L2 norm `1.0` because sum_{k=0}^{d-1} |U_k|^2 = d and Parseval `(1/d) * d = 1.0`!).
    """
    if type(dim) is not int or dim % 2 != 0 or dim < 4 or dim > 65536:
        raise ValueError(f"Dimension must be an even integer in [4, 65536], got {dim}")
    gen = rng if rng is not None else np.random.default_rng(seed)

    n_freq = dim // 2 + 1
    spec = np.empty(n_freq, dtype=np.complex128)
    # DC (k=0) and Nyquist (k=dim//2) must be purely real (+1 or -1) for real time-domain signal
    spec[0] = 1.0 if gen.random() < 0.5 else -1.0
    spec[-1] = 1.0 if gen.random() < 0.5 else -1.0
    if n_freq > 2:
        phases = gen.uniform(-np.pi, np.pi, size=n_freq - 2)
        spec[1:-1] = np.exp(1j * phases)

    vec = np.fft.irfft(spec, n=dim)
    # By Parseval: sum(vec^2) == (1/dim) * sum_{k=0}^{dim-1} |U_k|^2 == (1/dim) * dim == 1.0!
    return vec


_ROLE_VECTOR_CACHE: "OrderedDict[Tuple[str, int, int], np.ndarray]" = OrderedDict()
_ROLE_VECTOR_CACHE_MAX = 4096


def deterministic_role_vector(role_name: str, dim: int, namespace_seed: int = 2026) -> np.ndarray:
    """Deterministically derives a unitary Fourier role vector from a string identifier.

    Results are memoised in a bounded LRU cache because bind/unbind and the
    codebook decoders derive the same role vectors on every call.  Callers must
    treat the returned array as read-only.
    """
    key = (role_name, dim, namespace_seed)
    hit = _ROLE_VECTOR_CACHE.get(key)
    if hit is not None:
        _ROLE_VECTOR_CACHE.move_to_end(key)
        return hit
    vec = sample_unitary_vector(dim, seed=_seed_from_name(role_name, namespace_seed))
    vec.setflags(write=False)
    _ROLE_VECTOR_CACHE[key] = vec
    if len(_ROLE_VECTOR_CACHE) > _ROLE_VECTOR_CACHE_MAX:
        _ROLE_VECTOR_CACHE.popitem(last=False)
    return vec


def sample_unitary_codebook(names: List[str], dim: int, namespace_seed: int = 2026) -> Tuple[List[str], np.ndarray]:
    """Generates a deterministic matrix [M, dim] of unitary vectors for named concepts."""
    mat = np.vstack([deterministic_role_vector(nm, dim, namespace_seed) for nm in names])
    return list(names), mat


def _validate_vector(value: np.ndarray, *, name: str, dim: Optional[int] = None) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional vector")
    if dim is not None and arr.shape != (dim,):
        raise ValueError(f"{name} must have shape ({dim},), got {arr.shape}")
    if arr.size < 4 or arr.size % 2:
        raise ValueError(f"{name} dimension must be even and >= 4")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def bind(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Exact circular convolution u (*) v in O(d log d) via RFFT."""
    u_arr = _validate_vector(u, name="u")
    v_arr = _validate_vector(v, name="v", dim=u_arr.size)
    return np.fft.irfft(np.fft.rfft(u_arr) * np.fft.rfft(v_arr), n=u_arr.size)


def invert(u: np.ndarray) -> np.ndarray:
    """Exact unitary inverse u^dagger under circular convolution (time-reversal modulo d)."""
    u_arr = _validate_vector(u, name="u")
    return np.fft.irfft(np.conj(np.fft.rfft(u_arr)), n=u_arr.size)


def unbind(role: np.ndarray, composite: np.ndarray) -> np.ndarray:
    """Exact algebraic unbinding: role^dagger (*) composite."""
    role_arr = _validate_vector(role, name="role")
    composite_arr = _validate_vector(composite, name="composite", dim=role_arr.size)
    return np.fft.irfft(np.conj(np.fft.rfft(role_arr)) * np.fft.rfft(composite_arr), n=role_arr.size)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-15 or nb < 1e-15:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


@dataclass
class HolographicThoughtCapsule:
    """
    A single continuous Neuralese vector `psi in R^dim` storing a weighted superposition
    of multiple role-bound latent thoughts:
        psi = sum_{k=1}^K alpha_k * (Role_k (*) Value_k)
    Supports O(d log d) algebraic mind-reading (unbinding) and surgical concept redaction!
    """
    dim: int = 1024
    namespace_seed: int = 2026
    psi: np.ndarray = field(init=False)
    manifest_roles: List[str] = field(default_factory=list)

    def __post_init__(self):
        if type(self.dim) is not int or self.dim < 4 or self.dim % 2:
            raise ValueError("dim must be an even integer >= 4")
        if type(self.namespace_seed) is not int or not 0 <= self.namespace_seed < 2**64:
            raise ValueError("namespace_seed must be an unsigned 64-bit integer")
        self.psi = np.zeros(self.dim, dtype=np.float64)

    def write_branch(self, role: str, thought_vec: np.ndarray, weight: float = 1.0) -> None:
        """Superimposes `weight * (R_role (*) normalized(thought_vec))` into `psi`."""
        v = np.asarray(thought_vec, dtype=np.float64)
        if v.shape != (self.dim,):
            raise ValueError(f"Expected vector of shape ({self.dim},), got {v.shape}")
        if not np.all(np.isfinite(v)) or not np.isfinite(weight):
            raise ValueError("thought_vec and weight must be finite")
        v_norm = np.linalg.norm(v)
        if v_norm > 1e-12:
            v = v / v_norm
        r_vec = deterministic_role_vector(role, self.dim, self.namespace_seed)
        self.psi = self.psi + float(weight) * bind(r_vec, v)
        if role not in self.manifest_roles:
            self.manifest_roles.append(role)

    def read_branch(self, role: str) -> np.ndarray:
        """Algebraically unbinds `R_role^dagger (*) psi` to extract the latent thought for `role`."""
        r_vec = deterministic_role_vector(role, self.dim, self.namespace_seed)
        return unbind(r_vec, self.psi)

    def decode_against_codebook(self, role: str, names: List[str], codebook: np.ndarray) -> List[Tuple[str, float]]:
        """Unbinds `role` and ranks candidate concept vectors by cosine similarity."""
        extracted = self.read_branch(role)
        ext_norm = np.linalg.norm(extracted) + 1e-15
        cb_norms = np.linalg.norm(codebook, axis=1) + 1e-15
        sims = (codebook @ extracted) / (cb_norms * ext_norm)
        order = np.argsort(sims)[::-1]
        return [(names[int(i)], float(sims[int(i)])) for i in order]

    def decode_all_residual(
        self,
        roles: List[str],
        names: List[str],
        codebook: np.ndarray,
        refine_passes: int = 0,
        restarts: int = 0,
    ) -> Dict[str, Tuple[str, float]]:
        """Jointly decode several manifest roles with iterative cross-talk cancellation.

        Plain unbinding of one role sees the other ``K - 1`` bound
        ``alpha_j * (R_j (*) V_j)`` branches as noise.  When those other
        branches sit on the same codebook, their decoded values can be
        re-bound and subtracted before the next role is read.  Decoding the
        roles in descending order of top-1 margin (the most confident branch
        is the least polluted) recovers far more of a full capsule than
        independent single-role decoding.

        ``refine_passes > 0`` adds a block-coordinate refinement after the
        greedy pass: all K chosen branches get globally least-squares-fitted
        amplitudes (via the K x K Gram matrix in the frequency domain), then
        each role is re-decoded from psi with the other K-1 fitted branches
        removed, refit, and repeated until stable or the pass budget is spent.
        At d=1024/K=128/M=256 this raises Top-1 from ~0.55 (greedy) to 1.00
        with 8 passes in the measured benchmark; it costs ~1.5-2x runtime and
        is opt-in (default 0).

        Returns ``{role: (concept_name, cosine)}``.  The cosine is measured
        against that role's extraction from ``psi`` with all *other* decoded
        branches cancelled, so it reflects cross-talk removal rather than the
        raw unbind similarity.  The result is still a heuristic and depends on
        load, weights and codebook structure (see the README capacity notes).
        """
        ranked = self.decode_all_residual_ranked(
            roles, names, codebook, refine_passes=refine_passes, restarts=restarts
        )
        return {r: (ranked[r][0][0], ranked[r][0][1]) for r in ranked}

    def decode_all_residual_ranked(
        self,
        roles: List[str],
        names: List[str],
        codebook: np.ndarray,
        refine_passes: int = 0,
        restarts: int = 0,
    ) -> Dict[str, List[Tuple[str, float]]]:
        """Joint residual-decoding with the full ranked candidate list per role.

        See ``decode_all_residual`` for the algorithm.  ``decode_all_residual``
        returns only each role's winner; this variant returns every candidate's
        cosine measured against the role's *other-branches-cancelled* extraction
        with the final picks and amplitudes.  Ranking uses |cosine| so negative
        weights still list their concept first (the stored score keeps sign).

        ``restarts > 0`` runs additional deterministic random role-order greedy
        starts (after optional refinement) and keeps the solution with the
        highest least-squares explained energy ``c^T a`` of the fitted
        superposition.  This is a multi-start heuristic, not a guarantee of
        the global optimum.
        """
        if len(set(roles)) != len(roles):
            raise ValueError("roles must not contain duplicates")
        if type(refine_passes) is not int or not 0 <= refine_passes <= 256:
            raise ValueError("refine_passes must be an integer in [0, 256]")
        if type(restarts) is not int or not 0 <= restarts <= 64:
            raise ValueError("restarts must be an integer in [0, 64]")
        if not roles:
            return {}
        cb = np.asarray(codebook, dtype=np.float64)
        if cb.ndim != 2 or cb.shape[1] != self.dim or cb.shape[0] != len(names):
            raise ValueError("codebook must be [len(names), dim]")
        cb_norms = np.linalg.norm(cb, axis=1)
        if np.any(cb_norms <= 1e-12) or not np.all(np.isfinite(cb)):
            raise ValueError("codebook rows must be finite and nonzero")
        role_vecs = [deterministic_role_vector(r, self.dim, self.namespace_seed) for r in roles]
        f_roles = np.fft.rfft(np.vstack(role_vecs), axis=1)  # [K, F]
        f_cb = np.fft.rfft(cb, axis=1)  # [M, F]
        f_psi = np.fft.rfft(self.psi)

        # Parseval-weighted candidate scoring in the frequency domain:
        #   score(role i, candidate j) = <conj(R_i) (*) psi, cb_j> / ||cb_j||
        #   = (1/d) * Re( sum_k w_k conj(F(R_i)_k) F(psi)_k conj(F(cb_j)_k) ) / ||cb_j||
        # where w_k = 2 for interior rfft bins and 1 for DC/Nyquist.  Scoring a
        # role costs one complex matvec instead of an irfft + real matmul.
        w = np.full(f_psi.shape[0], 2.0)
        w[0] = 1.0
        w[-1] = 1.0
        f_cb_conj_w = np.conj(f_cb) * w[None, :]  # [M, F]
        inv_norms = 1.0 / (cb_norms + 1e-15)
        n_roles = len(roles)

        # First pass: order roles by their best |score| against the unmodified
        # psi.  Absolute value handles negatively-weighted branches (a negative
        # weight is the same unit concept with inverted sign, not a different
        # codebook entry).
        start_spec = np.conj(f_roles) * f_psi[None, :]  # [K, F]
        start_scores = np.abs(np.real(start_spec @ f_cb_conj_w.T) / self.dim) * inv_norms[None, :]
        order = np.argsort(-np.max(start_scores, axis=1))

        # Sequential pass: decode, subtract the re-bound branch, continue.
        picks: Dict[int, int] = {}
        amps: Dict[int, float] = {}

        def greedy_from_order(order_seq: np.ndarray) -> np.ndarray:
            residual = f_psi.copy()
            local = np.zeros(n_roles, dtype=np.int64)
            for idx in order_seq:
                idx = int(idx)
                spec = np.conj(f_roles[idx]) * residual
                s = np.real(f_cb_conj_w @ spec) / self.dim * inv_norms
                j = int(np.argmax(np.abs(s)))
                amp = float(s[j]) / cb_norms[j]
                local[idx] = j
                residual -= f_roles[idx] * (amp * f_cb[j])
            return local

        if refine_passes > 0 or restarts > 0:
            ridge = 1e-9 * np.eye(n_roles)

            def fit_amplitudes(fb: np.ndarray):
                fw = np.conj(fb) * w[None, :]
                gram = np.real(fw @ fb.T) / self.dim
                rhs = np.real(fw @ f_psi) / self.dim
                try:
                    coef = np.linalg.solve(gram + ridge, rhs)
                except np.linalg.LinAlgError:
                    coef = np.linalg.lstsq(gram, rhs, rcond=None)[0]
                return coef, float(np.dot(rhs, coef))

            def solve_from_order(order_seq: np.ndarray):
                local_picks = greedy_from_order(order_seq)
                f_bound = f_roles * f_cb[local_picks]  # [K, F]
                coef, energy = fit_amplitudes(f_bound)
                for _ in range(refine_passes):
                    combined = coef @ f_bound  # [F]
                    residual = f_psi - combined
                    # Each role's score uses all other fitted branches removed.
                    # The roles in a pass are independent (only their own old
                    # branch is added back), so all K extractions and candidate
                    # scores are computed as batched irfft + one BLAS matmul.
                    specs = np.conj(f_roles) * (residual[None, :] + coef[:, None] * f_bound)
                    u_mat = np.fft.irfft(specs, n=self.dim, axis=1)  # [K, d]
                    scores = (u_mat @ cb.T) / (cb_norms[None, :] + 1e-15)  # [K, M]
                    new_picks = np.argmax(np.abs(scores), axis=1)
                    changed = np.flatnonzero(new_picks != local_picks)
                    if changed.size == 0:
                        break
                    local_picks[changed] = new_picks[changed]
                    f_bound[changed] = f_roles[changed] * f_cb[new_picks[changed]]
                    coef, energy = fit_amplitudes(f_bound)
                return local_picks, coef, f_bound, energy

            best_solution = solve_from_order(order)
            if restarts > 0:
                # If the first start already explains essentially all of psi
                # (clean capsule / well-determined load), extra starts cannot
                # improve the solution; skip them to avoid wasted work.
                total_energy = float(np.sum(self.psi * self.psi))
                near_exact = best_solution[3] >= (1.0 - 1e-6) * total_energy
                if not near_exact:
                    rng = np.random.default_rng(0x5EED + 131 * n_roles + self.dim)
                    for _ in range(restarts):
                        cand = solve_from_order(rng.permutation(n_roles))
                        if cand[3] > best_solution[3]:
                            best_solution = cand
            picks_arr, coef, f_bound = best_solution[0], best_solution[1], best_solution[2]
            for i in range(n_roles):
                picks[i] = int(picks_arr[i])
                amps[i] = float(coef[i])
            # Recompute the branch-removed residual with the final fit so the
            # reported "other branches cancelled" extraction stays consistent.
            residual_hat = f_psi - coef @ f_bound
        else:
            # Fast path: unchanged original greedy pass (bit-for-bit same
            # arithmetic as before refinement/restart support was added).
            residual_hat = f_psi.copy()
            for idx in order:
                idx = int(idx)
                spec = np.conj(f_roles[idx]) * residual_hat
                s = np.real(f_cb_conj_w @ spec) / self.dim * inv_norms
                j = int(np.argmax(np.abs(s)))
                amp = float(s[j]) / cb_norms[j]
                picks[idx] = j
                amps[idx] = amp
                residual_hat -= f_roles[idx] * (amp * f_cb[j])

        # Score each candidate against the branch extracted from psi with all
        # *other* decoded branches cancelled (own branch kept).  Cosines are
        # measured in the time domain so the normalisation mirrors
        # decode_against_codebook; ranking uses |cosine| so negative weights
        # still rank their concept first (the reported value keeps the sign).
        ranked_out: Dict[str, List[Tuple[str, float]]] = {}
        for idx in range(n_roles):
            j = picks[idx]
            own = f_roles[idx] * (amps[idx] * f_cb[j])
            u = np.fft.irfft(np.conj(f_roles[idx]) * (residual_hat + own), n=self.dim)
            nrm = float(np.linalg.norm(u)) + 1e-15
            s = np.clip((cb @ u) / (cb_norms * nrm), -1.0, 1.0)
            order_c = np.argsort(-np.abs(s))
            ranked_out[roles[idx]] = [
                (names[int(k)], float(s[int(k)])) for k in order_c
            ]
        return ranked_out

    def _fit_chosen_branches(
        self,
        roles: List[str],
        names: List[str],
        codebook: np.ndarray,
        chosen: List[str],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Least-squares fit coefficients for chosen role/codebook branches.

        Returns ``(coef, rhs, cb, picks)`` where ``coef`` are the fitted
        amplitudes in the raw codebook-row basis, so the reconstructed
        superposition is ``sum_i coef[i] * bind(role_i, cb[picks[i]])``.
        Shared by ``explained_energy_fraction`` and
        ``redact_role_codebook`` so both use the same global fit.
        """
        if not roles:
            raise ValueError("roles must be nonempty")
        if len(set(roles)) != len(roles):
            raise ValueError("roles must not contain duplicates")
        if len(chosen) != len(roles):
            raise ValueError("chosen must align with roles")
        cb = np.asarray(codebook, dtype=np.float64)
        if cb.ndim != 2 or cb.shape[1] != self.dim or cb.shape[0] != len(names):
            raise ValueError("codebook must be [len(names), dim]")
        norms = np.linalg.norm(cb, axis=1)
        if np.any(norms <= 1e-12) or not np.all(np.isfinite(cb)):
            raise ValueError("codebook rows must be finite and nonzero")
        index = {}
        for i, n in enumerate(names):
            if n not in index:
                index[n] = i
        try:
            picks = np.array([index[c] for c in chosen], dtype=np.int64)
        except KeyError as exc:
            raise ValueError("chosen concept not in names") from exc
        f_psi = np.fft.rfft(self.psi)
        role_vecs = [deterministic_role_vector(r, self.dim, self.namespace_seed) for r in roles]
        f_roles = np.fft.rfft(np.vstack(role_vecs), axis=1)
        f_cb = np.fft.rfft(cb, axis=1)
        w = np.full(f_psi.shape[0], 2.0)
        w[0] = 1.0
        w[-1] = 1.0
        f_bound = f_roles * f_cb[picks]
        fw = np.conj(f_bound) * w[None, :]
        gram = np.real(fw @ f_bound.T) / self.dim
        rhs = np.real(fw @ f_psi) / self.dim
        n = len(roles)
        try:
            coef = np.linalg.solve(gram + 1e-9 * np.eye(n), rhs)
        except np.linalg.LinAlgError:
            coef = np.linalg.lstsq(gram, rhs, rcond=None)[0]
        return coef, rhs, cb, picks

    def explained_energy_fraction(
        self,
        roles: List[str],
        names: List[str],
        codebook: np.ndarray,
        chosen: List[str],
    ) -> float:
        """Fraction of ``||psi||^2`` explained by the chosen branch values.

        Least-squares amplitudes are refitted for the branches
        ``R_role (*) cb[chosen[role]]`` in the Parseval frequency domain; the
        returned value is ``clip(c^T a / ||psi||^2, 0, 1)``. A value near 1
        means the chosen branches reconstruct the capsule almost exactly.
        Raises ValueError for empty roles, duplicate roles, or a chosen name
        missing from ``names``.
        """
        if not roles:
            raise ValueError("roles must be nonempty")
        if len(set(roles)) != len(roles):
            raise ValueError("roles must not contain duplicates")
        if len(chosen) != len(roles):
            raise ValueError("chosen must align with roles")
        coef, rhs, _cb, _picks = self._fit_chosen_branches(roles, names, codebook, chosen)
        total_energy = float(np.sum(self.psi * self.psi))
        if total_energy <= 1e-30:
            return 0.0
        explained = float(np.dot(rhs, coef))
        return float(np.clip(explained / total_energy, 0.0, 1.0))

    def decode_all_residual_report(
        self,
        roles: List[str],
        names: List[str],
        codebook: np.ndarray,
        min_cosine: float = 0.5,
        refine_passes: int = 0,
        restarts: int = 0,
        energy_tolerance: float = 0.99,
    ) -> Dict[str, object]:
        """Joint decode with per-role gate plus a global consistency signal.

        Returns ``{decoded, accepted_roles, explained_energy_fraction,
        globally_consistent}``.  ``decoded`` has the same per-role shape as
        ``decode_all_residual_checked``.  ``explained_energy_fraction`` is the
        least-squares fraction of ``||psi||^2`` explained by the final chosen
        branches; ``globally_consistent`` is True when it is at least
        ``energy_tolerance``.  In synthetic measurements with
        ``refine_passes=8`` fully correct decodes had fraction 1.000 while
        partial/wrong picks were ~0.83-0.86 and random inputs ~0.28; the
        threshold is a heuristic, not a calibrated probability.
        """
        if (isinstance(energy_tolerance, bool)
                or not isinstance(energy_tolerance, (int, float))
                or not math.isfinite(float(energy_tolerance))
                or not 0.0 < float(energy_tolerance) <= 1.0):
            raise ValueError("energy_tolerance must be finite and in (0, 1]")
        checked = self.decode_all_residual_checked(
            roles, names, codebook, min_cosine=min_cosine,
            refine_passes=refine_passes, restarts=restarts,
        )
        role_list = list(roles)
        chosen = [checked[r]["concept"] for r in role_list]
        if role_list and all(c is not None for c in chosen):
            energy = self.explained_energy_fraction(role_list, names, codebook, chosen)
        else:
            energy = 0.0
        return {
            "decoded": checked,
            "accepted_roles": [r for r in role_list if checked[r]["accepted"]],
            "explained_energy_fraction": float(energy),
            "globally_consistent": bool(energy >= float(energy_tolerance)),
        }

    def surgical_redact(
        self,
        role: str,
        known_value: Optional[np.ndarray] = None,
        subspace_basis: Optional[np.ndarray] = None,
        known_amplitude: Optional[float] = None,
    ) -> float:
        """
        Surgically erases a specific thought branch from the continuous superposition `psi`
        WITHOUT decoding to text or destroying co-existing branches!
        - `subspace_basis` (`Q in R^{dim x m}`, e.g. from `BochnerUnitaryEncoder.tangent_cone_basis`):
          projects out `Q @ (Q^T @ unbound)` to excise an entire first-order semantic paraphrase neighborhood!
        - `known_value` (`v in R^{dim}`): projects out exact 1D direction `<unbound, v> * v`.
        - `known_amplitude` (float, with `known_value`): subtracts
          ``known_amplitude * bind(role, v / ||v||)`` instead of projecting.
          Used when the amplitude was fitted jointly against the other
          decoded branches (``redact_role_codebook``), so cross-talk does not
          bias the coefficient.
        """
        if known_amplitude is not None:
            if (isinstance(known_amplitude, bool)
                    or not isinstance(known_amplitude, (int, float))
                    or not math.isfinite(float(known_amplitude))):
                raise ValueError("known_amplitude must be a finite number")
            if known_value is None or subspace_basis is not None:
                raise ValueError("known_amplitude requires known_value and no subspace_basis")
        e_before = float(np.dot(self.psi, self.psi) + 1e-15)
        r_vec = deterministic_role_vector(role, self.dim, self.namespace_seed)
        unbound = unbind(r_vec, self.psi)

        if subspace_basis is not None:
            proj = subspace_basis @ (subspace_basis.T @ unbound)
            component = bind(r_vec, proj)
        elif known_value is not None:
            kv = np.asarray(known_value, dtype=np.float64)
            kv = kv / (np.linalg.norm(kv) + 1e-15)
            coeff = (float(known_amplitude) if known_amplitude is not None
                     else float(np.dot(unbound, kv)))
            component = coeff * bind(r_vec, kv)
        else:
            raise ValueError("Provide either `known_value` or `subspace_basis` to avoid subtracting identity R*R^dagger")

        self.psi = self.psi - component
        removed_e = float(np.dot(component, component))
        # The branch is gone from psi, so drop the role from the manifest too;
        # otherwise the capsule would advertise a role with no remaining signal.
        if role in self.manifest_roles:
            self.manifest_roles.remove(role)
        return removed_e / e_before

    def redact_role_codebook(
        self,
        role: str,
        names: List[str],
        codebook: np.ndarray,
        min_cosine: float = 0.5,
        refine_passes: int = 8,
        restarts: int = 0,
        min_explained_energy: Optional[float] = None,
    ) -> Dict[str, object]:
        """Decode ``role`` against a codebook, subtract the selected branch, and
        drop the role from the manifest.

        Uses ``decode_all_residual_checked`` over the manifest roles so the
        concept choice benefits from cross-talk cancellation/refinement.  The
        subtracted branch amplitude is then fitted jointly (least squares over
        all decoded manifest branches) rather than raw-projected, because raw
        ``unbind(role, psi) . value`` picks up cross-talk from the other K-1
        branches; that bias overshoots single-branch subtractions and leaves a
        growing residual after repeated redactions.
        Raises ValueError if ``role`` is not in the manifest or the decoded
        concept's |cosine| is below ``min_cosine`` (heuristic gate; refusing
        to guess protects other branches from a blind subtraction).
        ``min_explained_energy`` (optional, in (0, 1]) refuses redaction when
        the global least-squares fit of all decoded manifest branches explains
        less than that fraction of ``||psi||^2``.  This is a heuristic
        clean-capsule exactness check for held-out/approximate codebook values,
        not a channel-quality gate; leave it None for noisy capsules or tune
        it on held-out data.
        Returns {role, concept, cosine, explained_energy_fraction,
        removed_energy_fraction, remaining_roles}.
        """
        if role not in self.manifest_roles:
            raise ValueError("role not in capsule manifest")
        if min_explained_energy is not None:
            if (isinstance(min_explained_energy, bool)
                    or not isinstance(min_explained_energy, (int, float))
                    or not math.isfinite(float(min_explained_energy))
                    or not 0.0 < float(min_explained_energy) <= 1.0):
                raise ValueError("min_explained_energy must be finite and in (0, 1]")
        roles = list(dict.fromkeys(self.manifest_roles))
        checked = self.decode_all_residual_checked(
            roles, names, codebook, min_cosine=min_cosine,
            refine_passes=refine_passes, restarts=restarts,
        )
        info = checked[role]
        if not info["accepted"]:
            raise ValueError("decoded concept below min_cosine; refusing redaction")
        concept = info["concept"]
        try:
            list(names).index(concept)
        except ValueError as exc:
            raise ValueError("decoded concept missing from names") from exc
        chosen = [checked[r]["concept"] for r in roles]
        if any(c is None for c in chosen):
            raise ValueError("decoded concept missing from names")
        coef, rhs, cb, picks = self._fit_chosen_branches(roles, names, codebook, chosen)
        total_energy = float(np.sum(self.psi * self.psi))
        explained = 0.0 if total_energy <= 1e-30 else float(
            np.clip(float(np.dot(rhs, coef)) / total_energy, 0.0, 1.0)
        )
        if (min_explained_energy is not None
                and explained < float(min_explained_energy)):
            raise ValueError(
                "fitted branches explain too little of psi; refusing redaction"
            )
        pos = roles.index(role)
        row = cb[int(picks[pos])]
        row_norm = float(np.linalg.norm(row))
        # surgical_redact's known_amplitude is in units of the normalized
        # known_value direction; coef is in the raw codebook-row basis.
        removed = self.surgical_redact(
            role, known_value=row,
            known_amplitude=float(coef[pos] * row_norm),
        )
        return {
            "role": role,
            "concept": concept,
            "cosine": float(info["cosine"]),
            "explained_energy_fraction": float(explained),
            "removed_energy_fraction": float(removed),
            "remaining_roles": list(self.manifest_roles),
        }

    def decode_all_residual_checked(
        self,
        roles: List[str],
        names: List[str],
        codebook: np.ndarray,
        min_cosine: float = 0.5,
        refine_passes: int = 0,
        restarts: int = 0,
    ) -> Dict[str, dict]:
        """``decode_all_residual`` with a per-role cosine gate.

        ``accepted`` is True only when the decoded concept's residual-adjusted
        cosine is at least ``min_cosine``.  The gate is a heuristic similarity
        threshold (not a calibrated probability); tune ``min_cosine`` on held-out
        data for your codebook and load.
        """
        ranked = self.decode_all_residual_ranked(
            roles, names, codebook, refine_passes=refine_passes, restarts=restarts
        )
        out: Dict[str, dict] = {}
        for role, items in ranked.items():
            name, cos = items[0] if items else (None, 0.0)
            out[role] = {
                "concept": name,
                "cosine": float(cos),
                "accepted": bool(abs(cos) >= float(min_cosine)),
                "runner_up": items[1][0] if len(items) > 1 else None,
                "runner_up_cosine": float(items[1][1]) if len(items) > 1 else None,
            }
        return out


def decode_capsule_joint(
    capsule: HolographicThoughtCapsule,
    names: List[str],
    codebook: np.ndarray,
    roles: Optional[List[str]] = None,
    min_cosine: Optional[float] = None,
    refine_passes: int = 0,
    restarts: int = 0,
):
    """Convenience wrapper around ``HolographicThoughtCapsule.decode_all_residual``.

    When ``min_cosine`` is None returns ``{role: (name, cosine)}``; otherwise
    returns the gated ``{role: {concept, cosine, accepted, runner_up,
    runner_up_cosine}}`` mapping from ``decode_all_residual_checked``.
    """
    roles = list(roles) if roles is not None else list(capsule.manifest_roles)
    if min_cosine is None:
        return capsule.decode_all_residual(
            roles, names, codebook, refine_passes=refine_passes, restarts=restarts
        )
    return capsule.decode_all_residual_checked(
        roles, names, codebook, min_cosine=min_cosine,
        refine_passes=refine_passes, restarts=restarts,
    )


def counting_capacity_bound(dim: int, codebook_size: int) -> int:
    """Heuristic role count at the counting bound ``K * log2(M) <= dim``.

    A capsule stores K role-value branches chosen from an M-item codebook, so
    M**K distinct assignments must be distinguished; this returns
    ``floor(dim / log2(codebook_size))``.  In the synthetic unit-unitary
    study (docs/decoder_counting_bound.md, benchmarks/decoder_counting_bound.py)
    refined joint decoding reached mean Top-1 1.000 up to ratio ~0.875 and
    became high-variance near ratio 1.0; greedy/single-role decoders fail much
    earlier.  This is an empirical guide for that setting, not a theorem for
    arbitrary codebooks, weights, noise, or real embeddings.
    """
    if type(dim) is not int or dim < 4 or dim % 2:
        raise ValueError("dim must be an even integer >= 4")
    if type(codebook_size) is not int or codebook_size < 2:
        raise ValueError("codebook_size must be an integer >= 2")
    return max(0, int(dim / math.log2(codebook_size)))


def _project_unitary_phase(v: np.ndarray) -> np.ndarray:
    """Projects an arbitrary real vector back onto the Unitary Fourier Torus |U_k| = 1."""
    d = v.shape[-1]
    spec = np.fft.rfft(v, n=d)
    mag = np.abs(spec)
    unit_spec = np.where(mag > 1e-14, spec / np.maximum(mag, 1e-14), 1.0 + 0j)
    unit_spec[0] = 1.0 if np.real(spec[0]) >= 0 else -1.0
    unit_spec[-1] = 1.0 if np.real(spec[-1]) >= 0 else -1.0
    return np.fft.irfft(unit_spec, n=d)


def resonator_factorize_3way(
    composite_psi: np.ndarray,
    codebook_a: np.ndarray,
    codebook_b: np.ndarray,
    codebook_c: np.ndarray,
    max_iters: int = 12,
    convergence_tol: float = 0.98,
    retry_on_failure: bool = True,
) -> Tuple[Tuple[int, int, int], int, float]:
    """
    Hierarchical ISTA Soft-Thresholding Fourier Resonator Network for factorizing
    a 3-way bound compositional Neuralese vector:
        psi = A[i*] (*) B[j*] (*) C[k*]
    Combines sub-codebook SNR partitioning (when M^2 > 0.45 * d) with signed ISTA
    soft-thresholding shrinkage in exact Parseval RFFT domain, factorizing 100^3 = 1,000,000
    combinatorial states in ~60-90 iterations (>10,000x speedup over brute force)!

    Implementation notes (2026-12-29):
    - C sub-blocks for one B block are evaluated as one batched BLAS matmul per
      step (bit-identical per-pair arithmetic, ~3x faster at M=512).
    - If the first threshold schedule (1.35*std) does not reach
      ``convergence_tol``, a deterministic second pass with threshold 2.0*std
      is attempted (``retry_on_failure=False`` disables it).  The returned
      similarity/cosine still is a reconstruction cosine, not a probability, and
      ``steps_used`` counts iterations across both attempts.
    """
    composite_psi = np.asarray(composite_psi, dtype=np.float64)
    codebook_a = np.array(codebook_a, dtype=np.float64, copy=True)
    codebook_b = np.array(codebook_b, dtype=np.float64, copy=True)
    codebook_c = np.array(codebook_c, dtype=np.float64, copy=True)
    if composite_psi.ndim != 1 or composite_psi.size < 4 or composite_psi.size % 2:
        raise ValueError("composite_psi must be a real 1-D even vector with dimension >= 4")
    d = composite_psi.size
    if not np.all(np.isfinite(composite_psi)):
        raise ValueError("composite_psi must contain only finite values")
    composite_norm = float(np.linalg.norm(composite_psi))
    if composite_norm <= 1e-15:
        raise ValueError("composite_psi must be nonzero")
    composite_psi = composite_psi / composite_norm
    for label, codebook in (("A", codebook_a), ("B", codebook_b), ("C", codebook_c)):
        if codebook.ndim != 2 or codebook.shape[0] == 0 or codebook.shape[1] != d:
            raise ValueError(f"codebook_{label.lower()} must be a nonempty [n, {d}] matrix")
        if not np.all(np.isfinite(codebook)):
            raise ValueError(f"codebook_{label.lower()} must contain only finite values")
        norms = np.linalg.norm(codebook, axis=1, keepdims=True)
        if np.any(norms <= 1e-15):
            raise ValueError(f"codebook_{label.lower()} rows must be nonzero")
        codebook /= norms
    mb, mc = len(codebook_b), len(codebook_c)
    f_psi = np.fft.rfft(composite_psi, n=d)
    fca = np.fft.rfft(codebook_a, n=d)
    fcb = np.fft.rfft(codebook_b, n=d)
    fcc = np.fft.rfft(codebook_c, n=d)
    # Conjugates are constant across iterations; premultiplying by the Parseval
    # weights lets every projection be one BLAS matmul without temporaries.
    fca_conj = np.conj(fca)
    fcb_conj = np.conj(fcb)
    fcc_conj = np.conj(fcc)

    wb = np.full(f_psi.shape[0], 2.0)
    wb[0] = 1.0
    wb[-1] = 1.0
    f_psi_w = f_psi * wb               # used as conj(fb*fc) * f_psi_w
    w_psi_conj = np.conj(f_psi) * wb   # used for reconstruction-similarity

    # Choose sub-block size <= sqrt(0.10 * d) so Step-1 `fb * fc` cross-talk has high SNR across d/2 complex bins!
    max_sub = max(4, int(np.sqrt(0.10 * d)))
    blk_b = max(1, int(np.ceil(mb / max_sub)))
    blk_c = max(1, int(np.ceil(mc / max_sub)))
    inner_iters = max(4, max_iters // 2)

    # Precompute the unit-phase seeds of every B and C sub-block once.
    b_seeds = np.empty((blk_b, f_psi.shape[0]), dtype=np.complex128)
    for bi in range(blk_b):
        fb_seed = np.sum(fcb[bi * mb // blk_b:(bi + 1) * mb // blk_b], axis=0)
        b_seeds[bi] = fb_seed / np.maximum(np.abs(fb_seed), 1e-12)
    c_seeds = np.empty((blk_c, f_psi.shape[0]), dtype=np.complex128)
    for ci in range(blk_c):
        fc_seed = np.sum(fcc[ci * mc // blk_c:(ci + 1) * mc // blk_c], axis=0)
        c_seeds[ci] = fc_seed / np.maximum(np.abs(fc_seed), 1e-12)

    def run_pass(threshold_mult: float):
        steps_used = 0
        best_indices = (0, 0, 0)
        best_sim = -1.0
        # All C sub-blocks for one B block are independent and advance in lockstep
        # with identical arithmetic (bit-for-bit same order per pair), so we run
        # them as one batch of shape [blk_c, n_freq].  This turns the inner loop
        # from blk_b*blk_c numpy matvecs into blk_b*inner_iters BLAS matrix-matrix
        # products.  The block scan order (B major, C minor) and the exact
        # iteration count reported on convergence are unchanged.
        for bi in range(blk_b):
            fb = np.broadcast_to(b_seeds[bi], (blk_c, f_psi.shape[0])).copy()
            fc = c_seeds.copy()
            conv_iter = np.full(blk_c, -1, dtype=np.int64)
            conv_idx = np.zeros((blk_c, 3), dtype=np.int64)
            conv_sim = np.zeros(blk_c, dtype=np.float64)

            for it in range(inner_iters):
                # Step A: `fb * fc` has at most `max_sub^2 <= 0.22 * d` terms -> high SNR on full codebook_a!
                qa = np.conj(fb * fc) * f_psi_w[None, :]
                sa = np.real(qa @ fca_conj.T) / d
                th_a = threshold_mult * np.std(sa, axis=1, keepdims=True)
                wa_s = np.sign(sa) * np.maximum(0.0, np.abs(sa) - th_a)
                tiny = np.max(np.abs(wa_s), axis=1) < 1e-12
                wa_s[tiny] = sa[tiny]
                fa = wa_s @ fca
                fa /= np.maximum(np.abs(fa), 1e-12)

                qb = np.conj(fa * fc) * f_psi_w[None, :]
                sb = np.real(qb @ fcb_conj.T) / d
                th_b = threshold_mult * np.std(sb, axis=1, keepdims=True)
                wb_s = np.sign(sb) * np.maximum(0.0, np.abs(sb) - th_b)
                tiny = np.max(np.abs(wb_s), axis=1) < 1e-12
                wb_s[tiny] = sb[tiny]
                fb = wb_s @ fcb
                fb /= np.maximum(np.abs(fb), 1e-12)

                qc = np.conj(fa * fb) * f_psi_w[None, :]
                sc = np.real(qc @ fcc_conj.T) / d
                th_c = threshold_mult * np.std(sc, axis=1, keepdims=True)
                wc_s = np.sign(sc) * np.maximum(0.0, np.abs(sc) - th_c)
                tiny = np.max(np.abs(wc_s), axis=1) < 1e-12
                wc_s[tiny] = sc[tiny]
                fc = wc_s @ fcc
                fc /= np.maximum(np.abs(fc), 1e-12)

                ia = np.argmax(sa, axis=1)
                ib = np.argmax(sb, axis=1)
                ic = np.argmax(sc, axis=1)
                combined = fca[ia] * fcb[ib] * fcc[ic]
                sims = np.clip(np.real(np.sum(combined * w_psi_conj[None, :], axis=1)) / d, -1.0, 1.0)

                better = int(np.argmax(sims))
                if sims[better] > best_sim:
                    best_sim = float(sims[better])
                    best_indices = (int(ia[better]), int(ib[better]), int(ic[better]))

                new_conv = (sims >= convergence_tol) & (conv_iter < 0)
                if np.any(new_conv):
                    loc = np.flatnonzero(new_conv)
                    conv_iter[loc] = it
                    conv_sim[loc] = sims[loc]
                    conv_idx[loc, 0] = ia[loc]
                    conv_idx[loc, 1] = ib[loc]
                    conv_idx[loc, 2] = ic[loc]

            nconv = np.flatnonzero(conv_iter >= 0)
            if len(nconv):
                # First C block in scan order that converged reproduces the exact
                # sequential early-return point (and its iteration count).
                p = int(nconv[0])
                steps_used = (bi * blk_c + p) * inner_iters + int(conv_iter[p]) + 1
                return (
                    (int(conv_idx[p, 0]), int(conv_idx[p, 1]), int(conv_idx[p, 2])),
                    float(conv_sim[p]),
                    steps_used,
                    True,
                )
            steps_used += blk_c * inner_iters

        return best_indices, best_sim, steps_used, False

    schedules = (1.35, 2.0) if retry_on_failure else (1.35,)
    overall_indices = (0, 0, 0)
    overall_sim = -1.0
    total_steps = 0
    for threshold_mult in schedules:
        idx, sim, steps, converged = run_pass(threshold_mult)
        total_steps += steps
        if converged:
            return idx, total_steps, sim
        if sim > overall_sim:
            overall_sim = sim
            overall_indices = idx
    return overall_indices, total_steps, overall_sim


def resonator_factorize_3way_checked(
    composite_psi: np.ndarray,
    codebook_a: np.ndarray,
    codebook_b: np.ndarray,
    codebook_c: np.ndarray,
    confidence_threshold: float = 0.5,
    **kwargs,
) -> dict:
    """Resonator factorization with a reconstruction-similarity gate.

    ``similarity`` is a normalized reconstruction cosine, not a calibrated
    probability that the triple is semantically correct. ``confident`` means
    only that this cosine meets ``confidence_threshold``. Thresholds must be
    calibrated on held-out data for the intended codebook and task.
    """
    if (isinstance(confidence_threshold, bool)
            or not isinstance(confidence_threshold, (int, float, np.integer, np.floating))
            or not np.isfinite(confidence_threshold)
            or not 0.0 <= float(confidence_threshold) <= 1.0):
        raise ValueError("confidence_threshold must be finite and in [0, 1]")
    indices, steps, sim = resonator_factorize_3way(
        composite_psi, codebook_a, codebook_b, codebook_c, **kwargs
    )
    return {
        "indices": indices,
        "steps": steps,
        "similarity": sim,
        "confidence_threshold": float(confidence_threshold),
        "confidence_semantics": "normalized_reconstruction_cosine_threshold_not_probability",
        "confident": bool(sim >= float(confidence_threshold)),
    }
