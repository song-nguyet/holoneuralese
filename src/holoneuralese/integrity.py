"""Branch MAC integrity and codebook-based capsule reconstruction.

Two measured weaknesses of the bare capsule (falsification 2026-12-27, issue #3):
  1. No integrity: an attacker who knows a role vector flips that branch to an
     arbitrary value with alpha ~= 1.0.
  2. In selected spread-spectrum probes, the narrowband spectral detector
     had low detection and sanitization preserved most payload bits. This is
     a result for those probes, not proof that detection is impossible.

Fixes implemented here:
  1a. AuthenticatedCapsule: HMAC-SHA256 (truncated 16 bytes) over the
      quantized capsule vector + manifest + nonce, plus a per-branch HMAC
      over (role, quantized branch value, nonce). Any modification of psi on
      the wire -- including the alpha ~= 1.0 branch flip -- fails capsule
      verification. Per-branch tags bind a claimed/decoded candidate value
      to its role; verify them against the decoded codebook entry, not the
      noisy unbound vector (crosstalk makes exact quantization of the raw
      extraction impossible by construction).
  1b. Codebook reconstruction at the receiving boundary instead of relying
      on the narrowband detector:
      - project_quantized(): coordinate quantization + renormalization.
        Measured honestly: int8/int4 alone do NOT erase spread-spectrum
        bits (78-100% recovery); int2 degrades but also costs retrieval.
      - reconstruct_from_decoded(): decode each manifest branch against the
        codebook and rebuild psi from decoded values. In the tested probes,
        spread-spectrum bit recovery fell near chance while Top-1 retrieval
        remained high. This does not prove removal for arbitrary encoders or
        codebooks; a hidden payload can affect which valid entries are chosen.
"""

import hashlib
import hmac
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .unitary_hrr import (
    HolographicThoughtCapsule,
    bind,
    deterministic_role_vector,
)

TAG_BYTES = 16  # 128-bit truncated HMAC-SHA256, same as SharedKeyUnitaryCipher


def _quantize_fixed(vec: np.ndarray, scale: int = 32767) -> bytes:
    """Deterministic int16 fixed-point encoding of a (near-)unit vector."""
    v = np.asarray(vec, dtype=np.float64)
    q = np.clip(np.round(v * scale), -scale, scale).astype("<i2")
    return q.tobytes()


def _hmac_tag(key: bytes, *parts: bytes) -> bytes:
    h = hmac.new(key, digestmod=hashlib.sha256)
    for p in parts:
        h.update(len(p).to_bytes(4, "little"))
        h.update(p)
    return h.digest()[:TAG_BYTES]


@dataclass
class AuthenticatedCapsule:
    """A capsule sealed with a shared key: capsule MAC + per-branch MACs.

    Overhead: 16 bytes capsule tag + 16 bytes per branch + 16 byte nonce.
    """

    capsule: HolographicThoughtCapsule
    nonce: bytes
    capsule_tag: bytes
    branch_tags: Dict[str, bytes] = field(default_factory=dict)

    @property
    def overhead_bytes(self) -> int:
        return len(self.nonce) + len(self.capsule_tag) + sum(
            len(t) for t in self.branch_tags.values()
        )


def seal_capsule(
    capsule: HolographicThoughtCapsule,
    branch_values: Dict[str, np.ndarray],
    key: bytes,
    nonce: Optional[bytes] = None,
) -> AuthenticatedCapsule:
    """Seal `capsule` whose branches were written from `branch_values`.

    `branch_values` maps role -> the exact value vector written (unit-norm
    as stored by write_branch). The nonce must be unique per capsule under
    a given key; a random 16-byte nonce is generated when omitted.
    """
    if nonce is None:
        import os

        nonce = os.urandom(16)
    manifest = "\n".join(capsule.manifest_roles).encode("utf-8")
    capsule_tag = _hmac_tag(
        key, b"capsule", nonce, manifest, _quantize_fixed(capsule.psi, scale=8191)
    )
    branch_tags = {}
    for role, value in branch_values.items():
        v = np.asarray(value, dtype=np.float64)
        v = v / (np.linalg.norm(v) + 1e-15)
        branch_tags[role] = _hmac_tag(
            key, b"branch", nonce, role.encode("utf-8"), _quantize_fixed(v)
        )
    return AuthenticatedCapsule(
        capsule=capsule, nonce=nonce, capsule_tag=capsule_tag, branch_tags=branch_tags
    )


def verify_capsule(sealed: AuthenticatedCapsule, key: bytes) -> bool:
    """True iff psi + manifest are exactly as sealed. Any branch flip,
    coordinate edit, or manifest change fails verification."""
    manifest = "\n".join(sealed.capsule.manifest_roles).encode("utf-8")
    expected = _hmac_tag(
        key,
        b"capsule",
        sealed.nonce,
        manifest,
        _quantize_fixed(sealed.capsule.psi, scale=8191),
    )
    return hmac.compare_digest(expected, sealed.capsule_tag)


def verify_branch(
    sealed: AuthenticatedCapsule, role: str, candidate_value: np.ndarray, key: bytes
) -> bool:
    """True iff `candidate_value` is the exact value sealed for `role`.

    Verify against the decoded codebook entry (or otherwise claimed exact
    value), not the raw unbound vector: superposition crosstalk means the
    extraction never quantizes to the original bytes.
    """
    tag = sealed.branch_tags.get(role)
    if tag is None:
        return False
    v = np.asarray(candidate_value, dtype=np.float64)
    v = v / (np.linalg.norm(v) + 1e-15)
    expected = _hmac_tag(
        key, b"branch", sealed.nonce, role.encode("utf-8"), _quantize_fixed(v)
    )
    return hmac.compare_digest(expected, tag)


def reconstruct_with_audit(
    capsule: HolographicThoughtCapsule,
    names: List[str],
    codebook: np.ndarray,
    *,
    joint: bool = True,
    refine_passes: int = 0,
    restarts: int = 0,
    fit_amplitudes: bool = False,
) -> Tuple[HolographicThoughtCapsule, Dict[str, Tuple[str, float]], Dict[str, object]]:
    """Run structural reconstruction and report what energy it removed.

    Returns ``(rebuilt, decoded, metrics)``. ``metrics`` reports original,
    rebuilt and residual L2 energy, residual/rebuilt energy fractions, cosine
    between original and rebuilt vectors, max absolute residual, and the
    decoded mapping. This is an audit of the projection's effect for a given
    authoritative codebook, not a guarantee that hidden payloads are removed
    for arbitrary encoders/codebooks.
    """
    rebuilt, decoded = reconstruct_from_decoded(
        capsule, names, codebook,
        joint=joint, refine_passes=refine_passes, restarts=restarts,
        fit_amplitudes=fit_amplitudes,
    )
    psi = np.asarray(capsule.psi, dtype=np.float64)
    rebuilt_psi = np.asarray(rebuilt.psi, dtype=np.float64)
    if psi.shape != rebuilt_psi.shape or not np.all(np.isfinite(psi)):
        raise ValueError("capsule psi must be finite and match rebuilt shape")
    residual = psi - rebuilt_psi
    original_energy = float(np.dot(psi, psi))
    rebuilt_energy = float(np.dot(rebuilt_psi, rebuilt_psi))
    residual_energy = float(np.dot(residual, residual))
    if original_energy > 0.0:
        residual_fraction = residual_energy / original_energy
        rebuilt_fraction = rebuilt_energy / original_energy
    else:
        residual_fraction = 0.0
        rebuilt_fraction = 0.0
    norm_product = original_energy * rebuilt_energy
    cosine = (
        float(np.dot(psi, rebuilt_psi) / np.sqrt(norm_product))
        if norm_product > 0.0 else 0.0
    )
    metrics = {
        "original_energy": original_energy,
        "rebuilt_energy": rebuilt_energy,
        "residual_energy": residual_energy,
        "residual_energy_fraction": residual_fraction,
        "rebuilt_energy_fraction": rebuilt_fraction,
        "cosine_with_rebuilt": cosine,
        "max_abs_residual": (
            float(np.max(np.abs(residual))) if residual.size else 0.0
        ),
        "roles": list(capsule.manifest_roles),
    }
    return rebuilt, decoded, metrics


def project_quantized(psi: np.ndarray, bits: int = 4) -> np.ndarray:
    """Coordinate-quantize psi to `bits` bits and renormalize to its norm.

    Honest limit (measured 2026-12-27): this alone does not erase
    spread-spectrum payloads at int8/int4. Use reconstruct_from_decoded()
    for structural erasure; quantization is a bandwidth tool.
    """
    if type(bits) is not int or not 2 <= bits <= 64:
        raise ValueError("bits must be an integer in [2, 64]")
    vec = np.asarray(psi, dtype=np.float64)
    if vec.ndim != 1 or vec.size == 0:
        raise ValueError("psi must be a nonempty one-dimensional vector")
    if not np.all(np.isfinite(vec)):
        raise ValueError("psi must contain only finite values")
    levels = 2**bits - 1
    scale = float(np.max(np.abs(vec))) + 1e-15
    q = np.round(vec / scale * (levels / 2)) / (levels / 2) * scale
    return q * (np.linalg.norm(vec) / (np.linalg.norm(q) + 1e-15))


def reconstruct_from_decoded(
    capsule: HolographicThoughtCapsule,
    names: List[str],
    codebook: np.ndarray,
    *,
    joint: bool = True,
    refine_passes: int = 0,
    restarts: int = 0,
    fit_amplitudes: bool = False,
) -> Tuple[HolographicThoughtCapsule, Dict[str, Tuple[str, float]]]:
    """Project psi onto the valid branch subspace at the receiving boundary.

    Each manifest branch is decoded against the codebook and psi is rebuilt
    from the selected values. This suppresses components that do not survive
    reconstruction in the tested codebook setup, but is not a universal
    steganography guarantee: a payload can influence candidate selection.
    Returns (rebuilt capsule, {role: (name, cosine)}). Requires the manifest
    and codebook; branches whose true value is absent are replaced by their
    nearest entry, so apply this only where the codebook is authoritative.

    With ``joint=True`` (the default) multi-role manifests are decoded with
    ``decode_all_residual``: cross-talk from the other branches is cancelled
    before each role is scored, which keeps reconstruction Top-1 high at loads
    where single-role unbinding degrades. The reported cosine is then the
    residual-adjusted cosine, not the raw unbind similarity. Pass
    ``joint=False`` for the legacy independent per-role decode. The optional
    ``refine_passes`` / ``restarts`` are forwarded to the joint decoder (see
    ``decode_all_residual``); they are ignored when ``joint=False``.

    ``fit_amplitudes=False`` (default) rebuilds every selected branch with
    unit weight, matching the original structural-projection behavior.
    ``fit_amplitudes=True`` jointly least-squares-fits branch amplitudes over
    all selected manifest branches (shared ``_fit_chosen_branches`` fit) and
    writes those weights, preserving unequal or negative branch weights on
    clean capsules. This is an explicit tradeoff: fitting amplitudes can also
    absorb a small component of an additive payload into the rebuilt branch
    subspace, so measure the steganography/redaction tradeoff before enabling
    it in a sanitization pipeline.
    """
    if type(fit_amplitudes) is not bool:
        raise ValueError("fit_amplitudes must be a bool")
    rebuilt = HolographicThoughtCapsule(
        dim=capsule.dim, namespace_seed=capsule.namespace_seed
    )
    decoded: Dict[str, Tuple[str, float]] = {}
    index = {n: i for i, n in enumerate(names)}
    roles = list(capsule.manifest_roles)
    if joint and len(roles) > 1:
        unique_roles = list(dict.fromkeys(roles))
        joint_decoded = capsule.decode_all_residual(
            unique_roles, names, codebook,
            refine_passes=refine_passes, restarts=restarts,
        )
        for role in roles:
            decoded[role] = joint_decoded[role]
    else:
        for role in roles:
            ranked = capsule.decode_against_codebook(role, names, codebook)
            name, sim = ranked[0]
            decoded[role] = (name, sim)
    if fit_amplitudes and roles:
        chosen = [decoded[role][0] for role in roles]
        coef, _rhs, cb, picks = capsule._fit_chosen_branches(
            roles, names, codebook, chosen
        )
        for pos, role in enumerate(roles):
            row = cb[int(picks[pos])]
            row_norm = float(np.linalg.norm(row))
            rebuilt.write_branch(
                role, row, float(coef[pos] * row_norm)
            )
    else:
        for role in roles:
            name = decoded[role][0]
            rebuilt.write_branch(role, codebook[index[name]])
    return rebuilt, decoded
