"""Incremental Gram/rhs update in block-coordinate refinement benchmark.

Compares the previous full-Gram-per-pass refinement reference (copied into
this script) with the new incremental update (only changed rows/columns of
the Parseval Gram matrix and rhs are recomputed) on fixed-seed clean synthetic
capsules.

Protocol: d=1024, M=256 unit-unitary codebook (seed=20301230), equal unit
weights, K in {48,96,112,128}, refine_passes=8, 3 trials/cell, 2 timed calls
per variant/trial (median). Decoded mappings and cosines are compared.

Run: PYTHONPATH=src python benchmarks/incremental_refine_gram.py
Output: benchmarks/incremental_refine_gram_results.jsonl
"""
import json
import os
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    sample_unitary_codebook,
)
from holoneuralese.unitary_hrr import deterministic_role_vector

OUT = os.path.join(os.path.dirname(__file__), "incremental_refine_gram_results.jsonl")
D, M, SEED = 1024, 256, 20301230
KS = (48, 96, 112, 128)


def full_refit_reference(cap, roles, names, cb, refine_passes=8):
    """Pre-optimization refinement: recompute full K x K Gram each pass."""
    dim = cap.dim
    cb = np.asarray(cb, dtype=np.float64)
    cb_norms = np.linalg.norm(cb, axis=1)
    role_vecs = [deterministic_role_vector(r, dim, cap.namespace_seed) for r in roles]
    f_roles = np.fft.rfft(np.vstack(role_vecs), axis=1)
    f_cb = np.fft.rfft(cb, axis=1)
    f_psi = np.fft.rfft(cap.psi)
    w = np.full(f_psi.shape[0], 2.0)
    w[0] = 1.0
    w[-1] = 1.0
    f_cb_conj_w = np.conj(f_cb) * w[None, :]
    inv_norms = 1.0 / (cb_norms + 1e-15)
    n_roles = len(roles)
    f_roles_conj = np.conj(f_roles)
    start_extract = np.fft.irfft(f_roles_conj * f_psi[None, :], n=dim, axis=1)
    start_scores = np.abs(start_extract @ cb.T) * inv_norms[None, :]
    order = np.argsort(-np.max(start_scores, axis=1))
    ridge = 1e-9 * np.eye(n_roles)

    def fit(fb):
        fw = np.conj(fb) * w[None, :]
        gram = np.real(fw @ fb.T) / dim
        rhs = np.real(fw @ f_psi) / dim
        try:
            coef = np.linalg.solve(gram + ridge, rhs)
        except np.linalg.LinAlgError:
            coef = np.linalg.lstsq(gram, rhs, rcond=None)[0]
        return coef, float(np.dot(rhs, coef))

    residual = f_psi.copy()
    picks = np.zeros(n_roles, dtype=np.int64)
    for idx in order:
        idx = int(idx)
        spec = f_roles_conj[idx] * residual
        s = np.real(f_cb_conj_w @ spec) / dim * inv_norms
        j = int(np.argmax(np.abs(s)))
        amp = float(s[j]) / cb_norms[j]
        picks[idx] = j
        residual -= f_roles[idx] * (amp * f_cb[j])
    f_bound = f_roles * f_cb[picks]
    coef, energy = fit(f_bound)
    for _ in range(refine_passes):
        combined = coef @ f_bound
        residual = f_psi - combined
        specs = f_roles_conj * (residual[None, :] + coef[:, None] * f_bound)
        u_mat = np.fft.irfft(specs, n=dim, axis=1)
        scores = (u_mat @ cb.T) / (cb_norms[None, :] + 1e-15)
        new_picks = np.argmax(np.abs(scores), axis=1)
        changed = np.flatnonzero(new_picks != picks)
        if changed.size == 0:
            break
        picks[changed] = new_picks[changed]
        f_bound[changed] = f_roles[changed] * f_cb[new_picks[changed]]
        coef, energy = fit(f_bound)
    residual_hat = f_psi - coef @ f_bound
    own = coef[:, None] * f_bound
    specs_final = f_roles_conj * (residual_hat[None, :] + own)
    u_mat = np.fft.irfft(specs_final, n=dim, axis=1)
    row_norms = np.linalg.norm(u_mat, axis=1) + 1e-15
    scores = (u_mat @ cb.T) / (row_norms[:, None] * cb_norms[None, :])
    np.clip(scores, -1.0, 1.0, out=scores)
    best = np.argmax(np.abs(scores), axis=1)
    return {
        roles[i]: (names[int(best[i])], float(scores[i, int(best[i])]))
        for i in range(n_roles)
    }


def main():
    names = [f"inc-concept-{i}" for i in range(M)]
    _, cb = sample_unitary_codebook(names, D, SEED)
    rows = []
    for k in KS:
        roles = [f"inc-role-{j}" for j in range(k)]
        old_ms, new_ms = [], []
        max_cos_diff = 0.0
        same_concepts = True
        for trial in range(3):
            rng = np.random.default_rng(SEED + 101 * k + trial)
            ids = rng.choice(M, k, replace=False)
            ws = rng.uniform(0.5, 1.0, k)
            cap = HolographicThoughtCapsule(dim=D, namespace_seed=SEED)
            for j in range(k):
                cap.write_branch(roles[j], cb[int(ids[j])], float(ws[j]))
            old = full_refit_reference(cap, roles, names, cb, refine_passes=8)
            new = cap.decode_all_residual(
                roles, names, cb, refine_passes=8
            )
            for role in roles:
                if old[role][0] != new[role][0]:
                    same_concepts = False
                max_cos_diff = max(
                    max_cos_diff, abs(old[role][1] - new[role][1])
                )
            for _ in range(2):
                t0 = time.perf_counter()
                full_refit_reference(cap, roles, names, cb, refine_passes=8)
                old_ms.append((time.perf_counter() - t0) * 1000.0)
                t0 = time.perf_counter()
                cap.decode_all_residual(roles, names, cb, refine_passes=8)
                new_ms.append((time.perf_counter() - t0) * 1000.0)
        row = {
            "experiment": "incremental_refine_gram",
            "dim": D, "codebook": M, "K": k, "refine_passes": 8,
            "trials": 3, "repeats": 2,
            "old_full_refit_ms": round(statistics.median(old_ms), 2),
            "new_incremental_ms": round(statistics.median(new_ms), 2),
            "speedup": round(statistics.median(old_ms)
                             / statistics.median(new_ms), 2),
            "same_concepts": bool(same_concepts),
            "max_abs_cosine_diff": float(max_cos_diff),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
