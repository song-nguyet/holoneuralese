"""Prepared shared-codebook decoder and vectorized spectral scoring benchmark.

Compares the pre-refactor joint decoder implementation (``legacy``, copied
verbatim from the previous capsule methods) with the optimized capsule methods
and the reusable :class:`JointCodebookDecoder` on fixed-seed synthetic capsules.

Dimensions/cells (d, M, K):
  (1024, 256, 16), (1024, 256, 48), (1024, 256, 128), (2048, 512, 96)
for refine_passes in {0, 8}; 2 fixed-seed trials/cell, 2 timed calls/variant/
trial (median reported), rotated variant order per repeat.

Variants:
  legacy_top1        old decode_all_residual (built full ranked lists then took top-1)
  legacy_ranked      old decode_all_residual_ranked
  capsule_top1       new capsule.decode_all_residual
  capsule_checked    new capsule.decode_all_residual_checked
  capsule_ranked     new capsule.decode_all_residual_ranked
  prepared_top1      reused JointCodebookDecoder.decode (warm role cache)
  prepared_checked   reused JointCodebookDecoder.decode_checked
  prepared_ranked    reused JointCodebookDecoder.decode_ranked

Also verifies that new and legacy decoders return the same top-1 concepts and
that the ranked cosine matrices agree within floating-point tolerance.

All numbers are owner-run synthetic timings on one Android/Termux device;
timings are device- and load-dependent and not independently replicated.

Output: benchmarks/joint_decoder_prepared_results.jsonl
Run:    PYTHONPATH=src python benchmarks/joint_decoder_prepared.py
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
    JointCodebookDecoder,
    sample_unitary_codebook,
)
from holoneuralese.unitary_hrr import deterministic_role_vector

OUT = os.path.join(os.path.dirname(__file__), "joint_decoder_prepared_results.jsonl")
SEED = 20261230
CELLS = ((1024, 256, 16), (1024, 256, 48), (1024, 256, 128), (2048, 512, 96))
REFINES = (0, 8)
TRIALS = 2
REPEATS = 2


def legacy_decode_ranked(cap, roles, names, cb, refine_passes=0, restarts=0):
    """Pre-refactor decode_all_residual_ranked, kept here as the baseline."""
    if len(set(roles)) != len(roles):
        raise ValueError("roles must not contain duplicates")
    if type(refine_passes) is not int or not 0 <= refine_passes <= 256:
        raise ValueError("refine_passes must be an integer in [0, 256]")
    if type(restarts) is not int or not 0 <= restarts <= 64:
        raise ValueError("restarts must be an integer in [0, 64]")
    if not roles:
        return {}
    cb = np.asarray(cb, dtype=np.float64)
    cb_norms = np.linalg.norm(cb, axis=1)
    role_vecs = [deterministic_role_vector(r, cap.dim, cap.namespace_seed) for r in roles]
    f_roles = np.fft.rfft(np.vstack(role_vecs), axis=1)
    f_cb = np.fft.rfft(cb, axis=1)
    f_psi = np.fft.rfft(cap.psi)
    w = np.full(f_psi.shape[0], 2.0)
    w[0] = 1.0
    w[-1] = 1.0
    f_cb_conj_w = np.conj(f_cb) * w[None, :]
    inv_norms = 1.0 / (cb_norms + 1e-15)
    n_roles = len(roles)
    start_spec = np.conj(f_roles) * f_psi[None, :]
    start_scores = np.abs(np.real(start_spec @ f_cb_conj_w.T) / cap.dim) * inv_norms[None, :]
    order = np.argsort(-np.max(start_scores, axis=1))
    picks = {}
    amps = {}

    def greedy_from_order(order_seq):
        residual = f_psi.copy()
        local = np.zeros(n_roles, dtype=np.int64)
        for idx in order_seq:
            idx = int(idx)
            spec = np.conj(f_roles[idx]) * residual
            s = np.real(f_cb_conj_w @ spec) / cap.dim * inv_norms
            j = int(np.argmax(np.abs(s)))
            amp = float(s[j]) / cb_norms[j]
            local[idx] = j
            residual -= f_roles[idx] * (amp * f_cb[j])
        return local

    if refine_passes > 0 or restarts > 0:
        ridge = 1e-9 * np.eye(n_roles)

        def fit_amplitudes(fb):
            fw = np.conj(fb) * w[None, :]
            gram = np.real(fw @ fb.T) / cap.dim
            rhs = np.real(fw @ f_psi) / cap.dim
            try:
                coef = np.linalg.solve(gram + ridge, rhs)
            except np.linalg.LinAlgError:
                coef = np.linalg.lstsq(gram, rhs, rcond=None)[0]
            return coef, float(np.dot(rhs, coef))

        def solve_from_order(order_seq):
            local_picks = greedy_from_order(order_seq)
            f_bound = f_roles * f_cb[local_picks]
            coef, energy = fit_amplitudes(f_bound)
            for _ in range(refine_passes):
                combined = coef @ f_bound
                residual = f_psi - combined
                specs = np.conj(f_roles) * (residual[None, :] + coef[:, None] * f_bound)
                u_mat = np.fft.irfft(specs, n=cap.dim, axis=1)
                scores = (u_mat @ cb.T) / (cb_norms[None, :] + 1e-15)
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
            total_energy = float(np.sum(cap.psi * cap.psi))
            near_exact = best_solution[3] >= (1.0 - 1e-6) * total_energy
            if not near_exact:
                rng = np.random.default_rng(0x5EED + 131 * n_roles + cap.dim)
                for _ in range(restarts):
                    cand = solve_from_order(rng.permutation(n_roles))
                    if cand[3] > best_solution[3]:
                        best_solution = cand
        picks_arr, coef, f_bound = best_solution[0], best_solution[1], best_solution[2]
        for i in range(n_roles):
            picks[i] = int(picks_arr[i])
            amps[i] = float(coef[i])
        residual_hat = f_psi - coef @ f_bound
    else:
        residual_hat = f_psi.copy()
        for idx in order:
            idx = int(idx)
            spec = np.conj(f_roles[idx]) * residual_hat
            s = np.real(f_cb_conj_w @ spec) / cap.dim * inv_norms
            j = int(np.argmax(np.abs(s)))
            amp = float(s[j]) / cb_norms[j]
            picks[idx] = j
            amps[idx] = amp
            residual_hat -= f_roles[idx] * (amp * f_cb[j])

    ranked_out = {}
    for idx in range(n_roles):
        j = picks[idx]
        own = f_roles[idx] * (amps[idx] * f_cb[j])
        u = np.fft.irfft(np.conj(f_roles[idx]) * (residual_hat + own), n=cap.dim)
        nrm = float(np.linalg.norm(u)) + 1e-15
        s = np.clip((cb @ u) / (cb_norms * nrm), -1.0, 1.0)
        order_c = np.argsort(-np.abs(s))
        ranked_out[roles[idx]] = [(names[int(k)], float(s[int(k)])) for k in order_c]
    return ranked_out


def legacy_top1(cap, roles, names, cb, refine_passes):
    ranked = legacy_decode_ranked(cap, roles, names, cb, refine_passes=refine_passes)
    return {r: ranked[r][0] for r in roles}


def main():
    rows = []
    total_top_mismatch = 0
    max_cos_diff = 0.0
    for dim, m, k in CELLS:
        names = [f"c{i}" for i in range(m)]
        _, cb = sample_unitary_codebook(names, dim, SEED)
        roles = [f"r{j}" for j in range(k)]
        for refine in REFINES:
            variant_times = {
                name: [] for name in (
                    "legacy_top1", "legacy_ranked", "capsule_top1",
                    "capsule_checked", "capsule_ranked", "prepared_top1",
                    "prepared_checked", "prepared_ranked",
                )
            }
            prepare_ms = []
            cold_ms = []
            legacy_top1_acc = []
            for trial in range(TRIALS):
                rng = np.random.default_rng(SEED + 1009 * trial + k * 17 + dim)
                idx = rng.choice(m, k, replace=False)
                ws = rng.uniform(0.5, 1.0, k)
                cap = HolographicThoughtCapsule(dim=dim, namespace_seed=SEED)
                for j in range(k):
                    cap.write_branch(roles[j], cb[idx[j]], float(ws[j]))

                t0 = time.perf_counter()
                dec = JointCodebookDecoder(
                    names, cb, dim=dim, namespace_seed=SEED
                )
                prepare_ms.append((time.perf_counter() - t0) * 1000.0)
                t0 = time.perf_counter()
                dec.decode(cap.psi, roles, refine_passes=refine)
                cold_ms.append((time.perf_counter() - t0) * 1000.0)

                fns = {
                    "legacy_top1": lambda: legacy_top1(
                        cap, roles, names, cb, refine
                    ),
                    "legacy_ranked": lambda: legacy_decode_ranked(
                        cap, roles, names, cb, refine_passes=refine
                    ),
                    "capsule_top1": lambda: cap.decode_all_residual(
                        roles, names, cb, refine_passes=refine
                    ),
                    "capsule_checked": lambda: cap.decode_all_residual_checked(
                        roles, names, cb, refine_passes=refine
                    ),
                    "capsule_ranked": lambda: cap.decode_all_residual_ranked(
                        roles, names, cb, refine_passes=refine
                    ),
                    "prepared_top1": lambda: dec.decode(
                        cap.psi, roles, refine_passes=refine
                    ),
                    "prepared_checked": lambda: dec.decode_checked(
                        cap.psi, roles, refine_passes=refine
                    ),
                    "prepared_ranked": lambda: dec.decode_ranked(
                        cap.psi, roles, refine_passes=refine
                    ),
                }
                keys = list(fns)
                per_variant = {name: [] for name in keys}
                for rep in range(REPEATS):
                    shift = rep % len(keys)
                    for name in keys[shift:] + keys[:shift]:
                        t0 = time.perf_counter()
                        fns[name]()
                        per_variant[name].append((time.perf_counter() - t0) * 1000.0)
                for name, samples in per_variant.items():
                    variant_times[name].append(statistics.median(samples))

                # Correctness check against the legacy implementation.
                leg = legacy_decode_ranked(cap, roles, names, cb, refine_passes=refine)
                cap_rank = cap.decode_all_residual_ranked(
                    roles, names, cb, refine_passes=refine
                )
                prep_rank = dec.decode_ranked(cap.psi, roles, refine_passes=refine)
                legacy_top1_acc.append(
                    sum(leg[roles[i]][0][0] == names[idx[i]] for i in range(k)) / k
                )
                for i, role in enumerate(roles):
                    if leg[role][0][0] != cap_rank[role][0][0]:
                        total_top_mismatch += 1
                    if leg[role][0][0] != prep_rank[role][0][0]:
                        total_top_mismatch += 1
                    # Compare full candidate order and cosines.
                    for candidate_rank in (cap_rank, prep_rank):
                        if [n for n, _ in leg[role]] != [n for n, _ in candidate_rank[role]]:
                            total_top_mismatch += 1
                        diffs = [
                            abs(a[1] - b[1])
                            for a, b in zip(leg[role], candidate_rank[role])
                        ]
                        max_cos_diff = max(max_cos_diff, max(diffs))

            mean_ms = {
                name: round(statistics.mean(samples), 2)
                for name, samples in variant_times.items()
            }
            legacy_base = mean_ms["legacy_top1"]
            legacy_rank_base = mean_ms["legacy_ranked"]
            row = {
                "experiment": "joint_decoder_prepared",
                "dim": dim, "m": m, "k": k, "d_over_k": round(dim / k, 2),
                "refine_passes": refine, "trials": TRIALS, "repeats": REPEATS,
                "role_cache_size": 1024,
                "legacy_mean_top1": round(statistics.mean(legacy_top1_acc), 4),
                "prepare_ms": round(statistics.mean(prepare_ms), 2),
                "cold_prepared_top1_ms": round(statistics.mean(cold_ms), 2),
                "mean_ms": mean_ms,
                "speedup_vs_legacy_top1": {
                    name: round(legacy_base / mean_ms[name], 2)
                    for name in ("capsule_top1", "capsule_checked",
                                 "prepared_top1", "prepared_checked")
                },
                "speedup_vs_legacy_ranked": {
                    name: round(legacy_rank_base / mean_ms[name], 2)
                    for name in ("capsule_ranked", "prepared_ranked")
                },
                "top1_mismatches_total_so_far": total_top_mismatch,
                "max_abs_cosine_diff_so_far": float(f"{max_cos_diff:.3e}"),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    if total_top_mismatch:
        raise SystemExit(f"correctness mismatch: {total_top_mismatch}")


if __name__ == "__main__":
    main()
