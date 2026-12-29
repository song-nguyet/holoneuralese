"""Benchmark the batched resonator and its retry schedule.

Part 1 (speed): one clean composite per codebook size M=60/128/256/512,
d=1024.  Runs the previous sequential block loop (baseline implementation
kept here for A/B comparison) and the new batched ``resonator_factorize_3way``
(retry disabled so both stop at the first converged block pair).
Part 2 (robustness): 6 seeded random composites at M=256, comparing
``retry_on_failure=False`` (primary 1.35*std schedule only) with the default
retry schedule, which adds a 2.0*std pass only when the first does not reach
convergence.

Run:  PYTHONPATH=src python benchmarks/resonator_batched_retry.py
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import bind, resonator_factorize_3way, sample_unitary_codebook

OUT = os.path.join(os.path.dirname(__file__), "resonator_batched_retry_results.jsonl")


def sequential_baseline(psi, a, b, c, max_iters=12, tol=0.98):
    """Verbatim pre-2026-12-29 sequential block resonator for comparison."""
    psi = np.asarray(psi, dtype=np.float64)
    psi = psi / np.linalg.norm(psi)
    a = np.array(a, dtype=np.float64, copy=True)
    b = np.array(b, dtype=np.float64, copy=True)
    c = np.array(c, dtype=np.float64, copy=True)
    for m in (a, b, c):
        m /= np.linalg.norm(m, axis=1, keepdims=True)
    d = psi.size
    f_psi = np.fft.rfft(psi)
    fca = np.fft.rfft(a)
    fcb = np.fft.rfft(b)
    fcc = np.fft.rfft(c)
    wb = np.full(f_psi.shape[0], 2.0)
    wb[0] = 1.0
    wb[-1] = 1.0
    mb, mc = len(b), len(c)
    max_sub = max(4, int(np.sqrt(0.10 * d)))
    blk_b = max(1, int(np.ceil(mb / max_sub)))
    blk_c = max(1, int(np.ceil(mc / max_sub)))
    steps = 0
    best_indices = (0, 0, 0)
    best_sim = -1.0
    for bi in range(blk_b):
        b_slice = slice(bi * mb // blk_b, (bi + 1) * mb // blk_b)
        for ci in range(blk_c):
            c_slice = slice(ci * mc // blk_c, (ci + 1) * mc // blk_c)
            fb = np.sum(fcb[b_slice], axis=0)
            fb /= np.maximum(np.abs(fb), 1e-12)
            fc = np.sum(fcc[c_slice], axis=0)
            fc /= np.maximum(np.abs(fc), 1e-12)
            for _ in range(max(4, max_iters // 2)):
                steps += 1
                qa = (np.conj(fb * fc) * f_psi) * wb
                sa = np.real(fca @ np.conj(qa)) / d
                th = 1.35 * np.std(sa)
                ws = np.sign(sa) * np.maximum(0.0, np.abs(sa) - th)
                if np.max(np.abs(ws)) < 1e-12:
                    ws = sa
                fa = ws @ fca
                fa /= np.maximum(np.abs(fa), 1e-12)
                qb = (np.conj(fa * fc) * f_psi) * wb
                sb = np.real(fcb @ np.conj(qb)) / d
                th = 1.35 * np.std(sb)
                ws = np.sign(sb) * np.maximum(0.0, np.abs(sb) - th)
                if np.max(np.abs(ws)) < 1e-12:
                    ws = sb
                fb = ws @ fcb
                fb /= np.maximum(np.abs(fb), 1e-12)
                qc = (np.conj(fa * fb) * f_psi) * wb
                sc = np.real(fcc @ np.conj(qc)) / d
                th = 1.35 * np.std(sc)
                ws = np.sign(sc) * np.maximum(0.0, np.abs(sc) - th)
                if np.max(np.abs(ws)) < 1e-12:
                    ws = sc
                fc = ws @ fcc
                fc /= np.maximum(np.abs(fc), 1e-12)
                ia, ib, ic = int(np.argmax(sa)), int(np.argmax(sb)), int(np.argmax(sc))
                sim = float(np.clip(
                    np.real(np.sum((fca[ia] * fcb[ib] * fcc[ic]) * np.conj(f_psi) * wb)) / d,
                    -1.0, 1.0,
                ))
                if sim > best_sim:
                    best_sim = sim
                    best_indices = (ia, ib, ic)
                if sim >= tol:
                    return best_indices, steps, sim
    return best_indices, steps, best_sim


def speed_cells():
    rows = []
    for m in (60, 128, 256, 512):
        _, a = sample_unitary_codebook([f"a{i}" for i in range(m)], 1024)
        _, b = sample_unitary_codebook([f"b{i}" for i in range(m)], 1024)
        _, c = sample_unitary_codebook([f"c{i}" for i in range(m)], 1024)
        idx = (17, m // 2, m - 1)
        psi = bind(bind(a[idx[0]], b[idx[1]]), c[idx[2]])
        t0 = time.perf_counter()
        r_base = sequential_baseline(psi, a, b, c)
        t_base = time.perf_counter() - t0
        t0 = time.perf_counter()
        r_new = resonator_factorize_3way(psi, a, b, c, retry_on_failure=False)
        t_new = time.perf_counter() - t0
        rows.append({
            "kind": "speed", "dim": 1024, "m": m,
            "baseline_ok": r_base[0] == idx, "baseline_steps": r_base[1],
            "baseline_sec": round(t_base, 2),
            "batched_ok": r_new[0] == idx, "batched_steps": r_new[1],
            "batched_sec": round(t_new, 2),
            "speedup": round(t_base / max(t_new, 1e-9), 2),
            "identical_result": (r_base[0] == r_new[0] and r_base[1] == r_new[1]
                                 and abs(r_base[2] - r_new[2]) < 1e-12),
        })
        print(json.dumps(rows[-1]), flush=True)
    return rows


def _retry_trial(idx, a, b, c, m):
    psi = bind(bind(a[idx[0]], b[idx[1]]), c[idx[2]])
    t0 = time.perf_counter()
    r_off = resonator_factorize_3way(psi, a, b, c, retry_on_failure=False)
    t_off = time.perf_counter() - t0
    t0 = time.perf_counter()
    r_on = resonator_factorize_3way(psi, a, b, c, retry_on_failure=True)
    t_on = time.perf_counter() - t0
    return {
        "index": list(idx),
        "primary_ok": r_off[0] == idx, "primary_steps": r_off[1],
        "primary_sec": round(t_off, 2),
        "retry_ok": r_on[0] == idx, "retry_steps": r_on[1],
        "retry_sec": round(t_on, 2),
    }


def retry_cells():
    m, d = 256, 1024
    _, a = sample_unitary_codebook([f"a{i}" for i in range(m)], d)
    _, b = sample_unitary_codebook([f"b{i}" for i in range(m)], d)
    _, c = sample_unitary_codebook([f"c{i}" for i in range(m)], d)
    cases = [(10, 26, 47)]  # seeded case known to miss convergence without retry
    rng = np.random.default_rng(999)
    for _ in range(11):
        cases.append(tuple(int(x) for x in rng.integers(0, m, 3)))
    rows = []
    for idx in cases:
        rows.append(_retry_trial(idx, a, b, c, m))
    summary = {
        "kind": "retry_robustness", "dim": d, "m": m, "trials": len(rows),
        "primary_only_top1": round(sum(r["primary_ok"] for r in rows) / len(rows), 4),
        "with_retry_top1": round(sum(r["retry_ok"] for r in rows) / len(rows), 4),
    }
    print(json.dumps(summary), flush=True)
    for row in rows:
        if not row["primary_ok"]:
            print(json.dumps({"kind": "retry_rescued", **row}), flush=True)
    return rows + [summary]


def main():
    rows = speed_cells() + retry_cells()
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
