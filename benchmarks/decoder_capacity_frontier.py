"""Decoder capacity frontier: single-role vs greedy joint vs refined joint vs multi-start.

Measures per-capsule branch Top-1 (fraction of K roles decoded correctly) for:
  single       - decode_against_codebook(role) independently
  greedy       - decode_all_residual(..., refine_passes=0)
  refine8      - decode_all_residual(..., refine_passes=8)
  refine8_r4   - refine_passes=8 + 4 deterministic random-order restarts
                 (selected by least-squares explained energy)

Three blocks:
  A. d=1024, M=256, K in {32,64,96,128}, uniform weights U(0.5,1), fp16 URI round-trip
  B. d=4096, M=512, K in {192,256,320} (fewer trials; refine8 only)
  C. correlated codebooks at d=1024, M=256, K=64 (rank-64 shared component +
     residual multiplier noise in {0.0, 0.5, 1.0})

All results are owner-run synthetic experiments with fixed seeds; confidence
intervals are bootstrap percentile intervals over trials and are coarse at
these trial counts.  Output: decoder_capacity_frontier_results.jsonl

Run:  PYTHONPATH=src python benchmarks/decoder_capacity_frontier.py
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    decode_ntp_uri,
    encode_ntp_uri,
    sample_unitary_codebook,
)

OUT = os.path.join(os.path.dirname(__file__), "decoder_capacity_frontier_results.jsonl")
SEED = 20261230
RANK = 64


def _bootstrap_ci(values, rng, n_boot=2000):
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n < 2:
        return None
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 4),
            round(float(np.percentile(means, 97.5)), 4)]


def _eval_capsule(psi, dim, roles, names, cb, decoders):
    cap = HolographicThoughtCapsule(dim=dim)
    cap.psi = psi
    out = {}
    for name, kwargs in decoders.items():
        if name == "single":
            dec = {r: cap.decode_against_codebook(r, names, cb)[0][0] for r in roles}
        else:
            dec = {r: v[0] for r, v in cap.decode_all_residual(roles, names, cb, **kwargs).items()}
        out[name] = dec
    return out


def run_unitary_cells(dim, m, ks, trials, decoders, seed_offset=0):
    rows = []
    names = [f"c{i}" for i in range(m)]
    _, cb = sample_unitary_codebook(names, dim)
    for k_idx, k in enumerate(ks):
        roles = [f"r{i}" for i in range(k)]
        acc = {d: [] for d in decoders}
        ms = {d: 0.0 for d in decoders}
        rng = np.random.default_rng(SEED + seed_offset + k_idx * 7919)
        for _ in range(trials):
            cap = HolographicThoughtCapsule(dim=dim)
            idx = rng.choice(m, k, replace=False)
            ws = rng.uniform(0.5, 1.0, k)
            for i in range(k):
                cap.write_branch(roles[i], cb[idx[i]], float(ws[i]))
            cap, _ = decode_ntp_uri(encode_ntp_uri(cap, quantize_fp16=True))
            for dname, kwargs in decoders.items():
                t0 = time.perf_counter()
                dec = _eval_capsule(cap.psi, dim, roles, names, cb, {dname: kwargs})[dname]
                ms[dname] += time.perf_counter() - t0
                acc[dname].append(sum(dec[roles[i]] == names[idx[i]] for i in range(k)) / k)
        ci_rng = np.random.default_rng(SEED + 17)
        for dname in decoders:
            a = np.asarray(acc[dname])
            rows.append({
                "block": "unitary", "dim": dim, "m": m, "k": k, "d_over_k": round(dim / k, 2),
                "decoder": dname, "trials": trials,
                "mean_top1": round(float(a.mean()), 4),
                "sd_top1": round(float(a.std(ddof=1)), 4) if trials > 1 else None,
                "ci95_boot": _bootstrap_ci(acc[dname], ci_rng),
                "ms_per_capsule": round(1e3 * ms[dname] / trials, 1),
                "per_trial_top1": [round(float(x), 4) for x in acc[dname]],
            })
            print(json.dumps(rows[-1]), flush=True)
    return rows


def normalize_rows(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def correlated_codebook(rng, dim, noise, m=256):
    basis, _ = np.linalg.qr(rng.standard_normal((dim, RANK)))
    coeff = rng.standard_normal((m, RANK)) @ basis.T
    residual = rng.standard_normal((m, dim))
    return normalize_rows(coeff + noise * residual)


def run_correlated_cell(dim=1024, m=256, k=64, trials=5):
    rows = []
    roles = [f"r{i}" for i in range(k)]
    names = [f"c{i}" for i in range(m)]
    decoders = {
        "single": None,
        "greedy": {"refine_passes": 0},
        "refine8": {"refine_passes": 8},
        "refine8_r4": {"refine_passes": 8, "restarts": 4},
    }
    for noise in (0.0, 0.5, 1.0):
        acc = {d: [] for d in decoders}
        ms = {d: 0.0 for d in decoders}
        rng = np.random.default_rng(SEED + 9001)
        for _ in range(trials):
            cb = correlated_codebook(rng, dim, noise, m=m)
            cap = HolographicThoughtCapsule(dim=dim)
            idx = rng.choice(m, k, replace=False)
            ws = rng.uniform(0.5, 1.0, k)
            for i in range(k):
                cap.write_branch(roles[i], cb[idx[i]], float(ws[i]))
            cap, _ = decode_ntp_uri(encode_ntp_uri(cap, quantize_fp16=True))
            for dname, kwargs in decoders.items():
                t0 = time.perf_counter()
                if dname == "single":
                    dec = {r: cap.decode_against_codebook(r, names, cb)[0][0] for r in roles}
                else:
                    dec = {r: v[0] for r, v in cap.decode_all_residual(roles, names, cb, **kwargs).items()}
                ms[dname] += time.perf_counter() - t0
                acc[dname].append(sum(dec[roles[i]] == names[idx[i]] for i in range(k)) / k)
        ci_rng = np.random.default_rng(SEED + 23)
        for dname in decoders:
            a = np.asarray(acc[dname])
            rows.append({
                "block": "correlated", "dim": dim, "m": m, "k": k, "d_over_k": round(dim / k, 2),
                "rank": RANK, "residual_noise": noise,
                "decoder": dname, "trials": trials,
                "mean_top1": round(float(a.mean()), 4),
                "sd_top1": round(float(a.std(ddof=1)), 4) if trials > 1 else None,
                "ci95_boot": _bootstrap_ci(acc[dname], ci_rng),
                "ms_per_capsule": round(1e3 * ms[dname] / trials, 1),
                "per_trial_top1": [round(float(x), 4) for x in acc[dname]],
            })
            print(json.dumps(rows[-1]), flush=True)
    return rows


def main():
    rows = []
    rows += run_unitary_cells(
        dim=1024, m=256, ks=(32, 64, 96, 128), trials=6,
        decoders={
            "single": None,
            "greedy": {"refine_passes": 0},
            "refine8": {"refine_passes": 8},
            "refine8_r4": {"refine_passes": 8, "restarts": 4},
        },
        seed_offset=0,
    )
    rows += run_unitary_cells(
        dim=4096, m=512, ks=(192, 256, 320), trials=2,
        decoders={
            "single": None,
            "greedy": {"refine_passes": 0},
            "refine8": {"refine_passes": 8},
        },
        seed_offset=500,
    )
    rows += run_correlated_cell()
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
