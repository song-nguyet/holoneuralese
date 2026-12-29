"""Decoder counting-bound study: does the refined joint decoder track K*log2(M) <= d?

Information-theoretic counting: a capsule encodes K role-value pairs drawn from
an M-item codebook, so the number of distinct assignments is M^K and d real
coordinates (float64) carry the vector.  If K*log2(M) exceeds d, recovery is
not identifiable from arbitrary precision alone (in the noiseless synthetic
model the continuous amplitudes carry extra side information, so this is a
heuristic boundary, not a theorem for the weighted-channel model).  This
experiment measures where the decoders actually break.

Decoder stages compared:
  greedy      = decode_all_residual(refine_passes=0)
  refine8     = decode_all_residual(refine_passes=8)
  refine8_r4  = refine_passes=8, restarts=4 (best explained-energy start)
  single      = independent decode_against_codebook per role (reference)

Cell A: ratio sweep at d=1024, M in {256, 512}, ratio = K*log2(M)/d in
        {0.50, 0.75, 0.875, 1.00, 1.125}, greedy + refine8, 4 trials.
Cell B: boundary confirmations at ratio ~1.0 for d=512/M=256, d=2048/M=256,
        d=4096/M=512 with greedy + refine8 + refine8_r4.
Cell C: capsule precision at d=1024, M=256, K=112 (ratio 0.875), f16/i8/i4,
        greedy + refine8, 3 trials (fp16 URI; i8/i4 raw binary frames).

All numbers are owner-run synthetic seeded experiments; CIs are bootstrap
percentile intervals over trials and are coarse.  Output:
decoder_counting_bound_results.jsonl

Run:  PYTHONPATH=src python benchmarks/decoder_counting_bound.py
"""
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    decode_ntp_bytes,
    decode_ntp_uri,
    encode_ntp_bytes,
    encode_ntp_uri,
    sample_unitary_codebook,
)

OUT = os.path.join(os.path.dirname(__file__), "decoder_counting_bound_results.jsonl")
SEED = 20261231


def _bootstrap_ci(values, rng, n_boot=2000):
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n < 2:
        return None
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 4),
            round(float(np.percentile(means, 97.5)), 4)]


def _make_capsule(dim, m, k, cb, rng, weights="uniform", bits=None):
    roles = [f"r{i}" for i in range(k)]
    cap = HolographicThoughtCapsule(dim=dim)
    idx = rng.choice(m, k, replace=False)
    ws = rng.uniform(0.5, 1.0, k) if weights == "uniform" else np.ones(k)
    for i in range(k):
        cap.write_branch(roles[i], cb[idx[i]], float(ws[i]))
    if bits is None:
        cap, _ = decode_ntp_uri(encode_ntp_uri(cap, quantize_fp16=True))
    else:
        cap, _ = decode_ntp_bytes(encode_ntp_bytes(cap, bits=bits))
    return cap, roles, idx


def _eval(psi, dim, roles, names, cb, decoders):
    cap = HolographicThoughtCapsule(dim=dim)
    cap.psi = psi
    out = {}
    timings = {}
    for dname, kwargs in decoders.items():
        started = time.perf_counter()
        if dname == "single":
            dec = {r: cap.decode_against_codebook(r, names, cb)[0][0] for r in roles}
        else:
            dec = {r: v[0] for r, v in cap.decode_all_residual(roles, names, cb, **kwargs).items()}
        timings[dname] = time.perf_counter() - started
        out[dname] = dec
    return out, timings


def run_cells():
    rows = []
    cells = [
        # label, dim, m, k, trials, decoders, bits
        ("sweep", 1024, 256, 64, 4, ("single", "greedy", "refine8"), None),
        ("sweep", 1024, 256, 96, 4, ("single", "greedy", "refine8"), None),
        ("sweep", 1024, 256, 112, 4, ("single", "greedy", "refine8"), None),
        ("sweep", 1024, 256, 128, 4, ("single", "greedy", "refine8"), None),
        ("sweep", 1024, 256, 144, 4, ("greedy", "refine8"), None),
        ("sweep", 1024, 512, 57, 3, ("single", "greedy", "refine8"), None),
        ("sweep", 1024, 512, 85, 3, ("single", "greedy", "refine8"), None),
        ("sweep", 1024, 512, 99, 3, ("greedy", "refine8"), None),
        ("sweep", 1024, 512, 113, 3, ("single", "greedy", "refine8"), None),
        ("sweep", 1024, 512, 128, 3, ("greedy", "refine8"), None),
        ("boundary", 512, 256, 64, 5, ("single", "greedy", "refine8", "refine8_r4"), None),
        ("boundary", 2048, 256, 256, 5, ("single", "greedy", "refine8", "refine8_r4"), None),
        ("boundary", 4096, 512, 448, 2, ("single", "greedy", "refine8"), None),
        ("precision", 1024, 256, 112, 3, ("greedy", "refine8"), None),
        ("precision", 1024, 256, 112, 3, ("greedy", "refine8"), 8),
        ("precision", 1024, 256, 112, 3, ("greedy", "refine8"), 4),
    ]
    cache = {}
    for label, dim, m, k, trials, decoders, bits in cells:
        if (dim, m) not in cache:
            names = [f"c{i}" for i in range(m)]
            _, cb = sample_unitary_codebook(names, dim)
            cache[(dim, m)] = (names, cb)
        names, cb = cache[(dim, m)]
        kwargs_map = {
            "single": None,
            "greedy": {"refine_passes": 0},
            "refine8": {"refine_passes": 8},
            "refine8_r4": {"refine_passes": 8, "restarts": 4},
        }
        dec_map = {d: kwargs_map[d] for d in decoders}
        acc = {d: [] for d in decoders}
        ms = {d: 0.0 for d in decoders}
        rng = np.random.default_rng(SEED + 1009 * dim + 37 * m + 7 * k
                                    + (0 if bits is None else bits))
        for _ in range(trials):
            cap, roles, idx = _make_capsule(dim, m, k, cb, rng, bits=bits)
            res, timings = _eval(cap.psi, dim, roles, names, cb, dec_map)
            for dname in decoders:
                dec = res[dname]
                ms[dname] += timings[dname]
                acc[dname].append(
                    sum(dec[roles[i]] == names[idx[i]] for i in range(k)) / k
                )
        ci_rng = np.random.default_rng(SEED + 5)
        for dname in decoders:
            a = np.asarray(acc[dname])
            ratio = k * math.log2(m) / dim
            row = {
                "cell": label, "dim": dim, "m": m, "k": k,
                "bits": bits if bits is not None else "f16",
                "ratio_k_log2m_over_d": round(ratio, 3),
                "decoder": dname, "trials": trials,
                "mean_top1": round(float(a.mean()), 4),
                "sd_top1": round(float(a.std(ddof=1)), 4) if trials > 1 else None,
                "ci95_boot": _bootstrap_ci(acc[dname], ci_rng),
                "per_trial_top1": [round(float(x), 4) for x in acc[dname]],
                "ms_per_trial": round(1e3 * ms[dname] / trials, 1),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    return rows


def main():
    rows = run_cells()
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
