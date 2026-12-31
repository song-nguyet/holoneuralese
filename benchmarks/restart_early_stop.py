"""Restart early-stop benchmark for multi-start joint decoding.

Once the initial start is near-exact, restarts are skipped. During the random
restart loop, the new early stop breaks as soon as an improving start reaches
the near-exact threshold (1 - 1e-6 of ||psi||^2), since no remaining start can
materially improve the fit. This script compares full restart scans against
early-stop scans (same deterministic random orders) across restart budgets
at the K=128 counting-bound cell.

Protocol: d=1024, M=256 unit-unitary codebook, weights U(0.5,1), fp16 URI
round-trip, K=128, refine_passes=8, restarts in {0,1,4,8,16}, 12 fixed-seed
trials; each variant timed once per trial after a warmup call. The legacy
full-scan behavior is toggled via the private module flag
``unitary_hrr._EARLY_STOP_RESTARTS = False``.

Owner-run synthetic, device-dependent; not independent replication.

Output: benchmarks/restart_early_stop_results.jsonl
Run:    PYTHONPATH=src python benchmarks/restart_early_stop.py
"""
import json
import os
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import holoneuralese.unitary_hrr as uhrr
from holoneuralese import (
    HolographicThoughtCapsule,
    decode_ntp_uri,
    encode_ntp_uri,
    sample_unitary_codebook,
)

OUT = os.path.join(os.path.dirname(__file__), "restart_early_stop_results.jsonl")
D, M, K, SEED = 1024, 256, 128, 20261230
TRIALS = 12
BUDGETS = (0, 1, 4, 8, 16)


def main():
    names = [f"c{i}" for i in range(M)]
    _, cb = sample_unitary_codebook(names, D)
    roles = [f"r{j}" for j in range(K)]
    rows = []
    for restarts in BUDGETS:
        old_ms, new_ms = [], []
        old_top1, new_top1 = [], []
        same_solution = True
        max_cos_diff = 0.0
        for trial in range(TRIALS):
            rng = np.random.default_rng(SEED + 1009 * trial + K * 17)
            idx = rng.choice(M, K, replace=False)
            ws = rng.uniform(0.5, 1.0, K)
            cap = HolographicThoughtCapsule(dim=D)
            for j in range(K):
                cap.write_branch(roles[j], cb[int(idx[j])], float(ws[j]))
            cap, _ = decode_ntp_uri(encode_ntp_uri(cap, quantize_fp16=True))
            # Warm caches, then time both paths on the same capsule.
            cap.decode_all_residual(
                roles, names, cb, refine_passes=8, restarts=restarts
            )
            uhrr._EARLY_STOP_RESTARTS = False
            t0 = time.perf_counter()
            old = cap.decode_all_residual(
                roles, names, cb, refine_passes=8, restarts=restarts
            )
            old_ms.append((time.perf_counter() - t0) * 1000.0)
            uhrr._EARLY_STOP_RESTARTS = True
            t0 = time.perf_counter()
            new = cap.decode_all_residual(
                roles, names, cb, refine_passes=8, restarts=restarts
            )
            new_ms.append((time.perf_counter() - t0) * 1000.0)
            old_top1.append(sum(
                old[roles[j]][0] == names[int(idx[j])] for j in range(K)
            ) / K)
            new_top1.append(sum(
                new[roles[j]][0] == names[int(idx[j])] for j in range(K)
            ) / K)
            for role in roles:
                if old[role][0] != new[role][0]:
                    same_solution = False
                max_cos_diff = max(
                    max_cos_diff, abs(old[role][1] - new[role][1])
                )
        uhrr._EARLY_STOP_RESTARTS = True
        row = {
            "experiment": "restart_early_stop", "dim": D, "codebook": M,
            "K": K, "refine_passes": 8, "restarts": restarts,
            "trials": TRIALS,
            "old_full_scan_ms": round(statistics.mean(old_ms), 2),
            "new_early_stop_ms": round(statistics.mean(new_ms), 2),
            "speedup": round(statistics.mean(old_ms)
                             / statistics.mean(new_ms), 2),
            "old_mean_top1": round(float(np.mean(old_top1)), 4),
            "new_mean_top1": round(float(np.mean(new_top1)), 4),
            "same_solution": bool(same_solution),
            "max_abs_cosine_diff": float(max_cos_diff),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
