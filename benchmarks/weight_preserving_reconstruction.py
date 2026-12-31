"""Weight-preserving reconstruction option and its steganography tradeoff.

Compares reconstruct_from_decoded(..., fit_amplitudes=False) (unit-weight
branch rebuild, the original structural projection) with
fit_amplitudes=True (joint least-squares branch weights) on:

1. Weighted clean capsules (d=512, M=64, K=16, refine_passes=8, 10 trials
   each for unit, positive-unequal, and signed weights): whole-vector cosine
   and relative L2 error between original and rebuilt psi, plus decoded
   Top-1 of the reconstructed capsule.

2. Spread-spectrum probes following tests/test_stage1_integrity.py
   (d=1024, M=200, K=32, amplitudes 0.02/0.05/0.1/0.2, 10 trials each):
   bit-match rate of sign(codes @ (rebuilt - clean_psi)) and relative leakage
   ||rebuilt - clean_psi|| / ||payload||.

Owner-run synthetic measurements, not independent replication.

Output: benchmarks/weight_preserving_reconstruction_results.jsonl
Run:    PYTHONPATH=src python benchmarks/weight_preserving_reconstruction.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    cosine_similarity,
    reconstruct_from_decoded,
    sample_unitary_codebook,
)

OUT = os.path.join(os.path.dirname(__file__), "weight_preserving_reconstruction_results.jsonl")


def main():
    rows = []
    rng = np.random.default_rng(20261231)
    d, m, k = 512, 64, 16
    names = [f"wc{i}" for i in range(m)]
    _, cb = sample_unitary_codebook(names, d, 7)
    roles = [f"wr{j}" for j in range(k)]
    for mode in ("unit", "positive_unequal", "signed"):
        stats = {
            "unit_weights": {"cos": [], "rel_err": [], "top1": []},
            "fit_amplitudes": {"cos": [], "rel_err": [], "top1": []},
        }
        for _ in range(10):
            ids = rng.choice(m, k, replace=False)
            if mode == "unit":
                weights = np.ones(k)
            elif mode == "positive_unequal":
                weights = rng.uniform(0.25, 2.0, k)
            else:
                weights = rng.uniform(-1.5, 1.5, k)
                weights = np.where(np.abs(weights) < 0.1,
                                   0.1 * np.where(weights >= 0, 1.0, -1.0),
                                   weights)
            cap = HolographicThoughtCapsule(dim=d, namespace_seed=7)
            for j in range(k):
                cap.write_branch(roles[j], cb[int(ids[j])], float(weights[j]))
            truth = {roles[j]: names[int(ids[j])] for j in range(k)}
            for method, fit in (("unit_weights", False), ("fit_amplitudes", True)):
                rebuilt, decoded = reconstruct_from_decoded(
                    cap, names, cb, refine_passes=8, fit_amplitudes=fit
                )
                stats[method]["cos"].append(
                    cosine_similarity(cap.psi, rebuilt.psi)
                )
                stats[method]["rel_err"].append(
                    float(np.linalg.norm(rebuilt.psi - cap.psi)
                          / (np.linalg.norm(cap.psi) + 1e-15))
                )
                out = rebuilt.decode_all_residual(
                    roles, names, cb, refine_passes=8
                )
                stats[method]["top1"].append(
                    sum(out[roles[j]][0] == truth[roles[j]] for j in range(k))
                    / k
                )
        for method in ("unit_weights", "fit_amplitudes"):
            s = stats[method]
            row = {
                "experiment": "weight_preserving_reconstruction",
                "block": "weighted_fidelity", "weight_mode": mode,
                "dim": d, "codebook": m, "K": k, "trials": 10,
                "method": method,
                "mean_cosine": round(float(np.mean(s["cos"])), 5),
                "mean_relative_error": round(float(np.mean(s["rel_err"])), 6),
                "rebuilt_top1": round(float(np.mean(s["top1"])), 4),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)

    # Steganography tradeoff block.
    sd, sm, sk = 1024, 200, 32
    snames = [f"v{i}" for i in range(sm)]
    sroles = [f"r{j}" for j in range(sk)]
    for amp in (0.02, 0.05, 0.1, 0.2):
        stats = {
            "unit_weights": {"bit_match": [], "leak": [], "top1": []},
            "fit_amplitudes": {"bit_match": [], "leak": [], "top1": []},
        }
        for _ in range(10):
            _, scb = sample_unitary_codebook(
                snames, sd, namespace_seed=int(rng.integers(1_000_000_000))
            )
            cap = HolographicThoughtCapsule(dim=sd)
            for j in range(sk):
                cap.write_branch(sroles[j], scb[j])
            clean = cap.psi.copy()
            codes = rng.standard_normal((32, sd))
            codes /= np.linalg.norm(codes, axis=1, keepdims=True)
            bits = rng.choice([-1, 1], 32)
            payload = (
                amp * np.linalg.norm(clean) * (bits @ codes) / np.sqrt(32)
            )
            cap.psi = clean + payload
            for method, fit in (("unit_weights", False), ("fit_amplitudes", True)):
                rebuilt, decoded = reconstruct_from_decoded(
                    cap, snames, scb, refine_passes=8, fit_amplitudes=fit
                )
                diff = rebuilt.psi - clean
                est = np.sign(codes @ diff)
                match = float(np.mean((est == bits).astype(float)))
                stats[method]["bit_match"].append(match)
                stats[method]["leak"].append(
                    float(np.linalg.norm(diff) / (np.linalg.norm(payload) + 1e-15))
                )
                stats[method]["top1"].append(
                    sum(decoded[sroles[j]][0] == snames[j]
                        for j in range(sk)) / sk
                )
        for method in ("unit_weights", "fit_amplitudes"):
            s = stats[method]
            row = {
                "experiment": "weight_preserving_reconstruction",
                "block": "stego_tradeoff", "payload_amplitude": amp,
                "dim": sd, "codebook": sm, "K": sk, "trials": 10,
                "method": method,
                "bit_match_rate": round(float(np.mean(s["bit_match"])), 4),
                "mean_payload_leak_ratio": round(float(np.mean(s["leak"])), 4),
                "decoded_top1": round(float(np.mean(s["top1"])), 4),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)

    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
