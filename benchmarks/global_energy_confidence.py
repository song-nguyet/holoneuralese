"""Global explained-energy confidence for joint decoding.

Measures decode_all_residual_report(refine_passes=8) over synthetic capsules
at d=1024, M=256, K in {32,64,96,128} (4 trials/cell) plus random noise
capsules.  For every trial we compare per-capsule branch Top-1 against the
global ``explained_energy_fraction`` (least-squares fraction of ||psi||^2
explained by the chosen branches) and ``globally_consistent`` at tolerance
0.99.  Output: global_energy_confidence_results.jsonl

Run:  PYTHONPATH=src python benchmarks/global_energy_confidence.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    decode_ntp_uri,
    encode_ntp_uri,
    sample_unitary_codebook,
)

OUT = os.path.join(os.path.dirname(__file__), "global_energy_confidence_results.jsonl")
SEED = 20270101
D = 1024
M = 256
TOL = 0.99


def main():
    names = [f"c{i}" for i in range(M)]
    _, cb = sample_unitary_codebook(names, D)
    rows = []
    all_perfect_e, all_imperfect_e = [], []
    for ki, k in enumerate((32, 64, 96, 128)):
        roles = [f"r{i}" for i in range(k)]
        rng = np.random.default_rng(SEED + 101 * ki)
        for t in range(4):
            cap = HolographicThoughtCapsule(dim=D)
            idx = rng.choice(M, k, replace=False)
            ws = rng.uniform(0.5, 1.0, k)
            for i in range(k):
                cap.write_branch(roles[i], cb[idx[i]], float(ws[i]))
            cap, _ = decode_ntp_uri(encode_ntp_uri(cap))
            rep = cap.decode_all_residual_report(
                roles, names, cb, min_cosine=0.5, refine_passes=8,
                energy_tolerance=TOL,
            )
            acc = sum(rep["decoded"][roles[i]]["concept"] == names[idx[i]]
                      for i in range(k)) / k
            e = rep["explained_energy_fraction"]
            (all_perfect_e if acc == 1.0 else all_imperfect_e).append(e)
            row = {
                "kind": "trial", "K": k, "trial": t, "dim": D, "codebook": M,
                "refine_passes": 8, "top1": round(acc, 4),
                "explained_energy_fraction": round(e, 4),
                "globally_consistent": rep["globally_consistent"],
                "accepted_roles": len(rep["accepted_roles"]),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)

    rng = np.random.default_rng(SEED + 999)
    noise_roles = [f"r{i}" for i in range(32)]
    noise_e, noise_cons = [], []
    for t in range(4):
        cap = HolographicThoughtCapsule(dim=D)
        cap.psi = rng.normal(size=D)
        rep = cap.decode_all_residual_report(
            noise_roles, names, cb, min_cosine=0.5, refine_passes=8,
            energy_tolerance=TOL,
        )
        noise_e.append(rep["explained_energy_fraction"])
        noise_cons.append(rep["globally_consistent"])
        row = {
            "kind": "noise_trial", "K": 32, "trial": t, "dim": D, "codebook": M,
            "refine_passes": 8, "top1": 0.0,
            "explained_energy_fraction": round(rep["explained_energy_fraction"], 4),
            "globally_consistent": rep["globally_consistent"],
            "accepted_roles": len(rep["accepted_roles"]),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)

    summary = {
        "kind": "summary", "tolerance": TOL,
        "perfect_trials": len(all_perfect_e),
        "perfect_min_energy": round(min(all_perfect_e), 4) if all_perfect_e else None,
        "imperfect_trials": len(all_imperfect_e),
        "imperfect_max_energy": round(max(all_imperfect_e), 4) if all_imperfect_e else None,
        "noise_trials": len(noise_e),
        "noise_max_energy": round(max(noise_e), 4),
        "noise_consistent_any": any(noise_cons),
    }
    rows.append(summary)
    print(json.dumps(summary), flush=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
