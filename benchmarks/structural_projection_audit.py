"""Audit metrics for structural capsule reconstruction (clean vs stego).

Uses ``reconstruct_with_audit`` to report residual/rebuilt energy fractions,
cosine and max residual for clean capsules and additive spread-spectrum probes
at several amplitudes, alongside recovered-bit rate (should approach chance)
and Top-1 retrieval (should remain high) on d=1024, K=32, codebook 200.

Owner-run synthetic measurement, not independent replication and not a
general steganography guarantee.

Output: benchmarks/structural_projection_audit_results.jsonl
Run:    PYTHONPATH=src python benchmarks/structural_projection_audit.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    reconstruct_with_audit,
    sample_unitary_codebook,
)

OUT = os.path.join(
    os.path.dirname(__file__), "structural_projection_audit_results.jsonl"
)
D, K, M, SEED = 1024, 32, 200, 20261227
AMPS = (0.0, 0.02, 0.05, 0.1, 0.2)
TRIALS = 10


def make_trial(rng, amp):
    names = [f"v{i}" for i in range(M)]
    _, cb = sample_unitary_codebook(
        names, D, namespace_seed=int(rng.integers(1_000_000_000))
    )
    cap = HolographicThoughtCapsule(dim=D)
    for j in range(K):
        cap.write_branch(f"r{j}", cb[j])
    psi = cap.psi.copy()
    codes = rng.standard_normal((32, D))
    codes /= np.linalg.norm(codes, axis=1, keepdims=True)
    bits = rng.choice([-1, 1], 32)
    if amp > 0.0:
        cap.psi = psi + amp * np.linalg.norm(psi) * (
            bits @ codes
        ) / np.sqrt(32)
        cap.manifest_roles = [f"r{j}" for j in range(K)]
    return cap, names, cb, psi, codes, bits


def main():
    rows = []
    for amp in AMPS:
        rng = np.random.default_rng(SEED + int(round(amp * 1000)))
        acc = {
            "residual_energy_fraction": [],
            "rebuilt_energy_fraction": [],
            "cosine_with_rebuilt": [],
            "max_abs_residual": [],
            "bit_recovery": [],
            "top1": [],
        }
        for _ in range(TRIALS):
            cap, names, cb, psi, codes, bits = make_trial(rng, amp)
            rebuilt, decoded, metrics = reconstruct_with_audit(
                cap, names, cb
            )
            # For amp=0 cap.psi==psi, so measuring vs psi would trivially
            # recover noise; use the clean reference psi for all cells and
            # only compute bit recovery for amp>0.
            bit_recovery = (
                float(np.mean(np.sign(codes @ (rebuilt.psi - psi)) == bits))
                if amp > 0.0 else 0.0
            )
            top1 = float(np.mean([
                decoded[f"r{j}"][0] == names[j] for j in range(K)
            ]))
            acc["residual_energy_fraction"].append(
                metrics["residual_energy_fraction"]
            )
            acc["rebuilt_energy_fraction"].append(
                metrics["rebuilt_energy_fraction"]
            )
            acc["cosine_with_rebuilt"].append(metrics["cosine_with_rebuilt"])
            acc["max_abs_residual"].append(metrics["max_abs_residual"])
            acc["bit_recovery"].append(bit_recovery)
            acc["top1"].append(top1)
        row = {
            "experiment": "structural_projection_audit",
            "dim": D, "K": K, "codebook": M, "trials": TRIALS,
            "stego_amplitude": amp,
            "mean": {
                key: round(float(np.mean(values)), 6)
                for key, values in acc.items()
            },
            "sd": {
                key: round(float(np.std(values, ddof=1)), 6)
                for key, values in acc.items()
            },
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
