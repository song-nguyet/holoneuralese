"""Batch vs sequential codebook-guided redaction of multiple roles.

Compares removing several target roles in one joint decode/fit/subtraction
(`HolographicThoughtCapsule.redact_roles_codebook`) with repeated single-role
redaction (`redact_role_codebook`, one joint decode per step).

Protocol (owner-run synthetic, fixed seeds):
- d=1024, M=256 unit-unitary codebook, equal unit branch weights, float64.
- Full cleanup cells: K in {48, 96, 112}, remove all roles, 2 trials/cell.
- Partial cell: K=96, remove every 4th role (24 targets), 2 trials/cell.
- Both paths use refine_passes=8, min_cosine=0.5.
- Report wall time, removed-role count, wrong concepts, residual energy
  fraction ||psi_after||^2 / ||psi_before||^2, and for partial redaction the
  max |psi_batch - psi_sequential| and Top-1 of remaining roles.
- Separate block checks batch refusal on 10 random-Gaussian capsules.

All timings are synthetic owner-run measurements on one Android/Termux VM
and are device/load-dependent; not independent replication.

Output: benchmarks/batch_codebook_redaction_results.jsonl
Run:    PYTHONPATH=src python benchmarks/batch_codebook_redaction.py
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    sample_unitary_codebook,
)

OUT = os.path.join(os.path.dirname(__file__), "batch_codebook_redaction_results.jsonl")
D = 1024
M = 256
SEED = 20301230
REFINE = 8
MIN_COSINE = 0.5
CELLS = (
    ("full", 48, 2),
    ("full", 96, 2),
    ("full", 112, 2),
    ("partial", 96, 2),
)


def build_capsule(k, trial_idx, load_idx, names, cb):
    roles = [f"batch-role-{load_idx}-{j}" for j in range(k)]
    rng = np.random.default_rng(9000 + 100 * load_idx + trial_idx)
    ids = rng.choice(M, k, replace=False)
    cap = HolographicThoughtCapsule(dim=D, namespace_seed=SEED)
    for j in range(k):
        cap.write_branch(roles[j], cb[int(ids[j])])
    return cap, roles, ids


def main():
    names = [f"batch-concept-{i}" for i in range(M)]
    _, cb = sample_unitary_codebook(names, D, SEED)
    rows = []
    for load_idx, (kind, k, trials) in enumerate(CELLS):
        seq_ms = []
        batch_ms = []
        seq_steps = []
        batch_steps = []
        seq_wrong = []
        batch_wrong = []
        seq_refused = []
        batch_refused = []
        seq_res = []
        batch_res = []
        max_psi_diff = []
        remaining_match = []
        remaining_top1 = []
        for trial in range(trials):
            cap_seq, roles, ids = build_capsule(k, trial, load_idx, names, cb)
            targets = roles if kind == "full" else roles[::4]
            e0 = float(cap_seq.psi @ cap_seq.psi)
            truth = {roles[j]: names[int(ids[j])] for j in range(k)}

            t0 = time.perf_counter()
            steps = 0
            wrong = 0
            refused = False
            for target in targets:
                try:
                    info = cap_seq.redact_role_codebook(
                        target, names, cb, min_cosine=MIN_COSINE,
                        refine_passes=REFINE,
                    )
                except ValueError:
                    refused = True
                    break
                wrong += int(info["concept"] != truth[target])
                steps += 1
            seq_ms.append((time.perf_counter() - t0) * 1000.0)
            seq_steps.append(steps)
            seq_wrong.append(wrong)
            seq_refused.append(int(refused))
            seq_res.append(float((cap_seq.psi @ cap_seq.psi) / e0))
            seq_psi = cap_seq.psi.copy()

            cap_batch, _, _ = build_capsule(k, trial, load_idx, names, cb)
            t0 = time.perf_counter()
            try:
                result = cap_batch.redact_roles_codebook(
                    targets, names, cb, min_cosine=MIN_COSINE,
                    refine_passes=REFINE,
                )
                refused_b = False
                batch_wrong.append(sum(
                    int(item["concept"] != truth[item["role"]])
                    for item in result["redactions"]
                ))
                batch_steps.append(len(result["redactions"]))
            except ValueError:
                refused_b = True
                result = None
                batch_steps.append(0)
                batch_wrong.append(0)
            batch_ms.append((time.perf_counter() - t0) * 1000.0)
            batch_refused.append(int(refused_b))
            batch_res.append(float((cap_batch.psi @ cap_batch.psi) / e0))
            max_psi_diff.append(float(np.max(np.abs(cap_batch.psi - seq_psi))))
            remaining_match.append(cap_batch.manifest_roles == cap_seq.manifest_roles)
            if kind == "partial" and not refused_b:
                remaining = list(cap_batch.manifest_roles)
                out = cap_batch.decode_all_residual(
                    remaining, names, cb, refine_passes=REFINE
                )
                hits = sum(
                    int(out[role][0] == truth[role]) for role in remaining
                )
                remaining_top1.append(hits / len(remaining) if remaining else 1.0)
            else:
                remaining_top1.append(None)
        total = sum(seq_steps)
        row = {
            "experiment": "batch_codebook_redaction",
            "scope": kind, "dim": D, "m": M, "K": k,
            "targets": k if kind == "full" else len(range(0, k, 4)),
            "trials": trials, "refine_passes": REFINE,
            "min_cosine": MIN_COSINE,
            "sequential_mean_ms": round(float(np.mean(seq_ms)), 1),
            "batch_mean_ms": round(float(np.mean(batch_ms)), 1),
            "mean_speedup": round(float(np.mean(seq_ms) / np.mean(batch_ms)), 1),
            "sequential_steps": seq_steps,
            "batch_steps": batch_steps,
            "wrong_concepts_sequential": sum(seq_wrong),
            "wrong_concepts_batch": sum(batch_wrong),
            "refused_sequential": sum(seq_refused),
            "refused_batch": sum(batch_refused),
            "mean_residual_energy_fraction_sequential": round(
                float(np.mean(seq_res)), 12
            ),
            "max_residual_energy_fraction_sequential": float(max(seq_res)),
            "mean_residual_energy_fraction_batch": round(
                float(np.mean(batch_res)), 12
            ),
            "max_residual_energy_fraction_batch": float(max(batch_res)),
            "max_abs_psi_diff": float(max(max_psi_diff)),
            "remaining_roles_match": bool(all(remaining_match)),
            "remaining_roles_top1_partial": (
                round(float(np.mean([v for v in remaining_top1 if v is not None])), 4)
                if any(v is not None for v in remaining_top1) else None
            ),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)

    noise_roles = [f"noise-role-{j}" for j in range(16)]
    refused = accepted = 0
    for t in range(10):
        rng = np.random.default_rng(7000 + t)
        cap = HolographicThoughtCapsule(dim=D, namespace_seed=SEED)
        cap.psi = rng.normal(size=D)
        cap.manifest_roles = list(noise_roles)
        try:
            cap.redact_roles_codebook(
                noise_roles[:4], names, cb,
                min_cosine=MIN_COSINE, refine_passes=0,
            )
            accepted += 1
        except ValueError:
            refused += 1
    row = {
        "experiment": "batch_random_noise_refusal_gate",
        "dim": D, "m": M, "roles": len(noise_roles),
        "targets": 4, "trials": 10, "refine_passes": 0,
        "min_cosine": MIN_COSINE, "refused": refused, "accepted": accepted,
    }
    rows.append(row)
    print(json.dumps(row), flush=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
