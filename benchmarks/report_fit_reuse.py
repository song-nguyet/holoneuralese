"""Speedup from reusing the decoder's global LS fit in report/redaction.

Before this optimization, decode_all_residual_report called checked decode and
then explained_energy_fraction (which recomputed role/codebook FFTs and the
K x K Gram fit), and redaction decoded checked then called
_fit_chosen_branches again.  The spectral core now returns its fitted
amplitudes/energy for report and redaction to reuse.

Protocol: clean synthetic capsules, d=1024, M=256, unit-unitary codebook
(namespace_seed=20301230), equal unit weights, fixed seeds; report cells
K in {48,96,112}, refine_passes in {0,8}, 2 trials/3 timed repeats; batch
redaction cell K=96, 24 targets, refine_passes=8, 2 trials/3 repeats.
The old path is reproduced in the script from public/private methods used
before the optimization.

Run: PYTHONPATH=src python benchmarks/report_fit_reuse.py
Output: benchmarks/report_fit_reuse_results.jsonl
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
    bind,
    sample_unitary_codebook,
)
from holoneuralese.unitary_hrr import deterministic_role_vector

OUT = os.path.join(os.path.dirname(__file__), "report_fit_reuse_results.jsonl")
D, M, SEED = 1024, 256, 20301230
REFINE_KS = (48, 96, 112)


def make_capsule(k, trial):
    names = [f"fit-concept-{i}" for i in range(M)]
    _, cb = sample_unitary_codebook(names, D, SEED)
    roles = [f"fit-role-{j}" for j in range(k)]
    rng = np.random.default_rng(4400 + 37 * k + trial)
    ids = rng.choice(M, k, replace=False)
    cap = HolographicThoughtCapsule(dim=D, namespace_seed=SEED)
    for j in range(k):
        cap.write_branch(roles[j], cb[int(ids[j])])
    return cap, names, cb, roles


def old_report(cap, roles, names, cb, refine, min_cosine=0.5,
               energy_tolerance=0.99):
    checked = cap.decode_all_residual_checked(
        roles, names, cb, min_cosine=min_cosine,
        refine_passes=refine,
    )
    role_list = list(roles)
    chosen = [checked[r]["concept"] for r in role_list]
    if role_list and all(c is not None for c in chosen):
        energy = cap.explained_energy_fraction(
            role_list, names, cb, chosen
        )
    else:
        energy = 0.0
    return {
        "decoded": checked,
        "accepted_roles": [r for r in role_list if checked[r]["accepted"]],
        "explained_energy_fraction": float(energy),
        "globally_consistent": bool(energy >= float(energy_tolerance)),
    }


def old_batch_redact(cap, targets, names, cb, refine=8, min_cosine=0.5):
    roles = list(dict.fromkeys(cap.manifest_roles))
    checked = cap.decode_all_residual_checked(
        roles, names, cb, min_cosine=min_cosine, refine_passes=refine
    )
    for role in targets:
        if not checked[role]["accepted"]:
            raise ValueError("decoded concept below min_cosine; refusing redaction")
    chosen = [checked[r]["concept"] for r in roles]
    coef, rhs, cb2, picks = cap._fit_chosen_branches(roles, names, cb, chosen)
    total_energy = float(np.dot(cap.psi, cap.psi))
    explained = 0.0 if total_energy <= 1e-30 else float(
        np.clip(float(np.dot(rhs, coef)) / total_energy, 0.0, 1.0)
    )
    pos = {role: i for i, role in enumerate(roles)}
    components = {}
    for role in targets:
        i = pos[role]
        components[role] = float(coef[i]) * bind(
            deterministic_role_vector(role, cap.dim, cap.namespace_seed),
            cb2[int(picks[i])],
        )
    cap.psi = cap.psi - sum(components.values())
    for role in targets:
        cap.manifest_roles.remove(role)
    return checked, explained


def main():
    rows = []
    for refine in (0, 8):
        for k in REFINE_KS:
            old_ms, new_ms = [], []
            max_energy_diff = 0.0
            decoded_equal = True
            for trial in range(2):
                cap, names, cb, roles = make_capsule(k, trial)
                old = old_report(cap, roles, names, cb, refine)
                new = cap.decode_all_residual_report(
                    roles, names, cb, refine_passes=refine
                )
                decoded_equal = decoded_equal and (old["decoded"] == new["decoded"])
                max_energy_diff = max(
                    max_energy_diff,
                    abs(old["explained_energy_fraction"]
                        - new["explained_energy_fraction"]),
                )
                for _ in range(3):
                    t0 = time.perf_counter()
                    old_report(cap, roles, names, cb, refine)
                    old_ms.append((time.perf_counter() - t0) * 1000.0)
                    t0 = time.perf_counter()
                    cap.decode_all_residual_report(
                        roles, names, cb, refine_passes=refine
                    )
                    new_ms.append((time.perf_counter() - t0) * 1000.0)
            row = {
                "experiment": "report_fit_reuse",
                "kind": "report", "dim": D, "codebook": M, "K": k,
                "refine_passes": refine, "trials": 2, "repeats": 3,
                "old_ms": round(statistics.median(old_ms), 2),
                "new_ms": round(statistics.median(new_ms), 2),
                "speedup": round(statistics.median(old_ms)
                                 / statistics.median(new_ms), 2),
                "max_energy_diff": float(max_energy_diff),
                "decoded_equal": bool(decoded_equal),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)

    k = 96
    old_ms, new_ms = [], []
    max_psi_diff = 0.0
    same_roles = True
    max_energy_diff = 0.0
    for trial in range(2):
        cap_new, names, cb, roles = make_capsule(k, trial)
        cap_old, _, _, _ = make_capsule(k, trial)
        targets = roles[::4]
        old_batch_redact(cap_old, targets, names, cb, refine=8)
        new = cap_new.redact_roles_codebook(
            targets, names, cb, refine_passes=8
        )
        same_roles = same_roles and (
            cap_new.manifest_roles == cap_old.manifest_roles
        )
        max_psi_diff = max(
            max_psi_diff, float(np.max(np.abs(cap_new.psi - cap_old.psi)))
        )
        max_energy_diff = max(
            max_energy_diff,
            abs(new["explained_energy_fraction"] - old_batch_redact(
                make_capsule(k, trial)[0], targets, names, cb, refine=8
            )[1]),
        )
        for _ in range(3):
            cap_old, _, _, _ = make_capsule(k, trial)
            t0 = time.perf_counter()
            old_batch_redact(cap_old, targets, names, cb, refine=8)
            old_ms.append((time.perf_counter() - t0) * 1000.0)
            cap_new, _, _, _ = make_capsule(k, trial)
            t0 = time.perf_counter()
            cap_new.redact_roles_codebook(targets, names, cb, refine_passes=8)
            new_ms.append((time.perf_counter() - t0) * 1000.0)
    row = {
        "experiment": "report_fit_reuse", "kind": "batch_redaction",
        "dim": D, "codebook": M, "K": k, "targets": 24,
        "refine_passes": 8, "trials": 2, "repeats": 3,
        "old_ms": round(statistics.median(old_ms), 2),
        "new_ms": round(statistics.median(new_ms), 2),
        "speedup": round(statistics.median(old_ms)
                         / statistics.median(new_ms), 2),
        "max_psi_diff": float(max_psi_diff),
        "max_energy_diff": float(max_energy_diff),
        "remaining_roles_match": bool(same_roles),
    }
    rows.append(row)
    print(json.dumps(row), flush=True)

    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
