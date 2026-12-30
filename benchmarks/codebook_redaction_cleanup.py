"""Sequential role redaction: raw projection vs joint least-squares amplitude.

Protocol
--------
Clean synthetic capsules: d=1024, M=256 unit-norm unitary codebook vectors,
K in {48, 96, 112} distinct roles with equal unit weights, fixed seeds.
At each step the first manifest role is decoded with joint residual decoding
(refine_passes=8, min_cosine=0.5) and then subtracted.  Two coefficient rules
are compared:

- ``projection`` (legacy ``surgical_redact``): coeff = <unbind(role, psi), v>.
  Cross-talk from the other K-1 branches biases this raw projection.
- ``joint_ls`` (``redact_role_codebook``): coefficients are fitted jointly by
  least squares over all decoded manifest branches before subtracting.

Both paths use the same decoder and refusal gate; only the subtraction
amplitude differs.  The script reports how many sequential single-role
redactions complete, wrong-concept subtractions, and the remaining energy
fraction ||psi||^2 / ||psi_initial||^2 after the loop stops.  A separate
random-noise capsule block checks the |cosine| >= 0.5 refusal gate.

These are owner-run synthetic float64 results with one fixed codebook seed and
equal weights; they do not establish behaviour on real embeddings, arbitrary
codebooks, or unequal weights, and they are not independently replicated.
Output: benchmarks/codebook_redaction_cleanup_results.jsonl

Run: PYTHONPATH=src python benchmarks/codebook_redaction_cleanup.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    sample_unitary_codebook,
)

OUT = os.path.join(os.path.dirname(__file__), "codebook_redaction_cleanup_results.jsonl")
D = 1024
M = 256
SEED = 20301230
REFINE = 8
MIN_COSINE = 0.5
LOADS = ((48, 2), (96, 2), (112, 2))


def cleanup_trial(method, k, seed):
    names = [f"cleanup-concept-{i}" for i in range(M)]
    _, cb = sample_unitary_codebook(names, D, SEED)
    roles = [f"cleanup-role-{j}" for j in range(k)]
    rng = np.random.default_rng(seed)
    ids = rng.choice(M, k, replace=False)
    cap = HolographicThoughtCapsule(dim=D, namespace_seed=SEED)
    for j in range(k):
        cap.write_branch(roles[j], cb[ids[j]])
    e0 = float(cap.psi @ cap.psi)

    steps = 0
    wrong = 0
    refused = False
    first_removed = None
    while cap.manifest_roles:
        target = cap.manifest_roles[0]
        if method == "projection":
            checked = cap.decode_all_residual_checked(
                list(cap.manifest_roles), names, cb,
                min_cosine=MIN_COSINE, refine_passes=REFINE,
            )
            info = checked[target]
            if not info["accepted"]:
                refused = True
                break
            concept = info["concept"]
            idx = names.index(concept)
            removed = cap.surgical_redact(target, known_value=cb[idx])
        else:
            try:
                info = cap.redact_role_codebook(
                    target, names, cb,
                    min_cosine=MIN_COSINE, refine_passes=REFINE,
                )
            except ValueError:
                refused = True
                break
            concept = info["concept"]
            removed = info["removed_energy_fraction"]
        if steps == 0:
            first_removed = float(removed)
        if concept != names[ids[roles.index(target)]]:
            wrong += 1
        steps += 1

    return {
        "steps_completed": steps,
        "roles_left": len(cap.manifest_roles),
        "wrong_concepts": wrong,
        "refused": refused,
        "first_removed_energy_fraction": first_removed,
        "residual_energy_fraction": float((cap.psi @ cap.psi) / e0),
    }


def main():
    rows = []
    for load_idx, (k, trials) in enumerate(LOADS):
        for method in ("projection", "joint_ls"):
            results = [
                cleanup_trial(method, k, 1000 + 100 * load_idx + t)
                for t in range(trials)
            ]
            firsts = [r["first_removed_energy_fraction"] for r in results
                      if r["first_removed_energy_fraction"] is not None]
            residuals = [r["residual_energy_fraction"] for r in results]
            row = {
                "experiment": "sequential_cleanup",
                "method": method,
                "dim": D,
                "codebook": M,
                "K": k,
                "trials": trials,
                "refine_passes": REFINE,
                "min_cosine": MIN_COSINE,
                "full_cleanup_trials": sum(
                    r["steps_completed"] == k and r["roles_left"] == 0
                    for r in results
                ),
                "mean_steps_completed": round(float(np.mean(
                    [r["steps_completed"] for r in results]
                )), 3),
                "wrong_concepts_total": sum(r["wrong_concepts"] for r in results),
                "refused_trials": sum(bool(r["refused"]) for r in results),
                "mean_first_removed_energy_fraction": (
                    round(float(np.mean(firsts)), 6) if firsts else None
                ),
                "uniform_reference_1_over_K": round(1.0 / k, 6),
                "mean_residual_energy_fraction_after_stop": float(np.mean(residuals)),
                "max_residual_energy_fraction_after_stop": float(max(residuals)),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)

    # Refusal gate: random-noise psi with manifest roles must be refused.
    noise_roles = [f"noise-role-{j}" for j in range(16)]
    names = [f"cleanup-concept-{i}" for i in range(M)]
    _, cb = sample_unitary_codebook(names, D, SEED)
    refused = 0
    accepted = 0
    for t in range(20):
        rng = np.random.default_rng(7000 + t)
        cap = HolographicThoughtCapsule(dim=D, namespace_seed=SEED)
        cap.psi = rng.normal(size=D)
        cap.manifest_roles = list(noise_roles)
        try:
            cap.redact_role_codebook(
                noise_roles[0], names, cb,
                min_cosine=MIN_COSINE, refine_passes=0,
            )
            accepted += 1
        except ValueError:
            refused += 1
    row = {
        "experiment": "random_noise_refusal_gate",
        "dim": D,
        "codebook": M,
        "roles": len(noise_roles),
        "trials": 20,
        "refine_passes": 0,
        "min_cosine": MIN_COSINE,
        "refused": refused,
        "accepted": accepted,
    }
    rows.append(row)
    print(json.dumps(row), flush=True)

    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
