"""Energy-gated low-SNR fallback for the synthetic robust receiver.

The joint rational decoder can be worse than independent single-role decoding
under diffuse low-SNR noise because wrong-branch cancellation compounds errors.
This study tests an opt-in fallback heuristic in ``decode_capsule_robust``:

    noise_floor = min(1, K * log2(max(2, M)) / dim)
    fallback if explained_energy_fraction < min(1, noise_floor + margin)

If fallback triggers, each role is ranked independently on the same 4-sigma
winsorized vector (the single-role baseline).

Protocol (owner-run synthetic, fixed seeds):
- d=1024, unitary codebook, K roles with unit weights.
- Calibration pool: M=128, K in {16, 48}.
- Validation pool (held-out seeds): M in {128, 256}, K in {16, 48}.
- Channels: clean, sparse cosmic impulse, 16-sample burst, 20% block fade,
  and AWGN at SNR in {-10,-8,-6,-4,-2,0,4} dB.
- Margin grid: {0.0, 0.05, 0.10, 0.12, 0.15, 0.20}. A margin is selected by
  highest mean fallback accuracy over calibration cells (smaller on ties),
  then evaluated on the held-out validation seed set.
- Each trial computes single-role accuracy, joint refine8 accuracy and its
  explained-energy fraction once; fallback accuracy for every margin is then
  evaluated from the same cached trial outcomes. A separate API-equivalence
  check calls ``decode_capsule_robust(..., energy_fallback_margin=selected)``
  on one fresh trial per validation cell and verifies it matches the rule.

All numbers are synthetic owner-run measurements on one Android/Termux VM;
not independent replication and not a channel qualification.

Output: benchmarks/adaptive_energy_receiver_results.jsonl
Run:    PYTHONPATH=src python benchmarks/adaptive_energy_receiver.py
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    bind,
    decode_capsule_robust,
    sample_unitary_codebook,
    winsorize_channel_impulses,
)
from holoneuralese.unitary_hrr import deterministic_role_vector

OUT = os.path.join(os.path.dirname(__file__), "adaptive_energy_receiver_results.jsonl")
D = 1024
CODEBOOK_SEED = 20300102
TRIALS = 15
MARGINS = (0.0, 0.05, 0.10, 0.12, 0.15, 0.20)
SCENARIOS = (
    "clean",
    "awgn-10db",
    "awgn-8db",
    "awgn-6db",
    "awgn-4db",
    "awgn-2db",
    "awgn0db",
    "awgn4db",
    "cosmic_impulse",
    "16sample_burst",
    "20pct_block_fade",
)


def apply_channel(rng, x, scenario):
    y = x.copy()
    rms = np.linalg.norm(x) / np.sqrt(D)
    if scenario.startswith("awgn"):
        snr = float(scenario[4:].replace("db", ""))
        y += rng.normal(0.0, rms * 10 ** (-snr / 20.0), D)
    elif scenario == "cosmic_impulse":
        ix = rng.choice(D, int(rng.integers(1, 5)), replace=False)
        y[ix] += rng.choice([-1.0, 1.0], len(ix)) * 30.0 * rms
    elif scenario == "16sample_burst":
        i = int(rng.integers(D - 16))
        y[i:i + 16] += rng.choice([-1.0, 1.0]) * 12.0 * rms
    elif scenario == "20pct_block_fade":
        ix = rng.choice(D, D // 5, replace=False)
        y[ix] *= 0.1
    return y


def _mean(values):
    return round(float(np.mean(values)), 4)


def run_phase(phase, seed_base, mks):
    rows = []
    cell_index = 0
    for m, k in mks:
        names = [f"concept-{i}" for i in range(m)]
        _, cb = sample_unitary_codebook(names, D, CODEBOOK_SEED)
        roles = [f"role-{j}" for j in range(k)]
        floor = min(1.0, k * math.log2(max(2, m)) / D)
        for scenario in SCENARIOS:
            rng = np.random.default_rng(seed_base + cell_index * 10007)
            cell_index += 1
            singles = []
            joints = []
            energies = []
            for _ in range(TRIALS):
                ids = rng.choice(m, k, replace=False)
                x = sum(
                    (bind(deterministic_role_vector(roles[j], D, CODEBOOK_SEED),
                          cb[int(ids[j])]) for j in range(k)),
                    np.zeros(D),
                )
                y = winsorize_channel_impulses(apply_channel(rng, x, scenario), 4.0)
                cap = HolographicThoughtCapsule(dim=D, namespace_seed=CODEBOOK_SEED)
                cap.psi = y
                single_hits = sum(
                    int(cap.decode_against_codebook(roles[j], names, cb)[0][0]
                        == names[int(ids[j])])
                    for j in range(k)
                )
                rep = cap.decode_all_residual_report(
                    roles, names, cb, min_cosine=0.0,
                    refine_passes=8, energy_tolerance=0.99,
                )
                joint_hits = sum(
                    int(rep["decoded"][roles[j]]["concept"] == names[int(ids[j])])
                    for j in range(k)
                )
                singles.append(single_hits / k)
                joints.append(joint_hits / k)
                energies.append(float(rep["explained_energy_fraction"]))
            singles_a = np.asarray(singles)
            joints_a = np.asarray(joints)
            energy_a = np.asarray(energies)
            adaptive = {}
            fallback_rates = {}
            for margin in MARGINS:
                threshold = min(1.0, floor + margin)
                use_single = energy_a < threshold
                adaptive[f"{margin:.2f}"] = _mean(
                    np.where(use_single, singles_a, joints_a)
                )
                fallback_rates[f"{margin:.2f}"] = round(float(use_single.mean()), 4)
            row = {
                "kind": "cell", "phase": phase, "dim": D, "m": m, "k": k,
                "floor": round(floor, 4), "scenario": scenario,
                "trials": TRIALS,
                "single_mean_top1": _mean(singles_a),
                "joint_refine8_mean_top1": _mean(joints_a),
                "energy_mean": _mean(energy_a),
                "energy_min": round(float(energy_a.min()), 4),
                "energy_max": round(float(energy_a.max()), 4),
                "adaptive_mean_top1": adaptive,
                "fallback_rate": fallback_rates,
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    return rows


def select_margin(calibration_rows):
    means = {}
    for margin in MARGINS:
        key = f"{margin:.2f}"
        means[key] = _mean([
            row["adaptive_mean_top1"][key] for row in calibration_rows
        ])
    selected = max(MARGINS, key=lambda m: (means[f"{m:.2f}"], -m))
    return selected, means


def summarize_phase(phase, rows, margin):
    key = f"{margin:.2f}"
    return {
        "kind": "summary", "phase": phase, "selected_margin": margin,
        "single_mean_top1": _mean([r["single_mean_top1"] for r in rows]),
        "joint_refine8_mean_top1": _mean(
            [r["joint_refine8_mean_top1"] for r in rows]
        ),
        "adaptive_mean_top1": _mean(
            [r["adaptive_mean_top1"][key] for r in rows]
        ),
        "awgn_mean_top1": _mean(
            [r["adaptive_mean_top1"][key] for r in rows
             if r["scenario"].startswith("awgn")]
        ),
        "single_awgn_mean_top1": _mean(
            [r["single_mean_top1"] for r in rows
             if r["scenario"].startswith("awgn")]
        ),
        "joint_awgn_mean_top1": _mean(
            [r["joint_refine8_mean_top1"] for r in rows
             if r["scenario"].startswith("awgn")]
        ),
        "control_fallback_rate": _mean(
            [r["fallback_rate"][key] for r in rows
             if not r["scenario"].startswith("awgn")]
        ),
        "adaptive_by_margin_overall": {
            f"{m:.2f}": _mean([r["adaptive_mean_top1"][f"{m:.2f}"] for r in rows])
            for m in MARGINS
        },
    }


def api_equivalence_check(selected_margin, seed_base, mks):
    mismatches = 0
    checked_cases = 0
    cell_index = 0
    for m, k in mks:
        names = [f"concept-{i}" for i in range(m)]
        _, cb = sample_unitary_codebook(names, D, CODEBOOK_SEED)
        roles = [f"role-{j}" for j in range(k)]
        floor = min(1.0, k * math.log2(max(2, m)) / D)
        for scenario in ("awgn-6db", "awgn0db", "16sample_burst"):
            rng = np.random.default_rng(
                seed_base + 900000 + cell_index * 7919
            )
            cell_index += 1
            ids = rng.choice(m, k, replace=False)
            x = sum(
                (bind(deterministic_role_vector(roles[j], D, CODEBOOK_SEED),
                      cb[int(ids[j])]) for j in range(k)),
                np.zeros(D),
            )
            y = winsorize_channel_impulses(apply_channel(rng, x, scenario), 4.0)
            cap = HolographicThoughtCapsule(dim=D, namespace_seed=CODEBOOK_SEED)
            cap.psi = y
            single = {
                roles[j]: cap.decode_against_codebook(roles[j], names, cb)[0]
                for j in range(k)
            }
            rep = cap.decode_all_residual_report(
                roles, names, cb, min_cosine=0.0,
                refine_passes=8, energy_tolerance=0.99,
            )
            joint = {
                role: (rep["decoded"][role]["concept"],
                       rep["decoded"][role]["cosine"])
                for role in roles
            }
            expected = (single if rep["explained_energy_fraction"]
                        < min(1.0, floor + selected_margin) else joint)
            actual = decode_capsule_robust(
                cap, names, cb, roles, sigma_limit=4.0,
                refine_passes=8, energy_fallback_margin=selected_margin,
            )
            checked_cases += 1
            for role in roles:
                if actual[role][0] != expected[role][0]:
                    mismatches += 1
                elif abs(actual[role][1] - expected[role][1]) > 1e-12:
                    mismatches += 1
    return {"kind": "api_check", "cases": checked_cases,
            "mismatches": mismatches,
            "selected_margin": selected_margin}


def main():
    calibration = run_phase("calibration", 771000000, ((128, 16), (128, 48)))
    selected, calibration_means = select_margin(calibration)
    validation = run_phase(
        "validation", 991000000,
        ((128, 16), (128, 48), (256, 16), (256, 48)),
    )
    summary_cal = summarize_phase("calibration", calibration, selected)
    summary_cal["selection_means_by_margin"] = calibration_means
    summary_val = summarize_phase("validation", validation, selected)
    api_check = api_equivalence_check(
        selected, 991000000,
        ((128, 16), (128, 48), (256, 16), (256, 48)),
    )
    rows = calibration + validation + [summary_cal, summary_val, api_check]
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    print(json.dumps(summary_cal), flush=True)
    print(json.dumps(summary_val), flush=True)
    print(json.dumps(api_check), flush=True)
    if api_check["mismatches"]:
        raise SystemExit("API fallback mismatch")


if __name__ == "__main__":
    main()
