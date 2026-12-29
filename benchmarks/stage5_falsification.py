"""Stage-5 falsification probes: quantization and targeted cross-branch interference.

No learned parameters. All vectors and perturbations are seeded. The script
reports Top-1 retrieval and cosine against the intended branch after decode.
Run: PYTHONPATH=src python benchmarks/stage5_falsification.py
"""
import json
import sys

import numpy as np

sys.path.insert(0, "src")
from holoneuralese.unitary_hrr import bind, deterministic_role_vector, sample_unitary_codebook, unbind

SEED = 20261230
DIM = 1024
CODEBOOK_SIZE = 256
TRIALS = 30
LOADS = (16, 21, 32)
BITS = (None, 8, 4, 2)
ATTACK_AMPLITUDES = (0.0, 0.25, 0.5, 1.0, 2.0)


def quantize(x, bits):
    if bits is None:
        return x.copy()
    qmax = (1 << (bits - 1)) - 1
    scale = max(float(np.max(np.abs(x))) / qmax, 1e-15)
    return np.clip(np.rint(x / scale), -qmax - 1, qmax) * scale


def decode(capsule, role, codebook):
    x = unbind(role, capsule)
    sims = codebook @ x
    idx = int(np.argmax(sims))
    cosine = float(sims[idx] / (np.linalg.norm(x) + 1e-15))
    return idx, cosine


def trial_capacity(rng, codebook, K, bits):
    chosen = rng.choice(CODEBOOK_SIZE, K, replace=False)
    roles = [deterministic_role_vector(f"stage5-role-{j}", DIM, SEED) for j in range(K)]
    capsule = sum((bind(roles[j], codebook[idx]) for j, idx in enumerate(chosen)), np.zeros(DIM))
    capsule = quantize(capsule, bits)
    ok, cos = 0, []
    for j, idx in enumerate(chosen):
        got, c = decode(capsule, roles[j], codebook)
        ok += int(got == idx)
        cos.append(c)
    return ok / K, float(np.mean(cos))


def trial_attack(rng, codebook, K, amplitude):
    chosen = rng.choice(CODEBOOK_SIZE, K, replace=False)
    roles = [deterministic_role_vector(f"stage5-role-{j}", DIM, SEED) for j in range(K)]
    victim = int(rng.integers(K))
    capsule = sum((bind(roles[j], codebook[idx]) for j, idx in enumerate(chosen)), np.zeros(DIM))
    # Adversary knows the victim's public role and injects a valid codeword.
    decoy = int(rng.choice([i for i in range(CODEBOOK_SIZE) if i not in chosen]))
    capsule += amplitude * bind(roles[victim], codebook[decoy])
    after, cos = decode(capsule, roles[victim], codebook)
    return int(after == chosen[victim]), int(after == decoy), cos


def summarize(values):
    x = np.asarray(values, dtype=float)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)),
            "ci95_normal": [float(max(0, x.mean()-1.96*x.std(ddof=1)/np.sqrt(len(x)))),
                            float(min(1, x.mean()+1.96*x.std(ddof=1)/np.sqrt(len(x))))]}


def main():
    rng = np.random.default_rng(SEED)
    _, codebook = sample_unitary_codebook([f"concept-{i}" for i in range(CODEBOOK_SIZE)], DIM, SEED)
    rows = []
    for K in LOADS:
        for bits in BITS:
            acc, cos = zip(*(trial_capacity(rng, codebook, K, bits) for _ in range(TRIALS)))
            row = {"experiment": "global_scalar_quantization", "d": DIM, "K": K,
                   "d_over_K": DIM/K, "bits": bits or "float64", "trials": TRIALS,
                   "top1": summarize(acc), "decoded_cosine": summarize(cos)}
            rows.append(row); print(json.dumps(row), flush=True)
    for K in (16, 32):
        for amp in ATTACK_AMPLITUDES:
            vals = [trial_attack(rng, codebook, K, amp) for _ in range(TRIALS)]
            row = {"experiment": "same_role_valid_codeword_injection", "d": DIM, "K": K,
                   "amplitude": amp, "trials": TRIALS,
                   "victim_top1": summarize([v[0] for v in vals]),
                   "decoy_top1": summarize([v[1] for v in vals]),
                   "decoded_cosine": summarize([v[2] for v in vals])}
            rows.append(row); print(json.dumps(row), flush=True)
    print("SUMMARY " + json.dumps({"seed": SEED, "results": rows}), flush=True)


if __name__ == "__main__":
    main()
