"""Stage-1 measurements (roadmap issue #8): branch MAC overhead and
structural anti-steganography projection vs the narrowband firewall.

Run: PYTHONPATH=src python benchmarks/stage1_integrity.py
Seed 20261227 throughout. d=1024, K=32, codebook 200 unless noted.
"""
import time
import numpy as np

from holoneuralese.integrity import (
    project_quantized,
    reconstruct_from_decoded,
    seal_capsule,
    verify_branch,
    verify_capsule,
)
from holoneuralese.stego_firewall import HolographicStegoFirewall
from holoneuralese.unitary_hrr import HolographicThoughtCapsule, sample_unitary_codebook

KEY = b"stage1-benchmark-shared-key-0123456"
rng = np.random.default_rng(20261227)


def make(k=32, d=1024):
    names = [f"v{i}" for i in range(200)]
    _, cb = sample_unitary_codebook(names, d, namespace_seed=int(rng.integers(1_000_000_000)))
    cap = HolographicThoughtCapsule(dim=d)
    values = {}
    for j in range(k):
        cap.write_branch(f"r{j}", cb[j])
        values[f"r{j}"] = cb[j]
    return cap, names, cb, values


def top1(psi, names, cb, k=32):
    cap = HolographicThoughtCapsule(dim=len(psi))
    cap.psi = psi.copy()
    return np.mean([cap.decode_against_codebook(f"r{j}", names, cb)[0][0] == names[j]
                    for j in range(k)])


# --- 1a overhead ---
cap, names, cb, values = make()
t0 = time.perf_counter()
for _ in range(200):
    sealed = seal_capsule(cap, values, KEY, nonce=b"\x01" * 16)
seal_ms = (time.perf_counter() - t0) / 200 * 1000
t0 = time.perf_counter()
for _ in range(200):
    verify_capsule(sealed, KEY)
    for j in range(32):
        verify_branch(sealed, f"r{j}", cb[j], KEY)
verify_ms = (time.perf_counter() - t0) / 200 * 1000
print(f"1a MAC: overhead {sealed.overhead_bytes} B/capsule "
      f"(16 nonce + 16 capsule tag + 16x32 branch tags), "
      f"seal {seal_ms:.3f} ms, verify capsule+32 branches {verify_ms:.3f} ms")

# --- 1b projection vs firewall ---
fw = HolographicStegoFirewall()
print("1b spread-spectrum 32 bits: bit recovery / Top-1")
print("amp | firewall | int8 | int4 | int2 | reconstruct | base Top-1")
for amp in (0.02, 0.05, 0.1, 0.2):
    rows = {k: [] for k in ("fw", "q8", "q4", "q2", "recon", "recon_top1", "base_top1")}
    for _ in range(20):
        cap, names, cb, _ = make()
        psi = cap.psi.copy()
        codes = rng.standard_normal((32, 1024))
        codes /= np.linalg.norm(codes, axis=1, keepdims=True)
        bits = rng.choice([-1, 1], 32)
        stego = psi + amp * np.linalg.norm(psi) * (bits @ codes) / np.sqrt(32)
        rows["fw"].append(np.mean(np.sign(codes @ (fw.audit_and_sanitize(stego).sanitized_psi - psi)) == bits))
        for key, b in (("q8", 8), ("q4", 4), ("q2", 2)):
            rows[key].append(np.mean(np.sign(codes @ (project_quantized(stego, b) - psi)) == bits))
        cap.psi = stego
        rebuilt, decoded = reconstruct_from_decoded(cap, names, cb)
        rows["recon"].append(np.mean(np.sign(codes @ (rebuilt.psi - psi)) == bits))
        rows["recon_top1"].append(np.mean([decoded[f"r{j}"][0] == names[j] for j in range(32)]))
        rows["base_top1"].append(top1(psi, names, cb))
    m = {k: float(np.mean(v)) for k, v in rows.items()}
    print(f"{amp:.2f} | {m['fw']:.3f} | {m['q8']:.3f} | {m['q4']:.3f} | {m['q2']:.3f} | "
          f"{m['recon']:.3f} (Top-1 {m['recon_top1']:.3f}) | {m['base_top1']:.3f}")
