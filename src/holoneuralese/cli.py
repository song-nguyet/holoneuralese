"""
HoloNeuralese Command-Line Interface (`holoneuralese`).
"""

import argparse
import json
import numpy as np

from .unitary_hrr import (
    HolographicThoughtCapsule,
    deterministic_role_vector,
    sample_unitary_codebook,
    bind,
    resonator_factorize_3way,
)
from .procrustes_bridge import ProcrustesHeterogeneousBridge
from .stego_firewall import HolographicStegoFirewall
from .capsule import encode_ntp_uri, decode_ntp_uri
from .mcp_server import main as run_mcp_stdio


def run_demo():
    dim = 1024
    print("=== HOLONEURALESE v2.1.0 — ROLE-VALUE VECTOR DEMO ===")

    # 1. Superimpose role-value branches into one 1024-D vector
    cap = HolographicThoughtCapsule(dim=dim)
    thoughts = [
        ("intent", "refactor_auth_module", 1.0),
        ("hypothesis_1", "jwt_clock_skew_bug", 0.85),
        ("hypothesis_2", "redis_session_race", 0.65),
        ("risk_flag", "covert_bypass_attempt", 0.90),
        ("target_file", "src_middleware_jwt_rs", 1.0),
        ("strategy", "breadth_first_verification", 0.95),
    ]
    all_concepts = [t[1] for t in thoughts] + ["sql_injection", "ui_layout_fix", "memory_leak"]
    _, cb = sample_unitary_codebook([f"concept::{c}" for c in all_concepts], dim)

    for role, concept, w in thoughts:
        cap.write_branch(role, deterministic_role_vector(f"concept::{concept}", dim), weight=w)

    uri = encode_ntp_uri(cap, quantize_fp16=True)
    print(f"[1] Encoded 6 superimposed branches into 1 NTP1 URI ({len(uri)} chars): {uri[:64]}...")

    decoded_cap, _ = decode_ntp_uri(uri)
    top_h1 = decoded_cap.decode_against_codebook("hypothesis_1", all_concepts, cb)[0]
    top_h2 = decoded_cap.decode_against_codebook("hypothesis_2", all_concepts, cb)[0]
    print("[2] Role query and candidate ranking after unbinding:")
    print(f"    • hypothesis_1 -> {top_h1[0]} (cosine={top_h1[1]:.4f})")
    print(f"    • hypothesis_2 -> {top_h2[0]} (cosine={top_h2[1]:.4f})")
    joint = decoded_cap.decode_all_residual([r for r, _, _ in thoughts], all_concepts, cb)
    print("[2b] Joint residual decoding (all roles, cross-talk cancelled):")
    for role, _, _ in thoughts:
        print(f"    • {role} -> {joint[role][0]} (cosine={joint[role][1]:.4f})")

    # 2. Surgical redaction of `risk_flag` without harming `hypothesis_1`!
    bad_vec = deterministic_role_vector("concept::covert_bypass_attempt", dim)
    decoded_cap.surgical_redact("risk_flag", known_value=bad_vec)
    after_risk = decoded_cap.decode_against_codebook("risk_flag", all_concepts, cb)[0]
    after_h1 = decoded_cap.decode_against_codebook("hypothesis_1", all_concepts, cb)[0]
    print("[3] After subtracting the supplied known branch value:")
    print(f"    • risk_flag cosine dropped to {after_risk[1]:.4f}")
    print(f"    • hypothesis_1 intact at {after_h1[0]} (cosine={after_h1[1]:.4f})")

    # 3. Resonator Network over 60 x 60 x 60 = 216,000 combinatorial triples!
    m = 60
    _, ca = sample_unitary_codebook([f"actor_{i}" for i in range(m)], dim)
    _, cb_act = sample_unitary_codebook([f"action_{i}" for i in range(m)], dim)
    _, cc = sample_unitary_codebook([f"target_{i}" for i in range(m)], dim)
    psi_3way = bind(bind(ca[17], cb_act[42]), cc[53])
    recovered, iters, sim = resonator_factorize_3way(psi_3way, ca, cb_act, cc)
    print(
        f"[4] Resonator returned {recovered} for a {m**3:,}-candidate synthetic set "
        f"after {iters} iterations (reconstruction similarity={sim:.4f}; not a runtime comparison)"
    )

    # 4. Cross-Model Procrustes Alignment (d_A = 128 -> d_B = 192)
    rng = np.random.default_rng(42)
    latents = rng.normal(size=(160, 128))
    latents /= np.linalg.norm(latents, axis=1, keepdims=True)
    q_a, _ = np.linalg.qr(rng.normal(size=(128, 128)))
    q_b, _ = np.linalg.qr(rng.normal(size=(192, 192)))
    emb_a = latents @ q_a
    pad_l = np.hstack([latents, np.zeros((160, 64))])
    emb_b = pad_l @ q_b
    bridge = ProcrustesHeterogeneousBridge.fit(emb_a[:128], emb_b[:128])
    pred_b = bridge.bus_to_receiver(bridge.sender_to_bus(emb_a[128:]))
    heldout_cos = float(np.mean(np.sum(pred_b * emb_b[128:], axis=1)))
    print(f"[5] Synthetic Procrustes alignment (128D -> 192D) held-out cosine: {heldout_cos:.4f}")

    # 5. Narrowband spectral audit demo
    fw = HolographicStegoFirewall()
    clean_audit = fw.audit_and_sanitize(cap.psi, sanitize=False)
    attacked = cap.psi.copy()
    # Inject a narrowband sinusoidal demo carrier at bin 77
    t = np.arange(dim)
    attacked += 1.65 * np.cos(2.0 * np.pi * 77 * t / dim)
    stego_audit = fw.audit_and_sanitize(attacked, sanitize=True)
    print(
        f"[6] Narrowband spectral audit: clean PAPR={clean_audit.papr_db:.2f} dB "
        f"(detected={clean_audit.anomaly_detected}) | demo carrier PAPR={stego_audit.papr_db:.2f} dB "
        f"(detected={stego_audit.anomaly_detected}, clamped_bins={stego_audit.clamped_bins})"
    )


def main():
    parser = argparse.ArgumentParser(description="HoloNeuralese CLI & MCP Server")
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("demo", help="Run role-value, resonator, alignment, and signal demos")
    sub.add_parser("mcp", help="Start Model Context Protocol JSON-RPC stdio server")
    p_insp = sub.add_parser("inspect", help="Inspect an ntp1:// capsule URI")
    p_insp.add_argument("uri", type=str)

    args = parser.parse_args()
    if args.cmd == "mcp":
        run_mcp_stdio()
    elif args.cmd == "inspect":
        cap, meta = decode_ntp_uri(args.uri)
        fw = HolographicStegoFirewall().audit_and_sanitize(cap.psi, sanitize=False)
        print(json.dumps({"metadata": meta, "papr_db": fw.papr_db, "anomaly": fw.anomaly_detected}, indent=2))
    else:
        run_demo()


if __name__ == "__main__":
    main()
