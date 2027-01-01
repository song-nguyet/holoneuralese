"""AEAD + Reed-Solomon FEC secure pipeline: wire overhead and erasure recovery.

Seals a compressed g3 NTP1 frame with AES-256-GCM (``AEADTransport``) and then
encodes the resulting ``ntp1-aead://`` envelope bytes as systematic RS(k,m)
shards, comparing individual NTF1 and grouped NTG1 packet bytes with plain
(unencrypted) FEC at d=1024, M=128, K in {16, 48}. Verifies 20 random erasure
patterns per config, grouped erasure patterns, and AEAD tamper rejection.

Synthetic owner-run benchmark; nonces are distinct 12-byte counters per row
for this single-key measurement (production must use unique nonces per message
and manage replay policy separately). Not independent replication.

Output: benchmarks/secure_fec_pipeline_results.jsonl
Run:    PYTHONPATH=src python benchmarks/secure_fec_pipeline.py
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    AEADTransport,
    HolographicThoughtCapsule,
    decode_ntp_bytes,
    decode_secure_ntp_fec_packets,
    encode_fec_shards,
    encode_ntp_bytes,
    encode_ntp_fec_shards,
    encode_secure_fec_shards,
    sample_unitary_codebook,
)

OUT = os.path.join(os.path.dirname(__file__), "secure_fec_pipeline_results.jsonl")
D, M, SEED = 1024, 128, 20300102
KS = (16, 48)
CONFIGS = ((8, 4), (8, 8), (16, 8))
P_RATES = (0.10, 0.20, 0.30, 0.40)
GROUP_SIZE = 4


def survival(n, k, p):
    return sum(
        math.comb(n, j) * (p ** (n - j)) * ((1.0 - p) ** j)
        for j in range(k, n + 1)
    )


def main():
    names = [f"space-concept-{i}" for i in range(M)]
    _, cb = sample_unitary_codebook(names, D, SEED)
    transport = AEADTransport(bytes(range(32)))
    rows = []
    row_index = 0
    for k_roles in KS:
        roles = [f"space-role-{j}" for j in range(k_roles)]
        cap = HolographicThoughtCapsule(dim=D, namespace_seed=SEED)
        for j in range(k_roles):
            cap.write_branch(roles[j], cb[j])
        frame_bytes = encode_ntp_bytes(cap, bits="g3", compress=True)
        expected, expected_meta = decode_ntp_bytes(frame_bytes)
        for k, m in CONFIGS:
            row_index += 1
            nonce = row_index.to_bytes(12, "little")
            ad = b"session-A"
            plain = encode_ntp_fec_shards(
                cap, k, m, bits="g3", compress=True
            )
            plain_pkts = plain.packetize()
            plain_grouped = plain.packetize_grouped(GROUP_SIZE)
            secure = encode_secure_fec_shards(
                cap, transport, k, m, bits="g3", compress=True,
                associated_data=ad, nonce=nonce,
            )
            secure_pkts = secure.packetize()
            secure_grouped = secure.packetize_grouped(GROUP_SIZE)
            envelope_bytes = secure.original_length
            self_test, _ = decode_secure_ntp_fec_packets(
                secure_pkts, transport, associated_data=ad
            )
            assert np.allclose(self_test.psi, expected.psi)
            assert self_test.manifest_roles == expected.manifest_roles

            rng = np.random.default_rng(
                15000 + 23 * k_roles + 89 * k + 5 * m
            )
            verified = 0
            for _ in range(20):
                erased = set(
                    rng.choice(k + m, m, replace=False).tolist()
                )
                kept = [
                    p for i, p in enumerate(secure_pkts) if i not in erased
                ]
                try:
                    decoded, meta = decode_secure_ntp_fec_packets(
                        kept, transport, associated_data=ad
                    )
                except ValueError:
                    continue
                if (
                    np.allclose(decoded.psi, expected.psi)
                    and decoded.manifest_roles == expected.manifest_roles
                    and meta == expected_meta
                ):
                    verified += 1

            assert verified == 20, f"individual erasure patterns: {verified}/20"
            if k % GROUP_SIZE == 0 and m % GROUP_SIZE == 0:
                g_rng = np.random.default_rng(
                    16000 + 29 * k_roles + 83 * k + 7 * m
                )
                g_verified = 0
                total_groups = len(secure_grouped)
                max_loss_groups = m // GROUP_SIZE
                for _ in range(20):
                    erased = set(
                        g_rng.choice(
                            total_groups, max_loss_groups, replace=False
                        ).tolist()
                    )
                    kept = [
                        p for i, p in enumerate(secure_grouped)
                        if i not in erased
                    ]
                    try:
                        decoded, meta = decode_secure_ntp_fec_packets(
                            kept, transport, associated_data=ad
                        )
                    except ValueError:
                        continue
                    if (
                        np.allclose(decoded.psi, expected.psi)
                        and decoded.manifest_roles == expected.manifest_roles
                        and meta == expected_meta
                    ):
                        g_verified += 1
            else:
                g_verified = None
            if g_verified is not None:
                assert g_verified == 20, f"grouped erasure patterns: {g_verified}/20"

            # Forge a valid FEC message with a tampered AEAD ciphertext; the
            # FEC layer accepts it, AEAD must reject it before NTP decode.
            envelope = transport.seal_bytes(
                frame_bytes, associated_data=ad,
                nonce=(row_index + 1000).to_bytes(12, "little"),
            )
            pos = len("ntp1-aead://v1.") + 24 + 1 + 12
            replacement = "A" if envelope[pos] != "A" else "B"
            tampered = envelope[:pos] + replacement + envelope[pos + 1:]
            forged = encode_fec_shards(
                tampered.encode("utf-8"), k, m
            ).packetize()
            tamper_rejected = False
            try:
                decode_secure_ntp_fec_packets(
                    forged, transport, associated_data=ad
                )
            except ValueError as exc:
                tamper_rejected = "authentication failed" in str(exc)
            assert tamper_rejected

            seq_envelope = transport.seal_sequenced(
                frame_bytes, row_index, associated_data=ad,
                nonce=(row_index + 2000).to_bytes(12, "little"),
            )
            seq_env_bytes = len(seq_envelope.encode("utf-8"))

            def ratio(a, b):
                return round(a / b, 4)

            row = {
                "experiment": "secure_fec_pipeline", "dim": D, "codebook": M,
                "K": k_roles, "frame_bytes": len(frame_bytes),
                "config": f"rs_{k}_{m}", "data_shards": k,
                "parity_shards": m,
                "plain_shard_size": plain.shard_size,
                "secure_shard_size": secure.shard_size,
                "aead_envelope_bytes": envelope_bytes,
                "sequenced_envelope_bytes": seq_env_bytes,
                "sequenced_overhead_bytes": seq_env_bytes - envelope_bytes,
                "envelope_overhead_ratio": ratio(envelope_bytes, len(frame_bytes)),
                "plain_ntf1_bytes": sum(map(len, plain_pkts)),
                "secure_ntf1_bytes": sum(map(len, secure_pkts)),
                "secure_vs_plain_ntf1": ratio(
                    sum(map(len, secure_pkts)), sum(map(len, plain_pkts))
                ),
                "plain_grouped_bytes": sum(map(len, plain_grouped)),
                "secure_grouped_bytes": sum(map(len, secure_grouped)),
                "secure_vs_plain_grouped": ratio(
                    sum(map(len, secure_grouped)), sum(map(len, plain_grouped))
                ),
                "secure_grouped_vs_repetition3": ratio(
                    sum(map(len, secure_grouped)), 3 * len(frame_bytes)
                ),
                "group_size": GROUP_SIZE,
                "secure_erasure_patterns_verified": verified,
                "secure_grouped_patterns_verified": g_verified,
                "tamper_rejected_by_aead": tamper_rejected,
                "packet_loss_success_probability": {
                    f"{p:.2f}": round(survival(k + m, k, p), 5)
                    for p in P_RATES
                },
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
