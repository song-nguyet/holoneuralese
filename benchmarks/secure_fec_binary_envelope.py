"""Binary AEAD envelope vs Base64URI envelope for AEAD + RS FEC wire size.

Compares ntp1-aead:// Base64URL envelopes against the compact binary envelope
(NTAB magic + version + nonce + ciphertext+tag = 17 B header) when sealing
compressed g3 NTP1 frames and sharding with systematic RS(k,m) FEC, including
grouped NTG1 packets at G=4, erasure roundtrips, and tamper rejection.

Owner-run synthetic benchmark at d=1024, M=128, K in {16, 48}; one key, unique
counter nonces per message. Not independent replication.

Output: benchmarks/secure_fec_binary_envelope_results.jsonl
Run:    PYTHONPATH=src python benchmarks/secure_fec_binary_envelope.py
"""
import json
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
    encode_secure_fec_shards,
    encode_secure_fec_shards_sequenced,
    sample_unitary_codebook,
)

OUT = os.path.join(
    os.path.dirname(__file__), "secure_fec_binary_envelope_results.jsonl"
)
D, M, SEED = 1024, 128, 20300102
KS = (16, 48)
CONFIGS = ((8, 4), (8, 8), (16, 8))
GROUP_SIZE = 4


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
        frame = encode_ntp_bytes(cap, bits="g3", compress=True)
        expected, expected_meta = decode_ntp_bytes(frame)
        for k, m in CONFIGS:
            row_index += 1
            ad = b"session-A"
            nonce_base = 20000 + row_index * 10

            def nonce(offset):
                return (nonce_base + offset).to_bytes(12, "little")

            uri_shards = encode_secure_fec_shards(
                cap, transport, k, m, bits="g3", compress=True,
                associated_data=ad, nonce=nonce(1),
            )
            bin_shards = encode_secure_fec_shards(
                cap, transport, k, m, bits="g3", compress=True,
                associated_data=ad, nonce=nonce(2),
                binary_envelope=True,
            )
            seq_bin_shards = encode_secure_fec_shards_sequenced(
                cap, transport, row_index, k, m, bits="g3", compress=True,
                associated_data=ad, nonce=nonce(3),
                binary_envelope=True,
            )
            uri_packets = uri_shards.packetize()
            bin_packets = bin_shards.packetize()
            uri_grouped = uri_shards.packetize_grouped(GROUP_SIZE)
            bin_grouped = bin_shards.packetize_grouped(GROUP_SIZE)
            self_cap, _ = decode_secure_ntp_fec_packets(
                bin_packets[:k], transport, associated_data=ad
            )
            assert np.allclose(self_cap.psi, expected.psi)

            rng = np.random.default_rng(
                19000 + 31 * k_roles + 97 * k + 7 * m
            )
            verified = 0
            for _ in range(20):
                erased = set(
                    rng.choice(k + m, m, replace=False).tolist()
                )
                kept = [
                    p for i, p in enumerate(bin_packets) if i not in erased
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
            assert verified == 20, f"binary erasure patterns: {verified}/20"
            max_group_loss = m // GROUP_SIZE
            total_groups = len(bin_grouped)
            g_rng = np.random.default_rng(
                19500 + 37 * k_roles + 89 * k + 11 * m
            )
            g_verified = 0
            for _ in range(20):
                erased = set(
                    g_rng.choice(
                        total_groups, max_group_loss, replace=False
                    ).tolist()
                )
                kept = [
                    p for i, p in enumerate(bin_grouped) if i not in erased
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
            assert g_verified == 20, f"grouped erasure patterns: {g_verified}/20"

            # Forged binary valid-FEC message with tampered ciphertext.
            tampered_env = bytearray(
                transport.seal_bytes_binary(
                    frame, associated_data=ad, nonce=nonce(4)
                )
            )
            tampered_env[-20] ^= 1
            forged = encode_fec_shards(bytes(tampered_env), k, m).packetize()
            tamper_rejected = False
            try:
                decode_secure_ntp_fec_packets(
                    forged, transport, associated_data=ad
                )
            except ValueError as exc:
                tamper_rejected = "authentication failed" in str(exc)
            assert tamper_rejected

            def ratio(a, b):
                return round(a / b, 4)

            uri_env_bytes = uri_shards.original_length
            bin_env_bytes = bin_shards.original_length
            row = {
                "experiment": "secure_fec_binary_envelope",
                "dim": D, "codebook": M, "K": k_roles,
                "frame_bytes": len(frame), "config": f"rs_{k}_{m}",
                "data_shards": k, "parity_shards": m,
                "uri_envelope_bytes": uri_env_bytes,
                "binary_envelope_bytes": bin_env_bytes,
                "binary_vs_uri_envelope": ratio(
                    bin_env_bytes, uri_env_bytes
                ),
                "sequenced_binary_envelope_bytes": (
                    seq_bin_shards.original_length
                ),
                "uri_ntf1_bytes": sum(map(len, uri_packets)),
                "binary_ntf1_bytes": sum(map(len, bin_packets)),
                "binary_vs_uri_ntf1": ratio(
                    sum(map(len, bin_packets)), sum(map(len, uri_packets))
                ),
                "uri_grouped_bytes": sum(map(len, uri_grouped)),
                "binary_grouped_bytes": sum(map(len, bin_grouped)),
                "binary_vs_uri_grouped": ratio(
                    sum(map(len, bin_grouped)), sum(map(len, uri_grouped))
                ),
                "binary_grouped_vs_repetition3": ratio(
                    sum(map(len, bin_grouped)), 3 * len(frame)
                ),
                "group_size": GROUP_SIZE,
                "binary_erasure_patterns_verified": verified,
                "binary_grouped_patterns_verified": g_verified,
                "tamper_rejected_by_aead": tamper_rejected,
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
