"""Tests for AEAD-authenticated Reed-Solomon FEC transport composition."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    AEADTransport,
    HolographicThoughtCapsule,
    ReplayWindow,
    decode_ntp_bytes,
    decode_secure_fec_shards,
    decode_secure_fec_shards_sequenced,
    decode_secure_ntp_fec_packets,
    decode_secure_ntp_fec_packets_sequenced,
    encode_fec_shards,
    encode_ntp_bytes,
    encode_secure_fec_shards,
    encode_secure_fec_shards_sequenced,
    encode_secure_ntp_fec_packets,
    encode_secure_ntp_fec_packets_sequenced,
    sample_unitary_codebook,
)


class TestSecureFec(unittest.TestCase):

    def setUp(self):
        self.key = bytes(range(32))
        self.transport = AEADTransport(self.key)
        self.cap = self._capsule()

    def _capsule(self, d=128, seed=31):
        _, cb = sample_unitary_codebook(["a", "b", "c"], d, seed)
        cap = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        cap.write_branch("left", cb[0])
        cap.write_branch("right", cb[1])
        return cap

    def test_secure_fec_roundtrip_erasure_grouped_and_packet_skip(self):
        nonce = bytes(range(12))
        ad = b"peer-A"
        expected, expected_meta = decode_ntp_bytes(
            encode_ntp_bytes(self.cap, bits="g3", compress=True)
        )
        shards = encode_secure_fec_shards(
            self.cap, self.transport, 4, 3,
            bits="g3", compress=True, associated_data=ad, nonce=nonce,
        )
        packets = shards.packetize()
        self.assertEqual(len(packets), 7)
        decoded, meta = decode_secure_ntp_fec_packets(
            packets, self.transport, associated_data=ad
        )
        self.assertEqual(meta, expected_meta)
        np.testing.assert_allclose(decoded.psi, expected.psi, atol=1e-12)
        # Any k shards via the shard-set API too.
        decoded2, _ = decode_secure_fec_shards(
            shards, self.transport,
            {i: shards.shards[i] for i in (0, 2, 4, 6)},
            associated_data=ad,
        )
        np.testing.assert_allclose(decoded2.psi, expected.psi, atol=1e-12)
        # Dropping 3 of 7 packets leaves k=4 and reconstructs.
        decoded3, _ = decode_secure_ntp_fec_packets(
            [packets[i] for i in (0, 2, 4, 6)],
            self.transport, associated_data=ad,
        )
        np.testing.assert_allclose(decoded3.psi, expected.psi, atol=1e-12)
        with self.assertRaises(ValueError):
            decode_secure_ntp_fec_packets(
                packets[:3], self.transport, associated_data=ad
            )

        # Grouped NTG1 packets: 7 shards -> [2,2,2,1]; drop group 0 leaves 5.
        grouped_shards = encode_secure_fec_shards(
            self.cap, self.transport, 4, 3,
            bits="g3", compress=True, associated_data=ad,
            nonce=bytes([9]) * 12,
        )
        grouped = grouped_shards.packetize_grouped(2)
        self.assertEqual(len(grouped), 4)
        decoded_g, _ = decode_secure_ntp_fec_packets(
            grouped[1:], self.transport, associated_data=ad
        )
        np.testing.assert_allclose(decoded_g.psi, expected.psi, atol=1e-12)
        damaged = bytearray(grouped[0])
        damaged[20] ^= 0x01
        received = [bytes(damaged)] + grouped[1:]
        with self.assertRaises(ValueError):
            decode_secure_ntp_fec_packets(
                received, self.transport, associated_data=ad
            )
        decoded_skip, _ = decode_secure_ntp_fec_packets(
            received, self.transport, ignore_corrupt=True, associated_data=ad
        )
        np.testing.assert_allclose(decoded_skip.psi, expected.psi, atol=1e-12)
        # Convenience packet wrapper matches shard API.
        wrapped = encode_secure_ntp_fec_packets(
            self.cap, self.transport, 4, 3,
            bits="g3", compress=True, associated_data=ad,
            nonce=bytes([7]) * 12, shards_per_packet=2,
        )
        self.assertEqual(len(wrapped), 4)
        decoded_w, _ = decode_secure_ntp_fec_packets(
            wrapped[1:], self.transport, associated_data=ad
        )
        np.testing.assert_allclose(decoded_w.psi, expected.psi, atol=1e-12)
        for bad_g in (0, 256, True, "2"):
            with self.assertRaises(ValueError):
                encode_secure_ntp_fec_packets(
                    self.cap, self.transport, 4, 3, bits="g3",
                    shards_per_packet=bad_g,
                )

    def test_secure_fec_authentication_context_tamper_and_validation(self):
        ad = b"peer-A"
        packets = encode_secure_ntp_fec_packets(
            self.cap, self.transport, 4, 3,
            bits="g3", compress=True, associated_data=ad,
            nonce=bytes([1]) * 12,
        )
        wrong_key = AEADTransport(b"y" * 32)
        with self.assertRaisesRegex(ValueError, "authentication failed"):
            decode_secure_ntp_fec_packets(
                packets, wrong_key, associated_data=ad
            )
        with self.assertRaisesRegex(ValueError, "authentication failed"):
            decode_secure_ntp_fec_packets(
                packets, self.transport, associated_data=b"peer-B"
            )
        # Forged valid FEC shards carrying a tampered AEAD ciphertext: CRC and
        # data CRC pass at the FEC layer, but AEAD must fail before NTP decode.
        frame = encode_ntp_bytes(self.cap, bits="g3", compress=True)
        envelope = self.transport.seal_bytes(
            frame, associated_data=ad, nonce=bytes([2]) * 12
        )
        pos = len("ntp1-aead://v1.") + 24 + 1 + 12
        replacement = "A" if envelope[pos] != "A" else "B"
        tampered = envelope[:pos] + replacement + envelope[pos + 1:]
        forged = encode_fec_shards(
            tampered.encode("utf-8"), 4, 3
        ).packetize()
        with self.assertRaisesRegex(ValueError, "authentication failed"):
            decode_secure_ntp_fec_packets(
                forged, self.transport, associated_data=ad
            )
        # Valid FEC payload that is not UTF-8 is rejected before AEAD.
        not_utf8 = encode_fec_shards(b"\xff\xfe" * 20, 4, 3).packetize()
        with self.assertRaisesRegex(ValueError, "not UTF-8"):
            decode_secure_ntp_fec_packets(not_utf8, self.transport)
        # Type validation.
        for bad_transport in (object(), None, "transport"):
            with self.subTest(bad_transport=bad_transport), self.assertRaises(ValueError):
                encode_secure_ntp_fec_packets(
                    self.cap, bad_transport, 4, 3, bits="g3"
                )
            with self.assertRaises(ValueError):
                decode_secure_ntp_fec_packets(
                    packets, bad_transport, associated_data=ad
                )
            with self.assertRaises(ValueError):
                decode_secure_fec_shards(
                    encode_secure_fec_shards(
                        self.cap, self.transport, 4, 3, bits="g3",
                        nonce=bytes([3]) * 12,
                    ),
                    bad_transport,
                    [0, 1, 2, 3],
                )
        with self.assertRaises(ValueError):
            decode_secure_fec_shards(
                "not-a-shard-set", self.transport, []
            )


    def test_sequenced_secure_fec_roundtrip_erasure_grouped_and_replay(self):
        ad = b"peer-A"
        expected, expected_meta = decode_ntp_bytes(
            encode_ntp_bytes(self.cap, bits="g3", compress=True)
        )
        packets = encode_secure_ntp_fec_packets_sequenced(
            self.cap, self.transport, 10, 4, 3,
            bits="g3", compress=True, associated_data=ad,
            nonce=bytes([11]) * 12,
        )
        self.assertEqual(len(packets), 7)
        window = ReplayWindow(window_size=4)
        decoded, meta, seq = decode_secure_ntp_fec_packets_sequenced(
            [packets[i] for i in (0, 2, 4, 6)],
            self.transport, window, associated_data=ad,
        )
        self.assertEqual(seq, 10)
        self.assertEqual(meta, expected_meta)
        np.testing.assert_allclose(decoded.psi, expected.psi, atol=1e-12)
        with self.assertRaisesRegex(ValueError, "replayed or out-of-window"):
            decode_secure_ntp_fec_packets_sequenced(
                packets[:4], self.transport, window, associated_data=ad
            )

        # Out-of-order newer sequence is accepted; old one is rejected.
        p12 = encode_secure_ntp_fec_packets_sequenced(
            self.cap, self.transport, 12, 4, 3,
            bits="g3", compress=True, associated_data=ad,
            nonce=bytes([12]) * 12,
        )
        _, _, seq12 = decode_secure_ntp_fec_packets_sequenced(
            p12[:4], self.transport, window, associated_data=ad
        )
        self.assertEqual(seq12, 12)
        p11 = encode_secure_ntp_fec_packets_sequenced(
            self.cap, self.transport, 11, 4, 3,
            bits="g3", compress=True, associated_data=ad,
            nonce=bytes([13]) * 12,
        )
        _, _, seq11 = decode_secure_ntp_fec_packets_sequenced(
            p11[:4], self.transport, window, associated_data=ad
        )
        self.assertEqual(seq11, 11)
        # Sequence 8 is now 4 behind highest 12 with window_size 4 -> reject.
        p8 = encode_secure_ntp_fec_packets_sequenced(
            self.cap, self.transport, 8, 4, 3,
            bits="g3", compress=True, associated_data=ad,
            nonce=bytes([14]) * 12,
        )
        with self.assertRaisesRegex(ValueError, "replayed or out-of-window"):
            decode_secure_ntp_fec_packets_sequenced(
                p8[:4], self.transport, window, associated_data=ad
            )

        # Shard-set + grouped NTG1 sequenced paths.
        seq_shards = encode_secure_fec_shards_sequenced(
            self.cap, self.transport, 20, 4, 3,
            bits="g3", compress=True, associated_data=ad,
            nonce=bytes([20]) * 12,
        )
        shard_cap, _, shard_seq = decode_secure_fec_shards_sequenced(
            seq_shards, self.transport, ReplayWindow(),
            {i: seq_shards.shards[i] for i in (0, 2, 4, 6)},
            associated_data=ad,
        )
        self.assertEqual(shard_seq, 20)
        np.testing.assert_allclose(shard_cap.psi, expected.psi, atol=1e-12)
        grouped = seq_shards.packetize_grouped(2)
        self.assertEqual(len(grouped), 4)
        g_cap, _, g_seq = decode_secure_ntp_fec_packets_sequenced(
            grouped[1:], self.transport, ReplayWindow(), associated_data=ad
        )
        self.assertEqual(g_seq, 20)
        np.testing.assert_allclose(g_cap.psi, expected.psi, atol=1e-12)
        damaged = bytearray(grouped[0])
        damaged[20] ^= 0x01
        skip_cap, _, skip_seq = decode_secure_ntp_fec_packets_sequenced(
            [bytes(damaged), *grouped[1:]],
            self.transport, ReplayWindow(), ignore_corrupt=True,
            associated_data=ad,
        )
        self.assertEqual(skip_seq, 20)
        np.testing.assert_allclose(skip_cap.psi, expected.psi, atol=1e-12)

    def test_sequenced_fec_auth_failure_does_not_consume_replay_window(self):
        ad = b"peer-A"
        packets = encode_secure_ntp_fec_packets_sequenced(
            self.cap, self.transport, 5, 4, 3,
            bits="g3", compress=True, associated_data=ad,
            nonce=bytes([30]) * 12,
        )
        window = ReplayWindow(window_size=4)
        with self.assertRaisesRegex(ValueError, "authentication failed"):
            decode_secure_ntp_fec_packets_sequenced(
                packets[:4], AEADTransport(b"z" * 32), window,
                associated_data=ad,
            )
        with self.assertRaisesRegex(ValueError, "authentication failed"):
            decode_secure_ntp_fec_packets_sequenced(
                packets[:4], self.transport, window,
                associated_data=b"other",
            )
        # Failed authentication must not mark sequence 5 as seen.
        _, _, seq = decode_secure_ntp_fec_packets_sequenced(
            packets[:4], self.transport, window, associated_data=ad
        )
        self.assertEqual(seq, 5)

        # Tampered sequence field in a valid envelope fails AEAD before replay.
        frame = encode_ntp_bytes(self.cap, bits="g3", compress=True)
        envelope = self.transport.seal_sequenced(
            frame, 7, associated_data=ad, nonce=bytes([31]) * 12
        )
        prefix, seq_text, nonce_hex, ciphertext = envelope.rsplit(".", 3)
        tampered = f"{prefix}.8.{nonce_hex}.{ciphertext}"
        forged = encode_fec_shards(
            tampered.encode("utf-8"), 4, 3
        ).packetize()
        with self.assertRaisesRegex(ValueError, "authentication failed"):
            decode_secure_ntp_fec_packets_sequenced(
                forged, self.transport, ReplayWindow(), associated_data=ad
            )

        # Replay window/type validation.
        with self.assertRaises(ValueError):
            decode_secure_ntp_fec_packets_sequenced(
                packets[:4], self.transport, object(), associated_data=ad
            )
        with self.assertRaises(ValueError):
            decode_secure_ntp_fec_packets_sequenced(
                packets[:4], object(), ReplayWindow(), associated_data=ad
            )

    def test_sequenced_fec_undecodable_payload_does_not_consume_sequence(self):
        ad = b"peer-A"
        bad_envelope = self.transport.seal_sequenced(
            b"not an ntp frame", 5, associated_data=ad, nonce=bytes([41]) * 12
        )
        bad_packets = encode_fec_shards(bad_envelope.encode("utf-8"), 4, 3).packetize()
        window = ReplayWindow(window_size=4)
        with self.assertRaises(ValueError):
            decode_secure_ntp_fec_packets_sequenced(
                bad_packets[:4], self.transport, window, associated_data=ad
            )
        good_packets = encode_secure_ntp_fec_packets_sequenced(
            self.cap, self.transport, 5, 4, 3,
            bits="g3", compress=True, associated_data=ad,
            nonce=bytes([42]) * 12,
        )
        _, _, seq = decode_secure_ntp_fec_packets_sequenced(
            good_packets[:4], self.transport, window, associated_data=ad
        )
        self.assertEqual(seq, 5)

if __name__ == "__main__":
    unittest.main()
