"""Tests for AEAD-authenticated Reed-Solomon FEC transport composition."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    AEADTransport,
    HolographicThoughtCapsule,
    decode_ntp_bytes,
    decode_secure_fec_shards,
    decode_secure_ntp_fec_packets,
    encode_fec_shards,
    encode_ntp_bytes,
    encode_secure_fec_shards,
    encode_secure_ntp_fec_packets,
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
            nonce=bytes([7]) * 12,
        )
        self.assertEqual(len(wrapped), 7)
        decoded_w, _ = decode_secure_ntp_fec_packets(
            wrapped[:4], self.transport, associated_data=ad
        )
        np.testing.assert_allclose(decoded_w.psi, expected.psi, atol=1e-12)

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


if __name__ == "__main__":
    unittest.main()
