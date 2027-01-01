"""Tests for Reed-Solomon erasure-coded NTP1 shards."""
import itertools
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    FecShardSet,
    HolographicThoughtCapsule,
    decode_fec_packets,
    decode_ntp_bytes,
    decode_ntp_fec_packets,
    decode_ntp_fec_shards,
    encode_fec_shards,
    encode_ntp_bytes,
    encode_ntp_fec_packets,
    encode_ntp_fec_shards,
    sample_unitary_codebook,
)


class TestReedSolomonFec(unittest.TestCase):

    def test_roundtrip_with_any_k_shards_and_all_erasure_patterns(self):
        data = bytes((i * 37 + 11) % 256 for i in range(137))
        shards = encode_fec_shards(data, data_shards=4, parity_shards=3)
        self.assertIsInstance(shards, FecShardSet)
        self.assertEqual(shards.total_shards, 7)
        self.assertEqual(shards.erasure_tolerance, 3)
        self.assertEqual(shards.original_length, len(data))
        self.assertEqual(shards.shard_size, 35)
        self.assertEqual(
            shards.decode(list(shards.shards)), data
        )
        for erased in itertools.combinations(range(7), 3):
            available = [
                None if i in erased else shard
                for i, shard in enumerate(shards.shards)
            ]
            self.assertEqual(shards.decode(available), data)
        mapping = {i: shards.shards[i] for i in (0, 2, 4, 6)}
        self.assertEqual(shards.decode(mapping), data)
        # Empty payload round-trips too.
        empty = encode_fec_shards(b"", data_shards=2, parity_shards=1)
        self.assertEqual(empty.decode(empty.shards), b"")

    def test_ntp_fec_shards_roundtrip_and_crc_tamper(self):
        d, seed = 256, 7
        names = ["alpha", "beta", "gamma"]
        _, cb = sample_unitary_codebook(names, d, seed)
        cap = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        cap.write_branch("a", cb[0])
        cap.write_branch("b", cb[1])
        shards = encode_ntp_fec_shards(
            cap, data_shards=6, parity_shards=4, bits="g3", compress=True
        )
        self.assertEqual(shards.total_shards, 10)
        available = list(shards.shards)
        for idx in (0, 3, 5, 8):
            available[idx] = None
        decoded, meta = decode_ntp_fec_shards(shards, available)
        self.assertEqual(meta["q"], "g3")
        self.assertEqual(decoded.manifest_roles, cap.manifest_roles)
        expected, expected_meta = decode_ntp_bytes(
            encode_ntp_bytes(cap, bits="g3", compress=True)
        )
        self.assertEqual(meta, expected_meta)
        np.testing.assert_allclose(decoded.psi, expected.psi, atol=1e-12)

        # A wrong shard treated as data fails the NTP1 CRC check.
        corrupted = list(shards.shards)
        bad = bytearray(corrupted[0])
        bad[0] ^= 1
        corrupted[0] = bytes(bad)
        with self.assertRaises(ValueError):
            decode_ntp_fec_shards(shards, corrupted)
        # Too few shards is rejected by the FEC layer.
        with self.assertRaises(ValueError):
            decode_ntp_fec_shards(shards, [None] * 5 + list(shards.shards[5:]))

    def test_self_describing_fec_packets_and_ntp_roundtrip(self):
        data = bytes((i * 53 + 7) % 256 for i in range(150))
        shards = encode_fec_shards(data, 4, 3, shard_size=40)
        packets = shards.packetize()
        self.assertEqual(len(packets), 7)
        self.assertTrue(all(len(p) == 40 + 19 for p in packets))
        self.assertEqual(decode_fec_packets(packets), data)
        surviving = [packets[i] for i in (0, 2, 4, 6)]
        self.assertEqual(decode_fec_packets(surviving), data)

        bad_crc = bytearray(packets[0])
        bad_crc[-1] ^= 1
        with self.assertRaises(ValueError):
            decode_fec_packets([bytes(bad_crc), *packets[1:4]])
        with self.assertRaises(ValueError):
            decode_fec_packets([packets[0][:-1], *packets[1:4]])
        with self.assertRaises(ValueError):
            decode_fec_packets([*surviving, packets[0]])
        other = encode_fec_shards(
            b"x" * 150, 5, 2, shard_size=40
        ).packetize()
        with self.assertRaises(ValueError):
            decode_fec_packets([packets[0], other[1]])
        for bad in ([], [b"short"], "not-list", [123]):
            with self.assertRaises(ValueError):
                decode_fec_packets(bad)

        d, seed = 128, 3
        _, cb = sample_unitary_codebook(["a", "b", "c"], d, seed)
        cap = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        cap.write_branch("r0", cb[0])
        cap.write_branch("r1", cb[1])
        ntp_packets = encode_ntp_fec_packets(
            cap, 5, 3, bits="g3", compress=True
        )
        self.assertEqual(len(ntp_packets), 8)
        keep = [p for i, p in enumerate(ntp_packets) if i not in (1, 4, 6)]
        decoded, meta = decode_ntp_fec_packets(keep)
        expected, expected_meta = decode_ntp_bytes(
            encode_ntp_bytes(cap, bits="g3", compress=True)
        )
        self.assertEqual(meta, expected_meta)
        np.testing.assert_allclose(decoded.psi, expected.psi, atol=1e-12)

    def test_packetized_fec_frames_crc_and_ntp_roundtrip(self):
        data = bytes(range(97))
        shards = encode_fec_shards(data, data_shards=4, parity_shards=3)
        packets = shards.packetize()
        self.assertEqual(len(packets), 7)
        self.assertTrue(all(len(p) == shards.shard_size + 19 for p in packets))
        self.assertEqual(decode_fec_packets(packets), data)
        self.assertEqual(decode_fec_packets(packets[:4]), data)

        # Dropping up to m packets still reconstructs; dropping more fails.
        with self.assertRaises(ValueError):
            decode_fec_packets(packets[:3])
        # Per-packet CRC and duplicate/metadata/malformed checks.
        bad = bytearray(packets[0])
        bad[20] ^= 1
        for invalid in (
            [],
            "not a list",
            [packets[0], b"short"],
            [bytes(bad)] + packets[1:],
            [packets[0], packets[0]] + packets[2:],
            packets + [packets[0]],
        ):
            with self.assertRaises(ValueError):
                decode_fec_packets(invalid)
        other = encode_fec_shards(data, data_shards=5, parity_shards=2).packetize()
        with self.assertRaises(ValueError):
            decode_fec_packets([packets[0], other[1]])
        # Same k/m/length/shard_size but a different message is rejected by
        # the per-message data CRC carried in every packet.
        same_shape = encode_fec_shards(
            bytes(reversed(data)), data_shards=4, parity_shards=3
        ).packetize()
        with self.assertRaises(ValueError):
            decode_fec_packets([packets[0], *same_shape[1:4]])
        # A shard modified with a recomputed packet CRC still fails the
        # reconstructed-data CRC check.
        import struct
        import zlib
        body = bytearray(packets[0][:-4])
        body[15] ^= 1
        bad_data = bytes(body) + struct.pack("<I", zlib.crc32(body))
        with self.assertRaises(ValueError):
            decode_fec_packets([bad_data, *packets[1:]])

        d, seed = 128, 9
        _, cb = sample_unitary_codebook(["x", "y"], d, seed)
        cap = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        cap.write_branch("a", cb[0])
        cap.write_branch("b", cb[1])
        ntp_packets = encode_ntp_fec_packets(
            cap, data_shards=6, parity_shards=4,
            bits="g3", compress=True,
        )
        decoded, meta = decode_ntp_fec_packets(ntp_packets[2:8])
        expected, expected_meta = decode_ntp_bytes(
            encode_ntp_bytes(cap, bits="g3", compress=True)
        )
        self.assertEqual(meta, expected_meta)
        np.testing.assert_allclose(decoded.psi, expected.psi, atol=1e-12)

    def test_ignore_corrupt_packets_skip_detected_corruption(self):
        data = bytes((i * 29 + 3) % 256 for i in range(150))
        shards = encode_fec_shards(data, data_shards=4, parity_shards=3, shard_size=40)
        packets = shards.packetize()
        # Three damaged packets: payload bit flip (packet CRC fail), truncated
        # packet, and bad magic with a recomputed CRC.
        import struct
        import zlib
        flipped = bytearray(packets[0])
        flipped[20] ^= 1
        truncated = packets[1][:-3]
        bad_magic_body = bytearray(packets[2][:-4])
        bad_magic_body[:4] = b"BAD!"
        bad_magic = bytes(bad_magic_body) + struct.pack("<I", zlib.crc32(bad_magic_body))
        surviving = packets[3:] + [bytes(flipped), truncated, bad_magic]
        self.assertEqual(len(surviving), 7)
        # Default strict mode rejects; ignore_corrupt skips the 3 damaged
        # packets and reconstructs from the 4 intact ones.
        with self.assertRaises(ValueError):
            decode_fec_packets(surviving)
        self.assertEqual(
            decode_fec_packets(surviving, ignore_corrupt=True), data
        )
        # Fewer than k intact packets after skipping still fails.
        with self.assertRaises(ValueError):
            decode_fec_packets(surviving[1:], ignore_corrupt=True)
        # All packets corrupt / non-bool flag rejected.
        with self.assertRaises(ValueError):
            decode_fec_packets([truncated, truncated], ignore_corrupt=True)
        with self.assertRaises(ValueError):
            decode_fec_packets(packets, ignore_corrupt=1)
        # Duplicate index and mixed-message metadata still raise even when
        # ignore_corrupt=True (they parse as valid packets).
        with self.assertRaises(ValueError):
            decode_fec_packets([packets[0], packets[0], *packets[1:3]], ignore_corrupt=True)
        other = encode_fec_shards(b"z" * 150, 5, 2, shard_size=40).packetize()
        with self.assertRaises(ValueError):
            decode_fec_packets([packets[0], other[1]], ignore_corrupt=True)

        # NTP wrapper forwards ignore_corrupt and recovers with corrupted
        # packets mixed into the received set.
        d, seed = 128, 11
        _, cb = sample_unitary_codebook(["u", "v"], d, seed)
        cap = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        cap.write_branch("a", cb[0])
        cap.write_branch("b", cb[1])
        ntp_packets = encode_ntp_fec_packets(
            cap, data_shards=4, parity_shards=3, bits="g3", compress=True
        )
        corrupted = bytearray(ntp_packets[0])
        corrupted[len(corrupted) // 2] ^= 0xFF
        received = list(ntp_packets[1:]) + [bytes(corrupted)]
        with self.assertRaises(ValueError):
            decode_ntp_fec_packets(received)
        decoded, meta = decode_ntp_fec_packets(received, ignore_corrupt=True)
        expected, expected_meta = decode_ntp_bytes(
            encode_ntp_bytes(cap, bits="g3", compress=True)
        )
        self.assertEqual(meta, expected_meta)
        np.testing.assert_allclose(decoded.psi, expected.psi, atol=1e-12)

    def test_validation(self):
        shards = encode_fec_shards(b"payload data", data_shards=3, parity_shards=2)
        for bad in ("not-bytes", None, 123):
            with self.assertRaises(ValueError):
                encode_fec_shards(bad)
        for kwargs in (
            {"data_shards": 0},
            {"data_shards": True},
            {"data_shards": 3.0},
            {"parity_shards": 0},
            {"parity_shards": 300},
            {"data_shards": 200, "parity_shards": 100},
            {"shard_size": 0},
            {"shard_size": True},
            {"shard_size": 1},  # too small for 3 data shards
            {"shard_size": 1_000_001},
        ):
            with self.assertRaises(ValueError):
                encode_fec_shards(b"x" * 10, **kwargs)
        with self.assertRaises(ValueError):
            shards.decode(None)
        with self.assertRaises(ValueError):
            shards.decode(shards.shards[:-1])
        with self.assertRaises(ValueError):
            shards.decode(shards.shards[:2])
        with self.assertRaises(ValueError):
            shards.decode([b"x"] + list(shards.shards[1:]))
        with self.assertRaises(ValueError):
            shards.decode({9: shards.shards[0], 1: shards.shards[1], 2: shards.shards[2]})
        with self.assertRaises(ValueError):
            decode_ntp_fec_shards(object(), shards.shards)


if __name__ == "__main__":
    unittest.main()
