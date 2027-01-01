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
    decode_ntp_bytes,
    decode_ntp_fec_shards,
    encode_fec_shards,
    encode_ntp_bytes,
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
