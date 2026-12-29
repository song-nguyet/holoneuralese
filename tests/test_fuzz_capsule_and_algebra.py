"""Deterministic fuzz/property tests for capsule wire formats and unitary algebra."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    bind,
    decode_ntp_bytes,
    decode_ntp_uri,
    encode_ntp_bytes,
    encode_ntp_uri,
    sample_unitary_vector,
    unbind,
)


class TestFuzzCapsuleWire(unittest.TestCase):

    def test_random_roundtrip_uri_and_binary(self):
        rng = np.random.default_rng(123)
        for _ in range(24):
            dim = int(rng.choice([4, 6, 8, 16, 32, 64, 128]))
            cap = HolographicThoughtCapsule(dim=dim)
            cap.psi = rng.normal(size=dim) * float(rng.choice([1e-3, 1.0, 10.0]))
            cap.manifest_roles = ["a", "bb"]
            bits = [None, 4, 8][int(rng.integers(0, 3))]
            compress = bool(rng.integers(0, 2))
            raw = encode_ntp_bytes(cap, bits=bits, compress=compress)
            dec_bin, meta_bin = decode_ntp_bytes(raw)
            dec_uri, meta_uri = decode_ntp_uri(encode_ntp_uri(cap, bits=bits))
            self.assertEqual(dec_bin.dim, dim)
            self.assertEqual(meta_bin, meta_uri)
            self.assertEqual(dec_bin.manifest_roles, ["a", "bb"])
            np.testing.assert_allclose(dec_bin.psi, dec_uri.psi, atol=1e-12)
            # flipping one byte of the wire payload must be rejected
            bad = bytearray(raw)
            bad[int(rng.integers(0, len(bad)))] ^= 0x01
            with self.assertRaises(ValueError):
                decode_ntp_bytes(bytes(bad))


class TestFuzzUnitaryAlgebra(unittest.TestCase):

    def test_bind_unbind_isometry_and_self_inverse(self):
        rng = np.random.default_rng(7)
        for dim in (4, 6, 8, 16, 64, 256, 1024):
            seed_a = int(rng.integers(0, 2**31))
            seed_b = int(rng.integers(0, 2**31))
            u = sample_unitary_vector(dim, seed=seed_a)
            v = sample_unitary_vector(dim, seed=seed_b)
            bound = bind(u, v)
            self.assertAlmostEqual(float(np.linalg.norm(bound)), float(np.linalg.norm(v)), places=10)
            rec = unbind(u, bound)
            self.assertLess(float(np.max(np.abs(rec - v))), 1e-10)
            # binding is associative/commutative under circular convolution
            np.testing.assert_allclose(bind(v, u), bound, atol=1e-10)
            self.assertLess(float(np.max(np.abs(unbind(u, bind(u, bind(u, v))) - bind(u, v)))), 1e-10)

    def test_invalid_inputs_raise(self):
        v = np.ones(8)
        with self.assertRaises(ValueError):
            sample_unitary_vector(7)
        with self.assertRaises(ValueError):
            sample_unitary_vector(2)
        with self.assertRaises(ValueError):
            bind(np.ones(7), np.ones(7))
        with self.assertRaises(ValueError):
            bind(np.ones(8), np.ones(10))
        bad = np.ones(8)
        bad[0] = np.nan
        with self.assertRaises(ValueError):
            bind(bad, np.ones(8))
        with self.assertRaises(ValueError):
            unbind(np.ones(8), np.ones(10))


if __name__ == "__main__":
    unittest.main()
