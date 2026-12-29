"""Tests for raw binary NTP1 wire encoding (encode_ntp_bytes / decode_ntp_bytes)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    cosine_similarity,
    decode_ntp_bytes,
    decode_ntp_uri,
    encode_ntp_bytes,
    encode_ntp_uri,
    sample_unitary_codebook,
)


class TestBinaryCapsule(unittest.TestCase):

    def _cap(self, d=512, k=8, m=64, seed=3):
        rng = np.random.default_rng(seed)
        names = [f"c{i}" for i in range(m)]
        _, cb = sample_unitary_codebook(names, d)
        cap = HolographicThoughtCapsule(dim=d)
        roles = [f"r{i}" for i in range(k)]
        for i in range(k):
            cap.write_branch(roles[i], cb[i * 3], 1.0)
        return cap, names, cb, roles

    def test_binary_roundtrip_matches_uri_frame(self):
        cap, _, _, _ = self._cap()
        for bits in (None, 4, 8):
            uri = encode_ntp_uri(cap, bits=bits)
            cap_uri, meta_uri = decode_ntp_uri(uri)
            for compress in (False, True):
                raw = encode_ntp_bytes(cap, bits=bits, compress=compress)
                self.assertIsInstance(raw, bytes)
                cap_bin, meta_bin = decode_ntp_bytes(raw)
                self.assertEqual(meta_bin, meta_uri)
                self.assertEqual(cap_bin.manifest_roles, cap_uri.manifest_roles)
                np.testing.assert_allclose(cap_bin.psi, cap_uri.psi)
                self.assertGreater(cosine_similarity(cap.psi, cap_bin.psi), 0.98)
        # f32 path too
        cap32, _ = decode_ntp_bytes(encode_ntp_bytes(cap, quantize_fp16=False))
        cap32_uri, _ = decode_ntp_uri(encode_ntp_uri(cap, quantize_fp16=False))
        np.testing.assert_allclose(cap32.psi, cap32_uri.psi)

    def test_binary_is_smaller_than_uri_and_i4_smallest(self):
        cap, _, _, _ = self._cap(d=1024, k=24, m=256)
        b_f16 = len(encode_ntp_bytes(cap))
        b_f16_z = len(encode_ntp_bytes(cap, compress=True))
        b_i8 = len(encode_ntp_bytes(cap, bits=8))
        b_i4 = len(encode_ntp_bytes(cap, bits=4))
        uri_i4 = len(encode_ntp_uri(cap, bits=4))
        self.assertLess(b_i4, b_i8)
        self.assertLess(b_i8, b_f16)
        self.assertLessEqual(b_f16_z, b_f16)
        self.assertLess(b_i4, uri_i4)

    def test_tampered_binary_rejected(self):
        cap, _, _, _ = self._cap()
        raw = encode_ntp_bytes(cap, bits=4)
        # flip CRC byte
        bad = bytearray(raw)
        bad[-1] ^= 0x01
        with self.assertRaises(ValueError):
            decode_ntp_bytes(bytes(bad))
        # flip payload byte
        bad = bytearray(raw)
        bad[len(raw) // 2] ^= 0x01
        with self.assertRaises(ValueError):
            decode_ntp_bytes(bytes(bad))
        # corrupt magic
        bad = bytearray(raw)
        bad[0] ^= 0x01
        with self.assertRaises(ValueError):
            decode_ntp_bytes(bytes(bad))
        # truncated raw frame
        with self.assertRaises(ValueError):
            decode_ntp_bytes(raw[:12])
        # compressed tamper
        comp = encode_ntp_bytes(cap, compress=True)
        badc = bytearray(comp)
        badc[-1] ^= 0x01
        with self.assertRaises(ValueError):
            decode_ntp_bytes(bytes(badc))

    def test_bad_inputs_are_rejected(self):
        cap, _, _, _ = self._cap()
        for bad in ("not bytes", 123, None, [], b"", b"garbage"):
            with self.assertRaises(ValueError):
                decode_ntp_bytes(bad)
        with self.assertRaises(ValueError):
            encode_ntp_bytes(cap, compress="yes")
        # bytes-like inputs accepted
        raw = encode_ntp_bytes(cap)
        c1, _ = decode_ntp_bytes(bytearray(raw))
        c2, _ = decode_ntp_bytes(memoryview(raw))
        self.assertEqual(c1.dim, cap.dim)
        self.assertEqual(c2.dim, cap.dim)


if __name__ == "__main__":
    unittest.main()
