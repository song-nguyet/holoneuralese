"""Tests for raw binary NTP1 wire encoding (encode_ntp_bytes / decode_ntp_bytes)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    cosine_similarity,
    decode_diversity_frames,
    decode_ntp_bytes,
    decode_ntp_uri,
    encode_diversity_frames,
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

    def test_diversity_frames_compressed_roundtrip_and_sizes(self):
        cap, _, _, _ = self._cap(d=1024, k=48, m=192)
        frames = encode_diversity_frames(cap, copies=3, bits="g3")
        self.assertEqual(len(frames), 3)
        self.assertEqual(len(set(frames)), 1)
        decoded = decode_diversity_frames(frames)
        self.assertEqual(len(decoded), 3)
        meta = decoded[0][1]
        self.assertEqual(meta["q"], "g3")
        for c, _ in decoded:
            np.testing.assert_allclose(c.psi, decoded[0][0].psi)
            self.assertEqual(c.manifest_roles, cap.manifest_roles)
        f16_compressed = len(encode_ntp_bytes(cap, compress=True))
        g3_compressed = len(frames[0])
        g3_raw = len(encode_ntp_bytes(cap, bits="g3"))
        self.assertLess(g3_compressed, g3_raw)
        self.assertLess(2 * g3_compressed, f16_compressed)
        self.assertLess(3 * g3_compressed, f16_compressed)
        raw_frames = encode_diversity_frames(
            cap, copies=2, bits="g3", compress=False
        )
        self.assertEqual(len(raw_frames[0]), g3_raw)
        raw_decoded = decode_diversity_frames(raw_frames)
        np.testing.assert_allclose(raw_decoded[0][0].psi, decoded[0][0].psi)
        for bad_copies in (0, 65, True, "3", 2.0):
            with self.assertRaises(ValueError):
                encode_diversity_frames(cap, copies=bad_copies)
        with self.assertRaises(ValueError):
            encode_diversity_frames(cap, compress="yes")
        with self.assertRaises(ValueError):
            encode_diversity_frames(cap, bits=5)
        for bad_frames in ([], "abc", [frames[0]] * 65, [b"garbage"]):
            with self.assertRaises(ValueError):
                decode_diversity_frames(bad_frames)
        tampered = bytearray(frames[0])
        tampered[-1] ^= 1
        with self.assertRaises(ValueError):
            decode_diversity_frames([bytes(tampered)])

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
