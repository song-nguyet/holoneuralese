"""Tests for alternating-polarity NTP1 frames and diversity alignment."""
import json
import os
import struct
import sys
import unittest
import zlib

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    combine_diverse_capsules,
    decode_diversity_frames,
    decode_ntp_bytes,
    decode_ntp_uri,
    encode_diversity_frames,
    encode_ntp_bytes,
    encode_ntp_uri,
    normalize_ntp_bytes,
    ntp_bytes_to_uri,
    sample_unitary_codebook,
)


class TestPolarityDiversity(unittest.TestCase):

    def _capsule(self, d=64, seed=23):
        _, cb = sample_unitary_codebook(["a", "b", "c"], d, seed)
        cap = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        cap.write_branch("r1", cb[0])
        cap.write_branch("r2", cb[1])
        return cap

    def test_polarity_roundtrip_all_encodings_and_uri(self):
        cap = self._capsule()
        for bits in (None, 4, 8, "g4", "g3"):
            with self.subTest(bits=bits):
                pos_raw = encode_ntp_bytes(cap, bits=bits)
                pos_dec, pos_meta = decode_ntp_bytes(pos_raw)
                self.assertNotIn("pol", pos_meta)
                neg_raw = encode_ntp_bytes(cap, bits=bits, polarity=-1)
                neg_dec, neg_meta = decode_ntp_bytes(neg_raw)
                self.assertEqual(neg_meta["pol"], -1)
                self.assertEqual(pos_dec.manifest_roles, neg_dec.manifest_roles)
                np.testing.assert_allclose(neg_dec.psi, pos_dec.psi, atol=0.0)

                neg_z = encode_ntp_bytes(
                    cap, bits=bits, compress=True, polarity=-1
                )
                neg_z_dec, neg_z_meta = decode_ntp_bytes(neg_z)
                self.assertEqual(neg_z_meta["pol"], -1)
                np.testing.assert_allclose(neg_z_dec.psi, pos_dec.psi, atol=0.0)
                self.assertEqual(normalize_ntp_bytes(neg_z), neg_raw)

                pos_uri = encode_ntp_uri(cap, bits=bits)
                neg_uri = encode_ntp_uri(cap, bits=bits, polarity=-1)
                pos_u_dec, _ = decode_ntp_uri(pos_uri)
                neg_u_dec, neg_u_meta = decode_ntp_uri(neg_uri)
                self.assertEqual(neg_u_meta["pol"], -1)
                np.testing.assert_allclose(
                    neg_u_dec.psi, pos_u_dec.psi, atol=0.0
                )
                converted, converted_meta = decode_ntp_uri(
                    ntp_bytes_to_uri(neg_raw)
                )
                self.assertEqual(converted_meta["pol"], -1)
                np.testing.assert_allclose(
                    converted.psi, pos_dec.psi, atol=0.0
                )

        f32_pos, _ = decode_ntp_bytes(
            encode_ntp_bytes(cap, quantize_fp16=False)
        )
        f32_neg, f32_meta = decode_ntp_bytes(
            encode_ntp_bytes(cap, quantize_fp16=False, polarity=-1)
        )
        self.assertEqual(f32_meta["pol"], -1)
        np.testing.assert_allclose(f32_neg.psi, f32_pos.psi, atol=0.0)

        for bad in (0, 2, True, "1", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                encode_ntp_bytes(cap, bits="g3", polarity=bad)
            with self.subTest(uri_bad=bad), self.assertRaises(ValueError):
                encode_ntp_uri(cap, bits="g3", polarity=bad)

    def test_invalid_polarity_metadata_rejected(self):
        dim = 8
        payload = bytes(dim * 2)
        for bad_meta in (
            {"d": dim, "s": 1, "q": "f16", "r": [], "pol": 0},
            {"d": dim, "s": 1, "q": "f16", "r": [], "pol": 2},
            {"d": dim, "s": 1, "q": "f16", "r": [], "pol": True},
            {"d": dim, "s": 1, "q": "f16", "r": [], "pol": "-1"},
        ):
            meta_bytes = json.dumps(
                bad_meta, separators=(",", ":")
            ).encode("utf-8")
            body = (
                b"NTP1"
                + struct.pack("<H", len(meta_bytes))
                + meta_bytes
                + payload
            )
            frame = body + struct.pack("<I", zlib.crc32(body))
            with self.subTest(bad_meta=bad_meta), self.assertRaises(ValueError):
                decode_ntp_bytes(frame)

    def test_alternate_polarity_diversity_frames_align_and_combine(self):
        cap = self._capsule()
        positive, _ = decode_ntp_bytes(
            encode_ntp_bytes(cap, bits="g3", compress=True)
        )
        frames = encode_diversity_frames(
            cap, copies=4, bits="g3", compress=True,
            alternate_polarity=True,
        )
        self.assertEqual(len(frames), 4)
        self.assertEqual(frames[0], frames[2])
        self.assertEqual(frames[1], frames[3])
        self.assertNotEqual(frames[0], frames[1])
        decoded = decode_diversity_frames(frames)
        self.assertEqual(len(decoded), 4)
        for idx, (copy, meta) in enumerate(decoded):
            if idx % 2:
                self.assertEqual(meta["pol"], -1)
            else:
                self.assertNotIn("pol", meta)
            np.testing.assert_allclose(copy.psi, positive.psi, atol=0.0)

        # Plain repeated frames stay byte-identical and polarity-free.
        plain = encode_diversity_frames(
            cap, copies=3, bits="g3", compress=True
        )
        self.assertEqual(len(set(plain)), 1)
        self.assertNotIn("pol", decode_diversity_frames(plain)[0][1])
        with self.assertRaises(ValueError):
            encode_diversity_frames(cap, copies=2, alternate_polarity=1)
        with self.assertRaises(ValueError):
            encode_diversity_frames(cap, copies=0, alternate_polarity=True)

        # Two aligned copies with opposite common-mode noise average to clean.
        rng = np.random.default_rng(5)
        noise = rng.normal(0.0, 0.5, positive.dim)
        c1 = HolographicThoughtCapsule(
            dim=positive.dim, namespace_seed=positive.namespace_seed
        )
        c1.psi = positive.psi + noise
        c1.manifest_roles = list(positive.manifest_roles)
        c2 = HolographicThoughtCapsule(
            dim=positive.dim, namespace_seed=positive.namespace_seed
        )
        c2.psi = positive.psi - noise
        c2.manifest_roles = list(positive.manifest_roles)
        combined = combine_diverse_capsules([c1, c2], method="mean")
        np.testing.assert_allclose(combined.psi, positive.psi, atol=1e-12)
        self.assertEqual(combined.manifest_roles, positive.manifest_roles)


if __name__ == "__main__":
    unittest.main()
