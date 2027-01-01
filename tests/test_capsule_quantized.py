"""Tests for compact symmetric int4/int8 NTP1 capsule encodings."""
import base64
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
    cosine_similarity,
    decode_ntp_bytes,
    decode_ntp_uri,
    encode_ntp_bytes,
    encode_ntp_uri,
    sample_unitary_codebook,
)


class TestQuantizedCapsule(unittest.TestCase):

    def _cap(self, d=1024, k=24, m=256, seed=5):
        rng = np.random.default_rng(seed)
        names = [f"c{i}" for i in range(m)]
        _, cb = sample_unitary_codebook(names, d)
        cap = HolographicThoughtCapsule(dim=d)
        roles = [f"r{i}" for i in range(k)]
        for i in range(k):
            cap.write_branch(roles[i], cb[i * 3], 1.0)
        return cap, names, cb, roles

    def test_i4_and_i8_roundtrip_and_size(self):
        cap, _, _, _ = self._cap()
        uri_f16 = encode_ntp_uri(cap, quantize_fp16=True)
        uri_i8 = encode_ntp_uri(cap, bits=8)
        uri_i4 = encode_ntp_uri(cap, bits=4)
        self.assertLess(len(uri_i4), len(uri_i8))
        self.assertLess(len(uri_i8), len(uri_f16))
        for bits, uri in ((4, uri_i4), (8, uri_i8)):
            cap2, meta = decode_ntp_uri(uri)
            self.assertEqual(meta["q"], f"i{bits}")
            self.assertIn("sc", meta)
            self.assertEqual(cap2.dim, cap.dim)
            self.assertEqual(cap2.manifest_roles, cap.manifest_roles)
            self.assertGreater(cosine_similarity(cap.psi, cap2.psi), 0.98)
        # coordinate error bounded by half a quantisation step
        cap4, meta4 = decode_ntp_uri(uri_i4)
        err = np.max(np.abs(cap.psi - cap4.psi))
        self.assertLessEqual(err, meta4["sc"] * 0.5 + 1e-12)

    def test_i4_retrieval_preserved(self):
        cap, names, cb, roles = self._cap(k=16)
        cap4, _ = decode_ntp_uri(encode_ntp_uri(cap, bits=4))
        top1 = sum(
            cap4.decode_against_codebook(roles[i], names, cb)[0][0] == names[i * 3]
            for i in range(16)
        )
        self.assertEqual(top1, 16)

    def test_signed_values_and_zero_vector(self):
        d = 64
        vec = np.linspace(-3.0, 2.0, d)
        cap = HolographicThoughtCapsule(dim=d)
        cap.psi = vec
        for bits in (4, 8):
            cap2, meta = decode_ntp_uri(encode_ntp_uri(cap, bits=bits))
            self.assertGreater(cosine_similarity(vec, cap2.psi), 0.97)
            # an all-zero capsule round-trips to exact zeros
            zero = HolographicThoughtCapsule(dim=d)
            zero.psi = np.zeros(d)
            z2, zmeta = decode_ntp_uri(encode_ntp_uri(zero, bits=bits))
            self.assertEqual(float(np.max(np.abs(z2.psi))), 0.0)
            self.assertEqual(zmeta["sc"], 0.0)

    def test_mcp_compose_with_bits_and_decode_all(self):
        from holoneuralese.mcp_server import handle_jsonrpc_request

        def call(name, args, req_id=1):
            return handle_jsonrpc_request({
                "jsonrpc": "2.0", "id": req_id, "method": "tools/call",
                "params": {"name": name, "arguments": args},
            })

        resp = call("holo_compose_capsule", {
            "branches": [{"role": "goal", "concept": "ship_ft"}, {"role": "risk", "concept": "timeout_bug"}],
            "bits": 4, "dim": 256,
        })
        self.assertFalse(resp["result"]["isError"])
        payload = json.loads(resp["result"]["content"][0]["text"])
        self.assertEqual(payload["quantization"], "i4")
        self.assertEqual(payload["byte_length"], len(payload["ntp_uri"]))
        dec = call("holo_decode_all", {
            "ntp_uri": payload["ntp_uri"],
            "candidate_concepts": ["ship_ft", "timeout_bug", "other"],
        })
        out = json.loads(dec["result"]["content"][0]["text"])["decoded"]
        self.assertEqual(out["goal"]["concept"], "ship_ft")
        self.assertEqual(out["risk"]["concept"], "timeout_bug")
        self.assertTrue(out["goal"]["accepted"])
        # invalid bits rejected by validation
        bad = call("holo_compose_capsule", {
            "branches": [{"role": "a", "concept": "b"}], "bits": 5,
        })
        self.assertIn("error", bad)
        # g4 Lloyd-Max precision is exposed and decodes correctly
        g4 = call("holo_compose_capsule", {
            "branches": [{"role": "goal", "concept": "ship_ft"},
                         {"role": "risk", "concept": "timeout_bug"}],
            "bits": "g4", "dim": 256,
        }, 2)
        self.assertFalse(g4["result"]["isError"])
        g4p = json.loads(g4["result"]["content"][0]["text"])
        self.assertEqual(g4p["quantization"], "g4")
        dec2 = call("holo_decode_all", {
            "ntp_uri": g4p["ntp_uri"],
            "candidate_concepts": ["ship_ft", "timeout_bug", "other"],
        }, 3)
        out2 = json.loads(dec2["result"]["content"][0]["text"])["decoded"]
        self.assertEqual(out2["goal"]["concept"], "ship_ft")
        self.assertEqual(out2["risk"]["concept"], "timeout_bug")

    def test_g4_lloyd_max_is_more_accurate_than_i4(self):
        cap, _, _, _ = self._cap(d=1024, k=24, m=256)
        _, meta_i4 = decode_ntp_bytes(encode_ntp_bytes(cap, bits=4))
        dec_g4, meta_g4 = decode_ntp_bytes(encode_ntp_bytes(cap, bits="g4"))
        dec_i4, _ = decode_ntp_bytes(encode_ntp_bytes(cap, bits=4))
        self.assertEqual(meta_g4["q"], "g4")
        self.assertAlmostEqual(meta_g4["sc"], float(np.std(cap.psi)), places=10)
        cos_g4 = cosine_similarity(cap.psi, dec_g4.psi)
        cos_i4 = cosine_similarity(cap.psi, dec_i4.psi)
        mse_g4 = float(np.mean((cap.psi - dec_g4.psi) ** 2))
        mse_i4 = float(np.mean((cap.psi - dec_i4.psi) ** 2))
        self.assertGreater(cos_g4, cos_i4 + 0.002)
        self.assertLess(mse_g4, mse_i4 * 0.7)
        # same payload class: URI form roundtrips and matches binary decode
        dec_uri, meta_uri = decode_ntp_uri(encode_ntp_uri(cap, bits="g4"))
        self.assertEqual(meta_uri["q"], "g4")
        np.testing.assert_allclose(dec_uri.psi, dec_g4.psi)
        # an all-zero capsule scales to zero
        zero = HolographicThoughtCapsule(dim=64)
        zero.psi = np.zeros(64)
        z, zmeta = decode_ntp_bytes(encode_ntp_bytes(zero, bits="g4"))
        self.assertEqual(zmeta["sc"], 0.0)
        self.assertEqual(float(np.max(np.abs(z.psi))), 0.0)
        for bad in ("g5", "i4", "g8"):
            with self.assertRaises(ValueError):
                encode_ntp_uri(cap, bits=bad)

    def test_g3_lloyd_max_roundtrip_size_and_padding(self):
        cap, _, _, _ = self._cap(d=1024, k=24, m=256)
        raw_g3 = encode_ntp_bytes(cap, bits="g3")
        dec_g3, meta_g3 = decode_ntp_bytes(raw_g3)
        self.assertEqual(meta_g3["q"], "g3")
        self.assertAlmostEqual(meta_g3["sc"], float(np.std(cap.psi)), places=10)
        self.assertEqual(dec_g3.dim, cap.dim)
        self.assertEqual(dec_g3.manifest_roles, cap.manifest_roles)
        cos_g3 = cosine_similarity(cap.psi, dec_g3.psi)
        mse_g3 = float(np.mean((cap.psi - dec_g3.psi) ** 2))
        self.assertGreater(cos_g3, 0.95)
        # 3 bits/coord vs 4 bits/coord for the same metadata => 128 bytes less.
        raw_g4 = encode_ntp_bytes(cap, bits="g4")
        self.assertEqual(len(raw_g4) - len(raw_g3), 1024 // 8)
        self.assertLess(len(raw_g3), len(encode_ntp_bytes(cap, bits=4)))
        self.assertLess(len(encode_ntp_bytes(cap, bits=4)),
                        len(encode_ntp_bytes(cap)))
        raw_uri, meta_uri = decode_ntp_uri(encode_ntp_uri(cap, bits="g3"))
        self.assertEqual(meta_uri["q"], "g3")
        np.testing.assert_allclose(raw_uri.psi, dec_g3.psi)
        # Padding for non-multiple-of-8 dimensions round-trips finitely.
        for d in (4, 6, 10, 14):
            rng = np.random.default_rng(d)
            odd = HolographicThoughtCapsule(dim=d)
            odd.psi = rng.normal(size=d)
            dec, meta = decode_ntp_bytes(encode_ntp_bytes(odd, bits="g3"))
            self.assertEqual(meta["q"], "g3")
            self.assertEqual(dec.psi.shape, (d,))
            self.assertTrue(np.all(np.isfinite(dec.psi)))
        zero = HolographicThoughtCapsule(dim=64)
        zero.psi = np.zeros(64)
        z, zmeta = decode_ntp_bytes(encode_ntp_bytes(zero, bits="g3"))
        self.assertEqual(zmeta["sc"], 0.0)
        self.assertEqual(float(np.max(np.abs(z.psi))), 0.0)
        self.assertGreater(mse_g3, 0.0)
        for bad in ("g5", "i4", "g8", 3):
            with self.assertRaises(ValueError):
                encode_ntp_uri(cap, bits=bad)

    def test_g3_mcp_and_cli_roundtrip(self):
        import json
        from holoneuralese.mcp_server import handle_jsonrpc_request

        def call(name, args, req_id=1):
            return handle_jsonrpc_request({
                "jsonrpc": "2.0", "id": req_id, "method": "tools/call",
                "params": {"name": name, "arguments": args},
            })

        comp = call("holo_compose_capsule", {
            "branches": [{"role": "goal", "concept": "ship_ft"},
                         {"role": "risk", "concept": "timeout_bug"}],
            "bits": "g3", "dim": 256,
        })
        self.assertFalse(comp["result"]["isError"])
        payload = json.loads(comp["result"]["content"][0]["text"])
        self.assertEqual(payload["quantization"], "g3")
        dec = call("holo_decode_all", {
            "ntp_uri": payload["ntp_uri"],
            "candidate_concepts": ["ship_ft", "timeout_bug", "other"],
        }, 2)
        out = json.loads(dec["result"]["content"][0]["text"])["decoded"]
        self.assertEqual(out["goal"]["concept"], "ship_ft")
        self.assertEqual(out["risk"]["concept"], "timeout_bug")
        from holoneuralese import cli

        composed = cli.compose_command(
            [("goal", "ship_ft"), ("risk", "timeout_bug")],
            dim=256, bits="g3",
        )
        self.assertEqual(composed["quantization"], "g3")
        self.assertLess(composed["binary_bytes"], len(composed["uri"]))

    def test_bad_precision_is_rejected(self):
        cap = HolographicThoughtCapsule(dim=64)
        cap.write_branch("r", np.ones(64))
        for bad in (3, 5, 6, 16, "4", True, 4.0):
            with self.assertRaises(ValueError):
                encode_ntp_uri(cap, bits=bad)

    def _raw_uri(self, meta: dict, payload: bytes) -> str:
        meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        body = b"NTP1" + struct.pack("<H", len(meta_bytes)) + meta_bytes + payload
        framed = body + struct.pack("<I", zlib.crc32(body))
        b64 = base64.urlsafe_b64encode(zlib.compress(framed)).decode("ascii").rstrip("=")
        return "ntp1://" + b64

    def test_duplicate_and_nonstandard_metadata_json_rejected(self):
        def raw_from_json(meta_text, payload):
            meta_bytes = meta_text.encode("utf-8")
            body = (
                b"NTP1"
                + struct.pack("<H", len(meta_bytes))
                + meta_bytes
                + payload
            )
            framed = body + struct.pack("<I", zlib.crc32(body))
            b64 = base64.urlsafe_b64encode(
                zlib.compress(framed)
            ).decode("ascii").rstrip("=")
            return "ntp1://" + b64

        payload = bytes(16)
        good = '{"d":8,"s":1,"r":[],"q":"f16"}'
        decoded, meta = decode_ntp_uri(raw_from_json(good, payload))
        self.assertEqual(decoded.dim, 8)
        self.assertEqual(meta["q"], "f16")
        for bad_text in (
            '{"d":8,"d":16,"s":1,"r":[],"q":"f16"}',
            '{"d":8,"s":1,"r":[],"q":"f16","pol":NaN}',
            '{"d":8,"s":1,"r":[],"q":"f16","pol":Infinity}',
            '{"d":8,"s":1,"r":[],"q":"f16","pol":-Infinity}',
            '{"d":8,"s":1,"r":[],"q":"g3","sc":NaN}',
            '{"d":8,"s":1,"r":[],"q":"f16","hidden":{"a":1,"a":2}}',
        ):
            with self.subTest(bad_text=bad_text), self.assertRaises(ValueError):
                decode_ntp_uri(raw_from_json(bad_text, payload))

    def test_unknown_metadata_keys_and_float_scale_rejected(self):
        cap = HolographicThoughtCapsule(dim=32)
        cap.write_branch("r", np.ones(32) / np.sqrt(32))
        for bits in (None, 4, 8, "g4", "g3"):
            decoded, _ = decode_ntp_uri(encode_ntp_uri(cap, bits=bits))
            self.assertEqual(decoded.dim, 32)

        base = {"d": 8, "s": 1, "r": [], "q": "f16"}
        decode_ntp_uri(self._raw_uri(base, bytes(16)))
        pol_dec, pol_meta = decode_ntp_uri(
            self._raw_uri(dict(base, pol=-1), bytes(16))
        )
        self.assertEqual(pol_meta["pol"], -1)
        self.assertEqual(pol_dec.dim, 8)
        for bad_meta in (
            dict(base, covert="payload"),
            dict(base, x=1),
            dict(base, extra={"hidden": "data"}),
            dict(base, sc=1.0),
            dict(base, pol=-1, hidden=0),
            dict(base, q="i4", sc=1.0, hidden=0),
            dict(base, q="i4", sc=1.0, pol=0),
        ):
            q = bad_meta.get("q")
            payload = (
                bytes(3) if q == "g3"
                else bytes(4) if q in ("i4", "g4")
                else bytes(8) if q == "i8"
                else bytes(16)
            )
            with self.subTest(bad_meta=bad_meta), self.assertRaises(ValueError):
                decode_ntp_uri(self._raw_uri(bad_meta, payload))

    def test_malformed_quantized_frames_are_rejected(self):
        base = {"d": 8, "s": 1, "r": []}
        good_meta = dict(base, q="i4", sc=1.0)
        # correct length OK
        decode_ntp_uri(self._raw_uri(good_meta, bytes(4)))
        # missing scale, negative/non-finite/bool scale
        for bad_meta in (
            dict(base, q="i4"),
            dict(base, q="i4", sc=-1.0),
            dict(base, q="i4", sc=True),
            dict(base, q="i8", sc=float("nan")),
            dict(base, q="i4", sc="1.0"),
            dict(base, q="i4", sc=10**400),
        ):
            with self.assertRaises(ValueError):
                decode_ntp_uri(self._raw_uri(bad_meta, bytes(4)))
        # wrong payload length for i4, i8, and g3
        with self.assertRaises(ValueError):
            decode_ntp_uri(self._raw_uri(good_meta, bytes(3)))
        with self.assertRaises(ValueError):
            decode_ntp_uri(self._raw_uri(dict(base, q="i8", sc=1.0), bytes(4)))
        g3_meta = dict(base, q="g3", sc=1.0)
        decode_ntp_uri(self._raw_uri(g3_meta, bytes(3)))  # dim 8 => 24 bits
        for bad_len in (2, 4):
            with self.assertRaises(ValueError):
                decode_ntp_uri(self._raw_uri(g3_meta, bytes(bad_len)))
        # unknown q
        with self.assertRaises(ValueError):
            decode_ntp_uri(self._raw_uri(dict(base, q="i3"), bytes(4)))


if __name__ == "__main__":
    unittest.main()
