"""Tests for alternating-polarity NTP1 frames and diversity alignment."""
import io
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
import zlib
from contextlib import redirect_stdout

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
        _, cb = sample_unitary_codebook(
            ["concept::alpha", "concept::beta", "concept::gamma"], d, seed
        )
        cap = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        cap.write_branch("goal", cb[0])
        cap.write_branch("risk", cb[1])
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

    def test_cli_and_mcp_diversity_frames_roundtrip(self):
        from holoneuralese.cli import (
            diversity_frames_command,
            main as cli_main,
        )
        from holoneuralese.mcp_server import handle_jsonrpc_request

        cap = self._capsule()
        source_uri = encode_ntp_uri(cap, bits="g3")
        tmp = tempfile.mkdtemp(
            prefix="divers_cli_",
            dir=os.environ.get("TMPDIR", tempfile.gettempdir()),
        )
        try:
            out_dir = os.path.join(tmp, "copies")
            buf = io.StringIO()
            with redirect_stdout(buf):
                cli_main([
                    "diversity-frames", "--uri", source_uri, "--copies", "4",
                    "--bits", "g3", "--alternate-polarity",
                    "--out-dir", out_dir,
                ])
            div = json.loads(buf.getvalue())
            self.assertEqual(div["copies"], 4)
            self.assertEqual(div["polarity_pattern"], [1, -1, 1, -1])
            self.assertTrue(div["alternate_polarity"])
            self.assertEqual(len(div["ntp_uris"]), 4)
            self.assertEqual(len(div["paths"]), 4)
            self.assertEqual(div["frame_bytes"][1], div["frame_bytes"][3])
            self.assertTrue(os.path.exists(div["paths"][0]))
            for idx, uri in enumerate(div["ntp_uris"]):
                with open(div["paths"][idx], encoding="ascii") as fh:
                    self.assertEqual(fh.read(), uri)
                copy, meta = decode_ntp_uri(uri)
                if idx % 2:
                    self.assertEqual(meta["pol"], -1)
                else:
                    self.assertNotIn("pol", meta)
                np.testing.assert_allclose(
                    copy.psi, decode_ntp_uri(div["ntp_uris"][0])[0].psi,
                    atol=0.0,
                )

            # CLI decode-all combines repeated --uri copies (polarity-aware).
            uri_argv = ["decode-all"]
            for uri in div["ntp_uris"]:
                uri_argv.extend(["--uri", uri])
            uri_argv.extend([
                "--concepts", "alpha,beta,gamma", "--refine", "0",
            ])
            buf = io.StringIO()
            with redirect_stdout(buf):
                cli_main(uri_argv)
            decoded = json.loads(buf.getvalue())
            self.assertEqual(decoded["diversity_copies"], 4)
            self.assertEqual(decoded["diversity_method"], "mean")
            self.assertEqual(decoded["winsorize_each_sigma"], 4.0)
            self.assertEqual(decoded["decoded"]["goal"]["concept"], "alpha")
            self.assertEqual(decoded["decoded"]["risk"]["concept"], "beta")

            # Programmatic validation.
            for kwargs in (
                {"copies": 0}, {"copies": 65}, {"bits": "f16"},
                {"alternate_polarity": 1}, {"out_dir": ""},
            ):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    diversity_frames_command(cap, **kwargs)

            # MCP: split into polarity frames, then decode via ntp_uris path.
            split_resp = handle_jsonrpc_request({
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "holo_diversity_frames", "arguments": {
                    "ntp_uri": source_uri, "copies": 4, "bits": "g3",
                    "compress": True, "alternate_polarity": True,
                }},
            })
            payload = json.loads(split_resp["result"]["content"][0]["text"])
            self.assertEqual(payload["copies"], 4)
            self.assertEqual(payload["polarity_pattern"], [1, -1, 1, -1])
            self.assertEqual(payload["quantization"], "g3")
            self.assertEqual(payload["roles"], ["goal", "risk"])
            self.assertEqual(len(payload["ntp_uris"]), 4)
            self.assertEqual(
                payload["total_frame_bytes"], sum(payload["frame_bytes"])
            )
            dec_resp = handle_jsonrpc_request({
                "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": {"name": "holo_decode_all", "arguments": {
                    "ntp_uris": payload["ntp_uris"],
                    "candidate_concepts": ["alpha", "beta", "gamma"],
                    "refine_passes": 0,
                }},
            })
            out = json.loads(dec_resp["result"]["content"][0]["text"])
            self.assertEqual(out["decoded"]["goal"]["concept"], "alpha")
            self.assertEqual(out["decoded"]["risk"]["concept"], "beta")

            # MCP validation errors.
            for bad_args in (
                {"ntp_uri": source_uri, "copies": 0},
                {"ntp_uri": source_uri, "copies": 65},
                {"ntp_uri": source_uri, "bits": "f16"},
                {"ntp_uri": source_uri, "alternate_polarity": 1},
                {"ntp_uri": source_uri, "compress": "yes"},
            ):
                resp = handle_jsonrpc_request({
                    "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                    "params": {"name": "holo_diversity_frames",
                               "arguments": bad_args},
                })
                self.assertIn("error", resp)
                self.assertEqual(resp["error"]["code"], -32602)

            listing = handle_jsonrpc_request({
                "jsonrpc": "2.0", "id": 4, "method": "tools/list",
            })
            names = {t["name"] for t in listing["result"]["tools"]}
            self.assertEqual(len(names), 21)
            self.assertIn("holo_diversity_frames", names)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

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

        # Helper consuming (capsule, metadata) pairs extracts pol metadata and
        # passes polarities correctly; auto fails closed on mixed polarities.
        from holoneuralese import combine_diversity_frames
        combined_pairs = combine_diversity_frames(
            decoded, method="polarity_mean", winsorize_each_sigma=None
        )
        np.testing.assert_allclose(combined_pairs.psi, positive.psi, atol=0.0)
        with self.assertRaises(ValueError):
            combine_diversity_frames(decoded, method="auto")
        with self.assertRaises(ValueError):
            combine_diversity_frames([])
        with self.assertRaises(ValueError):
            combine_diversity_frames([(positive, 5)])
        with self.assertRaises(ValueError):
            combine_diversity_frames([(positive, {"pol": 0})])
        with self.assertRaises(ValueError):
            combine_diversity_frames([("not-a-capsule", {})])
        with self.assertRaises(ValueError):
            combine_diversity_frames([(positive, {"pol": -1}), positive])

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
