"""Tests for the compose / decode-all / inspect CLI subcommands."""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import EpisodicMemoryStore, decode_ntp_bytes
from holoneuralese.cli import _parse_branch_specs, main


class TestCliCommands(unittest.TestCase):

    def setUp(self):
        tmp = os.environ.get("TMPDIR", tempfile.gettempdir())
        self.tmp = tmp
        self.files = []

    def tearDown(self):
        for path in self.files:
            if os.path.exists(path):
                os.remove(path)

    def _run(self, argv):
        buf = io.StringIO()
        with redirect_stdout(buf):
            main(argv)
        return json.loads(buf.getvalue())

    def _run_error(self, argv):
        err = io.StringIO()
        with redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
            main(argv)
        return ctx.exception.code, err.getvalue()

    def test_compose_and_decode_all_roundtrip(self):
        res = self._run([
            "compose", "--branch", "goal=ship_ft", "--branch", "risk=timeout_bug",
            "--dim", "256",
        ])
        self.assertEqual(res["roles"], ["goal", "risk"])
        self.assertEqual(res["quantization"], "f16")
        self.assertTrue(res["uri"].startswith("ntp1://"))
        self.assertEqual(res["uri_chars"], len(res["uri"]))

        out = self._run([
            "decode-all", "--uri", res["uri"],
            "--concepts", "ship_ft,timeout_bug,other", "--refine", "0",
        ])
        self.assertEqual(out["decoded"]["goal"]["concept"], "ship_ft")
        self.assertEqual(out["decoded"]["risk"]["concept"], "timeout_bug")
        self.assertEqual(out["accepted_roles"], ["goal", "risk"])
        self.assertEqual(out["roles"], ["goal", "risk"])
        self.assertEqual(out["energy_tolerance"], 0.99)
        self.assertGreater(out["explained_energy_fraction"], 0.99)
        self.assertTrue(out["globally_consistent"])

        out2 = self._run([
            "decode-all", "--uri", res["uri"],
            "--concepts", "ship_ft,timeout_bug,other", "--refine", "8",
            "--restarts", "1", "--min-cosine", "0.5",
        ])
        self.assertEqual(out2["refine_passes"], 8)
        self.assertEqual(out2["restarts"], 1)

        g4 = self._run([
            "compose", "--branch", "a=alpha", "--branch", "b=beta",
            "--dim", "128", "--bits", "g4",
        ])
        self.assertEqual(g4["quantization"], "g4")
        decg = self._run([
            "decode-all", "--uri", g4["uri"], "--concepts", "alpha,beta,gamma",
        ])
        self.assertEqual(decg["decoded"]["a"]["concept"], "alpha")
        self.assertEqual(decg["decoded"]["b"]["concept"], "beta")

    def test_compose_binary_file_and_inspect(self):
        path = os.path.join(self.tmp, f"cli_bin_{os.getpid()}.ntp")
        self.files.append(path)
        res = self._run([
            "compose", "--branch", "a=alpha", "--branch", "b=beta",
            "--dim", "128", "--bits", "4", "--out", path, "--out-format", "binary",
        ])
        self.assertEqual(res["quantization"], "i4")
        with open(path, "rb") as fh:
            raw = fh.read()
        self.assertEqual(len(raw), res["binary_bytes"])
        cap, meta = decode_ntp_bytes(raw)
        self.assertEqual(meta["q"], "i4")
        self.assertEqual(cap.dim, 128)

        insp = self._run(["inspect", "--file", path])
        self.assertEqual(insp["metadata"]["q"], "i4")
        self.assertIn("papr_db", insp)

        dec = self._run([
            "decode-all", "--file", path, "--concepts", "alpha,beta,gamma",
            "--winsorize", "4.0",
        ])
        self.assertEqual(dec["winsorize_sigma"], 4.0)
        self.assertEqual(dec["decoded"]["a"]["concept"], "alpha")
        self.assertEqual(dec["decoded"]["b"]["concept"], "beta")

    def test_uri_file_roundtrip_and_inspect(self):
        path = os.path.join(self.tmp, f"cli_uri_{os.getpid()}.txt")
        self.files.append(path)
        res = self._run([
            "compose", "--branch", "only=data", "--dim", "64",
            "--out", path, "--out-format", "uri",
        ])
        with open(path, encoding="ascii") as fh:
            content = fh.read()
        self.assertEqual(content, res["uri"])
        insp = self._run(["inspect", "--file", path])
        self.assertEqual(insp["metadata"]["d"], 64)
        insp2 = self._run(["inspect", res["uri"]])
        self.assertEqual(insp2["metadata"]["r"], ["only"])

    def test_convert_command(self):
        tag = f"{os.getpid()}_{id(self)}"
        bin_path = os.path.join(self.tmp, f"cli_conv_{tag}.ntp")
        uri_path = os.path.join(self.tmp, f"cli_conv_{tag}.uri")
        self.files += [bin_path, uri_path]
        src = self._run([
            "compose", "--branch", "a=alpha", "--branch", "b=beta", "--dim", "128",
        ])
        conv = self._run([
            "convert", "--uri", src["uri"], "--out", bin_path,
            "--out-format", "binary-zlib", "--bits", "g4",
        ])
        self.assertEqual(conv["quantization"], "g4")
        self.assertEqual(conv["format"], "binary-zlib")
        with open(bin_path, "rb") as fh:
            self.assertEqual(len(fh.read()), conv["bytes"])
        dec = self._run([
            "decode-all", "--file", bin_path, "--concepts", "alpha,beta,gamma",
        ])
        self.assertEqual(dec["decoded"]["a"]["concept"], "alpha")
        self.assertEqual(dec["decoded"]["b"]["concept"], "beta")
        back = self._run([
            "convert", "--file", bin_path, "--out", uri_path,
            "--out-format", "uri", "--bits", "8",
        ])
        self.assertEqual(back["quantization"], "i8")
        self.assertEqual(back["format"], "uri")
        with open(uri_path, encoding="ascii") as fh:
            self.assertTrue(fh.read().startswith("ntp1://"))
        g3_path = os.path.join(self.tmp, f"cli_conv_{tag}_g3.ntp")
        self.files.append(g3_path)
        g3 = self._run([
            "convert", "--uri", src["uri"], "--out", g3_path,
            "--out-format", "binary", "--bits", "g3",
        ])
        self.assertEqual(g3["quantization"], "g3")
        with open(g3_path, "rb") as fh:
            g3_cap, g3_meta = decode_ntp_bytes(fh.read())
        self.assertEqual(g3_meta["q"], "g3")
        self.assertEqual(g3_cap.dim, 128)

    def test_reconstruct_command_weighted_subset_and_binary(self):
        from holoneuralese import (
            HolographicThoughtCapsule,
            cosine_similarity,
            decode_ntp_uri,
            encode_ntp_uri,
            sample_unitary_codebook,
        )

        d = 256
        concepts = ["ca", "cb", "cc", "other"]
        _, cb = sample_unitary_codebook(
            [f"concept::{c}" for c in concepts], d
        )
        cap = HolographicThoughtCapsule(dim=d)
        for role, concept, weight in (
            ("a", "ca", 1.0), ("b", "cb", 0.5), ("c", "cc", -0.4)
        ):
            cap.write_branch(role, cb[concepts.index(concept)], weight=weight)
        uri = encode_ntp_uri(cap, quantize_fp16=True)
        original, _ = decode_ntp_uri(uri)

        fitted = self._run([
            "reconstruct", "--uri", uri, "--concepts", ",".join(concepts),
            "--refine", "8", "--fit-amplitudes",
        ])
        self.assertTrue(fitted["fit_amplitudes"])
        self.assertEqual(fitted["roles"], ["a", "b", "c"])
        self.assertEqual(
            {r: v["concept"] for r, v in fitted["decoded"].items()},
            {"a": "ca", "b": "cb", "c": "cc"},
        )
        rebuilt_fit, _ = decode_ntp_uri(fitted["rebuilt_ntp_uri"])
        cos_fit = cosine_similarity(original.psi, rebuilt_fit.psi)
        self.assertGreater(cos_fit, 0.999)

        default = self._run([
            "reconstruct", "--uri", uri, "--concepts", ",".join(concepts),
            "--refine", "8",
        ])
        rebuilt_default, _ = decode_ntp_uri(default["rebuilt_ntp_uri"])
        cos_default = cosine_similarity(original.psi, rebuilt_default.psi)
        self.assertGreater(cos_fit, cos_default + 0.05)

        path = os.path.join(self.tmp, f"cli_reconstruct_{os.getpid()}.ntp")
        self.files.append(path)
        subset = self._run([
            "reconstruct", "--uri", uri, "--concepts", ",".join(concepts),
            "--roles", "a,c", "--refine", "8", "--fit-amplitudes",
            "--bits", "g3", "--out", path, "--out-format", "binary",
        ])
        self.assertEqual(subset["roles"], ["a", "c"])
        self.assertEqual(set(subset["decoded"]), {"a", "c"})
        self.assertEqual(subset["quantization"], "g3")
        with open(path, "rb") as fh:
            raw = fh.read()
        self.assertEqual(len(raw), subset["bytes"])
        rebuilt_subset, meta = decode_ntp_bytes(raw)
        self.assertEqual(meta["q"], "g3")
        self.assertEqual(rebuilt_subset.manifest_roles, ["a", "c"])

    def test_memory_cli_export_import_recall(self):
        tag = f"{os.getpid()}_{id(self)}"
        db1 = os.path.join(self.tmp, f"cli_mem1_{tag}.sqlite")
        db2 = os.path.join(self.tmp, f"cli_mem2_{tag}.sqlite")
        jsonl = os.path.join(self.tmp, f"cli_mem_{tag}.jsonl")
        self.files += [jsonl, db1, db2,
                       db1 + "-wal", db1 + "-shm", db2 + "-wal", db2 + "-shm"]
        store = EpisodicMemoryStore(db_path=db1)
        try:
            store.commit_episode("s1", "jwt auth timeout",
                                 [{"role": "cause", "concept": "expired clock skew"}])
            store.commit_episode("s2", "rust fft kernel",
                                 [{"role": "cause", "concept": "cache line alignment"}])
        finally:
            store.close()
        exp = self._run(["memory-export", "--db", db1, "--out", jsonl])
        self.assertEqual(exp["exported"], 2)
        imp = self._run(["memory-import", "--db", db2, "--in", jsonl])
        self.assertEqual(imp, {"imported": 2, "skipped_invalid": 0, "skipped_duplicate": 0})
        rec = self._run([
            "memory-recall", "--db", db2, "--query", "jwt auth timeout",
            "--role", "cause", "--concept", "expired clock skew",
            "--concept", "cache line alignment", "--top-k", "1",
        ])
        self.assertEqual(rec["matches"][0]["topic"], "jwt auth timeout")
        self.assertEqual(rec["matches"][0]["top_decoded_concept"], "expired clock skew")
        filtered = self._run([
            "memory-recall", "--db", db2, "--query", "jwt auth timeout",
            "--top-k", "1", "--session-id", "s2",
        ])
        self.assertEqual(filtered["matches"][0]["session_id"], "s2")
        self.assertEqual(filtered["matches"][0]["topic"], "rust fft kernel")

    def test_invalid_arguments_error_cleanly(self):
        code, err = self._run_error(["compose", "--branch", "no_equals_sign"])
        self.assertEqual(code, 2)
        self.assertIn("role=concept", err)
        code, _ = self._run_error(["compose", "--branch", "a=x", "--branch", "a=y"])
        self.assertEqual(code, 2)
        code, _ = self._run_error(["decode-all", "--uri", "ntp1://bad", "--concepts", "x"])
        self.assertEqual(code, 2)
        good = self._run([
            "compose", "--branch", "a=alpha", "--dim", "64",
        ])
        code, _ = self._run_error([
            "decode-all", "--uri", good["uri"], "--concepts", "alpha",
            "--energy-tolerance", "0",
        ])
        self.assertEqual(code, 2)
        with self.assertRaises(ValueError):
            _parse_branch_specs(["r="])


if __name__ == "__main__":
    unittest.main()
