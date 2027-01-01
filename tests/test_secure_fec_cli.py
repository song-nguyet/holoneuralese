"""Tests for CLI secure-FEC commands and sequenced-payload replay ordering."""
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    AEADTransport,
    HolographicThoughtCapsule,
    ReplayWindow,
    decode_ntp_bytes,
    decode_ntp_uri,
    decode_secure_ntp_fec_packets_sequenced,
    encode_fec_shards,
    encode_ntp_bytes,
    encode_ntp_uri,
    encode_secure_ntp_fec_packets_sequenced,
    sample_unitary_codebook,
)


class TestSecureFecCli(unittest.TestCase):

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

    def test_secure_fec_cli_roundtrip_and_sequenced_replay_db(self):
        from holoneuralese.cli import (
            main as cli_main,
            secure_fec_split_command,
        )

        cap = self._capsule()
        source_uri = encode_ntp_uri(cap, bits="g3")
        source_cap, _ = decode_ntp_uri(source_uri)
        expected, _expected_meta = decode_ntp_bytes(
            encode_ntp_bytes(source_cap, bits="g3", compress=True)
        )
        tmp = tempfile.mkdtemp(
            prefix="secure_cli_",
            dir=os.environ.get("TMPDIR", tempfile.gettempdir()),
        )
        try:
            key_path = os.path.join(tmp, "key.bin")
            with open(key_path, "wb") as fh:
                fh.write(bytes(range(32)))
            bad_key_path = os.path.join(tmp, "bad_key.bin")
            with open(bad_key_path, "wb") as fh:
                fh.write(b"short")
            wrong_key_path = os.path.join(tmp, "wrong_key.bin")
            with open(wrong_key_path, "wb") as fh:
                fh.write(b"z" * 32)

            out_dir = os.path.join(tmp, "pkts")
            buf = io.StringIO()
            with redirect_stdout(buf):
                cli_main([
                    "secure-fec-split", "--uri", source_uri,
                    "--key-file", key_path, "--k", "8", "--m", "8",
                    "--bits", "g3", "--shards-per-packet", "4",
                    "--associated-data", "peer-A", "--out-dir", out_dir,
                ])
            split = json.loads(buf.getvalue())
            self.assertEqual(split["aead_algorithm"], "AES-256-GCM")
            self.assertEqual(split["packet_format"], "NTG1")
            self.assertEqual(split["packet_count"], 4)
            self.assertFalse(split["sequenced"])
            self.assertIsNone(split["sequence"])
            self.assertEqual(split["associated_data_bytes"], 6)
            self.assertNotIn("key", " ".join(split.keys()))
            self.assertTrue(
                all(path.endswith(".ntg1") for path in split["packets"])
            )

            keep = split["packets"][1:]
            argv = [
                "secure-fec-join", "--key-file", key_path,
                "--associated-data", "peer-A",
            ]
            for path in keep:
                argv.extend(["--packet", path])
            buf = io.StringIO()
            with redirect_stdout(buf):
                cli_main(argv)
            joined = json.loads(buf.getvalue())
            self.assertFalse(joined["sequenced"])
            self.assertIsNone(joined["sequence"])
            self.assertEqual(joined["quantization"], "g3")
            recovered, _ = decode_ntp_uri(joined["ntp_uri"])
            np.testing.assert_allclose(recovered.psi, expected.psi, atol=0.0)

            # Wrong key/AAD and too-short key files fail via parser error.
            packet_args = sum((["--packet", p] for p in keep), [])
            for bad_argv in (
                ["secure-fec-join", "--key-file", wrong_key_path,
                 "--associated-data", "peer-A", *packet_args],
                ["secure-fec-join", "--key-file", key_path,
                 "--associated-data", "peer-B", *packet_args],
                ["secure-fec-join", "--key-file", bad_key_path,
                 *packet_args],
            ):
                err = io.StringIO()
                with redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
                    cli_main(bad_argv)
                self.assertEqual(ctx.exception.code, 2)

            # Sequenced CLI path requires --replay-db and persists replay state.
            seq_dir = os.path.join(tmp, "seq")
            buf = io.StringIO()
            with redirect_stdout(buf):
                cli_main([
                    "secure-fec-split", "--uri", source_uri,
                    "--key-file", key_path, "--k", "8", "--m", "8",
                    "--bits", "g3", "--sequence", "7",
                    "--associated-data", "peer-A", "--out-dir", seq_dir,
                ])
            seq_split = json.loads(buf.getvalue())
            self.assertTrue(seq_split["sequenced"])
            self.assertEqual(seq_split["sequence"], 7)
            seq_keep = seq_split["packets"][:8]
            replay_db = os.path.join(tmp, "replay.sqlite")
            seq_packets = sum((["--packet", p] for p in seq_keep), [])
            seq_argv = [
                "secure-fec-join", "--key-file", key_path,
                "--associated-data", "peer-A", "--replay-db", replay_db,
                *seq_packets,
            ]
            no_db_argv = [
                "secure-fec-join", "--key-file", key_path,
                "--associated-data", "peer-A", *seq_packets,
            ]
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
                cli_main(no_db_argv)
            self.assertEqual(ctx.exception.code, 2)
            buf = io.StringIO()
            with redirect_stdout(buf):
                cli_main(seq_argv)
            seq_joined = json.loads(buf.getvalue())
            self.assertTrue(seq_joined["sequenced"])
            self.assertEqual(seq_joined["sequence"], 7)
            seq_recovered, _ = decode_ntp_uri(seq_joined["ntp_uri"])
            np.testing.assert_allclose(seq_recovered.psi, expected.psi, atol=0.0)
            # Replay across a fresh CLI invocation sees persisted SQLite state.
            err = io.StringIO()
            with redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
                cli_main(seq_argv)
            self.assertEqual(ctx.exception.code, 2)
            self.assertIn("replayed or out-of-window", err.getvalue())

            # Non-sequenced reject --replay-db.
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli_main(argv + ["--replay-db", replay_db])
            for kwargs in (
                {"key_file": bad_key_path, "out_dir": os.path.join(tmp, "x")},
                {"key_file": key_path, "out_dir": os.path.join(tmp, "x"),
                 "shards_per_packet": 0},
                {"key_file": key_path, "out_dir": os.path.join(tmp, "x"),
                 "associated_data": "not-bytes"},
            ):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    secure_fec_split_command(source_cap, **kwargs)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_sequenced_undecodable_payload_does_not_consume_sequence(self):
        from holoneuralese.cli import secure_fec_join_command

        ad = b"peer-A"
        bad_envelope = self.transport.seal_sequenced(
            b"not an ntp frame", 5, associated_data=ad, nonce=bytes([41]) * 12
        )
        bad_packets = encode_fec_shards(
            bad_envelope.encode("utf-8"), 4, 3
        ).packetize()
        window = ReplayWindow(window_size=4)
        with self.assertRaises(ValueError):
            decode_secure_ntp_fec_packets_sequenced(
                bad_packets[:4], self.transport, window, associated_data=ad
            )
        good_packets = encode_secure_ntp_fec_packets_sequenced(
            self.cap, self.transport, 5, 4, 3,
            bits="g3", compress=True, associated_data=ad,
            nonce=bytes([42]) * 12,
        )
        _, _, seq = decode_secure_ntp_fec_packets_sequenced(
            good_packets[:4], self.transport, window, associated_data=ad
        )
        self.assertEqual(seq, 5)

        # The CLI path must also defer the persisted replay accept until after
        # NTP decoding, for both URI and binary sequenced envelopes.
        tmp = tempfile.mkdtemp(
            prefix="secure_cli_seq_",
            dir=os.environ.get("TMPDIR", tempfile.gettempdir()),
        )
        try:
            key_path = os.path.join(tmp, "key.bin")
            with open(key_path, "wb") as fh:
                fh.write(self.key)
            for binary in (False, True):
                with self.subTest(binary=binary):
                    if binary:
                        bad_blob = self.transport.seal_sequenced_binary(
                            b"not an ntp frame", 5, associated_data=ad,
                            nonce=bytes([43]) * 12,
                        )
                    else:
                        bad_blob = bad_envelope.encode("utf-8")
                    cli_bad = encode_fec_shards(bad_blob, 4, 3).packetize()
                    cli_good = encode_secure_ntp_fec_packets_sequenced(
                        self.cap, self.transport, 5, 4, 3,
                        bits="g3", compress=True, associated_data=ad,
                        nonce=bytes([44]) * 12, binary_envelope=binary,
                    )
                    bad_paths = []
                    for idx, packet in enumerate(cli_bad[:4]):
                        path = os.path.join(tmp, f"bad_{binary}_{idx}.ntf1")
                        with open(path, "wb") as fh:
                            fh.write(packet)
                        bad_paths.append(path)
                    good_paths = []
                    for idx, packet in enumerate(cli_good[:4]):
                        path = os.path.join(tmp, f"good_{binary}_{idx}.ntf1")
                        with open(path, "wb") as fh:
                            fh.write(packet)
                        good_paths.append(path)
                    replay_db = os.path.join(tmp, f"replay_{binary}.sqlite")
                    with self.assertRaises(ValueError):
                        secure_fec_join_command(
                            bad_paths, key_path, associated_data=ad,
                            replay_db=replay_db,
                        )
                    joined = secure_fec_join_command(
                        good_paths, key_path, associated_data=ad,
                        replay_db=replay_db,
                    )
                    self.assertEqual(joined["sequence"], 5)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
