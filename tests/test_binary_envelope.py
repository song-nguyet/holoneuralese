"""Tests for compact binary AEAD envelopes and binary secure-FEC paths."""
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    AEADTransport,
    HolographicThoughtCapsule,
    ReplayWindow,
    decode_ntp_bytes,
    decode_ntp_uri,
    decode_secure_fec_shards,
    decode_secure_ntp_fec_packets,
    decode_secure_ntp_fec_packets_sequenced,
    encode_ntp_bytes,
    encode_ntp_uri,
    encode_secure_fec_shards,
    encode_secure_fec_shards_sequenced,
    encode_secure_ntp_fec_packets,
    encode_secure_ntp_fec_packets_sequenced,
    sample_unitary_codebook,
)


class TestBinaryAEADEnvelope(unittest.TestCase):

    def setUp(self):
        self.key = bytes(range(32))
        self.transport = AEADTransport(self.key)

    def _capsule(self, d=128, seed=37):
        _, cb = sample_unitary_codebook(["a", "b"], d, seed)
        cap = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        cap.write_branch("left", cb[0])
        cap.write_branch("right", cb[1])
        return cap

    def test_binary_aead_roundtrip_domain_separation_and_validation(self):
        payload = b"authenticated binary payload"
        ad = b"peer-A"
        nonce = bytes(range(12))
        blob = self.transport.seal_bytes_binary(
            payload, associated_data=ad, nonce=nonce
        )
        self.assertEqual(blob[:4], b"NTAB")
        self.assertEqual(len(blob), 17 + len(payload) + 16)
        self.assertEqual(
            self.transport.open_bytes_binary(blob, associated_data=ad),
            payload,
        )
        self.assertEqual(
            self.transport.open_bytes_binary(
                bytearray(blob), associated_data=ad
            ),
            payload,
        )
        with self.assertRaisesRegex(ValueError, "authentication failed"):
            self.transport.open_bytes_binary(blob, associated_data=b"peer-B")
        with self.assertRaisesRegex(ValueError, "authentication failed"):
            AEADTransport(b"y" * 32).open_bytes_binary(blob, associated_data=ad)
        # Domain separation: ASCII URI envelope and binary envelope do not
        # cross-open; magic/version/tamper/type errors fail closed.
        uri_envelope = self.transport.seal_bytes(
            payload, associated_data=ad, nonce=nonce
        )
        with self.assertRaises(ValueError):
            self.transport.open_bytes_binary(
                uri_envelope.encode("utf-8"), associated_data=ad
            )
        with self.assertRaises(ValueError):
            self.transport.open_bytes(blob, associated_data=ad)
        for bad in (
            b"",
            blob[:20],
            b"XXXX" + blob[4:],
            blob[:4] + b"\x02" + blob[5:],
            blob[:-1],
            blob + b"x",
            "not-bytes",
        ):
            with self.subTest(bad=bad[:8]), self.assertRaises(ValueError):
                self.transport.open_bytes_binary(bad, associated_data=ad)
        with self.assertRaises(ValueError):
            self.transport.seal_bytes_binary(payload, nonce=b"short")
        with self.assertRaises(ValueError):
            self.transport.seal_bytes_binary(payload, associated_data="not-bytes")

        # Sequenced binary envelope authenticates sequence then replays.
        seq_nonce = bytes([9]) * 12
        seq_blob = self.transport.seal_sequenced_binary(
            payload, 7, associated_data=ad, nonce=seq_nonce
        )
        self.assertEqual(seq_blob[:4], b"NTAS")
        self.assertEqual(len(seq_blob), 25 + len(payload) + 16)
        window = ReplayWindow(window_size=4)
        opened, seq = self.transport.open_sequenced_binary(
            seq_blob, window, associated_data=ad
        )
        self.assertEqual((opened, seq), (payload, 7))
        with self.assertRaisesRegex(ValueError, "replayed or out-of-window"):
            self.transport.open_sequenced_binary(
                seq_blob, window, associated_data=ad
            )
        with self.assertRaisesRegex(ValueError, "authentication failed"):
            self.transport.open_sequenced_binary(
                seq_blob, ReplayWindow(), associated_data=b"peer-B"
            )
        tampered_seq = bytearray(seq_blob)
        tampered_seq[5] ^= 1
        with self.assertRaisesRegex(ValueError, "authentication failed"):
            self.transport.open_sequenced_binary(
                bytes(tampered_seq), ReplayWindow(), associated_data=ad
            )
        with self.assertRaises(ValueError):
            self.transport.open_sequenced_binary(seq_blob, object())

    def test_binary_secure_fec_erasure_sequenced_and_cli(self):
        cap = self._capsule()
        source_uri = encode_ntp_uri(cap, bits="g3")
        source_cap, _ = decode_ntp_uri(source_uri)
        expected_raw = encode_ntp_bytes(source_cap, bits="g3", compress=True)
        expected, _ = decode_ntp_bytes(expected_raw)
        ad = b"peer-A"
        uri_shards = encode_secure_fec_shards(
            source_cap, self.transport, 4, 3, bits="g3", compress=True,
            associated_data=ad, nonce=bytes([1]) * 12,
        )
        bin_shards = encode_secure_fec_shards(
            source_cap, self.transport, 4, 3, bits="g3", compress=True,
            associated_data=ad, nonce=bytes([2]) * 12,
            binary_envelope=True,
        )
        self.assertLess(
            bin_shards.original_length, uri_shards.original_length
        )
        self.assertEqual(
            bin_shards.original_length, 17 + len(expected_raw) + 16
        )
        bin_packets = encode_secure_ntp_fec_packets(
            source_cap, self.transport, 4, 3, bits="g3", compress=True,
            associated_data=ad, binary_envelope=True,
        )
        decoded, _ = decode_secure_ntp_fec_packets(
            bin_packets[:4], self.transport, associated_data=ad
        )
        np.testing.assert_allclose(decoded.psi, expected.psi, atol=0.0)
        # Grouped binary packets decode too; corrupt group skip works.
        grouped = bin_shards.packetize_grouped(2)
        self.assertEqual(len(grouped), 4)
        decoded_g, _ = decode_secure_ntp_fec_packets(
            grouped[1:], self.transport, associated_data=ad
        )
        np.testing.assert_allclose(decoded_g.psi, expected.psi, atol=0.0)
        damaged = bytearray(grouped[0])
        damaged[20] ^= 1
        decoded_skip, _ = decode_secure_ntp_fec_packets(
            [bytes(damaged), *grouped[1:]], self.transport,
            ignore_corrupt=True, associated_data=ad,
        )
        np.testing.assert_allclose(decoded_skip.psi, expected.psi, atol=0.0)
        # Wrong/failed magic in FEC payload fails closed.
        base_shards = encode_secure_fec_shards_sequenced(
            source_cap, self.transport, 9, 4, 3, bits="g3",
            compress=True, associated_data=ad, binary_envelope=True,
        )
        self.assertEqual(base_shards.original_length, 25 + len(expected_raw) + 16)
        seq_packets = encode_secure_ntp_fec_packets_sequenced(
            source_cap, self.transport, 9, 4, 3, bits="g3",
            compress=True, associated_data=ad, binary_envelope=True,
        )
        window = ReplayWindow()
        decoded_seq, _, seq = decode_secure_ntp_fec_packets_sequenced(
            seq_packets[:4], self.transport, window, associated_data=ad
        )
        self.assertEqual(seq, 9)
        np.testing.assert_allclose(decoded_seq.psi, expected.psi, atol=0.0)
        with self.assertRaisesRegex(ValueError, "replayed or out-of-window"):
            decode_secure_ntp_fec_packets_sequenced(
                seq_packets[:4], self.transport, window, associated_data=ad
            )
        # CLI binary-envelope split and join auto-detect.
        tmp = tempfile.mkdtemp(
            prefix="bin_aead_", dir=os.environ.get("TMPDIR", tempfile.gettempdir())
        )
        try:
            key_path = os.path.join(tmp, "key.bin")
            with open(key_path, "wb") as fh:
                fh.write(self.key)
            out_dir = os.path.join(tmp, "pkts")
            buf = io.StringIO()
            from holoneuralese.cli import main as cli_main
            with redirect_stdout(buf):
                cli_main([
                    "secure-fec-split", "--uri", source_uri,
                    "--key-file", key_path, "--k", "8", "--m", "8",
                    "--bits", "g3", "--binary-envelope",
                    "--associated-data", "peer-A", "--out-dir", out_dir,
                ])
            split = json.loads(buf.getvalue())
            self.assertEqual(split["envelope_format"], "binary")
            self.assertLess(
                split["envelope_bytes"], uri_shards.original_length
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
            self.assertEqual(joined["envelope_format"], "binary")
            recovered, _ = decode_ntp_uri(joined["ntp_uri"])
            np.testing.assert_allclose(recovered.psi, expected.psi, atol=0.0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
