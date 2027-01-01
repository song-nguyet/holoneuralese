"""Tests for Reed-Solomon erasure-coded NTP1 shards."""
import base64
import io
import itertools
import json
import math
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    FecShardSet,
    HolographicThoughtCapsule,
    burst_loss_success_probability,
    decode_fec_packets,
    decode_ntp_bytes,
    decode_ntp_fec_packets,
    decode_ntp_fec_shards,
    decode_ntp_uri,
    encode_fec_shards,
    encode_ntp_bytes,
    encode_ntp_fec_packets,
    encode_ntp_fec_shards,
    encode_ntp_uri,
    erasure_recovery_probability,
    inspect_fec_packets,
    normalize_ntp_bytes,
    plan_capsule_fec_options,
    plan_fec_options,
    ntp_bytes_to_uri,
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

    def test_self_describing_fec_packets_and_ntp_roundtrip(self):
        data = bytes((i * 53 + 7) % 256 for i in range(150))
        shards = encode_fec_shards(data, 4, 3, shard_size=40)
        packets = shards.packetize()
        self.assertEqual(len(packets), 7)
        self.assertTrue(all(len(p) == 40 + 19 for p in packets))
        self.assertEqual(decode_fec_packets(packets), data)
        surviving = [packets[i] for i in (0, 2, 4, 6)]
        self.assertEqual(decode_fec_packets(surviving), data)

        bad_crc = bytearray(packets[0])
        bad_crc[-1] ^= 1
        with self.assertRaises(ValueError):
            decode_fec_packets([bytes(bad_crc), *packets[1:4]])
        with self.assertRaises(ValueError):
            decode_fec_packets([packets[0][:-1], *packets[1:4]])
        with self.assertRaises(ValueError):
            decode_fec_packets([*surviving, packets[0]])
        other = encode_fec_shards(
            b"x" * 150, 5, 2, shard_size=40
        ).packetize()
        with self.assertRaises(ValueError):
            decode_fec_packets([packets[0], other[1]])
        for bad in ([], [b"short"], "not-list", [123]):
            with self.assertRaises(ValueError):
                decode_fec_packets(bad)

        d, seed = 128, 3
        _, cb = sample_unitary_codebook(["a", "b", "c"], d, seed)
        cap = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        cap.write_branch("r0", cb[0])
        cap.write_branch("r1", cb[1])
        ntp_packets = encode_ntp_fec_packets(
            cap, 5, 3, bits="g3", compress=True
        )
        self.assertEqual(len(ntp_packets), 8)
        keep = [p for i, p in enumerate(ntp_packets) if i not in (1, 4, 6)]
        decoded, meta = decode_ntp_fec_packets(keep)
        expected, expected_meta = decode_ntp_bytes(
            encode_ntp_bytes(cap, bits="g3", compress=True)
        )
        self.assertEqual(meta, expected_meta)
        np.testing.assert_allclose(decoded.psi, expected.psi, atol=1e-12)

    def test_packetized_fec_frames_crc_and_ntp_roundtrip(self):
        data = bytes(range(97))
        shards = encode_fec_shards(data, data_shards=4, parity_shards=3)
        packets = shards.packetize()
        self.assertEqual(len(packets), 7)
        self.assertTrue(all(len(p) == shards.shard_size + 19 for p in packets))
        self.assertEqual(decode_fec_packets(packets), data)
        self.assertEqual(decode_fec_packets(packets[:4]), data)

        # Dropping up to m packets still reconstructs; dropping more fails.
        with self.assertRaises(ValueError):
            decode_fec_packets(packets[:3])
        # Per-packet CRC and duplicate/metadata/malformed checks.
        bad = bytearray(packets[0])
        bad[20] ^= 1
        for invalid in (
            [],
            "not a list",
            [packets[0], b"short"],
            [bytes(bad)] + packets[1:],
            [packets[0], packets[0]] + packets[2:],
            packets + [packets[0]],
        ):
            with self.assertRaises(ValueError):
                decode_fec_packets(invalid)
        other = encode_fec_shards(data, data_shards=5, parity_shards=2).packetize()
        with self.assertRaises(ValueError):
            decode_fec_packets([packets[0], other[1]])
        # Same k/m/length/shard_size but a different message is rejected by
        # the per-message data CRC carried in every packet.
        same_shape = encode_fec_shards(
            bytes(reversed(data)), data_shards=4, parity_shards=3
        ).packetize()
        with self.assertRaises(ValueError):
            decode_fec_packets([packets[0], *same_shape[1:4]])
        # A shard modified with a recomputed packet CRC still fails the
        # reconstructed-data CRC check when no spare shard is available.
        import struct
        import zlib
        body = bytearray(packets[0][:-4])
        body[15] ^= 1
        bad_data = bytes(body) + struct.pack("<I", zlib.crc32(body))
        with self.assertRaises(ValueError):
            decode_fec_packets([bad_data, *packets[1:4]])

        d, seed = 128, 9
        _, cb = sample_unitary_codebook(["x", "y"], d, seed)
        cap = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        cap.write_branch("a", cb[0])
        cap.write_branch("b", cb[1])
        ntp_packets = encode_ntp_fec_packets(
            cap, data_shards=6, parity_shards=4,
            bits="g3", compress=True,
        )
        decoded, meta = decode_ntp_fec_packets(ntp_packets[2:8])
        expected, expected_meta = decode_ntp_bytes(
            encode_ntp_bytes(cap, bits="g3", compress=True)
        )
        self.assertEqual(meta, expected_meta)
        np.testing.assert_allclose(decoded.psi, expected.psi, atol=1e-12)

    def test_ignore_corrupt_packets_skip_detected_corruption(self):
        data = bytes((i * 29 + 3) % 256 for i in range(150))
        shards = encode_fec_shards(data, data_shards=4, parity_shards=3, shard_size=40)
        packets = shards.packetize()
        # Three damaged packets: payload bit flip (packet CRC fail), truncated
        # packet, and bad magic with a recomputed CRC.
        import struct
        import zlib
        flipped = bytearray(packets[0])
        flipped[20] ^= 1
        truncated = packets[1][:-3]
        bad_magic_body = bytearray(packets[2][:-4])
        bad_magic_body[:4] = b"BAD!"
        bad_magic = bytes(bad_magic_body) + struct.pack("<I", zlib.crc32(bad_magic_body))
        surviving = packets[3:] + [bytes(flipped), truncated, bad_magic]
        self.assertEqual(len(surviving), 7)
        # Default strict mode rejects; ignore_corrupt skips the 3 damaged
        # packets and reconstructs from the 4 intact ones.
        with self.assertRaises(ValueError):
            decode_fec_packets(surviving)
        self.assertEqual(
            decode_fec_packets(surviving, ignore_corrupt=True), data
        )
        # Fewer than k intact packets after skipping still fails.
        with self.assertRaises(ValueError):
            decode_fec_packets(surviving[1:], ignore_corrupt=True)
        # All packets corrupt / non-bool flag rejected.
        with self.assertRaises(ValueError):
            decode_fec_packets([truncated, truncated], ignore_corrupt=True)
        with self.assertRaises(ValueError):
            decode_fec_packets(packets, ignore_corrupt=1)
        # Duplicate index and mixed-message metadata still raise even when
        # ignore_corrupt=True (they parse as valid packets).
        with self.assertRaises(ValueError):
            decode_fec_packets([packets[0], packets[0], *packets[1:3]], ignore_corrupt=True)
        other = encode_fec_shards(b"z" * 150, 5, 2, shard_size=40).packetize()
        with self.assertRaises(ValueError):
            decode_fec_packets([packets[0], other[1]], ignore_corrupt=True)

        # NTP wrapper forwards ignore_corrupt and recovers with corrupted
        # packets mixed into the received set.
        d, seed = 128, 11
        _, cb = sample_unitary_codebook(["u", "v"], d, seed)
        cap = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        cap.write_branch("a", cb[0])
        cap.write_branch("b", cb[1])
        ntp_packets = encode_ntp_fec_packets(
            cap, data_shards=4, parity_shards=3, bits="g3", compress=True
        )
        corrupted = bytearray(ntp_packets[0])
        corrupted[len(corrupted) // 2] ^= 0xFF
        received = list(ntp_packets[1:]) + [bytes(corrupted)]
        with self.assertRaises(ValueError):
            decode_ntp_fec_packets(received)
        decoded, meta = decode_ntp_fec_packets(received, ignore_corrupt=True)
        expected, expected_meta = decode_ntp_bytes(
            encode_ntp_bytes(cap, bits="g3", compress=True)
        )
        self.assertEqual(meta, expected_meta)
        np.testing.assert_allclose(decoded.psi, expected.psi, atol=1e-12)

    def test_grouped_fec_packets_overhead_and_erasure_roundtrip(self):
        data = bytes((i * 71 + 9) % 256 for i in range(180))
        shards = encode_fec_shards(data, data_shards=8, parity_shards=8, shard_size=25)
        singles = shards.packetize()
        grouped = shards.packetize_grouped(shards_per_packet=4)
        self.assertEqual(len(singles), 16)
        self.assertEqual(len(grouped), 4)
        self.assertTrue(all(len(p) == 16 + 4 * 25 + 4 for p in grouped))
        self.assertEqual(sum(map(len, grouped)), 480)
        self.assertEqual(sum(map(len, singles)), 16 * (25 + 19))
        self.assertEqual(decode_fec_packets(grouped), data)
        self.assertEqual(decode_fec_packets(grouped[:2]), data)
        # Dropping 2 of 4 groups leaves 8 shards (exact k); dropping 3 fails.
        with self.assertRaises(ValueError):
            decode_fec_packets(grouped[:1])

        # Corrupt one grouped packet: strict fails; ignore_corrupt skips all
        # 4 of its shards and recovers from the remaining 12.
        damaged = bytearray(grouped[0])
        damaged[20] ^= 0x01
        received = [bytes(damaged)] + grouped[1:]
        with self.assertRaises(ValueError):
            decode_fec_packets(received)
        self.assertEqual(
            decode_fec_packets(received, ignore_corrupt=True), data
        )

        # Non-divisible group sizes: k=6, m=5, total 11, G=4 -> 4+4+3.
        odd = encode_fec_shards(data[:110], data_shards=6, parity_shards=5, shard_size=25)
        odd_grouped = odd.packetize_grouped(shards_per_packet=4)
        self.assertEqual(
            [len(p) - 20 for p in odd_grouped], [4 * 25, 4 * 25, 3 * 25]
        )
        self.assertEqual(decode_fec_packets(odd_grouped), data[:110])
        # Losing the 4-shard group leaves 7 shards >= k=6.
        self.assertEqual(decode_fec_packets(odd_grouped[1:]), data[:110])
        # Losing groups 0 and 1 leaves only 3 shards < k=6.
        with self.assertRaises(ValueError):
            decode_fec_packets(odd_grouped[2:])

        # Duplicate index across a single and grouped packet, mixed messages,
        # and malformed grouped headers are rejected.
        with self.assertRaises(ValueError):
            decode_fec_packets([singles[0], grouped[0]])
        other = encode_fec_shards(
            bytes(reversed(data)), 8, 8, shard_size=25
        ).packetize_grouped(4)
        with self.assertRaises(ValueError):
            decode_fec_packets([grouped[0], other[2]])
        import struct
        import zlib
        body = bytearray(grouped[0][:-4])
        body[7] = 3  # count says 3 but payload is 4 shards -> not divisible
        # 100 bytes payload divisible by 3? 100 % 3 != 0; use a count that
        # creates a non-divisible payload.
        bad_len = bytes(body) + struct.pack("<I", zlib.crc32(body))
        with self.assertRaises(ValueError):
            decode_fec_packets([bad_len, *grouped[1:]])

        for bad in (0, 256, True, 2.0, "2"):
            with self.subTest(bad_groups=bad), self.assertRaises(ValueError):
                shards.packetize_grouped(bad)

        # Grouped packets also wrap compressed g3 NTP frames.
        d, seed = 128, 21
        _, cb = sample_unitary_codebook(["m", "n"], d, seed)
        cap = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        cap.write_branch("a", cb[0])
        cap.write_branch("b", cb[1])
        ntp_shards = encode_ntp_fec_shards(
            cap, 4, 3, bits="g3", compress=True
        )
        ntp_grouped = ntp_shards.packetize_grouped(2)
        self.assertEqual(len(ntp_grouped), 4)
        frame = decode_fec_packets(ntp_grouped[1:])
        decoded, meta = decode_ntp_bytes(frame)
        expected, expected_meta = decode_ntp_bytes(
            encode_ntp_bytes(cap, bits="g3", compress=True)
        )
        self.assertEqual(meta, expected_meta)
        np.testing.assert_allclose(decoded.psi, expected.psi, atol=1e-12)
        # Grouped wrapper convenience for encode_ntp_fec_packets.
        grouped_wrapped = encode_ntp_fec_packets(
            cap, 4, 3, bits="g3", compress=True, shards_per_packet=2
        )
        self.assertEqual(len(grouped_wrapped), 4)
        wrapped_frame = decode_fec_packets(grouped_wrapped[1:])
        wrapped_decoded, wrapped_meta = decode_ntp_bytes(wrapped_frame)
        self.assertEqual(wrapped_meta, expected_meta)
        np.testing.assert_allclose(wrapped_decoded.psi, expected.psi, atol=1e-12)
        for bad_g in (0, 256, True, 2.0, "2"):
            with self.subTest(bad_g=bad_g), self.assertRaises(ValueError):
                encode_ntp_fec_packets(
                    cap, 4, 3, bits="g3", compress=True,
                    shards_per_packet=bad_g,
                )

    def test_raw_shard_decode_rejects_mixed_messages(self):
        a = encode_fec_shards(b"A" * 100, data_shards=4, parity_shards=3)
        b = encode_fec_shards(b"B" * 100, data_shards=4, parity_shards=3)
        mixed = list(a.shards)
        mixed[0] = b.shards[0]
        mixed[2] = b.shards[2]
        with self.assertRaises(ValueError):
            a.decode(mixed)

    def test_packet_decode_recovers_from_forged_crc_valid_shard(self):
        data = bytes((i * 53 + 7) % 256 for i in range(150))
        shards = encode_fec_shards(data, data_shards=4, parity_shards=3, shard_size=40)
        packets = shards.packetize()
        import struct
        import zlib
        body = bytearray(packets[0][:-4])
        body[15] ^= 1
        forged = bytes(body) + struct.pack("<I", zlib.crc32(body))
        self.assertEqual(decode_fec_packets([forged, *packets[1:]]), data)
        self.assertEqual(
            decode_fec_packets([forged, *packets[1:]], ignore_corrupt=True), data
        )

    def test_packet_headers_enforce_encoder_bounds(self):
        import struct
        import zlib

        def packet(k, m, idx, original_length, shard):
            body = (
                b"NTF1" + bytes([k, m, idx])
                + struct.pack("<II", original_length, zlib.crc32(shard[:original_length]))
                + shard
            )
            return body + struct.pack("<I", zlib.crc32(body))

        with self.assertRaises(ValueError):
            decode_fec_packets([packet(1, 1, 0, 9999, b"x" * 19)])
        with self.assertRaises(ValueError):
            decode_fec_packets([
                packet(1, 1, 0, 1_000_001, b"x" * 1_000_001)
            ])

    def test_shard_set_construction_validates_fields(self):
        for kwargs in (
            dict(data_shards=0, parity_shards=1, original_length=0, shard_size=1, shards=(b"x",)),
            dict(data_shards=1, parity_shards=1, original_length=1, shard_size=1, shards=(b"x",)),
            dict(data_shards=1, parity_shards=1, original_length=1, shard_size=1, shards=(b"x", b"y"), data_crc32=-1),
            dict(data_shards=1, parity_shards=1, original_length=2, shard_size=1, shards=(b"x", b"y")),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                FecShardSet(**kwargs)

    def test_generator_cache_is_bounded_and_copied(self):
        from holoneuralese.fec import _GEN_CACHE, _generator_matrix

        _GEN_CACHE.clear()
        for m in range(1, 140):
            _generator_matrix(1, m)
        self.assertLessEqual(len(_GEN_CACHE), 128)
        matrix = _generator_matrix(4, 3)
        matrix[0, 0] ^= 0xFF
        self.assertNotEqual(int(_generator_matrix(4, 3)[0, 0]), int(matrix[0, 0]))

    def test_gf_matmul_matches_reference_and_fast_paths(self):
        from holoneuralese.fec import _gf_mat_mul, _selected_inverse

        def reference(a, b):
            out = np.zeros((a.shape[0], b.shape[1]), dtype=np.uint8)
            for i in range(a.shape[0]):
                acc = out[i]
                for t in range(a.shape[1]):
                    coeff = int(a[i, t])
                    if coeff:
                        acc ^= _MUL[coeff][b[t]]
            return out

        from holoneuralese.fec import _MUL
        rng = np.random.default_rng(41)
        for rows, inner, cols in (
            (1, 1, 1), (4, 8, 64), (8, 8, 1024), (16, 16, 256),
        ):
            a = rng.integers(0, 256, (rows, inner), dtype=np.uint8)
            b = rng.integers(0, 256, (inner, cols), dtype=np.uint8)
            np.testing.assert_array_equal(
                _gf_mat_mul(a, b), reference(a, b)
            )
        # Zero rows/columns and identity behave exactly.
        a = np.zeros((4, 4), dtype=np.uint8)
        a[0, 0] = 1
        b = rng.integers(0, 256, (4, 16), dtype=np.uint8)
        out = _gf_mat_mul(a, b)
        self.assertFalse(out[1:].any())
        np.testing.assert_array_equal(out[0], b[0])
        with self.assertRaises(ValueError):
            _gf_mat_mul(np.zeros((2, 3), dtype=np.uint8),
                        np.zeros((4, 2), dtype=np.uint8))

        inv = _selected_inverse(4, 3, (0, 1, 2, 3))
        self.assertFalse(inv.flags.writeable)
        self.assertIs(_selected_inverse(4, 3, (0, 1, 2, 3)), inv)
        # Systematic fast path: all k data shards available, extra parity ignored.
        data = bytes((i * 19 + 5) % 256 for i in range(137))
        shards = encode_fec_shards(data, 4, 3)
        self.assertEqual(shards.decode(shards.shards), data)
        self.assertEqual(decode_fec_packets(shards.packetize()), data)

    def test_ntp_bytes_uri_normalization_helpers(self):
        d, seed = 128, 13
        _, cb = sample_unitary_codebook(["m", "n"], d, seed)
        cap = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        cap.write_branch("role_a", cb[0])
        cap.write_branch("role_b", cb[1])
        raw = encode_ntp_bytes(cap, bits="g3")
        compressed = encode_ntp_bytes(cap, bits="g3", compress=True)
        self.assertEqual(normalize_ntp_bytes(raw), raw)
        self.assertEqual(normalize_ntp_bytes(compressed), raw)
        self.assertEqual(
            normalize_ntp_bytes(raw, compress=True),
            normalize_ntp_bytes(compressed, compress=True),
        )
        uri_raw = ntp_bytes_to_uri(raw)
        uri_compressed = ntp_bytes_to_uri(compressed)
        self.assertEqual(uri_raw, uri_compressed)
        self.assertTrue(uri_raw.startswith("ntp1://"))
        decoded_raw, meta_raw = decode_ntp_bytes(raw)
        decoded_uri, meta_uri = decode_ntp_uri(uri_raw)
        self.assertEqual(meta_raw, meta_uri)
        np.testing.assert_allclose(decoded_uri.psi, decoded_raw.psi, atol=0.0)
        with self.assertRaises(ValueError):
            normalize_ntp_bytes(raw, compress=1)
        with self.assertRaises(ValueError):
            normalize_ntp_bytes(raw[:-3])
        with self.assertRaises(ValueError):
            ntp_bytes_to_uri(b"not an ntp frame")

    def test_fec_cli_split_join_and_ignore_corrupt(self):
        from holoneuralese.cli import main as cli_main

        d, seed = 128, 15
        _, cb = sample_unitary_codebook(["p", "q"], d, seed)
        cap = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        cap.write_branch("left", cb[0])
        cap.write_branch("right", cb[1])
        source_uri = encode_ntp_uri(cap, bits="g3")
        source_cap, _ = decode_ntp_uri(source_uri)
        expected_packets = encode_ntp_fec_shards(
            source_cap, 4, 3, bits="g3", compress=True
        ).packetize()
        tmp = tempfile.mkdtemp(
            prefix="fec_cli_", dir=os.environ.get("TMPDIR", tempfile.gettempdir())
        )
        try:
            out_dir = os.path.join(tmp, "packets")
            buf = io.StringIO()
            with redirect_stdout(buf):
                cli_main([
                    "fec-split", "--uri", source_uri,
                    "--k", "4", "--m", "3", "--bits", "g3",
                    "--out-dir", out_dir,
                ])
            split = json.loads(buf.getvalue())
            self.assertEqual(split["packet_count"], 7)
            self.assertEqual(split["data_shards"], 4)
            self.assertEqual(split["parity_shards"], 3)
            self.assertEqual(split["quantization"], "g3")
            self.assertTrue(split["compress"])
            self.assertEqual(split["packet_bytes"], sum(map(len, expected_packets)))
            for idx, expected in enumerate(expected_packets):
                with open(split["packets"][idx], "rb") as fh:
                    self.assertEqual(fh.read(), expected)

            # Any 4 of the 7 packets reconstruct the exact frame/vector.
            selected = [split["packets"][i] for i in (0, 2, 4, 6)]
            out_uri = os.path.join(tmp, "joined.uri")
            buf = io.StringIO()
            with redirect_stdout(buf):
                cli_main([
                    "fec-join", "--packet", selected[0],
                    "--packet", selected[1], "--packet", selected[2],
                    "--packet", selected[3], "--out", out_uri,
                ])
            joined = json.loads(buf.getvalue())
            self.assertEqual(joined["packet_count"], 4)
            self.assertEqual(joined["quantization"], "g3")
            self.assertEqual(joined["dim"], d)
            self.assertEqual(joined["roles"], ["left", "right"])
            with open(out_uri, encoding="ascii") as fh:
                self.assertEqual(fh.read(), joined["ntp_uri"])
            recovered, _ = decode_ntp_uri(joined["ntp_uri"])
            expected_cap, _ = decode_ntp_bytes(
                encode_ntp_bytes(source_cap, bits="g3", compress=True)
            )
            np.testing.assert_allclose(recovered.psi, expected_cap.psi, atol=0.0)

            # binary-zlib output normalizes frame bytes; decoding works.
            out_bin = os.path.join(tmp, "joined.ntp")
            buf = io.StringIO()
            with redirect_stdout(buf):
                cli_main([
                    "fec-join", "--packet", selected[0],
                    "--packet", selected[1], "--packet", selected[2],
                    "--packet", selected[3], "--out", out_bin,
                    "--out-format", "binary-zlib",
                ])
            with open(out_bin, "rb") as fh:
                out_bytes = fh.read()
            self.assertEqual(self._join_frame(selected), out_bytes)
            bin_cap, _ = decode_ntp_bytes(out_bytes)
            np.testing.assert_allclose(bin_cap.psi, recovered.psi, atol=0.0)

            # Corrupt packet 0 (CRC failure); strict join fails, ignore-corrupt
            # skips it and reconstructs from the remaining 6 packets.
            corrupt_path = os.path.join(tmp, "corrupt_000.ntf1")
            damaged = bytearray(expected_packets[0])
            damaged[len(damaged) // 2] ^= 0x01
            with open(corrupt_path, "wb") as fh:
                fh.write(damaged)
            all_paths = [corrupt_path] + split["packets"][1:]
            strict_argv = ["fec-join"]
            for path in all_paths:
                strict_argv.extend(["--packet", path])
            err = io.StringIO()
            with redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
                cli_main(strict_argv)
            self.assertEqual(ctx.exception.code, 2)
            self.assertIn("CRC32", err.getvalue())
            buf = io.StringIO()
            with redirect_stdout(buf):
                cli_main([
                    "fec-join", "--packet", all_paths[0],
                    "--packet", all_paths[1], "--packet", all_paths[2],
                    "--packet", all_paths[3], "--packet", all_paths[4],
                    "--packet", all_paths[5], "--packet", all_paths[6],
                    "--ignore-corrupt",
                ])
            tolerant = json.loads(buf.getvalue())
            self.assertTrue(tolerant["ignore_corrupt"])
            self.assertEqual(tolerant["packet_count"], 7)
            recovered2, _ = decode_ntp_uri(tolerant["ntp_uri"])
            np.testing.assert_allclose(recovered2.psi, recovered.psi, atol=0.0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_grouped_fec_cli_and_mcp_split_roundtrip(self):
        from holoneuralese.cli import (
            fec_split_command,
            main as cli_main,
        )
        from holoneuralese.mcp_server import handle_jsonrpc_request

        d, seed = 128, 27
        _, cb = sample_unitary_codebook(["u", "v"], d, seed)
        cap = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        cap.write_branch("left", cb[0])
        cap.write_branch("right", cb[1])
        source_uri = encode_ntp_uri(cap, bits="g3")
        source_cap, _ = decode_ntp_uri(source_uri)
        expected, _ = decode_ntp_bytes(
            encode_ntp_bytes(source_cap, bits="g3", compress=True)
        )
        tmp = tempfile.mkdtemp(
            prefix="fec_group_cli_",
            dir=os.environ.get("TMPDIR", tempfile.gettempdir()),
        )
        try:
            out_dir = os.path.join(tmp, "groups")
            buf = io.StringIO()
            with redirect_stdout(buf):
                cli_main([
                    "fec-split", "--uri", source_uri,
                    "--k", "8", "--m", "8", "--bits", "g3",
                    "--shards-per-packet", "4", "--out-dir", out_dir,
                ])
            split = json.loads(buf.getvalue())
            self.assertEqual(split["packet_format"], "NTG1")
            self.assertEqual(split["shards_per_packet"], 4)
            self.assertEqual(split["packet_count"], 4)
            self.assertTrue(
                all(path.endswith(".ntg1") for path in split["packets"])
            )
            self.assertTrue(
                all(
                    os.path.getsize(path) == 20 + 4 * split["shard_size"]
                    for path in split["packets"]
                )
            )
            # Three of four groups (12 shards) reconstruct without any fallback.
            keep = split["packets"][1:]
            argv = ["fec-join"]
            for path in keep:
                argv.extend(["--packet", path])
            buf = io.StringIO()
            with redirect_stdout(buf):
                cli_main(argv)
            joined = json.loads(buf.getvalue())
            self.assertEqual(joined["packet_count"], 3)
            self.assertEqual(joined["quantization"], "g3")
            recovered, _ = decode_ntp_uri(joined["ntp_uri"])
            np.testing.assert_allclose(recovered.psi, expected.psi, atol=0.0)

            # Corrupt one group -> strict fails; --ignore-corrupt skips its 4
            # shards and reconstructs from the remaining 12.
            damaged_path = os.path.join(tmp, "damaged.ntg1")
            with open(split["packets"][0], "rb") as fh:
                damaged = bytearray(fh.read())
            damaged[18] ^= 0x01
            with open(damaged_path, "wb") as fh:
                fh.write(damaged)
            all_paths = [damaged_path] + split["packets"][1:]
            argv = ["fec-join"]
            for path in all_paths:
                argv.extend(["--packet", path])
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli_main(argv)
            buf = io.StringIO()
            with redirect_stdout(buf):
                cli_main(argv + ["--ignore-corrupt"])
            tolerant = json.loads(buf.getvalue())
            self.assertTrue(tolerant["ignore_corrupt"])
            recovered2, _ = decode_ntp_uri(tolerant["ntp_uri"])
            np.testing.assert_allclose(recovered2.psi, expected.psi, atol=0.0)

            for bad in (0, 256, True, 2.0, "4"):
                with self.subTest(bad_shards_per_packet=bad), self.assertRaises(ValueError):
                    fec_split_command(
                        source_cap, 8, 8, bits="g3",
                        shards_per_packet=bad, out_dir=out_dir,
                    )

            split_resp = handle_jsonrpc_request({
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "holo_fec_split", "arguments": {
                    "ntp_uri": source_uri, "data_shards": 8,
                    "parity_shards": 8, "bits": "g3",
                    "shards_per_packet": 4,
                }},
            })
            payload = json.loads(split_resp["result"]["content"][0]["text"])
            self.assertEqual(payload["packet_format"], "NTG1")
            self.assertEqual(payload["shards_per_packet"], 4)
            self.assertEqual(payload["packet_count"], 4)
            self.assertTrue(
                all(
                    len(base64.b64decode(p)) == 20 + 4 * payload["shard_size"]
                    for p in payload["packets"]
                )
            )
            join_resp = handle_jsonrpc_request({
                "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": {"name": "holo_fec_join", "arguments": {
                    "packets": payload["packets"][1:],
                }},
            })
            joined_mcp = json.loads(join_resp["result"]["content"][0]["text"])
            self.assertEqual(joined_mcp["quantization"], "g3")
            recovered3, _ = decode_ntp_uri(joined_mcp["ntp_uri"])
            np.testing.assert_allclose(recovered3.psi, expected.psi, atol=0.0)
            for bad in (0, 256, True, "4"):
                resp = handle_jsonrpc_request({
                    "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                    "params": {"name": "holo_fec_split", "arguments": {
                        "ntp_uri": source_uri, "data_shards": 8,
                        "parity_shards": 8, "bits": "g3",
                        "shards_per_packet": bad,
                    }},
                })
                self.assertIn("error", resp)
                self.assertEqual(resp["error"]["code"], -32602)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_plan_fec_options_library_cli_and_mcp(self):
        from holoneuralese.cli import fec_plan_command, main as cli_main
        from holoneuralese.mcp_server import handle_jsonrpc_request

        plan = plan_fec_options(
            637, 8, 8,
            group_sizes=(1, 2, 3, 4, 8),
            mean_packet_loss=0.1, mean_burst_length=4.0,
        )
        self.assertEqual(plan["frame_bytes"], 637)
        self.assertEqual(plan["shard_size"], 80)
        self.assertEqual(plan["total_shards"], 16)
        opts = {item["group_size"]: item for item in plan["options"]}
        self.assertEqual(sorted(opts), [1, 2, 4, 8])  # 3 does not divide 8
        self.assertEqual(opts[1]["packet_format"], "NTF1")
        self.assertEqual(opts[1]["packet_count"], 16)
        self.assertEqual(opts[1]["total_bytes"], 1584)
        self.assertEqual(opts[1]["erasure_tolerance_packets"], 8)
        self.assertEqual(opts[4]["packet_format"], "NTG1")
        self.assertEqual(opts[4]["packet_count"], 4)
        self.assertEqual(opts[4]["total_bytes"], 1360)
        self.assertEqual(opts[4]["erasure_tolerance_packets"], 2)
        self.assertEqual(opts[8]["packet_count"], 2)
        self.assertEqual(opts[8]["total_bytes"], 1320)
        self.assertEqual(opts[8]["erasure_tolerance_packets"], 1)
        self.assertGreater(opts[1]["total_bytes"], opts[4]["total_bytes"])
        self.assertGreater(
            opts[1]["burst_success_probability"],
            opts[4]["burst_success_probability"],
        )
        self.assertAlmostEqual(
            opts[1]["burst_success_probability"], 0.9649, places=4
        )
        self.assertLessEqual(
            opts[4]["burst_success_probability"],
            opts[4]["independent_success_probability"],
        )
        constrained = plan_fec_options(
            637, 8, 8, group_sizes=(1, 4, 8),
            mean_packet_loss=0.1, mean_burst_length=4.0,
            max_packet_bytes=400,
        )
        c_opts = {item["group_size"]: item for item in constrained["options"]}
        self.assertTrue(c_opts[1]["fits_max_packet_bytes"])
        self.assertTrue(c_opts[4]["fits_max_packet_bytes"])
        self.assertFalse(c_opts[8]["fits_max_packet_bytes"])
        self.assertIsNone(c_opts[4]["meets_min_burst_success"])
        self.assertEqual(constrained["eligible_option_count"], 2)
        self.assertEqual(constrained["recommended_group_size"], 4)
        burst_limited = plan_fec_options(
            637, 8, 8, group_sizes=(1, 4, 8),
            mean_packet_loss=0.1, mean_burst_length=4.0,
            min_burst_success=0.94,
        )
        b_opts = {item["group_size"]: item for item in burst_limited["options"]}
        self.assertTrue(b_opts[1]["meets_min_burst_success"])
        self.assertFalse(b_opts[4]["meets_min_burst_success"])
        self.assertEqual(burst_limited["recommended_group_size"], 1)
        none_ok = plan_fec_options(
            637, 8, 8, group_sizes=(1, 4, 8),
            mean_packet_loss=0.1, mean_burst_length=4.0,
            min_burst_success=0.99,
        )
        self.assertIsNone(none_ok["recommended_group_size"])
        self.assertEqual(none_ok["eligible_option_count"], 0)

        for kwargs in (
            {"frame_bytes": 0},
            {"frame_bytes": True},
            {"frame_bytes": 10_000_001},
            {"frame_bytes": 10_000_000, "data_shards": 8, "parity_shards": 8},
            {"data_shards": 0},
            {"parity_shards": 0},
            {"data_shards": 200, "parity_shards": 100},
            {"group_sizes": []},
            {"group_sizes": (3,)},
            {"group_sizes": (0,)},
            {"mean_packet_loss": -0.1},
            {"mean_packet_loss": 1.1},
            {"mean_burst_length": 0.5},
            {"max_packet_bytes": 0},
            {"max_packet_bytes": True},
            {"max_packet_bytes": "400"},
            {"min_burst_success": -0.1},
            {"min_burst_success": 1.1},
            {"min_burst_success": True},
            {"min_burst_success": "0.9"},
            {"min_burst_success": 10**400},
        ):
            args = {"frame_bytes": 637, "data_shards": 8, "parity_shards": 8}
            args.update(kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                plan_fec_options(**args)

        buf = io.StringIO()
        with redirect_stdout(buf):
            cli_main([
                "fec-plan", "--frame-bytes", "637", "--k", "8", "--m", "8",
                "--group-sizes", "1,4,8", "--mean-packet-loss", "0.1",
                "--mean-burst-length", "4",
            ])
        cli_plan = json.loads(buf.getvalue())
        cli_opts = {item["group_size"]: item for item in cli_plan["options"]}
        self.assertEqual(cli_opts[4]["total_bytes"], 1360)
        direct = fec_plan_command(637, 8, 8, group_sizes=(1, 4))
        self.assertEqual(len(direct["options"]), 2)

        resp = handle_jsonrpc_request({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "holo_fec_plan", "arguments": {
                "frame_bytes": 637, "data_shards": 8, "parity_shards": 8,
                "group_sizes": [1, 4, 8], "mean_packet_loss": 0.1,
                "mean_burst_length": 4.0,
            }},
        })
        payload = json.loads(resp["result"]["content"][0]["text"])
        self.assertEqual(
            {item["group_size"]: item["total_bytes"]
             for item in payload["options"]},
            {1: 1584, 4: 1360, 8: 1320},
        )
        constrained_resp = handle_jsonrpc_request({
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {"name": "holo_fec_plan", "arguments": {
                "frame_bytes": 637, "data_shards": 8, "parity_shards": 8,
                "group_sizes": [1, 4, 8], "mean_packet_loss": 0.1,
                "mean_burst_length": 4.0, "max_packet_bytes": 400,
            }},
        })
        constrained_payload = json.loads(
            constrained_resp["result"]["content"][0]["text"]
        )
        self.assertEqual(constrained_payload["recommended_group_size"], 4)

        # Capsule input: derive frame bytes from a capsule URI and expose the
        # same planner in CLI and MCP.
        d, seed = 128, 33
        _, cb = sample_unitary_codebook(["a", "b"], d, seed)
        cap = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        cap.write_branch("left", cb[0])
        cap.write_branch("right", cb[1])
        cap_uri = encode_ntp_uri(cap, bits="g3")
        cap_obj, _ = decode_ntp_uri(cap_uri)
        cap_plan = plan_capsule_fec_options(
            cap_obj, 4, 3, bits="g3", compress=True,
            group_sizes=(1, 2), mean_packet_loss=0.1,
        )
        self.assertEqual(cap_plan["dim"], d)
        self.assertEqual(cap_plan["quantization"], "g3")
        self.assertTrue(cap_plan["compress"])
        self.assertEqual(cap_plan["frame_bytes"], len(encode_ntp_bytes(cap_obj, bits="g3", compress=True)))
        buf = io.StringIO()
        with redirect_stdout(buf):
            cli_main([
                "fec-plan", "--uri", cap_uri, "--bits", "g3",
                "--k", "4", "--m", "3", "--group-sizes", "1,2",
                "--mean-packet-loss", "0.1",
            ])
        cli_cap_plan = json.loads(buf.getvalue())
        self.assertEqual(cli_cap_plan["dim"], d)
        self.assertEqual(cli_cap_plan["quantization"], "g3")
        self.assertEqual(
            cli_cap_plan["frame_bytes"], cap_plan["frame_bytes"]
        )
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli_main([
                "fec-plan", "--frame-bytes", "637", "--uri", cap_uri,
            ])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli_main(["fec-plan"])
        for bad_cli in (
            ["fec-plan", "--frame-bytes", "637", "--bits", "g3"],
            ["fec-plan", "--frame-bytes", "637", "--no-compress"],
        ):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli_main(bad_cli)
        mcp_cap_resp = handle_jsonrpc_request({
            "jsonrpc": "2.0", "id": 5, "method": "tools/call",
            "params": {"name": "holo_fec_plan", "arguments": {
                "ntp_uri": cap_uri, "bits": "g3", "compress": True,
                "data_shards": 4, "parity_shards": 3,
                "group_sizes": [1, 2], "mean_packet_loss": 0.1,
            }},
        })
        mcp_cap_payload = json.loads(
            mcp_cap_resp["result"]["content"][0]["text"]
        )
        self.assertEqual(mcp_cap_payload["dim"], d)
        self.assertEqual(
            mcp_cap_payload["frame_bytes"], cap_plan["frame_bytes"]
        )
        for bad in (
            {"frame_bytes": 637, "ntp_uri": cap_uri},
            {"frame_bytes": 637, "ntp_uri": cap_uri, "bits": "g3"},
            {"frame_bytes": 637, "bits": "g3"},
            {"frame_bytes": 637, "compress": False},
        ):
            bad_plan = handle_jsonrpc_request({
                "jsonrpc": "2.0", "id": 6, "method": "tools/call",
                "params": {"name": "holo_fec_plan", "arguments": bad},
            })
            self.assertIn("error", bad_plan)
        for bad in (
            {"frame_bytes": 0},
            {"frame_bytes": True},
            {"frame_bytes": 637, "data_shards": 8, "parity_shards": 8,
             "group_sizes": [3]},
            {"frame_bytes": 637, "data_shards": 8, "parity_shards": 8,
             "mean_packet_loss": 1.1},
            {"frame_bytes": 637, "data_shards": 8, "parity_shards": 8,
             "mean_burst_length": 0.5},
            {"frame_bytes": 637, "data_shards": 8, "parity_shards": 8,
             "max_packet_bytes": 0},
            {"frame_bytes": 637, "data_shards": 8, "parity_shards": 8,
             "min_burst_success": 1.1},
        ):
            err_resp = handle_jsonrpc_request({
                "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": {"name": "holo_fec_plan", "arguments": bad},
            })
            self.assertIn("error", err_resp)
            self.assertEqual(err_resp["error"]["code"], -32602)
        listing = handle_jsonrpc_request({
            "jsonrpc": "2.0", "id": 3, "method": "tools/list",
        })
        names = {t["name"] for t in listing["result"]["tools"]}
        self.assertEqual(len(names), 20)
        self.assertIn("holo_fec_plan", names)

    def test_inspect_fec_packets_library_cli_and_mcp(self):
        from holoneuralese.cli import fec_inspect_command, main as cli_main
        from holoneuralese.mcp_server import handle_jsonrpc_request

        data = bytes((i * 41 + 3) % 256 for i in range(180))
        shards = encode_fec_shards(
            data, data_shards=8, parity_shards=8, shard_size=25
        )
        singles = shards.packetize()
        grouped = shards.packetize_grouped(4)
        info = inspect_fec_packets(singles[:8])
        self.assertEqual(info["packet_format"], "NTF1")
        self.assertEqual(info["data_shards"], 8)
        self.assertEqual(info["parity_shards"], 8)
        self.assertEqual(info["original_length"], 180)
        self.assertEqual(info["shard_size"], 25)
        self.assertEqual(info["available_shards"], list(range(8)))
        self.assertEqual(info["missing_shards"], list(range(8, 16)))
        self.assertTrue(info["recoverable"])
        self.assertEqual(info["minimum_more_shards"], 0)
        partial = inspect_fec_packets(singles[:7])
        self.assertFalse(partial["recoverable"])
        self.assertEqual(partial["minimum_more_shards"], 1)
        grouped_info = inspect_fec_packets(grouped)
        self.assertEqual(grouped_info["packet_format"], "NTG1")
        self.assertEqual(grouped_info["available_shards"], list(range(16)))
        self.assertTrue(grouped_info["recoverable"])
        mixed_info = inspect_fec_packets([singles[0], *grouped[1:]])
        self.assertEqual(mixed_info["packet_format"], "mixed")
        self.assertEqual(mixed_info["missing_shards"], [1, 2, 3])
        self.assertTrue(mixed_info["recoverable"])

        bad = bytearray(singles[0])
        bad[20] ^= 1
        with self.assertRaises(ValueError):
            inspect_fec_packets([bytes(bad), *singles[1:8]])
        tolerant = inspect_fec_packets(
            [bytes(bad), *singles[1:8]], ignore_corrupt=True
        )
        self.assertEqual(tolerant["corrupt_packets"], 1)
        self.assertEqual(tolerant["valid_packets"], 7)
        self.assertEqual(tolerant["input_packets"], 8)
        self.assertFalse(tolerant["recoverable"])
        with self.assertRaises(ValueError):
            inspect_fec_packets([singles[0], singles[0]])
        for bad_arg in ([], "not-list", [123]):
            with self.assertRaises(ValueError):
                inspect_fec_packets(bad_arg)
        with self.assertRaises(ValueError):
            inspect_fec_packets(singles[:1], ignore_corrupt=1)

        tmp = tempfile.mkdtemp(
            prefix="fec_inspect_",
            dir=os.environ.get("TMPDIR", tempfile.gettempdir()),
        )
        try:
            paths = []
            for idx, packet in enumerate(singles[:8]):
                path = os.path.join(tmp, f"p{idx}.ntf1")
                with open(path, "wb") as fh:
                    fh.write(bytes(bad) if idx == 0 else packet)
                paths.append(path)
            argv = ["fec-inspect"]
            for path in paths:
                argv.extend(["--packet", path])
            buf = io.StringIO()
            with redirect_stdout(buf):
                cli_main(argv + ["--ignore-corrupt"])
            cli_out = json.loads(buf.getvalue())
            self.assertEqual(cli_out["corrupt_packets"], 1)
            self.assertEqual(cli_out["valid_packets"], 7)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli_main(argv)
            direct = fec_inspect_command(paths, ignore_corrupt=True)
            self.assertEqual(direct["available_shard_count"], 7)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

        encoded = [base64.b64encode(p).decode("ascii") for p in singles[:8]]
        encoded[0] = base64.b64encode(bytes(bad)).decode("ascii")
        resp = handle_jsonrpc_request({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "holo_fec_inspect", "arguments": {
                "packets": encoded, "ignore_corrupt": True,
            }},
        })
        payload = json.loads(resp["result"]["content"][0]["text"])
        self.assertEqual(payload["corrupt_packets"], 1)
        self.assertEqual(payload["valid_packets"], 7)
        self.assertFalse(payload["recoverable"])
        strict_resp = handle_jsonrpc_request({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "holo_fec_inspect", "arguments": {
                "packets": encoded,
            }},
        })
        self.assertIn("error", strict_resp)
        for bad_packets in (["not***base64"], [], "not-a-list"):
            err_resp = handle_jsonrpc_request({
                "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": {"name": "holo_fec_inspect", "arguments": {
                    "packets": bad_packets,
                }},
            })
            self.assertIn("error", err_resp)
        listing = handle_jsonrpc_request({
            "jsonrpc": "2.0", "id": 4, "method": "tools/list",
        })
        names = {t["name"] for t in listing["result"]["tools"]}
        self.assertEqual(len(names), 20)
        self.assertIn("holo_fec_inspect", names)

    def _join_frame(self, packet_paths):
        packets = []
        for path in packet_paths:
            with open(path, "rb") as fh:
                packets.append(fh.read())
        return normalize_ntp_bytes(
            decode_fec_packets(packets), compress=True
        )

    def test_fec_mcp_split_join_and_validation(self):
        from holoneuralese.mcp_server import handle_jsonrpc_request

        d, seed = 128, 17
        _, cb = sample_unitary_codebook(["s", "t"], d, seed)
        cap = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        cap.write_branch("alpha", cb[0])
        cap.write_branch("beta", cb[1])
        source_uri = encode_ntp_uri(cap, bits="g3")

        split_resp = handle_jsonrpc_request({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "holo_fec_split", "arguments": {
                "ntp_uri": source_uri, "data_shards": 4, "parity_shards": 3,
                "bits": "g3", "compress": True,
            }},
        })
        split = json.loads(split_resp["result"]["content"][0]["text"])
        self.assertEqual(split["packet_count"], 7)
        self.assertEqual(split["quantization"], "g3")
        self.assertEqual(split["dim"], d)
        self.assertEqual(split["roles"], ["alpha", "beta"])
        packets = split["packets"]
        self.assertEqual(
            split["packet_bytes"],
            sum(len(base64.b64decode(p)) for p in packets),
        )
        self.assertTrue(all(len(base64.b64decode(p)) == split["shard_size"] + 19 for p in packets))

        join_resp = handle_jsonrpc_request({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "holo_fec_join", "arguments": {
                "packets": [packets[i] for i in (1, 2, 4, 6)],
            }},
        })
        joined = json.loads(join_resp["result"]["content"][0]["text"])
        self.assertEqual(joined["quantization"], "g3")
        self.assertEqual(joined["packet_count"], 4)
        self.assertEqual(joined["dim"], d)
        self.assertEqual(joined["roles"], ["alpha", "beta"])
        recovered, _ = decode_ntp_uri(joined["ntp_uri"])
        expected, _ = decode_ntp_bytes(
            encode_ntp_bytes(cap, bits="g3", compress=True)
        )
        # source_uri was decoded/re-encoded by the tool; compare against a
        # second join-encoded expected vector at the quantization fixed point.
        expected2, _ = decode_ntp_bytes(
            encode_ntp_bytes(
                decode_ntp_uri(source_uri)[0], bits="g3", compress=True
            )
        )
        np.testing.assert_allclose(recovered.psi, expected2.psi, atol=0.0)
        self.assertEqual(recovered.manifest_roles, expected.manifest_roles)

        # Corrupted base64 packet: rejected strictly, skipped with ignore_corrupt.
        bad = bytearray(base64.b64decode(packets[0]))
        bad[len(bad) // 2] ^= 0x01
        corrupted_b64 = base64.b64encode(bytes(bad)).decode("ascii")
        corrupt_packets = [corrupted_b64] + packets[1:]
        strict = handle_jsonrpc_request({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "holo_fec_join", "arguments": {
                "packets": corrupt_packets,
            }},
        })
        self.assertIn("error", strict)
        self.assertEqual(strict["error"]["code"], -32602)
        tolerant = handle_jsonrpc_request({
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {"name": "holo_fec_join", "arguments": {
                "packets": corrupt_packets, "ignore_corrupt": True,
            }},
        })
        tolerant_payload = json.loads(tolerant["result"]["content"][0]["text"])
        self.assertTrue(tolerant_payload["ignore_corrupt"])
        recovered3, _ = decode_ntp_uri(tolerant_payload["ntp_uri"])
        np.testing.assert_allclose(recovered3.psi, recovered.psi, atol=0.0)

        # Invalid base64 / too few packets / non-list packets return JSON-RPC errors.
        for bad_args in (
            {"packets": ["not***base64"]},
            {"packets": packets[:3]},
            {"packets": "not-a-list"},
            {"packets": []},
        ):
            resp = handle_jsonrpc_request({
                "jsonrpc": "2.0", "id": 5, "method": "tools/call",
                "params": {"name": "holo_fec_join", "arguments": bad_args},
            })
            self.assertIn("error", resp)
            self.assertEqual(resp["error"]["code"], -32602)

        # tools/list advertises both new tools.
        listing = handle_jsonrpc_request({
            "jsonrpc": "2.0", "id": 6, "method": "tools/list",
        })
        names = {t["name"] for t in listing["result"]["tools"]}
        self.assertEqual(len(names), 20)
        self.assertIn("holo_fec_split", names)
        self.assertIn("holo_fec_join", names)
        self.assertIn("holo_diversity_frames", names)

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
        self.assertEqual(erasure_recovery_probability(4, 2, 0.0), 1.0)
        self.assertEqual(erasure_recovery_probability(4, 2, 1.0), 0.0)
        self.assertAlmostEqual(
            erasure_recovery_probability(4, 2, 0.5), 22.0 / 64.0
        )
        self.assertAlmostEqual(
            erasure_recovery_probability(8, 8, 0.2),
            sum(
                math.comb(16, j) * (0.8 ** j) * (0.2 ** (16 - j))
                for j in range(8, 17)
            ),
        )
        self.assertAlmostEqual(
            burst_loss_success_probability(1, 0, 0.2, 4.0), 0.8
        )
        self.assertEqual(burst_loss_success_probability(4, 4, 0.2, 4.0), 1.0)
        self.assertEqual(burst_loss_success_probability(4, 0, 0.0, 4.0), 1.0)
        self.assertEqual(burst_loss_success_probability(4, 4, 1.0, 4.0), 1.0)
        self.assertEqual(burst_loss_success_probability(4, 0, 1.0, 4.0), 0.0)
        self.assertAlmostEqual(
            burst_loss_success_probability(2, 0, 0.1, 1.0), 0.8
        )
        self.assertLess(
            burst_loss_success_probability(16, 4, 0.2, 8.0),
            burst_loss_success_probability(16, 4, 0.2, 1.0),
        )
        for burst_args in (
            (0, 1, 0.2, 4.0), (2, -1, 0.2, 4.0), (2, True, 0.2, 4.0),
            (2, 1, -0.1, 4.0), (2, 1, 1.1, 4.0), (2, 1, True, 4.0),
            (2, 1, 0.2, 0.5), (2, 1, 0.2, True), (2, 1, 0.2, "4"),
            (2, 1, float("nan"), 4.0), (2, 1, 0.2, float("inf")),
            (2, 1, 10**400, 4.0), (2, 1, 0.2, 10**400),
        ):
            with self.subTest(burst_args=burst_args), self.assertRaises(ValueError):
                burst_loss_success_probability(*burst_args)
        for args in (
            (0, 1, 0.5), (4, 0, 0.5), (200, 100, 0.5),
            (4, 2, -0.1), (4, 2, 1.1), (4, 2, True), (4, 2, "0.5"),
            (4, 2, float("nan")), (4, 2, float("inf")),
            (4, 2, 10**400),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                erasure_recovery_probability(*args)


if __name__ == "__main__":
    unittest.main()
