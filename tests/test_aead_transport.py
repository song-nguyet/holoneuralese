import base64
import unittest

from holoneuralese import AEADTransport, ReplayWindow


class TestAEADTransport(unittest.TestCase):
    def setUp(self):
        self.key = bytes(range(32))
        self.transport = AEADTransport(self.key)

    def _flip_ciphertext_byte(self, envelope):
        prefix, nonce, encoded = envelope.rsplit(".", 2)
        ciphertext = bytearray(base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)))
        ciphertext[0] ^= 1
        changed = base64.urlsafe_b64encode(ciphertext).decode("ascii").rstrip("=")
        return f"{prefix}.{nonce}.{changed}"

    def test_round_trip_and_context_authentication(self):
        payload = b"ntp1://opaque-capsule"
        envelope = self.transport.seal_bytes(payload, associated_data=b"session:7")
        self.assertTrue(envelope.startswith("ntp1-aead://v1."))
        self.assertEqual(
            self.transport.open_bytes(envelope, associated_data=b"session:7"), payload
        )
        with self.assertRaisesRegex(ValueError, "authentication failed"):
            self.transport.open_bytes(envelope, associated_data=b"session:8")

    def test_wrong_key_and_ciphertext_edits_fail(self):
        envelope = self.transport.seal_bytes(b"capsule bytes")
        with self.assertRaisesRegex(ValueError, "authentication failed"):
            AEADTransport(b"x" * 32).open_bytes(envelope)
        with self.assertRaisesRegex(ValueError, "authentication failed"):
            self.transport.open_bytes(self._flip_ciphertext_byte(envelope))

    def test_truncated_and_malformed_envelopes_fail_closed(self):
        envelope = self.transport.seal_bytes(b"payload")
        prefix, nonce, encoded = envelope.rsplit(".", 2)
        for malformed in (
            "ntp1-aead://v2." + nonce + "." + encoded,
            f"{prefix}.not-a-nonce.{encoded}",
            f"{prefix}.{nonce}.{encoded[:-3]}",
            envelope[:-10],
        ):
            with self.subTest(malformed=malformed[:48]), self.assertRaises(ValueError):
                self.transport.open_bytes(malformed)

    def test_key_nonce_context_and_size_are_validated(self):
        for key in (b"short", bytearray(32)):
            with self.subTest(key_type=type(key).__name__), self.assertRaises(ValueError):
                AEADTransport(key)
        with self.assertRaises(ValueError):
            self.transport.seal_bytes(b"x", nonce=b"short")
        with self.assertRaises(ValueError):
            self.transport.seal_bytes(b"x", associated_data="visible")
        with self.assertRaises(ValueError):
            self.transport.seal_bytes(b"x" * (4 * 1024 * 1024 + 1))

    def test_capsule_uri_helpers_and_replay_limit_are_explicit(self):
        ntp_uri = "ntp1://example-frame"
        envelope = self.transport.seal_ntp_uri(ntp_uri, associated_data=b"peer-A")
        self.assertEqual(
            self.transport.open_ntp_uri(envelope, associated_data=b"peer-A"), ntp_uri
        )
        # AES-GCM authenticates but does not reject replay; the caller must
        # enforce sequence numbers or a replay window when needed.
        self.assertEqual(self.transport.open_ntp_uri(envelope, associated_data=b"peer-A"), ntp_uri)
        metadata = AEADTransport.security_metadata()
        self.assertFalse(metadata["replay_protection"]["base_envelope"])
        self.assertTrue(metadata["replay_protection"]["sequenced_mode_with_window"])
        self.assertFalse(metadata["replay_protection"]["window_persistent"])

    def test_sequenced_envelope_rejects_replay_and_allows_bounded_reordering(self):
        window = ReplayWindow(window_size=4)
        envelopes = {
            sequence: self.transport.seal_sequenced(
                f"message-{sequence}".encode(), sequence, associated_data=b"peer-A"
            )
            for sequence in (10, 12, 11)
        }
        for sequence in (10, 12, 11):
            payload, received_sequence = self.transport.open_sequenced(
                envelopes[sequence], window, associated_data=b"peer-A"
            )
            self.assertEqual(received_sequence, sequence)
            self.assertEqual(payload, f"message-{sequence}".encode())
        with self.assertRaisesRegex(ValueError, "replayed or out-of-window"):
            self.transport.open_sequenced(
                envelopes[11], window, associated_data=b"peer-A"
            )

        too_old = self.transport.seal_sequenced(b"old", 7, associated_data=b"peer-A")
        with self.assertRaisesRegex(ValueError, "replayed or out-of-window"):
            self.transport.open_sequenced(too_old, window, associated_data=b"peer-A")

    def test_sequence_is_authenticated_before_replay_state_changes(self):
        window = ReplayWindow(window_size=8)
        envelope = self.transport.seal_sequenced(b"payload", 3)
        prefix, seq, nonce, ciphertext = envelope.rsplit(".", 3)
        changed_sequence = f"{prefix}.4.{nonce}.{ciphertext}"
        with self.assertRaisesRegex(ValueError, "authentication failed"):
            self.transport.open_sequenced(changed_sequence, window)
        payload, sequence = self.transport.open_sequenced(envelope, window)
        self.assertEqual((payload, sequence), (b"payload", 3))


if __name__ == "__main__":
    unittest.main()
