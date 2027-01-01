import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from holoneuralese import SharedKeyUnitaryCipher, ZeroTrustUnitaryCipher, sample_unitary_vector


class TestKeyedCommitSemantics(unittest.TestCase):
    def test_canonical_class_declares_symmetric_shared_key_scope(self):
        metadata = SharedKeyUnitaryCipher.security_metadata()
        self.assertEqual(
            SharedKeyUnitaryCipher.security_semantics,
            "shared_key_authenticated_keyed_commit_not_zero_knowledge_or_asymmetric",
        )
        self.assertEqual(metadata["uri_scheme"], "ntp1-keyed://")
        self.assertEqual(metadata["legacy_uri_scheme"], "ntp1-zk://")
        self.assertEqual(metadata["key_exchange"], "pre_shared_secret_required")
        self.assertEqual(metadata["authentication"], "HMAC-SHA256-128")
        self.assertTrue(metadata["requires_unique_nonce"])
        self.assertFalse(metadata["provides_zero_knowledge_proof"])
        self.assertFalse(metadata["provides_asymmetric_key_exchange"])
        self.assertFalse(metadata["provides_forward_secrecy"])

    def test_new_uris_use_keyed_scheme_and_legacy_uris_still_decode(self):
        rng = np.random.default_rng(7)
        psi = sample_unitary_vector(64, rng)
        cipher = SharedKeyUnitaryCipher(b"0123456789abcdef0123456789abcdef")
        uri, _ = cipher.seal_uri(psi)
        self.assertTrue(uri.startswith("ntp1-keyed://v1.64."))
        self.assertFalse(uri.startswith("ntp1-zk://"))
        np.testing.assert_allclose(cipher.open_uri(uri), psi, atol=1e-12)

        legacy_uri, _ = cipher.seal_uri(psi, legacy_scheme=True)
        self.assertTrue(legacy_uri.startswith("ntp1-zk://v1.64."))
        np.testing.assert_allclose(cipher.open_uri(legacy_uri), psi, atol=1e-12)

    def test_legacy_class_alias_remains_compatible(self):
        rng = np.random.default_rng(11)
        psi = sample_unitary_vector(32, rng)
        cipher = ZeroTrustUnitaryCipher("super-secret-swarm-master-key-2027")
        uri, _ = cipher.seal_uri(psi)
        self.assertTrue(uri.startswith("ntp1-keyed://v1.32."))
        np.testing.assert_allclose(cipher.open_uri(uri), psi, atol=1e-12)

    def test_malformed_scope_inputs_are_rejected(self):
        cipher = SharedKeyUnitaryCipher(b"0123456789abcdef0123456789abcdef")
        with self.assertRaises(ValueError):
            cipher.seal_uri(np.zeros(3))
        with self.assertRaises(ValueError):
            cipher.seal_uri(np.zeros(8), nonce=b"too-short")
        with self.assertRaises(ValueError):
            SharedKeyUnitaryCipher(1234567890)
        # An integer nonce must not be coerced by bytes(n) into an all-zero
        # nonce, which would silently reuse the same mask across messages.
        with self.assertRaises(ValueError):
            cipher.seal_uri(np.zeros(8), nonce=16)
        with self.assertRaises(ValueError):
            cipher.open_uri("https://example.invalid/capsule")

    def test_docs_do_not_claim_zero_knowledge_or_zero_trust(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        paper = (ROOT / "paper" / "main_holoneuralese.tex").read_text(encoding="utf-8")
        for text in (readme, paper):
            lowered = text.lower()
            self.assertNotIn("zero-trust", lowered)
            self.assertRegex(lowered, r"not\*{0,2}\s+a zero-knowledge proof")
            self.assertIn("pre-shared", lowered)


if __name__ == "__main__":
    unittest.main()
