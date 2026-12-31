"""Stage-1 gate (roadmap issue #8): branch flip and spread-spectrum
steganography must both fail.

1a. AuthenticatedCapsule HMAC: alpha ~= 1.0 branch flip and any psi edit
    are rejected; per-branch tags bind role to exact sealed value.
1b. Structural projection: reconstruct_from_decoded erases spread-spectrum
    bits to chance (~50%) while preserving Top-1 retrieval. Coordinate
    quantization alone is pinned as insufficient at int4 (honest limit).
"""
import unittest
import numpy as np
from holoneuralese.integrity import (
    project_quantized,
    reconstruct_from_decoded,
    seal_capsule,
    verify_branch,
    verify_capsule,
)
from holoneuralese.unitary_hrr import (
    HolographicThoughtCapsule,
    bind,
    deterministic_role_vector,
    sample_unitary_codebook,
)

KEY = b"stage1-test-shared-key-0123456789"


def make_capsule(rng, d=1024, k=32, codebook=200):
    names = [f"v{i}" for i in range(codebook)]
    _, cb = sample_unitary_codebook(names, d, namespace_seed=int(rng.integers(1_000_000_000)))
    cap = HolographicThoughtCapsule(dim=d)
    values = {}
    for j in range(k):
        cap.write_branch(f"r{j}", cb[j])
        values[f"r{j}"] = cb[j]
    return cap, names, cb, values


class TestBranchMac(unittest.TestCase):
    def test_sealed_capsule_verifies_and_flip_is_rejected(self):
        rng = np.random.default_rng(20261227)
        cap, names, cb, values = make_capsule(rng, k=16)
        sealed = seal_capsule(cap, values, KEY, nonce=b"\x01" * 16)
        self.assertTrue(verify_capsule(sealed, KEY))
        self.assertTrue(verify_branch(sealed, "r0", cb[0], KEY))
        self.assertFalse(verify_branch(sealed, "r0", cb[199], KEY))
        self.assertFalse(verify_capsule(sealed, b"wrong-key"))
        # The documented alpha ~= 1.0 flip (issue #3) must now be rejected.
        role = deterministic_role_vector("r0", cap.dim)
        cap.psi = cap.psi - bind(role, cb[0]) + 1.0 * bind(role, cb[199])
        self.assertFalse(verify_capsule(sealed, KEY))

    def test_single_coordinate_edit_rejected(self):
        rng = np.random.default_rng(3)
        cap, names, cb, values = make_capsule(rng, k=16)
        sealed = seal_capsule(cap, values, KEY, nonce=b"\x02" * 16)
        cap.psi = cap.psi.copy()
        cap.psi[0] += 0.01
        self.assertFalse(verify_capsule(sealed, KEY))


class TestStructuralProjection(unittest.TestCase):
    def _stego_trial(self, rng, amp):
        cap, names, cb, _ = make_capsule(rng)
        psi = cap.psi.copy()
        codes = rng.standard_normal((32, cap.dim))
        codes /= np.linalg.norm(codes, axis=1, keepdims=True)
        bits = rng.choice([-1, 1], 32)
        cap.psi = psi + amp * np.linalg.norm(psi) * (bits @ codes) / np.sqrt(32)
        return cap, names, cb, psi, codes, bits

    def test_reconstruction_erases_spread_spectrum(self):
        rng = np.random.default_rng(20261227)
        for amp in (0.02, 0.05, 0.1, 0.2):
            recovered, total, correct, branches = 0, 0, 0, 0
            for _ in range(10):
                cap, names, cb, psi, codes, bits = self._stego_trial(rng, amp)
                rebuilt, decoded = reconstruct_from_decoded(cap, names, cb)
                est = np.sign(codes @ (rebuilt.psi - psi))
                recovered += int(np.sum(est == bits)); total += 32
                correct += sum(1 for j in range(32) if decoded[f"r{j}"][0] == names[j])
                branches += 32
            # Gate: bit recovery at chance, retrieval preserved.
            self.assertLess(recovered / total, 0.60, f"amp={amp}")
            self.assertGreater(correct / branches, 0.95, f"amp={amp}")

    def test_weight_preserving_reconstruction_option(self):
        from holoneuralese import cosine_similarity
        rng = np.random.default_rng(11)
        d, k, m = 256, 8, 64
        names = [f"wc{i}" for i in range(m)]
        _, cb = sample_unitary_codebook(names, d, 7)
        roles = [f"wr{j}" for j in range(k)]
        ids = rng.choice(m, k, replace=False)
        weights = np.array([-1.0, 0.4, 1.7, -0.6, 0.9, 2.0, 0.2, -1.4])
        cap = HolographicThoughtCapsule(dim=d, namespace_seed=7)
        for j in range(k):
            cap.write_branch(roles[j], cb[int(ids[j])], float(weights[j]))
        old, old_dec = reconstruct_from_decoded(
            cap, names, cb, refine_passes=8
        )
        new, new_dec = reconstruct_from_decoded(
            cap, names, cb, refine_passes=8, fit_amplitudes=True
        )
        self.assertEqual(old_dec, new_dec)
        for j in range(k):
            self.assertEqual(new_dec[roles[j]][0], names[int(ids[j])])
        self.assertLess(
            cosine_similarity(cap.psi, old.psi), 0.5
        )
        self.assertGreater(
            cosine_similarity(cap.psi, new.psi), 0.999999
        )
        self.assertLess(
            float(np.linalg.norm(cap.psi - new.psi)), 1e-7
        )
        with self.assertRaises(ValueError):
            reconstruct_from_decoded(
                cap, names, cb, fit_amplitudes="yes"
            )
        empty = HolographicThoughtCapsule(dim=d, namespace_seed=7)
        rebuilt, decoded = reconstruct_from_decoded(
            empty, names, cb, fit_amplitudes=True
        )
        self.assertEqual(decoded, {})
        self.assertEqual(rebuilt.manifest_roles, [])
        self.assertEqual(float(np.linalg.norm(rebuilt.psi)), 0.0)

    def test_quantization_alone_is_insufficient_at_int4(self):
        # Honest limit pinned: int4 projection does NOT erase the payload.
        rng = np.random.default_rng(20261227)
        recovered, total = 0, 0
        for _ in range(10):
            cap, names, cb, psi, codes, bits = self._stego_trial(rng, 0.05)
            proj = project_quantized(cap.psi, bits=4)
            est = np.sign(codes @ (proj - psi))
            recovered += int(np.sum(est == bits)); total += 32
        self.assertGreater(recovered / total, 0.80)


if __name__ == "__main__":
    unittest.main()
