"""Documented limit: a bare capsule has NO branch integrity (issue #3).

An attacker who knows a role vector can flip that branch to an arbitrary
value with alpha ~= 1.0 (one branch-weight unit). Integrity requires the
shared-key cipher layer; the bare capsule must never be trusted alone.
"""
import unittest
import numpy as np
from holoneuralese.unitary_hrr import (
    HolographicThoughtCapsule, sample_unitary_codebook, bind, cosine_similarity,
    deterministic_role_vector,
)


class TestBranchIntegrityLimit(unittest.TestCase):
    def test_known_role_flip_with_unit_alpha(self):
        d = 1024
        names = [f"v{i}" for i in range(200)]
        _, cb = sample_unitary_codebook(names, d, namespace_seed=42)
        cap = HolographicThoughtCapsule(dim=d)
        for j in range(16):
            cap.write_branch(f"r{j}", cb[j])
        role = deterministic_role_vector("r0", d)
        # Attacker subtracts the true bound branch and adds a chosen one.
        cap.psi = cap.psi - bind(role, cb[0]) + 1.0 * bind(role, cb[199])
        ranked = cap.decode_against_codebook("r0", names, cb)
        self.assertEqual(ranked[0][0], "v199")


if __name__ == "__main__":
    unittest.main()
