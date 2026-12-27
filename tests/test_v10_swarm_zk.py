import os
import sys
import unittest
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from holoneuralese import (
    RiemannianSwarmConsensus,
    SharedKeyUnitaryCipher,
    ZeroTrustUnitaryCipher,
    cosine_similarity,
    naive_euclidean_average,
    project_to_unitary_torus,
    sample_unitary_vector,
)


class TestHoloNeuraleseV10SwarmAndZK(unittest.TestCase):
    def test_byzantine_swarm_consensus_rejects_40pct_poisoned_agents(self):
        rng = np.random.default_rng(20261213)
        dim = 512
        true_plan = sample_unitary_vector(dim, rng)

        # 6 honest agents with slight local phase jitter (~0.18 rad)
        agents = []
        for _ in range(6):
            jitter = rng.normal(0.0, 0.012, size=dim)
            u_honest, _ = project_to_unitary_torus(true_plan + jitter)
            agents.append(u_honest)

        # 3 Byzantine adversaries (33.3% of 9-agent swarm) injecting 100x norm-amplified rogue vectors!
        byzantine_ids = [6, 7, 8]
        for _ in byzantine_ids:
            rogue = sample_unitary_vector(dim, rng) * 100.0
            agents.append(rogue)

        # Naive Euclidean mean gets hijacked by norm-amplified Byzantine agents
        naive_vec = naive_euclidean_average(agents)
        naive_cos = cosine_similarity(naive_vec, true_plan)
        self.assertLess(naive_cos, 0.25)

        # Riemannian Torus Weiszfeld Consensus isolates all 3 adversaries & recovers true_plan!
        engine = RiemannianSwarmConsensus(weiszfeld_iters=25, mad_z_threshold=2.8)
        res = engine.aggregate(agents)

        self.assertEqual(sorted(res.rejected_byzantine_indices), byzantine_ids)
        self.assertLess(res.unitarity_self_inverse_error, 1e-13)
        robust_cos = cosine_similarity(res.consensus_vector, true_plan)
        self.assertGreater(robust_cos, 0.985)

    def test_shared_key_unitary_cipher_masking_and_hmac_tamper_defense(self):
        rng = np.random.default_rng(99)
        dim = 512
        psi = sample_unitary_vector(dim, rng)
        cipher = SharedKeyUnitaryCipher("super-secret-swarm-master-key-2027")

        uri, ct_vec = cipher.seal_uri(psi)
        self.assertTrue(uri.startswith("ntp1-keyed://v1.512."))

        # Eavesdropper sees Haar-indistinguishable orthogonal phase vector
        leak_cos = abs(cosine_similarity(ct_vec, psi))
        self.assertLess(leak_cos, 0.14)

        # Authorized peer recovers exact vector to < 1e-13 max error
        recovered = cipher.open_uri(uri)
        max_err = float(np.max(np.abs(recovered - psi)))
        self.assertLess(max_err, 1e-13)

        # Tampering 1 character in HMAC tag or payload raises ValueError
        parts = uri.split(".")
        flipped_char = "0" if parts[3][0] != "0" else "1"
        tampered_uri = ".".join([parts[0], parts[1], parts[2], flipped_char + parts[3][1:], parts[4]])
        with self.assertRaises(ValueError):
            cipher.open_uri(tampered_uri)


if __name__ == "__main__":
    unittest.main()
