import os
import sys
import unittest
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from holoneuralese.heterogeneous_torus_bus import UniversalTorusBus
from holoneuralese.unitary_hrr import cosine_similarity, sample_unitary_vector


class TestV20UniversalTorusBus(unittest.TestCase):
    def test_cross_family_896_and_576_byzantine_consensus_on_1024_bus(self):
        rng = np.random.default_rng(20261214)
        bus_dim = 256
        n_anchors = 280
        bus_anchors = np.vstack([sample_unitary_vector(bus_dim, rng) for _ in range(n_anchors)])

        # Simulate Qwen-like (224-D) and SmolLM2-like (192-D) rotated subspaces
        q_qwen, _ = np.linalg.qr(rng.normal(size=(bus_dim, 224)))
        q_smol, _ = np.linalg.qr(rng.normal(size=(bus_dim, 192)))
        qwen_anchors = bus_anchors @ q_qwen
        smol_anchors = bus_anchors @ q_smol

        bus = UniversalTorusBus(bus_dim=bus_dim)
        c1 = bus.register_model_family("qwen2.5", qwen_anchors[:260], bus_anchors[:260])
        c2 = bus.register_model_family("smollm2", smol_anchors[:260], bus_anchors[:260])
        self.assertGreater(c1, 0.88)
        self.assertGreater(c2, 0.82)

        # Unseen held-out concept #265 discussed by 3 Qwen agents + 3 SmolLM2 agents + 2 Byzantine attackers!
        target_bus = bus_anchors[265]
        h_qwen = qwen_anchors[265]
        h_smol = smol_anchors[265]

        packets = [
            ("qwen2.5", h_qwen + rng.normal(0, 0.005, 224)),
            ("qwen2.5", h_qwen + rng.normal(0, 0.005, 224)),
            ("qwen2.5", h_qwen + rng.normal(0, 0.005, 224)),
            ("smollm2", h_smol + rng.normal(0, 0.005, 192)),
            ("smollm2", h_smol + rng.normal(0, 0.005, 192)),
            ("smollm2", h_smol + rng.normal(0, 0.005, 192)),
            ("qwen2.5", rng.normal(0, 40.0, 224)),  # Byzantine rogue Qwen!
            ("smollm2", rng.normal(0, 40.0, 192)),  # Byzantine rogue SmolLM2!
        ]

        res = bus.heterogeneous_byzantine_consensus(packets)
        self.assertEqual(sorted(res.rejected_byzantine_indices), [6, 7])
        self.assertLess(res.unitarity_self_inverse_error, 1e-13)
        self.assertGreater(cosine_similarity(res.consensus_vector, target_bus), 0.85)


if __name__ == "__main__":
    unittest.main()
