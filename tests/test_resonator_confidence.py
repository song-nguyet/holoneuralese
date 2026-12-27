import unittest
import numpy as np
from holoneuralese.unitary_hrr import (
    sample_unitary_codebook, bind, resonator_factorize_3way_checked,
)


class TestResonatorConfidence(unittest.TestCase):
    def test_true_composite_is_confident(self):
        d, m = 1024, 50
        _, a = sample_unitary_codebook([f"a{i}" for i in range(m)], d, namespace_seed=1)
        _, b = sample_unitary_codebook([f"b{i}" for i in range(m)], d, namespace_seed=2)
        _, c = sample_unitary_codebook([f"c{i}" for i in range(m)], d, namespace_seed=3)
        psi = bind(bind(a[3], b[7]), c[11])
        out = resonator_factorize_3way_checked(psi, a, b, c)
        self.assertTrue(out["confident"])
        self.assertEqual(out["indices"], (3, 7, 11))

    def test_noise_composite_is_not_confident(self):
        d, m = 1024, 50
        rng = np.random.default_rng(0)
        _, a = sample_unitary_codebook([f"a{i}" for i in range(m)], d, namespace_seed=1)
        _, b = sample_unitary_codebook([f"b{i}" for i in range(m)], d, namespace_seed=2)
        _, c = sample_unitary_codebook([f"c{i}" for i in range(m)], d, namespace_seed=3)
        psi = rng.standard_normal(d); psi /= np.linalg.norm(psi)
        out = resonator_factorize_3way_checked(psi, a, b, c)
        self.assertFalse(out["confident"])


if __name__ == "__main__":
    unittest.main()
