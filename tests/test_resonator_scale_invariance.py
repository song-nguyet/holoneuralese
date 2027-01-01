import unittest

import numpy as np

from holoneuralese.unitary_hrr import (
    bind,
    resonator_factorize_3way,
    resonator_factorize_3way_checked,
    sample_unitary_codebook,
)


class TestResonatorScaleInvariance(unittest.TestCase):
    def setUp(self):
        self.d = 512
        _, self.a = sample_unitary_codebook([f"a{i}" for i in range(8)], self.d, 801)
        _, self.b = sample_unitary_codebook([f"b{i}" for i in range(8)], self.d, 802)
        _, self.c = sample_unitary_codebook([f"c{i}" for i in range(8)], self.d, 803)

    def test_confidence_is_invariant_to_composite_scale(self):
        x = bind(bind(self.a[2], self.b[3]), self.c[4])
        results = [resonator_factorize_3way_checked(x * scale, self.a, self.b, self.c)
                   for scale in (1e-8, 1.0, 1e8)]
        self.assertEqual([r["indices"] for r in results], [(2, 3, 4)] * 3)
        self.assertTrue(all(r["confident"] for r in results))
        self.assertLess(max(r["similarity"] for r in results) - min(r["similarity"] for r in results), 1e-10)
        self.assertTrue(all(-1.0 <= r["similarity"] <= 1.0 for r in results))

    def test_random_input_cannot_gain_confidence_by_rescaling(self):
        x = np.random.default_rng(9).normal(size=self.d)
        x /= np.linalg.norm(x)
        results = [resonator_factorize_3way_checked(x * scale, self.a, self.b, self.c)
                   for scale in (1.0, np.sqrt(self.d))]
        self.assertEqual([r["confident"] for r in results], [False, False])
        self.assertLess(max(r["similarity"] for r in results) - min(r["similarity"] for r in results), 1e-10)

    def test_does_not_mutate_codebooks(self):
        copies = (self.a.copy(), self.b.copy(), self.c.copy())
        x = bind(bind(self.a[0], self.b[0]), self.c[0])
        resonator_factorize_3way_checked(x, self.a, self.b, self.c)
        for actual, expected in zip((self.a, self.b, self.c), copies):
            np.testing.assert_array_equal(actual, expected)

    def test_confidence_threshold_is_validated_and_named_as_a_cosine_gate(self):
        x = np.random.default_rng(31).normal(size=self.d)
        for invalid in (-0.01, 1.01, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                resonator_factorize_3way_checked(
                    x, self.a, self.b, self.c, confidence_threshold=invalid
                )
        out = resonator_factorize_3way_checked(
            x, self.a, self.b, self.c, confidence_threshold=0.7
        )
        self.assertEqual(out["confidence_threshold"], 0.7)
        self.assertEqual(
            out["confidence_semantics"],
            "normalized_reconstruction_cosine_threshold_not_probability",
        )
        for bad_iters in (-1, 1.5, True, "12"):
            with self.assertRaises(ValueError):
                resonator_factorize_3way(
                    x, self.a, self.b, self.c, max_iters=bad_iters
                )
        for bad_tol in (-0.01, 1.01, float("nan"), float("inf"), True, "0.98"):
            with self.assertRaises(ValueError):
                resonator_factorize_3way(
                    x, self.a, self.b, self.c, convergence_tol=bad_tol
                )
        for bad_retry in (0, 1, "yes", None):
            with self.assertRaises(ValueError):
                resonator_factorize_3way(
                    x, self.a, self.b, self.c, retry_on_failure=bad_retry
                )


if __name__ == "__main__":
    unittest.main()
