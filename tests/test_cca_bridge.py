"""Tests for the regularized rank-truncated CCA bridge."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import CCAHeterogeneousBridge, ProcrustesHeterogeneousBridge


def _normalize(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-15)


def _ortho(rng, d):
    q, r = np.linalg.qr(rng.normal(size=(d, d)))
    return q @ np.diag(np.sign(np.diag(r)))


class TestCCABridge(unittest.TestCase):

    def _nuisance_scenario(
        self, seed, d=48, n=128, rank=16, n_test=256, poison=0.0
    ):
        rng = np.random.default_rng(seed)
        q = _ortho(rng, d)
        latent = rng.normal(size=(n, rank))
        a_raw = np.zeros((n, d))
        b_raw = np.zeros((n, d))
        a_raw[:, :rank] = latent
        b_raw[:, :rank] = latent
        a_raw[:, rank:] = 0.2 * rng.normal(size=(n, d - rank))
        b_raw[:, rank:] = 1.0 * rng.normal(size=(n, d - rank))
        n_bad = int(round(poison * n))
        if n_bad:
            b_raw[:n_bad] = rng.normal(size=(n_bad, d))
        a = _normalize(a_raw)
        b = _normalize(b_raw @ q)
        latent_test = rng.normal(size=(n_test, rank))
        a_test_raw = np.zeros((n_test, d))
        b_test_raw = np.zeros((n_test, d))
        a_test_raw[:, :rank] = latent_test
        b_test_raw[:, :rank] = latent_test
        a_test_raw[:, rank:] = 0.2 * rng.normal(size=(n_test, d - rank))
        b_test_raw[:, rank:] = 1.0 * rng.normal(size=(n_test, d - rank))
        a_test = _normalize(a_test_raw)
        b_test = _normalize(b_test_raw @ q)
        return a, b, a_test, b_test, n_bad

    @staticmethod
    def _cca_cosine(bridge, a_test, b_test):
        sender = bridge.sender_to_bus(a_test)
        receiver = bridge.receiver_to_bus(b_test)
        return float(np.mean(np.sum(sender * receiver, axis=1)))

    def test_rank_subspace_beats_centered_procrustes_under_nuisance(self):
        procrustes_scores, cca_scores = [], []
        for seed in range(3):
            a, b, a_test, b_test, _ = self._nuisance_scenario(
                4100 + seed
            )
            probe = ProcrustesHeterogeneousBridge.fit(a, b, center=True)
            predicted = probe.bus_to_receiver(probe.sender_to_bus(a_test))
            procrustes_scores.append(
                float(np.mean(np.sum(predicted * b_test, axis=1)))
            )
            bridge = CCAHeterogeneousBridge.fit(a, b, rank=16)
            self.assertEqual(bridge.rank, 16)
            self.assertEqual(bridge.d_sender, 48)
            self.assertEqual(bridge.d_receiver, 48)
            self.assertEqual(bridge.d_bus, 48)
            self.assertEqual(bridge.source_basis.shape, (48, 16))
            self.assertEqual(bridge.target_basis.shape, (48, 16))
            self.assertEqual(
                bridge.canonical_correlations.shape, (bridge.d_bus,)
            )
            self.assertGreater(
                float(bridge.canonical_correlations[0]), 0.5
            )
            sender = bridge.sender_to_bus(a_test)
            receiver = bridge.receiver_to_bus(b_test)
            self.assertTrue(np.allclose(
                np.linalg.norm(sender, axis=1), 1.0, atol=1e-9
            ))
            self.assertTrue(np.allclose(
                np.linalg.norm(receiver, axis=1), 1.0, atol=1e-9
            ))
            self.assertTrue(np.all(sender[:, 16:] == 0.0))
            self.assertTrue(np.all(receiver[:, 16:] == 0.0))
            # Single-vector calls return the same 1-D bus vector.
            np.testing.assert_allclose(
                bridge.sender_to_bus(a_test[0]), sender[0], atol=1e-12
            )
            np.testing.assert_allclose(
                bridge.receiver_to_bus(b_test[0]), receiver[0], atol=1e-12
            )
            cca_scores.append(
                float(np.mean(np.sum(sender * receiver, axis=1)))
            )
        self.assertGreater(
            float(np.mean(cca_scores)),
            float(np.mean(procrustes_scores)) + 0.2,
        )

    def test_uniform_weights_match_unweighted_and_oracle_weights_help(self):
        a, b, a_test, b_test, _ = self._nuisance_scenario(
            5150, d=64, n=128, poison=0.0
        )
        plain = CCAHeterogeneousBridge.fit(a, b, rank=16)
        uniform = CCAHeterogeneousBridge.fit(
            a, b, rank=16, sample_weight=np.ones(len(a))
        )
        np.testing.assert_allclose(
            plain.sender_to_bus(a_test), uniform.sender_to_bus(a_test),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            plain.receiver_to_bus(b_test), uniform.receiver_to_bus(b_test),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            plain.canonical_correlations,
            uniform.canonical_correlations, atol=1e-12,
        )

        a, b, a_test, b_test, n_bad = self._nuisance_scenario(
            777, d=64, n=128, poison=0.2
        )
        weights = np.ones(len(a))
        weights[:n_bad] = 0.05
        unweighted = CCAHeterogeneousBridge.fit(a, b, rank=16)
        weighted = CCAHeterogeneousBridge.fit(
            a, b, rank=16, sample_weight=weights
        )
        self.assertGreater(
            self._cca_cosine(weighted, a_test, b_test),
            self._cca_cosine(unweighted, a_test, b_test) + 0.05,
        )

    def test_robust_trimming_recovers_poisoned_anchors(self):
        plain_scores, robust_scores = [], []
        for seed in range(2):
            a, b, a_test, b_test, _ = self._nuisance_scenario(
                900 + seed, d=64, n=128, poison=0.2
            )
            plain = CCAHeterogeneousBridge.fit(a, b, rank=16)
            robust = CCAHeterogeneousBridge.fit(
                a, b, rank=16, robust=True
            )
            self.assertFalse(plain.robust)
            self.assertTrue(robust.robust)
            self.assertEqual(plain.inlier_fraction, 1.0)
            self.assertAlmostEqual(robust.inlier_fraction, 0.75, places=6)
            plain_scores.append(self._cca_cosine(plain, a_test, b_test))
            robust_scores.append(self._cca_cosine(robust, a_test, b_test))
        self.assertGreater(
            float(np.mean(robust_scores)),
            float(np.mean(plain_scores)) + 0.1,
        )

        # Disabling trimming leaves the fit unchanged; trimming cannot drop
        # below rank anchors.
        a, b, a_test, b_test, _ = self._nuisance_scenario(333, d=48, n=64)
        plain = CCAHeterogeneousBridge.fit(a, b, rank=16)
        for options in (
            {"trim_fraction": 0.0},
            {"trim_iters": 0},
            {"trim_fraction": 0.0, "trim_iters": 0},
        ):
            unchanged = CCAHeterogeneousBridge.fit(
                a, b, rank=16, robust=True, **options
            )
            self.assertEqual(unchanged.inlier_fraction, 1.0)
            np.testing.assert_allclose(
                plain.sender_to_bus(a_test),
                unchanged.sender_to_bus(a_test), atol=1e-12,
            )
        tiny = self._nuisance_scenario(334, d=48, n=16, n_test=32)
        constrained = CCAHeterogeneousBridge.fit(
            tiny[0], tiny[1], rank=16, robust=True
        )
        self.assertEqual(constrained.inlier_fraction, 1.0)

    def test_validation_and_unfitted_errors(self):
        rng = np.random.default_rng(12)
        a = rng.normal(size=(16, 6))
        b = rng.normal(size=(16, 8))
        # Default bus is max input dim rounded up to even; default rank is
        # min(n, d_sender, d_receiver).
        bridge = CCAHeterogeneousBridge.fit(a, b)
        self.assertEqual(bridge.d_bus, 8)
        self.assertEqual(bridge.rank, 6)
        self.assertEqual(bridge.source_basis.shape, (8, 6))
        odd = CCAHeterogeneousBridge.fit(
            rng.normal(size=(16, 5)), rng.normal(size=(16, 7)), d_bus=7
        )
        self.assertEqual(odd.d_bus, 8)
        self.assertEqual(odd.rank, 5)

        unfitted = CCAHeterogeneousBridge(
            d_sender=6, d_receiver=8, d_bus=8, rank=4
        )
        with self.assertRaises(ValueError):
            unfitted.sender_to_bus(a[0])
        with self.assertRaises(ValueError):
            unfitted.receiver_to_bus(b[0])
        with self.assertRaises(ValueError):
            bridge.sender_to_bus(rng.normal(size=5))
        with self.assertRaises(ValueError):
            bridge.receiver_to_bus(rng.normal(size=7))
        bad_input = a[0].copy()
        bad_input[0] = np.nan
        with self.assertRaises(ValueError):
            bridge.sender_to_bus(bad_input)
        with self.assertRaises(ValueError):
            bridge.sender_to_bus(np.ones((2, 2, 6)))

        for bad_a, bad_b in (
            (np.empty((0, 6)), np.empty((0, 8))),
            (a[0], b[0]),
            (a[:4], b[:5]),
            (np.concatenate([a[:-1], np.full((1, 6), np.nan)]), b),
            (a, np.concatenate([b[:-1], np.full((1, 8), np.inf)])),
            (np.empty((4, 0)), np.empty((4, 3))),
        ):
            with self.subTest(bad_a=bad_a.shape, bad_b=bad_b.shape):
                with self.assertRaises(ValueError):
                    CCAHeterogeneousBridge.fit(bad_a, bad_b)

        for bad_d_bus in (0, -2, True, 7.0):
            with self.assertRaises(ValueError):
                CCAHeterogeneousBridge.fit(a, b, d_bus=bad_d_bus)
        with self.assertRaises(ValueError):
            CCAHeterogeneousBridge.fit(a, b, d_bus=6)
        with self.assertRaises(ValueError):
            CCAHeterogeneousBridge.fit(
                rng.normal(size=(16, 9)), b, d_bus=8
            )
        for bad_rank in (0, -1, 7, True, 2.0, "2"):
            with self.assertRaises(ValueError):
                CCAHeterogeneousBridge.fit(a, b, rank=bad_rank)
        for bad_shrinkage in (-0.1, np.nan, np.inf, True, "x"):
            with self.assertRaises(ValueError):
                CCAHeterogeneousBridge.fit(
                    a, b, shrinkage=bad_shrinkage
                )
        for bad_robust in (1, 0, "yes", None):
            with self.assertRaises(ValueError):
                CCAHeterogeneousBridge.fit(a, b, robust=bad_robust)
        for bad_trim in (-0.1, 1.0, 1.5, np.nan, np.inf, True, "x"):
            with self.assertRaises(ValueError):
                CCAHeterogeneousBridge.fit(
                    a, b, robust=True, trim_fraction=bad_trim
                )
        for bad_iters in (-1, True, 1.0, "2"):
            with self.assertRaises(ValueError):
                CCAHeterogeneousBridge.fit(
                    a, b, robust=True, trim_iters=bad_iters
                )
        n = len(a)
        for bad_weights in (
            np.ones(n - 1), np.zeros(n), np.r_[1.0, -1.0, np.ones(n - 2)],
            np.r_[1.0, np.nan, np.ones(n - 2)],
            np.r_[1.0, np.inf, np.ones(n - 2)],
            True, "all", [1.0] * (n - 1),
        ):
            with self.subTest(bad_weights=bad_weights), \
                    self.assertRaises(ValueError):
                CCAHeterogeneousBridge.fit(
                    a, b, sample_weight=bad_weights
                )
        constant = np.tile(np.eye(6)[0], (8, 1))
        # Repeating one normalized row gives zero variance and a clear error.
        with self.assertRaises(ValueError):
            CCAHeterogeneousBridge.fit(constant, rng.normal(size=(8, 4)))


if __name__ == "__main__":
    unittest.main()
