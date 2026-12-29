"""Tests for robust (trimmed) orthogonal Procrustes and resonator retry."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese.procrustes_bridge import ProcrustesHeterogeneousBridge
from holoneuralese.unitary_hrr import (
    bind,
    resonator_factorize_3way,
    resonator_factorize_3way_checked,
    sample_unitary_codebook,
)


def _norm(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-15)


def _ortho(rng, d):
    q, r = np.linalg.qr(rng.normal(size=(d, d)))
    return q @ np.diag(np.sign(np.diag(r)))


def _cos(a, b, w):
    mapped = _norm(a @ w)
    return float(np.mean(np.sum(mapped * b, axis=1)))


class TestRobustProcrustes(unittest.TestCase):

    def _scenario(self, seed, d=64, n=128, poison=0.2, noise=0.03, n_test=256):
        rng = np.random.default_rng(seed)
        q = _ortho(rng, d)
        a_tr = _norm(rng.normal(size=(n, d)))
        b_tr = _norm(a_tr @ q + noise * rng.normal(size=(n, d)))
        n_bad = int(round(poison * n))
        if n_bad:
            b_tr[:n_bad] = _norm(rng.normal(size=(n_bad, d)))
        a_te = _norm(rng.normal(size=(n_test, d)))
        b_te = _norm(a_te @ q + noise * rng.normal(size=(n_test, d)))
        return a_tr, b_tr, a_te, b_te

    def test_robust_fit_improves_cosine_under_poisoned_anchors(self):
        plain_cos, robust_cos = [], []
        for seed in range(4):
            a_tr, b_tr, a_te, b_te = self._scenario(1000 + seed)
            plain = ProcrustesHeterogeneousBridge.fit(a_tr, b_tr)
            robust = ProcrustesHeterogeneousBridge.fit(a_tr, b_tr, robust=True)
            self.assertFalse(plain.robust)
            self.assertTrue(robust.robust)
            self.assertAlmostEqual(robust.inlier_fraction, 0.75, places=6)
            plain_cos.append(_cos(a_te, b_te, plain.w_ortho))
            robust_cos.append(_cos(a_te, b_te, robust.w_ortho))
        self.assertGreater(np.mean(robust_cos), np.mean(plain_cos) + 0.05)

    def test_robust_fit_reduces_to_plain_on_clean_anchors(self):
        a_tr, b_tr, a_te, b_te = self._scenario(42, poison=0.0)
        plain = ProcrustesHeterogeneousBridge.fit(a_tr, b_tr)
        robust = ProcrustesHeterogeneousBridge.fit(a_tr, b_tr, robust=True)
        self.assertAlmostEqual(
            _cos(a_te, b_te, plain.w_ortho), _cos(a_te, b_te, robust.w_ortho), delta=0.06
        )

    def test_trimming_cannot_drop_below_bus_dimension(self):
        # n == d: keeping d points leaves no room to trim, so inlier fraction is 1
        a_tr, b_tr, _, _ = self._scenario(7, d=64, n=64, poison=0.5)
        bridge = ProcrustesHeterogeneousBridge.fit(a_tr, b_tr, robust=True)
        self.assertEqual(bridge.inlier_fraction, 1.0)

    def test_robust_options_are_validated(self):
        a_tr, b_tr, _, _ = self._scenario(3)
        for bad in (-0.1, 1.0, 1.5, float("nan"), True, "0.25"):
            with self.assertRaises(ValueError):
                ProcrustesHeterogeneousBridge.fit(a_tr, b_tr, robust=True, trim_fraction=bad)
        for bad_iters in (-1, 1.5, True, "4"):
            with self.assertRaises(ValueError):
                ProcrustesHeterogeneousBridge.fit(a_tr, b_tr, robust=True, trim_iters=bad_iters)
        with self.assertRaises(ValueError):
            ProcrustesHeterogeneousBridge.fit(a_tr, b_tr, robust=1)


class TestResonatorRetry(unittest.TestCase):

    def test_retry_default_and_disable_are_consistent_on_easy_case(self):
        d, m = 512, 12
        _, a = sample_unitary_codebook([f"a{i}" for i in range(m)], d, 11)
        _, b = sample_unitary_codebook([f"b{i}" for i in range(m)], d, 12)
        _, c = sample_unitary_codebook([f"c{i}" for i in range(m)], d, 13)
        psi = bind(bind(a[3], b[7]), c[9])
        r1 = resonator_factorize_3way(psi, a, b, c)
        r2 = resonator_factorize_3way(psi, a, b, c, retry_on_failure=False)
        self.assertEqual(r1, r2)
        self.assertEqual(r1[0], (3, 7, 9))
        self.assertTrue(r1[2] >= 0.98)

    def test_retry_rescues_previously_failing_composite(self):
        # This seeded case does not converge under the primary 1.35*std
        # schedule at M=256 but does under the 2.0*std retry (measured).
        d, m = 1024, 256
        _, a = sample_unitary_codebook([f"a{i}" for i in range(m)], d)
        _, b = sample_unitary_codebook([f"b{i}" for i in range(m)], d)
        _, c = sample_unitary_codebook([f"c{i}" for i in range(m)], d)
        idx = (10, 26, 47)
        psi = bind(bind(a[idx[0]], b[idx[1]]), c[idx[2]])
        r_off = resonator_factorize_3way(psi, a, b, c, retry_on_failure=False)
        r_on = resonator_factorize_3way(psi, a, b, c)
        self.assertEqual(r_on[0], idx)
        self.assertGreaterEqual(r_on[2], 0.98)
        self.assertGreater(r_on[1], r_off[1])  # retry added iterations only because first failed
        checked = resonator_factorize_3way_checked(psi, a, b, c)
        self.assertTrue(checked["confident"])
        self.assertEqual(checked["indices"], idx)


if __name__ == "__main__":
    unittest.main()
