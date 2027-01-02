import unittest

import numpy as np

from holoneuralese.cca_bridge import CCAHeterogeneousBridge
from holoneuralese.procrustes_bridge import ProcrustesHeterogeneousBridge


class TestBridgeWeightScaling(unittest.TestCase):
    def test_finite_weights_are_invariant_under_global_rescaling(self):
        rng = np.random.default_rng(321)
        x = rng.normal(size=(64, 8))
        y = x[:, ::-1] + 0.1 * rng.normal(size=x.shape)
        w = np.linspace(1.0, 2.0, x.shape[0])
        variants = (
            (ProcrustesHeterogeneousBridge, {}),
            (ProcrustesHeterogeneousBridge, {"center": True, "robust": True}),
            (CCAHeterogeneousBridge, {"rank": 4}),
            (CCAHeterogeneousBridge, {"rank": 4, "robust": True}),
        )
        for bridge_type, kwargs in variants:
            with self.subTest(bridge=bridge_type.__name__, options=kwargs):
                expected = bridge_type.fit(x, y, sample_weight=w, **kwargs)
                for scale in (1e307, 1e-307):
                    with np.errstate(over="raise", invalid="raise", divide="raise"):
                        actual = bridge_type.fit(x, y, sample_weight=w * scale, **kwargs)
                    np.testing.assert_allclose(
                        actual.sender_to_bus(x), expected.sender_to_bus(x), atol=1e-12,
                    )
                    self.assertAlmostEqual(actual.inlier_fraction, expected.inlier_fraction)
                    if isinstance(actual, ProcrustesHeterogeneousBridge):
                        self.assertAlmostEqual(actual.alignment_cosine, expected.alignment_cosine)
                    else:
                        np.testing.assert_allclose(
                            actual.receiver_to_bus(y), expected.receiver_to_bus(y), atol=1e-12,
                        )
                        np.testing.assert_allclose(
                            actual.canonical_correlations, expected.canonical_correlations, atol=1e-12,
                        )
