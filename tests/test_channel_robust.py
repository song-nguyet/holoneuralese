import unittest

import numpy as np

from holoneuralese.channel_robust import winsorize_channel_impulses


class TestChannelRobust(unittest.TestCase):
    def test_clips_sparse_impulse_without_mutating_input(self):
        rng = np.random.default_rng(20300102)
        clean = rng.normal(0, 1, 1024)
        damaged = clean.copy()
        damaged[[17, 811]] += [100.0, -100.0]
        fixed = winsorize_channel_impulses(damaged, 4.0)
        self.assertTrue(np.array_equal(damaged[[17, 811]], [clean[17] + 100, clean[811] - 100]))
        self.assertLess(np.linalg.norm(fixed - clean), np.linalg.norm(damaged - clean))
        self.assertLessEqual(np.max(np.abs(fixed - np.median(fixed))), 5.0)

    def test_rejects_invalid_vectors_and_thresholds(self):
        for vector in (np.zeros((2, 2)), np.array([0.0, np.nan, 0.0, 1.0])):
            with self.assertRaises(ValueError):
                winsorize_channel_impulses(vector)
        with self.assertRaises(ValueError):
            winsorize_channel_impulses(np.ones(8), 0)


if __name__ == "__main__":
    unittest.main()
