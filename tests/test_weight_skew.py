"""Weight-skew robustness: single-role collapses, refined joint decode recovers."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    decode_ntp_uri,
    encode_ntp_uri,
    sample_unitary_codebook,
)

DIM, M = 1024, 256


class TestWeightSkew(unittest.TestCase):

    def _setup(self, k, seed, mode):
        names = [f"c{i}" for i in range(M)]
        _, cb = sample_unitary_codebook(names, DIM)
        roles = [f"r{i}" for i in range(k)]
        rng = np.random.default_rng(seed)
        idx = rng.choice(M, k, replace=False)
        if mode == "loguniform":
            ws = 10.0 ** rng.uniform(-2.0, 0.0, k)
        elif mode == "one_dominant":
            ws = np.full(k, 0.2)
            ws[0] = 10.0
        else:
            raise ValueError(mode)
        cap = HolographicThoughtCapsule(dim=DIM)
        for i in range(k):
            cap.write_branch(roles[i], cb[idx[i]], float(ws[i]))
        cap, _ = decode_ntp_uri(encode_ntp_uri(cap))
        return cap, names, cb, roles, idx

    def test_loguniform_weights_refine_recovers(self):
        k = 64
        cap, names, cb, roles, idx = self._setup(k, 20270203 + 1009 + 37 * 2, "loguniform")
        single = sum(
            cap.decode_against_codebook(roles[i], names, cb)[0][0] == names[idx[i]]
            for i in range(k)
        ) / k
        greedy = cap.decode_all_residual(roles, names, cb)
        refined = cap.decode_all_residual(roles, names, cb, refine_passes=8)
        g_acc = sum(greedy[roles[i]][0] == names[idx[i]] for i in range(k)) / k
        r_acc = sum(refined[roles[i]][0] == names[idx[i]] for i in range(k)) / k
        self.assertLess(single, 0.5)
        self.assertLess(g_acc, 0.9)
        self.assertEqual(r_acc, 1.0)

    def test_one_dominant_branch_refine_recovers(self):
        k = 32
        cap, names, cb, roles, idx = self._setup(k, 20270203 + 37 * 3, "one_dominant")
        single = sum(
            cap.decode_against_codebook(roles[i], names, cb)[0][0] == names[idx[i]]
            for i in range(k)
        ) / k
        refined = cap.decode_all_residual(roles, names, cb, refine_passes=8)
        r_acc = sum(refined[roles[i]][0] == names[idx[i]] for i in range(k)) / k
        self.assertLess(single, 0.2)
        self.assertEqual(r_acc, 1.0)


if __name__ == "__main__":
    unittest.main()
