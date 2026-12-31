"""Tests for global explained-energy confidence in joint decoding."""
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


class TestEnergyReport(unittest.TestCase):

    def _cap(self, d=512, k=16, m=64, seed=4):
        rng = np.random.default_rng(seed)
        names = [f"c{i}" for i in range(m)]
        _, cb = sample_unitary_codebook(names, d)
        cap = HolographicThoughtCapsule(dim=d)
        roles = [f"r{i}" for i in range(k)]
        idx = rng.choice(m, k, replace=False)
        for i in range(k):
            cap.write_branch(roles[i], cb[idx[i]], 1.0)
        cap, _ = decode_ntp_uri(encode_ntp_uri(cap))
        return cap, names, cb, roles, idx

    def test_explained_energy_clean_vs_wrong_picks(self):
        cap, names, cb, roles, idx = self._cap()
        good = [names[i] for i in idx]
        bad = [names[(i + 1) % len(names)] for i in idx]
        e_good = cap.explained_energy_fraction(roles, names, cb, good)
        e_bad = cap.explained_energy_fraction(roles, names, cb, bad)
        self.assertAlmostEqual(e_good, 1.0, places=6)
        self.assertLess(e_bad, 0.95)
        self.assertLess(e_bad, e_good - 0.05)

    def test_report_consistent_on_clean_and_noise(self):
        cap, names, cb, roles, idx = self._cap()
        rep = cap.decode_all_residual_report(
            roles, names, cb, min_cosine=0.5, refine_passes=8, energy_tolerance=0.99
        )
        self.assertEqual(set(rep), {
            "decoded", "accepted_roles", "explained_energy_fraction", "globally_consistent"
        })
        self.assertTrue(rep["globally_consistent"])
        self.assertAlmostEqual(rep["explained_energy_fraction"], 1.0, places=4)
        self.assertEqual(rep["accepted_roles"], roles)

        noise = HolographicThoughtCapsule(dim=512)
        noise.psi = np.random.default_rng(9).normal(size=512)
        rep_n = noise.decode_all_residual_report(
            roles, names, cb, min_cosine=0.5, refine_passes=8, energy_tolerance=0.99
        )
        self.assertFalse(rep_n["globally_consistent"])
        self.assertLess(rep_n["explained_energy_fraction"], 0.9)
        self.assertEqual(rep_n["accepted_roles"], [])

    def test_report_reuses_fit_with_same_energy_as_explicit_refit(self):
        cap, names, cb, roles, idx = self._cap()
        for refine in (0, 8):
            rep = cap.decode_all_residual_report(
                roles, names, cb, min_cosine=0.5, refine_passes=refine
            )
            checked = cap.decode_all_residual_checked(
                roles, names, cb, min_cosine=0.5, refine_passes=refine
            )
            chosen = [checked[r]["concept"] for r in roles]
            explicit = cap.explained_energy_fraction(
                roles, names, cb, chosen
            )
            self.assertEqual(rep["decoded"], checked)
            self.assertAlmostEqual(
                rep["explained_energy_fraction"], explicit, places=10
            )
            self.assertEqual(
                rep["accepted_roles"],
                [r for r in roles if checked[r]["accepted"]],
            )

    def test_validation(self):
        cap, names, cb, roles, idx = self._cap()
        good = [names[i] for i in idx]
        with self.assertRaises(ValueError):
            cap.explained_energy_fraction([], names, cb, [])
        with self.assertRaises(ValueError):
            cap.explained_energy_fraction([roles[0], roles[0]], names, cb, good[:2])
        with self.assertRaises(ValueError):
            cap.explained_energy_fraction(roles, names, cb, good[:-1])
        with self.assertRaises(ValueError):
            cap.explained_energy_fraction(roles, names, cb, ["not-a-concept"] + good[1:])
        for bad_tol in (0.0, -0.1, 1.1, float("nan"), True, "0.9"):
            with self.assertRaises(ValueError):
                cap.decode_all_residual_report(roles, names, cb, energy_tolerance=bad_tol)
        # empty roles is accepted by report and yields zero energy
        rep = cap.decode_all_residual_report([], names[:0], np.zeros((0, 512)))
        self.assertEqual(rep["decoded"], {})
        self.assertEqual(rep["explained_energy_fraction"], 0.0)
        self.assertFalse(rep["globally_consistent"])


if __name__ == "__main__":
    unittest.main()
