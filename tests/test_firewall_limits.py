"""Documented limits of the spectral firewall (falsification 2026-12-27, issue #3).

The firewall detects narrowband carriers (PAPR spike). Spread-spectrum
steganography is statistically indistinguishable from a legitimate capsule:
spectral flatness, power kurtosis/variance and PAPR overlap completely at
every tested amplitude, and embedded bits survive sanitization. These tests
pin that limit so the claim cannot silently widen again.
"""
import unittest
import numpy as np
from holoneuralese.stego_firewall import HolographicStegoFirewall
from holoneuralese.unitary_hrr import HolographicThoughtCapsule, sample_unitary_codebook


def make_capsule(rng, d=1024, k=32):
    names = [f"v{i}" for i in range(200)]
    _, cb = sample_unitary_codebook(names, d, namespace_seed=int(rng.integers(1_000_000_000)))
    cap = HolographicThoughtCapsule(dim=d)
    for j in range(k):
        cap.write_branch(f"r{j}", cb[j])
    return cap.psi.copy()


class TestFirewallLimits(unittest.TestCase):
    def test_spread_spectrum_bypasses_detection_and_survives(self):
        rng = np.random.default_rng(20261227)
        fw = HolographicStegoFirewall()
        detected, recovered, total = 0, 0, 0
        for _ in range(30):
            psi = make_capsule(rng)
            codes = rng.standard_normal((32, len(psi)))
            codes /= np.linalg.norm(codes, axis=1, keepdims=True)
            bits = rng.choice([-1, 1], 32)
            amp = 0.05
            stego = psi + amp * np.linalg.norm(psi) * (bits @ codes) / np.sqrt(32)
            audit = fw.audit_and_sanitize(stego)
            detected += int(audit.anomaly_detected)
            resid = audit.sanitized_psi - psi
            est = np.sign(codes @ resid)
            recovered += int(np.sum(est == bits)); total += 32
        # Documented limit: detection ~0%, bit recovery ~100%.
        self.assertLessEqual(detected, 3)
        self.assertGreaterEqual(recovered / total, 0.95)

    def test_narrowband_carrier_is_detected(self):
        rng = np.random.default_rng(7)
        fw = HolographicStegoFirewall()
        psi = make_capsule(rng)
        d = len(psi); t = np.arange(d)
        carrier = 3.0 * np.cos(2 * np.pi * 17 * t / d)
        audit = fw.audit_and_sanitize(psi + carrier)
        self.assertTrue(audit.anomaly_detected)
        self.assertGreater(audit.clamped_bins, 0)

    def test_firewall_input_validation(self):
        for bad in (-1, 0, np.nan, np.inf, True, "10"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                HolographicStegoFirewall(max_papr_db=bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                HolographicStegoFirewall(clamp_sigma_mult=bad)
        fw = HolographicStegoFirewall()
        with self.assertRaises(ValueError):
            fw.audit_and_sanitize(np.ones(8), sanitize="yes")


if __name__ == "__main__":
    unittest.main()
