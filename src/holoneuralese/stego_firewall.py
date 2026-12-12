"""
Holographic Spectral Firewall: Wiener Spectral Flatness & PAPR Anomaly Detection + Clamping.

Why this works mathematically:
Unitary Fourier-Phase Holographic capsules distribute spectral energy uniformly across
all d/2 + 1 RFFT bins (like spread-spectrum CDMA!). When an adversary injects narrow-band
Fourier steganography or concentrated spectral-tail carriers, Peak-to-Average Power Ratio
(PAPR) spikes and Wiener Spectral Flatness drops sharply.
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class FirewallAuditResult:
    wiener_flatness: float
    papr_db: float
    max_bin_ratio: float
    anomaly_detected: bool
    clamped_bins: int
    sanitized_psi: np.ndarray


class HolographicStegoFirewall:
    """
    Audits and sanitizes Holographic Neuralese capsules in Fourier domain O(d log d).
    Clamps anomalous frequency power spikes back to the theoretical chi-square/Rayleigh
    envelope while strictly preserving complex Fourier phases (so legitimate unitary
    holographic bindings remain readable!).
    """

    def __init__(self, max_papr_db: float = 10.8, clamp_sigma_mult: float = 2.6):
        self.max_papr_db = float(max_papr_db)
        self.clamp_sigma_mult = float(clamp_sigma_mult)

    def audit_and_sanitize(self, psi: np.ndarray, sanitize: bool = True) -> FirewallAuditResult:
        vec = np.asarray(psi, dtype=np.float64)
        d = vec.shape[-1]
        spec = np.fft.rfft(vec, n=d)
        power = (np.abs(spec) ** 2) + 1e-15

        # Wiener Spectral Flatness = GeometricMean(P) / ArithmeticMean(P) in (0, 1]
        geom_mean = float(np.exp(np.mean(np.log(power))))
        arith_mean = float(np.mean(power))
        flatness = geom_mean / arith_mean

        max_p = float(np.max(power))
        max_ratio = max_p / arith_mean
        papr_db = float(10.0 * np.log10(max_ratio))
        detected = papr_db > self.max_papr_db

        # Robust median power estimator (immune to stego carrier spikes)
        med_power = float(np.median(power))
        cap_power = med_power * (self.clamp_sigma_mult ** 2)
        cap_mag = np.sqrt(cap_power)

        mags = np.abs(spec)
        spike_mask = mags > cap_mag
        clamped_count = int(np.sum(spike_mask))

        if sanitize and clamped_count > 0:
            # Phase-preserving spectral magnitude winsorization!
            clean_spec = np.where(spike_mask, (spec / np.maximum(mags, 1e-15)) * cap_mag, spec)
            sanitized = np.fft.irfft(clean_spec, n=d)
        else:
            sanitized = vec.copy()

        return FirewallAuditResult(
            wiener_flatness=round(flatness, 4),
            papr_db=round(papr_db, 3),
            max_bin_ratio=round(max_ratio, 3),
            anomaly_detected=detected,
            clamped_bins=clamped_count,
            sanitized_psi=sanitized,
        )
