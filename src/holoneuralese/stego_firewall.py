"""Narrowband Fourier-spike auditing and phase-preserving sanitization.

This detector is intentionally scoped: spread-spectrum payloads can resemble benign
capsules and are not claimed to be detected by this module.
"""

from dataclasses import dataclass
import math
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
    """Audit bounded real vectors for narrowband spectral spikes."""

    def __init__(self, max_papr_db: float = 10.8, clamp_sigma_mult: float = 2.6):
        for value, name in (
            (max_papr_db, "max_papr_db"),
            (clamp_sigma_mult, "clamp_sigma_mult"),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be finite and positive")
            try:
                numeric = float(value)
            except (OverflowError, TypeError, ValueError):
                raise ValueError(f"{name} must be finite and positive") from None
            if not math.isfinite(numeric) or numeric <= 0:
                raise ValueError(f"{name} must be finite and positive")
        self.max_papr_db = float(max_papr_db)
        self.clamp_sigma_mult = float(clamp_sigma_mult)

    def audit_and_sanitize(self, psi: np.ndarray, sanitize: bool = True) -> FirewallAuditResult:
        if type(sanitize) is not bool:
            raise ValueError("sanitize must be a bool")
        vec = np.asarray(psi, dtype=np.float64)
        if vec.ndim != 1 or vec.size < 4 or vec.size % 2:
            raise ValueError("psi must be a one-dimensional even vector of length >= 4")
        if not np.all(np.isfinite(vec)):
            raise ValueError("psi must contain only finite values")
        spec = np.fft.rfft(vec)
        power = (np.abs(spec) ** 2) + 1e-15
        geom_mean = float(np.exp(np.mean(np.log(power))))
        arith_mean = float(np.mean(power))
        flatness = geom_mean / arith_mean
        max_p = float(np.max(power))
        max_ratio = max_p / arith_mean
        papr_db = float(10.0 * np.log10(max_ratio))
        detected = papr_db > self.max_papr_db

        med_power = float(np.median(power))
        cap_mag = np.sqrt(med_power) * self.clamp_sigma_mult
        mags = np.abs(spec)
        # Sanitization is only applied when the configured detector fires. This makes
        # clean-pass behavior idempotent and avoids changing legitimate capsules.
        spike_mask = (mags > cap_mag) if detected else np.zeros_like(mags, dtype=bool)
        clamped_count = int(np.sum(spike_mask))
        if sanitize and detected and clamped_count:
            clean_spec = np.where(spike_mask, (spec / np.maximum(mags, 1e-15)) * cap_mag, spec)
            sanitized = np.fft.irfft(clean_spec, n=vec.size)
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
