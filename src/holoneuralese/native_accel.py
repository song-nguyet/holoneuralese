"""
Zero-overhead ctypes FFI Bridge to the Native Rust Radix-2 FFT Core (`libholoneuralese_rs`).

Automatically loads `rust/target/release/libholoneuralese_rs.{so,dylib,dll}` when compiled
(for ~298 us native Radix-2 FFT execution), falling back seamlessly to NumPy RFFT otherwise.
"""

import ctypes
import os
import numpy as np

_RUST_LIB = None


def _try_load_rust_cdylib():
    global _RUST_LIB
    if _RUST_LIB is not None:
        return _RUST_LIB

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    rel_dir = os.path.join(repo_root, "rust", "target", "release")
    for fname in ("libholoneuralese_rs.so", "libholoneuralese_rs.dylib", "holoneuralese_rs.dll"):
        cand = os.path.join(rel_dir, fname)
        if os.path.exists(cand):
            try:
                lib = ctypes.CDLL(cand)
                ptr_f64 = ctypes.POINTER(ctypes.c_double)
                lib.holo_bind_f64.argtypes = [ptr_f64, ptr_f64, ptr_f64, ctypes.c_size_t]
                lib.holo_bind_f64.restype = ctypes.c_int
                lib.holo_unbind_f64.argtypes = [ptr_f64, ptr_f64, ptr_f64, ctypes.c_size_t]
                lib.holo_unbind_f64.restype = ctypes.c_int
                _RUST_LIB = lib
                return _RUST_LIB
            except Exception:
                pass
    return None


def is_rust_ffi_active() -> bool:
    return _try_load_rust_cdylib() is not None


def fast_bind(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Uses compiled Rust Radix-2 FFT FFI if power-of-two & available, else NumPy RFFT."""
    d = u.shape[-1]
    lib = _try_load_rust_cdylib()
    if lib is not None and u.ndim == 1 and v.ndim == 1 and (d & (d - 1) == 0):
        ua = np.ascontiguousarray(u, dtype=np.float64)
        va = np.ascontiguousarray(v, dtype=np.float64)
        out = np.empty(d, dtype=np.float64)
        rc = lib.holo_bind_f64(
            ua.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            va.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            d,
        )
        if rc == 0:
            return out
    return np.fft.irfft(np.fft.rfft(u, n=d) * np.fft.rfft(v, n=d), n=d)


def fast_unbind(role: np.ndarray, composite: np.ndarray) -> np.ndarray:
    """Uses compiled Rust Radix-2 FFT FFI if power-of-two & available, else NumPy RFFT."""
    d = role.shape[-1]
    lib = _try_load_rust_cdylib()
    if lib is not None and role.ndim == 1 and composite.ndim == 1 and (d & (d - 1) == 0):
        ra = np.ascontiguousarray(role, dtype=np.float64)
        ca = np.ascontiguousarray(composite, dtype=np.float64)
        out = np.empty(d, dtype=np.float64)
        rc = lib.holo_unbind_f64(
            ra.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ca.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            d,
        )
        if rc == 0:
            return out
    return np.fft.irfft(np.conj(np.fft.rfft(role, n=d)) * np.fft.rfft(composite, n=d), n=d)
