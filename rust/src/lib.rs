//! Zero-dependency Cooley-Tukey Radix-2 Complex FFT & Unitary Holographic Neuralese Algebra in Rust.

use std::f64::consts::PI;

#[derive(Clone, Copy, Debug)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    #[inline]
    pub fn conj(self) -> Self {
        Self { re: self.re, im: -self.im }
    }
    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

/// In-place Radix-2 Cooley-Tukey FFT (`inverse = false` for forward, `true` for IFFT).
/// `buf.len()` must be a power of 2.
pub fn fft_radix2(buf: &mut [Complex], inverse: bool) {
    let n = buf.len();
    assert!(n.is_power_of_two(), "FFT length must be power of two");

    let mut j = 0_usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    let mut len = 2_usize;
    let sign = if inverse { 1.0 } else { -1.0 };
    while len <= n {
        let half = len >> 1;
        let ang = sign * 2.0 * PI / (len as f64);
        let wlen = Complex::new(ang.cos(), ang.sin());
        for i in (0..n).step_by(len) {
            let mut w = Complex::new(1.0, 0.0);
            for k in 0..half {
                let u = buf[i + k];
                let v = buf[i + k + half].mul(w);
                buf[i + k] = Complex::new(u.re + v.re, u.im + v.im);
                buf[i + k + half] = Complex::new(u.re - v.re, u.im - v.im);
                w = w.mul(wlen);
            }
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f64);
        for c in buf.iter_mut() {
            c.re *= inv_n;
            c.im *= inv_n;
        }
    }
}

/// Real-input forward FFT via a half-size complex FFT (N/2 complex bins, Hermitian-packed).
/// Returns the N/2 + 1 non-redundant bins of a real length-N signal.
pub fn rfft_real(x: &[f64]) -> Vec<Complex> {
    let n = x.len();
    assert!(n >= 4 && n.is_power_of_two(), "N must be a power of two >= 4");
    let m = n / 2;
    let mut z: Vec<Complex> = (0..m)
        .map(|i| Complex::new(x[2 * i], x[2 * i + 1]))
        .collect();
    fft_radix2(&mut z, false);
    let mut out = vec![Complex::new(0.0, 0.0); m + 1];
    for k in 0..=m {
        let i1 = k % m;
        let i2 = (m - (k % m)) % m;
        let z1 = z[i1];
        let z2 = z[i2].conj();
        let e = Complex::new(0.5 * (z1.re + z2.re), 0.5 * (z1.im + z2.im));
        let d = Complex::new(z1.re - z2.re, z1.im - z2.im);
        let o = Complex::new(0.5 * d.im, -0.5 * d.re);
        let ang = -2.0 * PI * (k as f64) / (n as f64);
        let w = Complex::new(ang.cos(), ang.sin());
        let wo = w.mul(o);
        out[k] = Complex::new(e.re + wo.re, e.im + wo.im);
    }
    out
}

/// Inverse real FFT from N/2 + 1 Hermitian half-spectrum bins back to N real samples.
/// Includes the 1/N normalisation, matching the forward real FFT convention.
pub fn irfft_real(spec: &[Complex], n: usize) -> Vec<f64> {
    assert!(n >= 4 && n.is_power_of_two(), "N must be a power of two >= 4");
    let m = n / 2;
    assert_eq!(spec.len(), m + 1, "half-spectrum must have N/2+1 bins");
    let mut z = vec![Complex::new(0.0, 0.0); m];
    for k in 0..m {
        let xk = spec[k];
        let xmk = spec[m - k].conj();
        let e = Complex::new(0.5 * (xk.re + xmk.re), 0.5 * (xk.im + xmk.im));
        let d = Complex::new(0.5 * (xk.re - xmk.re), 0.5 * (xk.im - xmk.im));
        let ang = 2.0 * PI * (k as f64) / (n as f64);
        let wc = Complex::new(ang.cos(), ang.sin());
        let o = wc.mul(d);
        z[k] = Complex::new(e.re - o.im, e.im + o.re);
    }
    fft_radix2(&mut z, true);
    let mut out = vec![0.0; n];
    for i in 0..m {
        out[2 * i] = z[i].re;
        out[2 * i + 1] = z[i].im;
    }
    out
}

/// Deterministically synthesizes a real-valued Unitary Fourier-Phase vector (`|F(u)_k| == 1`, `||u||_2 == 1`).
pub fn unitary_vector(dim: usize, mut seed: u64) -> Vec<f64> {
    assert!(dim.is_power_of_two() && dim >= 4);
    let mut next_u = || -> f64 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 11) as f64) / ((1u64 << 53) as f64)
    };

    // Build the half-spectrum directly and use the real inverse FFT.
    let half = dim / 2;
    let mut spec = vec![Complex::new(0.0, 0.0); half + 1];
    spec[0] = Complex::new(if next_u() < 0.5 { 1.0 } else { -1.0 }, 0.0);
    spec[half] = Complex::new(if next_u() < 0.5 { 1.0 } else { -1.0 }, 0.0);
    for k in 1..half {
        let theta = (next_u() * 2.0 - 1.0) * PI;
        spec[k] = Complex::new(theta.cos(), theta.sin());
    }
    irfft_real(&spec, dim)
}

/// Circular convolution binding `u (*) v` in O(d log d) using real FFTs.
pub fn bind(u: &[f64], v: &[f64]) -> Vec<f64> {
    let n = u.len();
    assert!(n >= 4 && n.is_power_of_two());
    assert_eq!(n, v.len());
    assert!(u.iter().all(|x| x.is_finite()) && v.iter().all(|x| x.is_finite()));
    let fu = rfft_real(u);
    let fv = rfft_real(v);
    let prod: Vec<Complex> = fu.iter().zip(fv.iter()).map(|(&a, &b)| a.mul(b)).collect();
    irfft_real(&prod, n)
}

/// Exact unitary unbinding `role^dagger (*) composite` in O(d log d) using real FFTs.
pub fn unbind(role: &[f64], composite: &[f64]) -> Vec<f64> {
    let n = role.len();
    assert!(n >= 4 && n.is_power_of_two());
    assert_eq!(n, composite.len());
    assert!(role.iter().all(|x| x.is_finite()) && composite.iter().all(|x| x.is_finite()));
    let fr = rfft_real(role);
    let fc = rfft_real(composite);
    let prod: Vec<Complex> = fr.iter().zip(fc.iter()).map(|(&a, &b)| a.conj().mul(b)).collect();
    irfft_real(&prod, n)
}

pub fn cosine(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    if a.is_empty() || !a.iter().all(|x| x.is_finite()) || !b.iter().all(|x| x.is_finite()) {
        return 0.0;
    }
    let mut dot = 0.0;
    let mut na = 0.0;
    let mut nb = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    dot / (na.sqrt() * nb.sqrt() + 1e-15)
}

/// C-ABI FFI entrypoint for Python ctypes zero-dependency acceleration (`holo_bind_f64`).
#[no_mangle]
pub unsafe extern "C" fn holo_bind_f64(
    u_ptr: *const f64,
    v_ptr: *const f64,
    out_ptr: *mut f64,
    dim: usize,
) -> i32 {
    if u_ptr.is_null() || v_ptr.is_null() || out_ptr.is_null() || !dim.is_power_of_two() || dim < 4 {
        return -1;
    }
    let u = std::slice::from_raw_parts(u_ptr, dim);
    let v = std::slice::from_raw_parts(v_ptr, dim);
    let res = bind(u, v);
    let out = std::slice::from_raw_parts_mut(out_ptr, dim);
    out.copy_from_slice(&res);
    0
}

/// C-ABI FFI entrypoint for Python ctypes zero-dependency acceleration (`holo_unbind_f64`).
#[no_mangle]
pub unsafe extern "C" fn holo_unbind_f64(
    role_ptr: *const f64,
    comp_ptr: *const f64,
    out_ptr: *mut f64,
    dim: usize,
) -> i32 {
    if role_ptr.is_null() || comp_ptr.is_null() || out_ptr.is_null() || !dim.is_power_of_two() || dim < 4 {
        return -1;
    }
    let r = std::slice::from_raw_parts(role_ptr, dim);
    let c = std::slice::from_raw_parts(comp_ptr, dim);
    let res = unbind(r, c);
    let out = std::slice::from_raw_parts_mut(out_ptr, dim);
    out.copy_from_slice(&res);
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exact_unitary_inversion_and_superposition() {
        let dim = 2048;
        let r1 = unitary_vector(dim, 1001);
        let v1 = unitary_vector(dim, 2002);
        let r2 = unitary_vector(dim, 3003);
        let v2 = unitary_vector(dim, 4004);

        let b1 = bind(&r1, &v1);
        let rec1 = unbind(&r1, &b1);
        let max_err = rec1.iter().zip(v1.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
        assert!(max_err < 1e-13, "Self-inversion error too large: {max_err}");

        let psi: Vec<f64> = b1.iter().zip(bind(&r2, &v2).iter()).map(|(x, y)| x + y).collect();
        let q1 = unbind(&r1, &psi);
        assert!(cosine(&q1, &v1) > 0.68);
    }

    #[test]
    fn test_real_fft_roundtrip_and_naive_dft_bins() {
        for &n in &[4usize, 8, 16, 64, 1024] {
            let x: Vec<f64> = (0..n)
                .map(|i| ((i as f64) * 0.37).sin() + 0.05 * (i as f64) - 3.0)
                .collect();
            let spec = rfft_real(&x);
            assert_eq!(spec.len(), n / 2 + 1);
            let y = irfft_real(&spec, n);
            let max_err = y.iter().zip(x.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
            assert!(max_err < 1e-9, "rfft/irfft roundtrip error {max_err} at n={n}");
            for &k in &[0usize, 1, n / 4, n / 2] {
                let mut re = 0.0_f64;
                let mut im = 0.0_f64;
                for (j, &xj) in x.iter().enumerate() {
                    let ang = -2.0 * PI * ((k * j) as f64) / (n as f64);
                    re += xj * ang.cos();
                    im += xj * ang.sin();
                }
                assert!((spec[k].re - re).abs() < 1e-9 && (spec[k].im - im).abs() < 1e-9,
                    "bin {k} mismatch at n={n}: {:?} vs ({re},{im})", spec[k]);
            }
        }
    }

    #[test]
    fn test_bind_is_commutative_and_norm_preserving() {
        let dim = 256;
        let r = unitary_vector(dim, 7);
        let v = unitary_vector(dim, 11);
        let b1 = bind(&r, &v);
        let b2 = bind(&v, &r);
        let comm_err = b1.iter().zip(b2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
        assert!(comm_err < 1e-12);
        let nv = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let nb = b1.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!((nv - nb).abs() < 1e-12);
        let rec = unbind(&r, &b1);
        let err = rec.iter().zip(v.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
        assert!(err < 1e-12);
    }
}
