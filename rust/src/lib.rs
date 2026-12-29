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

/// Deterministically synthesizes a real-valued Unitary Fourier-Phase vector (`|F(u)_k| == 1`, `||u||_2 == 1`).
pub fn unitary_vector(dim: usize, mut seed: u64) -> Vec<f64> {
    assert!(dim.is_power_of_two() && dim >= 4);
    let mut next_u = || -> f64 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 11) as f64) / ((1u64 << 53) as f64)
    };

    let mut spec = vec![Complex::new(0.0, 0.0); dim];
    spec[0] = Complex::new(if next_u() < 0.5 { 1.0 } else { -1.0 }, 0.0);
    spec[dim / 2] = Complex::new(if next_u() < 0.5 { 1.0 } else { -1.0 }, 0.0);
    for k in 1..(dim / 2) {
        let theta = (next_u() * 2.0 - 1.0) * PI;
        let c = Complex::new(theta.cos(), theta.sin());
        spec[k] = c;
        spec[dim - k] = c.conj();
    }
    fft_radix2(&mut spec, true);
    spec.into_iter().map(|c| c.re).collect()
}

/// Circular convolution binding `u (*) v` in O(d log d).
pub fn bind(u: &[f64], v: &[f64]) -> Vec<f64> {
    let n = u.len();
    assert!(n >= 4 && n.is_power_of_two());
    assert_eq!(n, v.len());
    assert!(u.iter().all(|x| x.is_finite()) && v.iter().all(|x| x.is_finite()));
    let mut fu: Vec<Complex> = u.iter().map(|&x| Complex::new(x, 0.0)).collect();
    let mut fv: Vec<Complex> = v.iter().map(|&x| Complex::new(x, 0.0)).collect();
    fft_radix2(&mut fu, false);
    fft_radix2(&mut fv, false);
    for i in 0..n {
        fu[i] = fu[i].mul(fv[i]);
    }
    fft_radix2(&mut fu, true);
    fu.into_iter().map(|c| c.re).collect()
}

/// Exact unitary unbinding `role^dagger (*) composite` in O(d log d).
pub fn unbind(role: &[f64], composite: &[f64]) -> Vec<f64> {
    let n = role.len();
    assert!(n >= 4 && n.is_power_of_two());
    assert_eq!(n, composite.len());
    assert!(role.iter().all(|x| x.is_finite()) && composite.iter().all(|x| x.is_finite()));
    let mut fr: Vec<Complex> = role.iter().map(|&x| Complex::new(x, 0.0)).collect();
    let mut fc: Vec<Complex> = composite.iter().map(|&x| Complex::new(x, 0.0)).collect();
    fft_radix2(&mut fr, false);
    fft_radix2(&mut fc, false);
    for i in 0..n {
        fc[i] = fr[i].conj().mul(fc[i]);
    }
    fft_radix2(&mut fc, true);
    fc.into_iter().map(|c| c.re).collect()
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
}
