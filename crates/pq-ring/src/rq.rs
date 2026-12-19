//! Protocol ring $R_p = \mathbb{Z}_p[X] / (X^{64} + 1)$ with $p = 2^{64} - 59$.
//!
//! Ring multiplication uses a 3-prime 31-bit negacyclic NTT exact integer
//! convolution ($q_0 = 2147483137, q_1 = 2147479937, q_2 = 2147479681$,
//! $Q = q_0 q_1 q_2 \approx 2^{93.0}$) with:
//! - Direct single-pass path when one operand has centered $\| \cdot \|_\infty \le 2^{20}$
//! - Automatic 32-bit limb-split (2-NTT when $|b| < 2^{31}$, 3-NTT Karatsuba when
//!   both operands have limbs $> 2^{31}$) whenever $\| \cdot \|_\infty > 2^{20}$,
//!   reconstructed via Garner CRT in `i128` and reduced once mod $p$.

use core::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use serde::{Deserialize, Serialize};

use crate::fp64::Fp64;
use crate::ntt::{
    self, garner_crt_signed, ntt_forward, ntt_inverse_mont, pointwise_mont_mul, N, TABLES,
};

/// Degree of $R_p = \mathbb{Z}_p[X]/(X^{64} + 1)$.
pub const RING_DIM: usize = N;

/// Threshold $\|b\|_\infty \le 2^{20}$ for single-pass 3-prime 31-bit NTT exact integer convolution.
pub const SINGLE_PASS_LINF_THRESHOLD: u64 = 1u64 << 20;

#[repr(C, align(64))]
#[derive(Copy, Clone)]
struct AlignedNttBuf([u32; N]);

impl AlignedNttBuf {
    #[inline(always)]
    const fn zero() -> Self {
        Self([0u32; N])
    }
}

/// Element of $R_p = \mathbb{Z}_p[X] / (X^{64} + 1)$ with coefficients in $[0, p)$.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[repr(C, align(64))]
pub struct Rq {
    pub coeffs: [Fp64; N],
}

impl Default for Rq {
    fn default() -> Self {
        Self::ZERO
    }
}

impl Serialize for Rq {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.coeffs.as_slice().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Rq {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct RqVisitor;
        impl<'de> serde::de::Visitor<'de> for RqVisitor {
            type Value = Rq;
            fn expecting(&self, formatter: &mut core::fmt::Formatter) -> core::fmt::Result {
                formatter.write_str("a sequence of 64 Fp64 coefficients")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut coeffs = [Fp64::ZERO; N];
                for (i, slot) in coeffs.iter_mut().enumerate() {
                    *slot = seq
                        .next_element()?
                        .ok_or_else(|| serde::de::Error::invalid_length(i, &self))?;
                }
                Ok(Rq { coeffs })
            }
        }
        deserializer.deserialize_seq(RqVisitor)
    }
}

#[inline(always)]
const fn reduce_i64_mod_q(x: i64, q: u32) -> u32 {
    let rem = x % (q as i64);
    let is_neg = ((rem >> 63) & 1) as u32;
    let mask = 0u32.wrapping_sub(is_neg);
    (rem as i32 as u32).wrapping_add(q & mask)
}

#[inline(always)]
const fn reduce_u64_mod_q(x: u64, q: u32) -> u32 {
    (x % (q as u64)) as u32
}

#[inline(always)]
fn centered_abs_max(centered: &[i64; N]) -> u64 {
    let mut m = 0u64;
    let mut i = 0;
    while i < N {
        let abs = centered[i].unsigned_abs();
        let gt = (abs > m) as u64;
        let mask = 0u64.wrapping_sub(gt);
        m = (abs & mask) | (m & !mask);
        i += 1;
    }
    m
}

impl Rq {
    pub const ZERO: Self = Self {
        coeffs: [Fp64::ZERO; N],
    };

    pub const ONE: Self = {
        let mut coeffs = [Fp64::ZERO; N];
        coeffs[0] = Fp64::ONE;
        Self { coeffs }
    };

    #[inline(always)]
    pub const fn from_coeffs(coeffs: [Fp64; N]) -> Self {
        Self { coeffs }
    }

    #[inline(always)]
    pub const fn from_u64_array(raw: [u64; N]) -> Self {
        let mut coeffs = [Fp64::ZERO; N];
        let mut i = 0;
        while i < N {
            coeffs[i] = Fp64::from_u64(raw[i]);
            i += 1;
        }
        Self { coeffs }
    }

    pub fn from_i64_array(raw: &[i64; N]) -> Self {
        let mut coeffs = [Fp64::ZERO; N];
        let mut i = 0;
        while i < N {
            coeffs[i] = Fp64::from_i64(raw[i]);
            i += 1;
        }
        Self { coeffs }
    }

    #[inline]
    pub fn add(&self, rhs: &Self) -> Self {
        let mut out = [Fp64::ZERO; N];
        let mut i = 0;
        while i < N {
            out[i] = self.coeffs[i].add(rhs.coeffs[i]);
            i += 1;
        }
        Self { coeffs: out }
    }

    #[inline]
    pub fn sub(&self, rhs: &Self) -> Self {
        let mut out = [Fp64::ZERO; N];
        let mut i = 0;
        while i < N {
            out[i] = self.coeffs[i].sub(rhs.coeffs[i]);
            i += 1;
        }
        Self { coeffs: out }
    }

    #[inline]
    pub fn neg(&self) -> Self {
        let mut out = [Fp64::ZERO; N];
        let mut i = 0;
        while i < N {
            out[i] = self.coeffs[i].neg();
            i += 1;
        }
        Self { coeffs: out }
    }

    #[inline]
    pub fn mul_scalar(&self, s: Fp64) -> Self {
        let mut out = [Fp64::ZERO; N];
        let mut i = 0;
        while i < N {
            out[i] = self.coeffs[i].mul(s);
            i += 1;
        }
        Self { coeffs: out }
    }

    #[inline]
    pub fn ct_select(a: &Self, b: &Self, choice: u8) -> Self {
        let mut out = [Fp64::ZERO; N];
        let mut i = 0;
        while i < N {
            out[i] = Fp64::ct_select(a.coeffs[i], b.coeffs[i], choice);
            i += 1;
        }
        Self { coeffs: out }
    }

    #[inline]
    pub fn ct_eq(&self, rhs: &Self) -> u8 {
        let mut eq = 1u8;
        let mut i = 0;
        while i < N {
            eq &= self.coeffs[i].ct_eq(rhs.coeffs[i]);
            i += 1;
        }
        eq
    }

    /// Automatic dispatch multiplication over $R_p = \mathbb{Z}_p[X]/(X^{64} + 1)$:
    /// - Single-pass 3-prime 31-bit NTT when $\min(\|a\|_\infty, \|b\|_\infty) \le 2^{20}$
    /// - 2-NTT limb-split when $\min(\|a\|_\infty, \|b\|_\infty) < 2^{31}$
    /// - 3-NTT Karatsuba limb-split for arbitrary full-field $R_p \times R_p$.
    pub fn mul(&self, rhs: &Self) -> Self {
        let mut ca = [0i64; N];
        let mut cb = [0i64; N];
        let mut i = 0;
        while i < N {
            ca[i] = self.coeffs[i].to_centered_i64();
            cb[i] = rhs.coeffs[i].to_centered_i64();
            i += 1;
        }
        let max_a = centered_abs_max(&ca);
        let max_b = centered_abs_max(&cb);

        if max_b <= SINGLE_PASS_LINF_THRESHOLD {
            Self::mul_single_pass_centered(&ca, &cb)
        } else if max_a <= SINGLE_PASS_LINF_THRESHOLD {
            Self::mul_single_pass_centered(&cb, &ca)
        } else if max_b < (1u64 << 31) {
            Self::mul_two_ntt_u64_by_i31(self, &cb)
        } else if max_a < (1u64 << 31) {
            Self::mul_two_ntt_u64_by_i31(rhs, &ca)
        } else {
            Self::mul_karatsuba_32bit(self, rhs)
        }
    }

    /// Explicit single-pass 3-prime 31-bit NTT multiplication.
    ///
    /// Caller invariant: at least one of `self` or `rhs` has centered
    /// $\| \cdot \|_\infty \le 2^{20}$ (so exact integer product coefficients
    /// are bounded by $64 \cdot 2^{63} \cdot 2^{20} = 2^{89} < Q/2 \approx 2^{92}$).
    pub fn mul_single_pass(&self, rhs: &Self) -> Self {
        let mut ca = [0i64; N];
        let mut cb = [0i64; N];
        let mut i = 0;
        while i < N {
            ca[i] = self.coeffs[i].to_centered_i64();
            cb[i] = rhs.coeffs[i].to_centered_i64();
            i += 1;
        }
        Self::mul_single_pass_centered(&ca, &cb)
    }

    /// Explicit 32-bit limb-split 3-prime NTT multiplication (works for any $a, b \in R_p$).
    pub fn mul_limb_split(&self, rhs: &Self) -> Self {
        let mut ca = [0i64; N];
        let mut cb = [0i64; N];
        let mut i = 0;
        while i < N {
            ca[i] = self.coeffs[i].to_centered_i64();
            cb[i] = rhs.coeffs[i].to_centered_i64();
            i += 1;
        }
        let max_a = centered_abs_max(&ca);
        let max_b = centered_abs_max(&cb);
        if max_b < (1u64 << 31) {
            Self::mul_two_ntt_u64_by_i31(self, &cb)
        } else if max_a < (1u64 << 31) {
            Self::mul_two_ntt_u64_by_i31(rhs, &ca)
        } else {
            Self::mul_karatsuba_32bit(self, rhs)
        }
    }

    fn mul_single_pass_centered(ca: &[i64; N], cb: &[i64; N]) -> Self {
        let mut res_r = [AlignedNttBuf::zero(); 3];
        let mut p_idx = 0;
        while p_idx < 3 {
            let table = &TABLES[p_idx];
            let q = table.q;
            let mut a_buf = AlignedNttBuf::zero();
            let mut b_buf = AlignedNttBuf::zero();
            let mut j = 0;
            while j < N {
                a_buf.0[j] = reduce_i64_mod_q(ca[j], q);
                b_buf.0[j] = reduce_i64_mod_q(cb[j], q);
                j += 1;
            }
            ntt_forward(&mut a_buf.0, table);
            ntt_forward(&mut b_buf.0, table);
            pointwise_mont_mul(&mut res_r[p_idx].0, &a_buf.0, &b_buf.0, table);
            ntt_inverse_mont(&mut res_r[p_idx].0, table);
            p_idx += 1;
        }

        let mut out = [Fp64::ZERO; N];
        let mut j = 0;
        while j < N {
            let exact = garner_crt_signed(res_r[0].0[j], res_r[1].0[j], res_r[2].0[j]);
            out[j] = Fp64::from_i128(exact);
            j += 1;
        }
        Self { coeffs: out }
    }

    /// 2-NTT path: `a` is full 64-bit (`a_lo + 2^32 * a_hi`), `cb` has `|cb[j]| < 2^31`.
    fn mul_two_ntt_u64_by_i31(a: &Self, cb: &[i64; N]) -> Self {
        let mut p0_r = [AlignedNttBuf::zero(); 3];
        let mut p1_r = [AlignedNttBuf::zero(); 3];

        let mut p_idx = 0;
        while p_idx < 3 {
            let table = &TABLES[p_idx];
            let q = table.q;
            let mut alo_buf = AlignedNttBuf::zero();
            let mut ahi_buf = AlignedNttBuf::zero();
            let mut b_buf = AlignedNttBuf::zero();
            let mut j = 0;
            while j < N {
                let av = a.coeffs[j].to_u64();
                alo_buf.0[j] = reduce_u64_mod_q(av & 0xFFFF_FFFF, q);
                ahi_buf.0[j] = reduce_u64_mod_q(av >> 32, q);
                b_buf.0[j] = reduce_i64_mod_q(cb[j], q);
                j += 1;
            }
            ntt_forward(&mut alo_buf.0, table);
            ntt_forward(&mut ahi_buf.0, table);
            ntt_forward(&mut b_buf.0, table);

            pointwise_mont_mul(&mut p0_r[p_idx].0, &alo_buf.0, &b_buf.0, table);
            pointwise_mont_mul(&mut p1_r[p_idx].0, &ahi_buf.0, &b_buf.0, table);

            ntt_inverse_mont(&mut p0_r[p_idx].0, table);
            ntt_inverse_mont(&mut p1_r[p_idx].0, table);
            p_idx += 1;
        }

        let mut out = [Fp64::ZERO; N];
        let mut j = 0;
        while j < N {
            let p0 = garner_crt_signed(p0_r[0].0[j], p0_r[1].0[j], p0_r[2].0[j]);
            let p1 = garner_crt_signed(p1_r[0].0[j], p1_r[1].0[j], p1_r[2].0[j]);
            // |p0 + (p1 << 32)| < 2^103 << i128::MAX
            out[j] = Fp64::from_i128(p0 + (p1 << 32));
            j += 1;
        }
        Self { coeffs: out }
    }

    /// 3-NTT Karatsuba 32-bit limb-split path for full 64-bit $R_p \times R_p$:
    /// $a = a_{\text{lo}} + 2^{32} a_{\text{hi}}$, $b = b_{\text{lo}} + 2^{32} b_{\text{hi}}$.
    /// $p_0 = a_{\text{lo}} b_{\text{lo}}$, $p_2 = a_{\text{hi}} b_{\text{hi}}$,
    /// $p_1 = (a_{\text{lo}} + a_{\text{hi}})(b_{\text{lo}} + b_{\text{hi}}) - p_0 - p_2$.
    /// Reconstructs $p_0 + 2^{32} p_1 + 59 p_2 \pmod p$ in `i128`.
    pub fn mul_karatsuba_32bit(a: &Self, b: &Self) -> Self {
        let mut p0_r = [AlignedNttBuf::zero(); 3];
        let mut p1_r = [AlignedNttBuf::zero(); 3];
        let mut p2_r = [AlignedNttBuf::zero(); 3];

        let mut p_idx = 0;
        while p_idx < 3 {
            let table = &TABLES[p_idx];
            let q = table.q;
            let mut alo = AlignedNttBuf::zero();
            let mut ahi = AlignedNttBuf::zero();
            let mut asum = AlignedNttBuf::zero();
            let mut blo = AlignedNttBuf::zero();
            let mut bhi = AlignedNttBuf::zero();
            let mut bsum = AlignedNttBuf::zero();

            let mut j = 0;
            while j < N {
                let av = a.coeffs[j].to_u64();
                let a0 = av & 0xFFFF_FFFF;
                let a1 = av >> 32;
                let bv = b.coeffs[j].to_u64();
                let b0 = bv & 0xFFFF_FFFF;
                let b1 = bv >> 32;

                alo.0[j] = reduce_u64_mod_q(a0, q);
                ahi.0[j] = reduce_u64_mod_q(a1, q);
                asum.0[j] = reduce_u64_mod_q(a0 + a1, q);
                blo.0[j] = reduce_u64_mod_q(b0, q);
                bhi.0[j] = reduce_u64_mod_q(b1, q);
                bsum.0[j] = reduce_u64_mod_q(b0 + b1, q);
                j += 1;
            }

            ntt_forward(&mut alo.0, table);
            ntt_forward(&mut ahi.0, table);
            ntt_forward(&mut asum.0, table);
            ntt_forward(&mut blo.0, table);
            ntt_forward(&mut bhi.0, table);
            ntt_forward(&mut bsum.0, table);

            pointwise_mont_mul(&mut p0_r[p_idx].0, &alo.0, &blo.0, table);
            pointwise_mont_mul(&mut p2_r[p_idx].0, &ahi.0, &bhi.0, table);
            pointwise_mont_mul(&mut p1_r[p_idx].0, &asum.0, &bsum.0, table);

            let mut k = 0;
            while k < N {
                let t = ntt::scalar::sub_mod(p1_r[p_idx].0[k], p0_r[p_idx].0[k], q);
                p1_r[p_idx].0[k] = ntt::scalar::sub_mod(t, p2_r[p_idx].0[k], q);
                k += 1;
            }

            ntt_inverse_mont(&mut p0_r[p_idx].0, table);
            ntt_inverse_mont(&mut p1_r[p_idx].0, table);
            ntt_inverse_mont(&mut p2_r[p_idx].0, table);
            p_idx += 1;
        }

        let mut out = [Fp64::ZERO; N];
        let mut j = 0;
        while j < N {
            let p0 = garner_crt_signed(p0_r[0].0[j], p0_r[1].0[j], p0_r[2].0[j]);
            let p1 = garner_crt_signed(p1_r[0].0[j], p1_r[1].0[j], p1_r[2].0[j]);
            let p2 = garner_crt_signed(p2_r[0].0[j], p2_r[1].0[j], p2_r[2].0[j]);
            // Since 2^64 === 59 (mod p), p0 + 2^32 * p1 + 2^64 * p2 === p0 + 59 * p2 + (p1 << 32) (mod p).
            // Max magnitude < 2^104 << i128::MAX.
            let combined = p0 + 59i128 * p2 + (p1 << 32);
            out[j] = Fp64::from_i128(combined);
            j += 1;
        }
        Self { coeffs: out }
    }

    /// Portable constant-time `u128` schoolbook negacyclic multiplication oracle over $R_p$.
    pub fn mul_schoolbook_u128(&self, rhs: &Self) -> Self {
        let mut out = [Fp64::ZERO; N];
        let mut k = 0;
        while k < N {
            let mut acc = Fp64::ZERO;
            let mut i = 0;
            while i <= k {
                let prod = self.coeffs[i].mul(rhs.coeffs[k - i]);
                acc = acc.add(prod);
                i += 1;
            }
            let mut i = k + 1;
            while i < N {
                let prod = self.coeffs[i].mul(rhs.coeffs[N + k - i]);
                acc = acc.sub(prod);
                i += 1;
            }
            out[k] = acc;
            k += 1;
        }
        Self { coeffs: out }
    }
}

impl Add for Rq {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::add(&self, &rhs)
    }
}

impl Add<&Rq> for &Rq {
    type Output = Rq;
    #[inline]
    fn add(self, rhs: &Rq) -> Rq {
        Rq::add(self, rhs)
    }
}

impl AddAssign for Rq {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = Self::add(self, &rhs);
    }
}

impl Sub for Rq {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::sub(&self, &rhs)
    }
}

impl Sub<&Rq> for &Rq {
    type Output = Rq;
    #[inline]
    fn sub(self, rhs: &Rq) -> Rq {
        Rq::sub(self, rhs)
    }
}

impl SubAssign for Rq {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = Self::sub(self, &rhs);
    }
}

impl Neg for Rq {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::neg(&self)
    }
}

impl Mul for Rq {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::mul(&self, &rhs)
    }
}

impl Mul<&Rq> for &Rq {
    type Output = Rq;
    #[inline]
    fn mul(self, rhs: &Rq) -> Rq {
        Rq::mul(self, rhs)
    }
}

impl MulAssign for Rq {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = Self::mul(self, &rhs);
    }
}
