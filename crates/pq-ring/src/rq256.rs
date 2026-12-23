//! Protocol ring $R_{p,256} = \mathbb{Z}_p[X] / (X^{256} + 1)$ with $p = 2^{64} - 59$.
//!
//! Because $p \equiv 5 \pmod 8$, $v_2(p-1) = 2$, so $X^{256} + 1 = (X^{128} - i)(X^{128} + i)$
//! splits into **exact two irreducible degree-128 factors** over $\mathbb{F}_p$:
//! $R_{p,256} \cong \mathbb{F}_{p^{128}} \times \mathbb{F}_{p^{128}}$.
//! By Lyubashevsky-Seiler, every nonzero $x \in R_{p,256}$ with centered
//! $\|x\|_\infty < \sqrt{p/2} \approx 3.037 \times 10^9$ is invertible (zero CRT zero divisors).
//!
//! Ring multiplication uses a 3-prime 31-bit negacyclic NTT exact integer convolution
//! ($q_0 = 2147483137, q_1 = 2147478017, q_2 = 2147473921$, $Q = q_0 q_1 q_2 \approx 2^{93.0}$)
//! with:
//! - Direct single-pass path when one operand has centered $\| \cdot \|_\infty \le 2^{20}$
//!   ($256 \cdot 2^{63} \cdot 2^{20} = 2^{91} < Q/2 \approx 2^{92}$)
//! - Automatic 32-bit limb-split (2-NTT when $|b| < 2^{31}$, 3-NTT Karatsuba for full
//!   64-bit $\times$ 64-bit) whenever $\| \cdot \|_\infty > 2^{20}$
//! - Fast short/sparse-ternary & monomial rotation helpers (zero NTT overhead)
//! - Precomputed 32-bit limb NTT cache ([`Rq256LimbNtt`]) for fast matrix-vector products.

use core::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use serde::{Deserialize, Serialize};

use crate::fp64::Fp64;
use crate::ntt256::{
    self, N256, TABLES_256, garner_crt_signed_256, ntt_forward, ntt_inverse_mont,
    ntt_inverse_plain, pointwise_mont_mul,
};

/// Degree of $R_{p,256} = \mathbb{Z}_p[X]/(X^{256} + 1)$.
pub const RING_DIM_256: usize = N256;

/// Threshold $\|b\|_\infty \le 2^{20}$ for single-pass 3-prime 31-bit NTT exact integer convolution
/// ($256 \cdot 2^{63} \cdot 2^{20} = 2^{91} < Q/2 \approx 2^{92}$).
pub const SINGLE_PASS_256_LINF_THRESHOLD: u64 = 1u64 << 20;

#[repr(C, align(64))]
#[derive(Copy, Clone)]
struct AlignedNtt256Buf([u32; N256]);

impl AlignedNtt256Buf {
    #[inline(always)]
    const fn zero() -> Self {
        Self([0u32; N256])
    }
}

/// Element of $R_{p,256} = \mathbb{Z}_p[X] / (X^{256} + 1)$ with canonical coefficients in $[0, p)$.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[repr(C, align(64))]
pub struct Rq256 {
    pub coeffs: [Fp64; N256],
}

impl Default for Rq256 {
    fn default() -> Self {
        Self::ZERO
    }
}

impl Serialize for Rq256 {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.coeffs.as_slice().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Rq256 {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Rq256Visitor;
        impl<'de> serde::de::Visitor<'de> for Rq256Visitor {
            type Value = Rq256;
            fn expecting(&self, formatter: &mut core::fmt::Formatter) -> core::fmt::Result {
                formatter.write_str("a sequence of 256 Fp64 coefficients")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut coeffs = [Fp64::ZERO; N256];
                for (i, slot) in coeffs.iter_mut().enumerate() {
                    *slot = seq
                        .next_element()?
                        .ok_or_else(|| serde::de::Error::invalid_length(i, &self))?;
                }
                Ok(Rq256 { coeffs })
            }
        }
        deserializer.deserialize_seq(Rq256Visitor)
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
fn centered_abs_max(centered: &[i64; N256]) -> u64 {
    let mut m = 0u64;
    let mut i = 0;
    while i < N256 {
        let abs = centered[i].unsigned_abs();
        let gt = (abs > m) as u64;
        let mask = 0u64.wrapping_sub(gt);
        m = (abs & mask) | (m & !mask);
        i += 1;
    }
    m
}

/// Precomputed 32-bit limb NTT representation of an `Rq256` element across all 3 NTT primes.
///
/// Enables fast SIMD matrix-vector products `sum_c A[r][c] * y[c]` for short signed `y`
/// (`|y_i| < 2^{30}`) with a single inverse NTT per output row.
#[derive(Copy, Clone, Debug)]
#[repr(C, align(64))]
pub struct Rq256LimbNtt {
    pub lo: [[u32; N256]; 3],
    pub hi: [[u32; N256]; 3],
}

/// Precomputed 3-prime NTT of a short signed polynomial (`|y_i| < 2^{30}`).
#[derive(Copy, Clone, Debug)]
#[repr(C, align(64))]
pub struct ShortNtt256 {
    pub evals: [[u32; N256]; 3],
}

impl ShortNtt256 {
    pub fn from_i64_slice(src: &[i64]) -> Self {
        debug_assert_eq!(src.len(), N256);
        let mut evals = [[0u32; N256]; 3];
        let mut p_idx = 0;
        while p_idx < 3 {
            let table = &TABLES_256[p_idx];
            let q = table.q;
            let mut j = 0;
            while j < N256 {
                evals[p_idx][j] = reduce_i64_mod_q(src[j], q);
                j += 1;
            }
            ntt_forward(&mut evals[p_idx], table);
            p_idx += 1;
        }
        Self { evals }
    }
}

impl Rq256LimbNtt {
    pub fn from_rq256(a: &Rq256) -> Self {
        let mut lo = [[0u32; N256]; 3];
        let mut hi = [[0u32; N256]; 3];
        let mut p_idx = 0;
        while p_idx < 3 {
            let table = &TABLES_256[p_idx];
            let q = table.q;
            let mut j = 0;
            while j < N256 {
                let av = a.coeffs[j].to_u64();
                let a0 = (av & 0xFFFF_FFFF) as u32;
                let a1 = (av >> 32) as u32;
                lo[p_idx][j] = if a0 >= q { a0 - q } else { a0 };
                hi[p_idx][j] = if a1 >= q { a1 - q } else { a1 };
                j += 1;
            }
            ntt_forward(&mut lo[p_idx], table);
            ntt_forward(&mut hi[p_idx], table);
            p_idx += 1;
        }
        Self { lo, hi }
    }

    /// Computes `sum_{c=0..k} row[c] * y[c]` in $R_{p,256}$ using cached limb NTTs.
    ///
    /// Exact for `k <= 256` and `|y_i| < 2^{30}` (each `u128` accumulator `< 2^{70}`).
    pub fn dot_short(row: &[Self], y: &[ShortNtt256]) -> Rq256 {
        debug_assert_eq!(row.len(), y.len());
        let mut lo_res = [AlignedNtt256Buf::zero(); 3];
        let mut hi_res = [AlignedNtt256Buf::zero(); 3];

        let mut p_idx = 0;
        while p_idx < 3 {
            let table = &TABLES_256[p_idx];
            let q128 = table.q as u128;
            let mut acc_lo = [0u128; N256];
            let mut acc_hi = [0u128; N256];
            for (a_ntt, y_ntt) in row.iter().zip(y.iter()) {
                let al = &a_ntt.lo[p_idx];
                let ah = &a_ntt.hi[p_idx];
                let yn = &y_ntt.evals[p_idx];
                let mut i = 0;
                while i < N256 {
                    let yv = yn[i] as u64;
                    acc_lo[i] += ((al[i] as u64) * yv) as u128;
                    acc_hi[i] += ((ah[i] as u64) * yv) as u128;
                    i += 1;
                }
            }
            let mut i = 0;
            while i < N256 {
                lo_res[p_idx].0[i] = (acc_lo[i] % q128) as u32;
                hi_res[p_idx].0[i] = (acc_hi[i] % q128) as u32;
                i += 1;
            }
            ntt_inverse_plain(&mut lo_res[p_idx].0, table);
            ntt_inverse_plain(&mut hi_res[p_idx].0, table);
            p_idx += 1;
        }

        let mut coeffs = [Fp64::ZERO; N256];
        let mut i = 0;
        while i < N256 {
            let v_lo = garner_crt_signed_256(lo_res[0].0[i], lo_res[1].0[i], lo_res[2].0[i]);
            let v_hi = garner_crt_signed_256(hi_res[0].0[i], hi_res[1].0[i], hi_res[2].0[i]);
            coeffs[i] = Fp64::from_i128((v_hi << 32) + v_lo);
            i += 1;
        }
        Rq256 { coeffs }
    }
}

impl Rq256 {
    pub const ZERO: Self = Self {
        coeffs: [Fp64::ZERO; N256],
    };

    pub const ONE: Self = {
        let mut coeffs = [Fp64::ZERO; N256];
        coeffs[0] = Fp64::ONE;
        Self { coeffs }
    };

    #[inline(always)]
    pub const fn from_coeffs(coeffs: [Fp64; N256]) -> Self {
        Self { coeffs }
    }

    #[inline(always)]
    pub const fn from_u64_array(raw: [u64; N256]) -> Self {
        let mut coeffs = [Fp64::ZERO; N256];
        let mut i = 0;
        while i < N256 {
            coeffs[i] = Fp64::from_u64(raw[i]);
            i += 1;
        }
        Self { coeffs }
    }

    pub fn from_i64_slice(raw: &[i64]) -> Self {
        debug_assert_eq!(raw.len(), N256);
        let mut coeffs = [Fp64::ZERO; N256];
        let mut i = 0;
        while i < N256 {
            coeffs[i] = Fp64::from_i64(raw[i]);
            i += 1;
        }
        Self { coeffs }
    }

    #[inline]
    pub fn add(&self, rhs: &Self) -> Self {
        let mut out = [Fp64::ZERO; N256];
        let mut i = 0;
        while i < N256 {
            out[i] = self.coeffs[i].add(rhs.coeffs[i]);
            i += 1;
        }
        Self { coeffs: out }
    }

    #[inline]
    pub fn sub(&self, rhs: &Self) -> Self {
        let mut out = [Fp64::ZERO; N256];
        let mut i = 0;
        while i < N256 {
            out[i] = self.coeffs[i].sub(rhs.coeffs[i]);
            i += 1;
        }
        Self { coeffs: out }
    }

    #[inline]
    pub fn neg(&self) -> Self {
        let mut out = [Fp64::ZERO; N256];
        let mut i = 0;
        while i < N256 {
            out[i] = self.coeffs[i].neg();
            i += 1;
        }
        Self { coeffs: out }
    }

    #[inline]
    pub fn mul_scalar(&self, s: Fp64) -> Self {
        let mut out = [Fp64::ZERO; N256];
        let mut i = 0;
        while i < N256 {
            out[i] = self.coeffs[i].mul(s);
            i += 1;
        }
        Self { coeffs: out }
    }

    #[inline]
    pub fn ct_select(a: &Self, b: &Self, choice: u8) -> Self {
        let mut out = [Fp64::ZERO; N256];
        let mut i = 0;
        while i < N256 {
            out[i] = Fp64::ct_select(a.coeffs[i], b.coeffs[i], choice);
            i += 1;
        }
        Self { coeffs: out }
    }

    #[inline]
    pub fn ct_eq(&self, rhs: &Self) -> u8 {
        let mut eq = 1u8;
        let mut i = 0;
        while i < N256 {
            eq &= self.coeffs[i].ct_eq(rhs.coeffs[i]);
            i += 1;
        }
        eq
    }

    /// Negacyclic monomial multiplication: `self * (sign * X^shift) mod (X^{256} + 1)`.
    /// `shift` is taken mod 256; `sign` is `+1` or `-1` (0 gives ZERO).
    #[inline]
    pub fn mul_monomial(&self, shift: usize, sign: i8) -> Self {
        let j = shift & (N256 - 1);
        let mut out = [Fp64::ZERO; N256];
        if sign == 1 {
            let mut i = 0;
            while i < j {
                out[i] = self.coeffs[N256 + i - j].neg();
                i += 1;
            }
            while i < N256 {
                out[i] = self.coeffs[i - j];
                i += 1;
            }
        } else if sign == -1 {
            let mut i = 0;
            while i < j {
                out[i] = self.coeffs[N256 + i - j];
                i += 1;
            }
            while i < N256 {
                out[i] = self.coeffs[i - j].neg();
                i += 1;
            }
        }
        Self { coeffs: out }
    }

    /// Fast sparse-ternary multiplication: `self * (sum_{j in pos} X^j - sum_{j in neg} X^j)`.
    ///
    /// For weight-32 folding challenges $\rho_a \in \{-1, 0, +1\}^{256}$, this performs only
    /// 32 negacyclic shift-adds/subs (zero multiplications, zero NTT overhead).
    pub fn mul_sparse_ternary(&self, pos_indices: &[u8], neg_indices: &[u8]) -> Self {
        let mut out = [Fp64::ZERO; N256];
        for &j_u8 in pos_indices {
            let j = j_u8 as usize;
            let mut i = 0;
            while i < j {
                out[i] = out[i].sub(self.coeffs[N256 + i - j]);
                i += 1;
            }
            while i < N256 {
                out[i] = out[i].add(self.coeffs[i - j]);
                i += 1;
            }
        }
        for &j_u8 in neg_indices {
            let j = j_u8 as usize;
            let mut i = 0;
            while i < j {
                out[i] = out[i].add(self.coeffs[N256 + i - j]);
                i += 1;
            }
            while i < N256 {
                out[i] = out[i].sub(self.coeffs[i - j]);
                i += 1;
            }
        }
        Self { coeffs: out }
    }

    /// Automatic dispatch multiplication over $R_{p,256} = \mathbb{Z}_p[X]/(X^{256} + 1)$:
    /// - Single-pass 3-prime 31-bit NTT when $\min(\|a\|_\infty, \|b\|_\infty) \le 2^{20}$
    /// - 2-NTT limb-split when $\min(\|a\|_\infty, \|b\|_\infty) < 2^{31}$
    /// - 3-NTT Karatsuba limb-split for arbitrary full-field $R_{p,256} \times R_{p,256}$.
    pub fn mul(&self, rhs: &Self) -> Self {
        let mut ca = [0i64; N256];
        let mut cb = [0i64; N256];
        let mut i = 0;
        while i < N256 {
            ca[i] = self.coeffs[i].to_centered_i64();
            cb[i] = rhs.coeffs[i].to_centered_i64();
            i += 1;
        }
        let max_a = centered_abs_max(&ca);
        let max_b = centered_abs_max(&cb);

        if max_b <= SINGLE_PASS_256_LINF_THRESHOLD {
            Self::mul_single_pass_centered(&ca, &cb)
        } else if max_a <= SINGLE_PASS_256_LINF_THRESHOLD {
            Self::mul_single_pass_centered(&cb, &ca)
        } else if max_b < (1u64 << 31) {
            Self::mul_two_ntt_u64_by_i31(self, &cb)
        } else if max_a < (1u64 << 31) {
            Self::mul_two_ntt_u64_by_i31(rhs, &ca)
        } else {
            Self::mul_karatsuba_32bit(self, rhs)
        }
    }

    /// Fast short-by-arbitrary multiplication when `short_i64` has centered `|short_i64[j]| <= 2^{20}`
    /// (e.g., transport ZK responses `z_i` or folded witness `s_i`).
    pub fn mul_by_short_i64(&self, short_i64: &[i64; N256]) -> Self {
        let mut ca = [0i64; N256];
        let mut i = 0;
        while i < N256 {
            ca[i] = self.coeffs[i].to_centered_i64();
            i += 1;
        }
        Self::mul_single_pass_centered(&ca, short_i64)
    }

    /// Explicit single-pass 3-prime 31-bit NTT multiplication.
    ///
    /// Caller invariant: at least one operand has centered $\| \cdot \|_\infty \le 2^{20}$.
    pub fn mul_single_pass(&self, rhs: &Self) -> Self {
        let mut ca = [0i64; N256];
        let mut cb = [0i64; N256];
        let mut i = 0;
        while i < N256 {
            ca[i] = self.coeffs[i].to_centered_i64();
            cb[i] = rhs.coeffs[i].to_centered_i64();
            i += 1;
        }
        Self::mul_single_pass_centered(&ca, &cb)
    }

    /// Explicit 32-bit limb-split 3-prime NTT multiplication (works for any $a, b \in R_{p,256}$).
    pub fn mul_limb_split(&self, rhs: &Self) -> Self {
        let mut ca = [0i64; N256];
        let mut cb = [0i64; N256];
        let mut i = 0;
        while i < N256 {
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

    fn mul_single_pass_centered(ca: &[i64; N256], cb: &[i64; N256]) -> Self {
        let mut res_r = [AlignedNtt256Buf::zero(); 3];
        let mut p_idx = 0;
        while p_idx < 3 {
            let table = &TABLES_256[p_idx];
            let q = table.q;
            let mut a_buf = AlignedNtt256Buf::zero();
            let mut b_buf = AlignedNtt256Buf::zero();
            let mut j = 0;
            while j < N256 {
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

        let mut out = [Fp64::ZERO; N256];
        let mut j = 0;
        while j < N256 {
            let exact = garner_crt_signed_256(res_r[0].0[j], res_r[1].0[j], res_r[2].0[j]);
            out[j] = Fp64::from_i128(exact);
            j += 1;
        }
        Self { coeffs: out }
    }

    fn mul_two_ntt_u64_by_i31(a: &Self, cb: &[i64; N256]) -> Self {
        let mut p0_r = [AlignedNtt256Buf::zero(); 3];
        let mut p1_r = [AlignedNtt256Buf::zero(); 3];

        let mut p_idx = 0;
        while p_idx < 3 {
            let table = &TABLES_256[p_idx];
            let q = table.q;
            let mut alo_buf = AlignedNtt256Buf::zero();
            let mut ahi_buf = AlignedNtt256Buf::zero();
            let mut b_buf = AlignedNtt256Buf::zero();
            let mut j = 0;
            while j < N256 {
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

        let mut out = [Fp64::ZERO; N256];
        let mut j = 0;
        while j < N256 {
            let p0 = garner_crt_signed_256(p0_r[0].0[j], p0_r[1].0[j], p0_r[2].0[j]);
            let p1 = garner_crt_signed_256(p1_r[0].0[j], p1_r[1].0[j], p1_r[2].0[j]);
            out[j] = Fp64::from_i128(p0 + (p1 << 32));
            j += 1;
        }
        Self { coeffs: out }
    }

    /// 3-NTT Karatsuba 32-bit limb-split path for arbitrary full 64-bit $R_{p,256} \times R_{p,256}$.
    pub fn mul_karatsuba_32bit(a: &Self, b: &Self) -> Self {
        let mut p0_r = [AlignedNtt256Buf::zero(); 3];
        let mut p1_r = [AlignedNtt256Buf::zero(); 3];
        let mut p2_r = [AlignedNtt256Buf::zero(); 3];

        let mut p_idx = 0;
        while p_idx < 3 {
            let table = &TABLES_256[p_idx];
            let q = table.q;
            let mut alo = AlignedNtt256Buf::zero();
            let mut ahi = AlignedNtt256Buf::zero();
            let mut asum = AlignedNtt256Buf::zero();
            let mut blo = AlignedNtt256Buf::zero();
            let mut bhi = AlignedNtt256Buf::zero();
            let mut bsum = AlignedNtt256Buf::zero();

            let mut j = 0;
            while j < N256 {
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
            while k < N256 {
                let t = ntt256::scalar::sub_mod(p1_r[p_idx].0[k], p0_r[p_idx].0[k], q);
                p1_r[p_idx].0[k] = ntt256::scalar::sub_mod(t, p2_r[p_idx].0[k], q);
                k += 1;
            }

            ntt_inverse_mont(&mut p0_r[p_idx].0, table);
            ntt_inverse_mont(&mut p1_r[p_idx].0, table);
            ntt_inverse_mont(&mut p2_r[p_idx].0, table);
            p_idx += 1;
        }

        let mut out = [Fp64::ZERO; N256];
        let mut j = 0;
        while j < N256 {
            let p0 = garner_crt_signed_256(p0_r[0].0[j], p0_r[1].0[j], p0_r[2].0[j]);
            let p1 = garner_crt_signed_256(p1_r[0].0[j], p1_r[1].0[j], p1_r[2].0[j]);
            let p2 = garner_crt_signed_256(p2_r[0].0[j], p2_r[1].0[j], p2_r[2].0[j]);
            let combined = p0 + 59i128 * p2 + (p1 << 32);
            out[j] = Fp64::from_i128(combined);
            j += 1;
        }
        Self { coeffs: out }
    }

    /// Portable constant-time `u128` schoolbook negacyclic multiplication oracle over $R_{p,256}$.
    pub fn mul_schoolbook_u128(&self, rhs: &Self) -> Self {
        let mut out = [Fp64::ZERO; N256];
        let mut k = 0;
        while k < N256 {
            let mut acc = Fp64::ZERO;
            let mut i = 0;
            while i <= k {
                let prod = self.coeffs[i].mul(rhs.coeffs[k - i]);
                acc = acc.add(prod);
                i += 1;
            }
            let mut i = k + 1;
            while i < N256 {
                let prod = self.coeffs[i].mul(rhs.coeffs[N256 + k - i]);
                acc = acc.sub(prod);
                i += 1;
            }
            out[k] = acc;
            k += 1;
        }
        Self { coeffs: out }
    }
}

impl Add for Rq256 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::add(&self, &rhs)
    }
}

impl Add<&Rq256> for &Rq256 {
    type Output = Rq256;
    #[inline]
    fn add(self, rhs: &Rq256) -> Rq256 {
        Rq256::add(self, rhs)
    }
}

impl AddAssign for Rq256 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = Self::add(self, &rhs);
    }
}

impl Sub for Rq256 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::sub(&self, &rhs)
    }
}

impl Sub<&Rq256> for &Rq256 {
    type Output = Rq256;
    #[inline]
    fn sub(self, rhs: &Rq256) -> Rq256 {
        Rq256::sub(self, rhs)
    }
}

impl SubAssign for Rq256 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = Self::sub(self, &rhs);
    }
}

impl Neg for Rq256 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::neg(&self)
    }
}

impl Mul for Rq256 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::mul(&self, &rhs)
    }
}

impl Mul<&Rq256> for &Rq256 {
    type Output = Rq256;
    #[inline]
    fn mul(self, rhs: &Rq256) -> Rq256 {
        Rq256::mul(self, rhs)
    }
}

impl MulAssign for Rq256 {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = Self::mul(self, &rhs);
    }
}
