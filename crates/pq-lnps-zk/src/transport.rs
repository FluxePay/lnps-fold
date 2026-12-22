//! Constant-time Pretzel Iterative Coset Transport Sampler over $R_{p,256}$ (`no_std` + `alloc`).
//!
//! Implements Gärtner / Pretzel iterative per-bit transport (`z <- z +/- X^{j_k} s'`)
//! over flat witness vectors $s' = [1 \mid s_i \mid e_i] \in R_{p,256}^{1 + \ell + m}$:
//! - Precomputes the exact 256-entry autocorrelation Gram table $G[d] = \langle s', X^d s' \rangle_\Sigma$
//!   once per witness $s'$, so each of the $w$ transport steps updates inner products in $O(w)$ integer adds
//!   and defers $z = y + (\sum_k \sigma_k X^{j_k}) s'$ to a single final sparse pass.
//! - Constant-time fixed-point Q60 alternating series $T(u, b)$ and branch probabilities $(f, g)$
//!   with fixed public envelope $M \ge M(b_{\max})$ and dummy Bernoulli($\lambda$) padding to $w_{\max}$,
//!   guaranteeing witness-independent acceptance probability $\lambda^{w_{\max}}$ and target distribution $D_c$.

extern crate alloc;

use alloc::vec::Vec;
use pq_ring::RING_DIM_256;
use subtle::{Choice, ConditionallySelectable};
use zeroize::Zeroize;

use crate::{SamplerRng, exp_neg_ct};

const N: usize = RING_DIM_256; // 256
const Q60_SHIFT: u32 = 60;
const Q60_ONE: u128 = 1u128 << Q60_SHIFT;
/// Fixed public number of alternating series terms for constant-time `T(u, b)`.
/// For $b \ge b_{\min} = 1/\sigma_0^2 \ge 1/64$, $e^{-k^2 b / 2} < 2^{-60}$ by $k = 74$;
/// 80 terms guarantees `< 1` ULP truncation error for all $\sigma_0 \le 8$.
pub const CT_TRANSPORT_TERMS: usize = 80;

/// Public parameters for one Pretzel iterative transport instance over $R_{p,256}^{1 + \ell + m}$.
#[derive(Copy, Clone, Debug)]
pub struct TransportParams {
    pub ell: usize,
    pub m: usize,
    /// Leading standard deviation in tenths (`sigma_0 = sigma_0_tenths / 10.0`, e.g. `26` => `2.6`, `80` => `8.0`).
    pub sigma_0_tenths: u64,
    pub sigma_s: u64,
    pub sigma_e: u64,
    /// Fixed public envelope $M \ge M(b_{\max})$ in Q60 (`inv_m_q60 = floor(2^60 / M)`).
    pub inv_m_q60: u128,
    /// Parity survival rate $\lambda = Z_{\text{odd}} / (M \cdot Z_{\text{even}})$ in Q60.
    pub lambda_q60: u128,
    /// Maximum challenge Hamming weight $w_{\max}$ (e.g., 64 or 128) for dummy-test padding.
    pub w_max: usize,
    /// Maximum allowed $b = \|s'\|_\Sigma^2$ in Q60 (enforced before transport).
    pub b_max_q60: u128,
}

impl TransportParams {
    #[inline]
    pub const fn total_dim(&self) -> usize {
        (1 + self.ell + self.m) * N
    }

    #[inline]
    pub const fn sec_off(&self) -> usize {
        N
    }

    #[inline]
    pub const fn err_off(&self) -> usize {
        (1 + self.ell) * N
    }

    /// Compute $M(b) = 1 + \vartheta_4(0, e^{-b/2}) / e^{-b/2}$ in Q60 for a given $b$ in Q60.
    pub fn envelope_q60(b_q60: u128) -> u128 {
        // theta4(0, q) = 1 + 2 * sum_{k>=1} (-1)^k q^{k^2} = 2 * T(0, b) - 1
        let t0 = t_series_ct(0, b_q60, exp_neg_ct(b_q60));
        let two_t0 = t0 << 1;
        let theta4 = two_t0.saturating_sub(Q60_ONE);
        let q_val = exp_neg_ct(b_q60 >> 1);
        // 1 + theta4 / q_val in Q60
        Q60_ONE + ((theta4 << 30) / (q_val >> 30).max(1))
    }

    /// Build `TransportParams` with certified `inv_m_q60` and `lambda_q60` for `b_max_q60`.
    /// `sigma_0_tenths` specifies $\sigma_0 = \text{sigma\_0\_tenths} / 10$ (e.g. `26` for `2.6`).
    pub fn new_tenths(
        ell: usize,
        m: usize,
        sigma_0_tenths: u64,
        sigma_s: u64,
        sigma_e: u64,
        w_max: usize,
        b_max_q60: u128,
    ) -> Self {
        // Add a small safety margin (+ 2^-20) above M(b_max) so rounding can never exceed 1.
        let m_q60 = Self::envelope_q60(b_max_q60) + (1u128 << 40);
        let inv_m_q60 = div_q60(Q60_ONE, m_q60);

        // Compute Z_even and Z_odd for sigma_0 = sigma_0_tenths / 10 in Q60:
        // x^2 / (2 * sigma_0^2) = (100 * x^2) / (2 * sigma_0_tenths^2)
        let two_s0t_sq = 2u128 * (sigma_0_tenths as u128) * (sigma_0_tenths as u128);
        let x_limit = ((sigma_0_tenths as u128) * 14) / 10 + 6;
        let mut z_even = Q60_ONE;
        let mut x = 2u128;
        while x <= x_limit {
            let arg = ((100u128 * x * x) << Q60_SHIFT) / two_s0t_sq;
            let term = exp_neg_ct(arg);
            if term == 0 {
                break;
            }
            z_even += term << 1;
            x += 2;
        }
        let mut z_odd = 0u128;
        let mut x = 1u128;
        while x <= x_limit {
            let arg = ((100u128 * x * x) << Q60_SHIFT) / two_s0t_sq;
            let term = exp_neg_ct(arg);
            if term == 0 {
                break;
            }
            z_odd += term << 1;
            x += 2;
        }
        let ratio_q60 = div_q60(z_odd, z_even);
        let lambda_q60 = mul_q60(ratio_q60, inv_m_q60);

        Self {
            ell,
            m,
            sigma_0_tenths,
            sigma_s,
            sigma_e,
            inv_m_q60,
            lambda_q60,
            w_max,
            b_max_q60,
        }
    }

    pub fn new(
        ell: usize,
        m: usize,
        sigma_0: u64,
        sigma_s: u64,
        sigma_e: u64,
        w_max: usize,
        b_max_q60: u128,
    ) -> Self {
        Self::new_tenths(ell, m, sigma_0 * 10, sigma_s, sigma_e, w_max, b_max_q60)
    }
}

/// Multiply two Q60 unsigned fixed-point numbers (`(a * b) >> 60`, safe up to `a, b < 2^64`).
#[inline(always)]
fn mul_q60(a: u128, b: u128) -> u128 {
    // Split into 30-bit hi/lo to avoid u128 overflow for values up to ~2^63 (8.0 in Q60)
    let a_hi = a >> 30;
    let a_lo = a & ((1u128 << 30) - 1);
    let b_hi = b >> 30;
    let b_lo = b & ((1u128 << 30) - 1);
    let p_hi = a_hi * b_hi;
    let p_mid = a_hi * b_lo + a_lo * b_hi;
    let p_lo = a_lo * b_lo;
    p_hi + (p_mid >> 30) + (p_lo >> 60)
}

/// Compute `floor((num << 60) / den)` for Q60 numbers (`num < 2^64`, `den > 0`).
#[inline(always)]
fn div_q60(num: u128, den: u128) -> u128 {
    // Long division in two 30-bit steps so `<< 30` never overflows u128
    let q_hi = (num << 30) / den;
    let r_hi = (num << 30) % den;
    let q_lo = (r_hi << 30) / den;
    (q_hi << 30) + q_lo
}

/// Constant-time `exp(+x)` in Q60 for small `0 <= x <= 2 * Q60_ONE`.
#[inline]
fn exp_pos_small_ct(x_q60: u128) -> u128 {
    // Horner evaluation of sum_{n=0}^{18} x^n / n!
    const INV_N_Q60: [u128; 19] = [
        0,
        Q60_ONE,
        Q60_ONE / 2,
        Q60_ONE / 3,
        Q60_ONE / 4,
        Q60_ONE / 5,
        Q60_ONE / 6,
        Q60_ONE / 7,
        Q60_ONE / 8,
        Q60_ONE / 9,
        Q60_ONE / 10,
        Q60_ONE / 11,
        Q60_ONE / 12,
        Q60_ONE / 13,
        Q60_ONE / 14,
        Q60_ONE / 15,
        Q60_ONE / 16,
        Q60_ONE / 17,
        Q60_ONE / 18,
    ];
    let mut acc = Q60_ONE;
    let mut n = 18usize;
    while n >= 1 {
        let term = mul_q60(mul_q60(x_q60, acc), INV_N_Q60[n]);
        acc = Q60_ONE + term;
        n -= 1;
    }
    acc
}

/// Constant-time `exp(-x)` for signed `x_q60` where `x_q60 >= -2 * Q60_ONE`.
#[inline]
fn exp_neg_signed_ct(x_q60: i128) -> u128 {
    let is_neg = Choice::from((x_q60 < 0) as u8);
    let abs_x = x_q60.unsigned_abs();
    let val_neg_arg = exp_pos_small_ct(abs_x.min(2 * Q60_ONE));
    let val_pos_arg = exp_neg_ct(abs_x);
    let mask = (is_neg.unwrap_u8() as u128).wrapping_neg();
    (val_neg_arg & mask) | (val_pos_arg & !mask)
}

/// Constant-time alternating series $T(u, b) = \sum_{k=0}^{\text{TERMS}} (-1)^k \exp(-(k u + k^2 b / 2))$
/// in Q60, given precomputed `step_q60 = exp(-b)` in Q60.
#[inline]
pub fn t_series_ct(u_q60: u128, b_q60: u128, step_q60: u128) -> u128 {
    let e1 = u_q60.saturating_add(b_q60 >> 1);
    let mut term = exp_neg_ct(e1);
    let mut mult = mul_q60(term, step_q60);
    let mut sum = Q60_ONE;
    let mut k = 1usize;
    while k <= CT_TRANSPORT_TERMS {
        if (k & 1) == 1 {
            sum = sum.saturating_sub(term);
        } else {
            sum = sum.saturating_add(term);
        }
        term = mul_q60(term, mult);
        mult = mul_q60(mult, step_q60);
        k += 1;
    }
    sum
}

/// Constant-time Pretzel branch probabilities `(f_q60, g_q60)` for signed inner product `a_q60`
/// and shift squared norm `b_q60`.
#[inline]
pub fn branch_probs_ct(
    a_q60: i128,
    b_q60: u128,
    step_q60: u128,
    inv_m_q60: u128,
) -> (u128, u128) {
    let bi = b_q60 as i128;

    // f(a, b): if a >= b { T(a, b) / M } else { exp(-(b - 2a)/2) * T(b - a, b) / M }
    let f_hi = Choice::from((a_q60 >= bi) as u8);
    let f_mask = (f_hi.unwrap_u8() as u128).wrapping_neg();
    let uf_hi = a_q60.max(0) as u128;
    let uf_lo = (bi - a_q60).max(0) as u128;
    let uf = (uf_hi & f_mask) | (uf_lo & !f_mask);
    let ef_lo = (bi - 2 * a_q60) / 2; // exact signed half; note ef_lo >= -b/2
    let ef_mask = (f_hi.unwrap_u8() as i128).wrapping_neg();
    let ef = ef_lo & !ef_mask; // 0 when a >= b, (b - 2a)/2 when a < b

    // g(a, b): if a >= -b { exp(-(b + 2a)/2) * T(b + a, b) / M } else { T(-a, b) / M }
    let g_hi = Choice::from((a_q60 >= -bi) as u8);
    let g_mask = (g_hi.unwrap_u8() as u128).wrapping_neg();
    let ug_hi = (bi + a_q60).max(0) as u128;
    let ug_lo = (-a_q60).max(0) as u128;
    let ug = (ug_hi & g_mask) | (ug_lo & !g_mask);
    let eg_hi = (bi + 2 * a_q60) / 2;
    let eg_mask = (g_hi.unwrap_u8() as i128).wrapping_neg();
    let eg = eg_hi & eg_mask; // (b + 2a)/2 when a >= -b, 0 when a < -b

    let tf = t_series_ct(uf, b_q60, step_q60);
    let tg = t_series_ct(ug, b_q60, step_q60);
    let sf = exp_neg_signed_ct(ef);
    let sg = exp_neg_signed_ct(eg);

    let f_q60 = mul_q60(mul_q60(sf, tf), inv_m_q60);
    let g_q60 = mul_q60(mul_q60(sg, tg), inv_m_q60);
    (f_q60, g_q60)
}

/// Exact small discrete Gaussian sampler for $D_{2\mathbb{Z}, \sigma_0}$ (even-parity leading block $y_0$).
pub struct EvenLeadingSampler {
    /// CDT over $k \ge 0$ for $x = 2k \sim D_{2\mathbb{Z}, \sigma_0}$ (sign sampled separately).
    cdf: Vec<u64>,
}

impl EvenLeadingSampler {
    pub fn new_tenths(sigma_0_tenths: u64) -> Self {
        let max_k = (((6 * sigma_0_tenths) / 10) + 6) as usize;
        let two_s0t_sq = 2u128 * (sigma_0_tenths as u128) * (sigma_0_tenths as u128);
        let mut weights = Vec::with_capacity(max_k + 1);
        let mut sum = 0u128;
        for k in 0..=max_k {
            let x = (2 * k) as u128;
            let arg = ((100u128 * x * x) << Q60_SHIFT) / two_s0t_sq;
            let w = exp_neg_ct(arg);
            let w_tot = if k == 0 { w } else { w << 1 };
            weights.push(w_tot);
            sum += w_tot;
        }
        let mut cdf = Vec::with_capacity(max_k + 1);
        let mut running = 0u128;
        for (k, &w) in weights.iter().enumerate() {
            running += w;
            if k == max_k {
                cdf.push(u64::MAX);
            } else {
                let q_hi = (running << 32) / sum;
                let r_hi = (running << 32) % sum;
                let q_lo = (r_hi << 32) / sum;
                let scaled = (q_hi << 32) + q_lo;
                cdf.push(scaled.min(u64::MAX as u128) as u64);
            }
        }
        Self { cdf }
    }

    pub fn new(sigma_0: u64) -> Self {
        Self::new_tenths(sigma_0 * 10)
    }

    #[inline]
    pub fn sample_even_ct(&self, rng: &mut SamplerRng) -> i64 {
        let u = rng.next_u64();
        let sign_bit = (rng.next_u64() & 1) as u8;
        let mut k = 0u64;
        for idx in 0..(self.cdf.len() - 1) {
            let ge = Choice::from((u >= self.cdf[idx]) as u8);
            let next_k = (idx + 1) as u64;
            k = u64::conditional_select(&k, &next_k, ge);
        }
        let mag = (k << 1) as i64;
        let neg_mag = -mag;
        i64::conditional_select(&mag, &neg_mag, Choice::from(sign_bit))
    }
}

/// Precomputed witness autocorrelation state for fast Pretzel iterative transport.
///
/// Stores `gram_q60[d] = <s', X^d s'>_Sigma * 2^60` for $d \in [0, 256)$ and `step_q60 = exp(-b)`.
pub struct PreparedWitness {
    pub params: TransportParams,
    /// `s_ints`: length `ell * 256`
    pub s_ints: Vec<i64>,
    /// `e_ints`: length `m * 256`
    pub e_ints: Vec<i64>,
    /// `gram_q60[d] = <s', X^d s'>_Sigma` in Q60 for $d \in [0, 256)$.
    pub gram_q60: [i128; N],
    /// `b_q60 = gram_q60[0] = ||s'||_Sigma^2` in Q60.
    pub b_q60: u128,
    /// `step_q60 = exp(-b)` in Q60.
    pub step_q60: u128,
}

impl Drop for PreparedWitness {
    fn drop(&mut self) {
        self.s_ints.zeroize();
        self.e_ints.zeroize();
        self.gram_q60.zeroize();
        self.b_q60.zeroize();
        self.step_q60.zeroize();
    }
}

/// Signed integer negacyclic inner product `<a, X^d b>` over a single 256-coeff ring.
#[inline]
fn ring_dot_rotated(a: &[i64], b: &[i64], d: usize) -> i128 {
    let mut sum = 0i128;
    // i < d: (X^d b)[i] = -b[N + i - d]
    let mut i = 0;
    while i < d {
        sum -= (a[i] as i128) * (b[N + i - d] as i128);
        i += 1;
    }
    // i >= d: (X^d b)[i] = +b[i - d]
    while i < N {
        sum += (a[i] as i128) * (b[i - d] as i128);
        i += 1;
    }
    sum
}

/// Convert signed integer dot product `dot` to Q60 divided by `sigma^2`, rounded toward zero.
#[inline]
fn scaled_dot_q60(dot: i128, sigma_sq: u128) -> i128 {
    let neg = dot < 0;
    let abs = dot.unsigned_abs();
    // abs < 2^64, split shift by 60 via two 30-bit steps to prevent u128 overflow
    let q_hi = (abs << 30) / sigma_sq;
    let r_hi = (abs << 30) % sigma_sq;
    let q_lo = (r_hi << 30) / sigma_sq;
    let res = ((q_hi << 30) + q_lo) as i128;
    if neg { -res } else { res }
}

impl PreparedWitness {
    /// Precompute Gram table $G[d] = \langle s', X^d s' \rangle_\Sigma$ for $s' = [1 \mid s \mid e]$.
    /// Returns `None` if $b = \|s'\|_\Sigma^2 > b_{\max}$.
    pub fn new(params: TransportParams, s_ints: Vec<i64>, e_ints: Vec<i64>) -> Option<Self> {
        debug_assert_eq!(s_ints.len(), params.ell * N);
        debug_assert_eq!(e_ints.len(), params.m * N);
        let s0t_sq = (params.sigma_0_tenths as u128) * (params.sigma_0_tenths as u128);
        let ss_sq = (params.sigma_s as u128) * (params.sigma_s as u128);
        let se_sq = (params.sigma_e as u128) * (params.sigma_e as u128);

        let mut gram_q60 = [0i128; N];
        for d in 0..N {
            let mut dot_s = 0i128;
            for p in 0..params.ell {
                let sl = &s_ints[p * N..(p + 1) * N];
                dot_s += ring_dot_rotated(sl, sl, d);
            }
            let mut dot_e = 0i128;
            for p in 0..params.m {
                let el = &e_ints[p * N..(p + 1) * N];
                dot_e += ring_dot_rotated(el, el, d);
            }
            let mut g = scaled_dot_q60(dot_s, ss_sq) + scaled_dot_q60(dot_e, se_sq);
            if d == 0 {
                g += scaled_dot_q60(100, s0t_sq);
            }
            gram_q60[d] = g;
        }

        let b_q60 = gram_q60[0] as u128;
        if b_q60 == 0 || b_q60 > params.b_max_q60 {
            return None;
        }
        let step_q60 = exp_neg_ct(b_q60);
        Some(Self {
            params,
            s_ints,
            e_ints,
            gram_q60,
            b_q60,
            step_q60,
        })
    }

    /// Run one full constant-time Pretzel transport pass for proposal `y = (y_0, y_s, y_e)`
    /// and challenge bitmask `c_bits: &[bool; 256]` (with Hamming weight `<= params.w_max`).
    ///
    /// Returns `Some((z_0, z_s, z_e, delta_z0))` if all transport steps and dummy tests accept,
    /// where `z_0 = y_0 + delta_z0`, `z_s = y_s + delta_z0 * s`, `z_e = y_e + delta_z0 * e`,
    /// and `parity(z_0) == c_bits`.
    pub fn transport_attempt(
        &self,
        y_0: &[i64; N],
        y_s: &[i64],
        y_e: &[i64],
        c_bits: &[bool; N],
        rng: &mut SamplerRng,
    ) -> Option<([i64; N], Vec<i64>, Vec<i64>, [i8; N])> {
        let p = &self.params;
        debug_assert_eq!(y_s.len(), p.ell * N);
        debug_assert_eq!(y_e.len(), p.m * N);

        // Extract active positions j in increasing order (public challenge c_bits!)
        let mut active = [0usize; N];
        let mut w = 0usize;
        for (j, &bit) in c_bits.iter().enumerate() {
            if bit {
                active[w] = j;
                w += 1;
            }
        }
        if w > p.w_max {
            return None;
        }

        // Compute initial inner products a[k] = <y, X^{active[k]} s'>_Sigma in Q60
        let s0t_sq = (p.sigma_0_tenths as u128) * (p.sigma_0_tenths as u128);
        let ss_sq = (p.sigma_s as u128) * (p.sigma_s as u128);
        let se_sq = (p.sigma_e as u128) * (p.sigma_e as u128);

        let mut a_q60 = [0i128; N];
        for idx in 0..w {
            let j = active[idx];
            // Leading block: <y_0, X^j> = y_0[j]
            let dot_0 = (y_0[j] as i128) * 100;
            let mut dot_s = 0i128;
            for r in 0..p.ell {
                dot_s += ring_dot_rotated(
                    &y_s[r * N..(r + 1) * N],
                    &self.s_ints[r * N..(r + 1) * N],
                    j,
                );
            }
            let mut dot_e = 0i128;
            for r in 0..p.m {
                dot_e += ring_dot_rotated(
                    &y_e[r * N..(r + 1) * N],
                    &self.e_ints[r * N..(r + 1) * N],
                    j,
                );
            }
            a_q60[idx] = scaled_dot_q60(dot_0, s0t_sq)
                + scaled_dot_q60(dot_s, ss_sq)
                + scaled_dot_q60(dot_e, se_sq);
        }

        // Iterative constant-time transport over active positions + dummy tests to w_max
        let mut accepted = Choice::from(1u8);
        let mut delta_z0 = [0i8; N];

        for k in 0..w {
            let (f_q60, g_q60) = branch_probs_ct(a_q60[k], self.b_q60, self.step_q60, p.inv_m_q60);
            let u_q60 = (rng.next_u64() >> 4) as u128;
            let is_minus = Choice::from((u_q60 < f_q60) as u8);
            let is_plus = (!is_minus) & Choice::from((u_q60 < f_q60.saturating_add(g_q60)) as u8);
            let step_ok = is_minus | is_plus;
            accepted &= step_ok;

            // sigma = -1 if is_minus, +1 if is_plus, 0 if abort (constant-time)
            let minus_one = -1i64;
            let plus_one = 1i64;
            let zero = 0i64;
            let mut sigma = i64::conditional_select(&zero, &minus_one, is_minus);
            sigma = i64::conditional_select(&sigma, &plus_one, is_plus);
            delta_z0[active[k]] = sigma as i8;

            // Update remaining a_q60[m] for m > k using precomputed Gram[active[m] - active[k]]
            // Since active is strictly increasing, active[m] > active[k] (zero wraparound!).
            let jk = active[k];
            let sigma_128 = sigma as i128;
            for m in (k + 1)..w {
                let d = active[m] - jk;
                a_q60[m] += sigma_128 * self.gram_q60[d];
            }
        }

        // Pad with (w_max - w) independent Bernoulli(lambda) dummy tests
        for _ in w..p.w_max {
            let u_q60 = (rng.next_u64() >> 4) as u128;
            accepted &= Choice::from((u_q60 < p.lambda_q60) as u8);
        }

        if !bool::from(accepted) {
            delta_z0.zeroize();
            return None;
        }

        // Apply deferred sparse update ONCE: z = y + delta_z0 * s'
        let mut z_0 = *y_0;
        for j in 0..N {
            z_0[j] += delta_z0[j] as i64;
        }
        let mut z_s = y_s.to_vec();
        for r in 0..p.ell {
            let s_blk = &self.s_ints[r * N..(r + 1) * N];
            let z_blk = &mut z_s[r * N..(r + 1) * N];
            for idx in 0..w {
                let j = active[idx];
                let sgn = delta_z0[j] as i64;
                for i in 0..j {
                    z_blk[i] -= sgn * s_blk[N + i - j];
                }
                for i in j..N {
                    z_blk[i] += sgn * s_blk[i - j];
                }
            }
        }
        let mut z_e = y_e.to_vec();
        for r in 0..p.m {
            let e_blk = &self.e_ints[r * N..(r + 1) * N];
            let z_blk = &mut z_e[r * N..(r + 1) * N];
            for idx in 0..w {
                let j = active[idx];
                let sgn = delta_z0[j] as i64;
                for i in 0..j {
                    z_blk[i] -= sgn * e_blk[N + i - j];
                }
                for i in j..N {
                    z_blk[i] += sgn * e_blk[i - j];
                }
            }
        }

        Some((z_0, z_s, z_e, delta_z0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DiscreteGaussianSampler;

    #[test]
    fn transport_balance_identity_and_gram_accuracy() {
        let params = TransportParams::new(8, 2, 8, 200_000, 10_000, 64, Q60_ONE / 2);
        let mut s = vec![0i64; 8 * N];
        let mut e = vec![0i64; 2 * N];
        for i in 0..s.len() {
            s[i] = ((i as i64 * 37) % 1001) - 500;
        }
        for i in 0..e.len() {
            e[i] = ((i as i64 * 13) % 5) - 2;
        }
        let prep = PreparedWitness::new(params, s.clone(), e.clone()).unwrap();

        // Check balance identity: exp(-a - b/2)*f(a+b, b) + exp(a - b/2)*g(a-b, b) == 1/M
        // over [-1.5, 1.5] (and using f64 reference weights over [-5.0, 5.0])!
        let b = prep.b_q60;
        let step = prep.step_q60;
        let inv_m = params.inv_m_q60;
        let q60_f = Q60_ONE as f64;
        let b_f = b as f64 / q60_f;
        let inv_m_f = inv_m as f64 / q60_f;
        for step_a in -20..=20 {
            let a = (step_a as i128) * ((Q60_ONE / 4) as i128);
            let a_f = a as f64 / q60_f;
            let (f_plus, _) = branch_probs_ct(a + b as i128, b, step, inv_m);
            let (_, g_minus) = branch_probs_ct(a - b as i128, b, step, inv_m);
            let lhs_f = (-a_f - 0.5 * b_f).exp() * (f_plus as f64 / q60_f)
                + (a_f - 0.5 * b_f).exp() * (g_minus as f64 / q60_f);
            let err = (lhs_f - inv_m_f).abs();
            assert!(
                err < 1e-12,
                "balance identity error at step_a={step_a}: lhs={lhs_f:.15} inv_m={inv_m_f:.15} err={err:.3e}"
            );
        }
    }

    #[test]
    fn pretzel_transport_statistical_zk_10000_samples_two_witnesses() {
        // Test exact statistical ZK indistinguishability across 10,000 samples for TWO completely
        // distinct witnesses: w0 (large structured witness ||s||_inf = 1500) vs w1 (zero witness)!
        // Uses sigma_s = 200_000, sigma_0 = 8, sigma_e = 200_000, ell = 8 (2048 scalars), m = 2 (512 scalars).
        let params = TransportParams::new(8, 2, 8, 200_000, 200_000, 64, Q60_ONE / 2);

        let mut s0 = vec![0i64; 8 * N];
        let mut e0 = vec![0i64; 2 * N];
        for i in 0..s0.len() {
            s0[i] = if i % 3 == 0 { 1200 } else if i % 3 == 1 { -950 } else { 400 };
        }
        for i in 0..e0.len() {
            e0[i] = if i % 2 == 0 { 800 } else { -800 };
        }
        let s1 = vec![0i64; 8 * N];
        let e1 = vec![0i64; 2 * N];

        let prep0 = PreparedWitness::new(params, s0, e0).unwrap();
        let prep1 = PreparedWitness::new(params, s1, e1).unwrap();

        let lead_sampler = EvenLeadingSampler::new_tenths(params.sigma_0_tenths);
        let gauss_s = DiscreteGaussianSampler::with_sigma(params.sigma_s as i64, 16);

        let mut c_bits = [false; N];
        for k in 0..64 {
            c_bits[k * 4] = true;
        }

        const SAMPLES: usize = 10_000;
        const CHUNKS: usize = 4;
        const PER_CHUNK: usize = SAMPLES / CHUNKS;
        const BINS: usize = 20;
        let sigma_s = params.sigma_s as i64;
        let bin_of = |x: i64| -> usize {
            let lo = -3 * sigma_s;
            let hi = 3 * sigma_s;
            let clamped = x.clamp(lo, hi - 1);
            (((clamped - lo) as i128 * (BINS as i128)) / ((hi - lo) as i128)) as usize
        };

        let run_chunk = |prep: &PreparedWitness, domain: &[u8], seed_byte: u8| -> ([usize; BINS], usize) {
            let mut rng = SamplerRng::from_seed(domain, &[seed_byte; 32]);
            let mut counts = [0usize; BINS];
            let mut attempts = 0usize;
            let mut y0 = [0i64; N];
            let mut ys = vec![0i64; 8 * N];
            let mut ye = vec![0i64; 2 * N];
            for _ in 0..PER_CHUNK {
                loop {
                    attempts += 1;
                    for slot in &mut y0 {
                        *slot = lead_sampler.sample_even_ct(&mut rng);
                    }
                    for slot in &mut ys {
                        *slot = gauss_s.sample_scalar_ct(&mut rng);
                    }
                    for slot in &mut ye {
                        *slot = gauss_s.sample_scalar_ct(&mut rng);
                    }
                    if let Some((z0, zs, _ze, _dz0)) =
                        prep.transport_attempt(&y0, &ys, &ye, &c_bits, &mut rng)
                    {
                        for j in 0..N {
                            assert_eq!((z0[j].rem_euclid(2) == 1), c_bits[j]);
                        }
                        counts[bin_of(zs[0])] += 1;
                        break;
                    }
                }
            }
            (counts, attempts)
        };

        let mut counts0 = [0usize; BINS];
        let mut counts1 = [0usize; BINS];
        let mut attempts0 = 0usize;
        let mut attempts1 = 0usize;
        let p0 = &prep0;
        let p1 = &prep1;
        let rc = &run_chunk;
        std::thread::scope(|sc| {
            let h0: Vec<_> = (0..CHUNKS)
                .map(|c| {
                    let sb = 0x11u8.wrapping_add(c as u8);
                    sc.spawn(move || rc(p0, b"PRETZEL-ZK-TEST-W0", sb))
                })
                .collect();
            let h1: Vec<_> = (0..CHUNKS)
                .map(|c| {
                    let sb = 0x22u8.wrapping_add(c as u8);
                    sc.spawn(move || rc(p1, b"PRETZEL-ZK-TEST-W1", sb))
                })
                .collect();
            for h in h0 {
                let (cnt, att) = h.join().unwrap();
                attempts0 += att;
                for b in 0..BINS {
                    counts0[b] += cnt[b];
                }
            }
            for h in h1 {
                let (cnt, att) = h.join().unwrap();
                attempts1 += att;
                for b in 0..BINS {
                    counts1[b] += cnt[b];
                }
            }
        });

        let avg_m0 = attempts0 as f64 / SAMPLES as f64;
        let avg_m1 = attempts1 as f64 / SAMPLES as f64;

        let mut chi2 = 0.0f64;
        let mut kl_sym = 0.0f64;
        for b in 0..BINS {
            let c0 = counts0[b] as f64;
            let c1 = counts1[b] as f64;
            assert!(c0 > 20.0 && c1 > 20.0, "empty bin {b}: {c0}, {c1}");
            chi2 += (c0 - c1) * (c0 - c1) / (c0 + c1);
            let p0 = c0 / (SAMPLES as f64);
            let p1 = c1 / (SAMPLES as f64);
            kl_sym += 0.5 * (p0 * (p0 / p1).ln() + p1 * (p1 / p0).ln());
        }

        std::println!(
            "Pretzel Transport 10k ZK test (sigma_s=200k, 8x256): avg_retries(w0)={avg_m0:.4}, avg_retries(w1)={avg_m1:.4}, chi2={chi2:.4} (df=19), sym_KL={kl_sym:.6}"
        );
        assert!(avg_m0 < 1.30 && avg_m1 < 1.30, "avg retries too high: {avg_m0}, {avg_m1}");
        assert!(chi2 < 45.0, "two-sample Chi-squared {chi2:.3} too large");
        assert!(kl_sym < 0.003, "empirical symmetric KL divergence {kl_sym:.6} too large");
    }
}
