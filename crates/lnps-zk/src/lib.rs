//! `lnps-zk`: Constant-time Client Prover & Full Verifier (`no_std` + `alloc`).
//!
//! - `lnps-fold` (`K1=4 -> 128`, `K2=8 -> 16`, `m_s = 16` rings / `4,096` scalars, `161.65b` PQ MSIS,
//!   `Poseidon2-Q64` `t=24` with 2-level causal parallel bulk pre-hash)
//! - Constant-time iterative coset transport (`sigma_0=2.6, sigma_s=sigma_e=40_000`)
//! - Parity-by-construction `z_0 = 2 * q_0 + c_i` (`q_0 in [-16, 15]`, `B_Z0 = 32`)
//! - Quantized commitment labels (`L = 2^45`) + compact local hints
//! - Unified `Poseidon2-Q64` Fiat-Shamir (`seed_c_limbs[0..4]` -> `Fold255` -> `(c_i, flip)`)
//! - Canonical Golomb-Rice `k=15` coding on `z_s` (`FLAG_ZS_RAW` fallback), `B_2^2 = 25e12` (45b slack)
//! - Target wire size `~75.4 KiB` (`<= 80 KiB` hard ceiling).

#![cfg_attr(not(feature = "std"), no_std)]


#[cfg(all(any(feature = "mimalloc", test), not(target_arch = "wasm32")))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

extern crate alloc;

pub mod quantize;
pub mod transport;

use alloc::vec;
use alloc::vec::Vec;
use lnps_fold::{
    DOMAIN_TAG_TAIL, FoldError, FoldParams, FoldProof, M_E_SCALARS, M_S_RINGS, M_S_SCALARS, RANK,
    ROWS, prove_fold, verify_fold_skeleton_factored,
};
use lnps_ring::{Fp64, Fp64Ext2, MODULUS, RING_DIM_256, Rq256, Rq256LimbNtt, ShortNtt256};
use lnps_spend_circuit::{
    CCS_NUM_VARS, CircuitError, CircuitParams, SpendPublicDigests, SpendWitness, build_ccs_witness,
    layout,
};
use lnps_wire::shake256::Shake256;
pub use lnps_wire::{
    B_RE, B_Z0, B_ZS, B2_SQ, CLIENT_Q0_PACKED_BYTES, CLIENT_Z0_PACKED_BYTES, Q0_MAX, Q0_MIN,
    Z0_MAX, Z0_MIN, build_challenge_tail, pack_q0, pack_z0, q0_from_z0_and_c, unpack_q0, unpack_z0,
    z0_from_q0_and_c,
};
use lnps_wire::{
    CLIENT_MAX_HINTS_BYTES, ClientPqProof, FLAG_ZS_RAW, MAX_CLIENT_PROOF_BYTES, PROTOCOL_VERSION,
    PublicInputs, U_LABEL_COEFFS, WireError, decode_zs, derive_c255_from_limbs, encode_zs,
    is_valid_c255,
};
use subtle::{Choice, ConditionallySelectable};
use zeroize::Zeroize;

use crate::quantize::QuantizerParams;
use crate::transport::{EvenLeadingSampler, PreparedWitness, TransportParams};

pub const N_ZK_RINGS: usize = RANK; // 2
pub const N_ZK_ROWS: usize = ROWS; // 512
pub const D_TRUNC: u32 = 8;
pub const QUANT_LABEL_BITS: u32 = 45;

pub const SIGMA_0_TENTHS: u64 = 26; // sigma_0 = 2.6
pub const SIGMA_S: u64 = 40_000;
pub const SIGMA_E: u64 = 40_000;
pub const CDT_STEP_LOG2: u32 = 14;
pub const CDT_BUCKETS: usize = 32;
pub const W_MAX: usize = 128;
pub const B_MAX_Q60: u128 = ((1u128 << 60) * 74) / 100;

pub const DOMAIN_DELTA: &[u8] = b"LNPS-ZK-DELTA";

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ClientVerifyError {
    Wire(WireError),
    Fold(FoldError),
    Circuit(CircuitError),
    MalformedBody,
    NonCanonicalElement,
    InvalidStage1Hash,
    NormBoundExceeded,
    InvalidCommitmentEquation,
    InvalidInnerProdEquation,
}

impl From<WireError> for ClientVerifyError {
    fn from(e: WireError) -> Self {
        Self::Wire(e)
    }
}

impl From<FoldError> for ClientVerifyError {
    fn from(e: FoldError) -> Self {
        Self::Fold(e)
    }
}

impl From<CircuitError> for ClientVerifyError {
    fn from(e: CircuitError) -> Self {
        Self::Circuit(e)
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ClientProveError {
    Circuit(CircuitError),
    Fold(FoldError),
    Wire(WireError),
    SamplingExhausted,
}

impl From<CircuitError> for ClientProveError {
    fn from(e: CircuitError) -> Self {
        Self::Circuit(e)
    }
}

impl From<FoldError> for ClientProveError {
    fn from(e: FoldError) -> Self {
        Self::Fold(e)
    }
}

impl From<WireError> for ClientProveError {
    fn from(e: WireError) -> Self {
        Self::Wire(e)
    }
}

// ---------- Constant-Time Fixed-Point Arithmetic & Discrete Gaussian Sampler ----------

const Q60_SHIFT: u32 = 60;
const Q60_ONE: u128 = 1u128 << Q60_SHIFT;
const LN2_Q60: u128 = 799_144_290_325_165_979;
const INV_LN2_Q60: u128 = 1_663_314_137_230_540_311;

#[inline(always)]
const fn mul_q60_u128(a: u128, b: u128) -> u128 {
    let a_hi = a >> 30;
    let a_lo = a & ((1u128 << 30) - 1);
    let b_hi = b >> 30;
    let b_lo = b & ((1u128 << 30) - 1);
    let p_hi = a_hi * b_hi;
    let p_mid = a_hi * b_lo + a_lo * b_hi;
    let p_lo = a_lo * b_lo;
    p_hi + (p_mid >> 30) + (p_lo >> 60)
}

/// Constant-time `exp(-x)` for `x >= 0` in Q60. Zero secret-dependent branches or divisions.
#[inline]
pub fn exp_neg_ct(x_q60: u128) -> u128 {
    const INV_N_Q60: [u128; 19] = [
        0,
        1u128 << 60,
        (1u128 << 60) / 2,
        (1u128 << 60) / 3,
        (1u128 << 60) / 4,
        (1u128 << 60) / 5,
        (1u128 << 60) / 6,
        (1u128 << 60) / 7,
        (1u128 << 60) / 8,
        (1u128 << 60) / 9,
        (1u128 << 60) / 10,
        (1u128 << 60) / 11,
        (1u128 << 60) / 12,
        (1u128 << 60) / 13,
        (1u128 << 60) / 14,
        (1u128 << 60) / 15,
        (1u128 << 60) / 16,
        (1u128 << 60) / 17,
        (1u128 << 60) / 18,
    ];

    let saturated = ((x_q60 >= (64u128 << Q60_SHIFT)) as u128).wrapping_neg();
    let clamped = (x_q60 & !saturated) | ((64u128 << Q60_SHIFT) & saturated);

    let k = (((clamped >> 30) * (INV_LN2_Q60 >> 30)) >> Q60_SHIFT) as u32;
    let mut f = clamped.saturating_sub((k as u128) * LN2_Q60);
    let ge_ln2 = ((f >= LN2_Q60) as u128).wrapping_neg();
    f -= LN2_Q60 & ge_ln2;
    let k = k + ((ge_ln2 & 1) as u32);

    let mut acc: u128 = Q60_ONE;
    let mut n = 18usize;
    while n >= 1 {
        let prod = mul_q60_u128(f, acc);
        let div = mul_q60_u128(prod, INV_N_Q60[n]);
        acc = Q60_ONE.saturating_sub(div);
        n -= 1;
    }

    let mut res = acc;
    for bit in 0..7u32 {
        let do_shift = (((k >> bit) & 1) as u128).wrapping_neg();
        let shift_amt = 1u32 << bit;
        let shifted = if shift_amt >= 128 { 0 } else { res >> shift_amt };
        res = (res & !do_shift) | (shifted & do_shift);
    }
    res & !saturated
}

struct GaussianCdt {
    cdf: [u64; CDT_BUCKETS],
    step_log2: u32,
}

impl GaussianCdt {
    fn build(sigma: i64, step_log2: u32) -> Self {
        let step = 1u128 << step_log2;
        let two_sigma2 = 2u128 * (sigma as u128) * (sigma as u128);
        let mut weights = [0u128; CDT_BUCKETS];
        let mut sum = 0u128;
        for q in 0..CDT_BUCKETS {
            let x = (q as u128) * step;
            let arg_q60 = ((x * x) << Q60_SHIFT) / two_sigma2;
            let w = exp_neg_ct(arg_q60);
            weights[q] = w;
            sum += w;
        }
        let mut cdf = [0u64; CDT_BUCKETS];
        let mut running = 0u128;
        for q in 0..CDT_BUCKETS {
            running += weights[q];
            if q == CDT_BUCKETS - 1 {
                cdf[q] = u64::MAX;
            } else {
                let scaled = (running << 60) / (sum >> 4);
                cdf[q] = scaled.min(u64::MAX as u128) as u64;
            }
        }
        Self { cdf, step_log2 }
    }

    #[inline]
    fn sample_bucket_ct(&self, u: u64) -> usize {
        let mut q = 0u64;
        for idx in 0..(CDT_BUCKETS - 1) {
            let ge = Choice::from((u >= self.cdf[idx]) as u8);
            let next_q = (idx + 1) as u64;
            q = u64::conditional_select(&q, &next_q, ge);
        }
        q as usize
    }
}

pub struct SamplerRng {
    xof: blake3::OutputReader,
    buf: [u8; 4096],
    pos: usize,
}

impl SamplerRng {
    pub fn from_seed(domain: &[u8], seed: &[u8; 32]) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(domain);
        h.update(seed);
        let mut xof = h.finalize_xof();
        let mut buf = [0u8; 4096];
        xof.fill(&mut buf);
        Self { xof, buf, pos: 0 }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        if self.pos + 8 > self.buf.len() {
            self.xof.fill(&mut self.buf);
            self.pos = 0;
        }
        let v = u64::from_le_bytes(self.buf[self.pos..self.pos + 8].try_into().unwrap());
        self.pos += 8;
        v
    }
}

impl Drop for SamplerRng {
    fn drop(&mut self) {
        self.buf.zeroize();
    }
}

pub struct DiscreteGaussianSampler {
    cdt: GaussianCdt,
    two_sigma2: u128,
}

impl DiscreteGaussianSampler {
    pub fn with_sigma(sigma: i64, step_log2: u32) -> Self {
        Self {
            cdt: GaussianCdt::build(sigma, step_log2),
            two_sigma2: 2u128 * (sigma as u128) * (sigma as u128),
        }
    }

    #[inline]
    pub fn sample_scalar_ct(&self, rng: &mut SamplerRng) -> i64 {
        let step = 1u128 << self.cdt.step_log2;
        let step_mask = (1u64 << self.cdt.step_log2) - 1;
        loop {
            let u_cdt = rng.next_u64();
            let u_off_sign = rng.next_u64();
            let u_acc = rng.next_u64();

            let q = self.cdt.sample_bucket_ct(u_cdt) as u128;
            let r = (u_off_sign & step_mask) as u128;
            let sign_bit = ((u_off_sign >> 63) & 1) as u8;

            let qk = q * step;
            let diff = 2u128 * qk * r + r * r;
            let arg_q60 = (diff << Q60_SHIFT) / self.two_sigma2;
            let prob_q60 = exp_neg_ct(arg_q60);

            let acc_cond = Choice::from((((u_acc >> 4) as u128) < prob_q60) as u8);
            let mag = (qk + r) as i64;
            let is_zero_neg = Choice::from(((mag == 0) & (sign_bit == 1)) as u8);
            let accepted = acc_cond & !is_zero_neg;

            if bool::from(accepted) {
                let neg_mag = -mag;
                return i64::conditional_select(&mag, &neg_mag, Choice::from(sign_bit));
            }
        }
    }

    pub fn sample_vec(&self, rng: &mut SamplerRng, len: usize) -> Vec<i64> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.sample_scalar_ct(rng));
        }
        out
    }
}

// ---------- Truncation, Packing & Hint Codecs ----------

/// Centered power-of-two rounding mod $p = 2^{64} - 59$ with $d = 8$:
/// splits canonical $v \in [0, p)$ into $(u_1, u_0)$ with:
/// - $2^8 u_1 + u_0 \equiv v \pmod p$
/// - $u_0 \in [-128, +127]$
/// - $u_1 \in [0, 2^{56})$
#[inline]
pub fn power2_round_d8(u: Fp64) -> (u64, i64) {
    let v = u.to_u64();
    if v >= MODULUS - 128 {
        (0u64, (v as i128 - MODULUS as i128) as i64)
    } else {
        let u1 = (v + 128) >> 8;
        let u0 = (v as i128) - ((u1 as i128) << 8);
        debug_assert!(u1 < (1u64 << 56));
        debug_assert!((-128..=127).contains(&u0));
        (u1, u0 as i64)
    }
}

/// Compute `2^8 * u1_rq` as `[Rq256; 2]` and `(u1_fp, u0_ints)` from `u_i: &[Rq256; 2]`.
pub fn split_u_trunc(
    u_i: &[Rq256; N_ZK_RINGS],
) -> ([Rq256; N_ZK_RINGS], [Fp64; N_ZK_ROWS], [i64; N_ZK_ROWS]) {
    let mut u1_scaled = [Rq256::ZERO; N_ZK_RINGS];
    let mut u1_fp = [Fp64::ZERO; N_ZK_ROWS];
    let mut u0_ints = [0i64; N_ZK_ROWS];
    for r in 0..N_ZK_RINGS {
        let mut coeffs = [Fp64::ZERO; RING_DIM_256];
        for j in 0..RING_DIM_256 {
            let (u1, u0) = power2_round_d8(u_i[r].coeffs[j]);
            let idx = r * RING_DIM_256 + j;
            u1_fp[idx] = Fp64::from_canonical_u64(u1);
            u0_ints[idx] = u0;
            coeffs[j] = Fp64::from_u64(u1 << 8);
        }
        u1_scaled[r] = Rq256::from_coeffs(coeffs);
    }
    (u1_scaled, u1_fp, u0_ints)
}

/// Encode `512` ternary hints `h in {-1, 0, +1}`:
/// `64 B` primary bitmask (`1` iff `h[k] != 0`) + `ceil(nz / 8)` sign bytes (`0 -> +1`, `1 -> -1`).
pub fn encode_u_hints(hints: &[i8; U_LABEL_COEFFS]) -> Vec<u8> {
    let mut mask = [0u8; 64];
    let mut signs = Vec::with_capacity(64);
    let mut nz = 0usize;
    let mut cur_sign_byte = 0u8;
    for (k, &h) in hints.iter().enumerate() {
        if h != 0 {
            mask[k >> 3] |= 1u8 << (k & 7);
            if h < 0 {
                cur_sign_byte |= 1u8 << (nz & 7);
            }
            nz += 1;
            if (nz & 7) == 0 {
                signs.push(cur_sign_byte);
                cur_sign_byte = 0;
            }
        }
    }
    if (nz & 7) != 0 {
        signs.push(cur_sign_byte);
    }
    let mut out = Vec::with_capacity(64 + signs.len());
    out.extend_from_slice(&mask);
    out.extend_from_slice(&signs);
    debug_assert!(out.len() <= CLIENT_MAX_HINTS_BYTES);
    out
}

/// Canonical decoder for `encode_u_hints`, rejecting malformed length or non-zero trailing sign bits.
pub fn decode_u_hints(bytes: &[u8]) -> Result<[i8; U_LABEL_COEFFS], ClientVerifyError> {
    if bytes.len() < 64 || bytes.len() > CLIENT_MAX_HINTS_BYTES {
        return Err(ClientVerifyError::MalformedBody);
    }
    let mask = &bytes[0..64];
    let sign_bytes = &bytes[64..];
    let nz: usize = mask.iter().map(|b| b.count_ones() as usize).sum();
    if sign_bytes.len() != nz.div_ceil(8) {
        return Err(ClientVerifyError::MalformedBody);
    }
    let rem = nz & 7;
    if rem != 0 && (sign_bytes[sign_bytes.len() - 1] >> rem) != 0 {
        return Err(ClientVerifyError::MalformedBody);
    }
    let mut hints = [0i8; U_LABEL_COEFFS];
    let mut nz_idx = 0usize;
    for k in 0..U_LABEL_COEFFS {
        if ((mask[k >> 3] >> (k & 7)) & 1) != 0 {
            let is_neg = (sign_bytes[nz_idx >> 3] >> (nz_idx & 7)) & 1;
            hints[k] = if is_neg == 1 { -1 } else { 1 };
            nz_idx += 1;
        }
    }
    Ok(hints)
}

// ---------- Client Public Parameters & Prover / Verifier ----------

/// Canonical client public parameters.
#[derive(Clone, Debug)]
pub struct ClientPublicParams {
    pub seed_32b: [u8; 32],
    pub circuit: CircuitParams,
    pub fold: FoldParams,
    pub delta: [Rq256; N_ZK_RINGS],
}

impl ClientPublicParams {
    pub fn from_seed(seed_32b: [u8; 32]) -> Self {
        let s_c = Shake256::digest::<32>(&[b"LNPS-PP-CIRCUIT".as_slice(), &seed_32b].concat());
        let s_f = Shake256::digest::<32>(&[b"LNPS-PP-FOLD".as_slice(), &seed_32b].concat());

        let mut h_d = Shake256::new();
        h_d.update(DOMAIN_DELTA);
        h_d.update(&seed_32b);
        let mut r_d = h_d.finalize_xof();
        let mut raw_d = [0u8; N_ZK_ROWS * 8];
        r_d.read(&mut raw_d);
        let mut delta = [Rq256::ZERO; N_ZK_RINGS];
        for r in 0..N_ZK_RINGS {
            let mut coeffs = [Fp64::ZERO; RING_DIM_256];
            for j in 0..RING_DIM_256 {
                let off = (r * RING_DIM_256 + j) * 8;
                coeffs[j] =
                    Fp64::from_u64(u64::from_le_bytes(raw_d[off..off + 8].try_into().unwrap()));
            }
            delta[r] = Rq256::from_coeffs(coeffs);
        }

        Self {
            seed_32b,
            circuit: CircuitParams::from_seed(s_c),
            fold: FoldParams::from_seed(s_f),
            delta,
        }
    }
}

struct PrecomputedG256 {
    c0_ntt: Vec<Rq256LimbNtt>,
    c1_ntt: Vec<Rq256LimbNtt>,
}

impl PrecomputedG256 {
    fn from_g(g: &[Fp64Ext2]) -> Self {
        debug_assert_eq!(g.len(), M_S_SCALARS);
        let mut c0_ntt = Vec::with_capacity(M_S_RINGS);
        let mut c1_ntt = Vec::with_capacity(M_S_RINGS);
        for j in 0..M_S_RINGS {
            let gj = &g[j * RING_DIM_256..(j + 1) * RING_DIM_256];
            let mut t0 = [Fp64::ZERO; RING_DIM_256];
            let mut t1 = [Fp64::ZERO; RING_DIM_256];
            t0[0] = gj[0].c0;
            t1[0] = gj[0].c1;
            for t in 1..RING_DIM_256 {
                t0[RING_DIM_256 - t] = gj[t].c0.neg();
                t1[RING_DIM_256 - t] = gj[t].c1.neg();
            }
            c0_ntt.push(Rq256LimbNtt::from_rq256(&Rq256::from_coeffs(t0)));
            c1_ntt.push(Rq256LimbNtt::from_rq256(&Rq256::from_coeffs(t1)));
        }
        Self { c0_ntt, c1_ntt }
    }

    fn eval_from_ntts(&self, y_ntts: &[ShortNtt256]) -> [Fp64Ext2; RING_DIM_256] {
        let r0 = Rq256LimbNtt::dot_short(&self.c0_ntt, y_ntts);
        let r1 = Rq256LimbNtt::dot_short(&self.c1_ntt, y_ntts);
        let mut out = [Fp64Ext2::ZERO; RING_DIM_256];
        for i in 0..RING_DIM_256 {
            out[i] = Fp64Ext2::new(r0.coeffs[i], r1.coeffs[i]);
        }
        out
    }
}

fn mul_ext2_rq256_by_short(
    poly: &[Fp64Ext2; RING_DIM_256],
    short_z0: &[i64; RING_DIM_256],
) -> [Fp64Ext2; RING_DIM_256] {
    let mut c0_arr = [Fp64::ZERO; RING_DIM_256];
    let mut c1_arr = [Fp64::ZERO; RING_DIM_256];
    for i in 0..RING_DIM_256 {
        c0_arr[i] = poly[i].c0;
        c1_arr[i] = poly[i].c1;
    }
    let p0 = Rq256::from_coeffs(c0_arr).mul_by_short_i64(short_z0);
    let p1 = Rq256::from_coeffs(c1_arr).mul_by_short_i64(short_z0);
    let mut out = [Fp64Ext2::ZERO; RING_DIM_256];
    for i in 0..RING_DIM_256 {
        out[i] = Fp64Ext2::new(p0.coeffs[i], p1.coeffs[i]);
    }
    out
}

#[inline]
fn eval_g_zs_factored(
    eq2_ring: &[Fp64Ext2; M_S_RINGS],
    g_base: &[Fp64Ext2; RING_DIM_256],
    z_s: &[i64],
) -> [Fp64Ext2; RING_DIM_256] {
    let mut comb_c0 = [Fp64::ZERO; RING_DIM_256];
    let mut comb_c1 = [Fp64::ZERO; RING_DIM_256];
    for j in 0..RING_DIM_256 {
        let mut acc0 = 0i128;
        let mut acc1 = 0i128;
        for col in 0..M_S_RINGS {
            let zv = z_s[col * RING_DIM_256 + j] as i128;
            let er = eq2_ring[col];
            acc0 += (er.c0.to_u64() as i128) * zv;
            acc1 += (er.c1.to_u64() as i128) * zv;
        }
        comb_c0[j] = Fp64::from_i128(acc0);
        comb_c1[j] = Fp64::from_i128(acc1);
    }

    let mut t0 = [Fp64::ZERO; RING_DIM_256];
    let mut t1 = [Fp64::ZERO; RING_DIM_256];
    t0[0] = g_base[0].c0;
    t1[0] = g_base[0].c1;
    for t in 1..RING_DIM_256 {
        t0[RING_DIM_256 - t] = g_base[t].c0.neg();
        t1[RING_DIM_256 - t] = g_base[t].c1.neg();
    }
    let rt0 = Rq256::from_coeffs(t0);
    let rt1 = Rq256::from_coeffs(t1);
    let rc0 = Rq256::from_coeffs(comb_c0);
    let rc1 = Rq256::from_coeffs(comb_c1);

    let p00 = rt0.mul(&rc0);
    let p11 = rt1.mul(&rc1);
    let psum = rt0.add(&rt1).mul(&rc0.add(&rc1));

    let mut out = [Fp64Ext2::ZERO; RING_DIM_256];
    for j in 0..RING_DIM_256 {
        let a = p00.coeffs[j];
        let b = p11.coeffs[j];
        let c0 = a.add(b).add(b);
        let c1 = psum.coeffs[j].sub(a).sub(b);
        out[j] = Fp64Ext2::new(c0, c1);
    }
    out
}

/// Verified & decoded components of a `ClientPqProof` ready for Akita batch aggregator `(G, V)` packing.
#[derive(Clone, Debug)]
pub struct VerifiedClientExtract {
    pub fold_proof: FoldProof,
    pub u_i: [Rq256; N_ZK_RINGS],
    pub u1_fp: [Fp64; N_ZK_ROWS],
    pub u0_ints: [i64; N_ZK_ROWS],
    pub u_quant_i: [u64; U_LABEL_COEFFS],
    pub u_hints: [i8; U_LABEL_COEFFS],
    /// Exact parity-by-construction quotient `q_0 in [-16, 15]` (`5` binary slices in Akita batch aggregator `G`),
    /// satisfying `z_0 = 2 * q_0 + c_i`.
    pub q_0: [i64; RING_DIM_256],
    pub z_0: [i64; RING_DIM_256],
    pub z_s: Vec<i64>,
    pub r_e: [i64; N_ZK_ROWS],
    pub l2_sq: u128,
    pub l2_slack: u64,
    pub p_s: [Fp64Ext2; RING_DIM_256],
    pub p_y: [Fp64Ext2; RING_DIM_256],
    /// `4` canonical `Fp64` limbs squeezed directly from `FoldTranscript` after absorbing `tail`.
    pub seed_c_limbs: [Fp64; 4],
    /// Little-endian `32`-byte encoding of `seed_c_limbs`.
    pub seed_c: [u8; 32],
    /// Challenge polynomial in `C_255` from `fold255(&seed_c)`.
    pub c_i: [u8; RING_DIM_256],
    /// `Fold255` complement bit (`0` or `1`).
    pub c_flip: u8,
    /// Exact sequential `FoldTranscript` permutation count (`== 80`).
    pub transcript_perm_count: usize,
}

pub fn prove_client_proof(
    pp: &ClientPublicParams,
    pub_inputs: &PublicInputs,
    witness: &SpendWitness,
    rng_seed_32b: &[u8; 32],
) -> Result<ClientPqProof, ClientProveError> {
    let mut blind_seed =
        Shake256::digest::<32>(&[b"LNPS-ZK-BLIND".as_slice(), rng_seed_32b].concat());
    let (mut w, digests) = build_ccs_witness(witness, &pp.circuit, pub_inputs, &blind_seed)?;
    let mut tail_h = Shake256::new();
    tail_h.update(b"LNPS-ZK-TAIL-BLIND");
    tail_h.update(&blind_seed);
    let mut tail_r = tail_h.finalize_xof();
    let tail_bits = CCS_NUM_VARS - layout::NUM_BINARY_VARS;
    let mut tail_bytes = vec![0u8; tail_bits.div_ceil(8)];
    tail_r.read(&mut tail_bytes);
    for idx in 0..tail_bits {
        w[layout::NUM_BINARY_VARS + idx] = (tail_bytes[idx >> 3] >> (idx & 7)) & 1;
    }
    blind_seed.zeroize();
    tail_bytes.zeroize();

    let mut fold_out_opt = None;
    for fold_try in 0u64..16 {
        let err_seed = Shake256::digest::<32>(
            &[
                b"LNPS-FOLD-ERR".as_slice(),
                rng_seed_32b,
                &fold_try.to_le_bytes(),
            ]
            .concat(),
        );
        match prove_fold(&pp.circuit, &pp.fold, pub_inputs, &digests, &w, &err_seed) {
            Ok(out) => {
                fold_out_opt = Some(out);
                break;
            }
            Err(FoldError::WitnessNormExceeded) => continue,
            Err(e) => {
                w.zeroize();
                return Err(ClientProveError::Fold(e));
            }
        }
    }
    w.zeroize();
    let mut fold_out = fold_out_opt.ok_or(ClientProveError::SamplingExhausted)?;

    let (u1_scaled, u1_fp, _u0_ints) = split_u_trunc(&fold_out.u_i);

    let pre_g = PrecomputedG256::from_g(&fold_out.g_final);
    let s_ntts: Vec<ShortNtt256> = (0..M_S_RINGS)
        .map(|c| {
            ShortNtt256::from_i64_slice(&fold_out.s_i_ints[c * RING_DIM_256..(c + 1) * RING_DIM_256])
        })
        .collect();
    let p_s = pre_g.eval_from_ntts(&s_ntts);
    debug_assert_eq!(p_s[0], fold_out.v_final);
    let p_s_rest = p_s[1..].to_vec();

    let base_transcript = fold_out.transcript.clone();

    let t_params = TransportParams::new_tenths(
        M_S_RINGS,
        N_ZK_RINGS,
        SIGMA_0_TENTHS,
        SIGMA_S,
        SIGMA_E,
        W_MAX,
        B_MAX_Q60,
    );
    let prep_wit = PreparedWitness::new(
        t_params,
        fold_out.s_i_ints.clone(),
        fold_out.e_i_ints.clone(),
    )
    .ok_or(ClientProveError::SamplingExhausted)?;

    let lead_sampler = EvenLeadingSampler::new_tenths(SIGMA_0_TENTHS);
    let gauss_se = DiscreteGaussianSampler::with_sigma(SIGMA_S as i64, CDT_STEP_LOG2);
    let quant = QuantizerParams::new(QUANT_LABEL_BITS);
    let mut rng = SamplerRng::from_seed(b"LNPS-ZK-TRANSPORT-RNG", rng_seed_32b);

    let mut y_0 = [0i64; RING_DIM_256];
    let mut y_s = vec![0i64; M_S_SCALARS];
    let mut y_e = vec![0i64; M_E_SCALARS];

    for _attempt in 0..512 {
        for slot in &mut y_0 {
            *slot = lead_sampler.sample_even_ct(&mut rng);
        }
        for slot in &mut y_s {
            *slot = gauss_se.sample_scalar_ct(&mut rng);
        }
        for slot in &mut y_e {
            *slot = gauss_se.sample_scalar_ct(&mut rng);
        }

        let y_s_ntts: Vec<ShortNtt256> = (0..M_S_RINGS)
            .map(|c| ShortNtt256::from_i64_slice(&y_s[c * RING_DIM_256..(c + 1) * RING_DIM_256]))
            .collect();
        let a0_ys = [
            Rq256LimbNtt::dot_short(&pp.fold.a0_ntt[0..M_S_RINGS], &y_s_ntts),
            Rq256LimbNtt::dot_short(&pp.fold.a0_ntt[M_S_RINGS..2 * M_S_RINGS], &y_s_ntts),
        ];

        let mut u_quant_i = [0u64; U_LABEL_COEFFS];
        for r in 0..N_ZK_RINGS {
            let u1_y0 = u1_scaled[r].mul_by_short_i64(&y_0);
            for j in 0..RING_DIM_256 {
                let w_val = a0_ys[r].coeffs[j]
                    .sub(u1_y0.coeffs[j])
                    .add(Fp64::from_i64(y_e[r * RING_DIM_256 + j]))
                    .add(pp.delta[r].coeffs[j]);
                u_quant_i[r * RING_DIM_256 + j] = quant.q_label(w_val);
            }
        }

        let g_ys = pre_g.eval_from_ntts(&y_s_ntts);
        let ps_y0 = mul_ext2_rq256_by_short(&p_s, &y_0);
        let mut p_y = [Fp64Ext2::ZERO; RING_DIM_256];
        for j in 0..RING_DIM_256 {
            p_y[j] = g_ys[j] - ps_y0[j];
        }

        let tail = build_challenge_tail(&u1_fp, &p_s_rest, &p_y, &u_quant_i);
        let mut tr_attempt = base_transcript.clone();
        tr_attempt.absorb_tree_fp64(DOMAIN_TAG_TAIL, &tail);
        let seed_c_limbs = tr_attempt.squeeze_seed_c_limbs();
        let (_seed_c, c_i, _c_flip) = derive_c255_from_limbs(&seed_c_limbs);
        let mut c_bool = [false; RING_DIM_256];
        for j in 0..RING_DIM_256 {
            c_bool[j] = c_i[j] != 0;
        }

        let Some((z_0, z_s, _z_e, _dz0)) =
            prep_wit.transport_attempt(&y_0, &y_s, &y_e, &c_bool, &mut rng)
        else {
            continue;
        };

        // Enforce parity-by-construction quotient q_0 in [-16, 15] (z_0 in [-32, 31]) & |z_s| <= B_ZS
        let Some(_q_0) = q0_from_z0_and_c(&z_0, &c_i) else {
            continue;
        };
        if z_s.iter().any(|&v| v.abs() > B_ZS) {
            continue;
        }

        let z_s_ntts: Vec<ShortNtt256> = (0..M_S_RINGS)
            .map(|c| ShortNtt256::from_i64_slice(&z_s[c * RING_DIM_256..(c + 1) * RING_DIM_256]))
            .collect();
        let a0_zs = [
            Rq256LimbNtt::dot_short(&pp.fold.a0_ntt[0..M_S_RINGS], &z_s_ntts),
            Rq256LimbNtt::dot_short(&pp.fold.a0_ntt[M_S_RINGS..2 * M_S_RINGS], &z_s_ntts),
        ];

        let mut hints = [0i8; U_LABEL_COEFFS];
        let mut r_e = [0i64; N_ZK_ROWS];
        let mut hint_ok = true;
        for r in 0..N_ZK_RINGS {
            let u1_z0 = u1_scaled[r].mul_by_short_i64(&z_0);
            for j in 0..RING_DIM_256 {
                let idx = r * RING_DIM_256 + j;
                let x_val = a0_zs[r].coeffs[j]
                    .sub(u1_z0.coeffs[j])
                    .add(pp.delta[r].coeffs[j]);
                let Some(h) = quant.make_hint(u_quant_i[idx], x_val) else {
                    hint_ok = false;
                    break;
                };
                hints[idx] = h;
                let re_val = quant.recover_residual(u_quant_i[idx], x_val);
                if re_val.abs() > B_RE {
                    hint_ok = false;
                    break;
                }
                r_e[idx] = re_val;
            }
            if !hint_ok {
                break;
            }
        }
        if !hint_ok {
            continue;
        }

        let mut l2_sq = 0u128;
        for &v in &z_s {
            l2_sq += (v as i128 * v as i128) as u128;
        }
        for &v in &r_e {
            l2_sq += (v as i128 * v as i128) as u128;
        }
        if l2_sq > B2_SQ {
            continue;
        }

        let z_0_packed = pack_z0(&z_0);
        let (flags, z_s_coded) = encode_zs(&z_s).map_err(|_| ClientProveError::SamplingExhausted)?;
        let u_hints = encode_u_hints(&hints);

        fold_out.s_i_ints.zeroize();
        fold_out.e_i_ints.zeroize();
        y_0.zeroize();
        y_s.zeroize();
        y_e.zeroize();

        let proof = ClientPqProof {
            version: PROTOCOL_VERSION,
            flags,
            reserved: [0u8; 14],
            digests_bytes: fold_out.proof.digests.to_bytes(),
            t1: fold_out.proof.t1,
            r1_row_sc: fold_out.proof.r1_row_sc,
            r1_row_evals: fold_out.proof.r1_row_evals,
            r1_col_sc: fold_out.proof.r1_col_sc,
            r1_col_w_eval: fold_out.proof.r1_col_w_eval,
            p1_coeffs: fold_out.proof.p1_coeffs,
            u2: fold_out.proof.u2,
            r2_sc: fold_out.proof.r2_sc,
            r2_w_eval: fold_out.proof.r2_w_eval,
            p2_coeffs: fold_out.proof.p2_coeffs,
            p_s_rest,
            z_0_packed,
            z_s_coded,
            u_hints,
        };
        if proof
            .to_bytes()
            .map(|b| b.len() > MAX_CLIENT_PROOF_BYTES)
            .unwrap_or(true)
        {
            return Err(ClientProveError::SamplingExhausted);
        }
        return Ok(proof);
    }

    fold_out.s_i_ints.zeroize();
    fold_out.e_i_ints.zeroize();
    y_0.zeroize();
    y_s.zeroize();
    y_e.zeroize();
    Err(ClientProveError::SamplingExhausted)
}

pub fn verify_client_proof_extract(
    pp: &ClientPublicParams,
    pub_inputs: &PublicInputs,
    proof: &ClientPqProof,
) -> Result<VerifiedClientExtract, ClientVerifyError> {
    if proof.version != PROTOCOL_VERSION {
        return Err(ClientVerifyError::Wire(WireError::UnsupportedVersion));
    }
    if (proof.flags & !FLAG_ZS_RAW) != 0 || proof.reserved != [0u8; 14] {
        return Err(ClientVerifyError::Wire(WireError::NonZeroPadding));
    }
    let digests = SpendPublicDigests::from_bytes(&proof.digests_bytes)
        .map_err(|_| ClientVerifyError::MalformedBody)?;
    if proof.p_s_rest.len() != RING_DIM_256 - 1
        || proof.z_0_packed.len() != CLIENT_Z0_PACKED_BYTES
        || proof.u_hints.len() > CLIENT_MAX_HINTS_BYTES
    {
        return Err(ClientVerifyError::MalformedBody);
    }
    let z_0 = unpack_z0(&proof.z_0_packed);
    let z_s = decode_zs(proof.flags, &proof.z_s_coded)
        .map_err(|_| ClientVerifyError::MalformedBody)?;
    let u_hints = decode_u_hints(&proof.u_hints)?;

    let fold_proof = FoldProof {
        digests,
        t1: proof.t1.clone(),
        r1_row_sc: proof.r1_row_sc.clone(),
        r1_row_evals: proof.r1_row_evals,
        r1_col_sc: proof.r1_col_sc.clone(),
        r1_col_w_eval: proof.r1_col_w_eval,
        p1_coeffs: proof.p1_coeffs.clone(),
        u2: proof.u2.clone(),
        r2_sc: proof.r2_sc.clone(),
        r2_w_eval: proof.r2_w_eval,
        p2_coeffs: proof.p2_coeffs.clone(),
    };

    let mut fold_v =
        verify_fold_skeleton_factored(&pp.circuit, &pp.fold, pub_inputs, &fold_proof)?;

    let (u1_scaled, u1_fp, u0_ints) = split_u_trunc(&fold_v.u_i);

    let z_s_ntts: Vec<ShortNtt256> = (0..M_S_RINGS)
        .map(|c| ShortNtt256::from_i64_slice(&z_s[c * RING_DIM_256..(c + 1) * RING_DIM_256]))
        .collect();
    let a0_zs = [
        Rq256LimbNtt::dot_short(&pp.fold.a0_ntt[0..M_S_RINGS], &z_s_ntts),
        Rq256LimbNtt::dot_short(&pp.fold.a0_ntt[M_S_RINGS..2 * M_S_RINGS], &z_s_ntts),
    ];

    let quant = QuantizerParams::new(QUANT_LABEL_BITS);
    let mut u_quant_i = [0u64; U_LABEL_COEFFS];
    let mut r_e = [0i64; N_ZK_ROWS];
    for r in 0..N_ZK_RINGS {
        let u1_z0 = u1_scaled[r].mul_by_short_i64(&z_0);
        for j in 0..RING_DIM_256 {
            let idx = r * RING_DIM_256 + j;
            let x_val = a0_zs[r].coeffs[j]
                .sub(u1_z0.coeffs[j])
                .add(pp.delta[r].coeffs[j]);
            let label = quant.use_hint_branchless(x_val, u_hints[idx]);
            u_quant_i[idx] = label;
            let re_val = quant.recover_residual(label, x_val);
            if re_val.abs() > B_RE {
                return Err(ClientVerifyError::NormBoundExceeded);
            }
            r_e[idx] = re_val;
        }
    }

    let mut l2_sq = 0u128;
    for &v in &z_s {
        l2_sq += (v as i128 * v as i128) as u128;
    }
    for &v in &r_e {
        l2_sq += (v as i128 * v as i128) as u128;
    }
    if l2_sq > B2_SQ {
        return Err(ClientVerifyError::NormBoundExceeded);
    }
    let l2_slack = (B2_SQ - l2_sq) as u64;

    let mut p_s = [Fp64Ext2::ZERO; RING_DIM_256];
    p_s[0] = fold_v.v_final;
    p_s[1..].copy_from_slice(&proof.p_s_rest);

    let g_zs = eval_g_zs_factored(&fold_v.eq2_ring, &fold_v.g_base, &z_s);
    let ps_z0 = mul_ext2_rq256_by_short(&p_s, &z_0);
    let mut p_y = [Fp64Ext2::ZERO; RING_DIM_256];
    for j in 0..RING_DIM_256 {
        p_y[j] = g_zs[j] - ps_z0[j];
    }

    let tail = build_challenge_tail(&u1_fp, &proof.p_s_rest, &p_y, &u_quant_i);
    fold_v.transcript.absorb_tree_fp64(DOMAIN_TAG_TAIL, &tail);
    let seed_c_limbs = fold_v.transcript.squeeze_seed_c_limbs();
    let transcript_perm_count = fold_v.transcript.perm_count();

    let (seed_c, c_i, c_flip) = derive_c255_from_limbs(&seed_c_limbs);
    if !is_valid_c255(&c_i) {
        return Err(ClientVerifyError::InvalidStage1Hash);
    }

    let Some(q_0) = q0_from_z0_and_c(&z_0, &c_i) else {
        return Err(ClientVerifyError::InvalidCommitmentEquation);
    };
    debug_assert_eq!(z0_from_q0_and_c(&q_0, &c_i), z_0);

    Ok(VerifiedClientExtract {
        fold_proof,
        u_i: fold_v.u_i,
        u1_fp,
        u0_ints,
        u_quant_i,
        u_hints,
        q_0,
        z_0,
        z_s,
        r_e,
        l2_sq,
        l2_slack,
        p_s,
        p_y,
        seed_c_limbs,
        seed_c,
        c_i,
        c_flip,
        transcript_perm_count,
    })
}

pub fn verify_client_proof(
    pub_inputs: &PublicInputs,
    proof: &ClientPqProof,
    pp: &ClientPublicParams,
) -> Result<(), ClientVerifyError> {
    verify_client_proof_extract(pp, pub_inputs, proof).map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;
    use lnps_spend_circuit::{MerklePath, NoteWitness};

    fn sample_valid_spend(params: &CircuitParams, seed: u8) -> (SpendWitness, PublicInputs) {
        let nk = [[seed ^ 0x11; 32], [seed ^ 0x12; 32]];
        let in0 = NoteWitness {
            value: 1_000_000,
            asset_id: 7,
            owner_pk: [seed ^ 0x22; 32],
            rho: [seed ^ 0x33; 32],
            r_cm: [seed ^ 0x44; 32],
        };
        let in1 = NoteWitness {
            value: 500_000,
            asset_id: 7,
            owner_pk: [seed ^ 0x55; 32],
            rho: [seed ^ 0x66; 32],
            r_cm: [seed ^ 0x77; 32],
        };
        let cm0 = params.ajtai_note_commit(&in0);
        let cm1 = params.ajtai_note_commit(&in1);
        let mut p0_sibs = [[Fp64::ZERO; 14]; 32];
        let mut p1_sibs = [[Fp64::ZERO; 14]; 32];
        let mut cur0 = cm0;
        let mut cur1 = cm1;
        for lvl in 0..31 {
            p0_sibs[lvl] = [Fp64::from_u64((lvl as u64) + 3); 14];
            p1_sibs[lvl] = [Fp64::from_u64((lvl as u64) + 41); 14];
            cur0 = params.ajtai_merkle_compress(&cur0, &p0_sibs[lvl]);
            cur1 = params.ajtai_merkle_compress(&p1_sibs[lvl], &cur1);
        }
        p0_sibs[31] = cur1;
        p1_sibs[31] = cur0;

        let wit = SpendWitness {
            in_notes: [in0, in1],
            out_notes: [
                NoteWitness {
                    value: 900_000,
                    asset_id: 7,
                    owner_pk: [seed ^ 0x88; 32],
                    rho: [seed ^ 0x99; 32],
                    r_cm: [seed ^ 0xAA; 32],
                },
                NoteWitness {
                    value: 590_000,
                    asset_id: 7,
                    owner_pk: [seed ^ 0xBB; 32],
                    rho: [seed ^ 0xCC; 32],
                    r_cm: [seed ^ 0xDD; 32],
                },
            ],
            nk,
            merkle_paths: [
                MerklePath {
                    siblings: p0_sibs.to_vec(),
                    dir_bits: [0u8; 32],
                },
                MerklePath {
                    siblings: p1_sibs.to_vec(),
                    dir_bits: [1u8; 32],
                },
            ],
            fee: 10_000,
        };
        let (pub_inputs, _) = wit.compute_public_inputs(params).unwrap();
        (wit, pub_inputs)
    }

    #[test]
    fn power2_round_d8_and_usehint_boundary_stress() {
        let edges = [
            0u64,
            1,
            127,
            128,
            129,
            255,
            256,
            MODULUS - 256,
            MODULUS - 129,
            MODULUS - 128,
            MODULUS - 127,
            MODULUS - 1,
        ];
        for &raw in &edges {
            let u = Fp64::from_canonical_u64(raw);
            let (u1, u0) = power2_round_d8(u);
            assert!(u1 < (1u64 << 56));
            assert!((-128..=127).contains(&u0));
            let recon = Fp64::from_u64(u1 << 8).add(Fp64::from_i64(u0));
            assert_eq!(recon, u, "raw={raw}");
        }

        let quant = QuantizerParams::new(QUANT_LABEL_BITS);
        let q_edges = [
            0u64,
            1,
            (1u64 << 19) - 1,
            1u64 << 19,
            MODULUS - (1u64 << 19),
            MODULUS - 1,
        ];
        for &raw in &q_edges {
            let w = Fp64::from_canonical_u64(raw);
            let label = quant.q_label(w);
            for delta in [-200_000i64, -1, 0, 1, 200_000] {
                let x = w.sub(Fp64::from_i64(delta));
                let h = quant.make_hint(label, x).unwrap();
                assert_eq!(quant.use_hint_branchless(x, h), label);
                let re = quant.recover_residual(label, x);
                assert!(re.abs() <= B_RE, "re={re} exceeded B_RE");
            }
        }
    }

    #[test]
    fn client_proof_roundtrip_size_and_tamper_rejection() {
        let pp = ClientPublicParams::from_seed([0x21u8; 32]);
        let (wit, pub_inputs) = sample_valid_spend(&pp.circuit, 0x33);
        let proof = prove_client_proof(&pp, &pub_inputs, &wit, &[0x44u8; 32]).unwrap();
        let wire = proof.to_bytes().unwrap();
        assert!(
            wire.len() <= MAX_CLIENT_PROOF_BYTES,
            "unexpected large proof: {} B",
            wire.len()
        );
        let decoded = ClientPqProof::from_bytes(&wire).unwrap();
        let extract = verify_client_proof_extract(&pp, &pub_inputs, &decoded).unwrap();
        assert_eq!(extract.z_s.len(), M_S_SCALARS);
        assert!(extract.l2_sq <= B2_SQ);
        assert_eq!(
            extract.transcript_perm_count,
            lnps_fold::FOLD_TRANSCRIPT_SEQUENTIAL_PERMS
        );
        assert_eq!(z0_from_q0_and_c(&extract.q_0, &extract.c_i), extract.z_0);
        assert_eq!(unpack_q0(&pack_q0(&extract.q_0)), extract.q_0);

        // 1. Public input tamper rejected
        let mut bad_pub = pub_inputs;
        bad_pub.fee = pub_inputs.fee + 1;
        assert!(verify_client_proof(&bad_pub, &decoded, &pp).is_err());

        // 2. Hint tamper rejected
        let mut bad_hints = decoded.clone();
        bad_hints.u_hints[0] ^= 0x01;
        assert!(verify_client_proof(&pub_inputs, &bad_hints, &pp).is_err());

        // 3. Non-canonical flag bit rejected
        let mut bad_wire = wire.clone();
        bad_wire[1] = 0x02;
        assert!(ClientPqProof::from_bytes(&bad_wire).is_err());

        // 4. Trailing non-zero GR padding bit / byte rejected
        if proof.flags == 0 {
            let mut bad_pad = wire.clone();
            let last_unary = bad_pad.len() - proof.u_hints.len() - 1;
            bad_pad[last_unary] ^= 0x80;
            assert!(ClientPqProof::from_bytes(&bad_pad).is_err());
        }

        // 5. Non-zero reserved padding rejected even on deserialized struct
        let mut bad_res = decoded.clone();
        bad_res.reserved[0] ^= 0x01;
        assert!(matches!(
            verify_client_proof(&pub_inputs, &bad_res, &pp),
            Err(ClientVerifyError::Wire(WireError::NonZeroPadding))
        ));
    }
}
