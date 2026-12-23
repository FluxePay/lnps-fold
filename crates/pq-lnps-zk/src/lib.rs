//! `pq-lnps-zk`: Constant-time LNPS discrete Gaussian ZK proof & full verifier (`no_std` + `alloc`).
//!
//! Features:
//! - Constant-time CDT-bucketed + fixed-point `exp_ct` discrete Gaussian sampler (`D_{Z, sigma}`)
//! - Constant-time unimodal (`z_i = y_i + c_i s_i`) and bimodal (`z_i = y_i + b c_i s_i`)
//!   rejection samplers with zero secret-dependent control flow
//! - Precomputed 3-prime NTT cache for `A_cm`, deferred `i128` inner-product reduction,
//!   and column-major unreduced `A_fs` compression for fast browser WASM proving
//! - Golomb-Rice (`k = 21`) lossless entropy coding fitting `ClientPqProof <= 36 KiB`
//! - Full non-stubbed `verify_client_proof`: checks canonical `ClientPqProof`, `A_fs` Stage-1
//!   `256 B` compression (`h_lat,i`), Stage-2 `BLAKE3("FLUXE-PQ-FS-V1")` -> 24-weight sparse ternary `c_i`,
//!   `z_digest`, `||z_i||_2 <= B_z`, `||z_i||_inf <= B_inf`, `A_cm z_i = t_i + c_i u_i`,
//!   `sum_j tilde_g_j z_{i,j} = P_y + c_i P_s`, and `SuperNeo` 2-round fold checks.

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod quantize;
pub mod transport;
pub mod v2;
pub mod v3;

use alloc::vec;
use alloc::vec::Vec;
use pq_fold::{
    FoldError, FoldParams, FoldProof, M_ACC_COEFFS, M_ACC_RQ, prove_fold, verify_fold_skeleton,
};
use pq_ring::{Fp64, Fp64Ext2, MODULUS, Rq};
use pq_spend_circuit::{CircuitError, CircuitParams, SpendWitness, build_ccs_witness};
use pq_wire::{
    CHALLENGE_TRITS, ClientPqProof, H_LAT_BYTES, H_LAT_COEFFS, MAX_CLIENT_PROOF_BYTES,
    PROTOCOL_VERSION, PublicInputs, WireError, compute_z_digest, derive_fs_challenge, encode_h_lat,
};
use subtle::{Choice, ConditionallySelectable};
use zeroize::Zeroize;

pub const N_ZK_RQ: usize = 10;
pub const N_ZK_ROWS: usize = N_ZK_RQ * 64; // 640 (143.365-bit PQ SIS at B=40M)
pub const M_FS_BITS: usize = 32_768; // 8 MiB A_fs, 175.96-bit PQ SIS
pub const M_FS_BYTES: usize = M_FS_BITS / 8; // 4,096 B
pub const T_FS_TRUNC: usize = 508; // 508 * 64 = 32,512 bits + 256-bit aux hash = 32,768 bits

// Rejection sampling & Gaussian parameters
// Worst-case ||c_i s_i||_2 <= 24 * 1245 * sqrt(2048) = 1,352,218
pub const CS_L2_BOUND: u128 = 1_352_218;
// sigma = 2.25 * CS_L2_BOUND = 3,042,490 -> M ≈ 228 trials, ~450 ms native, z_i ~6,055 B
pub const GAUSS_SIGMA: i64 = 3_042_490;
// Golomb-Rice shift k = 21 (2^21 = 2,097,152)
pub const GR_K: u32 = 21;
// CDT bucket step K = 2^20 = 1,048,576; 32 buckets cover 12.1 * sigma
pub const CDT_STEP_LOG2: u32 = 20;
pub const CDT_STEP: i64 = 1i64 << CDT_STEP_LOG2;
pub const CDT_BUCKETS: usize = 32;

// Acceptance norm bounds for verifier
pub const B_Z_INF: i64 = 11 * GAUSS_SIGMA; // 30,492,517 < 40M
pub const B_Z_L2_SQ: u128 = 3_364u128 * (GAUSS_SIGMA as u128) * (GAUSS_SIGMA as u128); // (58 * sigma)^2

pub const DOMAIN_LNPS_CM: &[u8] = b"FLUXE-PQ-LNPS-CM-V1";
pub const DOMAIN_LNPS_FS_MAT: &[u8] = b"FLUXE-PQ-LNPS-FS-V1";
pub const DOMAIN_LNPS_BIND: &[u8] = b"FLUXE-PQ-LNPS-BIND-V1";

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ClientVerifyError {
    Wire(WireError),
    Fold(FoldError),
    Circuit(CircuitError),
    MalformedBody,
    NonCanonicalElement,
    InvalidStage1Hash,
    InvalidZDigest,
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

// ---------- Fast 3-Prime Negacyclic 64-pt NTT for Cached A_cm * y ----------

const NTT_N: usize = 64;
const Q_PRIMES: [u32; 3] = [2_147_483_137, 2_147_479_937, 2_147_479_681];

const fn pow_mod_u64(mut base: u64, mut exp: u64, m: u64) -> u64 {
    let mut acc = 1u64;
    base %= m;
    while exp > 0 {
        if (exp & 1) == 1 {
            acc = ((acc as u128 * base as u128) % m as u128) as u64;
        }
        base = ((base as u128 * base as u128) % m as u128) as u64;
        exp >>= 1;
    }
    acc
}

const fn find_prim_128_root(q: u32) -> u32 {
    let q64 = q as u64;
    let mut g = 2u64;
    loop {
        let psi = pow_mod_u64(g, (q64 - 1) / 128, q64);
        if pow_mod_u64(psi, 64, q64) == q64 - 1 {
            return psi as u32;
        }
        g += 1;
    }
}

const fn bit_rev6(x: usize) -> usize {
    ((x & 1) << 5)
        | ((x & 2) << 3)
        | ((x & 4) << 1)
        | ((x & 8) >> 1)
        | ((x & 16) >> 3)
        | ((x & 32) >> 5)
}

#[inline]
const fn mod_q(x: u64, p_idx: usize) -> u64 {
    match p_idx {
        0 => x % (Q_PRIMES[0] as u64),
        1 => x % (Q_PRIMES[1] as u64),
        _ => x % (Q_PRIMES[2] as u64),
    }
}

#[inline]
const fn mod_q_u128(x: u128, p_idx: usize) -> u32 {
    match p_idx {
        0 => (x % (Q_PRIMES[0] as u128)) as u32,
        1 => (x % (Q_PRIMES[1] as u128)) as u32,
        _ => (x % (Q_PRIMES[2] as u128)) as u32,
    }
}

#[derive(Clone, Copy)]
struct SmallNttTable {
    inv_n: u64,
    twiddles_fwd: [u64; NTT_N],
    twiddles_inv: [u64; NTT_N],
}

impl SmallNttTable {
    const fn new(q: u32) -> Self {
        let q64 = q as u64;
        let psi = find_prim_128_root(q) as u64;
        let psi_inv = pow_mod_u64(psi, 127, q64);
        let inv_n = pow_mod_u64(NTT_N as u64, q64 - 2, q64);
        let mut twiddles_fwd = [0u64; NTT_N];
        let mut twiddles_inv = [0u64; NTT_N];
        let mut i = 0usize;
        while i < NTT_N {
            let br = bit_rev6(i) as u64;
            twiddles_fwd[i] = pow_mod_u64(psi, br, q64);
            twiddles_inv[i] = pow_mod_u64(psi_inv, br, q64);
            i += 1;
        }
        Self {
            inv_n,
            twiddles_fwd,
            twiddles_inv,
        }
    }

    #[inline(always)]
    fn ntt_fwd<const P_IDX: usize>(&self, a: &mut [u32; NTT_N]) {
        let q = Q_PRIMES[P_IDX] as u64;
        let mut t = NTT_N;
        let mut m = 1usize;
        while m < NTT_N {
            t >>= 1;
            for i in 0..m {
                let j1 = 2 * i * t;
                let j2 = j1 + t;
                let s = self.twiddles_fwd[m + i];
                for j in j1..j2 {
                    let u = a[j] as u64;
                    let v = mod_q((a[j + t] as u64) * s, P_IDX);
                    let sum = u + v;
                    a[j] = (if sum >= q { sum - q } else { sum }) as u32;
                    let diff = if u >= v { u - v } else { u + q - v };
                    a[j + t] = diff as u32;
                }
            }
            m <<= 1;
        }
    }

    #[inline(always)]
    fn ntt_inv<const P_IDX: usize>(&self, a: &mut [u32; NTT_N]) {
        let q = Q_PRIMES[P_IDX] as u64;
        let mut t = 1usize;
        let mut m = NTT_N;
        while m > 1 {
            let mut j1 = 0usize;
            let h = m >> 1;
            for i in 0..h {
                let j2 = j1 + t;
                let s = self.twiddles_inv[h + i];
                for j in j1..j2 {
                    let u = a[j] as u64;
                    let v = a[j + t] as u64;
                    let sum = u + v;
                    a[j] = (if sum >= q { sum - q } else { sum }) as u32;
                    let diff = if u >= v { u - v } else { u + q - v };
                    a[j + t] = mod_q(diff * s, P_IDX) as u32;
                }
                j1 += 2 * t;
            }
            t <<= 1;
            m >>= 1;
        }
        let inv_n = self.inv_n;
        for v in a.iter_mut() {
            *v = mod_q((*v as u64) * inv_n, P_IDX) as u32;
        }
    }
}

const SMALL_NTT: [SmallNttTable; 3] = [
    SmallNttTable::new(Q_PRIMES[0]),
    SmallNttTable::new(Q_PRIMES[1]),
    SmallNttTable::new(Q_PRIMES[2]),
];

// Garner CRT constants for Q_PRIMES[0..3]
const INV_Q0_MOD_Q1: u64 = pow_mod_u64(Q_PRIMES[0] as u64, Q_PRIMES[1] as u64 - 2, Q_PRIMES[1] as u64);
const Q01_MOD_Q2: u64 = (Q_PRIMES[0] as u64 * Q_PRIMES[1] as u64) % Q_PRIMES[2] as u64;
const INV_Q01_MOD_Q2: u64 = pow_mod_u64(Q01_MOD_Q2, Q_PRIMES[2] as u64 - 2, Q_PRIMES[2] as u64);

#[inline]
fn crt3_signed(r0: u32, r1: u32, r2: u32) -> i128 {
    let q0 = Q_PRIMES[0] as i128;
    let q1 = Q_PRIMES[1] as i128;
    let q2 = Q_PRIMES[2] as i128;
    let q01 = q0 * q1;
    let q012 = q01 * q2;

    let x0 = r0 as i128;
    let t1 = ((((r1 as i128 - x0).rem_euclid(q1)) * INV_Q0_MOD_Q1 as i128) % q1) as i128;
    let x01 = x0 + t1 * q0;
    let t2 = ((((r2 as i128 - (x01 % q2)).rem_euclid(q2)) * INV_Q01_MOD_Q2 as i128) % q2) as i128;
    let x = x01 + t2 * q01;
    if x > q012 / 2 { x - q012 } else { x }
}

/// Public parameters for Stage-3 LNPS (`a_cm`) and Stage-1 `h_lat` compression (`a_fs_t`).
#[derive(Clone, Debug)]
pub struct LnpsParams {
    pub seed_32b: [u8; 32],
    /// `N_ZK_RQ * M_ACC_RQ` (`10 * 32 = 320 Rq`, ~160 KiB)
    pub a_cm: Vec<Rq>,
    /// Precomputed 32-bit limb NTT tables of `a_cm`: `lo` and `hi` for each `320` Rq and 3 primes.
    pub a_cm_lo_ntt: Vec<[[u32; NTT_N]; 3]>,
    pub a_cm_hi_ntt: Vec<[[u32; NTT_N]; 3]>,
    /// Column-major Stage-1 compression matrix (`M_FS_BITS * H_LAT_COEFFS = 32,768 * 32`, 8 MiB)
    pub a_fs_t: Vec<u64>,
}

/// Bundled client public parameters (circuit + fold + LNPS) generated deterministically from one seed.
#[derive(Clone, Debug)]
pub struct ClientPublicParams {
    pub seed_32b: [u8; 32],
    pub circuit: CircuitParams,
    pub fold: FoldParams,
    pub lnps: LnpsParams,
}

impl ClientPublicParams {
    pub fn from_seed(seed_32b: [u8; 32]) -> Self {
        let mut h_c = blake3::Hasher::new();
        h_c.update(b"FLUXE-PQ-PP-CIRCUIT-V1");
        h_c.update(&seed_32b);
        let s_c = *h_c.finalize().as_bytes();

        let mut h_f = blake3::Hasher::new();
        h_f.update(b"FLUXE-PQ-PP-FOLD-V1");
        h_f.update(&seed_32b);
        let s_f = *h_f.finalize().as_bytes();

        let mut h_l = blake3::Hasher::new();
        h_l.update(b"FLUXE-PQ-PP-LNPS-V1");
        h_l.update(&seed_32b);
        let s_l = *h_l.finalize().as_bytes();

        Self {
            seed_32b,
            circuit: CircuitParams::from_seed(s_c),
            fold: FoldParams::from_seed(s_f),
            lnps: LnpsParams::from_seed(s_l),
        }
    }
}

impl LnpsParams {
    pub fn from_seed(seed_32b: [u8; 32]) -> Self {
        let count_cm = N_ZK_RQ * M_ACC_RQ;
        let mut h_cm = blake3::Hasher::new();
        h_cm.update(DOMAIN_LNPS_CM);
        h_cm.update(&seed_32b);
        let mut xof_cm = h_cm.finalize_xof();
        let mut buf_cm = vec![0u8; count_cm * 64 * 8];
        xof_cm.fill(&mut buf_cm);
        let mut a_cm = Vec::with_capacity(count_cm);
        let mut a_cm_lo_ntt = Vec::with_capacity(count_cm);
        let mut a_cm_hi_ntt = Vec::with_capacity(count_cm);

        for chunk in buf_cm.chunks_exact(64 * 8) {
            let mut coeffs = [Fp64::ZERO; 64];
            let mut lo_ntts = [[0u32; NTT_N]; 3];
            let mut hi_ntts = [[0u32; NTT_N]; 3];
            for i in 0..64 {
                let v = u64::from_le_bytes(chunk[i * 8..(i + 1) * 8].try_into().unwrap());
                let fp = Fp64::from_u64(v);
                coeffs[i] = fp;
                let canon = fp.to_u64();
                let lo = (canon & 0xFFFF_FFFF) as u32;
                let hi = (canon >> 32) as u32;
                for p in 0..3 {
                    let q = Q_PRIMES[p];
                    lo_ntts[p][i] = if lo >= q { lo - q } else { lo };
                    hi_ntts[p][i] = if hi >= q { hi - q } else { hi };
                }
            }
            SMALL_NTT[0].ntt_fwd::<0>(&mut lo_ntts[0]);
            SMALL_NTT[1].ntt_fwd::<1>(&mut lo_ntts[1]);
            SMALL_NTT[2].ntt_fwd::<2>(&mut lo_ntts[2]);
            SMALL_NTT[0].ntt_fwd::<0>(&mut hi_ntts[0]);
            SMALL_NTT[1].ntt_fwd::<1>(&mut hi_ntts[1]);
            SMALL_NTT[2].ntt_fwd::<2>(&mut hi_ntts[2]);
            a_cm.push(Rq::from_coeffs(coeffs));
            a_cm_lo_ntt.push(lo_ntts);
            a_cm_hi_ntt.push(hi_ntts);
        }
        drop(buf_cm);

        // Stream row-major XOF and transpose directly into 8 MiB column-major a_fs_t[col * 32 + row]
        let mut h_fs = blake3::Hasher::new();
        h_fs.update(DOMAIN_LNPS_FS_MAT);
        h_fs.update(&seed_32b);
        let mut xof_fs = h_fs.finalize_xof();
        let mut a_fs_t = vec![0u64; M_FS_BITS * H_LAT_COEFFS];
        let mut row_buf = [0u8; 4096];
        for r in 0..H_LAT_COEFFS {
            let mut col = 0usize;
            while col < M_FS_BITS {
                xof_fs.fill(&mut row_buf);
                let elems = (M_FS_BITS - col).min(row_buf.len() / 8);
                for i in 0..elems {
                    let v = u64::from_le_bytes(row_buf[i * 8..(i + 1) * 8].try_into().unwrap());
                    a_fs_t[(col + i) * H_LAT_COEFFS + r] = Fp64::from_u64(v).to_u64();
                }
                col += elems;
            }
        }

        Self {
            seed_32b,
            a_cm,
            a_cm_lo_ntt,
            a_cm_hi_ntt,
            a_fs_t,
        }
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

/// Constant-time `exp(-x)` for `x >= 0` in Q60. Zero secret-dependent branches or divisions!
#[inline]
pub fn exp_neg_ct(x_q60: u128) -> u128 {
    // Reciprocals round(2^60 / n) for n = 1..=18 in Q60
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
    f = f - (LN2_Q60 & ge_ln2);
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
    pub fn new() -> Self {
        Self::with_sigma(GAUSS_SIGMA, CDT_STEP_LOG2)
    }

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

#[inline]
fn ct_unimodal_accept(
    y: &[i64],
    z: &[i64],
    two_sigma2: u128,
    log_m_q60: u128,
    rng: &mut SamplerRng,
) -> Choice {
    let mut y_sq = 0i128;
    let mut z_sq = 0i128;
    for (&yi, &zi) in y.iter().zip(z.iter()) {
        let yi128 = yi as i128;
        let zi128 = zi as i128;
        y_sq += yi128 * yi128;
        z_sq += zi128 * zi128;
    }
    let diff = z_sq - y_sq;
    let is_neg = Choice::from((diff < 0) as u8);
    let abs_diff = diff.unsigned_abs();
    let abs_q60 = (abs_diff << Q60_SHIFT) / two_sigma2;

    let sub_val = log_m_q60.saturating_sub(abs_q60);
    let add_val = log_m_q60.saturating_add(abs_q60);
    let over_1 = is_neg & Choice::from((abs_q60 > log_m_q60) as u8);
    let mask = (is_neg.unwrap_u8() as u128).wrapping_neg();
    let arg_q60 = (add_val & !mask) | (sub_val & mask);

    let prob_q60 = exp_neg_ct(arg_q60);
    let u = rng.next_u64() >> 4;
    Choice::from(((u as u128) < prob_q60) as u8) & !over_1
}

/// Public constant-time **bimodal** discrete Gaussian rejection sampler (`z = y + b * v`, `b in {-1, +1}`).
pub fn sample_bimodal_rejection_ct(
    sampler: &DiscreteGaussianSampler,
    v: &[i64],
    t_bound_l2: u128,
    rng: &mut SamplerRng,
) -> (Vec<i64>, usize) {
    let n = v.len();
    let two_sigma2 = sampler.two_sigma2;
    let mut v_sq = 0u128;
    for &vi in v {
        let vi128 = vi as i128;
        v_sq += (vi128 * vi128) as u128;
    }
    let t_sq = t_bound_l2 * t_bound_l2;
    let d_num = t_sq.saturating_sub(v_sq);
    let d_q60 = (d_num << Q60_SHIFT) / two_sigma2;

    let mut trials = 0usize;
    let mut y = vec![0i64; n];
    let mut z = vec![0i64; n];
    loop {
        trials += 1;
        for i in 0..n {
            y[i] = sampler.sample_scalar_ct(rng);
        }
        let b_neg = Choice::from((rng.next_u64() & 1) as u8);
        let mut dot_zv = 0i128;
        for i in 0..n {
            let vi = v[i];
            let signed_v = i64::conditional_select(&vi, &(-vi), b_neg);
            let zi = y[i] + signed_v;
            z[i] = zi;
            dot_zv += (zi as i128) * (vi as i128);
        }
        let abs_dot = dot_zv.unsigned_abs();
        let a_q60 = ((2u128 * abs_dot) << Q60_SHIFT) / two_sigma2;

        let num_q60 = 2u128 * exp_neg_ct(d_q60 + a_q60);
        let den_q60 = Q60_ONE + exp_neg_ct(2u128 * a_q60);
        let u_rand = rng.next_u64() as u128;
        let lhs = (u_rand >> 4) * (den_q60 >> 4);
        let rhs = num_q60 << 56;
        if lhs < rhs {
            y.zeroize();
            return (z, trials);
        }
    }
}

/// Compute `log(M_uni)` in Q60 for `alpha = 2.25`.
#[inline]
fn unimodal_log_m_q60() -> u128 {
    let num = (12u128 * 2 * 225 * 100) + 10_000u128;
    let den = 2u128 * 225 * 225;
    (num << Q60_SHIFT) / den
}

// ---------- Golomb-Rice Codec (`k = 21`) ----------

struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl BitWriter {
    fn with_capacity(cap_bytes: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(cap_bytes),
            cur: 0,
            bits: 0,
        }
    }

    #[inline]
    fn write_bit(&mut self, b: u8) {
        self.cur |= (b & 1) << self.bits;
        self.bits += 1;
        if self.bits == 8 {
            self.bytes.push(self.cur);
            self.cur = 0;
            self.bits = 0;
        }
    }

    #[inline]
    fn write_bits(&mut self, val: u32, count: u32) {
        for i in 0..count {
            self.write_bit(((val >> i) & 1) as u8);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.bytes.push(self.cur);
        }
        self.bytes
    }
}

struct BitReader<'a> {
    bytes: &'a [u8],
    byte_pos: usize,
    bit_pos: u8,
}

impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            byte_pos: 0,
            bit_pos: 0,
        }
    }

    #[inline]
    fn read_bit(&mut self) -> Option<u8> {
        if self.byte_pos >= self.bytes.len() {
            return None;
        }
        let b = (self.bytes[self.byte_pos] >> self.bit_pos) & 1;
        self.bit_pos += 1;
        if self.bit_pos == 8 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
        Some(b)
    }

    #[inline(always)]
    fn read_bits(&mut self, count: u32) -> Option<u32> {
        debug_assert!(count <= 24);
        if self.byte_pos + 4 <= self.bytes.len() {
            let word = u32::from_le_bytes(
                self.bytes[self.byte_pos..self.byte_pos + 4]
                    .try_into()
                    .unwrap(),
            );
            let shifted = word >> self.bit_pos;
            let total_bits = (self.bit_pos as u32) + count;
            self.byte_pos += (total_bits >> 3) as usize;
            self.bit_pos = (total_bits & 7) as u8;
            return Some(shifted & ((1u32 << count) - 1));
        }
        let mut v = 0u32;
        for i in 0..count {
            let b = self.read_bit()? as u32;
            v |= b << i;
        }
        Some(v)
    }
}

pub fn encode_z_golomb_rice(z: &[i64]) -> Vec<u8> {
    let mut w = BitWriter::with_capacity(6200);
    let mask = (1u64 << GR_K) - 1;
    for &val in z {
        let sign = (val < 0) as u8;
        let mag = val.unsigned_abs();
        let q = mag >> GR_K;
        let rem = (mag & mask) as u32;
        w.write_bit(sign);
        w.write_bits(rem, GR_K);
        for _ in 0..q {
            w.write_bit(1);
        }
        w.write_bit(0);
    }
    w.finish()
}

pub fn decode_z_golomb_rice(bytes: &[u8], expected_len: usize) -> Result<Vec<i64>, ClientVerifyError> {
    let mut r = BitReader::new(bytes);
    let mut out = Vec::with_capacity(expected_len);
    for _ in 0..expected_len {
        let sign = r.read_bit().ok_or(ClientVerifyError::MalformedBody)?;
        let rem = r.read_bits(GR_K).ok_or(ClientVerifyError::MalformedBody)? as u64;
        let mut q = 0u64;
        loop {
            let bit = r.read_bit().ok_or(ClientVerifyError::MalformedBody)?;
            if bit == 0 {
                break;
            }
            q += 1;
            if q > 64 {
                return Err(ClientVerifyError::NormBoundExceeded);
            }
        }
        let mag = (q << GR_K) | rem;
        if mag == 0 && sign == 1 {
            return Err(ClientVerifyError::MalformedBody);
        }
        let val = if sign == 1 { -(mag as i64) } else { mag as i64 };
        out.push(val);
    }
    while r.bit_pos != 0 {
        if r.read_bit() != Some(0) {
            return Err(ClientVerifyError::MalformedBody);
        }
    }
    if r.byte_pos != bytes.len() {
        return Err(ClientVerifyError::MalformedBody);
    }
    Ok(out)
}

// ---------- Fast Cached-NTT Commitment & Deferred-Reduction Helpers ----------

#[cfg(test)]
fn mul_a_cm(a_cm: &[Rq], x: &[Rq; M_ACC_RQ]) -> [Rq; N_ZK_RQ] {
    let mut out = [Rq::ZERO; N_ZK_RQ];
    for r in 0..N_ZK_RQ {
        let mut acc = Rq::ZERO;
        let row = &a_cm[r * M_ACC_RQ..(r + 1) * M_ACC_RQ];
        for c in 0..M_ACC_RQ {
            let prod = row[c].mul(&x[c]);
            acc = acc.add(&prod);
        }
        out[r] = acc;
    }
    out
}

#[inline]
fn forward_ntts_ints(y_ints: &[i64]) -> [[[u32; NTT_N]; 3]; M_ACC_RQ] {
    let mut y_ntts = [[[0u32; NTT_N]; 3]; M_ACC_RQ];
    for c in 0..M_ACC_RQ {
        let blk = &y_ints[c * 64..(c + 1) * 64];
        for i in 0..64 {
            let v = blk[i];
            let r0 = v.rem_euclid(Q_PRIMES[0] as i64) as u32;
            let r1 = v.rem_euclid(Q_PRIMES[1] as i64) as u32;
            let r2 = v.rem_euclid(Q_PRIMES[2] as i64) as u32;
            y_ntts[c][0][i] = r0;
            y_ntts[c][1][i] = r1;
            y_ntts[c][2][i] = r2;
        }
        SMALL_NTT[0].ntt_fwd::<0>(&mut y_ntts[c][0]);
        SMALL_NTT[1].ntt_fwd::<1>(&mut y_ntts[c][1]);
        SMALL_NTT[2].ntt_fwd::<2>(&mut y_ntts[c][2]);
    }
    y_ntts
}

#[inline(always)]
fn dot_row_32<const P_IDX: usize>(
    a_lo: &[[[u32; NTT_N]; 3]],
    a_hi: &[[[u32; NTT_N]; 3]],
    y_ntts: &[[[u32; NTT_N]; 3]; M_ACC_RQ],
    stride: usize,
    offset: usize,
    lo_out: &mut [u32; NTT_N],
    hi_out: &mut [u32; NTT_N],
) {
    let mut acc_lo = [0u128; NTT_N];
    let mut acc_hi = [0u128; NTT_N];
    for c in 0..M_ACC_RQ {
        let al = &a_lo[offset + c * stride][P_IDX];
        let ah = &a_hi[offset + c * stride][P_IDX];
        let yn = &y_ntts[c][P_IDX];
        for i in 0..NTT_N {
            let yv = yn[i] as u64;
            acc_lo[i] += ((al[i] as u64) * yv) as u128;
            acc_hi[i] += ((ah[i] as u64) * yv) as u128;
        }
    }
    for i in 0..NTT_N {
        lo_out[i] = mod_q_u128(acc_lo[i], P_IDX);
        hi_out[i] = mod_q_u128(acc_hi[i], P_IDX);
    }
    SMALL_NTT[P_IDX].ntt_inv::<P_IDX>(lo_out);
    SMALL_NTT[P_IDX].ntt_inv::<P_IDX>(hi_out);
}

fn mul_a_cm_from_ntts(lnps: &LnpsParams, y_ntts: &[[[u32; NTT_N]; 3]; M_ACC_RQ]) -> [Rq; N_ZK_RQ] {
    let mut out = [Rq::ZERO; N_ZK_RQ];
    for r in 0..N_ZK_RQ {
        let row_off = r * M_ACC_RQ;
        let mut lo_res = [[0u32; NTT_N]; 3];
        let mut hi_res = [[0u32; NTT_N]; 3];
        dot_row_32::<0>(&lnps.a_cm_lo_ntt, &lnps.a_cm_hi_ntt, y_ntts, 1, row_off, &mut lo_res[0], &mut hi_res[0]);
        dot_row_32::<1>(&lnps.a_cm_lo_ntt, &lnps.a_cm_hi_ntt, y_ntts, 1, row_off, &mut lo_res[1], &mut hi_res[1]);
        dot_row_32::<2>(&lnps.a_cm_lo_ntt, &lnps.a_cm_hi_ntt, y_ntts, 1, row_off, &mut lo_res[2], &mut hi_res[2]);

        let mut coeffs = [Fp64::ZERO; 64];
        for i in 0..64 {
            let v_lo = crt3_signed(lo_res[0][i], lo_res[1][i], lo_res[2][i]);
            let v_hi = crt3_signed(hi_res[0][i], hi_res[1][i], hi_res[2][i]);
            let combined = (v_hi << 32) + v_lo;
            coeffs[i] = Fp64::from_i128(combined);
        }
        out[r] = Rq::from_coeffs(coeffs);
    }
    out
}

/// Fast prover matrix multiply `A_cm * y_ints` using cached NTT of 32-bit limbs of `A_cm`.
/// Exact bit-for-bit equality with `mul_a_cm(&lnps.a_cm, &ints_to_rqs(y_ints))` for `|y_i| <= 2^{30}`.
fn mul_a_cm_fast_ints(lnps: &LnpsParams, y_ints: &[i64]) -> [Rq; N_ZK_RQ] {
    let y_ntts = forward_ntts_ints(y_ints);
    mul_a_cm_from_ntts(lnps, &y_ntts)
}

/// Precomputed 32-bit limb NTT of `tilde_g` (`c0` and `c1`, each `lo`/`hi`) for O(N) `eval_ring_inner_prod`.
struct PrecomputedGInner {
    c0_lo: [[[u32; NTT_N]; 3]; M_ACC_RQ],
    c0_hi: [[[u32; NTT_N]; 3]; M_ACC_RQ],
    c1_lo: [[[u32; NTT_N]; 3]; M_ACC_RQ],
    c1_hi: [[[u32; NTT_N]; 3]; M_ACC_RQ],
}

impl PrecomputedGInner {
    fn from_g(g: &[Fp64Ext2]) -> Self {
        let mut out = Self {
            c0_lo: [[[0u32; NTT_N]; 3]; M_ACC_RQ],
            c0_hi: [[[0u32; NTT_N]; 3]; M_ACC_RQ],
            c1_lo: [[[0u32; NTT_N]; 3]; M_ACC_RQ],
            c1_hi: [[[0u32; NTT_N]; 3]; M_ACC_RQ],
        };
        let split_into_ntt = |src: &[Fp64]| -> ([[u32; NTT_N]; 3], [[u32; NTT_N]; 3]) {
            let mut lo_ntts = [[0u32; NTT_N]; 3];
            let mut hi_ntts = [[0u32; NTT_N]; 3];
            for i in 0..64 {
                let canon = src[i].to_u64();
                let lo = (canon & 0xFFFF_FFFF) as u32;
                let hi = (canon >> 32) as u32;
                for p in 0..3 {
                    let q = Q_PRIMES[p];
                    lo_ntts[p][i] = if lo >= q { lo - q } else { lo };
                    hi_ntts[p][i] = if hi >= q { hi - q } else { hi };
                }
            }
            SMALL_NTT[0].ntt_fwd::<0>(&mut lo_ntts[0]);
            SMALL_NTT[1].ntt_fwd::<1>(&mut lo_ntts[1]);
            SMALL_NTT[2].ntt_fwd::<2>(&mut lo_ntts[2]);
            SMALL_NTT[0].ntt_fwd::<0>(&mut hi_ntts[0]);
            SMALL_NTT[1].ntt_fwd::<1>(&mut hi_ntts[1]);
            SMALL_NTT[2].ntt_fwd::<2>(&mut hi_ntts[2]);
            (lo_ntts, hi_ntts)
        };

        for j in 0..M_ACC_RQ {
            let gj = &g[j * 64..(j + 1) * 64];
            // tilde_g(X) = g[0] - sum_{t=1}^{63} g[t] X^{64 - t}
            let mut t0 = [Fp64::ZERO; 64];
            let mut t1 = [Fp64::ZERO; 64];
            t0[0] = gj[0].c0;
            t1[0] = gj[0].c1;
            for t in 1..64 {
                t0[64 - t] = gj[t].c0.neg();
                t1[64 - t] = gj[t].c1.neg();
            }
            let (l0, h0) = split_into_ntt(&t0);
            let (l1, h1) = split_into_ntt(&t1);
            out.c0_lo[j] = l0;
            out.c0_hi[j] = h0;
            out.c1_lo[j] = l1;
            out.c1_hi[j] = h1;
        }
        out
    }

    fn eval_with_y_ntts(&self, y_ntts: &[[[u32; NTT_N]; 3]; M_ACC_RQ]) -> [Fp64Ext2; 64] {
        let dot_component =
            |lo_ntt: &[[[u32; NTT_N]; 3]; M_ACC_RQ], hi_ntt: &[[[u32; NTT_N]; 3]; M_ACC_RQ]| -> [Fp64; 64] {
                let mut lo_res = [[0u32; NTT_N]; 3];
                let mut hi_res = [[0u32; NTT_N]; 3];
                dot_row_32::<0>(lo_ntt, hi_ntt, y_ntts, 1, 0, &mut lo_res[0], &mut hi_res[0]);
                dot_row_32::<1>(lo_ntt, hi_ntt, y_ntts, 1, 0, &mut lo_res[1], &mut hi_res[1]);
                dot_row_32::<2>(lo_ntt, hi_ntt, y_ntts, 1, 0, &mut lo_res[2], &mut hi_res[2]);
                let mut coeffs = [Fp64::ZERO; 64];
                for i in 0..64 {
                    let v_lo = crt3_signed(lo_res[0][i], lo_res[1][i], lo_res[2][i]);
                    let v_hi = crt3_signed(hi_res[0][i], hi_res[1][i], hi_res[2][i]);
                    coeffs[i] = Fp64::from_i128((v_hi << 32) + v_lo);
                }
                coeffs
            };

        let c0 = dot_component(&self.c0_lo, &self.c0_hi);
        let c1 = dot_component(&self.c1_lo, &self.c1_hi);
        let mut out = [Fp64Ext2::ZERO; 64];
        for i in 0..64 {
            out[i] = Fp64Ext2::new(c0[i], c1[i]);
        }
        out
    }
}

/// Exact inner product polynomial `sum_j tilde_g_j(X) * x_j(X) in R_p x F_{p^2}` (reference).
#[cfg(test)]
fn eval_ring_inner_prod(g: &[Fp64Ext2], x: &[Rq; M_ACC_RQ]) -> [Fp64Ext2; 64] {
    debug_assert_eq!(g.len(), M_ACC_COEFFS);
    let mut out = [Fp64Ext2::ZERO; 64];
    for j in 0..M_ACC_RQ {
        let gj = &g[j * 64..(j + 1) * 64];
        let xj = &x[j].coeffs;
        for tx in 0..64 {
            let xv = xj[tx];
            if xv == Fp64::ZERO {
                continue;
            }
            for tg in 0..64 {
                let term = gj[tg].mul_base(xv);
                if tx >= tg {
                    out[tx - tg] += term;
                } else {
                    out[64 + tx - tg] -= term;
                }
            }
        }
    }
    out
}

/// Fast prover inner product polynomial `sum_j tilde_g_j(X) * y_j(X)` with deferred `i128` reduction
/// (`|y_i| <= 35M` => total `|sum| < 2^{100} << i128::MAX`).
fn eval_ring_inner_prod_ints(g: &[Fp64Ext2], y_ints: &[i64]) -> [Fp64Ext2; 64] {
    debug_assert_eq!(g.len(), M_ACC_COEFFS);
    debug_assert_eq!(y_ints.len(), M_ACC_COEFFS);
    let mut acc_c0 = [0i128; 64];
    let mut acc_c1 = [0i128; 64];
    for j in 0..M_ACC_RQ {
        let gj = &g[j * 64..(j + 1) * 64];
        let yj = &y_ints[j * 64..(j + 1) * 64];
        for tx in 0..64 {
            let yv = yj[tx] as i128;
            if yv == 0 {
                continue;
            }
            // d = tx - tg in 0..=tx -> +g[tg] * yv
            for tg in 0..=tx {
                let d = tx - tg;
                acc_c0[d] += (gj[tg].c0.to_u64() as i128) * yv;
                acc_c1[d] += (gj[tg].c1.to_u64() as i128) * yv;
            }
            // d = 64 + tx - tg -> -g[tg] * yv
            for tg in (tx + 1)..64 {
                let d = 64 + tx - tg;
                acc_c0[d] -= (gj[tg].c0.to_u64() as i128) * yv;
                acc_c1[d] -= (gj[tg].c1.to_u64() as i128) * yv;
            }
        }
    }
    let mut out = [Fp64Ext2::ZERO; 64];
    for d in 0..64 {
        out[d] = Fp64Ext2::new(Fp64::from_i128(acc_c0[d]), Fp64::from_i128(acc_c1[d]));
    }
    out
}

fn mul_chal_ext2(c: &[i8; CHALLENGE_TRITS], poly: &[Fp64Ext2; 64]) -> [Fp64Ext2; 64] {
    let mut out = [Fp64Ext2::ZERO; 64];
    for i in 0..64 {
        let mut acc = Fp64Ext2::ZERO;
        for j in 0..64 {
            let cj = c[j];
            if cj == 0 {
                continue;
            }
            let val = if i >= j {
                poly[i - j]
            } else {
                -poly[64 + i - j]
            };
            if cj == 1 {
                acc += val;
            } else {
                acc -= val;
            }
        }
        out[i] = acc;
    }
    out
}

fn mul_chal_rq(c: &[i8; CHALLENGE_TRITS], x: &Rq) -> Rq {
    let mut out = [Fp64::ZERO; 64];
    for i in 0..64 {
        let mut acc = Fp64::ZERO;
        for j in 0..64 {
            let cj = c[j];
            if cj == 0 {
                continue;
            }
            let val = if i >= j {
                x.coeffs[i - j]
            } else {
                x.coeffs[64 + i - j].neg()
            };
            if cj == 1 {
                acc = acc.add(val);
            } else {
                acc = acc.sub(val);
            }
        }
        out[i] = acc;
    }
    Rq::from_coeffs(out)
}

fn mul_chal_ints(c: &[i8; CHALLENGE_TRITS], x_ints: &[i64]) -> Vec<i64> {
    debug_assert_eq!(x_ints.len(), M_ACC_COEFFS);
    let mut out = vec![0i64; M_ACC_COEFFS];
    for r in 0..M_ACC_RQ {
        let blk = &x_ints[r * 64..(r + 1) * 64];
        let ob = &mut out[r * 64..(r + 1) * 64];
        for i in 0..64 {
            let mut sum = 0i64;
            for j in 0..64 {
                let cj = c[j];
                if cj == 0 {
                    continue;
                }
                let v = if i >= j { blk[i - j] } else { -blk[64 + i - j] };
                if cj == 1 {
                    sum += v;
                } else {
                    sum -= v;
                }
            }
            ob[i] = sum;
        }
    }
    out
}

/// Build the 32,768-bit (`512` `u64` words) Stage-1 input vector `w_fs` from `aux_prefix`, `t_i`, and `p_y`.
fn build_stage1_w_words(
    aux_prefix: &blake3::Hasher,
    t_i: &[Rq; N_ZK_RQ],
    p_y: &[Fp64Ext2; 64],
) -> [u64; M_FS_BITS / 64] {
    let mut aux_h = aux_prefix.clone();
    // Write t_i[0..T_FS_TRUNC] directly into 4,096 B w_bytes (first 4,064 B) and hash t_i[T_FS_TRUNC..640]
    let mut w_words = [0u64; M_FS_BITS / 64];
    let mut elem_idx = 0usize;
    'outer: for rq in t_i {
        for c in &rq.coeffs {
            if elem_idx < T_FS_TRUNC {
                w_words[elem_idx] = c.to_u64();
            } else {
                aux_h.update(&c.to_u64().to_le_bytes());
            }
            elem_idx += 1;
            if elem_idx == N_ZK_ROWS {
                break 'outer;
            }
        }
    }
    for p in p_y {
        aux_h.update(&p.c0.to_u64().to_le_bytes());
        aux_h.update(&p.c1.to_u64().to_le_bytes());
    }
    let aux_digest = *aux_h.finalize().as_bytes();
    for (k, chunk) in aux_digest.chunks_exact(8).enumerate() {
        w_words[T_FS_TRUNC + k] = u64::from_le_bytes(chunk.try_into().unwrap());
    }
    w_words
}

/// Compute `A_fs * w_fs` over `Fp64` using column-major unreduced `u128` row accumulators.
fn compute_stage1_h_lat_from_words(
    a_fs_t: &[u64],
    w_words: &[u64; M_FS_BITS / 64],
) -> [Fp64; H_LAT_COEFFS] {
    let mut acc = [0u128; H_LAT_COEFFS];
    for (word_idx, &word) in w_words.iter().enumerate() {
        let mut w = word;
        let base_col = word_idx * 64;
        while w != 0 {
            let bit = w.trailing_zeros() as usize;
            w &= w - 1;
            let col_off = (base_col + bit) * H_LAT_COEFFS;
            let col_slice = &a_fs_t[col_off..col_off + H_LAT_COEFFS];
            for r in 0..H_LAT_COEFFS {
                acc[r] += col_slice[r] as u128;
            }
        }
    }
    let mut h_coeffs = [Fp64::ZERO; H_LAT_COEFFS];
    for r in 0..H_LAT_COEFFS {
        h_coeffs[r] = Fp64::from_u128(acc[r]);
    }
    h_coeffs
}

/// Fast column-major Stage-1 Ajtai compression: `h_lat = A_fs * w_fs` with unreduced `u128` rows
/// (`sum <= 32768 * 2^{64} < 2^{79} << 2^{128}`).
fn compute_stage1_h_lat_with_prefix(
    a_fs_t: &[u64],
    aux_prefix: &blake3::Hasher,
    t_i: &[Rq; N_ZK_RQ],
    p_y: &[Fp64Ext2; 64],
) -> [u8; H_LAT_BYTES] {
    let w_words = build_stage1_w_words(aux_prefix, t_i, p_y);
    let h_coeffs = compute_stage1_h_lat_from_words(a_fs_t, &w_words);
    encode_h_lat(&h_coeffs)
}

fn build_aux_prefix(
    fold_transcript_digest: &[u8; 32],
    u_i: &[Rq; N_ZK_RQ],
    p_s: &[Fp64Ext2; 64],
) -> blake3::Hasher {
    let mut aux_h = blake3::Hasher::new();
    aux_h.update(DOMAIN_LNPS_BIND);
    aux_h.update(fold_transcript_digest);
    for rq in u_i {
        for c in &rq.coeffs {
            aux_h.update(&c.to_u64().to_le_bytes());
        }
    }
    for p in p_s {
        aux_h.update(&p.c0.to_u64().to_le_bytes());
        aux_h.update(&p.c1.to_u64().to_le_bytes());
    }
    aux_h
}

fn ints_to_rqs(ints: &[i64]) -> [Rq; M_ACC_RQ] {
    let mut out = [Rq::ZERO; M_ACC_RQ];
    for j in 0..M_ACC_RQ {
        let mut c = [Fp64::ZERO; 64];
        for k in 0..64 {
            c[k] = Fp64::from_i64(ints[j * 64 + k]);
        }
        out[j] = Rq::from_coeffs(c);
    }
    out
}

fn rqs_to_flat_fp(rqs: &[Rq; M_ACC_RQ]) -> Vec<Fp64> {
    let mut out = Vec::with_capacity(M_ACC_COEFFS);
    for rq in rqs {
        out.extend_from_slice(&rq.coeffs);
    }
    out
}

// ---------- Full Prover & Full Non-Stubbed Verifier ----------

#[derive(Clone, Debug)]
struct ProofBody {
    fold_bytes: Vec<u8>,
    u_i: [Rq; N_ZK_RQ],
    p_s_rest: Vec<Fp64Ext2>,
    z_encoded: Vec<u8>,
}

impl ProofBody {
    fn encode(&self) -> Vec<u8> {
        let total = FoldProof::EXPECTED_BYTES + N_ZK_RQ * 64 * 8 + 63 * 16 + self.z_encoded.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&self.fold_bytes);
        for rq in &self.u_i {
            for c in &rq.coeffs {
                out.extend_from_slice(&c.to_u64().to_le_bytes());
            }
        }
        for c in &self.p_s_rest {
            out.extend_from_slice(&c.c0.to_u64().to_le_bytes());
            out.extend_from_slice(&c.c1.to_u64().to_le_bytes());
        }
        out.extend_from_slice(&self.z_encoded);
        out
    }
}

/// Generate a complete, zero-knowledge, `<= 36 KiB` `ClientPqProof` for a 2-in-2-out spend witness.
pub fn prove_client_proof(
    pp: &ClientPublicParams,
    pub_inputs: &PublicInputs,
    witness: &SpendWitness,
    rng_seed_32b: &[u8; 32],
) -> Result<ClientPqProof, ClientProveError> {
    let mut blind_seed = *blake3::hash(&[b"FLUXE-BLIND", &rng_seed_32b[..]].concat()).as_bytes();
    let (mut w, digests) =
        build_ccs_witness(witness, &pp.circuit, pub_inputs, &blind_seed)?;
    blind_seed.zeroize();

    let mut fold_out = prove_fold(&pp.circuit, &pp.fold, pub_inputs, &digests, &w)?;
    w.zeroize();
    let fold_bytes = fold_out.proof.to_bytes();

    let u_i = mul_a_cm_fast_ints(&pp.lnps, &fold_out.s_i_ints);
    let p_s = eval_ring_inner_prod_ints(&fold_out.g_final, &fold_out.s_i_ints);
    debug_assert_eq!(p_s[0], fold_out.v_final);
    let p_s_rest = p_s[1..].to_vec();
    let aux_prefix = build_aux_prefix(&fold_out.fold_transcript_digest, &u_i, &p_s);

    let sampler = DiscreteGaussianSampler::new();
    let mut rng = SamplerRng::from_seed(b"FLUXE-LNPS-PROVE-RNG-V1", rng_seed_32b);
    let log_m_q60 = unimodal_log_m_q60();
    let fixed_body_len = FoldProof::EXPECTED_BYTES + N_ZK_RQ * 64 * 8 + 63 * 16;
    let max_z_bytes = MAX_CLIENT_PROOF_BYTES - ClientPqProof::HEADER_BYTES - fixed_body_len;

    let pre_g = PrecomputedGInner::from_g(&fold_out.g_final);
    let mut y_ints = vec![0i64; M_ACC_COEFFS];
    let mut z_ints = vec![0i64; M_ACC_COEFFS];
    for _attempt in 0..8192 {
        for slot in &mut y_ints {
            *slot = sampler.sample_scalar_ct(&mut rng);
        }
        let y_ntts = forward_ntts_ints(&y_ints);
        let t_i = mul_a_cm_from_ntts(&pp.lnps, &y_ntts);
        let p_y = pre_g.eval_with_y_ntts(&y_ntts);

        let h_lat = compute_stage1_h_lat_with_prefix(&pp.lnps.a_fs_t, &aux_prefix, &t_i, &p_y);
        let (_h_fs, c_i) = derive_fs_challenge(pub_inputs, &h_lat);
        let cs_ints = mul_chal_ints(&c_i, &fold_out.s_i_ints);

        let mut l2_sq = 0u128;
        let mut max_abs = 0i64;
        for idx in 0..M_ACC_COEFFS {
            let zv = y_ints[idx] + cs_ints[idx];
            z_ints[idx] = zv;
            let a = zv.abs();
            if a > max_abs {
                max_abs = a;
            }
            l2_sq += (zv as i128 * zv as i128) as u128;
        }

        let acc = ct_unimodal_accept(&y_ints, &z_ints, sampler.two_sigma2, log_m_q60, &mut rng);
        if !bool::from(acc) || max_abs > B_Z_INF || l2_sq > B_Z_L2_SQ {
            continue;
        }

        let z_encoded = encode_z_golomb_rice(&z_ints);
        if z_encoded.len() > max_z_bytes {
            continue;
        }

        let z_rqs = ints_to_rqs(&z_ints);
        let z_flat = rqs_to_flat_fp(&z_rqs);
        let z_digest = compute_z_digest(&z_flat);

        let body = ProofBody {
            fold_bytes,
            u_i,
            p_s_rest,
            z_encoded,
        }
        .encode();

        fold_out.s_i_ints.zeroize();
        y_ints.zeroize();
        z_ints.zeroize();

        let proof = ClientPqProof {
            version: PROTOCOL_VERSION,
            h_lat,
            z_digest,
            body,
        };
        debug_assert!(proof.to_bytes()?.len() <= MAX_CLIENT_PROOF_BYTES);
        return Ok(proof);
    }

    fold_out.s_i_ints.zeroize();
    y_ints.zeroize();
    z_ints.zeroize();
    Err(ClientProveError::SamplingExhausted)
}

/// Zero-copy decoded view over `ClientPqProof::body` for verification without extra allocations.
struct ProofBodyRef<'a> {
    fold_bytes: &'a [u8],
    u_i: [Rq; N_ZK_RQ],
    p_s_rest: [Fp64Ext2; 63],
    z_encoded: &'a [u8],
}

impl<'a> ProofBodyRef<'a> {
    fn decode(bytes: &'a [u8]) -> Result<Self, ClientVerifyError> {
        let fixed = FoldProof::EXPECTED_BYTES + N_ZK_RQ * 64 * 8 + 63 * 16;
        if bytes.len() <= fixed {
            return Err(ClientVerifyError::MalformedBody);
        }
        let fold_bytes = &bytes[0..FoldProof::EXPECTED_BYTES];
        let mut off = FoldProof::EXPECTED_BYTES;

        let mut u_i = [Rq::ZERO; N_ZK_RQ];
        for rq in &mut u_i {
            let mut coeffs = [Fp64::ZERO; 64];
            for c in &mut coeffs {
                let v = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
                off += 8;
                if v >= MODULUS {
                    return Err(ClientVerifyError::NonCanonicalElement);
                }
                *c = Fp64::from_canonical_u64(v);
            }
            *rq = Rq::from_coeffs(coeffs);
        }

        let mut p_s_rest = [Fp64Ext2::ZERO; 63];
        for slot in &mut p_s_rest {
            let c0v = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
            let c1v = u64::from_le_bytes(bytes[off + 8..off + 16].try_into().unwrap());
            off += 16;
            if c0v >= MODULUS || c1v >= MODULUS {
                return Err(ClientVerifyError::NonCanonicalElement);
            }
            *slot = Fp64Ext2::new(
                Fp64::from_canonical_u64(c0v),
                Fp64::from_canonical_u64(c1v),
            );
        }

        let z_encoded = &bytes[off..];
        Ok(Self {
            fold_bytes,
            u_i,
            p_s_rest,
            z_encoded,
        })
    }
}

/// Verified and already-decoded components of a `ClientPqProof`, avoiding duplicate
/// Golomb-Rice decoding, BLAKE3 hashing, and `A_cm * z_i` computation in downstream Stage-A packing.
#[derive(Clone, Debug)]
pub struct VerifiedClientExtract {
    pub z_ints: Vec<i64>,
    pub t_i: [Rq; N_ZK_RQ],
    pub u_i: [Rq; N_ZK_RQ],
    pub h_lat: [Fp64; H_LAT_COEFFS],
    pub c_trits: [i8; CHALLENGE_TRITS],
    pub h_fs: [u8; 32],
    pub z_digest: [u8; 32],
}

/// Runs all verification checks except the final `A_fs * w_fs == h_lat` matrix multiply,
/// returning the extracted witness components and `w_words` (`32,768` bits) for either
/// single-proof or batched `A_fs` verification.
fn verify_client_proof_pre_stage1(
    pp: &ClientPublicParams,
    pub_inputs: &PublicInputs,
    proof: &ClientPqProof,
) -> Result<(VerifiedClientExtract, [u64; M_FS_BITS / 64]), ClientVerifyError> {
    if proof.version != PROTOCOL_VERSION {
        return Err(ClientVerifyError::Wire(WireError::UnsupportedVersion));
    }
    let total_bytes = ClientPqProof::HEADER_BYTES.saturating_add(proof.body.len());
    if total_bytes > MAX_CLIENT_PROOF_BYTES {
        return Err(ClientVerifyError::Wire(WireError::ProofTooLarge));
    }
    let h_lat = proof.validate_h_lat()?;

    let body = ProofBodyRef::decode(&proof.body)?;
    let fold_proof = FoldProof::from_bytes(body.fold_bytes)?;
    let z_ints = decode_z_golomb_rice(body.z_encoded, M_ACC_COEFFS)?;

    let mut l2_sq = 0u128;
    let mut z_flat = [Fp64::ZERO; M_ACC_COEFFS];
    for (idx, &zv) in z_ints.iter().enumerate() {
        if zv.abs() > B_Z_INF {
            return Err(ClientVerifyError::NormBoundExceeded);
        }
        let z128 = zv as i128;
        l2_sq += (z128 * z128) as u128;
        z_flat[idx] = Fp64::from_i64(zv);
    }
    if l2_sq > B_Z_L2_SQ {
        return Err(ClientVerifyError::NormBoundExceeded);
    }

    if compute_z_digest(&z_flat) != proof.z_digest {
        return Err(ClientVerifyError::InvalidZDigest);
    }

    let fold_v = verify_fold_skeleton(&pp.circuit, &pp.fold, pub_inputs, &fold_proof)?;
    let (h_fs, c_i) = derive_fs_challenge(pub_inputs, &proof.h_lat);

    let mut p_s = [Fp64Ext2::ZERO; 64];
    p_s[0] = fold_v.v_final;
    p_s[1..].copy_from_slice(&body.p_s_rest);

    // Safe: |z_ints[j]| <= B_Z_INF = 33,467,390 < 2^25 < 2^30 (exact 3-prime NTT & i128 inner prod).
    let az = mul_a_cm_fast_ints(&pp.lnps, &z_ints);
    let mut t_i = [Rq::ZERO; N_ZK_RQ];
    for r in 0..N_ZK_RQ {
        let cu = mul_chal_rq(&c_i, &body.u_i[r]);
        t_i[r] = az[r].sub(&cu);
    }

    let gz = eval_ring_inner_prod_ints(&fold_v.g_final, &z_ints);
    let cps = mul_chal_ext2(&c_i, &p_s);
    let mut p_y = [Fp64Ext2::ZERO; 64];
    for k in 0..64 {
        p_y[k] = gz[k] - cps[k];
    }

    let aux_prefix = build_aux_prefix(&fold_v.fold_transcript_digest, &body.u_i, &p_s);
    let w_words = build_stage1_w_words(&aux_prefix, &t_i, &p_y);

    Ok((
        VerifiedClientExtract {
            z_ints,
            t_i,
            u_i: body.u_i,
            h_lat,
            c_trits: c_i,
            h_fs,
            z_digest: proof.z_digest,
        },
        w_words,
    ))
}

/// Full non-stubbed verifier for `ClientPqProof` returning already-decoded witness components.
pub fn verify_client_proof_extract(
    pp: &ClientPublicParams,
    pub_inputs: &PublicInputs,
    proof: &ClientPqProof,
) -> Result<VerifiedClientExtract, ClientVerifyError> {
    let (extract, w_words) = verify_client_proof_pre_stage1(pp, pub_inputs, proof)?;
    let expected_h_lat = compute_stage1_h_lat_from_words(&pp.lnps.a_fs_t, &w_words);
    if expected_h_lat != extract.h_lat {
        return Err(ClientVerifyError::InvalidStage1Hash);
    }
    Ok(extract)
}

/// Full non-stubbed verifier for `ClientPqProof`.
pub fn verify_client_proof(
    pub_inputs: &PublicInputs,
    proof: &ClientPqProof,
    pp: &ClientPublicParams,
) -> Result<(), ClientVerifyError> {
    verify_client_proof_extract(pp, pub_inputs, proof).map(|_| ())
}

/// Batched verifier & extractor over a chunk of `(PublicInputs, ClientPqProof)` pairs.
///
/// Checks `A_fs * (sum_i g_i w_{fs,i}) == sum_i g_i h_{lat,i}` across all proofs in the chunk
/// that pass pre-Stage-1 verification, using independent deterministic Fiat-Shamir challenges
/// `(g0_i, g1_i) in F_p x F_p` (128-bit soundness) derived from all chunk `h_lat` and `w_fs`
/// vectors, reading the 8 MiB `A_fs` matrix once per chunk.
///
/// If the batched equation fails, falls back to exact per-proof `A_fs` verification so every
/// individual `Result` is identical to `verify_client_proof_extract`.
pub fn verify_and_extract_m1_chunk(
    pp: &ClientPublicParams,
    chunk: &[(PublicInputs, ClientPqProof)],
) -> Vec<Result<VerifiedClientExtract, ClientVerifyError>> {
    let n = chunk.len();
    let mut results: Vec<Result<VerifiedClientExtract, ClientVerifyError>> =
        Vec::with_capacity(n);
    let mut pending: Vec<(usize, VerifiedClientExtract, [u64; M_FS_BITS / 64])> =
        Vec::with_capacity(n);

    for (idx, (pub_inputs, proof)) in chunk.iter().enumerate() {
        match verify_client_proof_pre_stage1(pp, pub_inputs, proof) {
            Ok((extract, w_words)) => {
                results.push(Err(ClientVerifyError::InvalidStage1Hash));
                pending.push((idx, extract, w_words));
            }
            Err(e) => {
                results.push(Err(e));
            }
        }
    }

    if pending.is_empty() {
        return results;
    }

    // For tiny chunks (< 4 proofs), direct addition-only A_fs is faster than 2-scalar batched muls.
    if pending.len() < 4 {
        for (orig_idx, extract, w_words) in pending {
            let expected_h_lat = compute_stage1_h_lat_from_words(&pp.lnps.a_fs_t, &w_words);
            if expected_h_lat == extract.h_lat {
                results[orig_idx] = Ok(extract);
            }
        }
        return results;
    }

    // Derive independent 128-bit Fiat-Shamir challenges (g0_i, g1_i) in F_p^2 for each pending item.
    let mut ch_h = blake3::Hasher::new();
    ch_h.update(b"FLUXE-PQ-AFS-BATCH-V1");
    ch_h.update(&pp.lnps.seed_32b);
    ch_h.update(&(pending.len() as u64).to_le_bytes());
    for (_, extract, w_words) in &pending {
        for c in &extract.h_lat {
            ch_h.update(&c.to_u64().to_le_bytes());
        }
        for &w in w_words {
            ch_h.update(&w.to_le_bytes());
        }
    }
    let mut xof = ch_h.finalize_xof();
    let mut raw_ch = vec![0u8; pending.len() * 16];
    xof.fill(&mut raw_ch);

    let mut g0 = Vec::with_capacity(pending.len());
    let mut g1 = Vec::with_capacity(pending.len());
    let mut rhs0 = [Fp64::ZERO; H_LAT_COEFFS];
    let mut rhs1 = [Fp64::ZERO; H_LAT_COEFFS];

    for (i, (_, extract, _)) in pending.iter().enumerate() {
        let c0 = Fp64::from_u64(u64::from_le_bytes(
            raw_ch[i * 16..i * 16 + 8].try_into().unwrap(),
        ));
        let c1 = Fp64::from_u64(u64::from_le_bytes(
            raw_ch[i * 16 + 8..i * 16 + 16].try_into().unwrap(),
        ));
        g0.push(c0.to_u64());
        g1.push(c1.to_u64());
        for r in 0..H_LAT_COEFFS {
            rhs0[r] = rhs0[r].add(c0.mul(extract.h_lat[r]));
            rhs1[r] = rhs1[r].add(c1.mul(extract.h_lat[r]));
        }
    }

    // Tiled column-wise accumulation: W0_tile, W1_tile (512 u128s = 8 KiB each) fit in L1 cache,
    // and we stream the 8 MiB a_fs_t matrix exactly ONCE for the whole chunk.
    const TILE_WORDS: usize = 8; // 8 * 64 = 512 columns per tile
    const TILE_COLS: usize = TILE_WORDS * 64;
    const NUM_TILES: usize = (M_FS_BITS / 64) / TILE_WORDS;

    let a_fs_t = &pp.lnps.a_fs_t;
    let mut w0_tile = [0u128; TILE_COLS];
    let mut w1_tile = [0u128; TILE_COLS];
    let mut lhs0_lo = [0u128; H_LAT_COEFFS];
    let mut lhs0_hi = [0u128; H_LAT_COEFFS];
    let mut lhs1_lo = [0u128; H_LAT_COEFFS];
    let mut lhs1_hi = [0u128; H_LAT_COEFFS];

    for tile in 0..NUM_TILES {
        w0_tile.fill(0);
        w1_tile.fill(0);
        let word_base = tile * TILE_WORDS;
        for (i, (_, _, w_words)) in pending.iter().enumerate() {
            let gi0 = g0[i] as u128;
            let gi1 = g1[i] as u128;
            for wo in 0..TILE_WORDS {
                let mut w = w_words[word_base + wo];
                let col_off = wo * 64;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    w &= w - 1;
                    let idx = col_off + bit;
                    w0_tile[idx] += gi0;
                    w1_tile[idx] += gi1;
                }
            }
        }

        let tile_col_base = tile * TILE_COLS;
        for c in 0..TILE_COLS {
            let v0 = w0_tile[c];
            let v1 = w1_tile[c];
            if (v0 | v1) == 0 {
                continue;
            }
            let w0_u = Fp64::from_u128(v0).to_u64() as u128;
            let w1_u = Fp64::from_u128(v1).to_u64() as u128;
            let col_off = (tile_col_base + c) * H_LAT_COEFFS;
            let a_col = &a_fs_t[col_off..col_off + H_LAT_COEFFS];
            for r in 0..H_LAT_COEFFS {
                let a = a_col[r] as u128;
                let p0 = a * w0_u;
                lhs0_lo[r] += p0 as u64 as u128;
                lhs0_hi[r] += p0 >> 64;
                let p1 = a * w1_u;
                lhs1_lo[r] += p1 as u64 as u128;
                lhs1_hi[r] += p1 >> 64;
            }
        }
    }

    let off = pq_ring::OFFSET as u128;
    let mut batch_ok = true;
    for r in 0..H_LAT_COEFFS {
        let l0 = Fp64::from_u128(lhs0_lo[r] + lhs0_hi[r] * off);
        let l1 = Fp64::from_u128(lhs1_lo[r] + lhs1_hi[r] * off);
        if l0 != rhs0[r] || l1 != rhs1[r] {
            batch_ok = false;
            break;
        }
    }

    if batch_ok {
        for (orig_idx, extract, _) in pending {
            results[orig_idx] = Ok(extract);
        }
    } else {
        // Fallback: identify exact valid/invalid proofs individually.
        for (orig_idx, extract, w_words) in pending {
            let expected_h_lat = compute_stage1_h_lat_from_words(a_fs_t, &w_words);
            if expected_h_lat == extract.h_lat {
                results[orig_idx] = Ok(extract);
            } else {
                results[orig_idx] = Err(ClientVerifyError::InvalidStage1Hash);
            }
        }
    }

    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use pq_spend_circuit::{MerklePath, NoteWitness};
    use pq_wire::DUMMY_NOOP_PUB;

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
    fn fast_ntt_and_inner_prod_match_reference() {
        let pp = ClientPublicParams::from_seed([0x77u8; 32]);
        let sampler = DiscreteGaussianSampler::new();
        let mut rng = SamplerRng::from_seed(b"FAST-PATH-EQ-CHECK", &[0x99u8; 32]);
        let y_ints = sampler.sample_vec(&mut rng, M_ACC_COEFFS);
        let y_rqs = ints_to_rqs(&y_ints);

        let fast_t = mul_a_cm_fast_ints(&pp.lnps, &y_ints);
        let ref_t = mul_a_cm(&pp.lnps.a_cm, &y_rqs);
        assert_eq!(fast_t, ref_t);

        let mut g = Vec::with_capacity(M_ACC_COEFFS);
        for _ in 0..M_ACC_COEFFS {
            g.push(Fp64Ext2::new(
                Fp64::from_u64(rng.next_u64()),
                Fp64::from_u64(rng.next_u64()),
            ));
        }
        assert_eq!(
            eval_ring_inner_prod_ints(&g, &y_ints),
            eval_ring_inner_prod(&g, &y_rqs)
        );
    }

    #[test]
    fn lnps_prove_and_verify_full_spend_and_dummy_and_rejects_tamper() {
        let pp = ClientPublicParams::from_seed([0x77u8; 32]);
        let (wit, pub_inputs) = sample_valid_spend(&pp.circuit, 0x01);

        let t0 = std::time::Instant::now();
        let proof = prove_client_proof(&pp, &pub_inputs, &wit, &[0x55u8; 32]).unwrap();
        let prove_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let proof_bytes = proof.to_bytes().unwrap();
        std::println!(
            "ClientPqProof size (valid spend): {} B (max {}), prove_time={prove_ms:.1} ms",
            proof_bytes.len(),
            MAX_CLIENT_PROOF_BYTES
        );
        assert!(proof_bytes.len() <= MAX_CLIENT_PROOF_BYTES);
        let decoded = ClientPqProof::from_bytes(&proof_bytes).unwrap();
        verify_client_proof(&pub_inputs, &decoded, &pp).unwrap();

        let dummy_wit = SpendWitness::dummy_noop();
        let dummy_proof =
            prove_client_proof(&pp, &DUMMY_NOOP_PUB, &dummy_wit, &[0x66u8; 32]).unwrap();
        let dummy_bytes = dummy_proof.to_bytes().unwrap();
        std::println!("ClientPqProof size (DUMMY_NOOP_PUB): {} B", dummy_bytes.len());
        assert!(dummy_bytes.len() <= MAX_CLIENT_PROOF_BYTES);
        verify_client_proof(&DUMMY_NOOP_PUB, &dummy_proof, &pp).unwrap();

        let mut bad_pub = pub_inputs.clone();
        bad_pub.fee += 1;
        assert!(verify_client_proof(&bad_pub, &proof, &pp).is_err());

        let mut bad_hlat = proof.clone();
        bad_hlat.h_lat[0] ^= 1;
        assert!(verify_client_proof(&pub_inputs, &bad_hlat, &pp).is_err());

        let mut bad_zd = proof.clone();
        bad_zd.z_digest[0] ^= 1;
        assert!(verify_client_proof(&pub_inputs, &bad_zd, &pp).is_err());

        let mut bad_body = proof.clone();
        let last = bad_body.body.len() - 5;
        bad_body.body[last] ^= 0x01;
        assert!(verify_client_proof(&pub_inputs, &bad_body, &pp).is_err());
    }

    #[test]
    fn statistical_zk_10000_samples_bimodal_chi_squared_and_kl_div() {
        let sampler = DiscreteGaussianSampler::new();
        let n_dim = 64usize;
        let v0: Vec<i64> = (0..n_dim)
            .map(|i| if i % 2 == 0 { 160_000 } else { -160_000 })
            .collect();
        let v1: Vec<i64> = (0..n_dim).map(|_| -120_000).collect();
        let t_bound = 200_000u128 * 8;

        let mut rng0 = SamplerRng::from_seed(b"STAT-ZK-BIMODAL-0", &[0x01u8; 32]);
        let mut rng1 = SamplerRng::from_seed(b"STAT-ZK-BIMODAL-1", &[0x02u8; 32]);

        const SAMPLES: usize = 10_000;
        const BINS: usize = 20;
        let mut counts0 = [0usize; BINS];
        let mut counts1 = [0usize; BINS];

        let bin_of = |x: i64| -> usize {
            let lo = -3i64 * GAUSS_SIGMA;
            let hi = 3i64 * GAUSS_SIGMA;
            let clamped = x.clamp(lo, hi - 1);
            let num = (clamped - lo) as i128 * (BINS as i128);
            let den = (hi - lo) as i128;
            (num / den) as usize
        };

        for _ in 0..SAMPLES {
            let (z0, _) = sample_bimodal_rejection_ct(&sampler, &v0, t_bound, &mut rng0);
            let (z1, _) = sample_bimodal_rejection_ct(&sampler, &v1, t_bound, &mut rng1);
            counts0[bin_of(z0[0])] += 1;
            counts1[bin_of(z1[0])] += 1;
        }

        let mut chi2 = 0.0f64;
        let mut kl_sym = 0.0f64;
        for b in 0..BINS {
            let c0 = counts0[b] as f64;
            let c1 = counts1[b] as f64;
            assert!(c0 > 20.0 && c1 > 20.0, "empty bin {b}: {c0}, {c1}");
            let sum = c0 + c1;
            chi2 += (c0 - c1) * (c0 - c1) / sum;
            let p0 = c0 / (SAMPLES as f64);
            let p1 = c1 / (SAMPLES as f64);
            kl_sym += 0.5 * (p0 * (p0 / p1).ln() + p1 * (p1 / p0).ln());
        }

        std::println!("Bimodal 10k ZK test: chi2={chi2:.4} (df=19), sym_KL={kl_sym:.6}");
        assert!(chi2 < 45.0, "two-sample Chi-squared {chi2:.3} too large");
        assert!(kl_sym < 0.003, "empirical symmetric KL divergence {kl_sym:.6} too large");
    }

    #[test]
    fn verify_extract_and_batched_chunk_soundness_and_equivalence() {
        let pp = ClientPublicParams::from_seed([0x77u8; 32]);
        let (wit, pub_inputs) = sample_valid_spend(&pp.circuit, 0x05);
        let spend_proof = prove_client_proof(&pp, &pub_inputs, &wit, &[0x21u8; 32]).unwrap();
        let dummy_wit = SpendWitness::dummy_noop();
        let dummy_proof =
            prove_client_proof(&pp, &DUMMY_NOOP_PUB, &dummy_wit, &[0x22u8; 32]).unwrap();

        // 1. Check extract bit-exactness against schoolbook mul_a_cm & derive_fs_challenge
        let ext = verify_client_proof_extract(&pp, &pub_inputs, &spend_proof).unwrap();
        let z_rqs = ints_to_rqs(&ext.z_ints);
        let az_ref = mul_a_cm(&pp.lnps.a_cm, &z_rqs);
        let (exp_h_fs, exp_c) = derive_fs_challenge(&pub_inputs, &spend_proof.h_lat);
        assert_eq!(ext.h_fs, exp_h_fs);
        assert_eq!(ext.c_trits, exp_c);
        assert_eq!(ext.z_digest, spend_proof.z_digest);
        assert_eq!(ext.h_lat, spend_proof.validate_h_lat().unwrap());
        for r in 0..N_ZK_RQ {
            let cu = mul_chal_rq(&ext.c_trits, &ext.u_i[r]);
            assert_eq!(ext.t_i[r], az_ref[r].sub(&cu));
        }

        // 2. Clean all-valid chunk (size 8) passes batched A_fs fast path
        let valid_chunk: Vec<(PublicInputs, ClientPqProof)> = (0..8)
            .map(|i| {
                if i % 2 == 0 {
                    (pub_inputs, spend_proof.clone())
                } else {
                    (DUMMY_NOOP_PUB, dummy_proof.clone())
                }
            })
            .collect();
        let res_valid = verify_and_extract_m1_chunk(&pp, &valid_chunk);
        assert_eq!(res_valid.len(), 8);
        for (i, r) in res_valid.iter().enumerate() {
            let e = r.as_ref().expect("valid chunk item must pass");
            let single = verify_client_proof_extract(&pp, &valid_chunk[i].0, &valid_chunk[i].1).unwrap();
            assert_eq!(e.z_ints, single.z_ints);
            assert_eq!(e.t_i, single.t_i);
            assert_eq!(e.u_i, single.u_i);
            assert_eq!(e.h_lat, single.h_lat);
            assert_eq!(e.c_trits, single.c_trits);
            assert_eq!(e.h_fs, single.h_fs);
            assert_eq!(e.z_digest, single.z_digest);
        }

        // 3. Single-item chunk
        let single_ok = verify_and_extract_m1_chunk(&pp, &valid_chunk[..1]);
        assert!(single_ok[0].is_ok());

        // 4. Bad-proof injection into a mixed chunk:
        //    - idx 1: 1-bit flip in h_lat (passes pre-stage1, fails batched A_fs -> triggers fallback!)
        //    - idx 3: tampered z_digest (fails pre-stage1)
        //    - idx 4: tampered pub_inputs fee (fails fold)
        //    - idx 6: oversized body (WireError::ProofTooLarge)
        //    - idx 7: another 1-bit flip in h_lat (different bit)
        let mut mixed = valid_chunk.clone();
        mixed[1].1.h_lat[0] ^= 0x01;
        mixed[3].1.z_digest[0] ^= 0x80;
        mixed[4].0.fee += 1;
        mixed[6].1.body.resize(MAX_CLIENT_PROOF_BYTES, 0);
        mixed[7].1.h_lat[255] ^= 0x04;

        let res_mixed = verify_and_extract_m1_chunk(&pp, &mixed);
        assert_eq!(res_mixed.len(), 8);
        for i in 0..8 {
            let expected = verify_client_proof_extract(&pp, &mixed[i].0, &mixed[i].1);
            match (&res_mixed[i], &expected) {
                (Ok(a), Ok(b)) => {
                    assert_eq!(a.h_fs, b.h_fs);
                    assert_eq!(a.t_i, b.t_i);
                    assert_eq!(a.z_ints, b.z_ints);
                }
                (Err(ea), Err(eb)) => assert_eq!(ea, eb, "error mismatch at idx {i}"),
                _ => panic!("ok/err mismatch at idx {i}: batch={:?} vs single={:?}", res_mixed[i].is_ok(), expected.is_ok()),
            }
        }
        assert!(res_mixed[0].is_ok());
        assert_eq!(res_mixed[1].as_ref().unwrap_err(), &ClientVerifyError::InvalidStage1Hash);
        assert!(res_mixed[2].is_ok());
        assert_eq!(res_mixed[3].as_ref().unwrap_err(), &ClientVerifyError::InvalidZDigest);
        assert!(res_mixed[4].is_err());
        assert!(res_mixed[5].is_ok());
        assert_eq!(res_mixed[6].as_ref().unwrap_err(), &ClientVerifyError::Wire(WireError::ProofTooLarge));
        assert_eq!(res_mixed[7].as_ref().unwrap_err(), &ClientVerifyError::InvalidStage1Hash);
    }
}
