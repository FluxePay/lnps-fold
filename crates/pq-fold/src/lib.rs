//! `pq-fold`: 2-round `SuperNeo` folding (`PiCCS -> PiRLC -> PiDEC`) down to `m_acc = 32 Rq`.
//!
//! Uses subring-module Ajtai matrices over:
//! - Round 1: `S_8 = Z_p[Z]/(Z^8 + 1)` (`Z <-> X^8`, `rank = 3` -> `24 Fp64` rows, `>= 169`-bit PQ SIS)
//! - Round 2: `S_16 = Z_p[Y]/(Y^16 + 1)` (`Y <-> X^4`, `rank = 6` -> `96 Fp64` rows, `>= 136`-bit PQ SIS)
//!
//! Both commitments commute with sparse ring folding challenges `rho in S_D`,
//! and reduce the 2-in-2-out spend CCS relation cleanly to a linear claim
//! `<g_final, s_i> == v_final` on `s_i in R_p^{32}` (`||s_i||_inf <= 1245`).

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;
use pq_ring::{Fp64, Fp64Ext2, Rq};
use pq_spend_circuit::{
    ACTIVE_MACRO_BLOCKS, CCS_LOG_VARS, CCS_NUM_CONS, CCS_NUM_VARS, CircuitError, CircuitParams,
    MACRO_BLOCK_BITS, SpendCcs, SpendPublicDigests,
};
use pq_wire::PublicInputs;
use serde::{Deserialize, Serialize};

pub const K1_MACRO_BLOCKS: usize = ACTIVE_MACRO_BLOCKS; // 30
pub const R1_RQ: usize = 64; // 64 Rq = 4096 coeffs per macro-block
pub const D1_SUB: usize = 8;
pub const STEP1: usize = 64 / D1_SUB; // 8
pub const RANK1_SUB: usize = 3;
pub const N1_ROWS: usize = RANK1_SUB * D1_SUB; // 24
pub const RHO1_BOUND: i64 = 32_768; // |C_8| = 65537^8 > 2^128
pub const BASE1_DEC: i64 = 253; // balanced [-126, 126], 253^3/2 = 8,097,138 > 30*262144
pub const DIGITS1_DEC: usize = 3;
pub const B1_INF_BOUND: i64 = 126;

pub const K2_CHUNKS: usize = 12; // 3 * 64 Rq = 192 Rq = 12 * 16 Rq
pub const R2_RQ: usize = 16; // 16 Rq = 1024 coeffs per chunk
pub const M2_CHUNKS_SCALARS: usize = K2_CHUNKS * R2_RQ * 64; // 12,288
pub const R2_LOG_VARS: usize = 14; // 2^14 = 16,384 >= 12,288
pub const D2_SUB: usize = 16;
pub const STEP2: usize = 64 / D2_SUB; // 4
pub const RANK2_SUB: usize = 6;
pub const N2_ROWS: usize = RANK2_SUB * D2_SUB; // 96
pub const RHO2_BOUND: i64 = 128; // |C_16| = 257^16 > 2^128
pub const BASE2_DEC: i64 = 2_491; // balanced [-1245, 1245], 2491^2/2 = 3,102,540 > 12*2048*126
pub const DIGITS2_DEC: usize = 2;
pub const M_ACC_RQ: usize = DIGITS2_DEC * R2_RQ; // 32 Rq = 2,048 coeffs
pub const M_ACC_COEFFS: usize = M_ACC_RQ * 64; // 2,048
pub const S_INF_BOUND: i64 = 1_245;

pub const DOMAIN_FOLD_MATRIX: &[u8] = b"FLUXE-PQ-FOLD-MAT-V1";
pub const DOMAIN_FOLD_FS: &[u8] = b"FLUXE-PQ-FOLD-FS-V1";

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum FoldError {
    Circuit(CircuitError),
    MalformedProof,
    SumcheckFailed(u8),
    EvalClaimFailed,
    WitnessNormExceeded,
    NonCanonicalElement,
}

impl From<CircuitError> for FoldError {
    fn from(e: CircuitError) -> Self {
        Self::Circuit(e)
    }
}

/// Public Ajtai folding matrices for Round 1 (`S_8`) and Round 2 (`S_16`).
#[derive(Clone, Debug)]
pub struct FoldParams {
    pub seed_32b: [u8; 32],
    /// `RANK1_SUB * (R1_RQ * STEP1) * D1_SUB` (`3 * 512 * 8 = 12,288 Fp64`, ~96 KiB)
    pub a_macro: Vec<Fp64>,
    /// `RANK2_SUB * (R2_RQ * STEP2) * D2_SUB` (`6 * 64 * 16 = 6,144 Fp64`, ~48 KiB)
    pub a_chunk: Vec<Fp64>,
}

fn expand_fp64(domain: &[u8], tag: u8, seed: &[u8; 32], len: usize) -> Vec<Fp64> {
    let mut h = blake3::Hasher::new();
    h.update(domain);
    h.update(&[tag]);
    h.update(seed);
    let mut xof = h.finalize_xof();
    let mut raw = vec![0u8; len * 8];
    xof.fill(&mut raw);
    let mut out = Vec::with_capacity(len);
    for chunk in raw.chunks_exact(8) {
        out.push(Fp64::from_u64(u64::from_le_bytes(chunk.try_into().unwrap())));
    }
    out
}

impl FoldParams {
    pub fn from_seed(seed_32b: [u8; 32]) -> Self {
        Self {
            seed_32b,
            a_macro: expand_fp64(
                DOMAIN_FOLD_MATRIX,
                1,
                &seed_32b,
                RANK1_SUB * R1_RQ * STEP1 * D1_SUB,
            ),
            a_chunk: expand_fp64(
                DOMAIN_FOLD_MATRIX,
                2,
                &seed_32b,
                RANK2_SUB * R2_RQ * STEP2 * D2_SUB,
            ),
        }
    }
}

/// Negacyclic product in `Z_p[Z]/(Z^D + 1)`: `a * b`.
#[inline]
fn subring_mul_fp<const D: usize>(a: &[Fp64; D], b: &[Fp64; D]) -> [Fp64; D] {
    let mut out = [Fp64::ZERO; D];
    for i in 0..D {
        let mut sum = Fp64::ZERO;
        for j in 0..D {
            if i >= j {
                sum = sum.add(a[j].mul(b[i - j]));
            } else {
                sum = sum.sub(a[j].mul(b[D + i - j]));
            }
        }
        out[i] = sum;
    }
    out
}

/// Negacyclic product in `(F_{p^2})[Z]/(Z^D + 1)`: `a (in S_D) * b (in S_D x F_{p^2})`.
#[inline]
fn subring_mul_mixed<const D: usize>(a: &[Fp64; D], b: &[Fp64Ext2; D]) -> [Fp64Ext2; D] {
    let mut out = [Fp64Ext2::ZERO; D];
    for i in 0..D {
        let mut sum = Fp64Ext2::ZERO;
        for j in 0..D {
            if i >= j {
                sum += b[i - j].mul_base(a[j]);
            } else {
                sum -= b[D + i - j].mul_base(a[j]);
            }
        }
        out[i] = sum;
    }
    out
}

/// Commit a witness block `w` (`r_rq * 64` `i64` scalars) using subring-linear Ajtai matrix `a`.
fn commit_subring<const D: usize, const STEP: usize>(
    a: &[Fp64],
    rank: usize,
    r_rq: usize,
    w_i64: &[i64],
) -> Vec<Fp64> {
    debug_assert_eq!(D * STEP, 64);
    let cols_sub = r_rq * STEP;
    debug_assert_eq!(w_i64.len(), r_rq * 64);
    debug_assert_eq!(a.len(), rank * cols_sub * D);

    // Pre-extract w into residue blocks as Fp64
    let mut w_sub = vec![[Fp64::ZERO; D]; cols_sub];
    for col in 0..r_rq {
        let base = col * 64;
        for u in 0..STEP {
            let mut blk = [Fp64::ZERO; D];
            for t in 0..D {
                blk[t] = Fp64::from_i64(w_i64[base + u + STEP * t]);
            }
            w_sub[col * STEP + u] = blk;
        }
    }

    let mut out = vec![Fp64::ZERO; rank * D];
    for r in 0..rank {
        let mut acc = [Fp64::ZERO; D];
        for k in 0..cols_sub {
            let a_blk: &[Fp64; D] = a[(r * cols_sub + k) * D..(r * cols_sub + k + 1) * D]
                .try_into()
                .unwrap();
            let prod = subring_mul_fp::<D>(a_blk, &w_sub[k]);
            for i in 0..D {
                acc[i] = acc[i].add(prod[i]);
            }
        }
        out[r * D..(r + 1) * D].copy_from_slice(&acc);
    }
    out
}

/// Fast binary-witness specialization of `commit_subring` (`D=8, STEP=8`).
fn commit_subring_bits_d8(a: &[Fp64], rank: usize, r_rq: usize, bits: &[u8]) -> Vec<Fp64> {
    let cols_sub = r_rq * STEP1;
    debug_assert_eq!(bits.len(), r_rq * 64);
    let mut out = vec![Fp64::ZERO; rank * D1_SUB];
    for r in 0..rank {
        let mut acc = [Fp64::ZERO; D1_SUB];
        for col in 0..r_rq {
            let base = col * 64;
            for u in 0..STEP1 {
                let k = col * STEP1 + u;
                let a_blk = &a[(r * cols_sub + k) * D1_SUB..(r * cols_sub + k + 1) * D1_SUB];
                for t in 0..D1_SUB {
                    if bits[base + u + STEP1 * t] != 0 {
                        // Add a_blk * Z^t mod (Z^8 + 1)
                        for j in 0..D1_SUB {
                            let idx = j + t;
                            if idx < D1_SUB {
                                acc[idx] = acc[idx].add(a_blk[j]);
                            } else {
                                acc[idx - D1_SUB] = acc[idx - D1_SUB].sub(a_blk[j]);
                            }
                        }
                    }
                }
            }
        }
        out[r * D1_SUB..(r + 1) * D1_SUB].copy_from_slice(&acc);
    }
    out
}

/// Compute `P(Z) = sum_{c, u} tilde_g_{c, u}(Z) * W_{c, u}(Z) in S_D x F_{p^2}`
/// where `tilde_g_{c, u}(Z) = g_{c,u,0} - sum_{t=1}^{D-1} g_{c,u,t} Z^{D - t}`.
/// Its constant term (`P[0]`) is `<g, W>`.
fn compute_inner_prod_poly<const D: usize, const STEP: usize>(
    g: &[Fp64Ext2],
    w_i64: &[i64],
    r_rq: usize,
) -> [Fp64Ext2; D] {
    debug_assert_eq!(g.len(), r_rq * 64);
    debug_assert_eq!(w_i64.len(), r_rq * 64);
    let mut out = [Fp64Ext2::ZERO; D];
    for col in 0..r_rq {
        let base = col * 64;
        for u in 0..STEP {
            for t_w in 0..D {
                let wv = w_i64[base + u + STEP * t_w];
                if wv == 0 {
                    continue;
                }
                let w_fp = Fp64::from_i64(wv);
                for t_g in 0..D {
                    let gv = g[base + u + STEP * t_g];
                    // term is gv * w_fp * Z^(t_w - t_g) mod (Z^D + 1)
                    if t_w >= t_g {
                        out[t_w - t_g] += gv.mul_base(w_fp);
                    } else {
                        out[D + t_w - t_g] -= gv.mul_base(w_fp);
                    }
                }
            }
        }
    }
    out
}

fn compute_inner_prod_poly_bits_d8(g: &[Fp64Ext2], bits: &[u8], r_rq: usize) -> [Fp64Ext2; D1_SUB] {
    let mut out = [Fp64Ext2::ZERO; D1_SUB];
    for col in 0..r_rq {
        let base = col * 64;
        for u in 0..STEP1 {
            for t_w in 0..D1_SUB {
                if bits[base + u + STEP1 * t_w] == 0 {
                    continue;
                }
                for t_g in 0..D1_SUB {
                    let gv = g[base + u + STEP1 * t_g];
                    if t_w >= t_g {
                        out[t_w - t_g] += gv;
                    } else {
                        out[D1_SUB + t_w - t_g] -= gv;
                    }
                }
            }
        }
    }
    out
}

/// Fold `K` vectors of `i64` scalars (`r_rq * 64` each) by subring challenges `rho in S_D`:
/// `out = sum_k rho_k * W_k` (exact integer arithmetic, zero overflow for bounded `rho, W`).
fn fold_witness_subring<const D: usize, const STEP: usize>(
    rhos: &[[i64; D]],
    blocks: &[&[i64]],
    r_rq: usize,
) -> Vec<i64> {
    let n = r_rq * 64;
    let mut out = vec![0i64; n];
    for (rho, blk) in rhos.iter().zip(blocks.iter()) {
        debug_assert_eq!(blk.len(), n);
        for col in 0..r_rq {
            let base = col * 64;
            for u in 0..STEP {
                for i in 0..D {
                    let mut sum = 0i128;
                    for j in 0..D {
                        let c = rho[j] as i128;
                        if i >= j {
                            sum += c * (blk[base + u + STEP * (i - j)] as i128);
                        } else {
                            sum -= c * (blk[base + u + STEP * (D + i - j)] as i128);
                        }
                    }
                    out[base + u + STEP * i] += sum as i64;
                }
            }
        }
    }
    out
}

fn fold_bits_witness_subring_d8(rhos: &[[i64; D1_SUB]], bits_all: &[u8]) -> Vec<i64> {
    let mut out = vec![0i64; R1_RQ * 64];
    for (a, rho) in rhos.iter().enumerate() {
        let blk = &bits_all[a * MACRO_BLOCK_BITS..(a + 1) * MACRO_BLOCK_BITS];
        for col in 0..R1_RQ {
            let base = col * 64;
            for u in 0..STEP1 {
                for i in 0..D1_SUB {
                    let mut sum = 0i64;
                    for j in 0..D1_SUB {
                        let c = rho[j];
                        if i >= j {
                            if blk[base + u + STEP1 * (i - j)] != 0 {
                                sum += c;
                            }
                        } else if blk[base + u + STEP1 * (D1_SUB + i - j)] != 0 {
                            sum -= c;
                        }
                    }
                    out[base + u + STEP1 * i] += sum;
                }
            }
        }
    }
    out
}

/// Fold `K` commitments (`rank * D` `Fp64` coeffs each) by `rho in S_D`.
fn fold_commitments_subring<const D: usize>(
    rhos: &[[i64; D]],
    u_list: &[Vec<Fp64>],
    rank: usize,
) -> Vec<Fp64> {
    let mut out = vec![Fp64::ZERO; rank * D];
    for (rho_i64, u) in rhos.iter().zip(u_list.iter()) {
        let mut rho_fp = [Fp64::ZERO; D];
        for t in 0..D {
            rho_fp[t] = Fp64::from_i64(rho_i64[t]);
        }
        for r in 0..rank {
            let u_blk: &[Fp64; D] = u[r * D..(r + 1) * D].try_into().unwrap();
            let prod = subring_mul_fp::<D>(&rho_fp, u_blk);
            for t in 0..D {
                out[r * D + t] = out[r * D + t].add(prod[t]);
            }
        }
    }
    out
}

/// Fold `K` evaluation polynomials `P_k in S_D x F_{p^2}` by `rho in S_D`.
fn fold_polys_subring<const D: usize>(
    rhos: &[[i64; D]],
    polys: &[[Fp64Ext2; D]],
) -> [Fp64Ext2; D] {
    let mut out = [Fp64Ext2::ZERO; D];
    for (rho_i64, poly) in rhos.iter().zip(polys.iter()) {
        let mut rho_fp = [Fp64::ZERO; D];
        for t in 0..D {
            rho_fp[t] = Fp64::from_i64(rho_i64[t]);
        }
        let prod = subring_mul_mixed::<D>(&rho_fp, poly);
        for t in 0..D {
            out[t] += prod[t];
        }
    }
    out
}

/// Transpose helper: build vector `q` (`r_rq * 64` `Fp64Ext2`) such that for ALL `W`,
/// `<q, W> == sum_{r, d} weights[r * D + d] * (A * W)[r * D + d]`.
fn transpose_subring_matrix_weights<const D: usize, const STEP: usize>(
    a: &[Fp64],
    rank: usize,
    r_rq: usize,
    weights: &[Fp64Ext2],
) -> Vec<Fp64Ext2> {
    let cols_sub = r_rq * STEP;
    debug_assert_eq!(weights.len(), rank * D);
    let mut q = vec![Fp64Ext2::ZERO; r_rq * 64];
    for r in 0..rank {
        let w_r = &weights[r * D..(r + 1) * D];
        for col in 0..r_rq {
            let base = col * 64;
            for u in 0..STEP {
                let k = col * STEP + u;
                let a_blk = &a[(r * cols_sub + k) * D..(r * cols_sub + k + 1) * D];
                // (a_blk * W_{col, u})[i] = sum_{t=0..D-1} a_{(i - t) mod D} * (+/- W_t)
                for t in 0..D {
                    let mut acc = Fp64Ext2::ZERO;
                    for i in 0..D {
                        if i >= t {
                            acc += w_r[i].mul_base(a_blk[i - t]);
                        } else {
                            acc -= w_r[i].mul_base(a_blk[D + i - t]);
                        }
                    }
                    q[base + u + STEP * t] += acc;
                }
            }
        }
    }
    q
}

/// Transpose helper for inner product polynomial `P(Z) = tilde_g(Z) * W(Z)`:
/// build `q` (`r_rq * 64` `Fp64Ext2`) such that `<q, W> == sum_k delta[k] * P[k]`.
fn transpose_inner_prod_weights<const D: usize, const STEP: usize>(
    g: &[Fp64Ext2],
    r_rq: usize,
    delta: &[Fp64Ext2; D],
) -> Vec<Fp64Ext2> {
    debug_assert_eq!(g.len(), r_rq * 64);
    let mut q = vec![Fp64Ext2::ZERO; r_rq * 64];
    for col in 0..r_rq {
        let base = col * 64;
        for u in 0..STEP {
            for t_w in 0..D {
                let mut acc = Fp64Ext2::ZERO;
                for t_g in 0..D {
                    let gv = g[base + u + STEP * t_g];
                    if t_w >= t_g {
                        acc += delta[t_w - t_g] * gv;
                    } else {
                        acc -= delta[D + t_w - t_g] * gv;
                    }
                }
                q[base + u + STEP * t_w] = acc;
            }
        }
    }
    q
}

/// Balanced base-`B` decomposition (`-(B-1)/2 ..= (B-1)/2`), odd `B`.
fn balanced_decompose(vals: &[i64], base: i64, num_digits: usize) -> Vec<Vec<i64>> {
    let half = (base - 1) / 2;
    let mut digits = vec![vec![0i64; vals.len()]; num_digits];
    for (idx, &v) in vals.iter().enumerate() {
        let mut cur = v;
        for d in 0..num_digits {
            let mut rem = cur.rem_euclid(base);
            if rem > half {
                rem -= base;
            }
            digits[d][idx] = rem;
            cur = (cur - rem) / base;
        }
        debug_assert_eq!(cur, 0, "balanced_decompose overflow for {v}");
    }
    digits
}

/// Build multilinear equality evaluation table `eq(r, .)` of size `2^{r.len()}`.
/// Convention: `r[0]` is MSB (`x_0`), `r[k-1]` is LSB (`x_{k-1}`).
pub fn eq_table(r: &[Fp64Ext2]) -> Vec<Fp64Ext2> {
    let mut table = vec![Fp64Ext2::ONE];
    for &ri in r.iter().rev() {
        let one_minus_r = Fp64Ext2::ONE - ri;
        let mut next = Vec::with_capacity(table.len() * 2);
        for &v in &table {
            next.push(v * one_minus_r);
        }
        for &v in &table {
            next.push(v * ri);
        }
        table = next;
    }
    table
}

/// Evaluate `eq(r, q)` at two points `r, q in (F_{p^2})^k`.
pub fn eval_eq(r: &[Fp64Ext2], q: &[Fp64Ext2]) -> Fp64Ext2 {
    debug_assert_eq!(r.len(), q.len());
    let mut acc = Fp64Ext2::ONE;
    for (&ri, &qi) in r.iter().zip(q.iter()) {
        let one = Fp64Ext2::ONE;
        let term = (one - ri) * (one - qi) + ri * qi;
        acc *= term;
    }
    acc
}

/// Evaluate MLE `f` at point `r` (size `2^{r.len()}`).
pub fn eval_mle(vals: &[Fp64Ext2], r: &[Fp64Ext2]) -> Fp64Ext2 {
    debug_assert_eq!(vals.len(), 1usize << r.len());
    let mut cur = vals.to_vec();
    for &ri in r {
        let half = cur.len() / 2;
        for i in 0..half {
            cur[i] = cur[i] + ri * (cur[i + half] - cur[i]);
        }
        cur.truncate(half);
    }
    cur[0]
}

// ---------- Transcript Helper ----------

struct FoldTranscript {
    counter: u64,
    hasher: blake3::Hasher,
}

impl FoldTranscript {
    fn new(
        circuit_seed: &[u8; 32],
        fold_seed: &[u8; 32],
        pub_inputs: &PublicInputs,
        digests: &SpendPublicDigests,
    ) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(DOMAIN_FOLD_FS);
        hasher.update(circuit_seed);
        hasher.update(fold_seed);
        hasher.update(&pub_inputs.to_bytes());
        hasher.update(&digests.to_bytes());
        Self { counter: 0, hasher }
    }

    fn absorb_fp64(&mut self, xs: &[Fp64]) {
        for x in xs {
            self.hasher.update(&x.to_u64().to_le_bytes());
        }
    }

    fn absorb_ext2(&mut self, x: Fp64Ext2) {
        self.hasher.update(&x.c0.to_u64().to_le_bytes());
        self.hasher.update(&x.c1.to_u64().to_le_bytes());
    }

    fn absorb_ext2_slice(&mut self, xs: &[Fp64Ext2]) {
        for &x in xs {
            self.absorb_ext2(x);
        }
    }

    fn squeeze_bytes(&mut self, out: &mut [u8]) {
        let mut clone = self.hasher.clone();
        clone.update(&self.counter.to_le_bytes());
        self.counter += 1;
        clone.finalize_xof().fill(out);
    }

    fn squeeze_ext2(&mut self) -> Fp64Ext2 {
        let mut buf = [0u8; 16];
        self.squeeze_bytes(&mut buf);
        Fp64Ext2::new(
            Fp64::from_u64(u64::from_le_bytes(buf[0..8].try_into().unwrap())),
            Fp64::from_u64(u64::from_le_bytes(buf[8..16].try_into().unwrap())),
        )
    }

    fn squeeze_ext2_vec(&mut self, n: usize) -> Vec<Fp64Ext2> {
        let mut buf = vec![0u8; n * 16];
        self.squeeze_bytes(&mut buf);
        buf.chunks_exact(16)
            .map(|c| {
                Fp64Ext2::new(
                    Fp64::from_u64(u64::from_le_bytes(c[0..8].try_into().unwrap())),
                    Fp64::from_u64(u64::from_le_bytes(c[8..16].try_into().unwrap())),
                )
            })
            .collect()
    }

    /// Sample `k` subring challenges in `[-bound, bound]^D` (rejection-free modular map onto `[-bound, bound]`).
    fn squeeze_rho<const D: usize>(&mut self, k: usize, bound: i64) -> Vec<[i64; D]> {
        let span = (2 * bound + 1) as u64;
        let mut raw = vec![0u8; k * D * 8];
        self.squeeze_bytes(&mut raw);
        let mut out = Vec::with_capacity(k);
        let mut idx = 0;
        for _ in 0..k {
            let mut blk = [0i64; D];
            for t in 0..D {
                let v = u64::from_le_bytes(raw[idx * 8..(idx + 1) * 8].try_into().unwrap());
                idx += 1;
                blk[t] = (v % span) as i64 - bound;
            }
            out.push(blk);
        }
        out
    }

    fn digest(&self) -> [u8; 32] {
        let mut clone = self.hasher.clone();
        clone.update(&self.counter.to_le_bytes());
        *clone.finalize().as_bytes()
    }
}

// ---------- Compact Sumcheck Prover & Verifier ----------

/// Prove degree-3 CCS sumcheck: `sum_x eq(r1, x) * (a(x)*b(x) - c(x)) == 0`.
/// Returns `(rounds: [(c0, c2, c3); n], final_evals: [a_eval, b_eval, c_eval], challenge_point)`.
fn prove_row_sumcheck(
    eq_init: Vec<Fp64Ext2>,
    mut a: Vec<Fp64Ext2>,
    mut b: Vec<Fp64Ext2>,
    mut c: Vec<Fp64Ext2>,
    num_vars: usize,
    transcript: &mut FoldTranscript,
) -> (Vec<[Fp64Ext2; 3]>, [Fp64Ext2; 3], Vec<Fp64Ext2>) {
    let mut eq = eq_init;
    let mut rounds = Vec::with_capacity(num_vars);
    let mut r_chal = Vec::with_capacity(num_vars);

    for _ in 0..num_vars {
        let half = eq.len() / 2;
        let mut p0 = Fp64Ext2::ZERO;
        let mut p2 = Fp64Ext2::ZERO;
        let mut p3 = Fp64Ext2::ZERO;

        for i in 0..half {
            let e0 = eq[i];
            let e1 = eq[i + half];
            let a0 = a[i];
            let a1 = a[i + half];
            let b0 = b[i];
            let b1 = b[i + half];
            let c0 = c[i];
            let c1 = c[i + half];

            p0 += e0 * (a0 * b0 - c0);

            // At X = 2: val(2) = 2*v1 - v0
            let de = e1 - e0;
            let da = a1 - a0;
            let db = b1 - b0;
            let dc = c1 - c0;

            let e2 = e1 + de;
            let a2 = a1 + da;
            let b2 = b1 + db;
            let c2 = c1 + dc;
            p2 += e2 * (a2 * b2 - c2);

            let e3 = e2 + de;
            let a3 = a2 + da;
            let b3 = b2 + db;
            let c3 = c2 + dc;
            p3 += e3 * (a3 * b3 - c3);
        }

        // p(1) = claim - p0, interpolate (c0, c2, c3) for deg-3 p(X) = c0 + c1 X + c2 X^2 + c3 X^3
        // Let d1 = p(1) - p(0), d2 = p(2) - p(0), d3 = p(3) - p(0).
        // Wait: using evaluations (p0, p2, p3) needs claim for p1!
        // Instead, compute c2, c3 directly from (p0, p(1), p2, p3):
        // Let's compute p1 explicitly on the prover (saves needing claim passed in!).
        let mut p1 = Fp64Ext2::ZERO;
        for i in 0..half {
            p1 += eq[i + half] * (a[i + half] * b[i + half] - c[i + half]);
        }
        // Standard Newton -> monomial coefficients:
        // p(0) = c0
        // d1 = p1 - p0 = c1 + c2 + c3
        // d2 = p2 - p0 = 2 c1 + 4 c2 + 8 c3
        // d3 = p3 - p0 = 3 c1 + 9 c2 + 27 c3
        // d2 - 2*d1 = 2 c2 + 6 c3 => k1 = (d2 - 2*d1)/2 = c2 + 3 c3
        // d3 - 3*d1 = 6 c2 + 24 c3 => k2 = (d3 - 3*d1)/6 = c2 + 4 c3
        // => c3 = k2 - k1; c2 = k1 - 3*c3; c0 = p0.
        let d1 = p1 - p0;
        let d2 = p2 - p0;
        let d3 = p3 - p0;
        let inv2 = Fp64::TWO.inv().unwrap();
        let inv6 = Fp64::from_canonical_u64(6).inv().unwrap();
        let k1 = (d2 - d1.mul_base(Fp64::TWO)).mul_base(inv2);
        let k2 = (d3 - d1.mul_base(Fp64::from_canonical_u64(3))).mul_base(inv6);
        let coeff3 = k2 - k1;
        let coeff2 = k1 - coeff3.mul_base(Fp64::from_canonical_u64(3));
        let coeff0 = p0;

        rounds.push([coeff0, coeff2, coeff3]);
        transcript.absorb_ext2_slice(&[coeff0, coeff2, coeff3]);
        let r = transcript.squeeze_ext2();
        r_chal.push(r);

        for i in 0..half {
            eq[i] = eq[i] + r * (eq[i + half] - eq[i]);
            a[i] = a[i] + r * (a[i + half] - a[i]);
            b[i] = b[i] + r * (b[i + half] - b[i]);
            c[i] = c[i] + r * (c[i + half] - c[i]);
        }
        eq.truncate(half);
        a.truncate(half);
        b.truncate(half);
        c.truncate(half);
    }

    let final_evals = [a[0], b[0], c[0]];
    transcript.absorb_ext2_slice(&final_evals);
    (rounds, final_evals, r_chal)
}

fn verify_row_sumcheck(
    rounds: &[[Fp64Ext2; 3]],
    final_evals: [Fp64Ext2; 3],
    r1: &[Fp64Ext2],
    transcript: &mut FoldTranscript,
) -> Result<Vec<Fp64Ext2>, FoldError> {
    let num_vars = r1.len();
    if rounds.len() != num_vars {
        return Err(FoldError::SumcheckFailed(1));
    }
    let mut claim = Fp64Ext2::ZERO;
    let mut r_chal = Vec::with_capacity(num_vars);
    for &[c0, c2, c3] in rounds {
        // c0 + (claim - 2 c0 - c2 - c3) X + c2 X^2 + c3 X^3
        let c1 = claim - c0.mul_base(Fp64::TWO) - c2 - c3;
        transcript.absorb_ext2_slice(&[c0, c2, c3]);
        let r = transcript.squeeze_ext2();
        r_chal.push(r);
        claim = c0 + r * (c1 + r * (c2 + r * c3));
    }
    transcript.absorb_ext2_slice(&final_evals);
    let expected = eval_eq(r1, &r_chal) * (final_evals[0] * final_evals[1] - final_evals[2]);
    if claim != expected {
        return Err(FoldError::SumcheckFailed(2));
    }
    Ok(r_chal)
}

/// Prove degree-2 inner product sumcheck: `sum_y q(y) * w(y) == claim`.
/// Returns `(rounds: [(c0, c2); n], w_eval, challenge_point)`.
fn prove_dot_sumcheck(
    mut q: Vec<Fp64Ext2>,
    mut w: Vec<Fp64Ext2>,
    num_vars: usize,
    transcript: &mut FoldTranscript,
) -> (Vec<[Fp64Ext2; 2]>, Fp64Ext2, Vec<Fp64Ext2>) {
    debug_assert_eq!(q.len(), 1usize << num_vars);
    debug_assert_eq!(w.len(), 1usize << num_vars);
    let mut rounds = Vec::with_capacity(num_vars);
    let mut r_chal = Vec::with_capacity(num_vars);

    for _ in 0..num_vars {
        let half = q.len() / 2;
        let mut p0 = Fp64Ext2::ZERO;
        let mut c2 = Fp64Ext2::ZERO;
        for i in 0..half {
            let q0 = q[i];
            let dq = q[i + half] - q0;
            let w0 = w[i];
            let dw = w[i + half] - w0;
            p0 += q0 * w0;
            c2 += dq * dw;
        }
        rounds.push([p0, c2]);
        transcript.absorb_ext2_slice(&[p0, c2]);
        let r = transcript.squeeze_ext2();
        r_chal.push(r);

        for i in 0..half {
            q[i] = q[i] + r * (q[i + half] - q[i]);
            w[i] = w[i] + r * (w[i + half] - w[i]);
        }
        q.truncate(half);
        w.truncate(half);
    }

    let w_eval = w[0];
    transcript.absorb_ext2(w_eval);
    (rounds, w_eval, r_chal)
}

fn verify_dot_sumcheck(
    rounds: &[[Fp64Ext2; 2]],
    w_eval: Fp64Ext2,
    initial_claim: Fp64Ext2,
    num_vars: usize,
    transcript: &mut FoldTranscript,
) -> Result<(Vec<Fp64Ext2>, Fp64Ext2), FoldError> {
    if rounds.len() != num_vars {
        return Err(FoldError::SumcheckFailed(3));
    }
    let mut claim = initial_claim;
    let mut r_chal = Vec::with_capacity(num_vars);
    for &[c0, c2] in rounds {
        let c1 = claim - c0.mul_base(Fp64::TWO) - c2;
        transcript.absorb_ext2_slice(&[c0, c2]);
        let r = transcript.squeeze_ext2();
        r_chal.push(r);
        claim = c0 + r * (c1 + r * c2);
    }
    transcript.absorb_ext2(w_eval);
    Ok((r_chal, claim))
}

// ---------- Proof Structure & Serialization ----------

/// Compact 2-round `SuperNeo` fold proof (fixed `25,310 B`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FoldProof {
    pub digests: SpendPublicDigests,
    /// `30 * 24 = 720` `Fp64` (`5,760 B`)
    pub u_macro: Vec<Fp64>,
    /// `17` rounds `[(c0, c2, c3)]` (`816 B`)
    pub r1_row_sc: Vec<[Fp64Ext2; 3]>,
    /// `[a_eval, b_eval, c_eval]` (`48 B`)
    pub r1_row_evals: [Fp64Ext2; 3],
    /// `17` rounds `[(c0, c2)]` (`544 B`)
    pub r1_col_sc: Vec<[Fp64Ext2; 2]>,
    /// `w(r_col)` (`16 B`)
    pub r1_col_w_eval: Fp64Ext2,
    /// `30 * 8 - 1 = 239` `Fp64Ext2` coeffs (`3,824 B`), omitting `p_a[29][0]`
    pub p_a_coeffs: Vec<Fp64Ext2>,
    /// `12 * 96 = 1,152` `Fp64` (`9,216 B`)
    pub u_chunk: Vec<Fp64>,
    /// `14` rounds `[(c0, c2)]` (`448 B`)
    pub r2_sc: Vec<[Fp64Ext2; 2]>,
    /// `w^{(2)}(r'_col)` (`16 B`)
    pub r2_w_eval: Fp64Ext2,
    /// `12 * 16 - 1 = 191` `Fp64Ext2` coeffs (`3,056 B`), omitting `p_b[11][0]`
    pub p_b_coeffs: Vec<Fp64Ext2>,
}

impl FoldProof {
    pub const EXPECTED_BYTES: usize = 560 + 5760 + 816 + 48 + 544 + 16 + 3824 + 9216 + 448 + 16 + 3056; // 24,304 B

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(Self::EXPECTED_BYTES);
        out.extend_from_slice(&self.digests.to_bytes());
        for x in &self.u_macro {
            out.extend_from_slice(&x.to_u64().to_le_bytes());
        }
        for [c0, c2, c3] in &self.r1_row_sc {
            for c in [c0, c2, c3] {
                out.extend_from_slice(&c.c0.to_u64().to_le_bytes());
                out.extend_from_slice(&c.c1.to_u64().to_le_bytes());
            }
        }
        for c in &self.r1_row_evals {
            out.extend_from_slice(&c.c0.to_u64().to_le_bytes());
            out.extend_from_slice(&c.c1.to_u64().to_le_bytes());
        }
        for [c0, c2] in &self.r1_col_sc {
            for c in [c0, c2] {
                out.extend_from_slice(&c.c0.to_u64().to_le_bytes());
                out.extend_from_slice(&c.c1.to_u64().to_le_bytes());
            }
        }
        out.extend_from_slice(&self.r1_col_w_eval.c0.to_u64().to_le_bytes());
        out.extend_from_slice(&self.r1_col_w_eval.c1.to_u64().to_le_bytes());
        for c in &self.p_a_coeffs {
            out.extend_from_slice(&c.c0.to_u64().to_le_bytes());
            out.extend_from_slice(&c.c1.to_u64().to_le_bytes());
        }
        for x in &self.u_chunk {
            out.extend_from_slice(&x.to_u64().to_le_bytes());
        }
        for [c0, c2] in &self.r2_sc {
            for c in [c0, c2] {
                out.extend_from_slice(&c.c0.to_u64().to_le_bytes());
                out.extend_from_slice(&c.c1.to_u64().to_le_bytes());
            }
        }
        out.extend_from_slice(&self.r2_w_eval.c0.to_u64().to_le_bytes());
        out.extend_from_slice(&self.r2_w_eval.c1.to_u64().to_le_bytes());
        for c in &self.p_b_coeffs {
            out.extend_from_slice(&c.c0.to_u64().to_le_bytes());
            out.extend_from_slice(&c.c1.to_u64().to_le_bytes());
        }
        debug_assert_eq!(out.len(), Self::EXPECTED_BYTES);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FoldError> {
        if bytes.len() != Self::EXPECTED_BYTES {
            return Err(FoldError::MalformedProof);
        }
        let mut off = 0usize;
        let read_fp64 = |b: &[u8], off: &mut usize| -> Result<Fp64, FoldError> {
            let v = u64::from_le_bytes(b[*off..*off + 8].try_into().unwrap());
            *off += 8;
            if v >= pq_ring::MODULUS {
                return Err(FoldError::NonCanonicalElement);
            }
            Ok(Fp64::from_canonical_u64(v))
        };
        let read_ext2 = |b: &[u8], off: &mut usize| -> Result<Fp64Ext2, FoldError> {
            let c0 = read_fp64(b, off)?;
            let c1 = read_fp64(b, off)?;
            Ok(Fp64Ext2::new(c0, c1))
        };

        let digests = SpendPublicDigests::from_bytes(&bytes[off..off + SpendPublicDigests::BYTES])?;
        off += SpendPublicDigests::BYTES;

        let mut u_macro = Vec::with_capacity(K1_MACRO_BLOCKS * N1_ROWS);
        for _ in 0..(K1_MACRO_BLOCKS * N1_ROWS) {
            u_macro.push(read_fp64(bytes, &mut off)?);
        }
        let mut r1_row_sc = Vec::with_capacity(CCS_LOG_VARS);
        for _ in 0..CCS_LOG_VARS {
            r1_row_sc.push([
                read_ext2(bytes, &mut off)?,
                read_ext2(bytes, &mut off)?,
                read_ext2(bytes, &mut off)?,
            ]);
        }
        let r1_row_evals = [
            read_ext2(bytes, &mut off)?,
            read_ext2(bytes, &mut off)?,
            read_ext2(bytes, &mut off)?,
        ];
        let mut r1_col_sc = Vec::with_capacity(CCS_LOG_VARS);
        for _ in 0..CCS_LOG_VARS {
            r1_col_sc.push([read_ext2(bytes, &mut off)?, read_ext2(bytes, &mut off)?]);
        }
        let r1_col_w_eval = read_ext2(bytes, &mut off)?;
        let mut p_a_coeffs = Vec::with_capacity(K1_MACRO_BLOCKS * D1_SUB - 1);
        for _ in 0..(K1_MACRO_BLOCKS * D1_SUB - 1) {
            p_a_coeffs.push(read_ext2(bytes, &mut off)?);
        }
        let mut u_chunk = Vec::with_capacity(K2_CHUNKS * N2_ROWS);
        for _ in 0..(K2_CHUNKS * N2_ROWS) {
            u_chunk.push(read_fp64(bytes, &mut off)?);
        }
        let mut r2_sc = Vec::with_capacity(R2_LOG_VARS);
        for _ in 0..R2_LOG_VARS {
            r2_sc.push([read_ext2(bytes, &mut off)?, read_ext2(bytes, &mut off)?]);
        }
        let r2_w_eval = read_ext2(bytes, &mut off)?;
        let mut p_b_coeffs = Vec::with_capacity(K2_CHUNKS * D2_SUB - 1);
        for _ in 0..(K2_CHUNKS * D2_SUB - 1) {
            p_b_coeffs.push(read_ext2(bytes, &mut off)?);
        }
        debug_assert_eq!(off, bytes.len());
        Ok(Self {
            digests,
            u_macro,
            r1_row_sc,
            r1_row_evals,
            r1_col_sc,
            r1_col_w_eval,
            p_a_coeffs,
            u_chunk,
            r2_sc,
            r2_w_eval,
            p_b_coeffs,
        })
    }
}

/// Output of `prove_fold`: fold proof + reduced `s_i in R_p^{32}` + linear claim `(<g_final, s_i> == v_final)`.
#[derive(Clone, Debug)]
pub struct FoldProverOutput {
    pub proof: FoldProof,
    /// `32 Rq` (`2,048` integer coefficients in `[-1245, 1245]`).
    pub s_i: [Rq; M_ACC_RQ],
    pub s_i_ints: Vec<i64>,
    pub g_final: Vec<Fp64Ext2>,
    pub v_final: Fp64Ext2,
    pub fold_transcript_digest: [u8; 32],
}

/// Verified skeleton returned by `verify_fold_skeleton` for `pq-lnps-zk` final check.
#[derive(Clone, Debug)]
pub struct FoldVerifierOutput {
    pub g_final: Vec<Fp64Ext2>,
    pub v_final: Fp64Ext2,
    pub fold_transcript_digest: [u8; 32],
}

/// Run the 2-round `SuperNeo` prover on a binary CCS witness `w` (`131,072` bytes).
pub fn prove_fold(
    circuit_params: &CircuitParams,
    fold_params: &FoldParams,
    pub_inputs: &PublicInputs,
    digests: &SpendPublicDigests,
    w: &[u8],
) -> Result<FoldProverOutput, FoldError> {
    digests.verify_against_public_inputs(pub_inputs)?;
    let ccs = SpendCcs::build(circuit_params, pub_inputs, digests);
    let (a_vec, b_vec, c_vec) = ccs.eval_and_check_witness(circuit_params, w)?;

    let mut transcript = FoldTranscript::new(
        &circuit_params.seed_32b,
        &fold_params.seed_32b,
        pub_inputs,
        digests,
    );

    // 1. Macro-block commitments (30 * 24 Fp64)
    let mut u_macro = Vec::with_capacity(K1_MACRO_BLOCKS * N1_ROWS);
    let mut u_macro_vecs = Vec::with_capacity(K1_MACRO_BLOCKS);
    for a in 0..K1_MACRO_BLOCKS {
        let bits = &w[a * MACRO_BLOCK_BITS..(a + 1) * MACRO_BLOCK_BITS];
        let u_a = commit_subring_bits_d8(&fold_params.a_macro, RANK1_SUB, R1_RQ, bits);
        u_macro.extend_from_slice(&u_a);
        u_macro_vecs.push(u_a);
    }
    transcript.absorb_fp64(&u_macro);

    // 2. Round 1 PiCCS Row-Sumcheck
    let r1 = transcript.squeeze_ext2_vec(CCS_LOG_VARS);
    let eta = transcript.squeeze_ext2();
    let eq_r1 = eq_table(&r1);
    let (r1_row_sc, r1_row_evals, r_x) =
        prove_row_sumcheck(eq_r1, a_vec, b_vec, c_vec, CCS_LOG_VARS, &mut transcript);

    // 3. Build q1 at r_x and run Round 1 Col-Sumcheck
    let eq_rx = eq_table(&r_x);
    let (q1, const_eval) = ccs.fold_eval_query(circuit_params, &eq_rx, eta);
    drop(eq_rx);
    let w_ext: Vec<Fp64Ext2> = w
        .iter()
        .map(|&bit| Fp64Ext2::from_base(Fp64::from_canonical_u64(bit as u64)))
        .collect();
    let (r1_col_sc, r1_col_w_eval, r_col) =
        prove_dot_sumcheck(q1, w_ext, CCS_LOG_VARS, &mut transcript);
    let _ = const_eval; // verified in verifier against r1_row_evals

    // Split r_col = (r_hi[0..5], r_lo[0..12])
    let (_r_hi, r_lo) = r_col.split_at(5);
    let eq_lo = eq_table(r_lo); // 4,096
    let mut p_a_full = Vec::with_capacity(K1_MACRO_BLOCKS);
    for a in 0..K1_MACRO_BLOCKS {
        let bits = &w[a * MACRO_BLOCK_BITS..(a + 1) * MACRO_BLOCK_BITS];
        p_a_full.push(compute_inner_prod_poly_bits_d8(&eq_lo, bits, R1_RQ));
    }
    let mut p_a_coeffs = Vec::with_capacity(K1_MACRO_BLOCKS * D1_SUB - 1);
    for (a, poly) in p_a_full.iter().enumerate() {
        for k in 0..D1_SUB {
            if a == K1_MACRO_BLOCKS - 1 && k == 0 {
                continue; // reconstructed by verifier
            }
            p_a_coeffs.push(poly[k]);
        }
    }
    transcript.absorb_ext2_slice(&p_a_coeffs);

    // 4. Round 1 PiRLC -> W* -> PiDEC (base-253, 3 digits -> 12 chunks of 16 Rq)
    let rhos1 = transcript.squeeze_rho::<D1_SUB>(K1_MACRO_BLOCKS, RHO1_BOUND);
    let u_star = fold_commitments_subring::<D1_SUB>(&rhos1, &u_macro_vecs, RANK1_SUB);
    let p_star = fold_polys_subring::<D1_SUB>(&rhos1, &p_a_full);
    let w_star = fold_bits_witness_subring_d8(&rhos1, &w[0..K1_MACRO_BLOCKS * MACRO_BLOCK_BITS]);
    let digits1 = balanced_decompose(&w_star, BASE1_DEC, DIGITS1_DEC);

    // Flatten digits1 into 12 chunks of 1,024 scalars (16 Rq each)
    let mut w2_flat = Vec::with_capacity(M2_CHUNKS_SCALARS);
    for d in &digits1 {
        w2_flat.extend_from_slice(d);
    }

    // 5. Round 2 chunk commitments (12 * 96 Fp64)
    let mut u_chunk = Vec::with_capacity(K2_CHUNKS * N2_ROWS);
    let mut u_chunk_vecs = Vec::with_capacity(K2_CHUNKS);
    for b in 0..K2_CHUNKS {
        let blk = &w2_flat[b * R2_RQ * 64..(b + 1) * R2_RQ * 64];
        let ub = commit_subring::<D2_SUB, STEP2>(&fold_params.a_chunk, RANK2_SUB, R2_RQ, blk);
        u_chunk.extend_from_slice(&ub);
        u_chunk_vecs.push(ub);
    }
    transcript.absorb_fp64(&u_chunk);

    // 6. Batch Round 1 invariants (`A_macro W* = u*` & `tilde_eq_lo W* = p*`) into q2
    let beta = transcript.squeeze_ext2_vec(N1_ROWS);
    let delta_vec = transcript.squeeze_ext2_vec(D1_SUB);
    let delta: [Fp64Ext2; D1_SUB] = delta_vec.try_into().unwrap();
    let q_a_macro = transpose_subring_matrix_weights::<D1_SUB, STEP1>(
        &fold_params.a_macro,
        RANK1_SUB,
        R1_RQ,
        &beta,
    );
    let q_p_macro = transpose_inner_prod_weights::<D1_SUB, STEP1>(&eq_lo, R1_RQ, &delta);

    let mut q_base = vec![Fp64Ext2::ZERO; MACRO_BLOCK_BITS];
    for i in 0..MACRO_BLOCK_BITS {
        q_base[i] = q_a_macro[i] + q_p_macro[i];
    }

    let mut q2 = vec![Fp64Ext2::ZERO; 1usize << R2_LOG_VARS];
    let mut pow_b = Fp64::ONE;
    let base1_fp = Fp64::from_i64(BASE1_DEC);
    for d in 0..DIGITS1_DEC {
        let off = d * MACRO_BLOCK_BITS;
        for i in 0..MACRO_BLOCK_BITS {
            q2[off + i] = q_base[i].mul_base(pow_b);
        }
        pow_b = pow_b.mul(base1_fp);
    }
    let mut w2_padded = vec![Fp64Ext2::ZERO; 1usize << R2_LOG_VARS];
    for (i, &val) in w2_flat.iter().enumerate() {
        w2_padded[i] = Fp64Ext2::from_base(Fp64::from_i64(val));
    }

    let _v2_expected = {
        let mut s = Fp64Ext2::ZERO;
        for i in 0..N1_ROWS {
            s += beta[i].mul_base(u_star[i]);
        }
        for i in 0..D1_SUB {
            s += delta[i] * p_star[i];
        }
        s
    };

    let (r2_sc, r2_w_eval, r2_col) =
        prove_dot_sumcheck(q2, w2_padded, R2_LOG_VARS, &mut transcript);

    let (r2_hi, r2_lo) = r2_col.split_at(4);
    let eq_r2_lo = eq_table(r2_lo); // 1,024
    let mut p_b_full = Vec::with_capacity(K2_CHUNKS);
    for b in 0..K2_CHUNKS {
        let blk = &w2_flat[b * R2_RQ * 64..(b + 1) * R2_RQ * 64];
        p_b_full.push(compute_inner_prod_poly::<D2_SUB, STEP2>(&eq_r2_lo, blk, R2_RQ));
    }
    let mut p_b_coeffs = Vec::with_capacity(K2_CHUNKS * D2_SUB - 1);
    for (b, poly) in p_b_full.iter().enumerate() {
        for k in 0..D2_SUB {
            if b == K2_CHUNKS - 1 && k == 0 {
                continue;
            }
            p_b_coeffs.push(poly[k]);
        }
    }
    transcript.absorb_ext2_slice(&p_b_coeffs);

    // 7. Round 2 PiRLC -> w** -> PiDEC (base-2491, 2 digits -> s_i in R_p^{32})
    let rhos2 = transcript.squeeze_rho::<D2_SUB>(K2_CHUNKS, RHO2_BOUND);
    let u_star2 = fold_commitments_subring::<D2_SUB>(&rhos2, &u_chunk_vecs, RANK2_SUB);
    let p_star2 = fold_polys_subring::<D2_SUB>(&rhos2, &p_b_full);
    let chunk_slices: Vec<&[i64]> = (0..K2_CHUNKS)
        .map(|b| &w2_flat[b * R2_RQ * 64..(b + 1) * R2_RQ * 64])
        .collect();
    let w_star2 = fold_witness_subring::<D2_SUB, STEP2>(&rhos2, &chunk_slices, R2_RQ);

    let digits2 = balanced_decompose(&w_star2, BASE2_DEC, DIGITS2_DEC);
    let mut s_i_ints = Vec::with_capacity(M_ACC_COEFFS);
    s_i_ints.extend_from_slice(&digits2[0]);
    s_i_ints.extend_from_slice(&digits2[1]);

    for &v in &s_i_ints {
        if v.abs() > S_INF_BOUND {
            return Err(FoldError::WitnessNormExceeded);
        }
    }

    let mut s_i = [Rq::ZERO; M_ACC_RQ];
    for j in 0..M_ACC_RQ {
        let mut coeffs = [Fp64::ZERO; 64];
        for c in 0..64 {
            coeffs[c] = Fp64::from_i64(s_i_ints[j * 64 + c]);
        }
        s_i[j] = Rq::from_coeffs(coeffs);
    }

    // 8. Final batched linear claim on s_i: <g_final, s_i> == v_final
    let gamma_u = transcript.squeeze_ext2_vec(N2_ROWS);
    let gamma_p_vec = transcript.squeeze_ext2_vec(D2_SUB);
    let gamma_p: [Fp64Ext2; D2_SUB] = gamma_p_vec.try_into().unwrap();
    let q_a_chunk = transpose_subring_matrix_weights::<D2_SUB, STEP2>(
        &fold_params.a_chunk,
        RANK2_SUB,
        R2_RQ,
        &gamma_u,
    );
    let q_p_chunk = transpose_inner_prod_weights::<D2_SUB, STEP2>(&eq_r2_lo, R2_RQ, &gamma_p);
    let mut g_base = vec![Fp64Ext2::ZERO; R2_RQ * 64];
    for i in 0..(R2_RQ * 64) {
        g_base[i] = q_a_chunk[i] + q_p_chunk[i];
    }
    let mut g_final = vec![Fp64Ext2::ZERO; M_ACC_COEFFS];
    let base2_fp = Fp64::from_i64(BASE2_DEC);
    for i in 0..(R2_RQ * 64) {
        g_final[i] = g_base[i];
        g_final[R2_RQ * 64 + i] = g_base[i].mul_base(base2_fp);
    }
    let mut v_final = Fp64Ext2::ZERO;
    for i in 0..N2_ROWS {
        v_final += gamma_u[i].mul_base(u_star2[i]);
    }
    for i in 0..D2_SUB {
        v_final += gamma_p[i] * p_star2[i];
    }

    let _ = r2_hi;
    let fold_transcript_digest = transcript.digest();

    Ok(FoldProverOutput {
        proof: FoldProof {
            digests: digests.clone(),
            u_macro,
            r1_row_sc,
            r1_row_evals,
            r1_col_sc,
            r1_col_w_eval,
            p_a_coeffs,
            u_chunk,
            r2_sc,
            r2_w_eval,
            p_b_coeffs,
        },
        s_i,
        s_i_ints,
        g_final,
        v_final,
        fold_transcript_digest,
    })
}

/// Non-stubbed verifier for the 2-round `SuperNeo` fold proof.
pub fn verify_fold_skeleton(
    circuit_params: &CircuitParams,
    fold_params: &FoldParams,
    pub_inputs: &PublicInputs,
    proof: &FoldProof,
) -> Result<FoldVerifierOutput, FoldError> {
    proof.digests.verify_against_public_inputs(pub_inputs)?;
    if proof.u_macro.len() != K1_MACRO_BLOCKS * N1_ROWS
        || proof.p_a_coeffs.len() != K1_MACRO_BLOCKS * D1_SUB - 1
        || proof.u_chunk.len() != K2_CHUNKS * N2_ROWS
        || proof.p_b_coeffs.len() != K2_CHUNKS * D2_SUB - 1
    {
        return Err(FoldError::MalformedProof);
    }

    let ccs = SpendCcs::build(circuit_params, pub_inputs, &proof.digests);
    let mut transcript = FoldTranscript::new(
        &circuit_params.seed_32b,
        &fold_params.seed_32b,
        pub_inputs,
        &proof.digests,
    );

    // 1. Absorb macro commitments
    transcript.absorb_fp64(&proof.u_macro);

    // 2. Verify Round 1 Row-Sumcheck
    let r1 = transcript.squeeze_ext2_vec(CCS_LOG_VARS);
    let eta = transcript.squeeze_ext2();
    let r_x = verify_row_sumcheck(&proof.r1_row_sc, proof.r1_row_evals, &r1, &mut transcript)?;

    // 3. Verify Round 1 Col-Sumcheck
    let eq_rx = eq_table(&r_x);
    let (q1, const_eval) = ccs.fold_eval_query(circuit_params, &eq_rx, eta);
    drop(eq_rx);
    let eta2 = eta * eta;
    let v1 = proof.r1_row_evals[0]
        + eta * proof.r1_row_evals[1]
        + eta2 * proof.r1_row_evals[2]
        - const_eval;
    let (r_col, col_final_claim) = verify_dot_sumcheck(
        &proof.r1_col_sc,
        proof.r1_col_w_eval,
        v1,
        CCS_LOG_VARS,
        &mut transcript,
    )?;
    let q1_rcol = eval_mle(&q1, &r_col);
    if col_final_claim != q1_rcol * proof.r1_col_w_eval {
        return Err(FoldError::SumcheckFailed(4));
    }

    // Reconstruct missing P_a[29][0] and verify sum_a eq(r_hi, a) * P_a[0] == w_rcol
    let (r_hi, r_lo) = r_col.split_at(5);
    let eq_hi = eq_table(r_hi);
    let eq_lo = eq_table(r_lo);

    transcript.absorb_ext2_slice(&proof.p_a_coeffs);
    let mut p_a_full = Vec::with_capacity(K1_MACRO_BLOCKS);
    let mut pos = 0usize;
    let mut partial_sum = Fp64Ext2::ZERO;
    for a in 0..K1_MACRO_BLOCKS {
        let mut poly = [Fp64Ext2::ZERO; D1_SUB];
        for k in 0..D1_SUB {
            if a == K1_MACRO_BLOCKS - 1 && k == 0 {
                continue;
            }
            poly[k] = proof.p_a_coeffs[pos];
            pos += 1;
        }
        if a < K1_MACRO_BLOCKS - 1 {
            partial_sum += eq_hi[a] * poly[0];
        }
        p_a_full.push(poly);
    }
    let last_denom = eq_hi[K1_MACRO_BLOCKS - 1];
    let last_inv = last_denom.inv().ok_or(FoldError::EvalClaimFailed)?;
    p_a_full[K1_MACRO_BLOCKS - 1][0] = (proof.r1_col_w_eval - partial_sum) * last_inv;

    // 4. Round 1 PiRLC
    let rhos1 = transcript.squeeze_rho::<D1_SUB>(K1_MACRO_BLOCKS, RHO1_BOUND);
    let u_macro_vecs: Vec<Vec<Fp64>> = proof
        .u_macro
        .chunks_exact(N1_ROWS)
        .map(|s| s.to_vec())
        .collect();
    let u_star = fold_commitments_subring::<D1_SUB>(&rhos1, &u_macro_vecs, RANK1_SUB);
    let p_star = fold_polys_subring::<D1_SUB>(&rhos1, &p_a_full);

    // 5. Absorb Round 2 chunk commitments
    transcript.absorb_fp64(&proof.u_chunk);

    // 6. Verify Round 2 Sumcheck
    let beta = transcript.squeeze_ext2_vec(N1_ROWS);
    let delta_vec = transcript.squeeze_ext2_vec(D1_SUB);
    let delta: [Fp64Ext2; D1_SUB] = delta_vec.try_into().unwrap();
    let q_a_macro = transpose_subring_matrix_weights::<D1_SUB, STEP1>(
        &fold_params.a_macro,
        RANK1_SUB,
        R1_RQ,
        &beta,
    );
    let q_p_macro = transpose_inner_prod_weights::<D1_SUB, STEP1>(&eq_lo, R1_RQ, &delta);
    let mut q_base = vec![Fp64Ext2::ZERO; MACRO_BLOCK_BITS];
    for i in 0..MACRO_BLOCK_BITS {
        q_base[i] = q_a_macro[i] + q_p_macro[i];
    }
    let mut q2 = vec![Fp64Ext2::ZERO; 1usize << R2_LOG_VARS];
    let mut pow_b = Fp64::ONE;
    let base1_fp = Fp64::from_i64(BASE1_DEC);
    for d in 0..DIGITS1_DEC {
        let off = d * MACRO_BLOCK_BITS;
        for i in 0..MACRO_BLOCK_BITS {
            q2[off + i] = q_base[i].mul_base(pow_b);
        }
        pow_b = pow_b.mul(base1_fp);
    }
    let mut v2 = Fp64Ext2::ZERO;
    for i in 0..N1_ROWS {
        v2 += beta[i].mul_base(u_star[i]);
    }
    for i in 0..D1_SUB {
        v2 += delta[i] * p_star[i];
    }

    let (r2_col, r2_final_claim) =
        verify_dot_sumcheck(&proof.r2_sc, proof.r2_w_eval, v2, R2_LOG_VARS, &mut transcript)?;
    let q2_rcol = eval_mle(&q2, &r2_col);
    if r2_final_claim != q2_rcol * proof.r2_w_eval {
        return Err(FoldError::SumcheckFailed(5));
    }

    // Reconstruct missing P'_b[11][0]
    let (r2_hi, r2_lo) = r2_col.split_at(4);
    let eq_r2_hi = eq_table(r2_hi);
    let eq_r2_lo = eq_table(r2_lo);

    transcript.absorb_ext2_slice(&proof.p_b_coeffs);
    let mut p_b_full = Vec::with_capacity(K2_CHUNKS);
    let mut pos2 = 0usize;
    let mut partial2 = Fp64Ext2::ZERO;
    for b in 0..K2_CHUNKS {
        let mut poly = [Fp64Ext2::ZERO; D2_SUB];
        for k in 0..D2_SUB {
            if b == K2_CHUNKS - 1 && k == 0 {
                continue;
            }
            poly[k] = proof.p_b_coeffs[pos2];
            pos2 += 1;
        }
        if b < K2_CHUNKS - 1 {
            partial2 += eq_r2_hi[b] * poly[0];
        }
        p_b_full.push(poly);
    }
    let last2_denom = eq_r2_hi[K2_CHUNKS - 1];
    let last2_inv = last2_denom.inv().ok_or(FoldError::EvalClaimFailed)?;
    p_b_full[K2_CHUNKS - 1][0] = (proof.r2_w_eval - partial2) * last2_inv;

    // 7. Round 2 PiRLC
    let rhos2 = transcript.squeeze_rho::<D2_SUB>(K2_CHUNKS, RHO2_BOUND);
    let u_chunk_vecs: Vec<Vec<Fp64>> = proof
        .u_chunk
        .chunks_exact(N2_ROWS)
        .map(|s| s.to_vec())
        .collect();
    let u_star2 = fold_commitments_subring::<D2_SUB>(&rhos2, &u_chunk_vecs, RANK2_SUB);
    let p_star2 = fold_polys_subring::<D2_SUB>(&rhos2, &p_b_full);

    // 8. Final linear claim on s_i
    let gamma_u = transcript.squeeze_ext2_vec(N2_ROWS);
    let gamma_p_vec = transcript.squeeze_ext2_vec(D2_SUB);
    let gamma_p: [Fp64Ext2; D2_SUB] = gamma_p_vec.try_into().unwrap();
    let q_a_chunk = transpose_subring_matrix_weights::<D2_SUB, STEP2>(
        &fold_params.a_chunk,
        RANK2_SUB,
        R2_RQ,
        &gamma_u,
    );
    let q_p_chunk = transpose_inner_prod_weights::<D2_SUB, STEP2>(&eq_r2_lo, R2_RQ, &gamma_p);
    let mut g_base = vec![Fp64Ext2::ZERO; R2_RQ * 64];
    for i in 0..(R2_RQ * 64) {
        g_base[i] = q_a_chunk[i] + q_p_chunk[i];
    }
    let mut g_final = vec![Fp64Ext2::ZERO; M_ACC_COEFFS];
    let base2_fp = Fp64::from_i64(BASE2_DEC);
    for i in 0..(R2_RQ * 64) {
        g_final[i] = g_base[i];
        g_final[R2_RQ * 64 + i] = g_base[i].mul_base(base2_fp);
    }
    let mut v_final = Fp64Ext2::ZERO;
    for i in 0..N2_ROWS {
        v_final += gamma_u[i].mul_base(u_star2[i]);
    }
    for i in 0..D2_SUB {
        v_final += gamma_p[i] * p_star2[i];
    }

    let fold_transcript_digest = transcript.digest();
    Ok(FoldVerifierOutput {
        g_final,
        v_final,
        fold_transcript_digest,
    })
}

/// Silence unused CCS_NUM_CONS warning when checking constants.
const _: usize = CCS_NUM_CONS + CCS_NUM_VARS;

#[cfg(test)]
mod tests {
    use super::*;
    use pq_spend_circuit::{MerklePath, NoteWitness, SpendWitness, build_ccs_witness};
    use pq_wire::DUMMY_NOOP_PUB;

    fn sample_spend_witness(params: &CircuitParams) -> SpendWitness {
        let nk = [[0x11u8; 32], [0x12u8; 32]];
        let in0 = NoteWitness {
            value: 700,
            asset_id: 1,
            owner_pk: [0x22u8; 32],
            rho: [0x33u8; 32],
            r_cm: [0x44u8; 32],
        };
        let in1 = NoteWitness {
            value: 350,
            asset_id: 1,
            owner_pk: [0x55u8; 32],
            rho: [0x66u8; 32],
            r_cm: [0x77u8; 32],
        };
        let cm0 = params.ajtai_note_commit(&in0);
        let cm1 = params.ajtai_note_commit(&in1);
        let sibs0: Vec<[Fp64; 14]> = (0..32)
            .map(|lvl| [Fp64::from_u64((lvl + 10) as u64); 14])
            .collect();
        let sibs1: Vec<[Fp64; 14]> = (0..32)
            .map(|lvl| [Fp64::from_u64((lvl + 50) as u64); 14])
            .collect();
        let mut p1_sibs: Vec<[Fp64; 14]> = sibs1[0..31].to_vec();
        let mut cur0 = cm0;
        let mut cur1 = cm1;
        for lvl in 0..31 {
            cur0 = params.ajtai_merkle_compress(&cur0, &sibs0[lvl]);
            cur1 = params.ajtai_merkle_compress(&sibs1[lvl], &cur1);
        }
        p1_sibs.push(cur0);
        let mut p0_sibs = sibs0;
        p0_sibs[31] = cur1;

        SpendWitness {
            in_notes: [in0, in1],
            out_notes: [
                NoteWitness {
                    value: 600,
                    asset_id: 1,
                    owner_pk: [0x88u8; 32],
                    rho: [0x99u8; 32],
                    r_cm: [0xAAu8; 32],
                },
                NoteWitness {
                    value: 440,
                    asset_id: 1,
                    owner_pk: [0xBBu8; 32],
                    rho: [0xCCu8; 32],
                    r_cm: [0xDDu8; 32],
                },
            ],
            nk,
            merkle_paths: [
                MerklePath {
                    siblings: p0_sibs.try_into().unwrap(),
                    dir_bits: [0u8; 32],
                },
                MerklePath {
                    siblings: p1_sibs.try_into().unwrap(),
                    dir_bits: [1u8; 32],
                },
            ],
            fee: 10,
        }
    }

    #[test]
    fn fold_roundtrip_valid_and_dummy_and_rejects_tamper() {
        let circuit_params = CircuitParams::from_seed([0xA5u8; 32]);
        let fold_params = FoldParams::from_seed([0x5Au8; 32]);

        // 1. Valid spend witness
        let spend = sample_spend_witness(&circuit_params);
        let (pub_inputs, _) = spend.compute_public_inputs(&circuit_params).unwrap();
        let (w, digests) =
            build_ccs_witness(&spend, &circuit_params, &pub_inputs, &[0x12u8; 32]).unwrap();

        let out = prove_fold(&circuit_params, &fold_params, &pub_inputs, &digests, &w).unwrap();
        let bytes = out.proof.to_bytes();
        assert_eq!(bytes.len(), FoldProof::EXPECTED_BYTES);

        let decoded = FoldProof::from_bytes(&bytes).unwrap();
        let v_out =
            verify_fold_skeleton(&circuit_params, &fold_params, &pub_inputs, &decoded).unwrap();
        assert_eq!(v_out.fold_transcript_digest, out.fold_transcript_digest);
        assert_eq!(v_out.v_final, out.v_final);
        assert_eq!(v_out.g_final, out.g_final);

        // Verify <g_final, s_i> == v_final directly
        let mut lhs = Fp64Ext2::ZERO;
        for (&g, &sv) in v_out.g_final.iter().zip(out.s_i_ints.iter()) {
            lhs += g.mul_base(Fp64::from_i64(sv));
        }
        assert_eq!(lhs, v_out.v_final, "folded linear claim must match s_i");

        // 2. DUMMY_NOOP_PUB witness
        let dummy = SpendWitness::dummy_noop();
        let (dummy_w, dummy_digests) =
            build_ccs_witness(&dummy, &circuit_params, &DUMMY_NOOP_PUB, &[0x34u8; 32]).unwrap();
        let dummy_out = prove_fold(
            &circuit_params,
            &fold_params,
            &DUMMY_NOOP_PUB,
            &dummy_digests,
            &dummy_w,
        )
        .unwrap();
        let dummy_v = verify_fold_skeleton(
            &circuit_params,
            &fold_params,
            &DUMMY_NOOP_PUB,
            &dummy_out.proof,
        )
        .unwrap();
        assert_eq!(dummy_v.v_final, dummy_out.v_final);

        // 3. Adversarial tamper must fail
        let mut bad_bytes = bytes.clone();
        bad_bytes[SpendPublicDigests::BYTES + 100] ^= 0x01;
        let bad_proof = FoldProof::from_bytes(&bad_bytes).unwrap();
        assert!(
            verify_fold_skeleton(&circuit_params, &fold_params, &pub_inputs, &bad_proof).is_err()
        );
    }
}
