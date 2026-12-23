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

pub mod v2;
pub mod v3;

use alloc::vec;
use alloc::vec::Vec;
use pq_ring::{Fp64, Fp64Ext2, Rq};
use pq_spend_circuit::{
    ACTIVE_MACRO_BLOCKS, CCS_LOG_VARS, CCS_NUM_CONS, CCS_NUM_VARS, CircuitError, CircuitParams,
    HASH_BITS, HASH_FP_ELEMS, MACRO_BLOCK_BITS, MERKLE_DEPTH, MERKLE_INPUT_BITS, NK_BITS,
    NOTE_RHO_BITS, NOTE_TOTAL_BITS, PRF_INPUT_BITS, SpendCcs, SpendPublicDigests, layout,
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

/// Fold `K` commitments laid out flat (`K * rank * D` `Fp64` coeffs) by `rho in S_D` into `out`.
fn fold_commitments_subring_flat<const D: usize>(
    rhos: &[[i64; D]],
    u_flat: &[Fp64],
    rank: usize,
    out: &mut [Fp64],
) {
    let stride = rank * D;
    debug_assert_eq!(u_flat.len(), rhos.len() * stride);
    debug_assert_eq!(out.len(), stride);
    out.fill(Fp64::ZERO);
    for (idx, rho_i64) in rhos.iter().enumerate() {
        let u = &u_flat[idx * stride..(idx + 1) * stride];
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

/// Transpose helper writing into `q` (zeroed first) with deferred `(pos, neg)` reduction:
/// `<q, W> == sum_{r, d} weights[r * D + d] * (A * W)[r * D + d]`.
fn transpose_subring_matrix_weights_into<const D: usize, const STEP: usize>(
    a: &[Fp64],
    rank: usize,
    r_rq: usize,
    weights: &[Fp64Ext2],
    q: &mut [Fp64Ext2],
) {
    let cols_sub = r_rq * STEP;
    debug_assert_eq!(weights.len(), rank * D);
    debug_assert_eq!(q.len(), r_rq * 64);
    let off = pq_ring::OFFSET as u128;

    for col in 0..r_rq {
        let base = col * 64;
        for u in 0..STEP {
            let k = col * STEP + u;
            for t in 0..D {
                let mut p0_lo = 0u128;
                let mut p0_hi = 0u128;
                let mut n0_lo = 0u128;
                let mut n0_hi = 0u128;
                let mut p1_lo = 0u128;
                let mut p1_hi = 0u128;
                let mut n1_lo = 0u128;
                let mut n1_hi = 0u128;
                for r in 0..rank {
                    let w_r = &weights[r * D..(r + 1) * D];
                    let a_blk = &a[(r * cols_sub + k) * D..(r * cols_sub + k + 1) * D];
                    for i in 0..t {
                        let av = a_blk[D + i - t].to_u64() as u128;
                        let m0 = (w_r[i].c0.to_u64() as u128) * av;
                        n0_lo += m0 as u64 as u128;
                        n0_hi += m0 >> 64;
                        let m1 = (w_r[i].c1.to_u64() as u128) * av;
                        n1_lo += m1 as u64 as u128;
                        n1_hi += m1 >> 64;
                    }
                    for i in t..D {
                        let av = a_blk[i - t].to_u64() as u128;
                        let m0 = (w_r[i].c0.to_u64() as u128) * av;
                        p0_lo += m0 as u64 as u128;
                        p0_hi += m0 >> 64;
                        let m1 = (w_r[i].c1.to_u64() as u128) * av;
                        p1_lo += m1 as u64 as u128;
                        p1_hi += m1 >> 64;
                    }
                }
                let c0 = Fp64::from_u128(p0_lo + p0_hi * off)
                    .sub(Fp64::from_u128(n0_lo + n0_hi * off));
                let c1 = Fp64::from_u128(p1_lo + p1_hi * off)
                    .sub(Fp64::from_u128(n1_lo + n1_hi * off));
                q[base + u + STEP * t] = Fp64Ext2::new(c0, c1);
            }
        }
    }
}

/// Transpose helper: build vector `q` (`r_rq * 64` `Fp64Ext2`) such that for ALL `W`,
/// `<q, W> == sum_{r, d} weights[r * D + d] * (A * W)[r * D + d]`.
fn transpose_subring_matrix_weights<const D: usize, const STEP: usize>(
    a: &[Fp64],
    rank: usize,
    r_rq: usize,
    weights: &[Fp64Ext2],
) -> Vec<Fp64Ext2> {
    let mut q = vec![Fp64Ext2::ZERO; r_rq * 64];
    transpose_subring_matrix_weights_into::<D, STEP>(a, rank, r_rq, weights, &mut q);
    q
}

/// Transpose helper adding directly into `q` with deferred `Ext2DotAcc` reduction:
/// `q += transpose_inner_prod_weights(g, r_rq, delta)`.
fn transpose_inner_prod_weights_add<const D: usize, const STEP: usize>(
    g: &[Fp64Ext2],
    r_rq: usize,
    delta: &[Fp64Ext2; D],
    q: &mut [Fp64Ext2],
) {
    debug_assert_eq!(g.len(), r_rq * 64);
    debug_assert_eq!(q.len(), r_rq * 64);
    for col in 0..r_rq {
        let base = col * 64;
        for u in 0..STEP {
            let mut g_blk = [Fp64Ext2::ZERO; D];
            for t_g in 0..D {
                g_blk[t_g] = g[base + u + STEP * t_g];
            }
            for t_w in 0..D {
                let mut pos = Ext2DotAcc::new();
                let mut neg = Ext2DotAcc::new();
                for t_g in 0..=t_w {
                    pos.add_mul(delta[t_w - t_g], g_blk[t_g]);
                }
                for t_g in (t_w + 1)..D {
                    neg.add_mul(delta[D + t_w - t_g], g_blk[t_g]);
                }
                q[base + u + STEP * t_w] += pos.finish() - neg.finish();
            }
        }
    }
}

/// Transpose helper for inner product polynomial `P(Z) = tilde_g(Z) * W(Z)`:
/// build `q` (`r_rq * 64` `Fp64Ext2`) such that `<q, W> == sum_k delta[k] * P[k]`.
fn transpose_inner_prod_weights<const D: usize, const STEP: usize>(
    g: &[Fp64Ext2],
    r_rq: usize,
    delta: &[Fp64Ext2; D],
) -> Vec<Fp64Ext2> {
    let mut q = vec![Fp64Ext2::ZERO; r_rq * 64];
    transpose_inner_prod_weights_add::<D, STEP>(g, r_rq, delta, &mut q);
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

/// In-place multilinear equality evaluation table `eq(r, .)` into `out` (`out.len() == 2^{r.len()}`).
/// Convention: `r[0]` is MSB (`x_0`), `r[k-1]` is LSB (`x_{k-1}`).
/// Uses `v * (1 - r) = v - v * r` to halve the number of `Fp64Ext2` multiplications.
pub fn eq_table_into(r: &[Fp64Ext2], out: &mut [Fp64Ext2]) {
    debug_assert_eq!(out.len(), 1usize << r.len());
    out[0] = Fp64Ext2::ONE;
    let mut cur_len = 1usize;
    for &ri in r.iter().rev() {
        for i in 0..cur_len {
            let v = out[i];
            let vr = v * ri;
            out[cur_len + i] = vr;
            out[i] = v - vr;
        }
        cur_len <<= 1;
    }
}

/// Build multilinear equality evaluation table `eq(r, .)` of size `2^{r.len()}`.
/// Convention: `r[0]` is MSB (`x_0`), `r[k-1]` is LSB (`x_{k-1}`).
pub fn eq_table(r: &[Fp64Ext2]) -> Vec<Fp64Ext2> {
    let mut out = vec![Fp64Ext2::ZERO; 1usize << r.len()];
    eq_table_into(r, &mut out);
    out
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

pub const SPEND_CCS_NUM_EXPLICIT: usize = 1297;
const REG1_FULL_BLOCKS: usize = layout::NUM_BINARY_VARS / MACRO_BLOCK_BITS; // 29
const REG1_REM_BITS: usize = layout::NUM_BINARY_VARS % MACRO_BLOCK_BITS; // 4013
const REG1_TAIL_BITS: usize = MACRO_BLOCK_BITS - REG1_REM_BITS; // 83

/// Deferred-reduction accumulator for sums of `Fp64Ext2 * Fp64Ext2` in `F_p[V]/(V^2 - 2)`.
/// Safe without overflow for up to `~2048` accumulated products.
#[derive(Clone, Copy)]
struct Ext2DotAcc {
    c0_lo: u128,
    c0_hi: u128,
    c1_lo: u128,
    c1_hi: u128,
}

impl Ext2DotAcc {
    #[inline(always)]
    const fn new() -> Self {
        Self {
            c0_lo: 0,
            c0_hi: 0,
            c1_lo: 0,
            c1_hi: 0,
        }
    }

    #[inline(always)]
    fn add_mul(&mut self, a: Fp64Ext2, b: Fp64Ext2) {
        let a0 = a.c0.to_u64() as u128;
        let a1 = a.c1.to_u64() as u128;
        let b0 = b.c0.to_u64() as u128;
        let b1 = b.c1.to_u64() as u128;

        let p00 = a0 * b0;
        let p11 = a1 * b1;
        self.c0_lo += (p00 as u64 as u128) + ((p11 as u64 as u128) << 1);
        self.c0_hi += (p00 >> 64) + ((p11 >> 64) << 1);

        let p01 = a0 * b1;
        let p10 = a1 * b0;
        self.c1_lo += (p01 as u64 as u128) + (p10 as u64 as u128);
        self.c1_hi += (p01 >> 64) + (p10 >> 64);
    }

    #[inline(always)]
    fn finish(self) -> Fp64Ext2 {
        let off = pq_ring::OFFSET as u128;
        Fp64Ext2::new(
            Fp64::from_u128(self.c0_lo + self.c0_hi * off),
            Fp64::from_u128(self.c1_lo + self.c1_hi * off),
        )
    }
}

/// Computes `(sum_r e[r] * a_l[r], sum_r e[r] * a_r[r])` for fixed `HASH_FP_ELEMS = 14`
/// in a single unrolled pass over `e_c0, e_c1`.
#[inline(always)]
fn dot14_pair(
    e_c0: &[u64; HASH_FP_ELEMS],
    e_c1: &[u64; HASH_FP_ELEMS],
    al: &[u64; HASH_FP_ELEMS],
    ar: &[u64; HASH_FP_ELEMS],
) -> (Fp64Ext2, Fp64Ext2) {
    let mut l0_lo = 0u128;
    let mut l0_hi = 0u128;
    let mut l1_lo = 0u128;
    let mut l1_hi = 0u128;
    let mut r0_lo = 0u128;
    let mut r0_hi = 0u128;
    let mut r1_lo = 0u128;
    let mut r1_hi = 0u128;
    for i in 0..HASH_FP_ELEMS {
        let ec0 = e_c0[i] as u128;
        let ec1 = e_c1[i] as u128;
        let lv = al[i] as u128;
        let rv = ar[i] as u128;
        let pl0 = ec0 * lv;
        l0_lo += pl0 as u64 as u128;
        l0_hi += pl0 >> 64;
        let pl1 = ec1 * lv;
        l1_lo += pl1 as u64 as u128;
        l1_hi += pl1 >> 64;
        let pr0 = ec0 * rv;
        r0_lo += pr0 as u64 as u128;
        r0_hi += pr0 >> 64;
        let pr1 = ec1 * rv;
        r1_lo += pr1 as u64 as u128;
        r1_hi += pr1 >> 64;
    }
    let off = pq_ring::OFFSET as u128;
    (
        Fp64Ext2::new(
            Fp64::from_u128(l0_lo + l0_hi * off),
            Fp64::from_u128(l1_lo + l1_hi * off),
        ),
        Fp64Ext2::new(
            Fp64::from_u128(r0_lo + r0_hi * off),
            Fp64::from_u128(r1_lo + r1_hi * off),
        ),
    )
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dot_512_presplit_avx2(
    a_lo: &[u64; HASH_BITS],
    a_hi: &[u64; HASH_BITS],
    x0_lo: &[u64; HASH_BITS],
    x0_hi: &[u64; HASH_BITS],
    x1_lo: &[u64; HASH_BITS],
    x1_hi: &[u64; HASH_BITS],
) -> (Fp64, Fp64) {
    use core::arch::x86_64::*;
    unsafe {
        let m32 = _mm256_set1_epi64x(0xFFFF_FFFFi64);
        let mut s0_0 = _mm256_setzero_si256();
        let mut s1_0 = _mm256_setzero_si256();
        let mut s2_0 = _mm256_setzero_si256();
        let mut s3_0 = _mm256_setzero_si256();

        let mut s0_1 = _mm256_setzero_si256();
        let mut s1_1 = _mm256_setzero_si256();
        let mut s2_1 = _mm256_setzero_si256();
        let mut s3_1 = _mm256_setzero_si256();

        let mut k = 0usize;
        while k < HASH_BITS {
            let alo = _mm256_loadu_si256(a_lo.as_ptr().add(k) as *const __m256i);
            let ahi = _mm256_loadu_si256(a_hi.as_ptr().add(k) as *const __m256i);

            let xlo = _mm256_loadu_si256(x0_lo.as_ptr().add(k) as *const __m256i);
            let xhi = _mm256_loadu_si256(x0_hi.as_ptr().add(k) as *const __m256i);
            let p0 = _mm256_mul_epu32(alo, xlo);
            let p1 = _mm256_mul_epu32(alo, xhi);
            let p2 = _mm256_mul_epu32(ahi, xlo);
            let p3 = _mm256_mul_epu32(ahi, xhi);
            s0_0 = _mm256_add_epi64(s0_0, _mm256_and_si256(p0, m32));
            let t1_0 = _mm256_add_epi64(_mm256_and_si256(p1, m32), _mm256_and_si256(p2, m32));
            let t2_0 = _mm256_add_epi64(_mm256_srli_epi64(p1, 32), _mm256_srli_epi64(p2, 32));
            s1_0 = _mm256_add_epi64(s1_0, _mm256_add_epi64(_mm256_srli_epi64(p0, 32), t1_0));
            s2_0 = _mm256_add_epi64(s2_0, _mm256_add_epi64(_mm256_and_si256(p3, m32), t2_0));
            s3_0 = _mm256_add_epi64(s3_0, _mm256_srli_epi64(p3, 32));

            let ylo = _mm256_loadu_si256(x1_lo.as_ptr().add(k) as *const __m256i);
            let yhi = _mm256_loadu_si256(x1_hi.as_ptr().add(k) as *const __m256i);
            let q0 = _mm256_mul_epu32(alo, ylo);
            let q1 = _mm256_mul_epu32(alo, yhi);
            let q2 = _mm256_mul_epu32(ahi, ylo);
            let q3 = _mm256_mul_epu32(ahi, yhi);
            s0_1 = _mm256_add_epi64(s0_1, _mm256_and_si256(q0, m32));
            let t1_1 = _mm256_add_epi64(_mm256_and_si256(q1, m32), _mm256_and_si256(q2, m32));
            let t2_1 = _mm256_add_epi64(_mm256_srli_epi64(q1, 32), _mm256_srli_epi64(q2, 32));
            s1_1 = _mm256_add_epi64(s1_1, _mm256_add_epi64(_mm256_srli_epi64(q0, 32), t1_1));
            s2_1 = _mm256_add_epi64(s2_1, _mm256_add_epi64(_mm256_and_si256(q3, m32), t2_1));
            s3_1 = _mm256_add_epi64(s3_1, _mm256_srli_epi64(q3, 32));

            k += 4;
        }

        #[inline(always)]
        unsafe fn hsum_reduce(s0: __m256i, s1: __m256i, s2: __m256i, s3: __m256i) -> Fp64 {
            let mut t0 = [0u64; 4];
            let mut t1 = [0u64; 4];
            let mut t2 = [0u64; 4];
            let mut t3 = [0u64; 4];
            unsafe {
                _mm256_storeu_si256(t0.as_mut_ptr() as *mut __m256i, s0);
                _mm256_storeu_si256(t1.as_mut_ptr() as *mut __m256i, s1);
                _mm256_storeu_si256(t2.as_mut_ptr() as *mut __m256i, s2);
                _mm256_storeu_si256(t3.as_mut_ptr() as *mut __m256i, s3);
            }
            let h0 = (t0[0] + t0[1] + t0[2] + t0[3]) as u128;
            let h1 = (t1[0] + t1[1] + t1[2] + t1[3]) as u128;
            let h2 = (t2[0] + t2[1] + t2[2] + t2[3]) as u128;
            let h3 = (t3[0] + t3[1] + t3[2] + t3[3]) as u128;
            let off = pq_ring::OFFSET as u128;
            Fp64::from_u128(h0 + (h1 << 32) + off * h2 + off * (h3 << 32))
        }

        (hsum_reduce(s0_0, s1_0, s2_0, s3_0), hsum_reduce(s0_1, s1_1, s2_1, s3_1))
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn eval_merkle_paths_avx2(
    eq_rx_reg2: &[Fp64Ext2; SPEND_CCS_NUM_EXPLICIT],
    eq_rcol: &[Fp64Ext2],
    merkle_avx: &MerkleAvxSplit,
) -> (Fp64Ext2, Fp64Ext2, Fp64Ext2, Fp64Ext2) {
    let mut merkle_dir_acc = Fp64Ext2::ZERO;
    let mut merkle_b_total = Fp64Ext2::ZERO;
    let mut merkle_c_total = Fp64Ext2::ZERO;
    let mut next_acc = Fp64Ext2::ZERO;

    const BLK: usize = 8;
    let mut bx0_lo = [[0u64; HASH_BITS]; BLK];
    let mut bx0_hi = [[0u64; HASH_BITS]; BLK];
    let mut bx1_lo = [[0u64; HASH_BITS]; BLK];
    let mut bx1_hi = [[0u64; HASH_BITS]; BLK];

    for path in 0..2 {
        for blk_base in (0..MERKLE_DEPTH).step_by(BLK) {
            for b in 0..BLK {
                let level = blk_base + b;
                let next_off = layout::merkle_next_cur_offset(path, level);
                let dir_off = layout::merkle_dir_offset(path, level);
                let row_off = 84 + (path * MERKLE_DEPTH + level) * HASH_FP_ELEMS;
                let e_slice = &eq_rx_reg2[row_off..row_off + HASH_FP_ELEMS];

                let mut e_sum = Fp64Ext2::ZERO;
                for (r, &e) in e_slice.iter().enumerate() {
                    e_sum += e;
                    next_acc +=
                        e * dot_ext2_pow2_64(&eq_rcol[next_off + r * 64..next_off + (r + 1) * 64]);
                }
                merkle_dir_acc += e_sum * eq_rcol[dir_off];

                let cur_off = layout::merkle_cur_offset(path, level);
                let sib_off = layout::merkle_sib_offset(path, level);
                let cur_slice = &eq_rcol[cur_off..cur_off + HASH_BITS];
                let sib_slice = &eq_rcol[sib_off..sib_off + HASH_BITS];
                for k in 0..HASH_BITS {
                    let dk = sib_slice[k] - cur_slice[k];
                    let dv0 = dk.c0.to_u64();
                    let dv1 = dk.c1.to_u64();
                    bx0_lo[b][k] = dv0 & 0xFFFF_FFFF;
                    bx0_hi[b][k] = dv0 >> 32;
                    bx1_lo[b][k] = dv1 & 0xFFFF_FFFF;
                    bx1_hi[b][k] = dv1 >> 32;
                }
            }
            unsafe {
                for r in 0..HASH_FP_ELEMS {
                    let dlo = &merkle_avx.diff_lo[r];
                    let dhi = &merkle_avx.diff_hi[r];
                    for b in 0..BLK {
                        let level = blk_base + b;
                        let er = eq_rx_reg2[84 + (path * MERKLE_DEPTH + level) * HASH_FP_ELEMS + r];
                        let (b0, b1) = dot_512_presplit_avx2(
                            dlo,
                            dhi,
                            &bx0_lo[b],
                            &bx0_hi[b],
                            &bx1_lo[b],
                            &bx1_hi[b],
                        );
                        merkle_b_total += er * Fp64Ext2::new(b0, b1);
                    }
                }
            }

            for b in 0..BLK {
                let level = blk_base + b;
                let cur_off = layout::merkle_cur_offset(path, level);
                let cur_slice = &eq_rcol[cur_off..cur_off + HASH_BITS];
                for k in 0..HASH_BITS {
                    let ck = cur_slice[k];
                    let cv0 = ck.c0.to_u64();
                    let cv1 = ck.c1.to_u64();
                    bx0_lo[b][k] = cv0 & 0xFFFF_FFFF;
                    bx0_hi[b][k] = cv0 >> 32;
                    bx1_lo[b][k] = cv1 & 0xFFFF_FFFF;
                    bx1_hi[b][k] = cv1 >> 32;
                }
            }
            unsafe {
                for r in 0..HASH_FP_ELEMS {
                    let llo = &merkle_avx.l_lo[r];
                    let lhi = &merkle_avx.l_hi[r];
                    for b in 0..BLK {
                        let level = blk_base + b;
                        let er = eq_rx_reg2[84 + (path * MERKLE_DEPTH + level) * HASH_FP_ELEMS + r];
                        let (cl0, cl1) = dot_512_presplit_avx2(
                            llo,
                            lhi,
                            &bx0_lo[b],
                            &bx0_hi[b],
                            &bx1_lo[b],
                            &bx1_hi[b],
                        );
                        merkle_c_total += er * Fp64Ext2::new(cl0, cl1);
                    }
                }
            }

            for b in 0..BLK {
                let level = blk_base + b;
                let sib_off = layout::merkle_sib_offset(path, level);
                let sib_slice = &eq_rcol[sib_off..sib_off + HASH_BITS];
                for k in 0..HASH_BITS {
                    let sk = sib_slice[k];
                    let sv0 = sk.c0.to_u64();
                    let sv1 = sk.c1.to_u64();
                    bx0_lo[b][k] = sv0 & 0xFFFF_FFFF;
                    bx0_hi[b][k] = sv0 >> 32;
                    bx1_lo[b][k] = sv1 & 0xFFFF_FFFF;
                    bx1_hi[b][k] = sv1 >> 32;
                }
            }
            unsafe {
                for r in 0..HASH_FP_ELEMS {
                    let rlo = &merkle_avx.r_lo[r];
                    let rhi = &merkle_avx.r_hi[r];
                    for b in 0..BLK {
                        let level = blk_base + b;
                        let er = eq_rx_reg2[84 + (path * MERKLE_DEPTH + level) * HASH_FP_ELEMS + r];
                        let (sr0, sr1) = dot_512_presplit_avx2(
                            rlo,
                            rhi,
                            &bx0_lo[b],
                            &bx0_hi[b],
                            &bx1_lo[b],
                            &bx1_hi[b],
                        );
                        merkle_c_total += er * Fp64Ext2::new(sr0, sr1);
                    }
                }
            }
        }
    }
    (merkle_dir_acc, merkle_b_total, merkle_c_total, next_acc)
}

/// Exact `sum_i vals[i].mul_base(coeffs[i])` with deferred `(lo, hi)` reduction (`len <= 2048`).
#[inline]
fn dot_ext2_fp64_slice(vals: &[Fp64Ext2], coeffs: &[Fp64]) -> Fp64Ext2 {
    debug_assert_eq!(vals.len(), coeffs.len());
    let mut c0_lo = 0u128;
    let mut c0_hi = 0u128;
    let mut c1_lo = 0u128;
    let mut c1_hi = 0u128;
    for (v, c) in vals.iter().zip(coeffs.iter()) {
        let cu = c.to_u64() as u128;
        let p0 = (v.c0.to_u64() as u128) * cu;
        c0_lo += p0 as u64 as u128;
        c0_hi += p0 >> 64;
        let p1 = (v.c1.to_u64() as u128) * cu;
        c1_lo += p1 as u64 as u128;
        c1_hi += p1 >> 64;
    }
    let off = pq_ring::OFFSET as u128;
    Fp64Ext2::new(
        Fp64::from_u128(c0_lo + c0_hi * off),
        Fp64::from_u128(c1_lo + c1_hi * off),
    )
}

/// Exact `sum_{b=0..64} vals[b].mul_base(2^b)` with deferred `(lo, hi)` reduction.
#[inline]
fn dot_ext2_pow2_64(vals: &[Fp64Ext2]) -> Fp64Ext2 {
    debug_assert_eq!(vals.len(), 64);
    let mut c0_lo = 0u128;
    let mut c0_hi = 0u128;
    let mut c1_lo = 0u128;
    let mut c1_hi = 0u128;
    for (b, v) in vals.iter().enumerate() {
        let p0 = (v.c0.to_u64() as u128) << b;
        c0_lo += p0 as u64 as u128;
        c0_hi += p0 >> 64;
        let p1 = (v.c1.to_u64() as u128) << b;
        c1_lo += p1 as u64 as u128;
        c1_hi += p1 >> 64;
    }
    let off = pq_ring::OFFSET as u128;
    Fp64Ext2::new(
        Fp64::from_u128(c0_lo + c0_hi * off),
        Fp64::from_u128(c1_lo + c1_hi * off),
    )
}

/// Exact `vals[0] + 2*vals[1] + 4*vals[2] + 8*vals[3]`.
#[inline]
fn dot_ext2_pow2_4(vals: &[Fp64Ext2]) -> Fp64Ext2 {
    let t = vals[3] + vals[3] + vals[2];
    let t = t + t + vals[1];
    t + t + vals[0]
}

/// Populates the 1,297 Region-2 entries of `eq(r_x, .)` from factored `eq_x_hi` (32) and `eq_x_lo` (4096).
fn fill_eq_rx_reg2(
    eq_x_hi: &[Fp64Ext2; 32],
    eq_x_lo: &[Fp64Ext2],
    out: &mut [Fp64Ext2; SPEND_CCS_NUM_EXPLICIT],
) {
    let hi29 = eq_x_hi[REG1_FULL_BLOCKS];
    for idx in 0..REG1_TAIL_BITS {
        out[idx] = hi29 * eq_x_lo[REG1_REM_BITS + idx];
    }
    let hi30 = eq_x_hi[REG1_FULL_BLOCKS + 1];
    for idx in REG1_TAIL_BITS..SPEND_CCS_NUM_EXPLICIT {
        out[idx] = hi30 * eq_x_lo[idx - REG1_TAIL_BITS];
    }
}

/// Direct O(1) factored evaluation of `const_eval` without materializing 131,072-elem `eq_rx`!
fn eval_spend_ccs_const_factored(
    pub_inputs: &PublicInputs,
    digests: &SpendPublicDigests,
    eq_x_hi: &[Fp64Ext2; 32],
    eq_x_lo: &[Fp64Ext2],
    eq_rx_reg2: &[Fp64Ext2; SPEND_CCS_NUM_EXPLICIT],
    eta: Fp64Ext2,
    eta2: Fp64Ext2,
) -> Fp64Ext2 {
    // sum_{i=0..122,797} eq(r_x, i) = sum_{a=0..29} eq_x_hi[a] + eq_x_hi[29] * (1 - sum_{b=4013..4096} eq_x_lo[b])
    let mut bin_sum = Fp64Ext2::ZERO;
    for &h in &eq_x_hi[..REG1_FULL_BLOCKS] {
        bin_sum += h;
    }
    let mut tail_sum = Fp64Ext2::ZERO;
    for &l in &eq_x_lo[REG1_REM_BITS..MACRO_BLOCK_BITS] {
        tail_sum += l;
    }
    bin_sum += eq_x_hi[REG1_FULL_BLOCKS] * (Fp64Ext2::ONE - tail_sum);
    let mut const_eval = -(bin_sum * eta);

    let mut c_eta2 = Fp64Ext2::ZERO;
    for r in 0..HASH_FP_ELEMS {
        c_eta2 -= eq_rx_reg2[28 + r].mul_base(digests.out_cm0_ajtai[r]);
    }
    for r in 0..HASH_FP_ELEMS {
        c_eta2 -= eq_rx_reg2[42 + r].mul_base(digests.out_cm1_ajtai[r]);
    }
    for r in 0..HASH_FP_ELEMS {
        c_eta2 -= eq_rx_reg2[56 + r].mul_base(digests.nf0_ajtai[r]);
    }
    for r in 0..HASH_FP_ELEMS {
        c_eta2 -= eq_rx_reg2[70 + r].mul_base(digests.nf1_ajtai[r]);
    }
    for r in 0..HASH_FP_ELEMS {
        c_eta2 -= eq_rx_reg2[980 + r].mul_base(digests.merkle_root_ajtai[r]);
    }
    for b in 0..64 {
        if ((pub_inputs.fee >> b) & 1) != 0 {
            c_eta2 -= eq_rx_reg2[994 + b];
        }
    }

    const_eval += c_eta2 * eta2;
    const_eval
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_spend_ccs_reg2_q1_inner(
    params: &CircuitParams,
    eq_rx_reg2: &[Fp64Ext2; SPEND_CCS_NUM_EXPLICIT],
    eq_rcol: &[Fp64Ext2],
    eta: Fp64Ext2,
    eta2: Fp64Ext2,
    a_merkle_l_t: &[[u64; HASH_FP_ELEMS]],
    a_merkle_r_t: &[[u64; HASH_FP_ELEMS]],
    merkle_avx: &MerkleAvxSplit,
) -> Fp64Ext2 {
    let mut q1_rcol = Fp64Ext2::ZERO;
    let mut q1_eta2 = Fp64Ext2::ZERO;
    let mut row_idx = 0usize;

    // 1. Input note commitments (28 rows)
    for (note_off, cm_off) in [
        (layout::OFF_IN_NOTE0, layout::OFF_IN_CM0),
        (layout::OFF_IN_NOTE1, layout::OFF_IN_CM1),
    ] {
        let note_slice = &eq_rcol[note_off..note_off + NOTE_TOTAL_BITS];
        for r in 0..HASH_FP_ELEMS {
            let a_row = &params.a_note[r * NOTE_TOTAL_BITS..(r + 1) * NOTE_TOTAL_BITS];
            let dot = dot_ext2_fp64_slice(note_slice, a_row)
                - dot_ext2_pow2_64(&eq_rcol[cm_off + r * 64..cm_off + (r + 1) * 64]);
            q1_eta2 += eq_rx_reg2[row_idx] * dot;
            row_idx += 1;
        }
    }

    // 2. Output note commitments (28 rows)
    for note_off in [layout::OFF_OUT_NOTE0, layout::OFF_OUT_NOTE1] {
        let note_slice = &eq_rcol[note_off..note_off + NOTE_TOTAL_BITS];
        for r in 0..HASH_FP_ELEMS {
            let a_row = &params.a_note[r * NOTE_TOTAL_BITS..(r + 1) * NOTE_TOTAL_BITS];
            let dot = dot_ext2_fp64_slice(note_slice, a_row);
            q1_eta2 += eq_rx_reg2[row_idx] * dot;
            row_idx += 1;
        }
    }

    // 3. Lattice-PRF nullifiers (28 rows)
    for (nk_off, rho_off) in [
        (layout::OFF_NK0, layout::OFF_IN_NOTE0 + 384),
        (layout::OFF_NK1, layout::OFF_IN_NOTE1 + 384),
    ] {
        let nk_slice = &eq_rcol[nk_off..nk_off + NK_BITS];
        let rho_slice = &eq_rcol[rho_off..rho_off + NOTE_RHO_BITS];
        for r in 0..HASH_FP_ELEMS {
            let a_row = &params.a_prf[r * PRF_INPUT_BITS..(r + 1) * PRF_INPUT_BITS];
            let dot = dot_ext2_fp64_slice(nk_slice, &a_row[..NK_BITS])
                + dot_ext2_fp64_slice(rho_slice, &a_row[NK_BITS..PRF_INPUT_BITS]);
            q1_eta2 += eq_rx_reg2[row_idx] * dot;
            row_idx += 1;
        }
    }

    // 4. Two depth-32 Ajtai Merkle paths (2 * 32 * 14 = 896 rows)
    debug_assert_eq!(row_idx, 84);
    let mut merkle_dir_acc = Fp64Ext2::ZERO;
    let mut merkle_b_total = Fp64Ext2::ZERO;
    let mut merkle_c_total = Fp64Ext2::ZERO;
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if {
        extern crate std;
        std::is_x86_feature_detected!("avx2")
    } {
        let (da, bt, ct, na) = unsafe { eval_merkle_paths_avx2(eq_rx_reg2, eq_rcol, merkle_avx) };
        merkle_dir_acc = da;
        merkle_b_total = bt;
        merkle_c_total = ct;
        q1_eta2 += na;
        row_idx += 2 * MERKLE_DEPTH * HASH_FP_ELEMS;
    } else {
        for path in 0..2 {
            for level in 0..MERKLE_DEPTH {
                let cur_off = layout::merkle_cur_offset(path, level);
                let next_off = layout::merkle_next_cur_offset(path, level);
                let sib_off = layout::merkle_sib_offset(path, level);
                let dir_off = layout::merkle_dir_offset(path, level);

                let e_slice = &eq_rx_reg2[row_idx..row_idx + HASH_FP_ELEMS];
                row_idx += HASH_FP_ELEMS;

                let mut e_c0 = [0u64; HASH_FP_ELEMS];
                let mut e_c1 = [0u64; HASH_FP_ELEMS];
                let mut e_sum = Fp64Ext2::ZERO;
                for (r, &e) in e_slice.iter().enumerate() {
                    e_c0[r] = e.c0.to_u64();
                    e_c1[r] = e.c1.to_u64();
                    e_sum += e;
                    q1_eta2 +=
                        e * dot_ext2_pow2_64(&eq_rcol[next_off + r * 64..next_off + (r + 1) * 64]);
                }
                merkle_dir_acc += e_sum * eq_rcol[dir_off];

                let cur_slice = &eq_rcol[cur_off..cur_off + HASH_BITS];
                let sib_slice = &eq_rcol[sib_off..sib_off + HASH_BITS];
                let mut acc_b = Ext2DotAcc::new();
                let mut acc_c = Ext2DotAcc::new();
                for k in 0..HASH_BITS {
                    let (lk, rk) = dot14_pair(&e_c0, &e_c1, &a_merkle_l_t[k], &a_merkle_r_t[k]);
                    let ck = cur_slice[k];
                    let sk = sib_slice[k];
                    acc_b.add_mul(lk - rk, sk - ck);
                    acc_c.add_mul(lk, ck);
                    acc_c.add_mul(rk, sk);
                }
                merkle_b_total += acc_b.finish();
                merkle_c_total += acc_c.finish();
            }
        }
    }
    #[cfg(not(all(feature = "std", target_arch = "x86_64")))]
    {
        let _ = merkle_avx;
        for path in 0..2 {
            for level in 0..MERKLE_DEPTH {
                let cur_off = layout::merkle_cur_offset(path, level);
                let next_off = layout::merkle_next_cur_offset(path, level);
                let sib_off = layout::merkle_sib_offset(path, level);
                let dir_off = layout::merkle_dir_offset(path, level);

                let e_slice = &eq_rx_reg2[row_idx..row_idx + HASH_FP_ELEMS];
                row_idx += HASH_FP_ELEMS;

                let mut e_c0 = [0u64; HASH_FP_ELEMS];
                let mut e_c1 = [0u64; HASH_FP_ELEMS];
                let mut e_sum = Fp64Ext2::ZERO;
                for (r, &e) in e_slice.iter().enumerate() {
                    e_c0[r] = e.c0.to_u64();
                    e_c1[r] = e.c1.to_u64();
                    e_sum += e;
                    q1_eta2 +=
                        e * dot_ext2_pow2_64(&eq_rcol[next_off + r * 64..next_off + (r + 1) * 64]);
                }
                merkle_dir_acc += e_sum * eq_rcol[dir_off];

                let cur_slice = &eq_rcol[cur_off..cur_off + HASH_BITS];
                let sib_slice = &eq_rcol[sib_off..sib_off + HASH_BITS];
                let mut acc_b = Ext2DotAcc::new();
                let mut acc_c = Ext2DotAcc::new();
                for k in 0..HASH_BITS {
                    let (lk, rk) = dot14_pair(&e_c0, &e_c1, &a_merkle_l_t[k], &a_merkle_r_t[k]);
                    let ck = cur_slice[k];
                    let sk = sib_slice[k];
                    acc_b.add_mul(lk - rk, sk - ck);
                    acc_c.add_mul(lk, ck);
                    acc_c.add_mul(rk, sk);
                }
                merkle_b_total += acc_b.finish();
                merkle_c_total += acc_c.finish();
            }
        }
    }
    q1_rcol += merkle_dir_acc + eta * merkle_b_total;
    q1_eta2 -= merkle_c_total;

    // 5. Merkle root bit-packing (14 rows)
    debug_assert_eq!(row_idx, 980);
    for r in 0..HASH_FP_ELEMS {
        q1_eta2 += eq_rx_reg2[row_idx]
            * dot_ext2_pow2_64(&eq_rcol[layout::OFF_ROOT + r * 64..layout::OFF_ROOT + (r + 1) * 64]);
        row_idx += 1;
    }

    // 6. Public fee bits (64 rows)
    for b in 0..64 {
        q1_eta2 += eq_rx_reg2[row_idx] * eq_rcol[layout::OFF_FEE + b];
        row_idx += 1;
    }

    // 7. 64-bit balance conservation via 16 4-bit limbs (32 linear + 15 ProductZero)
    let sixteen = Fp64::from_u64(16);
    let thirty_two = Fp64::from_u64(32);
    let mut prod_a_acc = Fp64Ext2::ZERO;
    let mut prod_b_acc = Fp64Ext2::ZERO;
    for k in 0..16 {
        let mut lhs = dot_ext2_pow2_4(&eq_rcol[layout::OFF_IN_NOTE0 + k * 4..])
            + dot_ext2_pow2_4(&eq_rcol[layout::OFF_IN_NOTE1 + k * 4..])
            - dot_ext2_pow2_4(&eq_rcol[layout::OFF_SUM_LIMB + k * 4..]);
        if k > 0 {
            lhs += eq_rcol[layout::OFF_CARRY_IN + (k - 1)];
        }
        if k < 15 {
            lhs -= eq_rcol[layout::OFF_CARRY_IN + k].mul_base(sixteen);
        }
        q1_eta2 += eq_rx_reg2[row_idx] * lhs;
        row_idx += 1;

        if k < 15 {
            let eq_i = eq_rx_reg2[row_idx];
            row_idx += 1;
            prod_a_acc += eq_i * eq_rcol[layout::OFF_CARRY_OUT + 2 * k];
            prod_b_acc += eq_i * eq_rcol[layout::OFF_CARRY_OUT + 2 * k + 1];
        }

        let mut rhs = dot_ext2_pow2_4(&eq_rcol[layout::OFF_OUT_NOTE0 + k * 4..])
            + dot_ext2_pow2_4(&eq_rcol[layout::OFF_OUT_NOTE1 + k * 4..])
            + dot_ext2_pow2_4(&eq_rcol[layout::OFF_FEE + k * 4..])
            - dot_ext2_pow2_4(&eq_rcol[layout::OFF_SUM_LIMB + k * 4..]);
        if k > 0 {
            rhs += eq_rcol[layout::OFF_CARRY_OUT + 2 * (k - 1)]
                + eq_rcol[layout::OFF_CARRY_OUT + 2 * (k - 1) + 1].mul_base(Fp64::TWO);
        }
        if k < 15 {
            rhs -= eq_rcol[layout::OFF_CARRY_OUT + 2 * k].mul_base(sixteen)
                + eq_rcol[layout::OFF_CARRY_OUT + 2 * k + 1].mul_base(thirty_two);
        }
        q1_eta2 += eq_rx_reg2[row_idx] * rhs;
        row_idx += 1;
    }
    q1_rcol += prod_a_acc + prod_b_acc * eta;

    // 8. Asset-id equality (192 rows)
    for other_off in [
        layout::OFF_IN_NOTE1 + 64,
        layout::OFF_OUT_NOTE0 + 64,
        layout::OFF_OUT_NOTE1 + 64,
    ] {
        for b in 0..64 {
            q1_eta2 += eq_rx_reg2[row_idx]
                * (eq_rcol[layout::OFF_IN_NOTE0 + 64 + b] - eq_rcol[other_off + b]);
            row_idx += 1;
        }
    }
    debug_assert_eq!(row_idx, SPEND_CCS_NUM_EXPLICIT);

    q1_rcol + q1_eta2 * eta2
}

/// Fast pure-`Fp64Ext2` evaluator for `SpendCcs` Region-2 `q1_reg2` reusing thread-local
/// `eq_rcol` and transposed Merkle cache (`zero` Montgomery conversions!).
pub fn eval_spend_ccs_reg2_q1_pq_cached(
    params: &CircuitParams,
    eq_rx_reg2: &[Fp64Ext2; SPEND_CCS_NUM_EXPLICIT],
    eq_col_hi5: &[Fp64Ext2; 32],
    eq_col_lo12: &[Fp64Ext2],
    eta: Fp64Ext2,
    eta2: Fp64Ext2,
) -> Fp64Ext2 {
    with_verify_scratch(|scratch| {
        scratch.ensure_merkle_cache(params);
        let end_vars = layout::END_CIRCUIT_VARS;
        let full_blocks = end_vars / pq_spend_circuit::MACRO_BLOCK_BITS;
        let rem_vars = end_vars % pq_spend_circuit::MACRO_BLOCK_BITS;
        for a in 0..full_blocks {
            let eh = eq_col_hi5[a];
            let eh_sum = eh.c0.add(eh.c1);
            let dst = &mut scratch.eq_rcol
                [a * pq_spend_circuit::MACRO_BLOCK_BITS..(a + 1) * pq_spend_circuit::MACRO_BLOCK_BITS];
            for (d, &el) in dst.iter_mut().zip(eq_col_lo12.iter()) {
                let t0 = eh.c0.mul(el.c0);
                let t1 = eh.c1.mul(el.c1);
                *d = Fp64Ext2::new(t0.add(t1.double()), eh_sum.mul(el.c0.add(el.c1)).sub(t0).sub(t1));
            }
        }
        if rem_vars > 0 {
            let eh = eq_col_hi5[full_blocks];
            let eh_sum = eh.c0.add(eh.c1);
            let dst =
                &mut scratch.eq_rcol[full_blocks * pq_spend_circuit::MACRO_BLOCK_BITS..end_vars];
            for (d, &el) in dst.iter_mut().zip(eq_col_lo12[..rem_vars].iter()) {
                let t0 = eh.c0.mul(el.c0);
                let t1 = eh.c1.mul(el.c1);
                *d = Fp64Ext2::new(t0.add(t1.double()), eh_sum.mul(el.c0.add(el.c1)).sub(t0).sub(t1));
            }
        }
        eval_spend_ccs_reg2_q1_inner(
            params,
            eq_rx_reg2,
            &scratch.eq_rcol,
            eta,
            eta2,
            &scratch.a_merkle_l_t,
            &scratch.a_merkle_r_t,
            &scratch.merkle_avx,
        )
    })
}

/// Direct factored evaluation of `eval_mle(&q1, &r_col) = <q1, eq(r_col)>` without building
/// `SpendCcs`, `q1`, or the 131,072-element `eq_rx` table!
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_spend_ccs_q1_rcol_factored(
    params: &CircuitParams,
    r_x_lo: &[Fp64Ext2],
    r_col_lo: &[Fp64Ext2],
    eq_x_hi: &[Fp64Ext2; 32],
    eq_x_lo: &[Fp64Ext2],
    eq_col_hi: &[Fp64Ext2; 32],
    eq_col_lo: &[Fp64Ext2],
    eq_rx_reg2: &[Fp64Ext2; SPEND_CCS_NUM_EXPLICIT],
    eq_rcol: &[Fp64Ext2],
    eta: Fp64Ext2,
    eta2: Fp64Ext2,
    a_merkle_l_t: &[[u64; HASH_FP_ELEMS]],
    a_merkle_r_t: &[[u64; HASH_FP_ELEMS]],
    merkle_avx: &MerkleAvxSplit,
) -> Fp64Ext2 {
    // Region 1: factored sum_{i=0..122,797} eq(r_x, i) * eq(r_col, i) in ~125 muls instead of 122,797!
    let lo_dot = eval_eq(r_x_lo, r_col_lo);
    let mut hi_dot = Fp64Ext2::ZERO;
    for a in 0..REG1_FULL_BLOCKS {
        hi_dot += eq_x_hi[a] * eq_col_hi[a];
    }
    let mut tail_dot = Fp64Ext2::ZERO;
    for b in REG1_REM_BITS..MACRO_BLOCK_BITS {
        tail_dot += eq_x_lo[b] * eq_col_lo[b];
    }
    let reg1_sum = hi_dot * lo_dot + (eq_x_hi[REG1_FULL_BLOCKS] * eq_col_hi[REG1_FULL_BLOCKS]) * (lo_dot - tail_dot);
    let q1_rcol = reg1_sum * (Fp64Ext2::ONE + eta);
    q1_rcol
        + eval_spend_ccs_reg2_q1_inner(
            params,
            eq_rx_reg2,
            eq_rcol,
            eta,
            eta2,
            a_merkle_l_t,
            a_merkle_r_t,
            merkle_avx,
        )
}

pub(crate) struct MerkleAvxSplit {
    l_lo: Vec<[u64; HASH_BITS]>,
    l_hi: Vec<[u64; HASH_BITS]>,
    r_lo: Vec<[u64; HASH_BITS]>,
    r_hi: Vec<[u64; HASH_BITS]>,
    diff_lo: Vec<[u64; HASH_BITS]>,
    diff_hi: Vec<[u64; HASH_BITS]>,
}

impl MerkleAvxSplit {
    fn new() -> Self {
        Self {
            l_lo: vec![[0u64; HASH_BITS]; HASH_FP_ELEMS],
            l_hi: vec![[0u64; HASH_BITS]; HASH_FP_ELEMS],
            r_lo: vec![[0u64; HASH_BITS]; HASH_FP_ELEMS],
            r_hi: vec![[0u64; HASH_BITS]; HASH_FP_ELEMS],
            diff_lo: vec![[0u64; HASH_BITS]; HASH_FP_ELEMS],
            diff_hi: vec![[0u64; HASH_BITS]; HASH_FP_ELEMS],
        }
    }
}

pub(crate) struct FoldVerifyScratch {
    pub(crate) eq_x_lo: Vec<Fp64Ext2>,
    pub(crate) eq_rcol: Vec<Fp64Ext2>,
    pub(crate) eq_lo: Vec<Fp64Ext2>,
    eq_r2_lo: Vec<Fp64Ext2>,
    q_base: Vec<Fp64Ext2>,
    g_base: Vec<Fp64Ext2>,
    cached_circuit_seed: [u8; 32],
    has_merkle_cache: bool,
    pub(crate) a_merkle_l_t: Vec<[u64; HASH_FP_ELEMS]>,
    pub(crate) a_merkle_r_t: Vec<[u64; HASH_FP_ELEMS]>,
    merkle_avx: MerkleAvxSplit,
}

impl FoldVerifyScratch {
    pub(crate) fn new() -> Self {
        Self {
            eq_x_lo: vec![Fp64Ext2::ZERO; MACRO_BLOCK_BITS],
            eq_rcol: vec![Fp64Ext2::ZERO; CCS_NUM_VARS],
            eq_lo: vec![Fp64Ext2::ZERO; MACRO_BLOCK_BITS],
            eq_r2_lo: vec![Fp64Ext2::ZERO; R2_RQ * 64],
            q_base: vec![Fp64Ext2::ZERO; MACRO_BLOCK_BITS],
            g_base: vec![Fp64Ext2::ZERO; R2_RQ * 64],
            cached_circuit_seed: [0u8; 32],
            has_merkle_cache: false,
            a_merkle_l_t: vec![[0u64; HASH_FP_ELEMS]; HASH_BITS],
            a_merkle_r_t: vec![[0u64; HASH_FP_ELEMS]; HASH_BITS],
            merkle_avx: MerkleAvxSplit::new(),
        }
    }

    pub(crate) fn ensure_merkle_cache(&mut self, circuit_params: &CircuitParams) {
        if self.has_merkle_cache && self.cached_circuit_seed == circuit_params.seed_32b {
            return;
        }
        for r in 0..HASH_FP_ELEMS {
            let row = &circuit_params.a_merkle[r * MERKLE_INPUT_BITS..(r + 1) * MERKLE_INPUT_BITS];
            let (a_l, a_r) = row.split_at(HASH_BITS);
            for k in 0..HASH_BITS {
                let lv = a_l[k].to_u64();
                let rv = a_r[k].to_u64();
                let dv = a_l[k].sub(a_r[k]).to_u64();
                self.a_merkle_l_t[k][r] = lv;
                self.a_merkle_r_t[k][r] = rv;
                self.merkle_avx.l_lo[r][k] = lv & 0xFFFF_FFFF;
                self.merkle_avx.l_hi[r][k] = lv >> 32;
                self.merkle_avx.r_lo[r][k] = rv & 0xFFFF_FFFF;
                self.merkle_avx.r_hi[r][k] = rv >> 32;
                self.merkle_avx.diff_lo[r][k] = dv & 0xFFFF_FFFF;
                self.merkle_avx.diff_hi[r][k] = dv >> 32;
            }
        }
        self.cached_circuit_seed = circuit_params.seed_32b;
        self.has_merkle_cache = true;
    }
}

fn verify_fold_skeleton_with_scratch(
    circuit_params: &CircuitParams,
    fold_params: &FoldParams,
    pub_inputs: &PublicInputs,
    proof: &FoldProof,
    scratch: &mut FoldVerifyScratch,
) -> Result<FoldVerifierOutput, FoldError> {
    proof.digests.verify_against_public_inputs(pub_inputs)?;
    if proof.u_macro.len() != K1_MACRO_BLOCKS * N1_ROWS
        || proof.p_a_coeffs.len() != K1_MACRO_BLOCKS * D1_SUB - 1
        || proof.u_chunk.len() != K2_CHUNKS * N2_ROWS
        || proof.p_b_coeffs.len() != K2_CHUNKS * D2_SUB - 1
    {
        return Err(FoldError::MalformedProof);
    }

    scratch.ensure_merkle_cache(circuit_params);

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

    // 3. Verify Round 1 Col-Sumcheck using factored eq_x_hi (32) + eq_x_lo (4096), zero 2 MiB eq_rx!
    let (r_x_hi, r_x_lo) = r_x.split_at(5);
    let mut eq_x_hi = [Fp64Ext2::ZERO; 32];
    eq_table_into(r_x_hi, &mut eq_x_hi);
    eq_table_into(r_x_lo, &mut scratch.eq_x_lo);
    let mut eq_rx_reg2 = [Fp64Ext2::ZERO; SPEND_CCS_NUM_EXPLICIT];
    fill_eq_rx_reg2(&eq_x_hi, &scratch.eq_x_lo, &mut eq_rx_reg2);

    let eta2 = eta * eta;
    let const_eval = eval_spend_ccs_const_factored(
        pub_inputs,
        &proof.digests,
        &eq_x_hi,
        &scratch.eq_x_lo,
        &eq_rx_reg2,
        eta,
        eta2,
    );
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

    // Compute eq_hi (32) and eq_lo (4096) once: used for BOTH q1_rcol and P_a[29][0] reconstruction!
    let (r_hi, r_lo) = r_col.split_at(5);
    let mut eq_hi = [Fp64Ext2::ZERO; 32];
    eq_table_into(r_hi, &mut eq_hi);
    eq_table_into(r_lo, &mut scratch.eq_lo);

    // Fill active circuit prefix [0..END_CIRCUIT_VARS] (all Region-2 vars < END_CIRCUIT_VARS = 119,917)
    let end_vars = layout::END_CIRCUIT_VARS;
    let full_col_blocks = end_vars / MACRO_BLOCK_BITS;
    let rem_col_vars = end_vars % MACRO_BLOCK_BITS;
    for a in 0..full_col_blocks {
        let eh = eq_hi[a];
        let eh_sum = eh.c0.add(eh.c1);
        let dst = &mut scratch.eq_rcol[a * MACRO_BLOCK_BITS..(a + 1) * MACRO_BLOCK_BITS];
        for (d, &el) in dst.iter_mut().zip(scratch.eq_lo.iter()) {
            let t0 = eh.c0.mul(el.c0);
            let t1 = eh.c1.mul(el.c1);
            let c0 = t0.add(t1.double());
            let c1 = eh_sum.mul(el.c0.add(el.c1)).sub(t0).sub(t1);
            *d = Fp64Ext2::new(c0, c1);
        }
    }
    if rem_col_vars > 0 {
        let eh = eq_hi[full_col_blocks];
        let eh_sum = eh.c0.add(eh.c1);
        let dst = &mut scratch.eq_rcol[full_col_blocks * MACRO_BLOCK_BITS..end_vars];
        for (d, &el) in dst.iter_mut().zip(scratch.eq_lo[..rem_col_vars].iter()) {
            let t0 = eh.c0.mul(el.c0);
            let t1 = eh.c1.mul(el.c1);
            let c0 = t0.add(t1.double());
            let c1 = eh_sum.mul(el.c0.add(el.c1)).sub(t0).sub(t1);
            *d = Fp64Ext2::new(c0, c1);
        }
    }

    let q1_rcol = eval_spend_ccs_q1_rcol_factored(
        circuit_params,
        r_x_lo,
        r_lo,
        &eq_x_hi,
        &scratch.eq_x_lo,
        &eq_hi,
        &scratch.eq_lo,
        &eq_rx_reg2,
        &scratch.eq_rcol,
        eta,
        eta2,
        &scratch.a_merkle_l_t,
        &scratch.a_merkle_r_t,
        &scratch.merkle_avx,
    );
    if col_final_claim != q1_rcol * proof.r1_col_w_eval {
        return Err(FoldError::SumcheckFailed(4));
    }

    // Reconstruct missing P_a[29][0] and verify sum_a eq(r_hi, a) * P_a[0] == w_rcol
    transcript.absorb_ext2_slice(&proof.p_a_coeffs);
    let mut p_a_full = [[Fp64Ext2::ZERO; D1_SUB]; K1_MACRO_BLOCKS];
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
        p_a_full[a] = poly;
    }
    let last_denom = eq_hi[K1_MACRO_BLOCKS - 1];
    let last_inv = last_denom.inv().ok_or(FoldError::EvalClaimFailed)?;
    p_a_full[K1_MACRO_BLOCKS - 1][0] = (proof.r1_col_w_eval - partial_sum) * last_inv;

    // 4. Round 1 PiRLC
    let rhos1 = transcript.squeeze_rho::<D1_SUB>(K1_MACRO_BLOCKS, RHO1_BOUND);
    let mut u_star = [Fp64::ZERO; N1_ROWS];
    fold_commitments_subring_flat::<D1_SUB>(&rhos1, &proof.u_macro, RANK1_SUB, &mut u_star);
    let p_star = fold_polys_subring::<D1_SUB>(&rhos1, &p_a_full);

    // 5. Absorb Round 2 chunk commitments
    transcript.absorb_fp64(&proof.u_chunk);

    // 6. Verify Round 2 Sumcheck (factored q2 eval without allocating 16,384-elem q2!)
    let beta = transcript.squeeze_ext2_vec(N1_ROWS);
    let delta_vec = transcript.squeeze_ext2_vec(D1_SUB);
    let delta: [Fp64Ext2; D1_SUB] = delta_vec.try_into().unwrap();
    transpose_subring_matrix_weights_into::<D1_SUB, STEP1>(
        &fold_params.a_macro,
        RANK1_SUB,
        R1_RQ,
        &beta,
        &mut scratch.q_base,
    );
    transpose_inner_prod_weights_add::<D1_SUB, STEP1>(
        &scratch.eq_lo,
        R1_RQ,
        &delta,
        &mut scratch.q_base,
    );
    let mut v2 = Fp64Ext2::ZERO;
    for i in 0..N1_ROWS {
        v2 += beta[i].mul_base(u_star[i]);
    }
    for i in 0..D1_SUB {
        v2 += delta[i] * p_star[i];
    }

    let (r2_col, r2_final_claim) =
        verify_dot_sumcheck(&proof.r2_sc, proof.r2_w_eval, v2, R2_LOG_VARS, &mut transcript)?;

    // Split r2_col (14 vars) into top2 (digit 0..3), mid2 (chunk within digit 0..4), lo10 (1024)
    let mut eq_r2_top2 = [Fp64Ext2::ZERO; 4];
    let mut eq_r2_mid2 = [Fp64Ext2::ZERO; 4];
    eq_table_into(&r2_col[0..2], &mut eq_r2_top2);
    eq_table_into(&r2_col[2..4], &mut eq_r2_mid2);
    eq_table_into(&r2_col[4..14], &mut scratch.eq_r2_lo);

    let mut q_base_eval = Fp64Ext2::ZERO;
    for m in 0..4 {
        let mut inner = Fp64Ext2::ZERO;
        let q_chunk = &scratch.q_base[m * (R2_RQ * 64)..(m + 1) * (R2_RQ * 64)];
        for (&qv, &ev) in q_chunk.iter().zip(scratch.eq_r2_lo.iter()) {
            inner += qv * ev;
        }
        q_base_eval += eq_r2_mid2[m] * inner;
    }
    let base1_fp = Fp64::from_i64(BASE1_DEC);
    let base1_sq_fp = base1_fp.mul(base1_fp);
    let digit_weight =
        eq_r2_top2[0] + eq_r2_top2[1].mul_base(base1_fp) + eq_r2_top2[2].mul_base(base1_sq_fp);
    let q2_rcol = q_base_eval * digit_weight;
    if r2_final_claim != q2_rcol * proof.r2_w_eval {
        return Err(FoldError::SumcheckFailed(5));
    }

    // Reconstruct missing P'_b[11][0] using eq_r2_hi[d * 4 + m] = eq_r2_top2[d] * eq_r2_mid2[m]
    let mut eq_r2_hi = [Fp64Ext2::ZERO; 16];
    for d in 0..4 {
        for m in 0..4 {
            eq_r2_hi[d * 4 + m] = eq_r2_top2[d] * eq_r2_mid2[m];
        }
    }

    transcript.absorb_ext2_slice(&proof.p_b_coeffs);
    let mut p_b_full = [[Fp64Ext2::ZERO; D2_SUB]; K2_CHUNKS];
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
        p_b_full[b] = poly;
    }
    let last2_denom = eq_r2_hi[K2_CHUNKS - 1];
    let last2_inv = last2_denom.inv().ok_or(FoldError::EvalClaimFailed)?;
    p_b_full[K2_CHUNKS - 1][0] = (proof.r2_w_eval - partial2) * last2_inv;

    // 7. Round 2 PiRLC
    let rhos2 = transcript.squeeze_rho::<D2_SUB>(K2_CHUNKS, RHO2_BOUND);
    let mut u_star2 = [Fp64::ZERO; N2_ROWS];
    fold_commitments_subring_flat::<D2_SUB>(&rhos2, &proof.u_chunk, RANK2_SUB, &mut u_star2);
    let p_star2 = fold_polys_subring::<D2_SUB>(&rhos2, &p_b_full);

    // 8. Final linear claim on s_i
    let gamma_u = transcript.squeeze_ext2_vec(N2_ROWS);
    let gamma_p_vec = transcript.squeeze_ext2_vec(D2_SUB);
    let gamma_p: [Fp64Ext2; D2_SUB] = gamma_p_vec.try_into().unwrap();
    transpose_subring_matrix_weights_into::<D2_SUB, STEP2>(
        &fold_params.a_chunk,
        RANK2_SUB,
        R2_RQ,
        &gamma_u,
        &mut scratch.g_base,
    );
    transpose_inner_prod_weights_add::<D2_SUB, STEP2>(
        &scratch.eq_r2_lo,
        R2_RQ,
        &gamma_p,
        &mut scratch.g_base,
    );
    let mut g_final = vec![Fp64Ext2::ZERO; M_ACC_COEFFS];
    let base2_fp = Fp64::from_i64(BASE2_DEC);
    for i in 0..(R2_RQ * 64) {
        let gb = scratch.g_base[i];
        g_final[i] = gb;
        g_final[R2_RQ * 64 + i] = gb.mul_base(base2_fp);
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

pub(crate) fn with_verify_scratch<R>(f: impl FnOnce(&mut FoldVerifyScratch) -> R) -> R {
    #[cfg(feature = "std")]
    {
        extern crate std;
        use std::cell::RefCell;
        std::thread_local! {
            static VERIFY_SCRATCH: RefCell<FoldVerifyScratch> = RefCell::new(FoldVerifyScratch::new());
        }
        VERIFY_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            f(&mut scratch)
        })
    }
    #[cfg(not(feature = "std"))]
    {
        let mut scratch = FoldVerifyScratch::new();
        f(&mut scratch)
    }
}

/// Non-stubbed verifier for the 2-round `SuperNeo` fold proof.
pub fn verify_fold_skeleton(
    circuit_params: &CircuitParams,
    fold_params: &FoldParams,
    pub_inputs: &PublicInputs,
    proof: &FoldProof,
) -> Result<FoldVerifierOutput, FoldError> {
    with_verify_scratch(|scratch| {
        verify_fold_skeleton_with_scratch(circuit_params, fold_params, pub_inputs, proof, scratch)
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

    #[test]
    fn direct_ccs_eval_matches_spend_ccs_reference() {
        use rand::{Rng, SeedableRng};
        use rand_chacha::ChaCha20Rng;

        let circuit_params = CircuitParams::from_seed([0xA5u8; 32]);
        let spend = sample_spend_witness(&circuit_params);
        let (pub_inputs, digests) = spend.compute_public_inputs(&circuit_params).unwrap();
        let ccs = SpendCcs::build(&circuit_params, &pub_inputs, &digests);

        let mut rng = ChaCha20Rng::seed_from_u64(0x1234_ABCD);
        let r_x: Vec<Fp64Ext2> = (0..CCS_LOG_VARS)
            .map(|_| Fp64Ext2::new(Fp64::from_u64(rng.r#gen()), Fp64::from_u64(rng.r#gen())))
            .collect();
        let r_col: Vec<Fp64Ext2> = (0..CCS_LOG_VARS)
            .map(|_| Fp64Ext2::new(Fp64::from_u64(rng.r#gen()), Fp64::from_u64(rng.r#gen())))
            .collect();
        let eta = Fp64Ext2::new(Fp64::from_u64(rng.r#gen()), Fp64::from_u64(rng.r#gen()));
        let eta2 = eta * eta;

        let eq_rx = eq_table(&r_x);
        let (q1_ref, const_ref) = ccs.fold_eval_query(&circuit_params, &eq_rx, eta);
        let q1_rcol_ref = eval_mle(&q1_ref, &r_col);

        let mut scratch = FoldVerifyScratch::new();
        scratch.ensure_merkle_cache(&circuit_params);
        let (r_x_hi, r_x_lo) = r_x.split_at(5);
        let (r_col_hi, r_col_lo) = r_col.split_at(5);
        let mut eq_x_hi = [Fp64Ext2::ZERO; 32];
        let mut eq_col_hi = [Fp64Ext2::ZERO; 32];
        eq_table_into(r_x_hi, &mut eq_x_hi);
        eq_table_into(r_x_lo, &mut scratch.eq_x_lo);
        eq_table_into(r_col_hi, &mut eq_col_hi);
        eq_table_into(r_col_lo, &mut scratch.eq_lo);
        eq_table_into(&r_col, &mut scratch.eq_rcol);
        let mut eq_rx_reg2 = [Fp64Ext2::ZERO; SPEND_CCS_NUM_EXPLICIT];
        fill_eq_rx_reg2(&eq_x_hi, &scratch.eq_x_lo, &mut eq_rx_reg2);

        let const_fast = eval_spend_ccs_const_factored(
            &pub_inputs,
            &digests,
            &eq_x_hi,
            &scratch.eq_x_lo,
            &eq_rx_reg2,
            eta,
            eta2,
        );
        let q1_rcol_fast = eval_spend_ccs_q1_rcol_factored(
            &circuit_params,
            r_x_lo,
            r_col_lo,
            &eq_x_hi,
            &scratch.eq_x_lo,
            &eq_col_hi,
            &scratch.eq_lo,
            &eq_rx_reg2,
            &scratch.eq_rcol,
            eta,
            eta2,
            &scratch.a_merkle_l_t,
            &scratch.a_merkle_r_t,
            &scratch.merkle_avx,
        );

        assert_eq!(const_fast, const_ref, "const_eval mismatch");
        assert_eq!(q1_rcol_fast, q1_rcol_ref, "q1_rcol mismatch");
    }
}
