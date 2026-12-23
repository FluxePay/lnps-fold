//! Wave-2 (`PROTOCOL_CONTRACT_V2.md` §2) Pure-$R_{p,256}^2$ 2-Level Fold (`pq-fold::v2`).
//!
//! - Keeps `pq-spend-circuit` (`131,072` vars, `122,880` active bits) completely unchanged.
//! - Uses $R_{p,256}$-module commitment matrices `A_1` ($2 \times 128$, `143.9b`/`128.8b` PQ MSIS)
//!   and `A_0` ($2 \times 16$, `161.7b`/`146.0b` PQ MSIS) with rank `r = 2` (`512` rows) everywhere.
//! - Commutative subring folding challenges $\rho \in \mathcal{C}_{S_{64}} \subset S_{64} \subset R_{p,256}$
//!   ($Y = X^4$, degree-1 linear bit-map from 3 `Fp64` limbs = `192` bits -> `{-2, -1, 0, +1, +2}`,
//!   `128.00` bits min-entropy / `140.33` bits collision soundness, 100% Trap #2 commutativity).
//! - Level 1: `K1 = 4` blocks $\times$ `128` rings $\to$ `W^{(1)}` (`128` rings, zero base decomposition).
//! - Level 2: `K2 = 8` blocks $\times$ `16` rings + fresh MLWE error $e_{2,b} \sim D_{\mathbb{Z}^{512}, 16}$
//!   $\to$ `(s_i, e_i, u_i = A_0 s_i + e_i)` (`16` rings = `4,096` scalars, `||s_i||_2 <= 28_000`, `||e_i||_2 <= 12_000`).
//! - `Poseidon2-Q64` transcript (`t=12, rate=8, cap=4, R_F=8, R_P=22, x^5`) for in-circuit Stage-A `Poseidon2-GKR`.

use alloc::vec;
use alloc::vec::Vec;
use pq_ring::{Fp64, Fp64Ext2, RING_DIM_256, Rq256, Rq256LimbNtt, ShortNtt256};
use pq_spend_circuit::{
    CCS_LOG_VARS, CCS_NUM_VARS, CircuitParams, SpendCcs, SpendPublicDigests, layout,
};
use pq_wire::PublicInputs;
use pq_wire::poseidon2::{Poseidon2Params, Poseidon2Sponge};
use pq_wire::shake256::Shake256;

use crate::{
    Ext2DotAcc, FoldError, SPEND_CCS_NUM_EXPLICIT, eq_table, eq_table_into, eval_eq,
    eval_spend_ccs_const_factored, eval_spend_ccs_q1_rcol_factored, fill_eq_rx_reg2,
};

pub const RANK_V2: usize = 2; // 2 * 256 = 512 rows everywhere
pub const ROWS_V2: usize = RANK_V2 * RING_DIM_256; // 512

pub const K1_BLOCKS: usize = 4;
pub const M1_RINGS: usize = 128; // 128 * 256 = 32,768 bits per L1 block
pub const M1_SCALARS: usize = M1_RINGS * RING_DIM_256; // 32,768
pub const L2_LOG_VARS: usize = 15; // 2^15 = 32,768

pub const K2_BLOCKS: usize = 8;
pub const M_S_RINGS: usize = 16; // 16 * 256 = 4,096 scalars in final s_i
pub const M_S_SCALARS: usize = M_S_RINGS * RING_DIM_256; // 4,096
pub const M_E_SCALARS: usize = RANK_V2 * RING_DIM_256; // 512

pub const S64_DIM: usize = 64;
pub const S64_STEP: usize = RING_DIM_256 / S64_DIM; // 4 (Y = X^4)
pub const S64_CHAL_LIMBS: usize = 3; // 3 Fp64 limbs = 192 bits -> 64 x 3-bit linear map in {-2..=+2}

pub const SIGMA_E2: u64 = 16; // fresh Level-2 MLWE error std dev
pub const MAX_E2_ABS: i64 = 96; // 6 * sigma_{e,2}
pub const B_S_L2_SQ: u128 = 28_000u128 * 28_000u128;
pub const B_E_L2_SQ: u128 = 12_000u128 * 12_000u128;

pub const DOMAIN_A1_V2: &[u8] = b"FLUXE-PQ-A1-V2";
pub const DOMAIN_A0_V2: &[u8] = b"FLUXE-PQ-A0-V2";
pub const DOMAIN_FOLD_V2: &[u8] = b"FLUXE-PQ-FOLD-V2";

/// Public matrices `A_1` ($R_{p,256}^{2 \times 128}$) and `A_0` ($R_{p,256}^{2 \times 16}$)
/// with precomputed 32-bit limb NTT caches for fast SIMD commitments.
#[derive(Clone, Debug)]
pub struct FoldParamsV2 {
    pub seed_32b: [u8; 32],
    /// Row-major `2 * 128 = 256` `Rq256` rings (`512 KiB`)
    pub a1: Vec<Rq256>,
    /// Precomputed 32-bit limb NTT of `a1` (`2 * 128 = 256` entries)
    pub a1_ntt: Vec<Rq256LimbNtt>,
    /// Row-major `2 * 16 = 32` `Rq256` rings (`64 KiB`)
    pub a0: Vec<Rq256>,
    /// Precomputed 32-bit limb NTT of `a0` (`2 * 16 = 32` entries)
    pub a0_ntt: Vec<Rq256LimbNtt>,
    pub poseidon2: Poseidon2Params,
}

fn expand_rq256_matrix(domain: &[u8], seed_32b: &[u8; 32], count: usize) -> (Vec<Rq256>, Vec<Rq256LimbNtt>) {
    let mut h = Shake256::new();
    h.update(domain);
    h.update(seed_32b);
    let mut reader = h.finalize_xof();
    let mut raw = vec![0u8; count * RING_DIM_256 * 8];
    reader.read(&mut raw);
    let mut rings = Vec::with_capacity(count);
    let mut ntts = Vec::with_capacity(count);
    for chunk in raw.chunks_exact(RING_DIM_256 * 8) {
        let mut coeffs = [Fp64::ZERO; RING_DIM_256];
        for i in 0..RING_DIM_256 {
            let v = u64::from_le_bytes(chunk[i * 8..(i + 1) * 8].try_into().unwrap());
            coeffs[i] = Fp64::from_u64(v);
        }
        let r = Rq256::from_coeffs(coeffs);
        ntts.push(Rq256LimbNtt::from_rq256(&r));
        rings.push(r);
    }
    (rings, ntts)
}

impl FoldParamsV2 {
    pub fn from_seed(seed_32b: [u8; 32]) -> Self {
        let (a1, a1_ntt) = expand_rq256_matrix(DOMAIN_A1_V2, &seed_32b, RANK_V2 * M1_RINGS);
        let (a0, a0_ntt) = expand_rq256_matrix(DOMAIN_A0_V2, &seed_32b, RANK_V2 * M_S_RINGS);
        Self {
            seed_32b,
            a1,
            a1_ntt,
            a0,
            a0_ntt,
            poseidon2: Poseidon2Params::new(),
        }
    }

    /// Commit `cols` rings of signed integers (`cols * 256` `i64`s, `|v| < 2^{30}`) using cached NTTs.
    pub fn commit_a1_ints(&self, w_ints: &[i64]) -> [Rq256; RANK_V2] {
        debug_assert_eq!(w_ints.len(), M1_SCALARS);
        let mut y_ntt = Vec::with_capacity(M1_RINGS);
        for c in 0..M1_RINGS {
            y_ntt.push(ShortNtt256::from_i64_slice(
                &w_ints[c * RING_DIM_256..(c + 1) * RING_DIM_256],
            ));
        }
        [
            Rq256LimbNtt::dot_short(&self.a1_ntt[0..M1_RINGS], &y_ntt),
            Rq256LimbNtt::dot_short(&self.a1_ntt[M1_RINGS..2 * M1_RINGS], &y_ntt),
        ]
    }

    /// Commit `M_S_RINGS = 16` rings of signed integers (`4,096` `i64`s) using `A_0`.
    pub fn commit_a0_ints(&self, w_ints: &[i64]) -> [Rq256; RANK_V2] {
        debug_assert_eq!(w_ints.len(), M_S_SCALARS);
        let mut y_ntt = Vec::with_capacity(M_S_RINGS);
        for c in 0..M_S_RINGS {
            y_ntt.push(ShortNtt256::from_i64_slice(
                &w_ints[c * RING_DIM_256..(c + 1) * RING_DIM_256],
            ));
        }
        [
            Rq256LimbNtt::dot_short(&self.a0_ntt[0..M_S_RINGS], &y_ntt),
            Rq256LimbNtt::dot_short(&self.a0_ntt[M_S_RINGS..2 * M_S_RINGS], &y_ntt),
        ]
    }
}

// ---------- S_64 Subring Arithmetic (Y = X^4 in R_{p,256}) ----------

/// Embed $\rho \in S_{64}$ into $R_{p,256}$ via $Y \mapsto X^4$.
pub fn embed_s64_in_rq256(rho: &[i8; S64_DIM]) -> Rq256 {
    let mut coeffs = [Fp64::ZERO; RING_DIM_256];
    for t in 0..S64_DIM {
        coeffs[S64_STEP * t] = Fp64::from_i64(rho[t] as i64);
    }
    Rq256::from_coeffs(coeffs)
}

/// Multiply an `Rq256` element by $\rho(X^4) \in S_{64} \subset R_{p,256}$ in $O(36 \cdot 256)$ ops
/// (exact bit-for-bit match with `Rq256::mul(&embed_s64_in_rq256(rho), x)`).
pub fn mul_s64_rq256(rho: &[i8; S64_DIM], x: &Rq256) -> Rq256 {
    let mut out = [Fp64::ZERO; RING_DIM_256];
    for j in 0..S64_DIM {
        let rj = rho[j];
        if rj == 0 {
            continue;
        }
        let abs_r = rj.unsigned_abs();
        let is_neg = rj < 0;
        for u in 0..S64_STEP {
            // i < j: negacyclic wrap -> negate sign
            for i in 0..j {
                let mut v = x.coeffs[u + S64_STEP * (S64_DIM + i - j)];
                if abs_r == 2 {
                    v = v.double();
                }
                let dst = u + S64_STEP * i;
                out[dst] = if is_neg { out[dst].add(v) } else { out[dst].sub(v) };
            }
            // i >= j: positive sign
            for i in j..S64_DIM {
                let mut v = x.coeffs[u + S64_STEP * (i - j)];
                if abs_r == 2 {
                    v = v.double();
                }
                let dst = u + S64_STEP * i;
                out[dst] = if is_neg { out[dst].sub(v) } else { out[dst].add(v) };
            }
        }
    }
    Rq256::from_coeffs(out)
}

/// Fold `K` commitments laid out flat (`K * 512` `Fp64` = `K * 2` `Rq256`) by `rhos in S_{64}`.
pub fn fold_commitments_s64(rhos: &[[i8; S64_DIM]], u_flat: &[Fp64]) -> [Rq256; RANK_V2] {
    debug_assert_eq!(u_flat.len(), rhos.len() * ROWS_V2);
    let mut acc = [Rq256::ZERO; RANK_V2];
    for (idx, rho) in rhos.iter().enumerate() {
        let base = idx * ROWS_V2;
        for r in 0..RANK_V2 {
            let mut coeffs = [Fp64::ZERO; RING_DIM_256];
            coeffs.copy_from_slice(&u_flat[base + r * RING_DIM_256..base + (r + 1) * RING_DIM_256]);
            let prod = mul_s64_rq256(rho, &Rq256::from_coeffs(coeffs));
            acc[r] = acc[r].add(&prod);
        }
    }
    acc
}

/// Fold `K` signed integer witness blocks (`num_rings * 256` each) by `rhos in S_{64}` (exact integer arithmetic).
pub fn fold_witness_ints_s64(
    rhos: &[[i8; S64_DIM]],
    blocks: &[&[i64]],
    num_rings: usize,
) -> Vec<i64> {
    let n = num_rings * RING_DIM_256;
    let mut out = vec![0i64; n];
    for (rho, blk) in rhos.iter().zip(blocks.iter()) {
        debug_assert_eq!(blk.len(), n);
        for j in 0..S64_DIM {
            let rj = rho[j] as i64;
            if rj == 0 {
                continue;
            }
            for ring in 0..num_rings {
                let base = ring * RING_DIM_256;
                for u in 0..S64_STEP {
                    for i in 0..j {
                        out[base + u + S64_STEP * i] -=
                            rj * blk[base + u + S64_STEP * (S64_DIM + i - j)];
                    }
                    for i in j..S64_DIM {
                        out[base + u + S64_STEP * i] += rj * blk[base + u + S64_STEP * (i - j)];
                    }
                }
            }
        }
    }
    out
}

/// Negacyclic product in $S_{64} \otimes \mathbb{F}_{p^2}$: `rho (in S_64) * poly`.
pub fn mul_s64_ext2(rho: &[i8; S64_DIM], poly: &[Fp64Ext2; S64_DIM]) -> [Fp64Ext2; S64_DIM] {
    let mut out = [Fp64Ext2::ZERO; S64_DIM];
    for j in 0..S64_DIM {
        let rj = rho[j];
        if rj == 0 {
            continue;
        }
        let abs_r = rj.unsigned_abs();
        let is_neg = rj < 0;
        for i in 0..j {
            let mut v = poly[S64_DIM + i - j];
            if abs_r == 2 {
                v = v + v;
            }
            if is_neg {
                out[i] += v;
            } else {
                out[i] -= v;
            }
        }
        for i in j..S64_DIM {
            let mut v = poly[i - j];
            if abs_r == 2 {
                v = v + v;
            }
            if is_neg {
                out[i] -= v;
            } else {
                out[i] += v;
            }
        }
    }
    out
}

/// Fold `K` evaluation-trace polynomials $P_k \in S_{64} \otimes \mathbb{F}_{p^2}$ by `rhos`.
pub fn fold_polys_s64(rhos: &[[i8; S64_DIM]], polys: &[[Fp64Ext2; S64_DIM]]) -> [Fp64Ext2; S64_DIM] {
    let mut out = [Fp64Ext2::ZERO; S64_DIM];
    for (rho, poly) in rhos.iter().zip(polys.iter()) {
        let prod = mul_s64_ext2(rho, poly);
        for k in 0..S64_DIM {
            out[k] += prod[k];
        }
    }
    out
}

/// Compute $S_{64}$ adjoint inner-product polynomial $P(Y) \in S_{64} \otimes \mathbb{F}_{p^2}$
/// for `g` and signed integer block `w` (`num_rings * 256` scalars each), with $P[0] = \langle g, w \rangle$.
pub fn compute_inner_prod_poly_s64(
    g: &[Fp64Ext2],
    w_ints: &[i64],
    num_rings: usize,
) -> [Fp64Ext2; S64_DIM] {
    debug_assert_eq!(g.len(), num_rings * RING_DIM_256);
    debug_assert_eq!(w_ints.len(), num_rings * RING_DIM_256);
    let mut acc_c0 = [0i128; S64_DIM];
    let mut acc_c1 = [0i128; S64_DIM];
    for ring in 0..num_rings {
        let base = ring * RING_DIM_256;
        for u in 0..S64_STEP {
            for t_w in 0..S64_DIM {
                let wv = w_ints[base + u + S64_STEP * t_w] as i128;
                if wv == 0 {
                    continue;
                }
                for t_g in 0..=t_w {
                    let gv = g[base + u + S64_STEP * t_g];
                    let d = t_w - t_g;
                    acc_c0[d] += (gv.c0.to_u64() as i128) * wv;
                    acc_c1[d] += (gv.c1.to_u64() as i128) * wv;
                }
                for t_g in (t_w + 1)..S64_DIM {
                    let gv = g[base + u + S64_STEP * t_g];
                    let d = S64_DIM + t_w - t_g;
                    acc_c0[d] -= (gv.c0.to_u64() as i128) * wv;
                    acc_c1[d] -= (gv.c1.to_u64() as i128) * wv;
                }
            }
        }
    }
    let mut out = [Fp64Ext2::ZERO; S64_DIM];
    for d in 0..S64_DIM {
        out[d] = Fp64Ext2::new(Fp64::from_i128(acc_c0[d]), Fp64::from_i128(acc_c1[d]));
    }
    out
}

/// Build `q` (`num_rings * 256` `Fp64Ext2`) such that for ALL `W`,
/// `<q, W> == sum_{k=0}^{63} delta_pows[k] * P_W[k]`.
pub fn transpose_inner_prod_s64(
    g: &[Fp64Ext2],
    num_rings: usize,
    delta_pows: &[Fp64Ext2; S64_DIM],
) -> Vec<Fp64Ext2> {
    let mut q = vec![Fp64Ext2::ZERO; num_rings * RING_DIM_256];
    for ring in 0..num_rings {
        let base = ring * RING_DIM_256;
        for u in 0..S64_STEP {
            let mut g_blk = [Fp64Ext2::ZERO; S64_DIM];
            for t_g in 0..S64_DIM {
                g_blk[t_g] = g[base + u + S64_STEP * t_g];
            }
            for t_w in 0..S64_DIM {
                let mut pos = Ext2DotAcc::new();
                let mut neg = Ext2DotAcc::new();
                for t_g in 0..=t_w {
                    pos.add_mul(delta_pows[t_w - t_g], g_blk[t_g]);
                }
                for t_g in (t_w + 1)..S64_DIM {
                    neg.add_mul(delta_pows[S64_DIM + t_w - t_g], g_blk[t_g]);
                }
                q[base + u + S64_STEP * t_w] = pos.finish() - neg.finish();
            }
        }
    }
    q
}

/// Build `q` (`M1_SCALARS = 32,768` `Fp64Ext2`) such that for ALL `W`,
/// `<q, W> == sum_{r=0..2, i=0..256} weights[r*256 + i] * (A_1 * W)[r][i]`.
pub fn transpose_a1_weights(a1: &[Rq256], weights: &[Fp64Ext2; ROWS_V2]) -> Vec<Fp64Ext2> {
    let mut q = vec![Fp64Ext2::ZERO; M1_SCALARS];
    let off = pq_ring::OFFSET as u128;
    for c in 0..M1_RINGS {
        let base = c * RING_DIM_256;
        let a_r0 = &a1[c].coeffs;
        let a_r1 = &a1[M1_RINGS + c].coeffs;
        let w_r0 = &weights[0..RING_DIM_256];
        let w_r1 = &weights[RING_DIM_256..ROWS_V2];
        for j in 0..RING_DIM_256 {
            let mut p0_lo = 0u128;
            let mut p0_hi = 0u128;
            let mut n0_lo = 0u128;
            let mut n0_hi = 0u128;
            let mut p1_lo = 0u128;
            let mut p1_hi = 0u128;
            let mut n1_lo = 0u128;
            let mut n1_hi = 0u128;
            // i < j -> negative (a[256 + i - j])
            for i in 0..j {
                let idx = RING_DIM_256 + i - j;
                let av0 = a_r0[idx].to_u64() as u128;
                let m00 = (w_r0[i].c0.to_u64() as u128) * av0;
                n0_lo += m00 as u64 as u128;
                n0_hi += m00 >> 64;
                let m01 = (w_r0[i].c1.to_u64() as u128) * av0;
                n1_lo += m01 as u64 as u128;
                n1_hi += m01 >> 64;

                let av1 = a_r1[idx].to_u64() as u128;
                let m10 = (w_r1[i].c0.to_u64() as u128) * av1;
                n0_lo += m10 as u64 as u128;
                n0_hi += m10 >> 64;
                let m11 = (w_r1[i].c1.to_u64() as u128) * av1;
                n1_lo += m11 as u64 as u128;
                n1_hi += m11 >> 64;
            }
            // i >= j -> positive (a[i - j])
            for i in j..RING_DIM_256 {
                let idx = i - j;
                let av0 = a_r0[idx].to_u64() as u128;
                let m00 = (w_r0[i].c0.to_u64() as u128) * av0;
                p0_lo += m00 as u64 as u128;
                p0_hi += m00 >> 64;
                let m01 = (w_r0[i].c1.to_u64() as u128) * av0;
                p1_lo += m01 as u64 as u128;
                p1_hi += m01 >> 64;

                let av1 = a_r1[idx].to_u64() as u128;
                let m10 = (w_r1[i].c0.to_u64() as u128) * av1;
                p0_lo += m10 as u64 as u128;
                p0_hi += m10 >> 64;
                let m11 = (w_r1[i].c1.to_u64() as u128) * av1;
                p1_lo += m11 as u64 as u128;
                p1_hi += m11 >> 64;
            }
            let c0 = Fp64::from_u128(p0_lo + p0_hi * off)
                .sub(Fp64::from_u128(n0_lo + n0_hi * off));
            let c1 = Fp64::from_u128(p1_lo + p1_hi * off)
                .sub(Fp64::from_u128(n1_lo + n1_hi * off));
            q[base + j] = Fp64Ext2::new(c0, c1);
        }
    }
    q
}

/// Fast `Rq256` Karatsuba evaluation of `<beta_weights, (sum_c eq2_ring[c] * A_1[., c]) * eq2_coeff>`
/// replacing `131,072` `Ext2` reductions + `256^2` schoolbook loops with deferred `u128` accumulation + `6` NTTs.
pub fn eval_q2_a1_factored(
    a1: &[Rq256],
    beta_weights: &[Fp64Ext2],
    eq2_ring: &[Fp64Ext2],
    eq2_coeff: &[Fp64Ext2],
) -> Fp64Ext2 {
    debug_assert_eq!(a1.len(), RANK_V2 * M1_RINGS);
    debug_assert_eq!(beta_weights.len(), ROWS_V2);
    debug_assert_eq!(eq2_ring.len(), M1_RINGS);
    debug_assert_eq!(eq2_coeff.len(), RING_DIM_256);

    let mut b0 = [Fp64::ZERO; RING_DIM_256];
    let mut b1 = [Fp64::ZERO; RING_DIM_256];
    for j in 0..RING_DIM_256 {
        b0[j] = eq2_coeff[j].c0;
        b1[j] = eq2_coeff[j].c1;
    }
    let rb0 = Rq256::from_coeffs(b0);
    let rb1 = Rq256::from_coeffs(b1);
    let rbsum = rb0.add(&rb1);

    let off = pq_ring::OFFSET as u128;
    let mut part1 = Fp64Ext2::ZERO;
    for r in 0..RANK_V2 {
        let mut c0_lo = [0u128; RING_DIM_256];
        let mut c0_hi = [0u128; RING_DIM_256];
        let mut c1_lo = [0u128; RING_DIM_256];
        let mut c1_hi = [0u128; RING_DIM_256];
        let a_row = &a1[r * M1_RINGS..(r + 1) * M1_RINGS];
        for c in 0..M1_RINGS {
            let e0 = eq2_ring[c].c0.to_u64() as u128;
            let e1 = eq2_ring[c].c1.to_u64() as u128;
            let ac = &a_row[c].coeffs;
            for j in 0..RING_DIM_256 {
                let av = ac[j].to_u64() as u128;
                let p0 = e0 * av;
                c0_lo[j] += p0 as u64 as u128;
                c0_hi[j] += p0 >> 64;
                let p1 = e1 * av;
                c1_lo[j] += p1 as u64 as u128;
                c1_hi[j] += p1 >> 64;
            }
        }
        let mut a0 = [Fp64::ZERO; RING_DIM_256];
        let mut a1_c = [Fp64::ZERO; RING_DIM_256];
        for j in 0..RING_DIM_256 {
            a0[j] = Fp64::from_u128(c0_lo[j] + c0_hi[j] * off);
            a1_c[j] = Fp64::from_u128(c1_lo[j] + c1_hi[j] * off);
        }
        let ra0 = Rq256::from_coeffs(a0);
        let ra1 = Rq256::from_coeffs(a1_c);
        let p00 = ra0.mul(&rb0);
        let p11 = ra1.mul(&rb1);
        let psum = ra0.add(&ra1).mul(&rbsum);

        let bw = &beta_weights[r * RING_DIM_256..(r + 1) * RING_DIM_256];
        let mut acc = Ext2DotAcc::new();
        for i in 0..RING_DIM_256 {
            let a = p00.coeffs[i];
            let b = p11.coeffs[i];
            let prod = Fp64Ext2::new(a.add(b).add(b), psum.coeffs[i].sub(a).sub(b));
            acc.add_mul(bw[i], prod);
        }
        part1 += acc.finish();
    }
    part1
}

/// Fast factored verifier evaluation of `q2(r2_col) = <transpose_a1(beta) + transpose_s64(eq1_lo, delta1), eq(r2_col)>`
/// in O(M1_RINGS * 256) without materializing `q2` (`32,768` Ext2)!
fn eval_q2_at_r2col_factored(
    a1: &[Rq256],
    beta_weights: &[Fp64Ext2; ROWS_V2],
    delta1_pows: &[Fp64Ext2; S64_DIM],
    r1_lo: &[Fp64Ext2], // 15 vars: [0..7] ring, [7..15] coeff
    r2_col: &[Fp64Ext2], // 15 vars: [0..7] ring, [7..15] coeff
) -> Fp64Ext2 {
    let mut eq2_ring = [Fp64Ext2::ZERO; M1_RINGS];
    let mut eq2_coeff = [Fp64Ext2::ZERO; RING_DIM_256];
    eq_table_into(&r2_col[0..7], &mut eq2_ring);
    eq_table_into(&r2_col[7..15], &mut eq2_coeff);

    let part1 = eval_q2_a1_factored(a1, beta_weights, &eq2_ring, &eq2_coeff);

    // Part 2: <transpose_s64(eq1_ring (x) eq1_coeff, delta1_pows), eq2_ring (x) eq2_coeff>
    //       = <eq1_ring, eq2_ring> * <transpose_s64(eq1_coeff, delta1_pows), eq2_coeff>
    let ring_dot = eval_eq(&r1_lo[0..7], &r2_col[0..7]);
    let mut eq1_coeff = [Fp64Ext2::ZERO; RING_DIM_256];
    eq_table_into(&r1_lo[7..15], &mut eq1_coeff);
    let q_coeff = transpose_inner_prod_s64(&eq1_coeff, 1, delta1_pows);
    let mut coeff_dot = Ext2DotAcc::new();
    for j in 0..RING_DIM_256 {
        coeff_dot.add_mul(q_coeff[j], eq2_coeff[j]);
    }
    part1 + ring_dot * coeff_dot.finish()
}

/// Power-basis expansion `[1, x, x^2, ..., x^{63}]`.
#[inline]
pub fn power_basis_64(x: Fp64Ext2) -> [Fp64Ext2; S64_DIM] {
    let mut out = [Fp64Ext2::ONE; S64_DIM];
    let mut cur = Fp64Ext2::ONE;
    for slot in out.iter_mut().skip(1) {
        cur *= x;
        *slot = cur;
    }
    out
}

/// Build `512`-element `beta_weights` from `8` power-basis seeds `beta1[0..8]` (§2.3).
pub fn expand_beta1_weights(beta1: &[Fp64Ext2; 8]) -> [Fp64Ext2; ROWS_V2] {
    let mut out = [Fp64Ext2::ZERO; ROWS_V2];
    for chunk in 0..8 {
        let pows = power_basis_64(beta1[chunk]);
        out[chunk * S64_DIM..(chunk + 1) * S64_DIM].copy_from_slice(&pows);
    }
    out
}

// ---------- Poseidon2-Q64 FoldTranscriptV2 ----------

/// Algebraic `Poseidon2-Q64` Fiat-Shamir transcript for `pq-fold::v2` (§2.4).
#[derive(Clone, Debug)]
pub struct FoldTranscriptV2 {
    pub sponge: Poseidon2Sponge,
}

/// Degree-1 linear bit-map from `3` canonical `Fp64` limbs (`192` bits LSB-first)
/// to $\rho \in \mathcal{C}_{S_{64}} \subset \{-2, -1, 0, +1, +2\}^{64}$ (`PROTOCOL_CONTRACT_V2.md` §2.2):
/// `bit(k) = (limbs[k / 64].to_u64() >> (k % 64)) & 1`,
/// `rho[t] = bit(3*t) + bit(3*t + 1) + 2 * bit(3*t + 2) - 2`.
#[inline]
pub fn rho_s64_from_limbs(limbs: &[Fp64; S64_CHAL_LIMBS]) -> [i8; S64_DIM] {
    let raw = [limbs[0].to_u64(), limbs[1].to_u64(), limbs[2].to_u64()];
    let bit = |k: usize| -> i8 { ((raw[k >> 6] >> (k & 63)) & 1) as i8 };
    let mut rho = [0i8; S64_DIM];
    for t in 0..S64_DIM {
        let b0 = bit(3 * t);
        let b1 = bit(3 * t + 1);
        let b2 = bit(3 * t + 2);
        rho[t] = b0 + b1 + 2 * b2 - 2;
    }
    rho
}

impl FoldTranscriptV2 {
    pub fn new(
        poseidon2_params: Poseidon2Params,
        circuit_seed: &[u8; 32],
        fold_seed: &[u8; 32],
        pub_inputs: &PublicInputs,
        digests: &SpendPublicDigests,
    ) -> Self {
        let mut sponge = Poseidon2Sponge::new_with_params(poseidon2_params, DOMAIN_FOLD_V2);
        sponge.absorb_bytes_u64_le(circuit_seed);
        sponge.absorb_bytes_u64_le(fold_seed);
        sponge.absorb_bytes_u64_le(&pub_inputs.to_bytes());
        sponge.absorb_bytes_u64_le(&digests.to_bytes());
        Self { sponge }
    }

    pub fn absorb_fp64(&mut self, xs: &[Fp64]) {
        self.sponge.absorb_slice(xs);
    }

    pub fn absorb_ext2(&mut self, x: Fp64Ext2) {
        self.sponge.absorb_ext2(x);
    }

    pub fn absorb_ext2_slice(&mut self, xs: &[Fp64Ext2]) {
        self.sponge.absorb_ext2_slice(xs);
    }

    pub fn squeeze_ext2(&mut self) -> Fp64Ext2 {
        self.sponge.squeeze_ext2()
    }

    pub fn squeeze_ext2_vec(&mut self, n: usize) -> Vec<Fp64Ext2> {
        self.sponge.squeeze_ext2_vec(n)
    }

    /// Deterministically sample `k` challenges in $\mathcal{C}_{S_{64}}$ via the degree-1
    /// linear bit-map over `3` squeezed canonical `Fp64` limbs (`192` bits) per $\rho$ (§2.2):
    /// `rho[t] = b_{3t} + b_{3t+1} + 2 * b_{3t+2} - 2` in `{-2, -1, 0, +1, +2}`.
    pub fn squeeze_rho_s64(&mut self, k: usize) -> Vec<[i8; S64_DIM]> {
        let mut out = Vec::with_capacity(k);
        for _ in 0..k {
            let limbs = [
                self.sponge.squeeze_fp64(),
                self.sponge.squeeze_fp64(),
                self.sponge.squeeze_fp64(),
            ];
            out.push(rho_s64_from_limbs(&limbs));
        }
        out
    }

    pub fn squeeze_h_fold(&mut self) -> [Fp64; 4] {
        self.sponge.squeeze_digest_4()
    }
}

// ---------- Sumcheck Prover & Verifier over FoldTranscriptV2 ----------

fn prove_row_sumcheck_v2(
    mut eq: Vec<Fp64Ext2>,
    mut a: Vec<Fp64Ext2>,
    mut b: Vec<Fp64Ext2>,
    mut c: Vec<Fp64Ext2>,
    num_vars: usize,
    transcript: &mut FoldTranscriptV2,
) -> (Vec<[Fp64Ext2; 3]>, [Fp64Ext2; 3], Vec<Fp64Ext2>) {
    let mut rounds = Vec::with_capacity(num_vars);
    let mut r_chal = Vec::with_capacity(num_vars);
    let inv2 = Fp64::TWO.inv().unwrap();
    let inv6 = Fp64::from_canonical_u64(6).inv().unwrap();
    let three = Fp64::from_canonical_u64(3);

    for _ in 0..num_vars {
        let half = eq.len() / 2;
        let mut p0 = Fp64Ext2::ZERO;
        let mut p1 = Fp64Ext2::ZERO;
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
            p1 += e1 * (a1 * b1 - c1);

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

        let d1 = p1 - p0;
        let d2 = p2 - p0;
        let d3 = p3 - p0;
        let k1 = (d2 - d1.mul_base(Fp64::TWO)).mul_base(inv2);
        let k2 = (d3 - d1.mul_base(three)).mul_base(inv6);
        let coeff3 = k2 - k1;
        let coeff2 = k1 - coeff3.mul_base(three);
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

fn verify_row_sumcheck_v2(
    rounds: &[[Fp64Ext2; 3]],
    final_evals: [Fp64Ext2; 3],
    r1: &[Fp64Ext2],
    transcript: &mut FoldTranscriptV2,
) -> Result<Vec<Fp64Ext2>, FoldError> {
    let num_vars = r1.len();
    if rounds.len() != num_vars {
        return Err(FoldError::SumcheckFailed(1));
    }
    let mut claim = Fp64Ext2::ZERO;
    let mut r_chal = Vec::with_capacity(num_vars);
    for &[c0, c2, c3] in rounds {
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

fn prove_dot_sumcheck_v2(
    mut q: Vec<Fp64Ext2>,
    mut w: Vec<Fp64Ext2>,
    num_vars: usize,
    transcript: &mut FoldTranscriptV2,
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

fn verify_dot_sumcheck_v2(
    rounds: &[[Fp64Ext2; 2]],
    w_eval: Fp64Ext2,
    initial_claim: Fp64Ext2,
    num_vars: usize,
    transcript: &mut FoldTranscriptV2,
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

// ---------- Proof Structure & Prover / Verifier ----------

/// Wave-2 Pure-$R_{p,256}^2$ 2-Level Fold Proof (`PROTOCOL_CONTRACT_V2.md` §2.3 & §3.5).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FoldProofV2 {
    pub digests: SpendPublicDigests,
    /// `4 * 512 = 2,048` `Fp64` (`t^{(1)}_0..3`)
    pub t1: Vec<Fp64>,
    pub r1_row_sc: Vec<[Fp64Ext2; 3]>,
    pub r1_row_evals: [Fp64Ext2; 3],
    pub r1_col_sc: Vec<[Fp64Ext2; 2]>,
    pub r1_col_w_eval: Fp64Ext2,
    /// `4 * 64 - 1 = 255` `Ext2`
    pub p1_coeffs: Vec<Fp64Ext2>,
    /// `8 * 512 = 4,096` `Fp64` (`u_{2,0..7}`)
    pub u2: Vec<Fp64>,
    pub r2_sc: Vec<[Fp64Ext2; 2]>,
    pub r2_w_eval: Fp64Ext2,
    /// `8 * 64 - 1 = 511` `Ext2`
    pub p2_coeffs: Vec<Fp64Ext2>,
}

/// Output of `prove_fold_v2`: fold proof + reduced `(s_i, e_i, u_i)` + linear claim + live `FoldTranscriptV2`.
#[derive(Clone, Debug)]
pub struct FoldProverOutputV2 {
    pub proof: FoldProofV2,
    /// `4,096` signed ints (`16` rings of $R_{p,256}$, `||s_i||_2 <= 28_000`)
    pub s_i_ints: Vec<i64>,
    /// `512` signed ints (`2` rings of $R_{p,256}$, `||e_i||_2 <= 12_000`)
    pub e_i_ints: Vec<i64>,
    /// `u_i = A_0 s_i + e_i in R_{p,256}^2`
    pub u_i: [Rq256; RANK_V2],
    /// `4,096` `Ext2` such that `<g_final, s_i> == v_final`
    pub g_final: Vec<Fp64Ext2>,
    pub v_final: Fp64Ext2,
    /// Live `Poseidon2-Q64` transcript right after squeezing `delta2`
    pub transcript: FoldTranscriptV2,
}

/// Verified skeleton returned by `verify_fold_v2_skeleton`.
#[derive(Clone, Debug)]
pub struct FoldVerifierOutputV2 {
    pub u_i: [Rq256; RANK_V2],
    pub g_final: Vec<Fp64Ext2>,
    pub v_final: Fp64Ext2,
    pub transcript: FoldTranscriptV2,
}

/// Deterministic discrete Gaussian sampler for Level-2 MLWE error $e_{2,b} \sim D_{\mathbb{Z}^{512}, \sigma_{e,2}=16}$
/// (`|e| <= 96`), using `SHAKE256` centered binomial / exact small CDT (zero floating-point).
fn sample_e2_gaussian(seed_32b: &[u8; 32], block_idx: usize) -> Vec<i64> {
    // Exact small discrete Gaussian CDT for sigma = 16, |x| <= 96 (6 * sigma)
    // Using sum of 2 * 512 independent Bernoulli(1/2) centered => exact binomial B(1024, 0.5) - 512 has sigma = 16.0!
    // Wait: B(1024, 0.5) - 512 has variance 1024 * 0.25 = 256 -> sigma = 16.000, sub-Gaussian parameter = 16.0,
    // max magnitude strictly bounded, 100% constant-time popcount over 16 u64 words per scalar!
    // Check tail: P(|B(1024,0.5)-512| > 96) < 2 * exp(-2*96^2/1024) = 2 * exp(-18) < 3e-8!
    let mut h = Shake256::new();
    h.update(b"FLUXE-PQ-E2-MLWE-V2");
    h.update(seed_32b);
    h.update(&(block_idx as u64).to_le_bytes());
    let mut reader = h.finalize_xof();

    let mut out = Vec::with_capacity(M_E_SCALARS);
    let mut buf = [0u8; 128]; // 1024 bits = 128 bytes per scalar
    for _ in 0..M_E_SCALARS {
        loop {
            reader.read(&mut buf);
            let mut ones = 0i64;
            for &b in &buf {
                ones += b.count_ones() as i64;
            }
            let val = ones - 512;
            if val.abs() <= MAX_E2_ABS {
                out.push(val);
                break;
            }
        }
    }
    out
}

/// Run the Wave-2 Pure-$R_{p,256}^2$ 2-Level Fold prover on a binary CCS witness `w` (`131,072` bytes).
///
/// Note: callers may fill unconstrained tail bits `w[122_797..131_072]` with random `{0, 1}` blinding bits
/// (giving `11,155` total random blinding bits across `119_917..131_072`).
pub fn prove_fold_v2(
    circuit_params: &CircuitParams,
    fold_params: &FoldParamsV2,
    pub_inputs: &PublicInputs,
    digests: &SpendPublicDigests,
    w: &[u8],
    error_seed_32b: &[u8; 32],
) -> Result<FoldProverOutputV2, FoldError> {
    if w.len() != CCS_NUM_VARS {
        return Err(FoldError::MalformedProof);
    }
    digests.verify_against_public_inputs(pub_inputs)?;
    let ccs = SpendCcs::build(circuit_params, pub_inputs, digests);
    let (a_vec, b_vec, c_vec) = ccs.eval_and_check_witness(circuit_params, w)?;

    let mut transcript = FoldTranscriptV2::new(
        fold_params.poseidon2.clone(),
        &circuit_params.seed_32b,
        &fold_params.seed_32b,
        pub_inputs,
        digests,
    );

    // 1. Level-1 commitments t^{(1)}_0..3 = A_1 * W_a in R_{p,256}^2
    let w_i64: Vec<i64> = w.iter().map(|&b| b as i64).collect();
    let mut t1 = Vec::with_capacity(K1_BLOCKS * ROWS_V2);
    for a in 0..K1_BLOCKS {
        let blk = &w_i64[a * M1_SCALARS..(a + 1) * M1_SCALARS];
        let comm = fold_params.commit_a1_ints(blk);
        for rq in &comm {
            t1.extend_from_slice(&rq.coeffs);
        }
    }
    transcript.absorb_fp64(&t1);

    // 2. CCS Row-Sumcheck (17 rounds)
    let r1 = transcript.squeeze_ext2_vec(CCS_LOG_VARS);
    let eta = transcript.squeeze_ext2();
    let eq_r1 = eq_table(&r1);
    let (r1_row_sc, r1_row_evals, r_x) =
        prove_row_sumcheck_v2(eq_r1, a_vec, b_vec, c_vec, CCS_LOG_VARS, &mut transcript);

    // 3. CCS Col-Sumcheck (17 rounds)
    let eq_rx = eq_table(&r_x);
    let (q1, _const_eval) = ccs.fold_eval_query(circuit_params, &eq_rx, eta);
    drop(eq_rx);
    let w_ext: Vec<Fp64Ext2> = w
        .iter()
        .map(|&bit| Fp64Ext2::from_base(Fp64::from_canonical_u64(bit as u64)))
        .collect();
    let (r1_col_sc, r1_col_w_eval, r_col) =
        prove_dot_sumcheck_v2(q1, w_ext, CCS_LOG_VARS, &mut transcript);

    // Split r_col = (r1_hi [2 vars], r1_lo [15 vars])
    let (_r1_hi, r1_lo) = r_col.split_at(2);
    let eq1_lo = eq_table(r1_lo); // 32,768
    let mut p1_full = [[Fp64Ext2::ZERO; S64_DIM]; K1_BLOCKS];
    for a in 0..K1_BLOCKS {
        let blk = &w_i64[a * M1_SCALARS..(a + 1) * M1_SCALARS];
        p1_full[a] = compute_inner_prod_poly_s64(&eq1_lo, blk, M1_RINGS);
    }
    let mut p1_coeffs = Vec::with_capacity(K1_BLOCKS * S64_DIM - 1);
    for (a, poly) in p1_full.iter().enumerate() {
        for k in 0..S64_DIM {
            if a == K1_BLOCKS - 1 && k == 0 {
                continue;
            }
            p1_coeffs.push(poly[k]);
        }
    }
    transcript.absorb_ext2_slice(&p1_coeffs);

    // 4. Level-1 Fold -> W^{(1)} (128 rings = 32,768 ints, zero decomposition)
    let rhos1 = transcript.squeeze_rho_s64(K1_BLOCKS);
    let w1_slices: [&[i64]; K1_BLOCKS] = [
        &w_i64[0..M1_SCALARS],
        &w_i64[M1_SCALARS..2 * M1_SCALARS],
        &w_i64[2 * M1_SCALARS..3 * M1_SCALARS],
        &w_i64[3 * M1_SCALARS..4 * M1_SCALARS],
    ];
    let w1_ints = fold_witness_ints_s64(&rhos1, &w1_slices, M1_RINGS);

    // 5. Level-2 MLWE-hiding commitments u_{2,0..7} = A_0 * W^{(1)}_b + e_{2,b}
    let mut e2_blocks: Vec<Vec<i64>> = Vec::with_capacity(K2_BLOCKS);
    let mut u2 = Vec::with_capacity(K2_BLOCKS * ROWS_V2);
    for b in 0..K2_BLOCKS {
        let blk = &w1_ints[b * M_S_SCALARS..(b + 1) * M_S_SCALARS];
        let e2_b = sample_e2_gaussian(error_seed_32b, b);
        let mut comm = fold_params.commit_a0_ints(blk);
        for r in 0..RANK_V2 {
            for j in 0..RING_DIM_256 {
                comm[r].coeffs[j] = comm[r].coeffs[j].add(Fp64::from_i64(e2_b[r * RING_DIM_256 + j]));
            }
            u2.extend_from_slice(&comm[r].coeffs);
        }
        e2_blocks.push(e2_b);
    }
    transcript.absorb_fp64(&u2);

    // 6. Batch Level-1 invariants into Level-2 Dot-Sumcheck (15 rounds)
    let beta1_vec = transcript.squeeze_ext2_vec(8);
    let beta1: [Fp64Ext2; 8] = beta1_vec.try_into().unwrap();
    let delta1 = transcript.squeeze_ext2();
    let beta_weights = expand_beta1_weights(&beta1);
    let delta1_pows = power_basis_64(delta1);

    let q_a1 = transpose_a1_weights(&fold_params.a1, &beta_weights);
    let q_p1 = transpose_inner_prod_s64(&eq1_lo, M1_RINGS, &delta1_pows);
    let mut q2 = Vec::with_capacity(M1_SCALARS);
    for i in 0..M1_SCALARS {
        q2.push(q_a1[i] + q_p1[i]);
    }
    let w1_ext: Vec<Fp64Ext2> = w1_ints
        .iter()
        .map(|&v| Fp64Ext2::from_base(Fp64::from_i64(v)))
        .collect();
    let (r2_sc, r2_w_eval, r2_col) =
        prove_dot_sumcheck_v2(q2, w1_ext, L2_LOG_VARS, &mut transcript);

    // Split r2_col = (r2_hi [3 vars], r2_lo [12 vars])
    let (_r2_hi, r2_lo) = r2_col.split_at(3);
    let eq2_lo = eq_table(r2_lo); // 4,096
    let mut p2_full = [[Fp64Ext2::ZERO; S64_DIM]; K2_BLOCKS];
    for b in 0..K2_BLOCKS {
        let blk = &w1_ints[b * M_S_SCALARS..(b + 1) * M_S_SCALARS];
        p2_full[b] = compute_inner_prod_poly_s64(&eq2_lo, blk, M_S_RINGS);
    }
    let mut p2_coeffs = Vec::with_capacity(K2_BLOCKS * S64_DIM - 1);
    for (b, poly) in p2_full.iter().enumerate() {
        for k in 0..S64_DIM {
            if b == K2_BLOCKS - 1 && k == 0 {
                continue;
            }
            p2_coeffs.push(poly[k]);
        }
    }
    transcript.absorb_ext2_slice(&p2_coeffs);

    // 7. Level-2 Fold -> (s_i, e_i, u_i = A_0 s_i + e_i)
    let rhos2 = transcript.squeeze_rho_s64(K2_BLOCKS);
    let delta2 = transcript.squeeze_ext2();

    let w2_slices: Vec<&[i64]> = (0..K2_BLOCKS)
        .map(|b| &w1_ints[b * M_S_SCALARS..(b + 1) * M_S_SCALARS])
        .collect();
    let e2_slices: Vec<&[i64]> = e2_blocks.iter().map(|v| v.as_slice()).collect();

    let s_i_ints = fold_witness_ints_s64(&rhos2, &w2_slices, M_S_RINGS);
    let e_i_ints = fold_witness_ints_s64(&rhos2, &e2_slices, RANK_V2);

    // Enforce honest L2 caps (PROTOCOL_CONTRACT_V2.md §2.3)
    let s_l2_sq: u128 = s_i_ints.iter().map(|&v| (v as i128 * v as i128) as u128).sum();
    let e_l2_sq: u128 = e_i_ints.iter().map(|&v| (v as i128 * v as i128) as u128).sum();
    if s_l2_sq > B_S_L2_SQ || e_l2_sq > B_E_L2_SQ {
        return Err(FoldError::WitnessNormExceeded);
    }

    let u_i = fold_commitments_s64(&rhos2, &u2);
    let p_star2 = fold_polys_s64(&rhos2, &p2_full);

    let delta2_pows = power_basis_64(delta2);
    let g_final = transpose_inner_prod_s64(&eq2_lo, M_S_RINGS, &delta2_pows);
    let mut v_final = Fp64Ext2::ZERO;
    for k in 0..S64_DIM {
        v_final += delta2_pows[k] * p_star2[k];
    }

    Ok(FoldProverOutputV2 {
        proof: FoldProofV2 {
            digests: *digests,
            t1,
            r1_row_sc,
            r1_row_evals,
            r1_col_sc,
            r1_col_w_eval,
            p1_coeffs,
            u2,
            r2_sc,
            r2_w_eval,
            p2_coeffs,
        },
        s_i_ints,
        e_i_ints,
        u_i,
        g_final,
        v_final,
        transcript,
    })
}

/// Full non-stubbed verifier for `FoldProofV2` (`PROTOCOL_CONTRACT_V2.md` §2.3).
pub fn verify_fold_v2_skeleton(
    circuit_params: &CircuitParams,
    fold_params: &FoldParamsV2,
    pub_inputs: &PublicInputs,
    proof: &FoldProofV2,
) -> Result<FoldVerifierOutputV2, FoldError> {
    proof.digests.verify_against_public_inputs(pub_inputs)?;
    if proof.t1.len() != K1_BLOCKS * ROWS_V2
        || proof.p1_coeffs.len() != K1_BLOCKS * S64_DIM - 1
        || proof.u2.len() != K2_BLOCKS * ROWS_V2
        || proof.p2_coeffs.len() != K2_BLOCKS * S64_DIM - 1
    {
        return Err(FoldError::MalformedProof);
    }

    crate::with_verify_scratch(|scratch| {
        scratch.ensure_merkle_cache(circuit_params);

        let mut transcript = FoldTranscriptV2::new(
            fold_params.poseidon2.clone(),
            &circuit_params.seed_32b,
            &fold_params.seed_32b,
            pub_inputs,
            &proof.digests,
        );

        // 1. Absorb Level-1 commitments
        transcript.absorb_fp64(&proof.t1);

        // 2. Verify CCS Row-Sumcheck
        let r1 = transcript.squeeze_ext2_vec(CCS_LOG_VARS);
        let eta = transcript.squeeze_ext2();
        let r_x = verify_row_sumcheck_v2(&proof.r1_row_sc, proof.r1_row_evals, &r1, &mut transcript)?;

        // 3. Verify CCS Col-Sumcheck using factored SpendCcs eval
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
        let (r_col, col_final_claim) = verify_dot_sumcheck_v2(
            &proof.r1_col_sc,
            proof.r1_col_w_eval,
            v1,
            CCS_LOG_VARS,
            &mut transcript,
        )?;

        let (r_col_hi5, r_col_lo12) = r_col.split_at(5);
        let mut eq_col_hi5 = [Fp64Ext2::ZERO; 32];
        eq_table_into(r_col_hi5, &mut eq_col_hi5);
        eq_table_into(r_col_lo12, &mut scratch.eq_lo);

        // Fill active circuit prefix [0..END_CIRCUIT_VARS]
        let end_vars = layout::END_CIRCUIT_VARS;
        let full_blocks = end_vars / pq_spend_circuit::MACRO_BLOCK_BITS;
        let rem_vars = end_vars % pq_spend_circuit::MACRO_BLOCK_BITS;
        for a in 0..full_blocks {
            let eh = eq_col_hi5[a];
            let dst = &mut scratch.eq_rcol
                [a * pq_spend_circuit::MACRO_BLOCK_BITS..(a + 1) * pq_spend_circuit::MACRO_BLOCK_BITS];
            for (d, &el) in dst.iter_mut().zip(scratch.eq_lo.iter()) {
                *d = eh * el;
            }
        }
        if rem_vars > 0 {
            let eh = eq_col_hi5[full_blocks];
            let dst = &mut scratch.eq_rcol[full_blocks * pq_spend_circuit::MACRO_BLOCK_BITS..end_vars];
            for (d, &el) in dst.iter_mut().zip(scratch.eq_lo[..rem_vars].iter()) {
                *d = eh * el;
            }
        }

        let q1_rcol = eval_spend_ccs_q1_rcol_factored(
            circuit_params,
            r_x_lo,
            r_col_lo12,
            &eq_x_hi,
            &scratch.eq_x_lo,
            &eq_col_hi5,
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

        // Reconstruct P^{(1)}_3[0] from sum_{a=0}^3 eq(r1_hi, a) * P^{(1)}_a[0] == r1_col_w_eval
        let (r1_hi, r1_lo) = r_col.split_at(2);
        let mut eq1_hi = [Fp64Ext2::ZERO; K1_BLOCKS];
        eq_table_into(r1_hi, &mut eq1_hi);

        transcript.absorb_ext2_slice(&proof.p1_coeffs);
        let mut p1_full = [[Fp64Ext2::ZERO; S64_DIM]; K1_BLOCKS];
        let mut pos = 0usize;
        let mut partial = Fp64Ext2::ZERO;
        for a in 0..K1_BLOCKS {
            for k in 0..S64_DIM {
                if a == K1_BLOCKS - 1 && k == 0 {
                    continue;
                }
                p1_full[a][k] = proof.p1_coeffs[pos];
                pos += 1;
            }
            if a < K1_BLOCKS - 1 {
                partial += eq1_hi[a] * p1_full[a][0];
            }
        }
        let last_inv = eq1_hi[K1_BLOCKS - 1].inv().ok_or(FoldError::EvalClaimFailed)?;
        p1_full[K1_BLOCKS - 1][0] = (proof.r1_col_w_eval - partial) * last_inv;

        // 4. Level-1 Fold
        let rhos1 = transcript.squeeze_rho_s64(K1_BLOCKS);
        let t_star1 = fold_commitments_s64(&rhos1, &proof.t1);
        let p_star1 = fold_polys_s64(&rhos1, &p1_full);

        // 5. Absorb Level-2 commitments
        transcript.absorb_fp64(&proof.u2);

        // 6. Verify Level-2 Dot-Sumcheck (15 rounds) with factored q2(r2_col)
        let beta1_vec = transcript.squeeze_ext2_vec(8);
        let beta1: [Fp64Ext2; 8] = beta1_vec.try_into().unwrap();
        let delta1 = transcript.squeeze_ext2();
        let beta_weights = expand_beta1_weights(&beta1);
        let delta1_pows = power_basis_64(delta1);

        let mut v2 = Fp64Ext2::ZERO;
        for r in 0..RANK_V2 {
            for j in 0..RING_DIM_256 {
                v2 += beta_weights[r * RING_DIM_256 + j].mul_base(t_star1[r].coeffs[j]);
            }
        }
        for k in 0..S64_DIM {
            v2 += delta1_pows[k] * p_star1[k];
        }

        let (r2_col, r2_final_claim) = verify_dot_sumcheck_v2(
            &proof.r2_sc,
            proof.r2_w_eval,
            v2,
            L2_LOG_VARS,
            &mut transcript,
        )?;

        let q2_r2col = eval_q2_at_r2col_factored(
            &fold_params.a1,
            &beta_weights,
            &delta1_pows,
            r1_lo,
            &r2_col,
        );
        if r2_final_claim != q2_r2col * proof.r2_w_eval {
            return Err(FoldError::SumcheckFailed(5));
        }

        // Reconstruct P^{(2)}_7[0]
        let (r2_hi, r2_lo) = r2_col.split_at(3);
        let mut eq2_hi = [Fp64Ext2::ZERO; K2_BLOCKS];
        eq_table_into(r2_hi, &mut eq2_hi);

        transcript.absorb_ext2_slice(&proof.p2_coeffs);
        let mut p2_full = [[Fp64Ext2::ZERO; S64_DIM]; K2_BLOCKS];
        let mut pos2 = 0usize;
        let mut partial2 = Fp64Ext2::ZERO;
        for b in 0..K2_BLOCKS {
            for k in 0..S64_DIM {
                if b == K2_BLOCKS - 1 && k == 0 {
                    continue;
                }
                p2_full[b][k] = proof.p2_coeffs[pos2];
                pos2 += 1;
            }
            if b < K2_BLOCKS - 1 {
                partial2 += eq2_hi[b] * p2_full[b][0];
            }
        }
        let last2_inv = eq2_hi[K2_BLOCKS - 1].inv().ok_or(FoldError::EvalClaimFailed)?;
        p2_full[K2_BLOCKS - 1][0] = (proof.r2_w_eval - partial2) * last2_inv;

        // 7. Level-2 Fold -> u_i, g_final, v_final
        let rhos2 = transcript.squeeze_rho_s64(K2_BLOCKS);
        let delta2 = transcript.squeeze_ext2();

        let u_i = fold_commitments_s64(&rhos2, &proof.u2);
        let p_star2 = fold_polys_s64(&rhos2, &p2_full);

        let mut eq2_ring = [Fp64Ext2::ZERO; M_S_RINGS];
        let mut eq2_tg = [Fp64Ext2::ZERO; S64_DIM];
        let mut eq2_u = [Fp64Ext2::ZERO; S64_STEP];
        eq_table_into(&r2_lo[0..4], &mut eq2_ring);
        eq_table_into(&r2_lo[4..10], &mut eq2_tg);
        eq_table_into(&r2_lo[10..12], &mut eq2_u);

        let delta2_pows = power_basis_64(delta2);
        let mut q_tg = [Fp64Ext2::ZERO; S64_DIM];
        for t_w in 0..S64_DIM {
            let mut pos_acc = Ext2DotAcc::new();
            let mut neg_acc = Ext2DotAcc::new();
            for t_g in 0..=t_w {
                pos_acc.add_mul(delta2_pows[t_w - t_g], eq2_tg[t_g]);
            }
            for t_g in (t_w + 1)..S64_DIM {
                neg_acc.add_mul(delta2_pows[S64_DIM + t_w - t_g], eq2_tg[t_g]);
            }
            q_tg[t_w] = pos_acc.finish() - neg_acc.finish();
        }
        let mut g_base = [Fp64Ext2::ZERO; RING_DIM_256];
        for t_w in 0..S64_DIM {
            let qt = q_tg[t_w];
            for u in 0..S64_STEP {
                g_base[u + S64_STEP * t_w] = eq2_u[u] * qt;
            }
        }
        let mut g_final = vec![Fp64Ext2::ZERO; M_S_RINGS * RING_DIM_256];
        for ring in 0..M_S_RINGS {
            let er = eq2_ring[ring];
            let dst = &mut g_final[ring * RING_DIM_256..(ring + 1) * RING_DIM_256];
            for j in 0..RING_DIM_256 {
                dst[j] = er * g_base[j];
            }
        }
        let mut v_final = Fp64Ext2::ZERO;
        for k in 0..S64_DIM {
            v_final += delta2_pows[k] * p_star2[k];
        }

        Ok(FoldVerifierOutputV2 {
            u_i,
            g_final,
            v_final,
            transcript,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use pq_spend_circuit::{MerklePath, NoteWitness, SpendWitness, build_ccs_witness};
    use pq_wire::DUMMY_NOOP_PUB;

    fn sample_spend_v2(params: &CircuitParams) -> SpendWitness {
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
        let mut p0_sibs = [[Fp64::ZERO; 14]; 32];
        let mut p1_sibs = [[Fp64::ZERO; 14]; 32];
        let mut cur0 = cm0;
        let mut cur1 = cm1;
        for lvl in 0..31 {
            p0_sibs[lvl] = [Fp64::from_u64((lvl + 10) as u64); 14];
            p1_sibs[lvl] = [Fp64::from_u64((lvl + 50) as u64); 14];
            cur0 = params.ajtai_merkle_compress(&cur0, &p0_sibs[lvl]);
            cur1 = params.ajtai_merkle_compress(&p1_sibs[lvl], &cur1);
        }
        p0_sibs[31] = cur1;
        p1_sibs[31] = cur0;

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
                    siblings: p0_sibs.to_vec(),
                    dir_bits: [0u8; 32],
                },
                MerklePath {
                    siblings: p1_sibs.to_vec(),
                    dir_bits: [1u8; 32],
                },
            ],
            fee: 10,
        }
    }

    #[test]
    fn trap2_s64_embedding_and_r256_commutativity() {
        let fold_params = FoldParamsV2::from_seed([0x5Au8; 32]);
        let mut tr = FoldTranscriptV2::new(
            fold_params.poseidon2.clone(),
            &[1u8; 32],
            &[2u8; 32],
            &DUMMY_NOOP_PUB,
            &SpendPublicDigests::default(),
        );
        let rhos = tr.squeeze_rho_s64(2);
        let rho = rhos[0];
        for &v in &rho {
            assert!((-2..=2).contains(&v));
        }
        // Verify exact linear bit-map on all 8 three-bit patterns
        let all_zero = rho_s64_from_limbs(&[Fp64::ZERO; 3]);
        assert!(all_zero.iter().all(|&v| v == -2));
        let all_ones = rho_s64_from_limbs(&[Fp64::from_canonical_u64(u64::MAX - 59); 3]);
        assert_eq!(all_ones[63], 2);
        let pat = rho_s64_from_limbs(&[Fp64::from_u64(0b111_110_101_100_011_010_001_000), Fp64::ZERO, Fp64::ZERO]);
        assert_eq!(&pat[0..8], &[-2, -1, -1, 0, 0, 1, 1, 2]);

        // Verify mul_s64_rq256 matches full Rq256::mul(&embed_s64_in_rq256(rho), x)
        let rho_rq = embed_s64_in_rq256(&rho);
        let x = fold_params.a0[0];
        assert_eq!(mul_s64_rq256(&rho, &x), rho_rq.mul(&x));

        // Verify A_0 * (rho * s) == rho * (A_0 * s) and Delta_z0 * (rho * s) == rho * (Delta_z0 * s)
        let s_ints: Vec<i64> = (0..M_S_SCALARS).map(|i| ((i as i64 * 17) % 50) - 25).collect();
        let rho_s_ints = fold_witness_ints_s64(&[rho], &[&s_ints], M_S_RINGS);
        let lhs = fold_params.commit_a0_ints(&rho_s_ints);
        let a0_s = fold_params.commit_a0_ints(&s_ints);
        let rhs = [mul_s64_rq256(&rho, &a0_s[0]), mul_s64_rq256(&rho, &a0_s[1])];
        assert_eq!(lhs, rhs, "Trap #2 A_0 commutativity violated");

        // Arbitrary Delta_z0 in R_{p,256} commutes with rho in S_64 and A_0
        let mut dz0_arr = [0i64; RING_DIM_256];
        for i in 0..RING_DIM_256 {
            dz0_arr[i] = ((i as i64 * 7) % 63) - 31;
        }
        let dz0 = Rq256::from_i64_slice(&dz0_arr);
        assert_eq!(
            dz0.mul(&mul_s64_rq256(&rho, &a0_s[0])),
            mul_s64_rq256(&rho, &dz0.mul(&a0_s[0]))
        );
    }

    #[test]
    fn fold_v2_roundtrip_valid_dummy_and_tamper_rejection() {
        let circuit_params = CircuitParams::from_seed([0xA5u8; 32]);
        let fold_params = FoldParamsV2::from_seed([0x5Au8; 32]);

        let spend = sample_spend_v2(&circuit_params);
        let (pub_inputs, _) = spend.compute_public_inputs(&circuit_params).unwrap();
        let (mut w, digests) =
            build_ccs_witness(&spend, &circuit_params, &pub_inputs, &[0x12u8; 32]).unwrap();
        // Fill unconstrained tail 122,797..131,072 with random blinding bits
        let mut h = Shake256::new();
        h.update(b"TEST-TAIL-BLIND");
        let mut r = h.finalize_xof();
        let mut tail_bytes = vec![0u8; (CCS_NUM_VARS - layout::NUM_BINARY_VARS).div_ceil(8)];
        r.read(&mut tail_bytes);
        for (idx, slot) in w[layout::NUM_BINARY_VARS..CCS_NUM_VARS].iter_mut().enumerate() {
            *slot = (tail_bytes[idx >> 3] >> (idx & 7)) & 1;
        }

        let t0 = std::time::Instant::now();
        let out = prove_fold_v2(
            &circuit_params,
            &fold_params,
            &pub_inputs,
            &digests,
            &w,
            &[0x33u8; 32],
        )
        .unwrap();
        let prove_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = std::time::Instant::now();
        let v_out =
            verify_fold_v2_skeleton(&circuit_params, &fold_params, &pub_inputs, &out.proof)
                .unwrap();
        let verify_ms = t1.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(v_out.u_i, out.u_i);
        assert_eq!(v_out.v_final, out.v_final);
        assert_eq!(v_out.g_final, out.g_final);
        assert_eq!(v_out.transcript.sponge.state, out.transcript.sponge.state);

        // Verify <g_final, s_i> == v_final
        let mut lhs = Fp64Ext2::ZERO;
        for (&g, &sv) in v_out.g_final.iter().zip(out.s_i_ints.iter()) {
            lhs += g.mul_base(Fp64::from_i64(sv));
        }
        assert_eq!(lhs, v_out.v_final);

        // Verify u_i == A_0 * s_i + e_i
        let a0_s = fold_params.commit_a0_ints(&out.s_i_ints);
        for r in 0..RANK_V2 {
            let mut expected = a0_s[r];
            for j in 0..RING_DIM_256 {
                expected.coeffs[j] =
                    expected.coeffs[j].add(Fp64::from_i64(out.e_i_ints[r * RING_DIM_256 + j]));
            }
            assert_eq!(out.u_i[r], expected);
        }

        let s_l2 = (out.s_i_ints.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()).sqrt();
        let e_l2 = (out.e_i_ints.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()).sqrt();
        std::println!(
            "FoldV2 valid spend: prove={prove_ms:.1} ms, verify={verify_ms:.1} ms, ||s_i||_2={s_l2:.1} (<=28000), ||e_i||_2={e_l2:.1} (<=12000)"
        );

        // DUMMY_NOOP_PUB roundtrip
        let dummy = SpendWitness::dummy_noop();
        let (dummy_w, dummy_digests) =
            build_ccs_witness(&dummy, &circuit_params, &DUMMY_NOOP_PUB, &[0x44u8; 32]).unwrap();
        let dummy_out = prove_fold_v2(
            &circuit_params,
            &fold_params,
            &DUMMY_NOOP_PUB,
            &dummy_digests,
            &dummy_w,
            &[0x55u8; 32],
        )
        .unwrap();
        let dummy_v = verify_fold_v2_skeleton(
            &circuit_params,
            &fold_params,
            &DUMMY_NOOP_PUB,
            &dummy_out.proof,
        )
        .unwrap();
        assert_eq!(dummy_v.u_i, dummy_out.u_i);
        assert_eq!(dummy_v.v_final, dummy_out.v_final);

        // Adversarial tamper rejection
        let mut bad_t1 = out.proof.clone();
        bad_t1.t1[0] = bad_t1.t1[0].add(Fp64::ONE);
        assert!(verify_fold_v2_skeleton(&circuit_params, &fold_params, &pub_inputs, &bad_t1).is_err());

        let mut bad_r2 = out.proof.clone();
        bad_r2.r2_sc[0][0] += Fp64Ext2::ONE;
        assert!(verify_fold_v2_skeleton(&circuit_params, &fold_params, &pub_inputs, &bad_r2).is_err());
    }
}
