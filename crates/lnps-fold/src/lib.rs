//! `lnps-fold`: Pure-$R_{p,256}^2$ 2-Level Fold over `Poseidon2-Q64` (`t=24, rate=20, cap=4`)
//! with 2-level causal parallel bulk pre-hash.
//!
//! - Level 1: `K1 = 4` blocks x `128` rings -> `W^{(1)}` (`128` rings = `32,768` scalars).
//! - Level 2: `K2 = 8` blocks x `16` rings + fresh MLWE error $e_{2,b} \sim D_{\mathbb{Z}^{512}, 16}$
//!   -> `(s_i, e_i, u_i = A_0 s_i + e_i)` (`16` rings = `4,096` scalars).
//! - Split `r2_col` (`15` vars) = `(r2_hi [3 vars], r2_lo [12 vars])`.
//! - Causal `Poseidon2-Q64` transcript (`t=24, rate=20, cap=4, R_F=8, R_P=42, x^3`) with 2-level
//!   parallel bulk pre-hash (`489` L0 leaves, `100` L1 internals, `80` sequential sponge perms).

#![cfg_attr(not(feature = "std"), no_std)]


#[cfg(all(test, not(target_arch = "wasm32")))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;
use lnps_ring::{Fp64, Fp64Ext2, RING_DIM_256, Rq256, Rq256LimbNtt, ShortNtt256};
use lnps_spend_circuit::{
    CCS_LOG_VARS, CCS_NUM_CONS, CCS_NUM_VARS, CircuitError, CircuitParams, HASH_BITS,
    HASH_FP_ELEMS, MACRO_BLOCK_BITS, MERKLE_DEPTH, MERKLE_INPUT_BITS, NK_BITS, NOTE_RHO_BITS,
    NOTE_TOTAL_BITS, PRF_INPUT_BITS, SpendCcs, SpendPublicDigests, layout,
};
use lnps_wire::PublicInputs;
pub use lnps_wire::poseidon2::{
    DOMAIN_TAG_P1, DOMAIN_TAG_P2, DOMAIN_TAG_T1, DOMAIN_TAG_TAIL, DOMAIN_TAG_U2,
    FOLD_TRANSCRIPT_SEQUENTIAL_PERMS, PREHASH_P1_L0, PREHASH_P1_L1, PREHASH_P1_L1_SCALARS,
    PREHASH_P1_SCALARS, PREHASH_P2_L0, PREHASH_P2_L1, PREHASH_P2_L1_SCALARS, PREHASH_P2_SCALARS,
    PREHASH_T1_L0, PREHASH_T1_L1, PREHASH_T1_L1_SCALARS, PREHASH_T1_SCALARS, PREHASH_TAIL_L0,
    PREHASH_TAIL_L1, PREHASH_TAIL_L1_SCALARS, PREHASH_TAIL_SCALARS, PREHASH_TOTAL_L0,
    PREHASH_TOTAL_L1, PREHASH_U2_L0, PREHASH_U2_L1, PREHASH_U2_L1_SCALARS, PREHASH_U2_SCALARS,
    Poseidon2Params, Poseidon2Sponge, poseidon2_tree_prehash, poseidon2_tree_prehash_levels,
    poseidon2_tree_prehash_with_params,
};
use lnps_wire::shake256::Shake256;

pub const RANK: usize = 2;
pub const ROWS: usize = RANK * RING_DIM_256; // 512

pub const K1_BLOCKS: usize = 4;
pub const M1_RINGS: usize = 128;
pub const M1_SCALARS: usize = M1_RINGS * RING_DIM_256; // 32,768
pub const L2_LOG_VARS: usize = 15;
pub const R2_HI_VARS: usize = 3; // log2(K2_BLOCKS)
pub const R2_LO_VARS: usize = 12; // log2(M_S_SCALARS)

pub const K2_BLOCKS: usize = 8;
pub const M_S_RINGS: usize = 16;
pub const M_S_SCALARS: usize = M_S_RINGS * RING_DIM_256; // 4,096
pub const M_E_SCALARS: usize = RANK * RING_DIM_256; // 512

pub const S64_DIM: usize = 64;
pub const S64_STEP: usize = RING_DIM_256 / S64_DIM; // 4 (Y = X^4)
pub const S64_CHAL_LIMBS: usize = 3;

pub const SIGMA_E2: u64 = 16;
pub const MAX_E2_ABS: i64 = 96;
pub const B_S_L2_SQ: u128 = 28_000u128 * 28_000u128;
pub const B_E_L2_SQ: u128 = 12_000u128 * 12_000u128;

pub const DOMAIN_A1: &[u8] = b"LNPS-FOLD-A1";
pub const DOMAIN_A0: &[u8] = b"LNPS-FOLD-A0";
pub const DOMAIN_FOLD: &[u8] = b"LNPS-P2-T24-X3";
pub const DOMAIN_E2: &[u8] = b"LNPS-FOLD-E2-MLWE";

pub const SPEND_CCS_NUM_EXPLICIT: usize = 1297;
const REG1_FULL_BLOCKS: usize = layout::NUM_BINARY_VARS / MACRO_BLOCK_BITS; // 29
const REG1_REM_BITS: usize = layout::NUM_BINARY_VARS % MACRO_BLOCK_BITS; // 4013
const REG1_TAIL_BITS: usize = MACRO_BLOCK_BITS - REG1_REM_BITS; // 83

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

/// Public matrices `A_1` ($R_{p,256}^{2 \times 128}$) and `A_0` ($R_{p,256}^{2 \times 16}$)
/// with precomputed 32-bit limb NTT caches for fast SIMD commitments.
#[derive(Clone, Debug)]
pub struct FoldParams {
    pub seed_32b: [u8; 32],
    /// Row-major `2 * 128 = 256` `Rq256` rings
    pub a1: Vec<Rq256>,
    pub a1_ntt: Vec<Rq256LimbNtt>,
    /// Row-major `2 * 16 = 32` `Rq256` rings
    pub a0: Vec<Rq256>,
    pub a0_ntt: Vec<Rq256LimbNtt>,
    pub poseidon2: Poseidon2Params,
}

fn expand_rq256_matrix(
    domain: &[u8],
    seed_32b: &[u8; 32],
    count: usize,
) -> (Vec<Rq256>, Vec<Rq256LimbNtt>) {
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

impl FoldParams {
    pub fn from_seed(seed_32b: [u8; 32]) -> Self {
        let (a1, a1_ntt) = expand_rq256_matrix(DOMAIN_A1, &seed_32b, RANK * M1_RINGS);
        let (a0, a0_ntt) = expand_rq256_matrix(DOMAIN_A0, &seed_32b, RANK * M_S_RINGS);
        Self {
            seed_32b,
            a1,
            a1_ntt,
            a0,
            a0_ntt,
            poseidon2: Poseidon2Params::new(),
        }
    }

    pub fn commit_a1_ints(&self, w_ints: &[i64]) -> [Rq256; RANK] {
        debug_assert_eq!(w_ints.len(), M1_SCALARS);
        commit_matrix_ntt(&self.a1_ntt, M1_RINGS, w_ints)
    }

    pub fn commit_a0_ints(&self, w_ints: &[i64]) -> [Rq256; RANK] {
        debug_assert_eq!(w_ints.len(), M_S_SCALARS);
        commit_matrix_ntt(&self.a0_ntt, M_S_RINGS, w_ints)
    }
}

fn commit_matrix_ntt(a_ntt: &[Rq256LimbNtt], cols: usize, w_ints: &[i64]) -> [Rq256; RANK] {
    let mut w_ntts = Vec::with_capacity(cols);
    for c in 0..cols {
        w_ntts.push(ShortNtt256::from_i64_slice(
            &w_ints[c * RING_DIM_256..(c + 1) * RING_DIM_256],
        ));
    }
    [
        Rq256LimbNtt::dot_short(&a_ntt[0..cols], &w_ntts),
        Rq256LimbNtt::dot_short(&a_ntt[cols..2 * cols], &w_ntts),
    ]
}

// ---------- Multilinear Evaluation Helpers ----------

/// In-place multilinear equality evaluation table `eq(r, .)` into `out` (`out.len() == 2^{r.len()}`).
/// Convention: `r[0]` is MSB (`x_0`), `r[k-1]` is LSB (`x_{k-1}`).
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

// ---------- Deferred Ext2 Accumulator ----------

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
        let off = lnps_ring::OFFSET as u128;
        Fp64Ext2::new(
            Fp64::from_u128(self.c0_lo + self.c0_hi * off),
            Fp64::from_u128(self.c1_lo + self.c1_hi * off),
        )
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

/// Multiply an `Rq256` element by $\rho(X^4) \in S_{64} \subset R_{p,256}$.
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
            for i in 0..j {
                let mut v = x.coeffs[u + S64_STEP * (S64_DIM + i - j)];
                if abs_r == 2 {
                    v = v.double();
                }
                let dst = u + S64_STEP * i;
                out[dst] = if is_neg { out[dst].add(v) } else { out[dst].sub(v) };
            }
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
pub fn fold_commitments_s64(rhos: &[[i8; S64_DIM]], u_flat: &[Fp64]) -> [Rq256; RANK] {
    debug_assert_eq!(u_flat.len(), rhos.len() * ROWS);
    let mut acc = [Rq256::ZERO; RANK];
    for (idx, rho) in rhos.iter().enumerate() {
        let base = idx * ROWS;
        for r in 0..RANK {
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
pub fn fold_polys_s64(
    rhos: &[[i8; S64_DIM]],
    polys: &[[Fp64Ext2; S64_DIM]],
) -> [Fp64Ext2; S64_DIM] {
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
pub fn transpose_a1_weights(a1: &[Rq256], weights: &[Fp64Ext2; ROWS]) -> Vec<Fp64Ext2> {
    let mut q = vec![Fp64Ext2::ZERO; M1_SCALARS];
    let off = lnps_ring::OFFSET as u128;
    for c in 0..M1_RINGS {
        let base = c * RING_DIM_256;
        let a_r0 = &a1[c].coeffs;
        let a_r1 = &a1[M1_RINGS + c].coeffs;
        let w_r0 = &weights[0..RING_DIM_256];
        let w_r1 = &weights[RING_DIM_256..ROWS];
        for j in 0..RING_DIM_256 {
            let mut p0_lo = 0u128;
            let mut p0_hi = 0u128;
            let mut n0_lo = 0u128;
            let mut n0_hi = 0u128;
            let mut p1_lo = 0u128;
            let mut p1_hi = 0u128;
            let mut n1_lo = 0u128;
            let mut n1_hi = 0u128;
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

/// Fast `Rq256` Karatsuba evaluation of `<beta_weights, (sum_c eq2_ring[c] * A_1[., c]) * eq2_coeff>`.
pub fn eval_q2_a1_factored(
    a1: &[Rq256],
    beta_weights: &[Fp64Ext2],
    eq2_ring: &[Fp64Ext2],
    eq2_coeff: &[Fp64Ext2],
) -> Fp64Ext2 {
    debug_assert_eq!(a1.len(), RANK * M1_RINGS);
    debug_assert_eq!(beta_weights.len(), ROWS);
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

    let off = lnps_ring::OFFSET as u128;
    let mut part1 = Fp64Ext2::ZERO;
    for r in 0..RANK {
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

fn eval_q2_at_r2col_factored(
    a1: &[Rq256],
    beta_weights: &[Fp64Ext2; ROWS],
    delta1_pows: &[Fp64Ext2; S64_DIM],
    r1_lo: &[Fp64Ext2],
    r2_col: &[Fp64Ext2],
) -> Fp64Ext2 {
    let mut eq2_ring = [Fp64Ext2::ZERO; M1_RINGS];
    let mut eq2_coeff = [Fp64Ext2::ZERO; RING_DIM_256];
    eq_table_into(&r2_col[0..7], &mut eq2_ring);
    eq_table_into(&r2_col[7..15], &mut eq2_coeff);

    let part1 = eval_q2_a1_factored(a1, beta_weights, &eq2_ring, &eq2_coeff);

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

/// Build `512`-element `beta_weights` from `8` power-basis seeds `beta1[0..8]`.
pub fn expand_beta1_weights(beta1: &[Fp64Ext2; 8]) -> [Fp64Ext2; ROWS] {
    let mut out = [Fp64Ext2::ZERO; ROWS];
    for chunk in 0..8 {
        let pows = power_basis_64(beta1[chunk]);
        out[chunk * S64_DIM..(chunk + 1) * S64_DIM].copy_from_slice(&pows);
    }
    out
}

/// Degree-1 linear bit-map from `3` canonical `Fp64` limbs (`192` bits LSB-first)
/// to $\rho \in \mathcal{C}_{S_{64}} \subset \{-2, -1, 0, +1, +2\}^{64}$:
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

// ---------- Poseidon2-Q64 FoldTranscript ----------

#[derive(Clone, Debug)]
pub struct FoldTranscript {
    pub sponge: Poseidon2Sponge,
}

impl FoldTranscript {
    pub fn new(
        poseidon2_params: Poseidon2Params,
        circuit_seed: &[u8; 32],
        fold_seed: &[u8; 32],
        pub_inputs: &PublicInputs,
        digests: &SpendPublicDigests,
    ) -> Self {
        let mut sponge = Poseidon2Sponge::new_with_params(poseidon2_params, DOMAIN_FOLD);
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

    /// 2-Level parallel Poseidon2 bulk pre-hash of `data` (`Fp64`) under `domain_tag`,
    /// then absorb the `4 * L1` Level-1 internal digest scalars into the sequential sponge.
    pub fn absorb_tree_fp64(&mut self, domain_tag: u64, data: &[Fp64]) {
        let l1 = poseidon2_tree_prehash_with_params(domain_tag, data, self.sponge.params());
        self.sponge.absorb_slice(&l1);
    }

    /// Flatten `Fp64Ext2` slice as `[c0, c1, ...]` and absorb via 2-level parallel bulk pre-hash.
    pub fn absorb_tree_ext2(&mut self, domain_tag: u64, data: &[Fp64Ext2]) {
        let mut flat = Vec::with_capacity(data.len() * 2);
        for x in data {
            flat.push(x.c0);
            flat.push(x.c1);
        }
        self.absorb_tree_fp64(domain_tag, &flat);
    }

    pub fn squeeze_ext2(&mut self) -> Fp64Ext2 {
        self.sponge.squeeze_ext2()
    }

    pub fn squeeze_ext2_vec(&mut self, n: usize) -> Vec<Fp64Ext2> {
        self.sponge.squeeze_ext2_vec(n)
    }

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

    /// Squeeze `4` canonical `Fp64` challenge seed limbs directly from `FoldTranscript`.
    pub fn squeeze_seed_c_limbs(&mut self) -> [Fp64; 4] {
        self.sponge.squeeze_digest_4()
    }

    #[inline]
    pub fn perm_count(&self) -> usize {
        self.sponge.perm_count
    }
}

// ---------- Sumchecks over FoldTranscript ----------

fn prove_row_sumcheck(
    mut eq: Vec<Fp64Ext2>,
    mut a: Vec<Fp64Ext2>,
    mut b: Vec<Fp64Ext2>,
    mut c: Vec<Fp64Ext2>,
    num_vars: usize,
    transcript: &mut FoldTranscript,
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
            let (eq0, eq1) = (eq[i], eq[i + half]);
            let (a0, a1) = (a[i], a[i + half]);
            let (b0, b1) = (b[i], b[i + half]);
            let (c0, c1) = (c[i], c[i + half]);

            p0 += eq0 * (a0 * b0 - c0);
            p1 += eq1 * (a1 * b1 - c1);

            let eq_2 = eq1 + eq1 - eq0;
            let a_2 = a1 + a1 - a0;
            let b_2 = b1 + b1 - b0;
            let c_2 = c1 + c1 - c0;
            p2 += eq_2 * (a_2 * b_2 - c_2);

            let eq_3 = eq_2 + eq1 - eq0;
            let a_3 = a_2 + a1 - a0;
            let b_3 = b_2 + b1 - b0;
            let c_3 = c_2 + c1 - c0;
            p3 += eq_3 * (a_3 * b_3 - c_3);
        }

        let d0 = p0;
        let c3 = (p3 - p2.mul_base(three) + p1.mul_base(three) - p0).mul_base(inv6);
        let c2 = (p2 - p1 - p1 + p0).mul_base(inv2) - c3.mul_base(three);

        rounds.push([d0, c2, c3]);
        transcript.absorb_ext2_slice(&[d0, c2, c3]);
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

    let evals = [a[0], b[0], c[0]];
    transcript.absorb_ext2_slice(&evals);
    (rounds, evals, r_chal)
}

fn verify_row_sumcheck(
    rounds: &[[Fp64Ext2; 3]],
    evals: [Fp64Ext2; 3],
    r1: &[Fp64Ext2],
    transcript: &mut FoldTranscript,
) -> Result<Vec<Fp64Ext2>, FoldError> {
    if rounds.len() != r1.len() {
        return Err(FoldError::MalformedProof);
    }
    let mut claim = Fp64Ext2::ZERO;
    let mut r_chal = Vec::with_capacity(rounds.len());
    for &[c0, c2, c3] in rounds {
        let c1 = claim - c0 - c0 - c2 - c3;
        transcript.absorb_ext2_slice(&[c0, c2, c3]);
        let r = transcript.squeeze_ext2();
        r_chal.push(r);
        claim = c0 + r * (c1 + r * (c2 + r * c3));
    }
    transcript.absorb_ext2_slice(&evals);
    let eq_val = eval_eq(r1, &r_chal);
    if claim != eq_val * (evals[0] * evals[1] - evals[2]) {
        return Err(FoldError::SumcheckFailed(1));
    }
    Ok(r_chal)
}

fn prove_dot_sumcheck(
    mut q: Vec<Fp64Ext2>,
    mut w: Vec<Fp64Ext2>,
    num_vars: usize,
    transcript: &mut FoldTranscript,
) -> (Vec<[Fp64Ext2; 2]>, Fp64Ext2, Vec<Fp64Ext2>) {
    let mut rounds = Vec::with_capacity(num_vars);
    let mut r_chal = Vec::with_capacity(num_vars);
    let inv2 = Fp64::TWO.inv().unwrap();

    for _ in 0..num_vars {
        let half = q.len() / 2;
        let mut p0 = Fp64Ext2::ZERO;
        let mut p1 = Fp64Ext2::ZERO;
        let mut p2 = Fp64Ext2::ZERO;
        for i in 0..half {
            let (q0, q1) = (q[i], q[i + half]);
            let (w0, w1) = (w[i], w[i + half]);
            p0 += q0 * w0;
            p1 += q1 * w1;
            let q_2 = q1 + q1 - q0;
            let w_2 = w1 + w1 - w0;
            p2 += q_2 * w_2;
        }
        let c0 = p0;
        let c2 = (p2 - p1 - p1 + p0).mul_base(inv2);
        rounds.push([c0, c2]);
        transcript.absorb_ext2_slice(&[c0, c2]);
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
        return Err(FoldError::MalformedProof);
    }
    let mut claim = initial_claim;
    let mut r_chal = Vec::with_capacity(num_vars);
    for &[c0, c2] in rounds {
        let c1 = claim - c0 - c0 - c2;
        transcript.absorb_ext2_slice(&[c0, c2]);
        let r = transcript.squeeze_ext2();
        r_chal.push(r);
        claim = c0 + r * (c1 + r * c2);
    }
    transcript.absorb_ext2(w_eval);
    Ok((r_chal, claim))
}

// ---------- Factored SpendCcs Verifier Evaluators ----------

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
    let off = lnps_ring::OFFSET as u128;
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
            let off = lnps_ring::OFFSET as u128;
            Fp64::from_u128(h0 + (h1 << 32) + off * h2 + off * (h3 << 32))
        }

        (
            hsum_reduce(s0_0, s1_0, s2_0, s3_0),
            hsum_reduce(s0_1, s1_1, s2_1, s3_1),
        )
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
    let off = lnps_ring::OFFSET as u128;
    Fp64Ext2::new(
        Fp64::from_u128(c0_lo + c0_hi * off),
        Fp64::from_u128(c1_lo + c1_hi * off),
    )
}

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
    let off = lnps_ring::OFFSET as u128;
    Fp64Ext2::new(
        Fp64::from_u128(c0_lo + c0_hi * off),
        Fp64::from_u128(c1_lo + c1_hi * off),
    )
}

#[inline]
fn dot_ext2_pow2_4(vals: &[Fp64Ext2]) -> Fp64Ext2 {
    let t = vals[3] + vals[3] + vals[2];
    let t = t + t + vals[1];
    t + t + vals[0]
}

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

fn eval_spend_ccs_const_factored(
    pub_inputs: &PublicInputs,
    digests: &SpendPublicDigests,
    eq_x_hi: &[Fp64Ext2; 32],
    eq_x_lo: &[Fp64Ext2],
    eq_rx_reg2: &[Fp64Ext2; SPEND_CCS_NUM_EXPLICIT],
    eta: Fp64Ext2,
    eta2: Fp64Ext2,
) -> Fp64Ext2 {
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
            * dot_ext2_pow2_64(
                &eq_rcol[layout::OFF_ROOT + r * 64..layout::OFF_ROOT + (r + 1) * 64],
            );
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
/// `eq_rcol` and transposed Merkle cache.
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
        let full_blocks = end_vars / MACRO_BLOCK_BITS;
        let rem_vars = end_vars % MACRO_BLOCK_BITS;
        for a in 0..full_blocks {
            let eh = eq_col_hi5[a];
            let eh_sum = eh.c0.add(eh.c1);
            let dst = &mut scratch.eq_rcol[a * MACRO_BLOCK_BITS..(a + 1) * MACRO_BLOCK_BITS];
            for (d, &el) in dst.iter_mut().zip(eq_col_lo12.iter()) {
                let t0 = eh.c0.mul(el.c0);
                let t1 = eh.c1.mul(el.c1);
                *d = Fp64Ext2::new(
                    t0.add(t1.double()),
                    eh_sum.mul(el.c0.add(el.c1)).sub(t0).sub(t1),
                );
            }
        }
        if rem_vars > 0 {
            let eh = eq_col_hi5[full_blocks];
            let eh_sum = eh.c0.add(eh.c1);
            let dst = &mut scratch.eq_rcol[full_blocks * MACRO_BLOCK_BITS..end_vars];
            for (d, &el) in dst.iter_mut().zip(eq_col_lo12[..rem_vars].iter()) {
                let t0 = eh.c0.mul(el.c0);
                let t1 = eh.c1.mul(el.c1);
                *d = Fp64Ext2::new(
                    t0.add(t1.double()),
                    eh_sum.mul(el.c0.add(el.c1)).sub(t0).sub(t1),
                );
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

#[allow(clippy::too_many_arguments)]
fn eval_spend_ccs_q1_rcol_factored(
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
    let lo_dot = eval_eq(r_x_lo, r_col_lo);
    let mut hi_dot = Fp64Ext2::ZERO;
    for a in 0..REG1_FULL_BLOCKS {
        hi_dot += eq_x_hi[a] * eq_col_hi[a];
    }
    let mut tail_dot = Fp64Ext2::ZERO;
    for b in REG1_REM_BITS..MACRO_BLOCK_BITS {
        tail_dot += eq_x_lo[b] * eq_col_lo[b];
    }
    let reg1_sum = hi_dot * lo_dot
        + (eq_x_hi[REG1_FULL_BLOCKS] * eq_col_hi[REG1_FULL_BLOCKS]) * (lo_dot - tail_dot);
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

struct MerkleAvxSplit {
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

struct FoldVerifyScratch {
    eq_x_lo: Vec<Fp64Ext2>,
    eq_rcol: Vec<Fp64Ext2>,
    eq_lo: Vec<Fp64Ext2>,
    cached_circuit_seed: [u8; 32],
    has_merkle_cache: bool,
    a_merkle_l_t: Vec<[u64; HASH_FP_ELEMS]>,
    a_merkle_r_t: Vec<[u64; HASH_FP_ELEMS]>,
    merkle_avx: MerkleAvxSplit,
}

impl FoldVerifyScratch {
    fn new() -> Self {
        Self {
            eq_x_lo: vec![Fp64Ext2::ZERO; MACRO_BLOCK_BITS],
            eq_rcol: vec![Fp64Ext2::ZERO; CCS_NUM_VARS],
            eq_lo: vec![Fp64Ext2::ZERO; MACRO_BLOCK_BITS],
            cached_circuit_seed: [0u8; 32],
            has_merkle_cache: false,
            a_merkle_l_t: vec![[0u64; HASH_FP_ELEMS]; HASH_BITS],
            a_merkle_r_t: vec![[0u64; HASH_FP_ELEMS]; HASH_BITS],
            merkle_avx: MerkleAvxSplit::new(),
        }
    }

    fn ensure_merkle_cache(&mut self, circuit_params: &CircuitParams) {
        if self.has_merkle_cache && self.cached_circuit_seed == circuit_params.seed_32b {
            return;
        }
        for r in 0..HASH_FP_ELEMS {
            let row =
                &circuit_params.a_merkle[r * MERKLE_INPUT_BITS..(r + 1) * MERKLE_INPUT_BITS];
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

fn with_verify_scratch<R>(f: impl FnOnce(&mut FoldVerifyScratch) -> R) -> R {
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

// ---------- Canonical 2-Level Fold Proof, Prover & Verifier ----------

#[derive(Clone, Debug)]
pub struct FoldProof {
    pub digests: SpendPublicDigests,
    pub t1: Vec<Fp64>,
    pub r1_row_sc: Vec<[Fp64Ext2; 3]>,
    pub r1_row_evals: [Fp64Ext2; 3],
    pub r1_col_sc: Vec<[Fp64Ext2; 2]>,
    pub r1_col_w_eval: Fp64Ext2,
    pub p1_coeffs: Vec<Fp64Ext2>,
    pub u2: Vec<Fp64>,
    pub r2_sc: Vec<[Fp64Ext2; 2]>,
    pub r2_w_eval: Fp64Ext2,
    pub p2_coeffs: Vec<Fp64Ext2>,
}

#[derive(Clone, Debug)]
pub struct FoldProverOutput {
    pub proof: FoldProof,
    pub s_i_ints: Vec<i64>,
    pub e_i_ints: Vec<i64>,
    pub u_i: [Rq256; RANK],
    pub g_final: Vec<Fp64Ext2>,
    pub v_final: Fp64Ext2,
    pub transcript: FoldTranscript,
}

#[derive(Clone, Debug)]
pub struct FoldVerifierOutput {
    pub u_i: [Rq256; RANK],
    pub g_final: Vec<Fp64Ext2>,
    pub v_final: Fp64Ext2,
    pub transcript: FoldTranscript,
}

/// Factored fold verifier output returning `(u_i, v_final, transcript, eq2_ring, g_base)`
/// where `g_final[ring * 256 + j] == eq2_ring[ring] * g_base[j]`.
pub struct FoldVerifierOutputFactored {
    pub u_i: [Rq256; RANK],
    pub v_final: Fp64Ext2,
    pub transcript: FoldTranscript,
    pub eq2_ring: [Fp64Ext2; M_S_RINGS],
    pub g_base: [Fp64Ext2; RING_DIM_256],
}

fn sample_e2_gaussian(seed_32b: &[u8; 32], block_idx: usize) -> Vec<i64> {
    let mut h = Shake256::new();
    h.update(DOMAIN_E2);
    h.update(seed_32b);
    h.update(&(block_idx as u64).to_le_bytes());
    let mut reader = h.finalize_xof();

    let mut out = Vec::with_capacity(M_E_SCALARS);
    let mut buf = [0u8; 128];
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

pub fn prove_fold(
    circuit_params: &CircuitParams,
    fold_params: &FoldParams,
    pub_inputs: &PublicInputs,
    digests: &SpendPublicDigests,
    w: &[u8],
    error_seed_32b: &[u8; 32],
) -> Result<FoldProverOutput, FoldError> {
    if w.len() != CCS_NUM_VARS {
        return Err(FoldError::MalformedProof);
    }
    digests.verify_against_public_inputs(pub_inputs)?;
    let ccs = SpendCcs::build(circuit_params, pub_inputs, digests);
    let (a_vec, b_vec, c_vec) = ccs.eval_and_check_witness(circuit_params, w)?;

    let mut transcript = FoldTranscript::new(
        fold_params.poseidon2.clone(),
        &circuit_params.seed_32b,
        &fold_params.seed_32b,
        pub_inputs,
        digests,
    );

    // 1. Level-1 commitments t^{(1)}_0..3
    let w_i64: Vec<i64> = w.iter().map(|&b| b as i64).collect();
    let mut t1 = Vec::with_capacity(K1_BLOCKS * ROWS);
    for a in 0..K1_BLOCKS {
        let blk = &w_i64[a * M1_SCALARS..(a + 1) * M1_SCALARS];
        let comm = fold_params.commit_a1_ints(blk);
        for rq in &comm {
            t1.extend_from_slice(&rq.coeffs);
        }
    }
    transcript.absorb_tree_fp64(DOMAIN_TAG_T1, &t1);

    // 2. CCS Row-Sumcheck (17 rounds)
    let r1 = transcript.squeeze_ext2_vec(CCS_LOG_VARS);
    let eta = transcript.squeeze_ext2();
    let eq_r1 = eq_table(&r1);
    let (r1_row_sc, r1_row_evals, r_x) =
        prove_row_sumcheck(eq_r1, a_vec, b_vec, c_vec, CCS_LOG_VARS, &mut transcript);

    // 3. CCS Col-Sumcheck (17 rounds)
    let eq_rx = eq_table(&r_x);
    let (q1, _const_eval) = ccs.fold_eval_query(circuit_params, &eq_rx, eta);
    drop(eq_rx);
    let w_ext: Vec<Fp64Ext2> = w
        .iter()
        .map(|&bit| Fp64Ext2::from_base(Fp64::from_canonical_u64(bit as u64)))
        .collect();
    let (r1_col_sc, r1_col_w_eval, r_col) =
        prove_dot_sumcheck(q1, w_ext, CCS_LOG_VARS, &mut transcript);

    let (_r1_hi, r1_lo) = r_col.split_at(2);
    let eq1_lo = eq_table(r1_lo);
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
    transcript.absorb_tree_ext2(DOMAIN_TAG_P1, &p1_coeffs);

    // 4. Level-1 Fold -> W^{(1)} (128 rings = K2 (8) * M_S_RINGS (16))
    let rhos1 = transcript.squeeze_rho_s64(K1_BLOCKS);
    let w1_slices: [&[i64]; K1_BLOCKS] = [
        &w_i64[0..M1_SCALARS],
        &w_i64[M1_SCALARS..2 * M1_SCALARS],
        &w_i64[2 * M1_SCALARS..3 * M1_SCALARS],
        &w_i64[3 * M1_SCALARS..4 * M1_SCALARS],
    ];
    let w1_ints = fold_witness_ints_s64(&rhos1, &w1_slices, M1_RINGS);

    // 5. Level-2 MLWE commitments u_{2,0..7} = A_0 * W^{(1)}_b + e_{2,b} (K2 = 8)
    let mut e2_blocks: Vec<Vec<i64>> = Vec::with_capacity(K2_BLOCKS);
    let mut u2 = Vec::with_capacity(K2_BLOCKS * ROWS);
    for b in 0..K2_BLOCKS {
        let blk = &w1_ints[b * M_S_SCALARS..(b + 1) * M_S_SCALARS];
        let e2_b = sample_e2_gaussian(error_seed_32b, b);
        let mut comm = fold_params.commit_a0_ints(blk);
        for r in 0..RANK {
            for j in 0..RING_DIM_256 {
                comm[r].coeffs[j] =
                    comm[r].coeffs[j].add(Fp64::from_i64(e2_b[r * RING_DIM_256 + j]));
            }
            u2.extend_from_slice(&comm[r].coeffs);
        }
        e2_blocks.push(e2_b);
    }
    transcript.absorb_tree_fp64(DOMAIN_TAG_U2, &u2);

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
        prove_dot_sumcheck(q2, w1_ext, L2_LOG_VARS, &mut transcript);

    // Split r2_col = (r2_hi [3 vars], r2_lo [12 vars])
    let (_r2_hi, r2_lo) = r2_col.split_at(R2_HI_VARS);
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
    transcript.absorb_tree_ext2(DOMAIN_TAG_P2, &p2_coeffs);

    // 7. Level-2 Fold -> (s_i, e_i, u_i)
    let rhos2 = transcript.squeeze_rho_s64(K2_BLOCKS);
    let delta2 = transcript.squeeze_ext2();

    let w2_slices: Vec<&[i64]> = (0..K2_BLOCKS)
        .map(|b| &w1_ints[b * M_S_SCALARS..(b + 1) * M_S_SCALARS])
        .collect();
    let e2_slices: Vec<&[i64]> = e2_blocks.iter().map(|v| v.as_slice()).collect();

    let s_i_ints = fold_witness_ints_s64(&rhos2, &w2_slices, M_S_RINGS);
    let e_i_ints = fold_witness_ints_s64(&rhos2, &e2_slices, RANK);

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

    Ok(FoldProverOutput {
        proof: FoldProof {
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

pub fn verify_fold_skeleton_factored(
    circuit_params: &CircuitParams,
    fold_params: &FoldParams,
    pub_inputs: &PublicInputs,
    proof: &FoldProof,
) -> Result<FoldVerifierOutputFactored, FoldError> {
    proof.digests.verify_against_public_inputs(pub_inputs)?;
    if proof.t1.len() != K1_BLOCKS * ROWS
        || proof.p1_coeffs.len() != K1_BLOCKS * S64_DIM - 1
        || proof.u2.len() != K2_BLOCKS * ROWS
        || proof.p2_coeffs.len() != K2_BLOCKS * S64_DIM - 1
    {
        return Err(FoldError::MalformedProof);
    }

    with_verify_scratch(|scratch| {
        scratch.ensure_merkle_cache(circuit_params);

        let mut transcript = FoldTranscript::new(
            fold_params.poseidon2.clone(),
            &circuit_params.seed_32b,
            &fold_params.seed_32b,
            pub_inputs,
            &proof.digests,
        );

        transcript.absorb_tree_fp64(DOMAIN_TAG_T1, &proof.t1);

        let r1 = transcript.squeeze_ext2_vec(CCS_LOG_VARS);
        let eta = transcript.squeeze_ext2();
        let r_x = verify_row_sumcheck(&proof.r1_row_sc, proof.r1_row_evals, &r1, &mut transcript)?;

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

        let (r_col_hi5, r_col_lo12) = r_col.split_at(5);
        let mut eq_col_hi5 = [Fp64Ext2::ZERO; 32];
        eq_table_into(r_col_hi5, &mut eq_col_hi5);
        eq_table_into(r_col_lo12, &mut scratch.eq_lo);

        let end_vars = layout::END_CIRCUIT_VARS;
        let full_blocks = end_vars / MACRO_BLOCK_BITS;
        let rem_vars = end_vars % MACRO_BLOCK_BITS;
        for a in 0..full_blocks {
            let eh = eq_col_hi5[a];
            let dst = &mut scratch.eq_rcol[a * MACRO_BLOCK_BITS..(a + 1) * MACRO_BLOCK_BITS];
            for (d, &el) in dst.iter_mut().zip(scratch.eq_lo.iter()) {
                *d = eh * el;
            }
        }
        if rem_vars > 0 {
            let eh = eq_col_hi5[full_blocks];
            let dst = &mut scratch.eq_rcol[full_blocks * MACRO_BLOCK_BITS..end_vars];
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

        let (r1_hi, r1_lo) = r_col.split_at(2);
        let mut eq1_hi = [Fp64Ext2::ZERO; K1_BLOCKS];
        eq_table_into(r1_hi, &mut eq1_hi);

        transcript.absorb_tree_ext2(DOMAIN_TAG_P1, &proof.p1_coeffs);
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

        let rhos1 = transcript.squeeze_rho_s64(K1_BLOCKS);
        let t_star1 = fold_commitments_s64(&rhos1, &proof.t1);
        let p_star1 = fold_polys_s64(&rhos1, &p1_full);

        transcript.absorb_tree_fp64(DOMAIN_TAG_U2, &proof.u2);

        let beta1_vec = transcript.squeeze_ext2_vec(8);
        let beta1: [Fp64Ext2; 8] = beta1_vec.try_into().unwrap();
        let delta1 = transcript.squeeze_ext2();
        let beta_weights = expand_beta1_weights(&beta1);
        let delta1_pows = power_basis_64(delta1);

        let mut v2 = Fp64Ext2::ZERO;
        for r in 0..RANK {
            for j in 0..RING_DIM_256 {
                v2 += beta_weights[r * RING_DIM_256 + j].mul_base(t_star1[r].coeffs[j]);
            }
        }
        for k in 0..S64_DIM {
            v2 += delta1_pows[k] * p_star1[k];
        }

        let (r2_col, r2_final_claim) = verify_dot_sumcheck(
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

        let (r2_hi, r2_lo) = r2_col.split_at(R2_HI_VARS);
        let mut eq2_hi = [Fp64Ext2::ZERO; K2_BLOCKS];
        eq_table_into(r2_hi, &mut eq2_hi);

        transcript.absorb_tree_ext2(DOMAIN_TAG_P2, &proof.p2_coeffs);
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
        let mut v_final = Fp64Ext2::ZERO;
        for k in 0..S64_DIM {
            v_final += delta2_pows[k] * p_star2[k];
        }

        Ok(FoldVerifierOutputFactored {
            u_i,
            v_final,
            transcript,
            eq2_ring,
            g_base,
        })
    })
}

pub fn verify_fold_skeleton(
    circuit_params: &CircuitParams,
    fold_params: &FoldParams,
    pub_inputs: &PublicInputs,
    proof: &FoldProof,
) -> Result<FoldVerifierOutput, FoldError> {
    let f = verify_fold_skeleton_factored(circuit_params, fold_params, pub_inputs, proof)?;
    let mut g_final = vec![Fp64Ext2::ZERO; M_S_RINGS * RING_DIM_256];
    for ring in 0..M_S_RINGS {
        let er = f.eq2_ring[ring];
        let dst = &mut g_final[ring * RING_DIM_256..(ring + 1) * RING_DIM_256];
        for j in 0..RING_DIM_256 {
            dst[j] = er * f.g_base[j];
        }
    }
    Ok(FoldVerifierOutput {
        u_i: f.u_i,
        g_final,
        v_final: f.v_final,
        transcript: f.transcript,
    })
}

/// Alias for [`verify_fold_skeleton`].
pub fn verify_fold(
    circuit_params: &CircuitParams,
    fold_params: &FoldParams,
    pub_inputs: &PublicInputs,
    proof: &FoldProof,
) -> Result<FoldVerifierOutput, FoldError> {
    verify_fold_skeleton(circuit_params, fold_params, pub_inputs, proof)
}

const _: usize = CCS_NUM_CONS + CCS_NUM_VARS;

#[cfg(test)]
mod tests {
    use super::*;
    use lnps_spend_circuit::{MerklePath, NoteWitness, SpendWitness, build_ccs_witness};

    fn dummy_valid_spend(
        seed_byte: u8,
    ) -> (CircuitParams, PublicInputs, SpendPublicDigests, Vec<u8>) {
        let circuit_params = CircuitParams::from_seed([seed_byte; 32]);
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
        let cm0 = circuit_params.ajtai_note_commit(&in0);
        let cm1 = circuit_params.ajtai_note_commit(&in1);
        let mut p0_sibs = [[Fp64::ZERO; 14]; 32];
        let mut p1_sibs = [[Fp64::ZERO; 14]; 32];
        let mut cur0 = cm0;
        let mut cur1 = cm1;
        for lvl in 0..31 {
            p0_sibs[lvl] = [Fp64::from_u64((lvl + 10) as u64); 14];
            p1_sibs[lvl] = [Fp64::from_u64((lvl + 50) as u64); 14];
            cur0 = circuit_params.ajtai_merkle_compress(&cur0, &p0_sibs[lvl]);
            cur1 = circuit_params.ajtai_merkle_compress(&p1_sibs[lvl], &cur1);
        }
        p0_sibs[31] = cur1;
        p1_sibs[31] = cur0;

        let spend = SpendWitness {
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
        };
        let (pub_inputs, _) = spend.compute_public_inputs(&circuit_params).unwrap();
        let (w, digests) =
            build_ccs_witness(&spend, &circuit_params, &pub_inputs, &[seed_byte; 32]).unwrap();
        (circuit_params, pub_inputs, digests, w)
    }

    #[test]
    fn fold_roundtrip_norms_and_linear_relation() {
        let (cp, pub_inputs, digests, w) = dummy_valid_spend(0x42);
        let fp = FoldParams::from_seed([0x99; 32]);
        let out = prove_fold(&cp, &fp, &pub_inputs, &digests, &w, &[0x77; 32]).unwrap();
        assert_eq!(out.s_i_ints.len(), M_S_SCALARS);
        assert_eq!(out.e_i_ints.len(), M_E_SCALARS);
        assert_eq!(out.g_final.len(), M_S_SCALARS);

        // Verify A_0 * s_i + e_i == u_i
        let a0_s = fp.commit_a0_ints(&out.s_i_ints);
        for r in 0..RANK {
            for j in 0..RING_DIM_256 {
                let expected = a0_s[r].coeffs[j]
                    .add(Fp64::from_i64(out.e_i_ints[r * RING_DIM_256 + j]));
                assert_eq!(expected, out.u_i[r].coeffs[j]);
            }
        }
        // Verify <g_final, s_i> == v_final
        let mut dot = Fp64Ext2::ZERO;
        for (g, &s) in out.g_final.iter().zip(out.s_i_ints.iter()) {
            dot += g.mul_base(Fp64::from_i64(s));
        }
        assert_eq!(dot, out.v_final);

        // Verify skeleton & exact sequential sponge permutation count before tail
        let ver = verify_fold(&cp, &fp, &pub_inputs, &out.proof).unwrap();
        assert_eq!(ver.u_i, out.u_i);
        assert_eq!(ver.g_final, out.g_final);
        assert_eq!(ver.v_final, out.v_final);
        assert_eq!(ver.transcript.perm_count(), 75);
        assert_eq!(out.transcript.perm_count(), 75);

        // Tamper tests across pre-hashed arrays
        let mut bad_t1 = out.proof.clone();
        bad_t1.t1[0] = bad_t1.t1[0].add(Fp64::ONE);
        assert!(verify_fold(&cp, &fp, &pub_inputs, &bad_t1).is_err());

        let mut bad_p1 = out.proof.clone();
        bad_p1.p1_coeffs[0].c0 = bad_p1.p1_coeffs[0].c0.add(Fp64::ONE);
        assert!(verify_fold(&cp, &fp, &pub_inputs, &bad_p1).is_err());

        let mut bad_u2 = out.proof.clone();
        bad_u2.u2[0] = bad_u2.u2[0].add(Fp64::ONE);
        assert!(verify_fold(&cp, &fp, &pub_inputs, &bad_u2).is_err());

        let mut bad_p2 = out.proof.clone();
        bad_p2.p2_coeffs[0].c1 = bad_p2.p2_coeffs[0].c1.add(Fp64::ONE);
        let ver_bad_p2 = verify_fold(&cp, &fp, &pub_inputs, &bad_p2).unwrap();
        assert_ne!(ver_bad_p2.u_i, out.u_i);
        assert_ne!(ver_bad_p2.v_final, out.v_final);
        assert_ne!(ver_bad_p2.g_final, out.g_final);
    }
}
