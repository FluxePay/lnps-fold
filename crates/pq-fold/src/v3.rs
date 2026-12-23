//! Wave-3 Pure-$R_{p,256}^2$ 2-Level Fold (`pq-fold::v3`):
//! - Level 1: `K1 = 4` blocks x `128` rings -> `W^{(1)}` (`128` rings = `32,768` scalars).
//! - Level 2: `K2 = 4` blocks x `32` rings + fresh MLWE error $e_{2,b} \sim D_{\mathbb{Z}^{512}, 16}$
//!   -> `(s_i, e_i, u_i = A_0 s_i + e_i)` (`32` rings = `8,192` scalars).
//! - Split `r2_col` (`15` vars) = `(r2_hi [2 vars], r2_lo [13 vars])`.
//! - `Poseidon2-Q64 V3` transcript (`t=24, rate=20, cap=4, R_F=8, R_P=22, x^5`, domain `b"FLUXE-PQ-P2-V3-T24"`).

use alloc::vec;
use alloc::vec::Vec;
use pq_ring::{Fp64, Fp64Ext2, RING_DIM_256, Rq256, Rq256LimbNtt, ShortNtt256};
use pq_spend_circuit::{
    CCS_LOG_VARS, CCS_NUM_VARS, CircuitParams, SpendCcs, SpendPublicDigests, layout,
};
use pq_wire::PublicInputs;
use pq_wire::poseidon2::{Poseidon2V3Params, Poseidon2V3Sponge};
use pq_wire::shake256::Shake256;

use crate::{
    Ext2DotAcc, FoldError, SPEND_CCS_NUM_EXPLICIT, eq_table, eq_table_into, eval_eq,
    eval_spend_ccs_const_factored, eval_spend_ccs_q1_rcol_factored, fill_eq_rx_reg2,
};

pub const RANK_V3: usize = 2;
pub const ROWS_V3: usize = RANK_V3 * RING_DIM_256; // 512

pub const K1_BLOCKS_V3: usize = 4;
pub const M1_RINGS_V3: usize = 128;
pub const M1_SCALARS_V3: usize = M1_RINGS_V3 * RING_DIM_256; // 32,768
pub const L2_LOG_VARS_V3: usize = 15;
pub const R2_HI_VARS_V3: usize = 2; // log2(K2_BLOCKS_V3)
pub const R2_LO_VARS_V3: usize = 13; // log2(M_S_SCALARS_V3)

pub const K2_BLOCKS_V3: usize = 4;
pub const M_S_RINGS_V3: usize = 32;
pub const M_S_SCALARS_V3: usize = M_S_RINGS_V3 * RING_DIM_256; // 8,192
pub const M_E_SCALARS_V3: usize = RANK_V3 * RING_DIM_256; // 512

pub const S64_DIM: usize = 64;
pub const S64_STEP: usize = RING_DIM_256 / S64_DIM; // 4
pub const S64_CHAL_LIMBS: usize = 3;

pub const SIGMA_E2_V3: u64 = 16;
pub const MAX_E2_ABS_V3: i64 = 96;
pub const B_S_L2_SQ_V3: u128 = 28_000u128 * 28_000u128;
pub const B_E_L2_SQ_V3: u128 = 12_000u128 * 12_000u128;

pub const DOMAIN_A1_V3: &[u8] = b"FLUXE-PQ-A1-V3";
pub const DOMAIN_A0_V3: &[u8] = b"FLUXE-PQ-A0-V3";
pub const DOMAIN_FOLD_V3: &[u8] = b"FLUXE-PQ-P2-V3-T24";
pub const DOMAIN_E2_V3: &[u8] = b"FLUXE-PQ-E2-MLWE-V3";

#[derive(Clone, Debug)]
pub struct FoldParamsV3 {
    pub seed_32b: [u8; 32],
    /// Row-major `2 * 128 = 256` `Rq256` rings
    pub a1: Vec<Rq256>,
    pub a1_ntt: Vec<Rq256LimbNtt>,
    /// Row-major `2 * 32 = 64` `Rq256` rings
    pub a0: Vec<Rq256>,
    pub a0_ntt: Vec<Rq256LimbNtt>,
    pub poseidon2: Poseidon2V3Params,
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

impl FoldParamsV3 {
    pub fn from_seed(seed_32b: [u8; 32]) -> Self {
        let (a1, a1_ntt) = expand_rq256_matrix(DOMAIN_A1_V3, &seed_32b, RANK_V3 * M1_RINGS_V3);
        let (a0, a0_ntt) = expand_rq256_matrix(DOMAIN_A0_V3, &seed_32b, RANK_V3 * M_S_RINGS_V3);
        Self {
            seed_32b,
            a1,
            a1_ntt,
            a0,
            a0_ntt,
            poseidon2: Poseidon2V3Params::new(),
        }
    }

    pub fn commit_a1_ints(&self, w_ints: &[i64]) -> [Rq256; RANK_V3] {
        debug_assert_eq!(w_ints.len(), M1_SCALARS_V3);
        commit_matrix_ntt(&self.a1_ntt, M1_RINGS_V3, w_ints)
    }

    pub fn commit_a0_ints(&self, w_ints: &[i64]) -> [Rq256; RANK_V3] {
        debug_assert_eq!(w_ints.len(), M_S_SCALARS_V3);
        commit_matrix_ntt(&self.a0_ntt, M_S_RINGS_V3, w_ints)
    }
}

fn commit_matrix_ntt(a_ntt: &[Rq256LimbNtt], cols: usize, w_ints: &[i64]) -> [Rq256; RANK_V3] {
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

pub use crate::v2::{
    compute_inner_prod_poly_s64, expand_beta1_weights, fold_polys_s64, fold_witness_ints_s64,
    mul_s64_rq256, power_basis_64, rho_s64_from_limbs, transpose_a1_weights,
    transpose_inner_prod_s64,
};

#[inline]
pub fn eval_q2_a1_factored_v3(
    a1: &[Rq256],
    beta_weights: &[Fp64Ext2],
    eq2_ring: &[Fp64Ext2],
    eq2_coeff: &[Fp64Ext2],
) -> Fp64Ext2 {
    crate::v2::eval_q2_a1_factored(a1, beta_weights, eq2_ring, eq2_coeff)
}

fn eval_q2_at_r2col_factored_v3(
    a1: &[Rq256],
    beta_weights: &[Fp64Ext2; ROWS_V3],
    delta1_pows: &[Fp64Ext2; S64_DIM],
    r1_lo: &[Fp64Ext2],
    r2_col: &[Fp64Ext2],
) -> Fp64Ext2 {
    let mut eq2_ring = [Fp64Ext2::ZERO; M1_RINGS_V3];
    let mut eq2_coeff = [Fp64Ext2::ZERO; RING_DIM_256];
    eq_table_into(&r2_col[0..7], &mut eq2_ring);
    eq_table_into(&r2_col[7..15], &mut eq2_coeff);

    let part1 = eval_q2_a1_factored_v3(a1, beta_weights, &eq2_ring, &eq2_coeff);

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

pub fn fold_commitments_s64(rhos: &[[i8; S64_DIM]], comms_flat: &[Fp64]) -> [Rq256; RANK_V3] {
    crate::v2::fold_commitments_s64(rhos, comms_flat)
}

// ---------- Poseidon2-Q64 V3 FoldTranscriptV3 ----------

#[derive(Clone, Debug)]
pub struct FoldTranscriptV3 {
    pub sponge: Poseidon2V3Sponge,
}

impl FoldTranscriptV3 {
    pub fn new(
        poseidon2_params: Poseidon2V3Params,
        circuit_seed: &[u8; 32],
        fold_seed: &[u8; 32],
        pub_inputs: &PublicInputs,
        digests: &SpendPublicDigests,
    ) -> Self {
        let mut sponge = Poseidon2V3Sponge::new_with_params(poseidon2_params, DOMAIN_FOLD_V3);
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

// ---------- Sumchecks over FoldTranscriptV3 ----------

fn prove_row_sumcheck_v3(
    mut eq: Vec<Fp64Ext2>,
    mut a: Vec<Fp64Ext2>,
    mut b: Vec<Fp64Ext2>,
    mut c: Vec<Fp64Ext2>,
    num_vars: usize,
    transcript: &mut FoldTranscriptV3,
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

fn verify_row_sumcheck_v3(
    rounds: &[[Fp64Ext2; 3]],
    evals: [Fp64Ext2; 3],
    r1: &[Fp64Ext2],
    transcript: &mut FoldTranscriptV3,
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

fn prove_dot_sumcheck_v3(
    mut q: Vec<Fp64Ext2>,
    mut w: Vec<Fp64Ext2>,
    num_vars: usize,
    transcript: &mut FoldTranscriptV3,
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

fn verify_dot_sumcheck_v3(
    rounds: &[[Fp64Ext2; 2]],
    w_eval: Fp64Ext2,
    initial_claim: Fp64Ext2,
    num_vars: usize,
    transcript: &mut FoldTranscriptV3,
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

#[derive(Clone, Debug)]
pub struct FoldProofV3 {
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
pub struct FoldProverOutputV3 {
    pub proof: FoldProofV3,
    pub s_i_ints: Vec<i64>,
    pub e_i_ints: Vec<i64>,
    pub u_i: [Rq256; RANK_V3],
    pub g_final: Vec<Fp64Ext2>,
    pub v_final: Fp64Ext2,
    pub transcript: FoldTranscriptV3,
}

#[derive(Clone, Debug)]
pub struct FoldVerifierOutputV3 {
    pub u_i: [Rq256; RANK_V3],
    pub g_final: Vec<Fp64Ext2>,
    pub v_final: Fp64Ext2,
    pub transcript: FoldTranscriptV3,
}

fn sample_e2_gaussian_v3(seed_32b: &[u8; 32], block_idx: usize) -> Vec<i64> {
    let mut h = Shake256::new();
    h.update(DOMAIN_E2_V3);
    h.update(seed_32b);
    h.update(&(block_idx as u64).to_le_bytes());
    let mut reader = h.finalize_xof();

    let mut out = Vec::with_capacity(M_E_SCALARS_V3);
    let mut buf = [0u8; 128];
    for _ in 0..M_E_SCALARS_V3 {
        loop {
            reader.read(&mut buf);
            let mut ones = 0i64;
            for &b in &buf {
                ones += b.count_ones() as i64;
            }
            let val = ones - 512;
            if val.abs() <= MAX_E2_ABS_V3 {
                out.push(val);
                break;
            }
        }
    }
    out
}

pub fn prove_fold_v3(
    circuit_params: &CircuitParams,
    fold_params: &FoldParamsV3,
    pub_inputs: &PublicInputs,
    digests: &SpendPublicDigests,
    w: &[u8],
    error_seed_32b: &[u8; 32],
) -> Result<FoldProverOutputV3, FoldError> {
    if w.len() != CCS_NUM_VARS {
        return Err(FoldError::MalformedProof);
    }
    digests.verify_against_public_inputs(pub_inputs)?;
    let ccs = SpendCcs::build(circuit_params, pub_inputs, digests);
    let (a_vec, b_vec, c_vec) = ccs.eval_and_check_witness(circuit_params, w)?;

    let mut transcript = FoldTranscriptV3::new(
        fold_params.poseidon2.clone(),
        &circuit_params.seed_32b,
        &fold_params.seed_32b,
        pub_inputs,
        digests,
    );

    // 1. Level-1 commitments t^{(1)}_0..3
    let w_i64: Vec<i64> = w.iter().map(|&b| b as i64).collect();
    let mut t1 = Vec::with_capacity(K1_BLOCKS_V3 * ROWS_V3);
    for a in 0..K1_BLOCKS_V3 {
        let blk = &w_i64[a * M1_SCALARS_V3..(a + 1) * M1_SCALARS_V3];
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
        prove_row_sumcheck_v3(eq_r1, a_vec, b_vec, c_vec, CCS_LOG_VARS, &mut transcript);

    // 3. CCS Col-Sumcheck (17 rounds)
    let eq_rx = eq_table(&r_x);
    let (q1, _const_eval) = ccs.fold_eval_query(circuit_params, &eq_rx, eta);
    drop(eq_rx);
    let w_ext: Vec<Fp64Ext2> = w
        .iter()
        .map(|&bit| Fp64Ext2::from_base(Fp64::from_canonical_u64(bit as u64)))
        .collect();
    let (r1_col_sc, r1_col_w_eval, r_col) =
        prove_dot_sumcheck_v3(q1, w_ext, CCS_LOG_VARS, &mut transcript);

    let (_r1_hi, r1_lo) = r_col.split_at(2);
    let eq1_lo = eq_table(r1_lo);
    let mut p1_full = [[Fp64Ext2::ZERO; S64_DIM]; K1_BLOCKS_V3];
    for a in 0..K1_BLOCKS_V3 {
        let blk = &w_i64[a * M1_SCALARS_V3..(a + 1) * M1_SCALARS_V3];
        p1_full[a] = compute_inner_prod_poly_s64(&eq1_lo, blk, M1_RINGS_V3);
    }
    let mut p1_coeffs = Vec::with_capacity(K1_BLOCKS_V3 * S64_DIM - 1);
    for (a, poly) in p1_full.iter().enumerate() {
        for k in 0..S64_DIM {
            if a == K1_BLOCKS_V3 - 1 && k == 0 {
                continue;
            }
            p1_coeffs.push(poly[k]);
        }
    }
    transcript.absorb_ext2_slice(&p1_coeffs);

    // 4. Level-1 Fold -> W^{(1)} (128 rings = K2_V3 (4) * M_S_RINGS_V3 (32))
    let rhos1 = transcript.squeeze_rho_s64(K1_BLOCKS_V3);
    let w1_slices: [&[i64]; K1_BLOCKS_V3] = [
        &w_i64[0..M1_SCALARS_V3],
        &w_i64[M1_SCALARS_V3..2 * M1_SCALARS_V3],
        &w_i64[2 * M1_SCALARS_V3..3 * M1_SCALARS_V3],
        &w_i64[3 * M1_SCALARS_V3..4 * M1_SCALARS_V3],
    ];
    let w1_ints = fold_witness_ints_s64(&rhos1, &w1_slices, M1_RINGS_V3);

    // 5. Level-2 MLWE commitments u_{2,0..3} = A_0 * W^{(1)}_b + e_{2,b} (K2 = 4)
    let mut e2_blocks: Vec<Vec<i64>> = Vec::with_capacity(K2_BLOCKS_V3);
    let mut u2 = Vec::with_capacity(K2_BLOCKS_V3 * ROWS_V3);
    for b in 0..K2_BLOCKS_V3 {
        let blk = &w1_ints[b * M_S_SCALARS_V3..(b + 1) * M_S_SCALARS_V3];
        let e2_b = sample_e2_gaussian_v3(error_seed_32b, b);
        let mut comm = fold_params.commit_a0_ints(blk);
        for r in 0..RANK_V3 {
            for j in 0..RING_DIM_256 {
                comm[r].coeffs[j] =
                    comm[r].coeffs[j].add(Fp64::from_i64(e2_b[r * RING_DIM_256 + j]));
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
    let q_p1 = transpose_inner_prod_s64(&eq1_lo, M1_RINGS_V3, &delta1_pows);
    let mut q2 = Vec::with_capacity(M1_SCALARS_V3);
    for i in 0..M1_SCALARS_V3 {
        q2.push(q_a1[i] + q_p1[i]);
    }
    let w1_ext: Vec<Fp64Ext2> = w1_ints
        .iter()
        .map(|&v| Fp64Ext2::from_base(Fp64::from_i64(v)))
        .collect();
    let (r2_sc, r2_w_eval, r2_col) =
        prove_dot_sumcheck_v3(q2, w1_ext, L2_LOG_VARS_V3, &mut transcript);

    // Split r2_col = (r2_hi [2 vars], r2_lo [13 vars])
    let (_r2_hi, r2_lo) = r2_col.split_at(R2_HI_VARS_V3);
    let eq2_lo = eq_table(r2_lo); // 8,192
    let mut p2_full = [[Fp64Ext2::ZERO; S64_DIM]; K2_BLOCKS_V3];
    for b in 0..K2_BLOCKS_V3 {
        let blk = &w1_ints[b * M_S_SCALARS_V3..(b + 1) * M_S_SCALARS_V3];
        p2_full[b] = compute_inner_prod_poly_s64(&eq2_lo, blk, M_S_RINGS_V3);
    }
    let mut p2_coeffs = Vec::with_capacity(K2_BLOCKS_V3 * S64_DIM - 1);
    for (b, poly) in p2_full.iter().enumerate() {
        for k in 0..S64_DIM {
            if b == K2_BLOCKS_V3 - 1 && k == 0 {
                continue;
            }
            p2_coeffs.push(poly[k]);
        }
    }
    transcript.absorb_ext2_slice(&p2_coeffs);

    // 7. Level-2 Fold -> (s_i, e_i, u_i)
    let rhos2 = transcript.squeeze_rho_s64(K2_BLOCKS_V3);
    let delta2 = transcript.squeeze_ext2();

    let w2_slices: Vec<&[i64]> = (0..K2_BLOCKS_V3)
        .map(|b| &w1_ints[b * M_S_SCALARS_V3..(b + 1) * M_S_SCALARS_V3])
        .collect();
    let e2_slices: Vec<&[i64]> = e2_blocks.iter().map(|v| v.as_slice()).collect();

    let s_i_ints = fold_witness_ints_s64(&rhos2, &w2_slices, M_S_RINGS_V3);
    let e_i_ints = fold_witness_ints_s64(&rhos2, &e2_slices, RANK_V3);

    let s_l2_sq: u128 = s_i_ints.iter().map(|&v| (v as i128 * v as i128) as u128).sum();
    let e_l2_sq: u128 = e_i_ints.iter().map(|&v| (v as i128 * v as i128) as u128).sum();
    if s_l2_sq > B_S_L2_SQ_V3 || e_l2_sq > B_E_L2_SQ_V3 {
        return Err(FoldError::WitnessNormExceeded);
    }

    let u_i = fold_commitments_s64(&rhos2, &u2);
    let p_star2 = fold_polys_s64(&rhos2, &p2_full);

    let delta2_pows = power_basis_64(delta2);
    let g_final = transpose_inner_prod_s64(&eq2_lo, M_S_RINGS_V3, &delta2_pows);
    let mut v_final = Fp64Ext2::ZERO;
    for k in 0..S64_DIM {
        v_final += delta2_pows[k] * p_star2[k];
    }

    Ok(FoldProverOutputV3 {
        proof: FoldProofV3 {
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

/// Factored V3 fold verifier returning `(u_i, v_final, transcript, eq2_ring, g_base)`
/// where `g_final[ring * 256 + j] == eq2_ring[ring] * g_base[j]`.
pub struct FoldVerifierOutputV3Factored {
    pub u_i: [Rq256; RANK_V3],
    pub v_final: Fp64Ext2,
    pub transcript: FoldTranscriptV3,
    pub eq2_ring: [Fp64Ext2; M_S_RINGS_V3],
    pub g_base: [Fp64Ext2; RING_DIM_256],
}

pub fn verify_fold_v3_skeleton_factored(
    circuit_params: &CircuitParams,
    fold_params: &FoldParamsV3,
    pub_inputs: &PublicInputs,
    proof: &FoldProofV3,
) -> Result<FoldVerifierOutputV3Factored, FoldError> {
    proof.digests.verify_against_public_inputs(pub_inputs)?;
    if proof.t1.len() != K1_BLOCKS_V3 * ROWS_V3
        || proof.p1_coeffs.len() != K1_BLOCKS_V3 * S64_DIM - 1
        || proof.u2.len() != K2_BLOCKS_V3 * ROWS_V3
        || proof.p2_coeffs.len() != K2_BLOCKS_V3 * S64_DIM - 1
    {
        return Err(FoldError::MalformedProof);
    }

    crate::with_verify_scratch(|scratch| {
        scratch.ensure_merkle_cache(circuit_params);

        let mut transcript = FoldTranscriptV3::new(
            fold_params.poseidon2.clone(),
            &circuit_params.seed_32b,
            &fold_params.seed_32b,
            pub_inputs,
            &proof.digests,
        );

        transcript.absorb_fp64(&proof.t1);

        let r1 = transcript.squeeze_ext2_vec(CCS_LOG_VARS);
        let eta = transcript.squeeze_ext2();
        let r_x = verify_row_sumcheck_v3(&proof.r1_row_sc, proof.r1_row_evals, &r1, &mut transcript)?;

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
        let (r_col, col_final_claim) = verify_dot_sumcheck_v3(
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

        let (r1_hi, r1_lo) = r_col.split_at(2);
        let mut eq1_hi = [Fp64Ext2::ZERO; K1_BLOCKS_V3];
        eq_table_into(r1_hi, &mut eq1_hi);

        transcript.absorb_ext2_slice(&proof.p1_coeffs);
        let mut p1_full = [[Fp64Ext2::ZERO; S64_DIM]; K1_BLOCKS_V3];
        let mut pos = 0usize;
        let mut partial = Fp64Ext2::ZERO;
        for a in 0..K1_BLOCKS_V3 {
            for k in 0..S64_DIM {
                if a == K1_BLOCKS_V3 - 1 && k == 0 {
                    continue;
                }
                p1_full[a][k] = proof.p1_coeffs[pos];
                pos += 1;
            }
            if a < K1_BLOCKS_V3 - 1 {
                partial += eq1_hi[a] * p1_full[a][0];
            }
        }
        let last_inv = eq1_hi[K1_BLOCKS_V3 - 1].inv().ok_or(FoldError::EvalClaimFailed)?;
        p1_full[K1_BLOCKS_V3 - 1][0] = (proof.r1_col_w_eval - partial) * last_inv;

        let rhos1 = transcript.squeeze_rho_s64(K1_BLOCKS_V3);
        let t_star1 = fold_commitments_s64(&rhos1, &proof.t1);
        let p_star1 = fold_polys_s64(&rhos1, &p1_full);

        transcript.absorb_fp64(&proof.u2);

        let beta1_vec = transcript.squeeze_ext2_vec(8);
        let beta1: [Fp64Ext2; 8] = beta1_vec.try_into().unwrap();
        let delta1 = transcript.squeeze_ext2();
        let beta_weights = expand_beta1_weights(&beta1);
        let delta1_pows = power_basis_64(delta1);

        let mut v2 = Fp64Ext2::ZERO;
        for r in 0..RANK_V3 {
            for j in 0..RING_DIM_256 {
                v2 += beta_weights[r * RING_DIM_256 + j].mul_base(t_star1[r].coeffs[j]);
            }
        }
        for k in 0..S64_DIM {
            v2 += delta1_pows[k] * p_star1[k];
        }

        let (r2_col, r2_final_claim) = verify_dot_sumcheck_v3(
            &proof.r2_sc,
            proof.r2_w_eval,
            v2,
            L2_LOG_VARS_V3,
            &mut transcript,
        )?;

        let q2_r2col = eval_q2_at_r2col_factored_v3(
            &fold_params.a1,
            &beta_weights,
            &delta1_pows,
            r1_lo,
            &r2_col,
        );
        if r2_final_claim != q2_r2col * proof.r2_w_eval {
            return Err(FoldError::SumcheckFailed(5));
        }

        let (r2_hi, r2_lo) = r2_col.split_at(R2_HI_VARS_V3);
        let mut eq2_hi = [Fp64Ext2::ZERO; K2_BLOCKS_V3];
        eq_table_into(r2_hi, &mut eq2_hi);

        transcript.absorb_ext2_slice(&proof.p2_coeffs);
        let mut p2_full = [[Fp64Ext2::ZERO; S64_DIM]; K2_BLOCKS_V3];
        let mut pos2 = 0usize;
        let mut partial2 = Fp64Ext2::ZERO;
        for b in 0..K2_BLOCKS_V3 {
            for k in 0..S64_DIM {
                if b == K2_BLOCKS_V3 - 1 && k == 0 {
                    continue;
                }
                p2_full[b][k] = proof.p2_coeffs[pos2];
                pos2 += 1;
            }
            if b < K2_BLOCKS_V3 - 1 {
                partial2 += eq2_hi[b] * p2_full[b][0];
            }
        }
        let last2_inv = eq2_hi[K2_BLOCKS_V3 - 1].inv().ok_or(FoldError::EvalClaimFailed)?;
        p2_full[K2_BLOCKS_V3 - 1][0] = (proof.r2_w_eval - partial2) * last2_inv;

        let rhos2 = transcript.squeeze_rho_s64(K2_BLOCKS_V3);
        let delta2 = transcript.squeeze_ext2();

        let u_i = fold_commitments_s64(&rhos2, &proof.u2);
        let p_star2 = fold_polys_s64(&rhos2, &p2_full);

        let mut eq2_ring = [Fp64Ext2::ZERO; M_S_RINGS_V3];
        let mut eq2_tg = [Fp64Ext2::ZERO; S64_DIM];
        let mut eq2_u = [Fp64Ext2::ZERO; S64_STEP];
        eq_table_into(&r2_lo[0..5], &mut eq2_ring);
        eq_table_into(&r2_lo[5..11], &mut eq2_tg);
        eq_table_into(&r2_lo[11..13], &mut eq2_u);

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

        Ok(FoldVerifierOutputV3Factored {
            u_i,
            v_final,
            transcript,
            eq2_ring,
            g_base,
        })
    })
}

pub fn verify_fold_v3_skeleton(
    circuit_params: &CircuitParams,
    fold_params: &FoldParamsV3,
    pub_inputs: &PublicInputs,
    proof: &FoldProofV3,
) -> Result<FoldVerifierOutputV3, FoldError> {
    let f = verify_fold_v3_skeleton_factored(circuit_params, fold_params, pub_inputs, proof)?;
    let mut g_final = vec![Fp64Ext2::ZERO; M_S_RINGS_V3 * RING_DIM_256];
    for ring in 0..M_S_RINGS_V3 {
        let er = f.eq2_ring[ring];
        let dst = &mut g_final[ring * RING_DIM_256..(ring + 1) * RING_DIM_256];
        for j in 0..RING_DIM_256 {
            dst[j] = er * f.g_base[j];
        }
    }
    Ok(FoldVerifierOutputV3 {
        u_i: f.u_i,
        g_final,
        v_final: f.v_final,
        transcript: f.transcript,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use pq_spend_circuit::{MerklePath, NoteWitness, SpendWitness, build_ccs_witness};

    fn dummy_valid_spend(seed_byte: u8) -> (CircuitParams, PublicInputs, SpendPublicDigests, Vec<u8>) {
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
    fn fold_v3_roundtrip_norms_and_linear_relation() {
        let (cp, pub_inputs, digests, w) = dummy_valid_spend(0x42);
        let fp = FoldParamsV3::from_seed([0x99; 32]);
        let out = prove_fold_v3(&cp, &fp, &pub_inputs, &digests, &w, &[0x77; 32]).unwrap();
        assert_eq!(out.s_i_ints.len(), M_S_SCALARS_V3);
        assert_eq!(out.e_i_ints.len(), M_E_SCALARS_V3);
        assert_eq!(out.g_final.len(), M_S_SCALARS_V3);

        // Verify A_0 * s_i + e_i == u_i
        let a0_s = fp.commit_a0_ints(&out.s_i_ints);
        for r in 0..RANK_V3 {
            for j in 0..RING_DIM_256 {
                let expected = a0_s[r].coeffs[j].add(Fp64::from_i64(out.e_i_ints[r * RING_DIM_256 + j]));
                assert_eq!(expected, out.u_i[r].coeffs[j]);
            }
        }
        // Verify <g_final, s_i> == v_final
        let mut dot = Fp64Ext2::ZERO;
        for (g, &s) in out.g_final.iter().zip(out.s_i_ints.iter()) {
            dot += g.mul_base(Fp64::from_i64(s));
        }
        assert_eq!(dot, out.v_final);

        // Verify skeleton
        let ver = verify_fold_v3_skeleton(&cp, &fp, &pub_inputs, &out.proof).unwrap();
        assert_eq!(ver.u_i, out.u_i);
        assert_eq!(ver.g_final, out.g_final);
        assert_eq!(ver.v_final, out.v_final);

        // Tamper test: modify u2
        let mut bad = out.proof.clone();
        bad.u2[0] = bad.u2[0].add(Fp64::ONE);
        assert!(verify_fold_v3_skeleton(&cp, &fp, &pub_inputs, &bad).is_err());
    }
}
