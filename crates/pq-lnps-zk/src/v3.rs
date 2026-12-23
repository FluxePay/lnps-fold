//! Wave-3 Client Prover & Full Verifier (`pq-lnps-zk::v3`):
//! - `pq-fold::v3` (`K1=4 -> 128`, `K2=4 -> 32`, `m_s = 32` rings / `8,192` scalars, `Poseidon2-Q64 V3` `t=24`)
//! - Constant-time iterative transport (`sigma_0=2.6, sigma_s=sigma_e=40_000`)
//! - Canonical Golomb-Rice `k=15` coding on `z_s` (`FLAG_ZS_RAW` fallback), `B_2^2 = 33e12` (45b slack)
//! - Target wire size `~64.2 KiB`.

use alloc::vec;
use alloc::vec::Vec;
use pq_fold::v3::{
    FoldParamsV3, FoldProofV3, M_E_SCALARS_V3, M_S_RINGS_V3, M_S_SCALARS_V3, RANK_V3, ROWS_V3,
    prove_fold_v3, verify_fold_v3_skeleton_factored,
};
use pq_ring::{Fp64, Fp64Ext2, RING_DIM_256, Rq256, Rq256LimbNtt, ShortNtt256};
use pq_spend_circuit::{
    CCS_NUM_VARS, CircuitParams, SpendPublicDigests, SpendWitness, build_ccs_witness, layout,
};
use pq_wire::PublicInputs;
use pq_wire::shake256::Shake256;
use pq_wire::v3::{
    ARingPrehashV3, CLIENT_V3_MAX_HINTS_BYTES, CLIENT_V3_Z0_PACKED_BYTES, ClientPqProofV3,
    H_FOLD_COEFFS, H_U_COEFFS, MAX_CLIENT_PROOF_V3_BYTES, PROTOCOL_VERSION_V3, U_LABEL_COEFFS,
    decode_zs_v3, derive_fs_v3_challenge, encode_zs_v3, is_valid_c255,
};
use zeroize::Zeroize;

use crate::quantize::QuantizerParams;
use crate::transport::{EvenLeadingSampler, PreparedWitness, TransportParams};
use crate::v2::{decode_u_hints_v2, encode_u_hints_v2, pack_z0, split_u_trunc, unpack_z0};
use crate::{ClientProveError, ClientVerifyError, DiscreteGaussianSampler, SamplerRng};

pub const N_ZK_RINGS_V3: usize = RANK_V3; // 2
pub const N_ZK_ROWS_V3: usize = ROWS_V3; // 512
pub const D_TRUNC_V3: u32 = 8;
pub const QUANT_LABEL_BITS_V3: u32 = 45;

pub const SIGMA_0_TENTHS_V3: u64 = 26; // sigma_0 = 2.6
pub const SIGMA_S_V3: u64 = 40_000;
pub const SIGMA_E_V3: u64 = 40_000;
pub const CDT_STEP_LOG2_V3: u32 = 14;
pub const W_MAX_V3: usize = 128;
pub const B_MAX_Q60_V3: u128 = ((1u128 << 60) * 74) / 100;

pub const B_Z0_INF_V3: i64 = 31;
pub const B_ZS_INF_V3: i64 = 250_000;
pub const B_RE_INF_V3: i64 = 500_000;
pub const B_L2_SQ_V3: u128 = 33_000_000_000_000; // 45-bit unsigned slack

pub const DOMAIN_DELTA_V3: &[u8] = b"FLUXE-PQ-DELTA-V3";

/// Wave-3 client public parameters.
#[derive(Clone, Debug)]
pub struct ClientPublicParamsV3 {
    pub seed_32b: [u8; 32],
    pub circuit: CircuitParams,
    pub fold: FoldParamsV3,
    pub a_ring: ARingPrehashV3,
    pub delta: [Rq256; N_ZK_RINGS_V3],
}

impl ClientPublicParamsV3 {
    pub fn from_seed(seed_32b: [u8; 32]) -> Self {
        let s_c = Shake256::digest::<32>(&[b"FLUXE-PQ-PP-CIRCUIT-V3".as_slice(), &seed_32b].concat());
        let s_f = Shake256::digest::<32>(&[b"FLUXE-PQ-PP-FOLD-V3".as_slice(), &seed_32b].concat());
        let s_a = Shake256::digest::<32>(&[b"FLUXE-PQ-PP-ARING-V3".as_slice(), &seed_32b].concat());

        let mut h_d = Shake256::new();
        h_d.update(DOMAIN_DELTA_V3);
        h_d.update(&seed_32b);
        let mut r_d = h_d.finalize_xof();
        let mut raw_d = [0u8; N_ZK_ROWS_V3 * 8];
        r_d.read(&mut raw_d);
        let mut delta = [Rq256::ZERO; N_ZK_RINGS_V3];
        for r in 0..N_ZK_RINGS_V3 {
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
            fold: FoldParamsV3::from_seed(s_f),
            a_ring: ARingPrehashV3::from_seed(s_a),
            delta,
        }
    }
}

struct PrecomputedG256V3 {
    c0_ntt: Vec<Rq256LimbNtt>,
    c1_ntt: Vec<Rq256LimbNtt>,
}

impl PrecomputedG256V3 {
    fn from_g(g: &[Fp64Ext2]) -> Self {
        debug_assert_eq!(g.len(), M_S_SCALARS_V3);
        let mut c0_ntt = Vec::with_capacity(M_S_RINGS_V3);
        let mut c1_ntt = Vec::with_capacity(M_S_RINGS_V3);
        for j in 0..M_S_RINGS_V3 {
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
    eq2_ring: &[Fp64Ext2; M_S_RINGS_V3],
    g_base: &[Fp64Ext2; RING_DIM_256],
    z_s: &[i64],
) -> [Fp64Ext2; RING_DIM_256] {
    let mut comb_c0 = [Fp64::ZERO; RING_DIM_256];
    let mut comb_c1 = [Fp64::ZERO; RING_DIM_256];
    for j in 0..RING_DIM_256 {
        let mut acc0 = 0i128;
        let mut acc1 = 0i128;
        for col in 0..M_S_RINGS_V3 {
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

/// Verified & decoded components of a `ClientPqProofV3` ready for Stage-A V3 `(G, V)` packing.
#[derive(Clone, Debug)]
pub struct VerifiedClientExtractV3 {
    pub fold_proof: FoldProofV3,
    pub u_i: [Rq256; N_ZK_RINGS_V3],
    pub u1_fp: [Fp64; N_ZK_ROWS_V3],
    pub u0_ints: [i64; N_ZK_ROWS_V3],
    pub u_labels: [u64; U_LABEL_COEFFS],
    pub u_hints: [i8; U_LABEL_COEFFS],
    pub z_0: [i64; RING_DIM_256],
    pub z_s: Vec<i64>,
    pub r_e: [i64; N_ZK_ROWS_V3],
    pub l2_sq: u128,
    pub l2_slack: u64,
    pub p_s: [Fp64Ext2; RING_DIM_256],
    pub p_y: [Fp64Ext2; RING_DIM_256],
    pub h_u: [Fp64; H_U_COEFFS],
    pub h_fold: [Fp64; H_FOLD_COEFFS],
    pub seed_c: [u8; 32],
    pub c_i: [u8; RING_DIM_256],
}

pub fn prove_client_proof_v3(
    pp: &ClientPublicParamsV3,
    pub_inputs: &PublicInputs,
    witness: &SpendWitness,
    rng_seed_32b: &[u8; 32],
) -> Result<ClientPqProofV3, ClientProveError> {
    let mut blind_seed =
        Shake256::digest::<32>(&[b"FLUXE-BLIND-V3".as_slice(), rng_seed_32b].concat());
    let (mut w, digests) = build_ccs_witness(witness, &pp.circuit, pub_inputs, &blind_seed)?;
    let mut tail_h = Shake256::new();
    tail_h.update(b"FLUXE-TAIL-BLIND-V3");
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
                b"FLUXE-FOLD-ERR-V3".as_slice(),
                rng_seed_32b,
                &fold_try.to_le_bytes(),
            ]
            .concat(),
        );
        match prove_fold_v3(&pp.circuit, &pp.fold, pub_inputs, &digests, &w, &err_seed) {
            Ok(out) => {
                fold_out_opt = Some(out);
                break;
            }
            Err(pq_fold::FoldError::WitnessNormExceeded) => continue,
            Err(e) => {
                w.zeroize();
                return Err(ClientProveError::Fold(e));
            }
        }
    }
    w.zeroize();
    let mut fold_out = fold_out_opt.ok_or(ClientProveError::SamplingExhausted)?;

    let (u1_scaled, u1_fp, _u0_ints) = split_u_trunc(&fold_out.u_i);

    let pre_g = PrecomputedG256V3::from_g(&fold_out.g_final);
    let s_ntts: Vec<ShortNtt256> = (0..M_S_RINGS_V3)
        .map(|c| {
            ShortNtt256::from_i64_slice(&fold_out.s_i_ints[c * RING_DIM_256..(c + 1) * RING_DIM_256])
        })
        .collect();
    let p_s = pre_g.eval_from_ntts(&s_ntts);
    debug_assert_eq!(p_s[0], fold_out.v_final);
    let p_s_rest = p_s[1..].to_vec();

    let mut base_transcript = fold_out.transcript.clone();
    base_transcript.absorb_fp64(&u1_fp);
    base_transcript.absorb_ext2_slice(&p_s_rest);

    let t_params = TransportParams::new_tenths(
        M_S_RINGS_V3,
        N_ZK_RINGS_V3,
        SIGMA_0_TENTHS_V3,
        SIGMA_S_V3,
        SIGMA_E_V3,
        W_MAX_V3,
        B_MAX_Q60_V3,
    );
    let prep_wit = PreparedWitness::new(
        t_params,
        fold_out.s_i_ints.clone(),
        fold_out.e_i_ints.clone(),
    )
    .ok_or(ClientProveError::SamplingExhausted)?;

    let lead_sampler = EvenLeadingSampler::new_tenths(SIGMA_0_TENTHS_V3);
    let gauss_se = DiscreteGaussianSampler::with_sigma(SIGMA_S_V3 as i64, CDT_STEP_LOG2_V3);
    let quant = QuantizerParams::new(QUANT_LABEL_BITS_V3);
    let mut rng = SamplerRng::from_seed(b"FLUXE-PQ-TRANSPORT-RNG-V3", rng_seed_32b);

    let mut y_0 = [0i64; RING_DIM_256];
    let mut y_s = vec![0i64; M_S_SCALARS_V3];
    let mut y_e = vec![0i64; M_E_SCALARS_V3];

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

        let y_s_ntts: Vec<ShortNtt256> = (0..M_S_RINGS_V3)
            .map(|c| ShortNtt256::from_i64_slice(&y_s[c * RING_DIM_256..(c + 1) * RING_DIM_256]))
            .collect();
        let a0_ys = [
            Rq256LimbNtt::dot_short(&pp.fold.a0_ntt[0..M_S_RINGS_V3], &y_s_ntts),
            Rq256LimbNtt::dot_short(&pp.fold.a0_ntt[M_S_RINGS_V3..2 * M_S_RINGS_V3], &y_s_ntts),
        ];

        let mut u_labels = [0u64; U_LABEL_COEFFS];
        for r in 0..N_ZK_RINGS_V3 {
            let u1_y0 = u1_scaled[r].mul_by_short_i64(&y_0);
            for j in 0..RING_DIM_256 {
                let w_val = a0_ys[r].coeffs[j]
                    .sub(u1_y0.coeffs[j])
                    .add(Fp64::from_i64(y_e[r * RING_DIM_256 + j]))
                    .add(pp.delta[r].coeffs[j]);
                u_labels[r * RING_DIM_256 + j] = quant.q_label(w_val);
            }
        }

        let g_ys = pre_g.eval_from_ntts(&y_s_ntts);
        let ps_y0 = mul_ext2_rq256_by_short(&p_s, &y_0);
        let mut p_y = [Fp64Ext2::ZERO; RING_DIM_256];
        for j in 0..RING_DIM_256 {
            p_y[j] = g_ys[j] - ps_y0[j];
        }

        let h_u = pp.a_ring.hash_u_labels(&u_labels);
        let mut tr_attempt = base_transcript.clone();
        tr_attempt.absorb_ext2_slice(&p_y);
        let h_fold = tr_attempt.squeeze_h_fold();
        let (_seed_c, c_i) = derive_fs_v3_challenge(pub_inputs, &h_u, &h_fold);
        let mut c_bool = [false; RING_DIM_256];
        for j in 0..RING_DIM_256 {
            c_bool[j] = c_i[j] != 0;
        }

        let Some((z_0, z_s, _z_e, _dz0)) =
            prep_wit.transport_attempt(&y_0, &y_s, &y_e, &c_bool, &mut rng)
        else {
            continue;
        };

        if z_0.iter().any(|&v| v.abs() > B_Z0_INF_V3) || z_s.iter().any(|&v| v.abs() > B_ZS_INF_V3)
        {
            continue;
        }

        let z_s_ntts: Vec<ShortNtt256> = (0..M_S_RINGS_V3)
            .map(|c| ShortNtt256::from_i64_slice(&z_s[c * RING_DIM_256..(c + 1) * RING_DIM_256]))
            .collect();
        let a0_zs = [
            Rq256LimbNtt::dot_short(&pp.fold.a0_ntt[0..M_S_RINGS_V3], &z_s_ntts),
            Rq256LimbNtt::dot_short(&pp.fold.a0_ntt[M_S_RINGS_V3..2 * M_S_RINGS_V3], &z_s_ntts),
        ];

        let mut hints = [0i8; U_LABEL_COEFFS];
        let mut r_e = [0i64; N_ZK_ROWS_V3];
        let mut hint_ok = true;
        for r in 0..N_ZK_RINGS_V3 {
            let u1_z0 = u1_scaled[r].mul_by_short_i64(&z_0);
            for j in 0..RING_DIM_256 {
                let idx = r * RING_DIM_256 + j;
                let x_val = a0_zs[r].coeffs[j]
                    .sub(u1_z0.coeffs[j])
                    .add(pp.delta[r].coeffs[j]);
                let Some(h) = quant.make_hint(u_labels[idx], x_val) else {
                    hint_ok = false;
                    break;
                };
                hints[idx] = h;
                let re_val = quant.recover_residual(u_labels[idx], x_val);
                if re_val.abs() > B_RE_INF_V3 {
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
        if l2_sq > B_L2_SQ_V3 {
            continue;
        }

        let z_0_packed = pack_z0(&z_0);
        let (flags, z_s_coded) = encode_zs_v3(&z_s).map_err(|_| ClientProveError::SamplingExhausted)?;
        let u_hints = encode_u_hints_v2(&hints);

        fold_out.s_i_ints.zeroize();
        fold_out.e_i_ints.zeroize();
        y_0.zeroize();
        y_s.zeroize();
        y_e.zeroize();

        let proof = ClientPqProofV3 {
            version: PROTOCOL_VERSION_V3,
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
        if proof.to_bytes().map(|b| b.len() > MAX_CLIENT_PROOF_V3_BYTES).unwrap_or(true) {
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

pub fn verify_client_proof_v3_extract(
    pp: &ClientPublicParamsV3,
    pub_inputs: &PublicInputs,
    proof: &ClientPqProofV3,
) -> Result<VerifiedClientExtractV3, ClientVerifyError> {
    if proof.version != PROTOCOL_VERSION_V3 {
        return Err(ClientVerifyError::Wire(pq_wire::WireError::UnsupportedVersion));
    }
    if (proof.flags & !pq_wire::v3::FLAG_ZS_RAW) != 0 || proof.reserved != [0u8; 14] {
        return Err(ClientVerifyError::Wire(pq_wire::WireError::NonZeroPadding));
    }
    let digests = SpendPublicDigests::from_bytes(&proof.digests_bytes)
        .map_err(|_| ClientVerifyError::MalformedBody)?;
    if proof.p_s_rest.len() != RING_DIM_256 - 1
        || proof.z_0_packed.len() != CLIENT_V3_Z0_PACKED_BYTES
        || proof.u_hints.len() > CLIENT_V3_MAX_HINTS_BYTES
    {
        return Err(ClientVerifyError::MalformedBody);
    }
    let z_0 = unpack_z0(&proof.z_0_packed)?;
    let z_s = decode_zs_v3(proof.flags, &proof.z_s_coded)
        .map_err(|_| ClientVerifyError::MalformedBody)?;
    let u_hints = decode_u_hints_v2(&proof.u_hints)?;

    let fold_proof = FoldProofV3 {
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
        verify_fold_v3_skeleton_factored(&pp.circuit, &pp.fold, pub_inputs, &fold_proof)?;

    let (u1_scaled, u1_fp, u0_ints) = split_u_trunc(&fold_v.u_i);

    let z_s_ntts: Vec<ShortNtt256> = (0..M_S_RINGS_V3)
        .map(|c| ShortNtt256::from_i64_slice(&z_s[c * RING_DIM_256..(c + 1) * RING_DIM_256]))
        .collect();
    let a0_zs = [
        Rq256LimbNtt::dot_short(&pp.fold.a0_ntt[0..M_S_RINGS_V3], &z_s_ntts),
        Rq256LimbNtt::dot_short(&pp.fold.a0_ntt[M_S_RINGS_V3..2 * M_S_RINGS_V3], &z_s_ntts),
    ];

    let quant = QuantizerParams::new(QUANT_LABEL_BITS_V3);
    let mut u_labels = [0u64; U_LABEL_COEFFS];
    let mut r_e = [0i64; N_ZK_ROWS_V3];
    for r in 0..N_ZK_RINGS_V3 {
        let u1_z0 = u1_scaled[r].mul_by_short_i64(&z_0);
        for j in 0..RING_DIM_256 {
            let idx = r * RING_DIM_256 + j;
            let x_val = a0_zs[r].coeffs[j]
                .sub(u1_z0.coeffs[j])
                .add(pp.delta[r].coeffs[j]);
            let label = quant.use_hint_branchless(x_val, u_hints[idx]);
            u_labels[idx] = label;
            let re_val = quant.recover_residual(label, x_val);
            if re_val.abs() > B_RE_INF_V3 {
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
    if l2_sq > B_L2_SQ_V3 {
        return Err(ClientVerifyError::NormBoundExceeded);
    }
    let l2_slack = (B_L2_SQ_V3 - l2_sq) as u64;

    let mut p_s = [Fp64Ext2::ZERO; RING_DIM_256];
    p_s[0] = fold_v.v_final;
    p_s[1..].copy_from_slice(&proof.p_s_rest);

    let g_zs = eval_g_zs_factored(&fold_v.eq2_ring, &fold_v.g_base, &z_s);
    let ps_z0 = mul_ext2_rq256_by_short(&p_s, &z_0);
    let mut p_y = [Fp64Ext2::ZERO; RING_DIM_256];
    for j in 0..RING_DIM_256 {
        p_y[j] = g_zs[j] - ps_z0[j];
    }

    fold_v.transcript.absorb_fp64(&u1_fp);
    fold_v.transcript.absorb_ext2_slice(&proof.p_s_rest);
    fold_v.transcript.absorb_ext2_slice(&p_y);
    let h_fold = fold_v.transcript.squeeze_h_fold();

    let h_u = pp.a_ring.hash_u_labels(&u_labels);
    let (seed_c, c_i) = derive_fs_v3_challenge(pub_inputs, &h_u, &h_fold);
    if !is_valid_c255(&c_i) {
        return Err(ClientVerifyError::InvalidStage1Hash);
    }

    for j in 0..RING_DIM_256 {
        let parity = (z_0[j].rem_euclid(2)) as u8;
        if parity != c_i[j] {
            return Err(ClientVerifyError::InvalidCommitmentEquation);
        }
    }

    Ok(VerifiedClientExtractV3 {
        fold_proof,
        u_i: fold_v.u_i,
        u1_fp,
        u0_ints,
        u_labels,
        u_hints,
        z_0,
        z_s,
        r_e,
        l2_sq,
        l2_slack,
        p_s,
        p_y,
        h_u,
        h_fold,
        seed_c,
        c_i,
    })
}

pub fn verify_client_proof_v3(
    pub_inputs: &PublicInputs,
    proof: &ClientPqProofV3,
    pp: &ClientPublicParamsV3,
) -> Result<(), ClientVerifyError> {
    verify_client_proof_v3_extract(pp, pub_inputs, proof).map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pq_spend_circuit::{MerklePath, NoteWitness};

    fn sample_valid_spend_v3(params: &CircuitParams, seed: u8) -> (SpendWitness, PublicInputs) {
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
    fn client_proof_v3_roundtrip_size_and_tamper_rejection() {
        let pp = ClientPublicParamsV3::from_seed([0x21u8; 32]);
        let (wit, pub_inputs) = sample_valid_spend_v3(&pp.circuit, 0x33);
        let proof = prove_client_proof_v3(&pp, &pub_inputs, &wit, &[0x44u8; 32]).unwrap();
        let wire = proof.to_bytes().unwrap();
        let kib = (wire.len() as f64) / 1024.0;
        eprintln!(
            "ClientPqProofV3 wire size: {} bytes ({:.2} KiB), flags={}, z_s_coded={} B, u_hints={} B",
            wire.len(),
            kib,
            proof.flags,
            proof.z_s_coded.len(),
            proof.u_hints.len()
        );
        assert!(wire.len() < 68_000, "unexpected large V3 proof: {} B", wire.len());
        let decoded = ClientPqProofV3::from_bytes(&wire).unwrap();
        let extract = verify_client_proof_v3_extract(&pp, &pub_inputs, &decoded).unwrap();
        assert_eq!(extract.z_s.len(), M_S_SCALARS_V3);
        assert!(extract.l2_sq <= B_L2_SQ_V3);

        // 1. Public input tamper rejected
        let mut bad_pub = pub_inputs.clone();
        bad_pub.fee = pub_inputs.fee + 1;
        assert!(verify_client_proof_v3(&bad_pub, &decoded, &pp).is_err());

        // 2. Hint tamper rejected
        let mut bad_hints = decoded.clone();
        bad_hints.u_hints[0] ^= 0x01;
        assert!(verify_client_proof_v3(&pub_inputs, &bad_hints, &pp).is_err());

        // 3. Non-canonical flag bit rejected
        let mut bad_wire = wire.clone();
        bad_wire[1] = 0x02;
        assert!(ClientPqProofV3::from_bytes(&bad_wire).is_err());

        // 4. Trailing non-zero GR padding bit / byte rejected
        if proof.flags == 0 {
            let mut bad_pad = wire.clone();
            let last_unary = bad_pad.len() - proof.u_hints.len() - 1;
            bad_pad[last_unary] ^= 0x80;
            assert!(ClientPqProofV3::from_bytes(&bad_pad).is_err());
        }

        // 5. Non-zero reserved padding rejected even on deserialized struct
        let mut bad_res = decoded.clone();
        bad_res.reserved[0] ^= 0x01;
        assert!(matches!(
            verify_client_proof_v3(&pub_inputs, &bad_res, &pp),
            Err(ClientVerifyError::Wire(pq_wire::WireError::NonZeroPadding))
        ));
    }
}
