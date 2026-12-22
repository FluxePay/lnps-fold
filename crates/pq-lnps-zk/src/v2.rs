//! Wave-2 (`PROTOCOL_CONTRACT_V2.md` §3) Client Prover & Full Verifier (`pq-lnps-zk::v2`).
//!
//! Combines:
//! - **C1 (`pq-fold::v2`)**: Pure-$R_{p,256}^2$ 2-level fold (`K1=4 -> 128`, `K2=8 -> 16`, `r=2`, `Poseidon2-Q64`)
//! - **C2 (`transport.rs`)**: Constant-time Pretzel iterative transport (`sigma_0=2.6, sigma_s=sigma_e=40_000`)
//!   over $R_{p,256}^{1 + 16 + 2}$ with precomputed Gram autocorrelation & coupled `<tilde_g, z_s> - P_s z_0 = P_y`
//! - **C3 (`quantize.rs` + `pq-wire::v2`)**: Dedicated fresh MLWE error $e_i$, `D_TRUNC = 8` (`u_i = 2^8 u_{1,i} + u_{0,i}`),
//!   quantized commitment labels $U_i = \lfloor w_i / 2^{19} \rfloor \in [0, 2^{45})$, branchless `UseHint`,
//!   structured binary Ring-SIS `A_ring` pre-hash `h_U` (`28` `Fp64`), and exact 4-permutation `SHAKE256` FS
//!   (eliminating the `8 MiB` v1 `A_fs` matrix!).

use alloc::vec;
use alloc::vec::Vec;
use pq_fold::v2::{
    FoldParamsV2, FoldProofV2, M_E_SCALARS, M_S_RINGS, M_S_SCALARS, RANK_V2, ROWS_V2,
    prove_fold_v2, verify_fold_v2_skeleton,
};
use pq_ring::{Fp64, Fp64Ext2, MODULUS, RING_DIM_256, Rq256, Rq256LimbNtt, ShortNtt256};
use pq_spend_circuit::{
    CCS_NUM_VARS, CircuitParams, SpendPublicDigests, SpendWitness, build_ccs_witness, layout,
};
use pq_wire::PublicInputs;
use pq_wire::shake256::Shake256;
use pq_wire::v2::{
    ARingPrehash, CLIENT_V2_MAX_HINTS_BYTES, CLIENT_V2_Z0_PACKED_BYTES, CLIENT_V2_ZS_PACKED_BYTES,
    ClientPqProofV2, H_FOLD_COEFFS, H_U_COEFFS, MAX_CLIENT_PROOF_V2_BYTES, PROTOCOL_VERSION_V2,
    U_LABEL_COEFFS, derive_fs_v2_challenge, is_valid_c255,
};
use zeroize::Zeroize;

use crate::quantize::QuantizerParams;
use crate::transport::{EvenLeadingSampler, PreparedWitness, TransportParams};
use crate::{ClientProveError, ClientVerifyError, DiscreteGaussianSampler, SamplerRng};

// Locked C2 + C3 constants (PROTOCOL_CONTRACT_V2.md §3)
pub const N_ZK_RINGS_V2: usize = RANK_V2; // 2
pub const N_ZK_ROWS_V2: usize = ROWS_V2; // 512
pub const D_TRUNC_V2: u32 = 8; // u_i = 2^8 u_{1,i} + u_{0,i}, u_{0,i} in [-128, +127]
pub const QUANT_LABEL_BITS_V2: u32 = 45; // L = 2^45, Gamma = 2^19, C(j) = 2^19 j + 2^18

pub const SIGMA_0_TENTHS_V2: u64 = 26; // sigma_0 = 2.6
pub const SIGMA_S_V2: u64 = 40_000;
pub const SIGMA_E_V2: u64 = 40_000;
pub const CDT_STEP_LOG2_V2: u32 = 14; // 2^14 = 16,384; 32 buckets cover 524,288 = 13.1 * sigma_s
pub const W_MAX_V2: usize = 128; // max weight in C_255
/// b_max = 0.74 in Q60 (strictly covers 1/2.6^2 + (28k/40k)^2 + (12k/40k)^2 = 0.728)
pub const B_MAX_Q60_V2: u128 = ((1u128 << 60) * 74) / 100;

pub const B_Z0_INF_V2: i64 = 31; // [-31, +31], 6 bits signed
pub const B_ZS_INF_V2: i64 = 250_000; // [-250_000, +250_000], 19 bits signed
pub const B_RE_INF_V2: i64 = 500_000; // [-500_000, +500_000], 20 bits signed
pub const B_L2_SQ_V2: u128 = 25_000_000_000_000; // (5,000,000)^2 (45-bit unsigned slack)

pub const DOMAIN_DELTA_V2: &[u8] = b"FLUXE-PQ-DELTA-V2";

/// Complete Wave-2 client public parameters (ZERO 8 MiB `A_fs` matrix!).
#[derive(Clone, Debug)]
pub struct ClientPublicParamsV2 {
    pub seed_32b: [u8; 32],
    pub circuit: CircuitParams,
    pub fold: FoldParamsV2,
    pub a_ring: ARingPrehash,
    /// Fixed public dither $\delta \in R_{p,256}^2$ (`SHAKE256("FLUXE-PQ-DELTA-V2" || seed_32b)`).
    pub delta: [Rq256; N_ZK_RINGS_V2],
}

impl ClientPublicParamsV2 {
    pub fn from_seed(seed_32b: [u8; 32]) -> Self {
        let s_c = Shake256::digest::<32>(&[b"FLUXE-PQ-PP-CIRCUIT-V2".as_slice(), &seed_32b].concat());
        let s_f = Shake256::digest::<32>(&[b"FLUXE-PQ-PP-FOLD-V2".as_slice(), &seed_32b].concat());
        let s_a = Shake256::digest::<32>(&[b"FLUXE-PQ-PP-ARING-V2".as_slice(), &seed_32b].concat());

        let mut h_d = Shake256::new();
        h_d.update(DOMAIN_DELTA_V2);
        h_d.update(&seed_32b);
        let mut r_d = h_d.finalize_xof();
        let mut raw_d = [0u8; N_ZK_ROWS_V2 * 8];
        r_d.read(&mut raw_d);
        let mut delta = [Rq256::ZERO; N_ZK_RINGS_V2];
        for r in 0..N_ZK_RINGS_V2 {
            let mut coeffs = [Fp64::ZERO; RING_DIM_256];
            for j in 0..RING_DIM_256 {
                let off = (r * RING_DIM_256 + j) * 8;
                coeffs[j] = Fp64::from_u64(u64::from_le_bytes(raw_d[off..off + 8].try_into().unwrap()));
            }
            delta[r] = Rq256::from_coeffs(coeffs);
        }

        Self {
            seed_32b,
            circuit: CircuitParams::from_seed(s_c),
            fold: FoldParamsV2::from_seed(s_f),
            a_ring: ARingPrehash::from_seed(s_a),
            delta,
        }
    }
}

/// Centered `D_TRUNC = 8` rounding mod $p = 2^{64} - 59$ (`PROTOCOL_CONTRACT_V2.md` §3.1):
/// splits canonical $v \in [0, p)$ into $(u_1, u_0)$ with:
/// - $2^8 u_1 + u_0 \equiv v \pmod p$
/// - $u_0 \in [-128, +127]$
/// - $u_1 \in [0, 2^{56})$
#[inline]
pub fn power2_round_d8(u: Fp64) -> (u64, i64) {
    let v = u.to_u64();
    if v >= MODULUS - 128 {
        // Wrap cleanly mod p: u1 = 0, u0 = v - p in [-128, -1]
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
pub fn split_u_trunc(u_i: &[Rq256; N_ZK_RINGS_V2]) -> ([Rq256; N_ZK_RINGS_V2], [Fp64; N_ZK_ROWS_V2], [i64; N_ZK_ROWS_V2]) {
    let mut u1_scaled = [Rq256::ZERO; N_ZK_RINGS_V2];
    let mut u1_fp = [Fp64::ZERO; N_ZK_ROWS_V2];
    let mut u0_ints = [0i64; N_ZK_ROWS_V2];
    for r in 0..N_ZK_RINGS_V2 {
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

// ---------- Bit-Packing Codecs for z_0 (6b), z_s (19b), and U_i Hints (64B mask + signs) ----------

/// Pack `256` signed integers in `[-31, +31]` as `z_0 + 31 in [0, 62]` (6 bits LSB-first -> `192 B`).
pub fn pack_z0(z0: &[i64; RING_DIM_256]) -> [u8; CLIENT_V2_Z0_PACKED_BYTES] {
    let mut out = [0u8; CLIENT_V2_Z0_PACKED_BYTES];
    let mut bit_pos = 0usize;
    for &v in z0 {
        debug_assert!((-B_Z0_INF_V2..=B_Z0_INF_V2).contains(&v));
        let shifted = (v + B_Z0_INF_V2) as u64;
        for b in 0..6 {
            if ((shifted >> b) & 1) != 0 {
                out[bit_pos >> 3] |= 1u8 << (bit_pos & 7);
            }
            bit_pos += 1;
        }
    }
    out
}

/// Unpack `192 B` into `256` signed integers in `[-31, +31]`, rejecting out-of-range `63`.
pub fn unpack_z0(bytes: &[u8; CLIENT_V2_Z0_PACKED_BYTES]) -> Result<[i64; RING_DIM_256], ClientVerifyError> {
    let mut out = [0i64; RING_DIM_256];
    let mut bit_pos = 0usize;
    for slot in &mut out {
        let mut val = 0u64;
        for b in 0..6 {
            let bit = ((bytes[bit_pos >> 3] >> (bit_pos & 7)) & 1) as u64;
            val |= bit << b;
            bit_pos += 1;
        }
        if val > (2 * B_Z0_INF_V2) as u64 {
            return Err(ClientVerifyError::NormBoundExceeded);
        }
        *slot = (val as i64) - B_Z0_INF_V2;
    }
    Ok(out)
}

/// Pack `4,096` signed integers in `[-250_000, +250_000]` as `z_s + 250_000` (19 bits LSB-first -> `9,728 B`).
pub fn pack_zs(zs: &[i64]) -> Vec<u8> {
    debug_assert_eq!(zs.len(), M_S_SCALARS);
    let mut out = vec![0u8; CLIENT_V2_ZS_PACKED_BYTES];
    let mut bit_pos = 0usize;
    for &v in zs {
        debug_assert!((-B_ZS_INF_V2..=B_ZS_INF_V2).contains(&v));
        let shifted = (v + B_ZS_INF_V2) as u64;
        for b in 0..19 {
            if ((shifted >> b) & 1) != 0 {
                out[bit_pos >> 3] |= 1u8 << (bit_pos & 7);
            }
            bit_pos += 1;
        }
    }
    out
}

/// Unpack `9,728 B` into `4,096` signed integers in `[-250_000, +250_000]`, rejecting `> 500_000`.
pub fn unpack_zs(bytes: &[u8]) -> Result<Vec<i64>, ClientVerifyError> {
    if bytes.len() != CLIENT_V2_ZS_PACKED_BYTES {
        return Err(ClientVerifyError::MalformedBody);
    }
    let mut out = Vec::with_capacity(M_S_SCALARS);
    let mut bit_pos = 0usize;
    let max_shifted = (2 * B_ZS_INF_V2) as u64;
    for _ in 0..M_S_SCALARS {
        let mut val = 0u64;
        for b in 0..19 {
            let bit = ((bytes[bit_pos >> 3] >> (bit_pos & 7)) & 1) as u64;
            val |= bit << b;
            bit_pos += 1;
        }
        if val > max_shifted {
            return Err(ClientVerifyError::NormBoundExceeded);
        }
        out.push((val as i64) - B_ZS_INF_V2);
    }
    Ok(out)
}

/// Encode `512` ternary hints `h in {-1, 0, +1}` per `PROTOCOL_CONTRACT_V2.md` §3.3:
/// `64 B` primary bitmask (`1` iff `h[k] != 0`) + `ceil(nz / 8)` sign bytes (`0 -> +1`, `1 -> -1`).
pub fn encode_u_hints_v2(hints: &[i8; U_LABEL_COEFFS]) -> Vec<u8> {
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
    debug_assert!(out.len() <= CLIENT_V2_MAX_HINTS_BYTES);
    out
}

/// Canonical decoder for `encode_u_hints_v2`, rejecting malformed length or non-zero trailing sign bits.
pub fn decode_u_hints_v2(bytes: &[u8]) -> Result<[i8; U_LABEL_COEFFS], ClientVerifyError> {
    if bytes.len() < 64 || bytes.len() > CLIENT_V2_MAX_HINTS_BYTES {
        return Err(ClientVerifyError::MalformedBody);
    }
    let mask = &bytes[0..64];
    let sign_bytes = &bytes[64..];
    let nz: usize = mask.iter().map(|b| b.count_ones() as usize).sum();
    if sign_bytes.len() != nz.div_ceil(8) {
        return Err(ClientVerifyError::MalformedBody);
    }
    // Check unused trailing bits in final sign byte are strictly zero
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

// ---------- Fast Cached-NTT Coupled Ring Inner Product over R_{p,256} x F_{p^2} ----------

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
            // tilde_g(X) = g[0] - sum_{t=1}^{255} g[t] X^{256 - t}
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

/// Multiply `p_s: &[Fp64Ext2; 256]` by short `z_0: &[i64; 256]` in $R_{p,256} \otimes \mathbb{F}_{p^2}$.
fn mul_ext2_rq256_by_short(poly: &[Fp64Ext2; RING_DIM_256], short_z0: &[i64; RING_DIM_256]) -> [Fp64Ext2; RING_DIM_256] {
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

/// Verified & decoded components of a `ClientPqProofV2` ready for Stage-A `(G, V)` packing!
#[derive(Clone, Debug)]
pub struct VerifiedClientExtractV2 {
    pub fold_proof: FoldProofV2,
    pub u_i: [Rq256; N_ZK_RINGS_V2],
    pub u1_fp: [Fp64; N_ZK_ROWS_V2],
    pub u0_ints: [i64; N_ZK_ROWS_V2],
    pub u_labels: [u64; U_LABEL_COEFFS],
    pub u_hints: [i8; U_LABEL_COEFFS],
    pub z_0: [i64; RING_DIM_256],
    pub z_s: Vec<i64>,
    pub r_e: [i64; N_ZK_ROWS_V2],
    pub l2_sq: u128,
    pub l2_slack: u64,
    pub p_s: [Fp64Ext2; RING_DIM_256],
    pub p_y: [Fp64Ext2; RING_DIM_256],
    pub h_u: [Fp64; H_U_COEFFS],
    pub h_fold: [Fp64; H_FOLD_COEFFS],
    pub seed_c: [u8; 32],
    pub c_i: [u8; RING_DIM_256],
}

/// Generate a complete Wave-2 zero-knowledge `ClientPqProofV2` (`PROTOCOL_CONTRACT_V2.md` §2–§3).
pub fn prove_client_proof_v2(
    pp: &ClientPublicParamsV2,
    pub_inputs: &PublicInputs,
    witness: &SpendWitness,
    rng_seed_32b: &[u8; 32],
) -> Result<ClientPqProofV2, ClientProveError> {
    // 1. Build binary CCS witness + fill full 11,155-bit random blinding tail (119,917..131,072)
    let mut blind_seed =
        Shake256::digest::<32>(&[b"FLUXE-BLIND-V2".as_slice(), rng_seed_32b].concat());
    let (mut w, digests) = build_ccs_witness(witness, &pp.circuit, pub_inputs, &blind_seed)?;
    let mut tail_h = Shake256::new();
    tail_h.update(b"FLUXE-TAIL-BLIND-V2");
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

    // 2. Run C1 Pure-R_{p,256}^2 2-Level Fold (retry error seed if rare norm cap triggers)
    let mut fold_out_opt = None;
    for fold_try in 0u64..16 {
        let err_seed = Shake256::digest::<32>(
            &[
                b"FLUXE-FOLD-ERR-V2".as_slice(),
                rng_seed_32b,
                &fold_try.to_le_bytes(),
            ]
            .concat(),
        );
        match prove_fold_v2(&pp.circuit, &pp.fold, pub_inputs, &digests, &w, &err_seed) {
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

    // 3. Truncate u_i = 2^8 u_{1,i} + u_{0,i}
    let (u1_scaled, u1_fp, _u0_ints) = split_u_trunc(&fold_out.u_i);

    // 4. Compute P_s = <tilde_g_final, s_i> in R_{p,256} x F_{p^2}
    let pre_g = PrecomputedG256::from_g(&fold_out.g_final);
    let s_ntts: Vec<ShortNtt256> = (0..M_S_RINGS)
        .map(|c| ShortNtt256::from_i64_slice(&fold_out.s_i_ints[c * RING_DIM_256..(c + 1) * RING_DIM_256]))
        .collect();
    let p_s = pre_g.eval_from_ntts(&s_ntts);
    debug_assert_eq!(p_s[0], fold_out.v_final);
    let p_s_rest = p_s[1..].to_vec();

    // Base transcript absorbing u_{1,i} and P_s[1..256] once before retry loop (§2.4)
    let mut base_transcript = fold_out.transcript.clone();
    base_transcript.absorb_fp64(&u1_fp);
    base_transcript.absorb_ext2_slice(&p_s_rest);

    // 5. Prepare Pretzel iterative transport context
    let t_params = TransportParams::new_tenths(
        M_S_RINGS,
        N_ZK_RINGS_V2,
        SIGMA_0_TENTHS_V2,
        SIGMA_S_V2,
        SIGMA_E_V2,
        W_MAX_V2,
        B_MAX_Q60_V2,
    );
    let prep_wit = PreparedWitness::new(
        t_params,
        fold_out.s_i_ints.clone(),
        fold_out.e_i_ints.clone(),
    )
    .ok_or(ClientProveError::SamplingExhausted)?;

    let lead_sampler = EvenLeadingSampler::new_tenths(SIGMA_0_TENTHS_V2);
    let gauss_se = DiscreteGaussianSampler::with_sigma(SIGMA_S_V2 as i64, CDT_STEP_LOG2_V2);
    let quant = QuantizerParams::new(QUANT_LABEL_BITS_V2);
    let mut rng = SamplerRng::from_seed(b"FLUXE-PRETZEL-PROVE-RNG-V2", rng_seed_32b);

    let mut y_0 = [0i64; RING_DIM_256];
    let mut y_s = vec![0i64; M_S_SCALARS];
    let mut y_e = vec![0i64; M_E_SCALARS];

    for _attempt in 0..512 {
        // Sample y = (y_0 even, y_s, y_e)
        for slot in &mut y_0 {
            *slot = lead_sampler.sample_even_ct(&mut rng);
        }
        for slot in &mut y_s {
            *slot = gauss_se.sample_scalar_ct(&mut rng);
        }
        for slot in &mut y_e {
            *slot = gauss_se.sample_scalar_ct(&mut rng);
        }

        // Compute y_s forward NTTs ONCE (shared by A_0 * y_s AND <tilde_g, y_s>!)
        let y_s_ntts: Vec<ShortNtt256> = (0..M_S_RINGS)
            .map(|c| ShortNtt256::from_i64_slice(&y_s[c * RING_DIM_256..(c + 1) * RING_DIM_256]))
            .collect();
        let a0_ys = [
            Rq256LimbNtt::dot_short(&pp.fold.a0_ntt[0..M_S_RINGS], &y_s_ntts),
            Rq256LimbNtt::dot_short(&pp.fold.a0_ntt[M_S_RINGS..2 * M_S_RINGS], &y_s_ntts),
        ];

        // w_i = A_0 y_s - 2^8 u_{1,i} y_0 + y_e + delta mod p
        let mut u_labels = [0u64; U_LABEL_COEFFS];
        for r in 0..N_ZK_RINGS_V2 {
            let u1_y0 = u1_scaled[r].mul_by_short_i64(&y_0);
            for j in 0..RING_DIM_256 {
                let w_val = a0_ys[r].coeffs[j]
                    .sub(u1_y0.coeffs[j])
                    .add(Fp64::from_i64(y_e[r * RING_DIM_256 + j]))
                    .add(pp.delta[r].coeffs[j]);
                u_labels[r * RING_DIM_256 + j] = quant.q_label(w_val);
            }
        }

        // P_y = <tilde_g_final, y_s> - P_s * y_0
        let g_ys = pre_g.eval_from_ntts(&y_s_ntts);
        let ps_y0 = mul_ext2_rq256_by_short(&p_s, &y_0);
        let mut p_y = [Fp64Ext2::ZERO; RING_DIM_256];
        for j in 0..RING_DIM_256 {
            p_y[j] = g_ys[j] - ps_y0[j];
        }

        // Derive h_U = A_ring * bits(U_i), h_fold_i = Poseidon2(..., P_y), and c_i = Fold255(SHAKE256(...))
        let h_u = pp.a_ring.hash_u_labels(&u_labels);
        let mut tr_attempt = base_transcript.clone();
        tr_attempt.absorb_ext2_slice(&p_y);
        let h_fold = tr_attempt.squeeze_h_fold();
        let (_seed_c, c_i) = derive_fs_v2_challenge(pub_inputs, &h_u, &h_fold);
        let mut c_bool = [false; RING_DIM_256];
        for j in 0..RING_DIM_256 {
            c_bool[j] = c_i[j] != 0;
        }

        // Run constant-time Pretzel iterative transport
        let Some((z_0, z_s, _z_e, _dz0)) =
            prep_wit.transport_attempt(&y_0, &y_s, &y_e, &c_bool, &mut rng)
        else {
            continue;
        };

        // Check z_0 and z_s infinity bounds
        if z_0.iter().any(|&v| v.abs() > B_Z0_INF_V2) || z_s.iter().any(|&v| v.abs() > B_ZS_INF_V2)
        {
            continue;
        }

        // Compute public x_i = A_0 z_s - 2^8 u_{1,i} z_0 + delta mod p
        let z_s_ntts: Vec<ShortNtt256> = (0..M_S_RINGS)
            .map(|c| ShortNtt256::from_i64_slice(&z_s[c * RING_DIM_256..(c + 1) * RING_DIM_256]))
            .collect();
        let a0_zs = [
            Rq256LimbNtt::dot_short(&pp.fold.a0_ntt[0..M_S_RINGS], &z_s_ntts),
            Rq256LimbNtt::dot_short(&pp.fold.a0_ntt[M_S_RINGS..2 * M_S_RINGS], &z_s_ntts),
        ];

        let mut hints = [0i8; U_LABEL_COEFFS];
        let mut r_e = [0i64; N_ZK_ROWS_V2];
        let mut hint_ok = true;
        for r in 0..N_ZK_RINGS_V2 {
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
                if re_val.abs() > B_RE_INF_V2 {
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

        // Check Euclidean norm gate: ||z_s||_2^2 + ||r_e||_2^2 <= B_L2_SQ_V2
        let mut l2_sq = 0u128;
        for &v in &z_s {
            l2_sq += (v as i128 * v as i128) as u128;
        }
        for &v in &r_e {
            l2_sq += (v as i128 * v as i128) as u128;
        }
        if l2_sq > B_L2_SQ_V2 {
            continue;
        }

        // Encode proof
        let z_0_packed = pack_z0(&z_0);
        let z_s_packed = pack_zs(&z_s);
        let u_hints = encode_u_hints_v2(&hints);

        fold_out.s_i_ints.zeroize();
        fold_out.e_i_ints.zeroize();
        y_0.zeroize();
        y_s.zeroize();
        y_e.zeroize();

        let proof = ClientPqProofV2 {
            version: PROTOCOL_VERSION_V2,
            flags: 0,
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
            z_s_packed,
            u_hints,
        };
        debug_assert!(proof.to_bytes()?.len() <= MAX_CLIENT_PROOF_V2_BYTES);
        return Ok(proof);
    }

    fold_out.s_i_ints.zeroize();
    fold_out.e_i_ints.zeroize();
    y_0.zeroize();
    y_s.zeroize();
    y_e.zeroize();
    Err(ClientProveError::SamplingExhausted)
}

/// Full non-stubbed verifier for `ClientPqProofV2`, returning all verified & extracted
/// witness planes for downstream Stage-A `(G, V)` packing (`PROTOCOL_CONTRACT_V2.md` §3–§4).
pub fn verify_client_proof_v2_extract(
    pp: &ClientPublicParamsV2,
    pub_inputs: &PublicInputs,
    proof: &ClientPqProofV2,
) -> Result<VerifiedClientExtractV2, ClientVerifyError> {
    if proof.version != PROTOCOL_VERSION_V2 {
        return Err(ClientVerifyError::Wire(pq_wire::WireError::UnsupportedVersion));
    }
    if proof.flags != 0 || proof.reserved != [0u8; 14] {
        return Err(ClientVerifyError::Wire(pq_wire::WireError::NonZeroPadding));
    }
    if proof.p_s_rest.len() != RING_DIM_256 - 1 {
        return Err(ClientVerifyError::MalformedBody);
    }

    // 1. Decode & range-check z_0, z_s, hints, digests
    let z_0 = unpack_z0(&proof.z_0_packed)?;
    let z_s = unpack_zs(&proof.z_s_packed)?;
    let u_hints = decode_u_hints_v2(&proof.u_hints)?;
    let digests = SpendPublicDigests::from_bytes(&proof.digests_bytes)?;

    let fold_proof = FoldProofV2 {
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

    // 2. Verify C1 FoldProofV2 skeleton
    let mut fold_v = verify_fold_v2_skeleton(&pp.circuit, &pp.fold, pub_inputs, &fold_proof)?;

    // 3. Reconstruct u_{1,i}, u_{0,i}, and public x_i = A_0 z_s - 2^8 u_{1,i} z_0 + delta
    let (u1_scaled, u1_fp, u0_ints) = split_u_trunc(&fold_v.u_i);

    let z_s_ntts: Vec<ShortNtt256> = (0..M_S_RINGS)
        .map(|c| ShortNtt256::from_i64_slice(&z_s[c * RING_DIM_256..(c + 1) * RING_DIM_256]))
        .collect();
    let a0_zs = [
        Rq256LimbNtt::dot_short(&pp.fold.a0_ntt[0..M_S_RINGS], &z_s_ntts),
        Rq256LimbNtt::dot_short(&pp.fold.a0_ntt[M_S_RINGS..2 * M_S_RINGS], &z_s_ntts),
    ];

    // 4. Branchless UseHint -> U_i and residual r_e
    let quant = QuantizerParams::new(QUANT_LABEL_BITS_V2);
    let mut u_labels = [0u64; U_LABEL_COEFFS];
    let mut r_e = [0i64; N_ZK_ROWS_V2];
    for r in 0..N_ZK_RINGS_V2 {
        let u1_z0 = u1_scaled[r].mul_by_short_i64(&z_0);
        for j in 0..RING_DIM_256 {
            let idx = r * RING_DIM_256 + j;
            let x_val = a0_zs[r].coeffs[j]
                .sub(u1_z0.coeffs[j])
                .add(pp.delta[r].coeffs[j]);
            let label = quant.use_hint_branchless(x_val, u_hints[idx]);
            u_labels[idx] = label;
            let re_val = quant.recover_residual(label, x_val);
            if re_val.abs() > B_RE_INF_V2 {
                return Err(ClientVerifyError::NormBoundExceeded);
            }
            r_e[idx] = re_val;
        }
    }

    // 5. Verify Euclidean norm bound ||z_s||_2^2 + ||r_e||_2^2 <= B_L2_SQ_V2
    let mut l2_sq = 0u128;
    for &v in &z_s {
        l2_sq += (v as i128 * v as i128) as u128;
    }
    for &v in &r_e {
        l2_sq += (v as i128 * v as i128) as u128;
    }
    if l2_sq > B_L2_SQ_V2 {
        return Err(ClientVerifyError::NormBoundExceeded);
    }
    let l2_slack = (B_L2_SQ_V2 - l2_sq) as u64;

    // 6. Coupled linear check: P_y = <tilde_g_final, z_s> - P_s * z_0
    let mut p_s = [Fp64Ext2::ZERO; RING_DIM_256];
    p_s[0] = fold_v.v_final;
    p_s[1..].copy_from_slice(&proof.p_s_rest);

    let pre_g = PrecomputedG256::from_g(&fold_v.g_final);
    let g_zs = pre_g.eval_from_ntts(&z_s_ntts);
    let ps_z0 = mul_ext2_rq256_by_short(&p_s, &z_0);
    let mut p_y = [Fp64Ext2::ZERO; RING_DIM_256];
    for j in 0..RING_DIM_256 {
        p_y[j] = g_zs[j] - ps_z0[j];
    }

    // 7. Recompute h_fold_i, h_U, and 4-perm SHAKE256 -> c_i in C_255
    fold_v.transcript.absorb_fp64(&u1_fp);
    fold_v.transcript.absorb_ext2_slice(&proof.p_s_rest);
    fold_v.transcript.absorb_ext2_slice(&p_y);
    let h_fold = fold_v.transcript.squeeze_h_fold();

    let h_u = pp.a_ring.hash_u_labels(&u_labels);
    let (seed_c, c_i) = derive_fs_v2_challenge(pub_inputs, &h_u, &h_fold);
    if !is_valid_c255(&c_i) {
        return Err(ClientVerifyError::InvalidStage1Hash);
    }

    // 8. Verify parity(z_0) == c_i
    for j in 0..RING_DIM_256 {
        let parity = (z_0[j].rem_euclid(2)) as u8;
        if parity != c_i[j] {
            return Err(ClientVerifyError::InvalidCommitmentEquation);
        }
    }

    Ok(VerifiedClientExtractV2 {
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

/// Full non-stubbed verifier for `ClientPqProofV2`.
pub fn verify_client_proof_v2(
    pub_inputs: &PublicInputs,
    proof: &ClientPqProofV2,
    pp: &ClientPublicParamsV2,
) -> Result<(), ClientVerifyError> {
    verify_client_proof_v2_extract(pp, pub_inputs, proof).map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pq_spend_circuit::{MerklePath, NoteWitness};
    use pq_wire::DUMMY_NOOP_PUB;

    fn sample_valid_spend_v2(params: &CircuitParams, seed: u8) -> (SpendWitness, PublicInputs) {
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
        let quant = QuantizerParams::new(QUANT_LABEL_BITS_V2);
        // Check Trap #3 UseHint boundaries at w in {0, 2^19 - 1, 2^19, p - 2^19, p - 1}
        for raw in [
            0u64,
            1,
            127,
            128,
            255,
            (1u64 << 19) - 1,
            1u64 << 19,
            MODULUS - 129,
            MODULUS - 128,
            MODULUS - 127,
            MODULUS - 2,
            MODULUS - 1,
        ] {
            let u = Fp64::from_canonical_u64(raw);
            let (u1, u0) = power2_round_d8(u);
            assert!(u1 < (1u64 << 56), "u1 overflow at {raw}");
            assert!((-128..=127).contains(&u0), "u0 out of range at {raw}: {u0}");
            let recon = Fp64::from_u64(u1 << 8).add(Fp64::from_i64(u0));
            assert_eq!(recon, u, "power2_round_d8 mismatch at {raw}");

            let label = quant.q_label(u);
            assert!(label < (1u64 << QUANT_LABEL_BITS_V2));
            let c_val = quant.center(label);
            let eps = QuantizerParams::center_diff_mod_p(u, c_val);
            assert!((-262_144..=262_143).contains(&eps), "eps={eps} at raw={raw}");
        }
    }

    #[test]
    fn v2_prove_verify_spend_dummy_and_adversarial_tamper() {
        let pp = ClientPublicParamsV2::from_seed([0x77u8; 32]);
        let (wit, pub_inputs) = sample_valid_spend_v2(&pp.circuit, 0x01);

        let t0 = std::time::Instant::now();
        let proof = prove_client_proof_v2(&pp, &pub_inputs, &wit, &[0x55u8; 32]).unwrap();
        let prove_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let bytes = proof.to_bytes().unwrap();

        let t1 = std::time::Instant::now();
        let decoded = ClientPqProofV2::from_bytes(&bytes).unwrap();
        let extract = verify_client_proof_v2_extract(&pp, &pub_inputs, &decoded).unwrap();
        let verify_ms = t1.elapsed().as_secs_f64() * 1000.0;

        std::println!(
            "ClientPqProofV2 (valid spend): size={} B ({:.2} KiB, max {} B), hints={} B, prove={prove_ms:.1} ms, verify={verify_ms:.1} ms, l2={:.1}",
            bytes.len(),
            bytes.len() as f64 / 1024.0,
            MAX_CLIENT_PROOF_V2_BYTES,
            proof.u_hints.len(),
            (extract.l2_sq as f64).sqrt()
        );
        assert!(bytes.len() <= MAX_CLIENT_PROOF_V2_BYTES);
        assert!(proof.u_hints.len() <= CLIENT_V2_MAX_HINTS_BYTES);

        // Verify exact Stage-A congruence equation (PROTOCOL_CONTRACT_V2.md §4.4 item 5):
        // A_0 z_s - (u_i - u_0) z_0 + delta + r_e == 2^19 U_i + 2^18 mod p
        let z_s_ntts: Vec<ShortNtt256> = (0..M_S_RINGS)
            .map(|c| ShortNtt256::from_i64_slice(&extract.z_s[c * RING_DIM_256..(c + 1) * RING_DIM_256]))
            .collect();
        let a0_zs = [
            Rq256LimbNtt::dot_short(&pp.fold.a0_ntt[0..M_S_RINGS], &z_s_ntts),
            Rq256LimbNtt::dot_short(&pp.fold.a0_ntt[M_S_RINGS..2 * M_S_RINGS], &z_s_ntts),
        ];
        for r in 0..N_ZK_RINGS_V2 {
            let mut u_minus_u0 = [Fp64::ZERO; RING_DIM_256];
            for j in 0..RING_DIM_256 {
                u_minus_u0[j] = extract.u_i[r].coeffs[j]
                    .sub(Fp64::from_i64(extract.u0_ints[r * RING_DIM_256 + j]));
            }
            let prod = Rq256::from_coeffs(u_minus_u0).mul_by_short_i64(&extract.z_0);
            for j in 0..RING_DIM_256 {
                let idx = r * RING_DIM_256 + j;
                let lhs = a0_zs[r].coeffs[j]
                    .sub(prod.coeffs[j])
                    .add(pp.delta[r].coeffs[j])
                    .add(Fp64::from_i64(extract.r_e[idx]));
                let rhs = Fp64::from_canonical_u64((extract.u_labels[idx] << 19) + (1u64 << 18));
                assert_eq!(lhs, rhs, "Stage-A UseHint congruence mismatch at {idx}");
            }
        }

        // DUMMY_NOOP_PUB roundtrip
        let dummy_wit = SpendWitness::dummy_noop();
        let dummy_proof =
            prove_client_proof_v2(&pp, &DUMMY_NOOP_PUB, &dummy_wit, &[0x66u8; 32]).unwrap();
        let dummy_bytes = dummy_proof.to_bytes().unwrap();
        std::println!(
            "ClientPqProofV2 (DUMMY_NOOP_PUB): size={} B ({:.2} KiB), hints={} B",
            dummy_bytes.len(),
            dummy_bytes.len() as f64 / 1024.0,
            dummy_proof.u_hints.len()
        );
        verify_client_proof_v2(&DUMMY_NOOP_PUB, &dummy_proof, &pp).unwrap();

        // Adversarial tampers MUST all fail
        let mut bad_pub = pub_inputs;
        bad_pub.fee += 1;
        assert!(verify_client_proof_v2(&bad_pub, &proof, &pp).is_err());

        let mut bad_z0 = proof.clone();
        bad_z0.z_0_packed[0] ^= 0x01;
        assert!(verify_client_proof_v2(&pub_inputs, &bad_z0, &pp).is_err());

        let mut bad_zs = proof.clone();
        bad_zs.z_s_packed[10] ^= 0x04;
        assert!(verify_client_proof_v2(&pub_inputs, &bad_zs, &pp).is_err());

        let mut bad_ps = proof.clone();
        bad_ps.p_s_rest[0] += Fp64Ext2::ONE;
        assert!(verify_client_proof_v2(&pub_inputs, &bad_ps, &pp).is_err());

        let mut bad_hints = proof.clone();
        bad_hints.u_hints[0] ^= 0x01;
        assert!(verify_client_proof_v2(&pub_inputs, &bad_hints, &pp).is_err());
    }

    #[test]
    fn v2_statistical_zk_10000_samples_at_locked_sigma40k() {
        // Locked PROTOCOL_CONTRACT_V2.md §3.2 parameters: sigma_0=2.6, sigma_s=sigma_e=40_000, ell=16, m=2, w_max=128
        let params = TransportParams::new_tenths(
            M_S_RINGS,
            N_ZK_RINGS_V2,
            SIGMA_0_TENTHS_V2,
            SIGMA_S_V2,
            SIGMA_E_V2,
            W_MAX_V2,
            B_MAX_Q60_V2,
        );
        // Two completely distinct witnesses (typical spend norm ~18k vs zero witness)
        let mut s0 = vec![0i64; M_S_SCALARS];
        let mut e0 = vec![0i64; M_E_SCALARS];
        for i in 0..M_S_SCALARS {
            s0[i] = if i % 3 == 0 { 320 } else if i % 3 == 1 { -280 } else { 150 };
        }
        for i in 0..M_E_SCALARS {
            e0[i] = if i % 2 == 0 { 420 } else { -420 };
        }
        let s1 = vec![0i64; M_S_SCALARS];
        let e1 = vec![0i64; M_E_SCALARS];

        let prep0 = PreparedWitness::new(params, s0, e0).unwrap();
        let prep1 = PreparedWitness::new(params, s1, e1).unwrap();
        let lead_sampler = EvenLeadingSampler::new_tenths(SIGMA_0_TENTHS_V2);
        let gauss_se = DiscreteGaussianSampler::with_sigma(SIGMA_S_V2 as i64, CDT_STEP_LOG2_V2);

        let mut c_bits = [false; RING_DIM_256];
        for k in 0..128 {
            c_bits[k * 2] = true;
        }

        const SAMPLES: usize = 10_000;
        const CHUNKS: usize = 8;
        const PER_CHUNK: usize = SAMPLES / CHUNKS;
        const BINS: usize = 20;
        let sigma_s = SIGMA_S_V2 as i64;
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
            let mut y0 = [0i64; RING_DIM_256];
            let mut ys = vec![0i64; M_S_SCALARS];
            let mut ye = vec![0i64; M_E_SCALARS];
            for _ in 0..PER_CHUNK {
                loop {
                    attempts += 1;
                    for slot in &mut y0 {
                        *slot = lead_sampler.sample_even_ct(&mut rng);
                    }
                    for slot in &mut ys {
                        *slot = gauss_se.sample_scalar_ct(&mut rng);
                    }
                    for slot in &mut ye {
                        *slot = gauss_se.sample_scalar_ct(&mut rng);
                    }
                    if let Some((z0, zs, _ze, _dz0)) =
                        prep.transport_attempt(&y0, &ys, &ye, &c_bits, &mut rng)
                    {
                        debug_assert_eq!(z0[0].rem_euclid(2) == 1, c_bits[0]);
                        counts[bin_of(zs[0])] += 1;
                        break;
                    }
                }
            }
            (counts, attempts)
        };

        let p0 = &prep0;
        let p1 = &prep1;
        let rc = &run_chunk;
        let mut counts0 = [0usize; BINS];
        let mut counts1 = [0usize; BINS];
        let mut attempts0 = 0usize;
        let mut attempts1 = 0usize;
        std::thread::scope(|sc| {
            let h0: Vec<_> = (0..CHUNKS)
                .map(|c| {
                    let sb = 0x31u8.wrapping_add(c as u8);
                    sc.spawn(move || rc(p0, b"V2-ZK-40K-W0", sb))
                })
                .collect();
            let h1: Vec<_> = (0..CHUNKS)
                .map(|c| {
                    let sb = 0x41u8.wrapping_add(c as u8);
                    sc.spawn(move || rc(p1, b"V2-ZK-40K-W1", sb))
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
            let p0_b = c0 / (SAMPLES as f64);
            let p1_b = c1 / (SAMPLES as f64);
            kl_sym += 0.5 * (p0_b * (p0_b / p1_b).ln() + p1_b * (p1_b / p0_b).ln());
        }
        std::println!(
            "V2 Pretzel 10k ZK test (sigma_0=2.6, sigma_s=40k, ell=16): avg_retries(w0)={avg_m0:.4}, avg_retries(w1)={avg_m1:.4}, chi2={chi2:.4} (df=19), sym_KL={kl_sym:.6}"
        );
        assert!(chi2 < 45.0, "chi2 {chi2:.3} too large");
        assert!(kl_sym < 0.003, "sym_KL {kl_sym:.6} too large");
    }
}
