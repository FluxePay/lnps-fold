//! Orthogonal Gate 2 Challenger — Shard 1 (`fluxe-pq-client` V3 Wire, Golomb-Rice `k=15`,
//! 1-Step `p1/p2` Fold, & Verifier Soundness).
//!
//! Permanent adversarial regression probes covering:
//! 1. Non-canonical `ClientPqProofV3` headers: non-zero `reserved` bytes (`[0..14]`), unknown flag bits
//!    (`flags & !FLAG_ZS_RAW != 0`), truncated & over-extended byte buffers, non-canonical `Fp64` limbs,
//!    and structural length mismatches.
//! 2. Adversarial Golomb-Rice `k=15` bitstreams: `-0` encoding, overlong unary quotient (`q > 7`),
//!    truncated unary run, non-zero padding bits in final unary byte, extra trailing bytes,
//!    `|z_s[j]| > 250_000` (GR & raw), and exact boundary toggling `FLAG_ZS_RAW` vs GR at `19,456 B`.
//! 3. Cryptographic verification tamper probes on a real valid `ClientPqProofV3`
//!    (`verify_client_proof_v3_extract`) + differential extraction checks against `verify_fold_v3_skeleton`
//!    and scalar `A_ring` reference.
//! 4. Negative domain/version confusion across V1/V2/V3 wire envelopes and FS/matrix domains.

use pq_fold::v3::{
    DOMAIN_A0_V3, DOMAIN_A1_V3, DOMAIN_FOLD_V3, K1_BLOCKS_V3, K2_BLOCKS_V3, M_S_SCALARS_V3,
    verify_fold_v3_skeleton,
};
use pq_lnps_zk::v2::{
    ClientPublicParamsV2, decode_u_hints_v2, encode_u_hints_v2, pack_z0, prove_client_proof_v2,
    unpack_z0,
};
use pq_lnps_zk::v3::{
    B_L2_SQ_V3, B_RE_INF_V3, B_Z0_INF_V3, B_ZS_INF_V3, ClientPublicParamsV3, DOMAIN_DELTA_V3,
    prove_client_proof_v3, verify_client_proof_v3, verify_client_proof_v3_extract,
};
use pq_lnps_zk::{ClientVerifyError, DOMAIN_LNPS_BIND};
use pq_ring::{Fp64, Fp64Ext2, MODULUS, RING_DIM_256};
use pq_spend_circuit::{CircuitParams, MerklePath, NoteWitness, SpendWitness};
use pq_wire::v2::{
    ARingPrehash as ARingPrehashV2, ClientPqProofV2, DOMAIN_ARING_V2, DOMAIN_FS_V2, DOMAIN_PUB_V2,
    PROTOCOL_VERSION_V2, compute_d_pub_v2, derive_fs_v2_challenge,
};
use pq_wire::v3::{
    ARingPrehashV3, B_ZS_V3, CLIENT_V3_DIGESTS_BYTES, CLIENT_V3_FIXED_BYTES,
    CLIENT_V3_MAX_HINTS_BYTES, CLIENT_V3_P1_COEFFS, CLIENT_V3_P2_COEFFS, CLIENT_V3_PS_REST_COEFFS,
    CLIENT_V3_R1_COL_ROUNDS, CLIENT_V3_R1_ROW_ROUNDS, CLIENT_V3_R2_ROUNDS, CLIENT_V3_T1_COEFFS,
    CLIENT_V3_U2_COEFFS, CLIENT_V3_Z0_PACKED_BYTES, CLIENT_V3_ZS_LO15_BYTES,
    CLIENT_V3_ZS_MIN_GR_BYTES, CLIENT_V3_ZS_RAW_BYTES, CLIENT_V3_ZS_SIGNS_BYTES, ClientPqProofV3,
    DOMAIN_ARING_V3, DOMAIN_FS_V3, DOMAIN_PUB_V3, FLAG_ZS_RAW, H_U_COEFFS,
    MAX_CLIENT_PROOF_V3_BYTES, PROTOCOL_VERSION_V3, U_LABEL_BITS, U_LABEL_CHUNKS, U_LABEL_COEFFS,
    compute_d_pub_v3, decode_zs_v3, derive_fs_v3_challenge, encode_zs_raw_v3, encode_zs_v3,
    is_valid_c255,
};
use pq_wire::{ClientPqProof, DUMMY_NOOP_PUB, PublicInputs, WireError};

fn sample_valid_spend(circuit: &CircuitParams, seed: u8) -> (SpendWitness, PublicInputs) {
    let nk = [[seed ^ 0x11; 32], [seed ^ 0x12; 32]];
    let in0 = NoteWitness {
        value: 1_200_000,
        asset_id: 9,
        owner_pk: [seed ^ 0x22; 32],
        rho: [seed ^ 0x33; 32],
        r_cm: [seed ^ 0x44; 32],
    };
    let in1 = NoteWitness {
        value: 800_000,
        asset_id: 9,
        owner_pk: [seed ^ 0x55; 32],
        rho: [seed ^ 0x66; 32],
        r_cm: [seed ^ 0x77; 32],
    };
    let cm0 = circuit.ajtai_note_commit(&in0);
    let cm1 = circuit.ajtai_note_commit(&in1);
    let mut p0_sibs = [[Fp64::ZERO; 14]; 32];
    let mut p1_sibs = [[Fp64::ZERO; 14]; 32];
    let mut cur0 = cm0;
    let mut cur1 = cm1;
    for lvl in 0..31 {
        p0_sibs[lvl] = [Fp64::from_u64((lvl as u64) + 5); 14];
        p1_sibs[lvl] = [Fp64::from_u64((lvl as u64) + 47); 14];
        cur0 = circuit.ajtai_merkle_compress(&cur0, &p0_sibs[lvl]);
        cur1 = circuit.ajtai_merkle_compress(&p1_sibs[lvl], &cur1);
    }
    p0_sibs[31] = cur1;
    p1_sibs[31] = cur0;

    let wit = SpendWitness {
        in_notes: [in0, in1],
        out_notes: [
            NoteWitness {
                value: 1_350_000,
                asset_id: 9,
                owner_pk: [seed ^ 0x88; 32],
                rho: [seed ^ 0x99; 32],
                r_cm: [seed ^ 0xAA; 32],
            },
            NoteWitness {
                value: 635_000,
                asset_id: 9,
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
        fee: 15_000,
    };
    let (pub_inputs, _) = wit.compute_public_inputs(circuit).unwrap();
    (wit, pub_inputs)
}

fn minimal_syntactic_v3_proof() -> ClientPqProofV3 {
    let z_s = vec![0i64; M_S_SCALARS_V3];
    let (flags, z_s_coded) = encode_zs_v3(&z_s).unwrap();
    assert_eq!(flags, 0);
    assert_eq!(z_s_coded.len(), CLIENT_V3_ZS_MIN_GR_BYTES);
    ClientPqProofV3 {
        version: PROTOCOL_VERSION_V3,
        flags,
        reserved: [0u8; 14],
        digests_bytes: [0u8; CLIENT_V3_DIGESTS_BYTES],
        t1: vec![Fp64::ONE; CLIENT_V3_T1_COEFFS],
        r1_row_sc: vec![[Fp64Ext2::ZERO; 3]; CLIENT_V3_R1_ROW_ROUNDS],
        r1_row_evals: [Fp64Ext2::ZERO; 3],
        r1_col_sc: vec![[Fp64Ext2::ZERO; 2]; CLIENT_V3_R1_COL_ROUNDS],
        r1_col_w_eval: Fp64Ext2::ZERO,
        p1_coeffs: vec![Fp64Ext2::ZERO; CLIENT_V3_P1_COEFFS],
        u2: vec![Fp64::from_u64(3); CLIENT_V3_U2_COEFFS],
        r2_sc: vec![[Fp64Ext2::ZERO; 2]; CLIENT_V3_R2_ROUNDS],
        r2_w_eval: Fp64Ext2::ZERO,
        p2_coeffs: vec![Fp64Ext2::ZERO; CLIENT_V3_P2_COEFFS],
        p_s_rest: vec![Fp64Ext2::ZERO; CLIENT_V3_PS_REST_COEFFS],
        z_0_packed: [0u8; CLIENT_V3_Z0_PACKED_BYTES],
        z_s_coded,
        u_hints: vec![0u8; 64],
    }
}

fn manual_encode_gr_unchecked(z_s: &[i64]) -> Vec<u8> {
    assert_eq!(z_s.len(), M_S_SCALARS_V3);
    let mut signs = vec![0u8; CLIENT_V3_ZS_SIGNS_BYTES];
    let mut lo15 = vec![0u8; CLIENT_V3_ZS_LO15_BYTES];
    let mut unary = Vec::new();

    let mut lo_bit_pos = 0usize;
    let mut u_byte = 0u8;
    let mut u_bit = 0u8;

    for (j, &val) in z_s.iter().enumerate() {
        let abs = val.unsigned_abs();
        if val < 0 {
            signs[j >> 3] |= 1u8 << (j & 7);
        }
        let low = abs & 0x7FFF;
        for b in 0..15 {
            if (low >> b) & 1 != 0 {
                lo15[lo_bit_pos >> 3] |= 1u8 << (lo_bit_pos & 7);
            }
            lo_bit_pos += 1;
        }
        let q = (abs >> 15) as usize;
        for _ in 0..q {
            u_byte |= 1u8 << u_bit;
            u_bit += 1;
            if u_bit == 8 {
                unary.push(u_byte);
                u_byte = 0;
                u_bit = 0;
            }
        }
        u_bit += 1;
        if u_bit == 8 {
            unary.push(u_byte);
            u_byte = 0;
            u_bit = 0;
        }
    }
    if u_bit > 0 {
        unary.push(u_byte);
    }

    let mut out = Vec::with_capacity(CLIENT_V3_ZS_SIGNS_BYTES + CLIENT_V3_ZS_LO15_BYTES + unary.len());
    out.extend_from_slice(&signs);
    out.extend_from_slice(&lo15);
    out.extend_from_slice(&unary);
    out
}

#[test]
fn v3_non_canonical_headers_flags_and_buffer_bounds() {
    let pp = ClientPublicParamsV3::from_seed([0xA1u8; 32]);
    let base = minimal_syntactic_v3_proof();
    let base_bytes = base.to_bytes().unwrap();
    assert_eq!(ClientPqProofV3::from_bytes(&base_bytes).unwrap(), base);

    // 1. Every single byte of reserved[0..14] (wire offsets 2..16) must be strictly zero
    for res_idx in 0..14 {
        for mask in [0x01u8, 0x80u8, 0xFFu8] {
            let mut bad_wire = base_bytes.clone();
            bad_wire[2 + res_idx] = mask;
            assert_eq!(
                ClientPqProofV3::from_bytes(&bad_wire),
                Err(WireError::NonZeroPadding),
                "reserved[{res_idx}] = {mask:#x} was not rejected by from_bytes"
            );

            let mut bad_struct = base.clone();
            bad_struct.reserved[res_idx] = mask;
            assert_eq!(
                bad_struct.to_bytes(),
                Err(WireError::NonZeroPadding),
                "reserved[{res_idx}] = {mask:#x} was not rejected by to_bytes"
            );
            assert_eq!(
                verify_client_proof_v3_extract(&pp, &DUMMY_NOOP_PUB, &bad_struct).unwrap_err(),
                ClientVerifyError::Wire(WireError::NonZeroPadding)
            );
        }
    }

    // 2. Unknown flag bits (anything outside FLAG_ZS_RAW = 0x01)
    for bad_flag in [0x02u8, 0x03, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0xFE, 0xFF] {
        assert!(decode_zs_v3(bad_flag, &base.z_s_coded).is_err());

        let mut bad_wire = base_bytes.clone();
        bad_wire[1] = bad_flag;
        assert!(
            ClientPqProofV3::from_bytes(&bad_wire).is_err(),
            "flag {bad_flag:#x} accepted by from_bytes"
        );

        let mut bad_struct = base.clone();
        bad_struct.flags = bad_flag;
        assert_eq!(bad_struct.to_bytes(), Err(WireError::NonZeroPadding));
        assert_eq!(
            verify_client_proof_v3_extract(&pp, &DUMMY_NOOP_PUB, &bad_struct).unwrap_err(),
            ClientVerifyError::Wire(WireError::NonZeroPadding)
        );
    }

    // 3. Truncated byte buffers
    for trunc_len in [
        0usize,
        1,
        15,
        16,
        CLIENT_V3_FIXED_BYTES - 1,
        CLIENT_V3_FIXED_BYTES,
        base_bytes.len() - base.u_hints.len() - 1,
        base_bytes.len() - 1,
    ] {
        assert_eq!(
            ClientPqProofV3::from_bytes(&base_bytes[..trunc_len]),
            Err(WireError::InvalidLength),
            "truncated buffer len={trunc_len} unexpectedly succeeded"
        );
    }

    // 4. Over-extended byte buffers and length-field spoofing
    for pad_byte in [0x00u8, 0x01u8, 0xFFu8] {
        let mut ext = base_bytes.clone();
        ext.push(pad_byte);
        assert_eq!(
            ClientPqProofV3::from_bytes(&ext),
            Err(WireError::InvalidLength)
        );
    }

    let too_large = vec![PROTOCOL_VERSION_V3; MAX_CLIENT_PROOF_V3_BYTES + 1];
    assert_eq!(
        ClientPqProofV3::from_bytes(&too_large),
        Err(WireError::InvalidLength)
    );

    // Spoof hints_len = CLIENT_V3_MAX_HINTS_BYTES + 1 = 129 with matching total buffer length
    {
        let mut spoof = base_bytes.clone();
        let len_off = CLIENT_V3_FIXED_BYTES - 4;
        spoof[len_off + 2..len_off + 4].copy_from_slice(&((CLIENT_V3_MAX_HINTS_BYTES + 1) as u16).to_le_bytes());
        spoof.resize(CLIENT_V3_FIXED_BYTES + base.z_s_coded.len() + CLIENT_V3_MAX_HINTS_BYTES + 1, 0);
        assert_eq!(
            ClientPqProofV3::from_bytes(&spoof),
            Err(WireError::InvalidLength)
        );
    }

    // Spoof z_s_len = u16::MAX, hints_len = 128 inside <= MAX_CLIENT_PROOF_V3_BYTES buffer
    {
        let mut spoof = base_bytes.clone();
        let len_off = CLIENT_V3_FIXED_BYTES - 4;
        spoof[len_off..len_off + 2].copy_from_slice(&u16::MAX.to_le_bytes());
        spoof[len_off + 2..len_off + 4].copy_from_slice(&(CLIENT_V3_MAX_HINTS_BYTES as u16).to_le_bytes());
        assert_eq!(
            ClientPqProofV3::from_bytes(&spoof),
            Err(WireError::InvalidLength)
        );
    }

    // 5. Non-canonical Fp64 field elements (>= MODULUS) across all wire sections
    let section_offsets: &[(&str, usize)] = &[
        ("digests_bytes", 16),
        ("t1", 16 + CLIENT_V3_DIGESTS_BYTES),
        (
            "r1_row_sc",
            16 + CLIENT_V3_DIGESTS_BYTES + CLIENT_V3_T1_COEFFS * 8,
        ),
        (
            "r1_row_evals",
            16 + CLIENT_V3_DIGESTS_BYTES
                + CLIENT_V3_T1_COEFFS * 8
                + CLIENT_V3_R1_ROW_ROUNDS * 3 * 16,
        ),
        (
            "r1_col_sc",
            16 + CLIENT_V3_DIGESTS_BYTES
                + CLIENT_V3_T1_COEFFS * 8
                + (CLIENT_V3_R1_ROW_ROUNDS * 3 + 3) * 16,
        ),
        (
            "r1_col_w_eval",
            16 + CLIENT_V3_DIGESTS_BYTES
                + CLIENT_V3_T1_COEFFS * 8
                + (CLIENT_V3_R1_ROW_ROUNDS * 3 + 3) * 16
                + CLIENT_V3_R1_COL_ROUNDS * 2 * 16,
        ),
        (
            "p1_coeffs",
            16 + CLIENT_V3_DIGESTS_BYTES
                + CLIENT_V3_T1_COEFFS * 8
                + (CLIENT_V3_R1_ROW_ROUNDS * 3 + 3) * 16
                + (CLIENT_V3_R1_COL_ROUNDS * 2 + 1) * 16,
        ),
        (
            "u2",
            16 + CLIENT_V3_DIGESTS_BYTES
                + CLIENT_V3_T1_COEFFS * 8
                + (CLIENT_V3_R1_ROW_ROUNDS * 3 + 3) * 16
                + (CLIENT_V3_R1_COL_ROUNDS * 2 + 1) * 16
                + CLIENT_V3_P1_COEFFS * 16,
        ),
        (
            "r2_sc",
            16 + CLIENT_V3_DIGESTS_BYTES
                + CLIENT_V3_T1_COEFFS * 8
                + (CLIENT_V3_R1_ROW_ROUNDS * 3 + 3) * 16
                + (CLIENT_V3_R1_COL_ROUNDS * 2 + 1) * 16
                + CLIENT_V3_P1_COEFFS * 16
                + CLIENT_V3_U2_COEFFS * 8,
        ),
        (
            "r2_w_eval",
            16 + CLIENT_V3_DIGESTS_BYTES
                + CLIENT_V3_T1_COEFFS * 8
                + (CLIENT_V3_R1_ROW_ROUNDS * 3 + 3) * 16
                + (CLIENT_V3_R1_COL_ROUNDS * 2 + 1) * 16
                + CLIENT_V3_P1_COEFFS * 16
                + CLIENT_V3_U2_COEFFS * 8
                + CLIENT_V3_R2_ROUNDS * 2 * 16,
        ),
        (
            "p2_coeffs",
            16 + CLIENT_V3_DIGESTS_BYTES
                + CLIENT_V3_T1_COEFFS * 8
                + (CLIENT_V3_R1_ROW_ROUNDS * 3 + 3) * 16
                + (CLIENT_V3_R1_COL_ROUNDS * 2 + 1) * 16
                + CLIENT_V3_P1_COEFFS * 16
                + CLIENT_V3_U2_COEFFS * 8
                + (CLIENT_V3_R2_ROUNDS * 2 + 1) * 16,
        ),
        (
            "p_s_rest",
            16 + CLIENT_V3_DIGESTS_BYTES
                + CLIENT_V3_T1_COEFFS * 8
                + (CLIENT_V3_R1_ROW_ROUNDS * 3 + 3) * 16
                + (CLIENT_V3_R1_COL_ROUNDS * 2 + 1) * 16
                + CLIENT_V3_P1_COEFFS * 16
                + CLIENT_V3_U2_COEFFS * 8
                + (CLIENT_V3_R2_ROUNDS * 2 + 1) * 16
                + CLIENT_V3_P2_COEFFS * 16,
        ),
    ];
    for &(label, off) in section_offsets {
        for bad_val in [MODULUS, MODULUS + 1, u64::MAX] {
            let mut bad_wire = base_bytes.clone();
            bad_wire[off..off + 8].copy_from_slice(&bad_val.to_le_bytes());
            assert_eq!(
                ClientPqProofV3::from_bytes(&bad_wire),
                Err(WireError::NonCanonicalFieldElement),
                "section {label} failed to reject non-canonical {bad_val}"
            );
        }
    }

    // 6. Struct-level malformed vector lengths rejected cleanly by to_bytes() and verifier
    let mut bad = base.clone();
    bad.t1.pop();
    assert_eq!(bad.to_bytes(), Err(WireError::InvalidLength));
    assert!(verify_client_proof_v3_extract(&pp, &DUMMY_NOOP_PUB, &bad).is_err());

    let mut bad = base.clone();
    bad.p1_coeffs.push(Fp64Ext2::ZERO);
    assert_eq!(bad.to_bytes(), Err(WireError::InvalidLength));
    assert!(verify_client_proof_v3_extract(&pp, &DUMMY_NOOP_PUB, &bad).is_err());

    let mut bad = base.clone();
    bad.u2.pop();
    assert_eq!(bad.to_bytes(), Err(WireError::InvalidLength));
    assert!(verify_client_proof_v3_extract(&pp, &DUMMY_NOOP_PUB, &bad).is_err());

    let mut bad = base.clone();
    bad.p2_coeffs.pop();
    assert_eq!(bad.to_bytes(), Err(WireError::InvalidLength));
    assert!(verify_client_proof_v3_extract(&pp, &DUMMY_NOOP_PUB, &bad).is_err());

    let mut bad = base.clone();
    bad.p_s_rest.pop();
    assert_eq!(bad.to_bytes(), Err(WireError::InvalidLength));
    assert!(verify_client_proof_v3_extract(&pp, &DUMMY_NOOP_PUB, &bad).is_err());

    let mut bad = base.clone();
    bad.r1_row_sc.pop();
    assert_eq!(bad.to_bytes(), Err(WireError::InvalidLength));
    assert!(verify_client_proof_v3_extract(&pp, &DUMMY_NOOP_PUB, &bad).is_err());

    let mut bad = base.clone();
    bad.r1_col_sc.pop();
    assert_eq!(bad.to_bytes(), Err(WireError::InvalidLength));
    assert!(verify_client_proof_v3_extract(&pp, &DUMMY_NOOP_PUB, &bad).is_err());

    let mut bad = base.clone();
    bad.r2_sc.pop();
    assert_eq!(bad.to_bytes(), Err(WireError::InvalidLength));
    assert!(verify_client_proof_v3_extract(&pp, &DUMMY_NOOP_PUB, &bad).is_err());

    let mut bad = base.clone();
    bad.u_hints = vec![0u8; 63];
    assert!(verify_client_proof_v3_extract(&pp, &DUMMY_NOOP_PUB, &bad).is_err());

    let mut bad = base.clone();
    bad.u_hints = vec![0u8; CLIENT_V3_MAX_HINTS_BYTES + 1];
    assert_eq!(bad.to_bytes(), Err(WireError::InvalidLength));
    assert!(verify_client_proof_v3_extract(&pp, &DUMMY_NOOP_PUB, &bad).is_err());
}

#[test]
fn v3_adversarial_golomb_rice_k15_and_raw_boundary() {
    // Baseline all-zero GR stream: 8192 unary 0-bits -> 1024 B unary -> 17,408 B total
    let zeros = vec![0i64; M_S_SCALARS_V3];
    let (z_flags, z_coded) = encode_zs_v3(&zeros).unwrap();
    assert_eq!(z_flags, 0);
    assert_eq!(z_coded.len(), CLIENT_V3_ZS_MIN_GR_BYTES);
    assert_eq!(decode_zs_v3(0, &z_coded).unwrap(), zeros);

    // 1. -0 encoding (sign=1, abs=0) at j=0, j=4095, and j=8191
    for &(byte_idx, bit) in &[(0usize, 0u8), (4095 >> 3, (4095 & 7) as u8), (1023usize, 7u8)] {
        let mut neg_zero = z_coded.clone();
        neg_zero[byte_idx] |= 1u8 << bit;
        assert_eq!(
            decode_zs_v3(0, &neg_zero),
            Err(WireError::InvalidLength),
            "-0 at sign byte {byte_idx} bit {bit} must be rejected"
        );

        let mut proof = minimal_syntactic_v3_proof();
        proof.z_s_coded = neg_zero;
        assert_eq!(proof.to_bytes(), Err(WireError::InvalidLength));
    }

    // 2. Overlong unary quotient (q > 7)
    // 2a. q = 8 (8 ones + 0) at start of unary stream (needs extra unary byte)
    let mut with_extra_q = zeros.clone();
    with_extra_q[0] = 32_768; // q=1 -> 8193 unary bits = 1025 B unary
    let (f_ex, c_ex) = encode_zs_v3(&with_extra_q).unwrap();
    assert_eq!(f_ex, 0);
    {
        let mut overlong_start = c_ex.clone();
        overlong_start[CLIENT_V3_ZS_SIGNS_BYTES + CLIENT_V3_ZS_LO15_BYTES] = 0xFF;
        assert_eq!(decode_zs_v3(0, &overlong_start), Err(WireError::InvalidLength));
    }
    // 2b. q = 8 straddling a byte boundary mid-stream (4 ones at high nibble of byte N, 4 ones at low nibble of byte N+1)
    {
        let mut v = zeros.clone();
        for i in 0..8 {
            v[i] = 32_768; // +8 unary bits -> 1025 B unary
        }
        let (_, c_mid) = encode_zs_v3(&v).unwrap();
        let mut bad_mid = c_mid.clone();
        let u_start = CLIENT_V3_ZS_SIGNS_BYTES + CLIENT_V3_ZS_LO15_BYTES;
        bad_mid[u_start + 100] = 0xF0;
        bad_mid[u_start + 101] = 0x0F;
        assert_eq!(decode_zs_v3(0, &bad_mid), Err(WireError::InvalidLength));
    }
    // 2c. All-ones unary stream
    {
        let mut all_ones = z_coded.clone();
        for b in &mut all_ones[CLIENT_V3_ZS_SIGNS_BYTES + CLIENT_V3_ZS_LO15_BYTES..] {
            *b = 0xFF;
        }
        assert_eq!(decode_zs_v3(0, &all_ones), Err(WireError::InvalidLength));
    }

    // 3. Truncated unary run
    // 3a. Truncate 1 byte from a stream whose unary length > 1024 (so total len >= 17,408 B)
    {
        let mut v = zeros.clone();
        for i in 0..16 {
            v[i] = 32_768; // +16 unary bits -> 1026 B unary -> 17,410 B total
        }
        let (_, mut c) = encode_zs_v3(&v).unwrap();
        assert_eq!(c.len(), CLIENT_V3_ZS_MIN_GR_BYTES + 2);
        c.pop(); // 17,409 B >= MIN_GR_BYTES, but unary ends early!
        assert_eq!(decode_zs_v3(0, &c), Err(WireError::InvalidLength));
    }
    // 3b. Final unary byte ends with u_bits_left = 7 all-1s (q = 7 with NO terminating 0 bit)
    {
        let mut v = zeros.clone();
        v[0] = 32_768; // 1 extra bit -> total unary bits = 8,193 -> 1,025 B
        let (_, mut c) = encode_zs_v3(&v).unwrap();
        // Last byte originally has 1 bit used (j=8191's 0-bit at bit 0) and 7 zero padding bits.
        // Set bits 0..7 all to 1 -> 8 ones, or set j=8191 at bit 1 with 7 ones (q=7 truncated)
        let last = c.len() - 1;
        c[last] = 0xFF;
        assert_eq!(decode_zs_v3(0, &c), Err(WireError::InvalidLength));

        // Exact 7-bit all-1s at bit 1..7 of last byte (j=8190 terminates at bit 0 = 0, j=8191 has 7 ones with no 0):
        let mut v2 = zeros.clone();
        v2[0] = 2 * 32_768; // q=2 -> 2 extra bits -> total 8,194 bits -> j=8191 starts at bit 1 of byte 1024
        let (_, mut c2) = encode_zs_v3(&v2).unwrap();
        let last2 = c2.len() - 1;
        // Bit 0 is j=8190's terminating 0; bits 1..=7 are 7 ones (truncated q=7 run with no 0-bit)
        c2[last2] = 0xFE;
        assert_eq!(decode_zs_v3(0, &c2), Err(WireError::InvalidLength));
    }

    // 4. Non-zero padding bits in final unary byte (every padding bit position 1..=7)
    {
        let mut v = zeros.clone();
        v[0] = 32_768; // 8,193 unary bits -> final byte has 1 valid bit (bit 0) and 7 padding bits (bits 1..=7)
        let (_, valid) = encode_zs_v3(&v).unwrap();
        assert_eq!(decode_zs_v3(0, &valid).unwrap(), v);
        let last = valid.len() - 1;
        for pad_bit in 1..8u8 {
            let mut bad_pad = valid.clone();
            bad_pad[last] |= 1u8 << pad_bit;
            assert_eq!(
                decode_zs_v3(0, &bad_pad),
                Err(WireError::InvalidLength),
                "non-zero unary padding bit {pad_bit} was accepted"
            );
        }
    }

    // 5. Extra trailing bytes & GR min/max length bounds
    {
        let mut extra_zero = z_coded.clone();
        extra_zero.push(0x00);
        assert_eq!(decode_zs_v3(0, &extra_zero), Err(WireError::InvalidLength));

        let mut extra_nonzero = z_coded.clone();
        extra_nonzero.push(0x80);
        assert_eq!(decode_zs_v3(0, &extra_nonzero), Err(WireError::InvalidLength));

        let mut too_short = z_coded.clone();
        too_short.pop();
        assert_eq!(too_short.len(), CLIENT_V3_ZS_MIN_GR_BYTES - 1);
        assert_eq!(decode_zs_v3(0, &too_short), Err(WireError::InvalidLength));
    }

    // 6. |z_s[j]| > 250_000 in both encoder, GR decoder, and RAW decoder
    {
        let mut over_pos = zeros.clone();
        over_pos[0] = B_ZS_V3 + 1;
        assert_eq!(encode_zs_v3(&over_pos), Err(WireError::InvalidLength));
        assert_eq!(encode_zs_raw_v3(&over_pos), Err(WireError::InvalidLength));

        let mut over_neg = zeros.clone();
        over_neg[M_S_SCALARS_V3 - 1] = -(B_ZS_V3 + 1);
        assert_eq!(encode_zs_v3(&over_neg), Err(WireError::InvalidLength));
        assert_eq!(encode_zs_raw_v3(&over_neg), Err(WireError::InvalidLength));

        // Craft GR stream with abs = 250_001 (q=7, low=20_625) at j=0 and at j=8191, both + and -
        for &idx in &[0usize, M_S_SCALARS_V3 - 1] {
            for &sign in &[1i64, -1i64] {
                let mut v = zeros.clone();
                v[idx] = sign * (B_ZS_V3 + 1);
                let bad_gr = manual_encode_gr_unchecked(&v);
                assert!(bad_gr.len() < CLIENT_V3_ZS_RAW_BYTES);
                assert_eq!(decode_zs_v3(0, &bad_gr), Err(WireError::InvalidLength));

                // Also abs = (7 << 15) | 0x7FFF = 262_143
                v[idx] = sign * 262_143;
                let bad_gr_max = manual_encode_gr_unchecked(&v);
                assert_eq!(decode_zs_v3(0, &bad_gr_max), Err(WireError::InvalidLength));
            }
        }

        // Craft RAW stream with u = 500_001 (represents +250_001) and u = 0x7_FFFF at j=0 and j=8191
        let base_raw = encode_zs_raw_v3(&zeros).unwrap();
        for &idx in &[0usize, M_S_SCALARS_V3 - 1] {
            for &bad_u in &[500_001u64, 0x7_FFFFu64] {
                let mut bad_raw = base_raw.clone();
                let bit_start = idx * 19;
                for b in 0..19 {
                    let byte = (bit_start + b) >> 3;
                    let bit = (bit_start + b) & 7;
                    bad_raw[byte] &= !(1u8 << bit);
                    if ((bad_u >> b) & 1) != 0 {
                        bad_raw[byte] |= 1u8 << bit;
                    }
                }
                assert_eq!(
                    decode_zs_v3(FLAG_ZS_RAW, &bad_raw),
                    Err(WireError::InvalidLength)
                );
            }
        }
        assert_eq!(
            decode_zs_v3(FLAG_ZS_RAW, &base_raw[..CLIENT_V3_ZS_RAW_BYTES - 1]),
            Err(WireError::InvalidLength)
        );
        let mut raw_plus1 = base_raw.clone();
        raw_plus1.push(0);
        assert_eq!(
            decode_zs_v3(FLAG_ZS_RAW, &raw_plus1),
            Err(WireError::InvalidLength)
        );
    }

    // 7. Exact boundary toggling FLAG_ZS_RAW vs GR at 19,456 B:
    // signs(1,024) + lo15(15,360) = 16,384 B.
    // GR requires unary.len() < 3,072 B, i.e., unary_bits <= 3,071 * 8 = 24,568 bits.
    // Since 8,192 scalars take 8,192 + sum(q_j) unary bits:
    // - sum(q_j) = 16,376 => 24,568 bits = 3,071 B unary => total 19,455 B (< 19,456 B) => GR (flags = 0)
    // - sum(q_j) = 16,377 => 24,569 bits = 3,072 B unary => total 19,456 B (>= 19,456 B) => RAW (flags = FLAG_ZS_RAW)
    let make_with_sum_q = |target_sum_q: usize| -> Vec<i64> {
        let mut v = vec![0i64; M_S_SCALARS_V3];
        let mut rem = target_sum_q;
        let mut idx = 0usize;
        while rem > 0 {
            let q = rem.min(7) as i64;
            let sign = if idx % 2 == 0 { 1 } else { -1 };
            v[idx] = sign * ((q << 15) + 1);
            rem -= q as usize;
            idx += 1;
        }
        v
    };

    // 16,375 -> 24,567 bits -> 3,071 B unary -> 19,455 B GR
    let v_16375 = make_with_sum_q(16_375);
    let (f_75, c_75) = encode_zs_v3(&v_16375).unwrap();
    assert_eq!(f_75, 0);
    assert_eq!(c_75.len(), CLIENT_V3_ZS_RAW_BYTES - 1);
    assert_eq!(decode_zs_v3(f_75, &c_75).unwrap(), v_16375);

    // 16,376 -> 24,568 bits -> 3,071 B unary exact -> 19,455 B GR (exact max GR length!)
    let v_16376 = make_with_sum_q(16_376);
    let (f_76, c_76) = encode_zs_v3(&v_16376).unwrap();
    assert_eq!(f_76, 0);
    assert_eq!(c_76.len(), CLIENT_V3_ZS_RAW_BYTES - 1);
    assert_eq!(decode_zs_v3(f_76, &c_76).unwrap(), v_16376);

    // 16,377 -> 24,569 bits -> 3,072 B unary -> 19,456 B -> MUST toggle to FLAG_ZS_RAW!
    let v_16377 = make_with_sum_q(16_377);
    let (f_77, c_77) = encode_zs_v3(&v_16377).unwrap();
    assert_eq!(f_77, FLAG_ZS_RAW);
    assert_eq!(c_77.len(), CLIENT_V3_ZS_RAW_BYTES);
    assert_eq!(decode_zs_v3(f_77, &c_77).unwrap(), v_16377);

    // Manual 19,456 B GR stream for sum_q = 16,377 MUST be rejected when flags = 0
    let manual_gr_19456 = manual_encode_gr_unchecked(&v_16377);
    assert_eq!(manual_gr_19456.len(), CLIENT_V3_ZS_RAW_BYTES);
    assert_eq!(decode_zs_v3(0, &manual_gr_19456), Err(WireError::InvalidLength));

    // Wire-level roundtrip of both sides of the 19,455 / 19,456 boundary inside ClientPqProofV3
    let mut p_gr_max = minimal_syntactic_v3_proof();
    p_gr_max.flags = f_76;
    p_gr_max.z_s_coded = c_76;
    let b_gr_max = p_gr_max.to_bytes().unwrap();
    assert_eq!(ClientPqProofV3::from_bytes(&b_gr_max).unwrap(), p_gr_max);

    let mut p_raw_min = minimal_syntactic_v3_proof();
    p_raw_min.flags = f_77;
    p_raw_min.z_s_coded = c_77;
    let b_raw_min = p_raw_min.to_bytes().unwrap();
    assert_eq!(ClientPqProofV3::from_bytes(&b_raw_min).unwrap(), p_raw_min);

    let mut p_gr_illegal = minimal_syntactic_v3_proof();
    p_gr_illegal.flags = 0;
    p_gr_illegal.z_s_coded = manual_gr_19456;
    assert_eq!(p_gr_illegal.to_bytes(), Err(WireError::InvalidLength));
}

#[test]
fn v3_cryptographic_tamper_probes_and_extract_invariants() {
    let pp = ClientPublicParamsV3::from_seed([0x57u8; 32]);
    let (wit, pub_inputs) = sample_valid_spend(&pp.circuit, 0x73);
    let proof = prove_client_proof_v3(&pp, &pub_inputs, &wit, &[0x91u8; 32]).unwrap();
    let wire = proof.to_bytes().unwrap();
    assert!(wire.len() <= MAX_CLIENT_PROOF_V3_BYTES);
    let decoded = ClientPqProofV3::from_bytes(&wire).unwrap();
    assert_eq!(decoded, proof);

    let extract = verify_client_proof_v3_extract(&pp, &pub_inputs, &decoded).unwrap();

    // 0. Differential invariants on VerifiedClientExtractV3
    // 0a. Non-factored fold verifier matches extracted u_i and v_final == p_s[0]
    let fold_full = verify_fold_v3_skeleton(&pp.circuit, &pp.fold, &pub_inputs, &extract.fold_proof).unwrap();
    assert_eq!(fold_full.u_i, extract.u_i);
    assert_eq!(fold_full.v_final, extract.p_s[0]);

    // 0b. Naive negacyclic ring inner product sum_r (tilde_g_r(X) * z_{s,r}(X)) - p_s * z_0 == extract.p_y
    let mut naive_g_zs = [Fp64Ext2::ZERO; RING_DIM_256];
    for ring in 0..(M_S_SCALARS_V3 / RING_DIM_256) {
        let g_slice = &fold_full.g_final[ring * RING_DIM_256..(ring + 1) * RING_DIM_256];
        let z_slice = &extract.z_s[ring * RING_DIM_256..(ring + 1) * RING_DIM_256];
        let mut tilde_g = [Fp64Ext2::ZERO; RING_DIM_256];
        tilde_g[0] = g_slice[0];
        for t in 1..RING_DIM_256 {
            tilde_g[RING_DIM_256 - t] = -g_slice[t];
        }
        for i in 0..RING_DIM_256 {
            for j in 0..RING_DIM_256 {
                let z_fp = Fp64::from_i64(z_slice[j]);
                let term = tilde_g[i].mul_base(z_fp);
                let sum_idx = i + j;
                if sum_idx < RING_DIM_256 {
                    naive_g_zs[sum_idx] += term;
                } else {
                    naive_g_zs[sum_idx - RING_DIM_256] -= term;
                }
            }
        }
    }
    let mut naive_ps_z0 = [Fp64Ext2::ZERO; RING_DIM_256];
    for i in 0..RING_DIM_256 {
        for j in 0..RING_DIM_256 {
            let zj = Fp64::from_i64(extract.z_0[j]);
            let sum_idx = i + j;
            if sum_idx < RING_DIM_256 {
                naive_ps_z0[sum_idx] += extract.p_s[i].mul_base(zj);
            } else {
                naive_ps_z0[sum_idx - RING_DIM_256] -= extract.p_s[i].mul_base(zj);
            }
        }
    }
    for j in 0..RING_DIM_256 {
        assert_eq!(naive_g_zs[j] - naive_ps_z0[j], extract.p_y[j]);
    }

    // 0c. Naive reference A_ring * bits(u_labels) == extract.h_u
    for r in 0..H_U_COEFFS {
        let mut expected = Fp64::ZERO;
        for ring_idx in 0..2 {
            for bit_plane in 0..U_LABEL_BITS {
                let s = ring_idx * U_LABEL_BITS + bit_plane;
                for t in 0..RING_DIM_256 {
                    let bit = (extract.u_labels[ring_idx * RING_DIM_256 + t] >> bit_plane) & 1;
                    if bit != 0 {
                        let idx = ((r * U_LABEL_CHUNKS + s) * RING_DIM_256 + t)
                            % pp.a_ring.a_base.len();
                        expected = expected.add(pp.a_ring.a_base[idx]);
                    }
                }
            }
        }
        assert_eq!(extract.h_u[r], expected);
    }

    // 0d. FS challenge & norm accounting
    let (seed_c_chk, c_i_chk) = derive_fs_v3_challenge(&pub_inputs, &extract.h_u, &extract.h_fold);
    assert_eq!(seed_c_chk, extract.seed_c);
    assert_eq!(c_i_chk, extract.c_i);
    assert!(is_valid_c255(&extract.c_i));
    let mut calc_l2 = 0u128;
    for &v in &extract.z_s {
        assert!(v.abs() <= B_ZS_INF_V3);
        calc_l2 += (v as i128 * v as i128) as u128;
    }
    for &v in &extract.r_e {
        assert!(v.abs() <= B_RE_INF_V3);
        calc_l2 += (v as i128 * v as i128) as u128;
    }
    assert_eq!(calc_l2, extract.l2_sq);
    assert!(extract.l2_sq <= B_L2_SQ_V3);
    assert_eq!(B_L2_SQ_V3 - extract.l2_sq, extract.l2_slack as u128);

    // 1. Mutate t1
    for idx in [0usize, CLIENT_V3_T1_COEFFS / 2, CLIENT_V3_T1_COEFFS - 1] {
        let mut p = decoded.clone();
        p.t1[idx] = p.t1[idx].add(Fp64::ONE);
        assert!(verify_client_proof_v3_extract(&pp, &pub_inputs, &p).is_err());
    }

    // 2. Mutate r1_row_sc, r1_row_evals, r1_col_sc, r1_col_w_eval
    for round in [0usize, CLIENT_V3_R1_ROW_ROUNDS - 1] {
        for slot in 0..3 {
            let mut p = decoded.clone();
            p.r1_row_sc[round][slot].c0 = p.r1_row_sc[round][slot].c0.add(Fp64::ONE);
            assert!(verify_client_proof_v3_extract(&pp, &pub_inputs, &p).is_err());
        }
    }
    for slot in 0..3 {
        let mut p = decoded.clone();
        p.r1_row_evals[slot].c1 = p.r1_row_evals[slot].c1.add(Fp64::ONE);
        assert!(verify_client_proof_v3_extract(&pp, &pub_inputs, &p).is_err());
    }
    for round in [0usize, CLIENT_V3_R1_COL_ROUNDS - 1] {
        for slot in 0..2 {
            let mut p = decoded.clone();
            p.r1_col_sc[round][slot].c0 = p.r1_col_sc[round][slot].c0.add(Fp64::ONE);
            assert!(verify_client_proof_v3_extract(&pp, &pub_inputs, &p).is_err());
        }
    }
    {
        let mut p = decoded.clone();
        p.r1_col_w_eval.c0 = p.r1_col_w_eval.c0.add(Fp64::ONE);
        assert!(verify_client_proof_v3_extract(&pp, &pub_inputs, &p).is_err());
    }

    // 3. Mutate p1_coeffs (first, middle, last)
    for idx in [0usize, CLIENT_V3_P1_COEFFS / 2, CLIENT_V3_P1_COEFFS - 1] {
        let mut p = decoded.clone();
        p.p1_coeffs[idx].c0 = p.p1_coeffs[idx].c0.add(Fp64::ONE);
        assert!(verify_client_proof_v3_extract(&pp, &pub_inputs, &p).is_err());
    }

    // 4. Mutate u2 (first, middle, last)
    for idx in [0usize, CLIENT_V3_U2_COEFFS / 2, CLIENT_V3_U2_COEFFS - 1] {
        let mut p = decoded.clone();
        p.u2[idx] = p.u2[idx].add(Fp64::ONE);
        assert!(verify_client_proof_v3_extract(&pp, &pub_inputs, &p).is_err());
    }

    // 5. Mutate r2_sc, r2_w_eval, p2_coeffs, p_s_rest
    for round in [0usize, CLIENT_V3_R2_ROUNDS - 1] {
        for slot in 0..2 {
            let mut p = decoded.clone();
            p.r2_sc[round][slot].c1 = p.r2_sc[round][slot].c1.add(Fp64::ONE);
            assert!(verify_client_proof_v3_extract(&pp, &pub_inputs, &p).is_err());
        }
    }
    {
        let mut p = decoded.clone();
        p.r2_w_eval.c1 = p.r2_w_eval.c1.add(Fp64::ONE);
        assert!(verify_client_proof_v3_extract(&pp, &pub_inputs, &p).is_err());
    }
    for idx in [0usize, CLIENT_V3_P2_COEFFS / 2, CLIENT_V3_P2_COEFFS - 1] {
        let mut p = decoded.clone();
        p.p2_coeffs[idx].c1 = p.p2_coeffs[idx].c1.add(Fp64::ONE);
        assert!(verify_client_proof_v3_extract(&pp, &pub_inputs, &p).is_err());
    }
    for idx in [0usize, CLIENT_V3_PS_REST_COEFFS - 1] {
        let mut p = decoded.clone();
        p.p_s_rest[idx].c0 = p.p_s_rest[idx].c0.add(Fp64::ONE);
        assert!(verify_client_proof_v3_extract(&pp, &pub_inputs, &p).is_err());
    }

    // 6. Mutate z_0: parity flip (c_i mismatch), parity-preserving +/-2 shift, and out-of-range 63
    {
        // 6a. Parity flip on z_0[0] (stays within [-B_Z0_INF_V3, B_Z0_INF_V3])
        let mut z0_flip = unpack_z0(&decoded.z_0_packed).unwrap();
        z0_flip[0] = if z0_flip[0] < B_Z0_INF_V3 {
            z0_flip[0] + 1
        } else {
            z0_flip[0] - 1
        };
        let mut p = decoded.clone();
        p.z_0_packed = pack_z0(&z0_flip);
        assert!(verify_client_proof_v3_extract(&pp, &pub_inputs, &p).is_err());

        // 6b. Parity-preserving shift (+/- 2) on z_0[0] (still invalidates x_val, r_e, p_y, c_i)
        let mut z0_even_shift = unpack_z0(&decoded.z_0_packed).unwrap();
        z0_even_shift[0] = if z0_even_shift[0] + 2 <= B_Z0_INF_V3 {
            z0_even_shift[0] + 2
        } else {
            z0_even_shift[0] - 2
        };
        let mut p2 = decoded.clone();
        p2.z_0_packed = pack_z0(&z0_even_shift);
        assert!(verify_client_proof_v3_extract(&pp, &pub_inputs, &p2).is_err());

        // 6c. Out-of-range 6-bit lane = 63 (0x3F) at lane 0 and lane 255
        let mut p_oob0 = decoded.clone();
        p_oob0.z_0_packed[0] |= 0x3F;
        assert_eq!(
            verify_client_proof_v3_extract(&pp, &pub_inputs, &p_oob0).unwrap_err(),
            ClientVerifyError::NormBoundExceeded
        );
        let mut p_oob_last = decoded.clone();
        p_oob_last.z_0_packed[CLIENT_V3_Z0_PACKED_BYTES - 1] |= 0xFC;
        assert_eq!(
            verify_client_proof_v3_extract(&pp, &pub_inputs, &p_oob_last).unwrap_err(),
            ClientVerifyError::NormBoundExceeded
        );
    }

    // 7. Mutate u_hints (mask bit flip, canonical hint change, trailing sign bit tamper, all-+1 hints)
    {
        let mut p_raw = decoded.clone();
        p_raw.u_hints[0] ^= 0x01;
        assert!(verify_client_proof_v3_extract(&pp, &pub_inputs, &p_raw).is_err());

        let mut hints = decode_u_hints_v2(&decoded.u_hints).unwrap();
        hints[0] = match hints[0] {
            0 => 1,
            1 => -1,
            _ => 0,
        };
        let mut p_canon = decoded.clone();
        p_canon.u_hints = encode_u_hints_v2(&hints);
        assert!(verify_client_proof_v3_extract(&pp, &pub_inputs, &p_canon).is_err());

        // All +1 hints (max 128 B canonical hint stream)
        let mut p_all1 = decoded.clone();
        p_all1.u_hints = encode_u_hints_v2(&[1i8; U_LABEL_COEFFS]);
        assert_eq!(p_all1.u_hints.len(), CLIENT_V3_MAX_HINTS_BYTES);
        assert!(verify_client_proof_v3_extract(&pp, &pub_inputs, &p_all1).is_err());

        // Non-zero trailing padding bit in sign byte of u_hints (when nz % 8 != 0)
        let mut hints_1nz = [0i8; U_LABEL_COEFFS];
        hints_1nz[0] = 1;
        let mut bad_hints = encode_u_hints_v2(&hints_1nz);
        assert_eq!(bad_hints.len(), 65);
        bad_hints[64] |= 0x02; // unused padding bit in sign byte
        let mut p_pad = decoded.clone();
        p_pad.u_hints = bad_hints;
        assert_eq!(
            verify_client_proof_v3_extract(&pp, &pub_inputs, &p_pad).unwrap_err(),
            ClientVerifyError::MalformedBody
        );
    }

    // 8. Mutate z_s (small perturbation, r_e residual overflow, L2 norm overflow)
    {
        let mut zs_plus1 = extract.z_s.clone();
        zs_plus1[0] = if zs_plus1[0] < B_ZS_INF_V3 {
            zs_plus1[0] + 1
        } else {
            zs_plus1[0] - 1
        };
        let (f, c) = encode_zs_v3(&zs_plus1).unwrap();
        let mut p = decoded.clone();
        p.flags = f;
        p.z_s_coded = c;
        assert!(verify_client_proof_v3_extract(&pp, &pub_inputs, &p).is_err());

        // L2 norm > B_L2_SQ_V3 = 33_000_000_000_000 while staying within [-250_000, 250_000]
        // 600 entries at 250_000 -> 600 * 62.5e9 = 37.5e12 > 33e12
        let mut zs_big = extract.z_s.clone();
        for slot in zs_big.iter_mut().take(600) {
            *slot = B_ZS_INF_V3;
        }
        let (f_big, c_big) = encode_zs_v3(&zs_big).unwrap();
        let mut p_big = decoded.clone();
        p_big.flags = f_big;
        p_big.z_s_coded = c_big;
        assert!(verify_client_proof_v3_extract(&pp, &pub_inputs, &p_big).is_err());
    }

    // 9. Mutate digests_bytes (all 5 Ajtai public digests)
    for digest_idx in 0..5 {
        let mut p = decoded.clone();
        let off = digest_idx * 112;
        let orig = u64::from_le_bytes(p.digests_bytes[off..off + 8].try_into().unwrap());
        let mutated = Fp64::from_canonical_u64(orig).add(Fp64::ONE).to_u64();
        p.digests_bytes[off..off + 8].copy_from_slice(&mutated.to_le_bytes());
        assert!(verify_client_proof_v3_extract(&pp, &pub_inputs, &p).is_err());
    }

    // 10. Mutate every PublicInputs field (fee, merkle_root, nullifier_0/1, out_commitment_0/1, DUMMY_NOOP_PUB)
    {
        let mut bad_fee = pub_inputs;
        bad_fee.fee = pub_inputs.fee.wrapping_add(1);
        assert!(verify_client_proof_v3_extract(&pp, &bad_fee, &decoded).is_err());

        let mut bad_fee_msb = pub_inputs;
        bad_fee_msb.fee ^= 1u64 << 63;
        assert!(verify_client_proof_v3_extract(&pp, &bad_fee_msb, &decoded).is_err());

        let mut bad_root = pub_inputs;
        bad_root.merkle_root[0] ^= 0x01;
        assert!(verify_client_proof_v3_extract(&pp, &bad_root, &decoded).is_err());

        let mut bad_nf0 = pub_inputs;
        bad_nf0.nullifier_0[15] ^= 0x80;
        assert!(verify_client_proof_v3_extract(&pp, &bad_nf0, &decoded).is_err());

        let mut bad_nf1 = pub_inputs;
        bad_nf1.nullifier_1[31] ^= 0x01;
        assert!(verify_client_proof_v3_extract(&pp, &bad_nf1, &decoded).is_err());

        let mut bad_cm0 = pub_inputs;
        bad_cm0.out_commitment_0[0] ^= 0x40;
        assert!(verify_client_proof_v3_extract(&pp, &bad_cm0, &decoded).is_err());

        let mut bad_cm1 = pub_inputs;
        bad_cm1.out_commitment_1[31] ^= 0x02;
        assert!(verify_client_proof_v3_extract(&pp, &bad_cm1, &decoded).is_err());

        assert!(verify_client_proof_v3_extract(&pp, &DUMMY_NOOP_PUB, &decoded).is_err());
    }

    // 11. Wrong ClientPublicParamsV3 seed must fail cleanly
    let wrong_pp = ClientPublicParamsV3::from_seed([0x58u8; 32]);
    assert!(verify_client_proof_v3(&pub_inputs, &decoded, &wrong_pp).is_err());

    // 12. DUMMY_NOOP_PUB V3 roundtrip and cross-public-input rejection
    let dummy_wit = SpendWitness::dummy_noop();
    let dummy_proof = prove_client_proof_v3(&pp, &DUMMY_NOOP_PUB, &dummy_wit, &[0xA5u8; 32]).unwrap();
    let dummy_wire = dummy_proof.to_bytes().unwrap();
    let dummy_decoded = ClientPqProofV3::from_bytes(&dummy_wire).unwrap();
    verify_client_proof_v3_extract(&pp, &DUMMY_NOOP_PUB, &dummy_decoded).unwrap();
    assert!(verify_client_proof_v3_extract(&pp, &pub_inputs, &dummy_decoded).is_err());
    let mut bad_dummy_dig = dummy_decoded.clone();
    bad_dummy_dig.digests_bytes[0] ^= 1;
    assert!(verify_client_proof_v3_extract(&pp, &DUMMY_NOOP_PUB, &bad_dummy_dig).is_err());
}

#[test]
fn v3_negative_domain_and_version_confusion() {
    let seed = [0x61u8; 32];
    let pp_v2 = ClientPublicParamsV2::from_seed(seed);
    let pp_v3 = ClientPublicParamsV3::from_seed(seed);

    let (wit_v2, pub_v2) = sample_valid_spend(&pp_v2.circuit, 0x29);
    let proof_v2 = prove_client_proof_v2(&pp_v2, &pub_v2, &wit_v2, &[0x31u8; 32]).unwrap();
    let v2_bytes = proof_v2.to_bytes().unwrap();

    let (wit_v3, pub_v3) = sample_valid_spend(&pp_v3.circuit, 0x29);
    let proof_v3 = prove_client_proof_v3(&pp_v3, &pub_v3, &wit_v3, &[0x31u8; 32]).unwrap();
    let v3_bytes = proof_v3.to_bytes().unwrap();

    // 1. Passing V2 bytes into V3 decoder must reject with UnsupportedVersion
    assert_eq!(
        ClientPqProofV3::from_bytes(&v2_bytes),
        Err(WireError::UnsupportedVersion)
    );

    // 2. Patching V2 version byte to 3 must STILL fail V3 wire parsing or verification
    let mut patched_v2 = v2_bytes.clone();
    patched_v2[0] = PROTOCOL_VERSION_V3;
    if let Ok(confused) = ClientPqProofV3::from_bytes(&patched_v2) {
        assert!(verify_client_proof_v3_extract(&pp_v3, &pub_v2, &confused).is_err());
    }

    // 3. Passing V3 bytes into V2 / V1 decoders must fail cleanly
    assert_eq!(
        ClientPqProofV2::from_bytes(&v3_bytes),
        Err(WireError::InvalidLength)
    );
    assert_eq!(
        ClientPqProof::from_bytes(&v3_bytes),
        Err(WireError::InvalidLength)
    );

    // 4. Wrong magic/version bytes (0, 1, 2, 4, 255) rejected by V3 wire & verifier
    for bad_ver in [0u8, 1, PROTOCOL_VERSION_V2, 4, 255] {
        let mut bad_wire = v3_bytes.clone();
        bad_wire[0] = bad_ver;
        assert_eq!(
            ClientPqProofV3::from_bytes(&bad_wire),
            Err(WireError::UnsupportedVersion)
        );

        let mut bad_struct = proof_v3.clone();
        bad_struct.version = bad_ver;
        assert_eq!(bad_struct.to_bytes(), Err(WireError::UnsupportedVersion));
        assert_eq!(
            verify_client_proof_v3_extract(&pp_v3, &pub_v3, &bad_struct).unwrap_err(),
            ClientVerifyError::Wire(WireError::UnsupportedVersion)
        );
    }

    // 5. Domain separation tags and derived cryptographic objects differ strictly between V1/V2/V3
    assert_ne!(DOMAIN_FS_V3.as_slice(), DOMAIN_FS_V2.as_slice());
    assert_ne!(DOMAIN_ARING_V3, DOMAIN_ARING_V2);
    assert_ne!(DOMAIN_PUB_V3.as_slice(), DOMAIN_PUB_V2.as_slice());
    assert_ne!(DOMAIN_DELTA_V3, DOMAIN_LNPS_BIND);
    assert_ne!(DOMAIN_A1_V3, b"FLUXE-PQ-A1-V2");
    assert_ne!(DOMAIN_A0_V3, b"FLUXE-PQ-A0-V2");
    assert_ne!(DOMAIN_FOLD_V3, b"FLUXE-PQ-FOLD-V2");
    assert_eq!(K1_BLOCKS_V3, 4);
    assert_eq!(K2_BLOCKS_V3, 4);

    let ar2 = ARingPrehashV2::from_seed(seed);
    let ar3 = ARingPrehashV3::from_seed(seed);
    assert_ne!(ar2.a_base[..32], ar3.a_base[..32]);

    let h_u = [Fp64::from_u64(42); H_U_COEFFS];
    let h_fold = [Fp64::from_u64(7); 4];
    let (sc2, c2) = derive_fs_v2_challenge(&pub_v3, &h_u, &h_fold);
    let (sc3, c3) = derive_fs_v3_challenge(&pub_v3, &h_u, &h_fold);
    assert_ne!(sc2, sc3);
    assert_ne!(c2, c3);

    assert_ne!(
        compute_d_pub_v2(&[pub_v3]),
        compute_d_pub_v3(&[pub_v3])
    );
}
