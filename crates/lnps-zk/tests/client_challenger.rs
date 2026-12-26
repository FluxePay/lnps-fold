//! Adversarial regression probes for canonical `lnps-fold` wire format, Golomb-Rice `k=15`,
//! 2-level fold (`K1=4, K2=8, m_s=16`), 2-level parallel `Poseidon2-Q64` bulk pre-hash,
//! parity-by-construction `z_0 = 2*q_0 + c_i`, and verifier soundness.
//!
//! Covers:
//! 1. Non-canonical `ClientPqProof` headers: non-zero `reserved` bytes (`[0..14]`), unknown flag bits
//!    (`flags & !FLAG_ZS_RAW != 0`), truncated & over-extended byte buffers, non-canonical `Fp64` limbs,
//!    and structural length mismatches.
//! 2. Adversarial Golomb-Rice `k=15` bitstreams: `-0` encoding, overlong unary quotient (`q > 7`),
//!    truncated unary run, non-zero padding bits in final unary byte, extra trailing bytes,
//!    `|z_s[j]| > 250_000` (GR & raw), and exact boundary toggling `FLAG_ZS_RAW` vs GR at `9,728 B`.
//! 3. Cryptographic verification tamper probes on a real valid `ClientPqProof`
//!    (`verify_client_proof_extract`) + differential extraction checks against `verify_fold_skeleton`,
//!    2-level parallel `Poseidon2-Q64` bulk pre-hash, unified `FoldTranscript` (`80` sequential perms),
//!    and `z_0 = 2 * q_0 + c_i` parity-by-construction invariants.
//! 4. Version byte rejection and domain separation checks.


#[cfg(all(not(feature = "mimalloc"), not(target_arch = "wasm32")))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

use lnps_fold::{
    DOMAIN_TAG_TAIL, FOLD_TRANSCRIPT_SEQUENTIAL_PERMS, K1_BLOCKS, K2_BLOCKS, M_S_RINGS,
    M_S_SCALARS, verify_fold_skeleton,
};
use lnps_zk::{
    B_RE, B_ZS, B2_SQ, ClientPublicParams, ClientVerifyError, Q0_MAX, Q0_MIN, Z0_MAX, Z0_MIN,
    build_challenge_tail, decode_u_hints, encode_u_hints, pack_q0, pack_z0, prove_client_proof,
    q0_from_z0_and_c, unpack_q0, unpack_z0, verify_client_proof, verify_client_proof_extract,
    z0_from_q0_and_c,
};
use lnps_ring::{Fp64, Fp64Ext2, MODULUS, RING_DIM_256};
use lnps_spend_circuit::{CircuitParams, MerklePath, NoteWitness, SpendWitness};
use lnps_wire::{
    B_ZS as WIRE_B_ZS, CLIENT_DIGESTS_BYTES, CLIENT_FIXED_BYTES, CLIENT_MAX_HINTS_BYTES,
    CLIENT_P1_COEFFS, CLIENT_P2_COEFFS, CLIENT_PS_REST_COEFFS, CLIENT_Q0_PACKED_BYTES,
    CLIENT_R1_COL_ROUNDS, CLIENT_R1_ROW_ROUNDS, CLIENT_R2_ROUNDS, CLIENT_T1_COEFFS,
    CLIENT_U2_COEFFS, CLIENT_Z0_PACKED_BYTES, CLIENT_ZS_LO15_BYTES, CLIENT_ZS_MIN_GR_BYTES,
    CLIENT_ZS_RAW_BYTES, CLIENT_ZS_SIGNS_BYTES, ClientPqProof, DUMMY_NOOP_PUB, FLAG_ZS_RAW,
    MAX_CLIENT_PROOF_BYTES, PROTOCOL_VERSION, PublicInputs, U_LABEL_COEFFS, WireError,
    compute_d_pub, decode_zs, derive_c255_from_limbs, encode_zs, encode_zs_raw, is_valid_c255,
};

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

fn minimal_syntactic_proof() -> ClientPqProof {
    let z_s = vec![0i64; M_S_SCALARS];
    let (flags, z_s_coded) = encode_zs(&z_s).unwrap();
    assert_eq!(flags, 0);
    assert_eq!(z_s_coded.len(), CLIENT_ZS_MIN_GR_BYTES);
    ClientPqProof {
        version: PROTOCOL_VERSION,
        flags,
        reserved: [0u8; 14],
        digests_bytes: [0u8; CLIENT_DIGESTS_BYTES],
        t1: vec![Fp64::ONE; CLIENT_T1_COEFFS],
        r1_row_sc: vec![[Fp64Ext2::ZERO; 3]; CLIENT_R1_ROW_ROUNDS],
        r1_row_evals: [Fp64Ext2::ZERO; 3],
        r1_col_sc: vec![[Fp64Ext2::ZERO; 2]; CLIENT_R1_COL_ROUNDS],
        r1_col_w_eval: Fp64Ext2::ZERO,
        p1_coeffs: vec![Fp64Ext2::ZERO; CLIENT_P1_COEFFS],
        u2: vec![Fp64::from_u64(3); CLIENT_U2_COEFFS],
        r2_sc: vec![[Fp64Ext2::ZERO; 2]; CLIENT_R2_ROUNDS],
        r2_w_eval: Fp64Ext2::ZERO,
        p2_coeffs: vec![Fp64Ext2::ZERO; CLIENT_P2_COEFFS],
        p_s_rest: vec![Fp64Ext2::ZERO; CLIENT_PS_REST_COEFFS],
        z_0_packed: [0u8; CLIENT_Z0_PACKED_BYTES],
        z_s_coded,
        u_hints: vec![0u8; 64],
    }
}

fn manual_encode_gr_unchecked(z_s: &[i64]) -> Vec<u8> {
    assert_eq!(z_s.len(), M_S_SCALARS);
    let mut signs = vec![0u8; CLIENT_ZS_SIGNS_BYTES];
    let mut lo15 = vec![0u8; CLIENT_ZS_LO15_BYTES];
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

    let mut out = Vec::with_capacity(CLIENT_ZS_SIGNS_BYTES + CLIENT_ZS_LO15_BYTES + unary.len());
    out.extend_from_slice(&signs);
    out.extend_from_slice(&lo15);
    out.extend_from_slice(&unary);
    out
}

#[test]
fn non_canonical_headers_flags_and_buffer_bounds() {
    let pp = ClientPublicParams::from_seed([0xA1u8; 32]);
    let base = minimal_syntactic_proof();
    let base_bytes = base.to_bytes().unwrap();
    assert_eq!(ClientPqProof::from_bytes(&base_bytes).unwrap(), base);

    // 1. Every single byte of reserved[0..14] (wire offsets 2..16) must be strictly zero
    for res_idx in 0..14 {
        for mask in [0x01u8, 0x80u8, 0xFFu8] {
            let mut bad_wire = base_bytes.clone();
            bad_wire[2 + res_idx] = mask;
            assert_eq!(
                ClientPqProof::from_bytes(&bad_wire),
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
                verify_client_proof_extract(&pp, &DUMMY_NOOP_PUB, &bad_struct).unwrap_err(),
                ClientVerifyError::Wire(WireError::NonZeroPadding)
            );
        }
    }

    // 2. Unknown flag bits (anything outside FLAG_ZS_RAW = 0x01)
    for bad_flag in [0x02u8, 0x03, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0xFE, 0xFF] {
        assert!(decode_zs(bad_flag, &base.z_s_coded).is_err());

        let mut bad_wire = base_bytes.clone();
        bad_wire[1] = bad_flag;
        assert!(
            ClientPqProof::from_bytes(&bad_wire).is_err(),
            "flag {bad_flag:#x} accepted by from_bytes"
        );

        let mut bad_struct = base.clone();
        bad_struct.flags = bad_flag;
        assert_eq!(bad_struct.to_bytes(), Err(WireError::NonZeroPadding));
        assert_eq!(
            verify_client_proof_extract(&pp, &DUMMY_NOOP_PUB, &bad_struct).unwrap_err(),
            ClientVerifyError::Wire(WireError::NonZeroPadding)
        );
    }

    // 3. Truncated byte buffers
    for trunc_len in [
        0usize,
        1,
        15,
        16,
        CLIENT_FIXED_BYTES - 1,
        CLIENT_FIXED_BYTES,
        base_bytes.len() - base.u_hints.len() - 1,
        base_bytes.len() - 1,
    ] {
        assert_eq!(
            ClientPqProof::from_bytes(&base_bytes[..trunc_len]),
            Err(WireError::InvalidLength),
            "truncated buffer len={trunc_len} unexpectedly succeeded"
        );
    }

    // 4. Over-extended byte buffers and length-field spoofing
    for pad_byte in [0x00u8, 0x01u8, 0xFFu8] {
        let mut ext = base_bytes.clone();
        ext.push(pad_byte);
        assert_eq!(
            ClientPqProof::from_bytes(&ext),
            Err(WireError::InvalidLength)
        );
    }

    let too_large = vec![PROTOCOL_VERSION; MAX_CLIENT_PROOF_BYTES + 1];
    assert_eq!(
        ClientPqProof::from_bytes(&too_large),
        Err(WireError::InvalidLength)
    );

    // Spoof hints_len = CLIENT_MAX_HINTS_BYTES + 1 = 129 with matching total buffer length
    {
        let mut spoof = base_bytes.clone();
        let len_off = CLIENT_FIXED_BYTES - 4;
        spoof[len_off + 2..len_off + 4]
            .copy_from_slice(&((CLIENT_MAX_HINTS_BYTES + 1) as u16).to_le_bytes());
        spoof.resize(
            CLIENT_FIXED_BYTES + base.z_s_coded.len() + CLIENT_MAX_HINTS_BYTES + 1,
            0,
        );
        assert_eq!(
            ClientPqProof::from_bytes(&spoof),
            Err(WireError::InvalidLength)
        );
    }

    // Spoof z_s_len = u16::MAX, hints_len = 128 inside <= MAX_CLIENT_PROOF_BYTES buffer
    {
        let mut spoof = base_bytes.clone();
        let len_off = CLIENT_FIXED_BYTES - 4;
        spoof[len_off..len_off + 2].copy_from_slice(&u16::MAX.to_le_bytes());
        spoof[len_off + 2..len_off + 4]
            .copy_from_slice(&(CLIENT_MAX_HINTS_BYTES as u16).to_le_bytes());
        assert_eq!(
            ClientPqProof::from_bytes(&spoof),
            Err(WireError::InvalidLength)
        );
    }

    // 5. Non-canonical Fp64 field elements (>= MODULUS) across all wire sections
    let section_offsets: &[(&str, usize)] = &[
        ("digests_bytes", 16),
        ("t1", 16 + CLIENT_DIGESTS_BYTES),
        (
            "r1_row_sc",
            16 + CLIENT_DIGESTS_BYTES + CLIENT_T1_COEFFS * 8,
        ),
        (
            "r1_row_evals",
            16 + CLIENT_DIGESTS_BYTES
                + CLIENT_T1_COEFFS * 8
                + CLIENT_R1_ROW_ROUNDS * 3 * 16,
        ),
        (
            "r1_col_sc",
            16 + CLIENT_DIGESTS_BYTES
                + CLIENT_T1_COEFFS * 8
                + (CLIENT_R1_ROW_ROUNDS * 3 + 3) * 16,
        ),
        (
            "r1_col_w_eval",
            16 + CLIENT_DIGESTS_BYTES
                + CLIENT_T1_COEFFS * 8
                + (CLIENT_R1_ROW_ROUNDS * 3 + 3) * 16
                + CLIENT_R1_COL_ROUNDS * 2 * 16,
        ),
        (
            "p1_coeffs",
            16 + CLIENT_DIGESTS_BYTES
                + CLIENT_T1_COEFFS * 8
                + (CLIENT_R1_ROW_ROUNDS * 3 + 3) * 16
                + (CLIENT_R1_COL_ROUNDS * 2 + 1) * 16,
        ),
        (
            "u2",
            16 + CLIENT_DIGESTS_BYTES
                + CLIENT_T1_COEFFS * 8
                + (CLIENT_R1_ROW_ROUNDS * 3 + 3) * 16
                + (CLIENT_R1_COL_ROUNDS * 2 + 1) * 16
                + CLIENT_P1_COEFFS * 16,
        ),
        (
            "r2_sc",
            16 + CLIENT_DIGESTS_BYTES
                + CLIENT_T1_COEFFS * 8
                + (CLIENT_R1_ROW_ROUNDS * 3 + 3) * 16
                + (CLIENT_R1_COL_ROUNDS * 2 + 1) * 16
                + CLIENT_P1_COEFFS * 16
                + CLIENT_U2_COEFFS * 8,
        ),
        (
            "r2_w_eval",
            16 + CLIENT_DIGESTS_BYTES
                + CLIENT_T1_COEFFS * 8
                + (CLIENT_R1_ROW_ROUNDS * 3 + 3) * 16
                + (CLIENT_R1_COL_ROUNDS * 2 + 1) * 16
                + CLIENT_P1_COEFFS * 16
                + CLIENT_U2_COEFFS * 8
                + CLIENT_R2_ROUNDS * 2 * 16,
        ),
        (
            "p2_coeffs",
            16 + CLIENT_DIGESTS_BYTES
                + CLIENT_T1_COEFFS * 8
                + (CLIENT_R1_ROW_ROUNDS * 3 + 3) * 16
                + (CLIENT_R1_COL_ROUNDS * 2 + 1) * 16
                + CLIENT_P1_COEFFS * 16
                + CLIENT_U2_COEFFS * 8
                + (CLIENT_R2_ROUNDS * 2 + 1) * 16,
        ),
        (
            "p_s_rest",
            16 + CLIENT_DIGESTS_BYTES
                + CLIENT_T1_COEFFS * 8
                + (CLIENT_R1_ROW_ROUNDS * 3 + 3) * 16
                + (CLIENT_R1_COL_ROUNDS * 2 + 1) * 16
                + CLIENT_P1_COEFFS * 16
                + CLIENT_U2_COEFFS * 8
                + (CLIENT_R2_ROUNDS * 2 + 1) * 16
                + CLIENT_P2_COEFFS * 16,
        ),
    ];
    for &(label, off) in section_offsets {
        for bad_val in [MODULUS, MODULUS + 1, u64::MAX] {
            let mut bad_wire = base_bytes.clone();
            bad_wire[off..off + 8].copy_from_slice(&bad_val.to_le_bytes());
            assert_eq!(
                ClientPqProof::from_bytes(&bad_wire),
                Err(WireError::NonCanonicalFieldElement),
                "section {label} failed to reject non-canonical {bad_val}"
            );
        }
    }

    // 6. Struct-level malformed vector lengths rejected cleanly by to_bytes() and verifier
    let mut bad = base.clone();
    bad.t1.pop();
    assert_eq!(bad.to_bytes(), Err(WireError::InvalidLength));
    assert!(verify_client_proof_extract(&pp, &DUMMY_NOOP_PUB, &bad).is_err());

    let mut bad = base.clone();
    bad.p1_coeffs.push(Fp64Ext2::ZERO);
    assert_eq!(bad.to_bytes(), Err(WireError::InvalidLength));
    assert!(verify_client_proof_extract(&pp, &DUMMY_NOOP_PUB, &bad).is_err());

    let mut bad = base.clone();
    bad.u2.pop();
    assert_eq!(bad.to_bytes(), Err(WireError::InvalidLength));
    assert!(verify_client_proof_extract(&pp, &DUMMY_NOOP_PUB, &bad).is_err());

    let mut bad = base.clone();
    bad.p2_coeffs.pop();
    assert_eq!(bad.to_bytes(), Err(WireError::InvalidLength));
    assert!(verify_client_proof_extract(&pp, &DUMMY_NOOP_PUB, &bad).is_err());

    let mut bad = base.clone();
    bad.p_s_rest.pop();
    assert_eq!(bad.to_bytes(), Err(WireError::InvalidLength));
    assert!(verify_client_proof_extract(&pp, &DUMMY_NOOP_PUB, &bad).is_err());

    let mut bad = base.clone();
    bad.r1_row_sc.pop();
    assert_eq!(bad.to_bytes(), Err(WireError::InvalidLength));
    assert!(verify_client_proof_extract(&pp, &DUMMY_NOOP_PUB, &bad).is_err());

    let mut bad = base.clone();
    bad.r1_col_sc.pop();
    assert_eq!(bad.to_bytes(), Err(WireError::InvalidLength));
    assert!(verify_client_proof_extract(&pp, &DUMMY_NOOP_PUB, &bad).is_err());

    let mut bad = base.clone();
    bad.r2_sc.pop();
    assert_eq!(bad.to_bytes(), Err(WireError::InvalidLength));
    assert!(verify_client_proof_extract(&pp, &DUMMY_NOOP_PUB, &bad).is_err());

    let mut bad = base.clone();
    bad.u_hints = vec![0u8; 63];
    assert!(verify_client_proof_extract(&pp, &DUMMY_NOOP_PUB, &bad).is_err());

    let mut bad = base.clone();
    bad.u_hints = vec![0u8; CLIENT_MAX_HINTS_BYTES + 1];
    assert_eq!(bad.to_bytes(), Err(WireError::InvalidLength));
    assert!(verify_client_proof_extract(&pp, &DUMMY_NOOP_PUB, &bad).is_err());
}

#[test]
fn adversarial_golomb_rice_k15_and_raw_boundary() {
    let zeros = vec![0i64; M_S_SCALARS];
    let (z_flags, z_coded) = encode_zs(&zeros).unwrap();
    assert_eq!(z_flags, 0);
    assert_eq!(z_coded.len(), CLIENT_ZS_MIN_GR_BYTES);
    assert_eq!(decode_zs(0, &z_coded).unwrap(), zeros);

    // 1. -0 encoding (sign=1, abs=0) at j=0, j=2047, and j=4095
    for &(byte_idx, bit) in &[(0usize, 0u8), (2047 >> 3, (2047 & 7) as u8), (511usize, 7u8)] {
        let mut neg_zero = z_coded.clone();
        neg_zero[byte_idx] |= 1u8 << bit;
        assert_eq!(
            decode_zs(0, &neg_zero),
            Err(WireError::InvalidLength),
            "-0 at sign byte {byte_idx} bit {bit} must be rejected"
        );

        let mut proof = minimal_syntactic_proof();
        proof.z_s_coded = neg_zero;
        assert_eq!(proof.to_bytes(), Err(WireError::InvalidLength));
    }

    // 2. Overlong unary quotient (q > 7)
    let mut with_extra_q = zeros.clone();
    with_extra_q[0] = 32_768;
    let (f_ex, c_ex) = encode_zs(&with_extra_q).unwrap();
    assert_eq!(f_ex, 0);
    {
        let mut overlong_start = c_ex.clone();
        overlong_start[CLIENT_ZS_SIGNS_BYTES + CLIENT_ZS_LO15_BYTES] = 0xFF;
        assert_eq!(decode_zs(0, &overlong_start), Err(WireError::InvalidLength));
    }
    {
        let mut v = zeros.clone();
        for slot in v.iter_mut().take(8) {
            *slot = 32_768;
        }
        let (_, c_mid) = encode_zs(&v).unwrap();
        let mut bad_mid = c_mid.clone();
        let u_start = CLIENT_ZS_SIGNS_BYTES + CLIENT_ZS_LO15_BYTES;
        bad_mid[u_start + 100] = 0xF0;
        bad_mid[u_start + 101] = 0x0F;
        assert_eq!(decode_zs(0, &bad_mid), Err(WireError::InvalidLength));
    }
    {
        let mut all_ones = z_coded.clone();
        for b in &mut all_ones[CLIENT_ZS_SIGNS_BYTES + CLIENT_ZS_LO15_BYTES..] {
            *b = 0xFF;
        }
        assert_eq!(decode_zs(0, &all_ones), Err(WireError::InvalidLength));
    }

    // 3. Truncated unary run
    {
        let mut v = zeros.clone();
        for slot in v.iter_mut().take(16) {
            *slot = 32_768;
        }
        let (_, mut c) = encode_zs(&v).unwrap();
        assert_eq!(c.len(), CLIENT_ZS_MIN_GR_BYTES + 2);
        c.pop();
        assert_eq!(decode_zs(0, &c), Err(WireError::InvalidLength));
    }
    {
        let mut v = zeros.clone();
        v[0] = 32_768;
        let (_, mut c) = encode_zs(&v).unwrap();
        let last = c.len() - 1;
        c[last] = 0xFF;
        assert_eq!(decode_zs(0, &c), Err(WireError::InvalidLength));

        let mut v2 = zeros.clone();
        v2[0] = 2 * 32_768;
        let (_, mut c2) = encode_zs(&v2).unwrap();
        let last2 = c2.len() - 1;
        c2[last2] = 0xFE;
        assert_eq!(decode_zs(0, &c2), Err(WireError::InvalidLength));
    }

    // 4. Non-zero padding bits in final unary byte
    {
        let mut v = zeros.clone();
        v[0] = 32_768;
        let (_, valid) = encode_zs(&v).unwrap();
        assert_eq!(decode_zs(0, &valid).unwrap(), v);
        let last = valid.len() - 1;
        for pad_bit in 1..8u8 {
            let mut bad_pad = valid.clone();
            bad_pad[last] |= 1u8 << pad_bit;
            assert_eq!(
                decode_zs(0, &bad_pad),
                Err(WireError::InvalidLength),
                "non-zero unary padding bit {pad_bit} was accepted"
            );
        }
    }

    // 5. Extra trailing bytes & GR min/max length bounds
    {
        let mut extra_zero = z_coded.clone();
        extra_zero.push(0x00);
        assert_eq!(decode_zs(0, &extra_zero), Err(WireError::InvalidLength));

        let mut extra_nonzero = z_coded.clone();
        extra_nonzero.push(0x80);
        assert_eq!(decode_zs(0, &extra_nonzero), Err(WireError::InvalidLength));

        let mut too_short = z_coded.clone();
        too_short.pop();
        assert_eq!(too_short.len(), CLIENT_ZS_MIN_GR_BYTES - 1);
        assert_eq!(decode_zs(0, &too_short), Err(WireError::InvalidLength));
    }

    // 6. |z_s[j]| > 250_000 in encoder, GR decoder, and RAW decoder
    {
        let mut over_pos = zeros.clone();
        over_pos[0] = WIRE_B_ZS + 1;
        assert_eq!(encode_zs(&over_pos), Err(WireError::InvalidLength));
        assert_eq!(encode_zs_raw(&over_pos), Err(WireError::InvalidLength));

        let mut over_neg = zeros.clone();
        over_neg[M_S_SCALARS - 1] = -(WIRE_B_ZS + 1);
        assert_eq!(encode_zs(&over_neg), Err(WireError::InvalidLength));
        assert_eq!(encode_zs_raw(&over_neg), Err(WireError::InvalidLength));

        for &idx in &[0usize, M_S_SCALARS - 1] {
            for &sign in &[1i64, -1i64] {
                let mut v = zeros.clone();
                v[idx] = sign * (WIRE_B_ZS + 1);
                let bad_gr = manual_encode_gr_unchecked(&v);
                assert!(bad_gr.len() < CLIENT_ZS_RAW_BYTES);
                assert_eq!(decode_zs(0, &bad_gr), Err(WireError::InvalidLength));

                v[idx] = sign * 262_143;
                let bad_gr_max = manual_encode_gr_unchecked(&v);
                assert_eq!(decode_zs(0, &bad_gr_max), Err(WireError::InvalidLength));
            }
        }

        let base_raw = encode_zs_raw(&zeros).unwrap();
        for &idx in &[0usize, M_S_SCALARS - 1] {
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
                    decode_zs(FLAG_ZS_RAW, &bad_raw),
                    Err(WireError::InvalidLength)
                );
            }
        }
        assert_eq!(
            decode_zs(FLAG_ZS_RAW, &base_raw[..CLIENT_ZS_RAW_BYTES - 1]),
            Err(WireError::InvalidLength)
        );
        let mut raw_plus1 = base_raw.clone();
        raw_plus1.push(0);
        assert_eq!(
            decode_zs(FLAG_ZS_RAW, &raw_plus1),
            Err(WireError::InvalidLength)
        );
    }

    // 7. Exact boundary toggling FLAG_ZS_RAW vs GR at 9,728 B
    let make_with_sum_q = |target_sum_q: usize| -> Vec<i64> {
        let mut v = vec![0i64; M_S_SCALARS];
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

    // signs (512) + lo15 (7,680) = 8,192 B; GR < 9,728 B requires unary <= 1,535 B = 12,280 bits.
    // With 4,096 terminating 0-bits, sum_q <= 8,184 stays in GR (9,727 B), sum_q = 8,185 hits RAW (9,728 B).
    let v_8183 = make_with_sum_q(8_183);
    let (f_83, c_83) = encode_zs(&v_8183).unwrap();
    assert_eq!(f_83, 0);
    assert_eq!(c_83.len(), CLIENT_ZS_RAW_BYTES - 1);
    assert_eq!(decode_zs(f_83, &c_83).unwrap(), v_8183);

    let v_8184 = make_with_sum_q(8_184);
    let (f_84, c_84) = encode_zs(&v_8184).unwrap();
    assert_eq!(f_84, 0);
    assert_eq!(c_84.len(), CLIENT_ZS_RAW_BYTES - 1);
    assert_eq!(decode_zs(f_84, &c_84).unwrap(), v_8184);

    let v_8185 = make_with_sum_q(8_185);
    let (f_85, c_85) = encode_zs(&v_8185).unwrap();
    assert_eq!(f_85, FLAG_ZS_RAW);
    assert_eq!(c_85.len(), CLIENT_ZS_RAW_BYTES);
    assert_eq!(decode_zs(f_85, &c_85).unwrap(), v_8185);

    let manual_gr_9728 = manual_encode_gr_unchecked(&v_8185);
    assert_eq!(manual_gr_9728.len(), CLIENT_ZS_RAW_BYTES);
    assert_eq!(decode_zs(0, &manual_gr_9728), Err(WireError::InvalidLength));

    let mut p_gr_max = minimal_syntactic_proof();
    p_gr_max.flags = f_84;
    p_gr_max.z_s_coded = c_84;
    let b_gr_max = p_gr_max.to_bytes().unwrap();
    assert_eq!(ClientPqProof::from_bytes(&b_gr_max).unwrap(), p_gr_max);

    let mut p_raw_min = minimal_syntactic_proof();
    p_raw_min.flags = f_85;
    p_raw_min.z_s_coded = c_85;
    let b_raw_min = p_raw_min.to_bytes().unwrap();
    assert_eq!(ClientPqProof::from_bytes(&b_raw_min).unwrap(), p_raw_min);

    let mut p_gr_illegal = minimal_syntactic_proof();
    p_gr_illegal.flags = 0;
    p_gr_illegal.z_s_coded = manual_gr_9728;
    assert_eq!(p_gr_illegal.to_bytes(), Err(WireError::InvalidLength));
}

#[test]
fn cryptographic_tamper_probes_and_extract_invariants() {
    let pp = ClientPublicParams::from_seed([0x57u8; 32]);
    let (wit, pub_inputs) = sample_valid_spend(&pp.circuit, 0x73);
    let proof = prove_client_proof(&pp, &pub_inputs, &wit, &[0x91u8; 32]).unwrap();
    let wire = proof.to_bytes().unwrap();
    assert!(wire.len() <= MAX_CLIENT_PROOF_BYTES);
    let decoded = ClientPqProof::from_bytes(&wire).unwrap();
    assert_eq!(decoded, proof);

    let extract = verify_client_proof_extract(&pp, &pub_inputs, &decoded).unwrap();

    // 0a. Non-factored fold verifier matches extracted u_i and v_final == p_s[0]
    let fold_full =
        verify_fold_skeleton(&pp.circuit, &pp.fold, &pub_inputs, &extract.fold_proof).unwrap();
    assert_eq!(fold_full.u_i, extract.u_i);
    assert_eq!(fold_full.v_final, extract.p_s[0]);

    // 0b. Naive negacyclic ring inner product sum_r (tilde_g_r(X) * z_{s,r}(X)) - p_s * z_0 == extract.p_y
    let mut naive_g_zs = [Fp64Ext2::ZERO; RING_DIM_256];
    for ring in 0..(M_S_SCALARS / RING_DIM_256) {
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

    // 0c. Independent FoldTranscript + 2-level Poseidon2 tail pre-hash replay matches extract
    let mut replay_tr = fold_full.transcript.clone();
    assert_eq!(replay_tr.perm_count(), 75);
    let tail_chk = build_challenge_tail(
        &extract.u1_fp,
        &decoded.p_s_rest,
        &extract.p_y,
        &extract.u_quant_i,
    );
    replay_tr.absorb_tree_fp64(DOMAIN_TAG_TAIL, &tail_chk);
    let limbs_chk = replay_tr.squeeze_seed_c_limbs();
    assert_eq!(replay_tr.perm_count(), FOLD_TRANSCRIPT_SEQUENTIAL_PERMS);
    assert_eq!(extract.transcript_perm_count, FOLD_TRANSCRIPT_SEQUENTIAL_PERMS);
    assert_eq!(limbs_chk, extract.seed_c_limbs);

    // 0d. Unified Poseidon2 FS challenge, parity-by-construction q_0, & norm accounting
    let (seed_c_chk, c_i_chk, flip_chk) = derive_c255_from_limbs(&extract.seed_c_limbs);
    assert_eq!(seed_c_chk, extract.seed_c);
    assert_eq!(c_i_chk, extract.c_i);
    assert_eq!(flip_chk, extract.c_flip);
    assert!(is_valid_c255(&extract.c_i));
    for j in 0..RING_DIM_256 {
        assert!((Q0_MIN..=Q0_MAX).contains(&extract.q_0[j]));
        assert!((Z0_MIN..=Z0_MAX).contains(&extract.z_0[j]));
        assert_eq!(extract.z_0[j], 2 * extract.q_0[j] + (extract.c_i[j] as i64));
    }
    assert_eq!(z0_from_q0_and_c(&extract.q_0, &extract.c_i), extract.z_0);
    assert_eq!(
        q0_from_z0_and_c(&extract.z_0, &extract.c_i),
        Some(extract.q_0)
    );
    let q0_packed = pack_q0(&extract.q_0);
    assert_eq!(q0_packed.len(), CLIENT_Q0_PACKED_BYTES);
    assert_eq!(unpack_q0(&q0_packed), extract.q_0);

    let mut calc_l2 = 0u128;
    for &v in &extract.z_s {
        assert!(v.abs() <= B_ZS);
        calc_l2 += (v as i128 * v as i128) as u128;
    }
    for &v in &extract.r_e {
        assert!(v.abs() <= B_RE);
        calc_l2 += (v as i128 * v as i128) as u128;
    }
    assert_eq!(calc_l2, extract.l2_sq);
    assert!(extract.l2_sq <= B2_SQ);
    assert_eq!(B2_SQ - extract.l2_sq, extract.l2_slack as u128);

    // 1. Mutate t1
    for idx in [0usize, CLIENT_T1_COEFFS / 2, CLIENT_T1_COEFFS - 1] {
        let mut p = decoded.clone();
        p.t1[idx] = p.t1[idx].add(Fp64::ONE);
        assert!(verify_client_proof_extract(&pp, &pub_inputs, &p).is_err());
    }

    // 2. Mutate r1_row_sc, r1_row_evals, r1_col_sc, r1_col_w_eval
    for round in [0usize, CLIENT_R1_ROW_ROUNDS - 1] {
        for slot in 0..3 {
            let mut p = decoded.clone();
            p.r1_row_sc[round][slot].c0 = p.r1_row_sc[round][slot].c0.add(Fp64::ONE);
            assert!(verify_client_proof_extract(&pp, &pub_inputs, &p).is_err());
        }
    }
    for slot in 0..3 {
        let mut p = decoded.clone();
        p.r1_row_evals[slot].c1 = p.r1_row_evals[slot].c1.add(Fp64::ONE);
        assert!(verify_client_proof_extract(&pp, &pub_inputs, &p).is_err());
    }
    for round in [0usize, CLIENT_R1_COL_ROUNDS - 1] {
        for slot in 0..2 {
            let mut p = decoded.clone();
            p.r1_col_sc[round][slot].c0 = p.r1_col_sc[round][slot].c0.add(Fp64::ONE);
            assert!(verify_client_proof_extract(&pp, &pub_inputs, &p).is_err());
        }
    }
    {
        let mut p = decoded.clone();
        p.r1_col_w_eval.c0 = p.r1_col_w_eval.c0.add(Fp64::ONE);
        assert!(verify_client_proof_extract(&pp, &pub_inputs, &p).is_err());
    }

    // 3. Mutate p1_coeffs
    for idx in [0usize, CLIENT_P1_COEFFS / 2, CLIENT_P1_COEFFS - 1] {
        let mut p = decoded.clone();
        p.p1_coeffs[idx].c0 = p.p1_coeffs[idx].c0.add(Fp64::ONE);
        assert!(verify_client_proof_extract(&pp, &pub_inputs, &p).is_err());
    }

    // 4. Mutate u2
    for idx in [0usize, CLIENT_U2_COEFFS / 2, CLIENT_U2_COEFFS - 1] {
        let mut p = decoded.clone();
        p.u2[idx] = p.u2[idx].add(Fp64::ONE);
        assert!(verify_client_proof_extract(&pp, &pub_inputs, &p).is_err());
    }

    // 5. Mutate r2_sc, r2_w_eval, p2_coeffs, p_s_rest
    for round in [0usize, CLIENT_R2_ROUNDS - 1] {
        for slot in 0..2 {
            let mut p = decoded.clone();
            p.r2_sc[round][slot].c1 = p.r2_sc[round][slot].c1.add(Fp64::ONE);
            assert!(verify_client_proof_extract(&pp, &pub_inputs, &p).is_err());
        }
    }
    {
        let mut p = decoded.clone();
        p.r2_w_eval.c1 = p.r2_w_eval.c1.add(Fp64::ONE);
        assert!(verify_client_proof_extract(&pp, &pub_inputs, &p).is_err());
    }
    for idx in [0usize, CLIENT_P2_COEFFS / 2, CLIENT_P2_COEFFS - 1] {
        let mut p = decoded.clone();
        p.p2_coeffs[idx].c1 = p.p2_coeffs[idx].c1.add(Fp64::ONE);
        assert!(verify_client_proof_extract(&pp, &pub_inputs, &p).is_err());
    }
    for idx in [0usize, CLIENT_PS_REST_COEFFS - 1] {
        let mut p = decoded.clone();
        p.p_s_rest[idx].c0 = p.p_s_rest[idx].c0.add(Fp64::ONE);
        assert!(verify_client_proof_extract(&pp, &pub_inputs, &p).is_err());
    }

    // 6. Mutate z_0 (parity flip, even q_0 shift, and extreme corner flips)
    {
        let mut z0_flip = unpack_z0(&decoded.z_0_packed);
        z0_flip[0] = if z0_flip[0] < Z0_MAX {
            z0_flip[0] + 1
        } else {
            z0_flip[0] - 1
        };
        let mut p = decoded.clone();
        p.z_0_packed = pack_z0(&z0_flip);
        assert!(verify_client_proof_extract(&pp, &pub_inputs, &p).is_err());

        let mut z0_even_shift = unpack_z0(&decoded.z_0_packed);
        z0_even_shift[0] = if z0_even_shift[0] + 2 <= Z0_MAX {
            z0_even_shift[0] + 2
        } else {
            z0_even_shift[0] - 2
        };
        let mut p2 = decoded.clone();
        p2.z_0_packed = pack_z0(&z0_even_shift);
        assert!(verify_client_proof_extract(&pp, &pub_inputs, &p2).is_err());

        let mut p_corner0 = decoded.clone();
        p_corner0.z_0_packed[0] ^= 0x3F;
        assert!(verify_client_proof_extract(&pp, &pub_inputs, &p_corner0).is_err());
        let mut p_corner_last = decoded.clone();
        p_corner_last.z_0_packed[CLIENT_Z0_PACKED_BYTES - 1] ^= 0xFC;
        assert!(verify_client_proof_extract(&pp, &pub_inputs, &p_corner_last).is_err());
    }

    // 7. Mutate u_hints
    {
        let mut p_raw = decoded.clone();
        p_raw.u_hints[0] ^= 0x01;
        assert!(verify_client_proof_extract(&pp, &pub_inputs, &p_raw).is_err());

        let mut hints = decode_u_hints(&decoded.u_hints).unwrap();
        hints[0] = match hints[0] {
            0 => 1,
            1 => -1,
            _ => 0,
        };
        let mut p_canon = decoded.clone();
        p_canon.u_hints = encode_u_hints(&hints);
        assert!(verify_client_proof_extract(&pp, &pub_inputs, &p_canon).is_err());

        let mut p_all1 = decoded.clone();
        p_all1.u_hints = encode_u_hints(&[1i8; U_LABEL_COEFFS]);
        assert_eq!(p_all1.u_hints.len(), CLIENT_MAX_HINTS_BYTES);
        assert!(verify_client_proof_extract(&pp, &pub_inputs, &p_all1).is_err());

        let mut hints_1nz = [0i8; U_LABEL_COEFFS];
        hints_1nz[0] = 1;
        let mut bad_hints = encode_u_hints(&hints_1nz);
        assert_eq!(bad_hints.len(), 65);
        bad_hints[64] |= 0x02;
        let mut p_pad = decoded.clone();
        p_pad.u_hints = bad_hints;
        assert_eq!(
            verify_client_proof_extract(&pp, &pub_inputs, &p_pad).unwrap_err(),
            ClientVerifyError::MalformedBody
        );
    }

    // 8. Mutate z_s
    {
        let mut zs_plus1 = extract.z_s.clone();
        zs_plus1[0] = if zs_plus1[0] < B_ZS {
            zs_plus1[0] + 1
        } else {
            zs_plus1[0] - 1
        };
        let (f, c) = encode_zs(&zs_plus1).unwrap();
        let mut p = decoded.clone();
        p.flags = f;
        p.z_s_coded = c;
        assert!(verify_client_proof_extract(&pp, &pub_inputs, &p).is_err());

        let mut zs_big = extract.z_s.clone();
        for slot in zs_big.iter_mut().take(600) {
            *slot = B_ZS;
        }
        let (f_big, c_big) = encode_zs(&zs_big).unwrap();
        let mut p_big = decoded.clone();
        p_big.flags = f_big;
        p_big.z_s_coded = c_big;
        assert!(verify_client_proof_extract(&pp, &pub_inputs, &p_big).is_err());
    }

    // 9. Mutate digests_bytes
    for digest_idx in 0..5 {
        let mut p = decoded.clone();
        let off = digest_idx * 112;
        let orig = u64::from_le_bytes(p.digests_bytes[off..off + 8].try_into().unwrap());
        let mutated = Fp64::from_canonical_u64(orig).add(Fp64::ONE).to_u64();
        p.digests_bytes[off..off + 8].copy_from_slice(&mutated.to_le_bytes());
        assert!(verify_client_proof_extract(&pp, &pub_inputs, &p).is_err());
    }

    // 10. Mutate every PublicInputs field
    {
        let mut bad_fee = pub_inputs;
        bad_fee.fee = pub_inputs.fee.wrapping_add(1);
        assert!(verify_client_proof_extract(&pp, &bad_fee, &decoded).is_err());

        let mut bad_fee_msb = pub_inputs;
        bad_fee_msb.fee ^= 1u64 << 63;
        assert!(verify_client_proof_extract(&pp, &bad_fee_msb, &decoded).is_err());

        let mut bad_root = pub_inputs;
        bad_root.merkle_root[0] ^= 0x01;
        assert!(verify_client_proof_extract(&pp, &bad_root, &decoded).is_err());

        let mut bad_nf0 = pub_inputs;
        bad_nf0.nullifier_0[15] ^= 0x80;
        assert!(verify_client_proof_extract(&pp, &bad_nf0, &decoded).is_err());

        let mut bad_nf1 = pub_inputs;
        bad_nf1.nullifier_1[31] ^= 0x01;
        assert!(verify_client_proof_extract(&pp, &bad_nf1, &decoded).is_err());

        let mut bad_cm0 = pub_inputs;
        bad_cm0.out_commitment_0[0] ^= 0x40;
        assert!(verify_client_proof_extract(&pp, &bad_cm0, &decoded).is_err());

        let mut bad_cm1 = pub_inputs;
        bad_cm1.out_commitment_1[31] ^= 0x02;
        assert!(verify_client_proof_extract(&pp, &bad_cm1, &decoded).is_err());

        assert!(verify_client_proof_extract(&pp, &DUMMY_NOOP_PUB, &decoded).is_err());
    }

    // 11. Wrong ClientPublicParams seed fails cleanly
    let wrong_pp = ClientPublicParams::from_seed([0x58u8; 32]);
    assert!(verify_client_proof(&pub_inputs, &decoded, &wrong_pp).is_err());

    // 12. DUMMY_NOOP_PUB roundtrip and cross-public-input rejection
    let dummy_wit = SpendWitness::dummy_noop();
    let dummy_proof = prove_client_proof(&pp, &DUMMY_NOOP_PUB, &dummy_wit, &[0xA5u8; 32]).unwrap();
    let dummy_wire = dummy_proof.to_bytes().unwrap();
    let dummy_decoded = ClientPqProof::from_bytes(&dummy_wire).unwrap();
    verify_client_proof_extract(&pp, &DUMMY_NOOP_PUB, &dummy_decoded).unwrap();
    assert!(verify_client_proof_extract(&pp, &pub_inputs, &dummy_decoded).is_err());
    let mut bad_dummy_dig = dummy_decoded.clone();
    bad_dummy_dig.digests_bytes[0] ^= 1;
    assert!(verify_client_proof_extract(&pp, &DUMMY_NOOP_PUB, &bad_dummy_dig).is_err());

    // 13. Wrong version bytes rejected by wire & verifier
    for bad_ver in [0u8, 2, 3, 4, 255] {
        let mut bad_wire = wire.clone();
        bad_wire[0] = bad_ver;
        assert_eq!(
            ClientPqProof::from_bytes(&bad_wire),
            Err(WireError::UnsupportedVersion)
        );

        let mut bad_struct = proof.clone();
        bad_struct.version = bad_ver;
        assert_eq!(bad_struct.to_bytes(), Err(WireError::UnsupportedVersion));
        assert_eq!(
            verify_client_proof_extract(&pp, &pub_inputs, &bad_struct).unwrap_err(),
            ClientVerifyError::Wire(WireError::UnsupportedVersion)
        );
    }

    assert_eq!(K1_BLOCKS, 4);
    assert_eq!(K2_BLOCKS, 8);
    assert_eq!(M_S_RINGS, 16);
    assert_eq!(M_S_SCALARS, 4_096);
    assert_ne!(
        compute_d_pub(&[pub_inputs]),
        compute_d_pub(&[DUMMY_NOOP_PUB])
    );
}

#[test]
fn multi_seed_proof_size_norms_and_transcript_budget() {
    let pp = ClientPublicParams::from_seed([0x3Cu8; 32]);
    let mut min_wire = usize::MAX;
    let mut max_wire = 0usize;
    let mut sum_wire = 0usize;
    let mut sum_zs = 0usize;
    let mut sum_hints = 0usize;
    let mut max_l2_sq = 0u128;
    let mut min_l2_sq = u128::MAX;
    let mut max_q0_abs = 0i64;
    let mut raw_fallbacks = 0usize;

    const N_SEEDS: usize = 16;
    for s in 0..N_SEEDS {
        let seed_b = (s as u8).wrapping_mul(17).wrapping_add(1);
        let (wit, pub_inputs) = sample_valid_spend(&pp.circuit, seed_b);
        let proof = prove_client_proof(&pp, &pub_inputs, &wit, &[seed_b ^ 0xA5; 32]).unwrap();
        let wire = proof.to_bytes().unwrap();
        assert!(wire.len() <= MAX_CLIENT_PROOF_BYTES);
        let decoded = ClientPqProof::from_bytes(&wire).unwrap();
        let ext = verify_client_proof_extract(&pp, &pub_inputs, &decoded).unwrap();

        assert_eq!(ext.transcript_perm_count, FOLD_TRANSCRIPT_SEQUENTIAL_PERMS);
        assert_eq!(ext.z_s.len(), M_S_SCALARS);
        assert!(ext.l2_sq <= B2_SQ);
        assert_eq!(z0_from_q0_and_c(&ext.q_0, &ext.c_i), ext.z_0);
        for &q in &ext.q_0 {
            assert!((Q0_MIN..=Q0_MAX).contains(&q));
            max_q0_abs = max_q0_abs.max(q.abs());
        }

        if proof.flags == FLAG_ZS_RAW {
            raw_fallbacks += 1;
        }
        min_wire = min_wire.min(wire.len());
        max_wire = max_wire.max(wire.len());
        sum_wire += wire.len();
        sum_zs += proof.z_s_coded.len();
        sum_hints += proof.u_hints.len();
        max_l2_sq = max_l2_sq.max(ext.l2_sq);
        min_l2_sq = min_l2_sq.min(ext.l2_sq);
    }

    let avg_wire = sum_wire as f64 / N_SEEDS as f64;
    let avg_zs = sum_zs as f64 / N_SEEDS as f64;
    let avg_hints = sum_hints as f64 / N_SEEDS as f64;
    println!(
        "Wave-B ClientPqProof ({N_SEEDS} seeds): fixed={CLIENT_FIXED_BYTES} B, \
         wire min={min_wire} B avg={avg_wire:.1} B ({:.2} KiB) max={max_wire} B (ceiling={MAX_CLIENT_PROOF_BYTES} B), \
         avg_zs={avg_zs:.1} B (raw_fallbacks={raw_fallbacks}), avg_hints={avg_hints:.1} B, \
         l2_sq=[{min_l2_sq}, {max_l2_sq}] / {B2_SQ}, max|q_0|={max_q0_abs}, \
         seq_perms={FOLD_TRANSCRIPT_SEQUENTIAL_PERMS}, L0={}, L1={}",
        avg_wire / 1024.0,
        lnps_fold::PREHASH_TOTAL_L0,
        lnps_fold::PREHASH_TOTAL_L1,
    );
    assert_eq!(raw_fallbacks, 0);
}
