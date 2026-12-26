//! Black-box acceptance tests for canonical `lnps-wire`.


#[cfg(not(target_arch = "wasm32"))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

use lnps_ring::{Fp64, Fp64Ext2, MODULUS, RING_DIM_256};
use lnps_wire::poseidon2::{
    DOMAIN_TAG_P1, DOMAIN_TAG_P2, DOMAIN_TAG_T1, DOMAIN_TAG_TAIL, DOMAIN_TAG_U2,
    FOLD_TRANSCRIPT_SEQUENTIAL_PERMS, PREHASH_TOTAL_L0, PREHASH_TOTAL_L1, poseidon2_tree_prehash,
};
use lnps_wire::{
    B_RE, B_Z0, B_ZS, B2_SQ, BATCH_SIZE, CLIENT_DIGESTS_BYTES, CLIENT_FIXED_BYTES,
    CLIENT_P1_COEFFS, CLIENT_P2_COEFFS, CLIENT_PS_REST_COEFFS, CLIENT_Q0_PACKED_BYTES,
    CLIENT_R1_COL_ROUNDS, CLIENT_R1_ROW_ROUNDS, CLIENT_R2_ROUNDS, CLIENT_T1_COEFFS,
    CLIENT_U2_COEFFS, CLIENT_Z0_PACKED_BYTES, CLIENT_ZS_MIN_GR_BYTES, CLIENT_ZS_RAW_BYTES,
    ClientPqProof, DUMMY_NOOP_PUB, FLAG_ZS_RAW, K1, K2, M_S_RINGS, M_S_SCALARS,
    MAX_CLIENT_PROOF_BYTES, PROTOCOL_VERSION, PUBLIC_INPUTS_BYTES, PublicInputs, Q0_MAX, Q0_MIN,
    U_LABEL_COEFFS, WireError, build_challenge_tail, compute_d_pub, decode_zs,
    derive_c255_from_limbs, encode_zs, fold255, is_valid_c255, pack_q0, pack_z0, q0_from_z0_and_c,
    unpack_q0, unpack_z0, z0_from_q0_and_c,
};

#[test]
fn canonical_wire_contract_constants() {
    assert_eq!(PROTOCOL_VERSION, 1);
    assert_eq!(BATCH_SIZE, 65_536);
    assert_eq!(PUBLIC_INPUTS_BYTES, 168);
    assert_eq!(K1, 4);
    assert_eq!(K2, 8);
    assert_eq!(M_S_RINGS, 16);
    assert_eq!(M_S_SCALARS, 4_096);
    assert_eq!(B_ZS, 250_000);
    assert_eq!(B_RE, 500_000);
    assert_eq!(B2_SQ, 25_000_000_000_000);
    assert_eq!(B_Z0, 32);
    assert_eq!(Q0_MIN, -16);
    assert_eq!(Q0_MAX, 15);
    assert_eq!(CLIENT_U2_COEFFS, 4_096);
    assert_eq!(CLIENT_P2_COEFFS, 511);
    assert_eq!(CLIENT_Q0_PACKED_BYTES, 160);
    assert_eq!(CLIENT_Z0_PACKED_BYTES, 192);
    assert_eq!(CLIENT_FIXED_BYTES, 68_180);
    assert_eq!(CLIENT_ZS_MIN_GR_BYTES, 8_704);
    assert_eq!(CLIENT_ZS_RAW_BYTES, 9_728);
    assert_eq!(MAX_CLIENT_PROOF_BYTES, 81_920);
    assert_eq!(DOMAIN_TAG_T1, 1);
    assert_eq!(DOMAIN_TAG_P1, 2);
    assert_eq!(DOMAIN_TAG_U2, 3);
    assert_eq!(DOMAIN_TAG_P2, 4);
    assert_eq!(DOMAIN_TAG_TAIL, 5);
    assert_eq!(PREHASH_TOTAL_L0, 489);
    assert_eq!(PREHASH_TOTAL_L1, 100);
    assert_eq!(FOLD_TRANSCRIPT_SEQUENTIAL_PERMS, 80);
}

#[test]
fn wire_fs_d_pub_and_proof_envelope_rejection() {
    let limbs = [
        Fp64::from_u64(11),
        Fp64::from_u64(22),
        Fp64::from_u64(33),
        Fp64::from_u64(44),
    ];
    let (seed_c, c_i, flip) = derive_c255_from_limbs(&limbs);
    assert!(is_valid_c255(&c_i));
    assert!(flip <= 1);
    assert_eq!(fold255(&seed_c), c_i);

    let mut q_0 = [0i64; RING_DIM_256];
    for j in 0..RING_DIM_256 {
        q_0[j] = ((j % 32) as i64) + Q0_MIN;
    }
    assert_eq!(unpack_q0(&pack_q0(&q_0)), q_0);
    let z_0 = z0_from_q0_and_c(&q_0, &c_i);
    assert_eq!(unpack_z0(&pack_z0(&z_0)), z_0);
    assert_eq!(q0_from_z0_and_c(&z_0, &c_i), Some(q_0));

    let tail = build_challenge_tail(
        &[Fp64::ONE; 512],
        &vec![Fp64Ext2::ZERO; CLIENT_PS_REST_COEFFS],
        &[Fp64Ext2::ZERO; RING_DIM_256],
        &[12345u64; U_LABEL_COEFFS],
    );
    assert_eq!(poseidon2_tree_prehash(DOMAIN_TAG_TAIL, &tail).len(), 84);

    let mut alt_pub = DUMMY_NOOP_PUB;
    alt_pub.fee = 42;
    assert_ne!(compute_d_pub(&[DUMMY_NOOP_PUB]), compute_d_pub(&[alt_pub]));
    assert_ne!(
        compute_d_pub(&[DUMMY_NOOP_PUB, alt_pub]),
        compute_d_pub(&[alt_pub, DUMMY_NOOP_PUB])
    );

    let pub_bytes = alt_pub.to_bytes();
    assert_eq!(PublicInputs::from_bytes(&pub_bytes).unwrap(), alt_pub);
    assert_eq!(
        PublicInputs::from_bytes(&pub_bytes[..167]),
        Err(WireError::InvalidLength)
    );

    let (flags, z_s_coded) = encode_zs(&vec![0i64; M_S_SCALARS]).unwrap();
    assert_eq!(flags, 0);
    assert_eq!(decode_zs(flags, &z_s_coded).unwrap().len(), M_S_SCALARS);

    let proof = ClientPqProof {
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
        u2: vec![Fp64::ZERO; CLIENT_U2_COEFFS],
        r2_sc: vec![[Fp64Ext2::ZERO; 2]; CLIENT_R2_ROUNDS],
        r2_w_eval: Fp64Ext2::ZERO,
        p2_coeffs: vec![Fp64Ext2::ZERO; CLIENT_P2_COEFFS],
        p_s_rest: vec![Fp64Ext2::ZERO; CLIENT_PS_REST_COEFFS],
        z_0_packed: [0u8; CLIENT_Z0_PACKED_BYTES],
        z_s_coded,
        u_hints: vec![0u8; 64],
    };
    let wire = proof.to_bytes().unwrap();
    assert_eq!(ClientPqProof::from_bytes(&wire).unwrap(), proof);

    let mut bad_ver = wire.clone();
    bad_ver[0] = 0;
    assert_eq!(
        ClientPqProof::from_bytes(&bad_ver),
        Err(WireError::UnsupportedVersion)
    );

    let mut bad_flag = wire.clone();
    bad_flag[1] = FLAG_ZS_RAW | 0x02;
    assert_eq!(
        ClientPqProof::from_bytes(&bad_flag),
        Err(WireError::InvalidLength)
    );

    let mut bad_fp = wire.clone();
    bad_fp[16..24].copy_from_slice(&MODULUS.to_le_bytes());
    assert_eq!(
        ClientPqProof::from_bytes(&bad_fp),
        Err(WireError::NonCanonicalFieldElement)
    );
}
