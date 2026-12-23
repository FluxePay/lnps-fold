//! Black-box acceptance tests for canonical `pq-wire`.

use pq_ring::{Fp64, Fp64Ext2, MODULUS};
use pq_wire::{
    ARingPrehash, BATCH_SIZE, CLIENT_DIGESTS_BYTES, CLIENT_FIXED_BYTES, CLIENT_P1_COEFFS,
    CLIENT_P2_COEFFS, CLIENT_PS_REST_COEFFS, CLIENT_R1_COL_ROUNDS, CLIENT_R1_ROW_ROUNDS,
    CLIENT_R2_ROUNDS, CLIENT_T1_COEFFS, CLIENT_U2_COEFFS, CLIENT_Z0_PACKED_BYTES,
    CLIENT_ZS_MIN_GR_BYTES, CLIENT_ZS_RAW_BYTES, ClientPqProof, DUMMY_NOOP_PUB, FLAG_ZS_RAW,
    FS_MSG_BYTES, H_FOLD_COEFFS, K1, K2, M_S_RINGS, M_S_SCALARS,
    MAX_CLIENT_PROOF_BYTES, PROTOCOL_VERSION, PUBLIC_INPUTS_BYTES, PublicInputs, U_LABEL_COEFFS,
    WireError, compute_d_pub, decode_zs, derive_fs_challenge, encode_zs, fold255, is_valid_c255,
};

#[test]
fn canonical_wire_contract_constants() {
    assert_eq!(PROTOCOL_VERSION, 1);
    assert_eq!(BATCH_SIZE, 65_536);
    assert_eq!(PUBLIC_INPUTS_BYTES, 168);
    assert_eq!(K1, 4);
    assert_eq!(K2, 4);
    assert_eq!(M_S_RINGS, 32);
    assert_eq!(M_S_SCALARS, 8_192);
    assert_eq!(FS_MSG_BYTES, 440);
    assert_eq!(CLIENT_FIXED_BYTES, 47_700);
    assert_eq!(CLIENT_ZS_MIN_GR_BYTES, 17_408);
    assert_eq!(CLIENT_ZS_RAW_BYTES, 19_456);
    assert_eq!(MAX_CLIENT_PROOF_BYTES, 81_920);
}

#[test]
fn wire_fs_d_pub_and_proof_envelope_rejection() {
    let a_ring = ARingPrehash::from_seed([0x5Au8; 32]);
    let u_labels = [12345u64; U_LABEL_COEFFS];
    let h_u = a_ring.hash_u_labels(&u_labels);
    let h_fold = [Fp64::from_u64(9); H_FOLD_COEFFS];
    let (seed_c, c_i) = derive_fs_challenge(&DUMMY_NOOP_PUB, &h_u, &h_fold);
    assert!(is_valid_c255(&c_i));
    assert_eq!(fold255(&seed_c), c_i);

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
