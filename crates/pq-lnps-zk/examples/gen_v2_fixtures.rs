//! Generates canonical Wave-2 golden fixtures (`PROTOCOL_CONTRACT_V2.md` §6):
//! - `golden_fixtures/ring_256_v2.json`
//! - `golden_fixtures/client_fs_v2.json`
//! - `golden_fixtures/client_proof_v2.bin`
//! - `golden_fixtures/client_proof_v2_dummy.bin`
//!
//! Run:
//! `cargo run -p pq-lnps-zk --example gen_v2_fixtures --release`

use pq_fold::v2::{S64_DIM, embed_s64_in_rq256, mul_s64_rq256};
use pq_lnps_zk::v2::{
    B_L2_SQ_V2, ClientPublicParamsV2, VerifiedClientExtractV2, prove_client_proof_v2,
    verify_client_proof_v2_extract,
};
use pq_ring::ntt256::TABLES_256;
use pq_ring::{Fp64, Fp64Ext2, I_ROOT, MODULUS, RING_DIM_256, Rq256};
use pq_spend_circuit::{HASH_FP_ELEMS, MERKLE_DEPTH, MerklePath, NoteWitness, SpendWitness};
use pq_wire::poseidon2::{
    POSEIDON2_CAP, POSEIDON2_RATE, POSEIDON2_RF_HALF, POSEIDON2_RP, POSEIDON2_T, Poseidon2Params,
    Poseidon2Sponge, poseidon2_permute,
};
use pq_wire::shake256::Shake256;
use pq_wire::v2::{
    MAX_CLIENT_PROOF_V2_BYTES, PROTOCOL_VERSION_V2, build_fs_v2_message, compute_d_pub_v2,
    derive_fs_v2_challenge, fold255, is_valid_c255,
};
use pq_wire::{DUMMY_NOOP_PUB, PublicInputs};
use serde_json::{Value, json};
use std::fs;
use std::path::PathBuf;

fn to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

fn fp_slice_u64(xs: &[Fp64]) -> Vec<u64> {
    xs.iter().map(|x| x.to_u64()).collect()
}

fn build_golden_spend_witness(pp: &ClientPublicParamsV2) -> (SpendWitness, PublicInputs) {
    let cp = &pp.circuit;
    let in0 = NoteWitness {
        value: 1_500_000,
        asset_id: 7,
        owner_pk: [0x11u8; 32],
        rho: [0x22u8; 32],
        r_cm: [0x33u8; 32],
    };
    let in1 = NoteWitness {
        value: 500_000,
        asset_id: 7,
        owner_pk: [0x44u8; 32],
        rho: [0x55u8; 32],
        r_cm: [0x66u8; 32],
    };
    let cm0 = cp.ajtai_note_commit(&in0);
    let cm1 = cp.ajtai_note_commit(&in1);
    let mut p0_sibs = [[Fp64::ZERO; HASH_FP_ELEMS]; MERKLE_DEPTH];
    let mut p1_sibs = [[Fp64::ZERO; HASH_FP_ELEMS]; MERKLE_DEPTH];
    let mut cur0 = cm0;
    let mut cur1 = cm1;
    for lvl in 0..(MERKLE_DEPTH - 1) {
        p0_sibs[lvl] = [Fp64::from_u64((lvl + 3) as u64); HASH_FP_ELEMS];
        p1_sibs[lvl] = [Fp64::from_u64((lvl + 41) as u64); HASH_FP_ELEMS];
        cur0 = cp.ajtai_merkle_compress(&cur0, &p0_sibs[lvl]);
        cur1 = cp.ajtai_merkle_compress(&p1_sibs[lvl], &cur1);
    }
    p0_sibs[MERKLE_DEPTH - 1] = cur1;
    p1_sibs[MERKLE_DEPTH - 1] = cur0;

    let wit = SpendWitness {
        in_notes: [in0, in1],
        out_notes: [
            NoteWitness {
                value: 1_200_000,
                asset_id: 7,
                owner_pk: [0x77u8; 32],
                rho: [0x88u8; 32],
                r_cm: [0x99u8; 32],
            },
            NoteWitness {
                value: 790_000,
                asset_id: 7,
                owner_pk: [0xAAu8; 32],
                rho: [0xBBu8; 32],
                r_cm: [0xCCu8; 32],
            },
        ],
        nk: [[0x01u8; 32], [0x02u8; 32]],
        merkle_paths: [
            MerklePath {
                siblings: p0_sibs.to_vec(),
                dir_bits: [0u8; MERKLE_DEPTH],
            },
            MerklePath {
                siblings: p1_sibs.to_vec(),
                dir_bits: [1u8; MERKLE_DEPTH],
            },
        ],
        fee: 10_000,
    };
    let (pub_inputs, _) = wit.compute_public_inputs(cp).unwrap();
    (wit, pub_inputs)
}

fn extract_to_json(
    label: &str,
    rng_seed: &[u8; 32],
    pub_inputs: &PublicInputs,
    proof_bytes: &[u8],
    ext: &VerifiedClientExtractV2,
) -> Value {
    json!({
        "label": label,
        "rng_seed_hex": to_hex(rng_seed),
        "pub_inputs_hex": to_hex(&pub_inputs.to_bytes()),
        "proof_size_bytes": proof_bytes.len(),
        "proof_hex": to_hex(proof_bytes),
        "extract": {
            "u_i": [
                fp_slice_u64(&ext.u_i[0].coeffs),
                fp_slice_u64(&ext.u_i[1].coeffs),
            ],
            "u1_fp": fp_slice_u64(&ext.u1_fp),
            "u0_ints": ext.u0_ints.to_vec(),
            "u_labels": ext.u_labels.to_vec(),
            "u_hints": ext.u_hints.to_vec(),
            "z_0": ext.z_0.to_vec(),
            "z_s": ext.z_s,
            "r_e": ext.r_e.to_vec(),
            "l2_sq": ext.l2_sq.to_string(),
            "l2_slack": ext.l2_slack,
            "p_s": ext.p_s.iter().map(|e| [e.c0.to_u64(), e.c1.to_u64()]).collect::<Vec<_>>(),
            "p_y": ext.p_y.iter().map(|e| [e.c0.to_u64(), e.c1.to_u64()]).collect::<Vec<_>>(),
            "h_u": fp_slice_u64(&ext.h_u),
            "h_fold": fp_slice_u64(&ext.h_fold),
            "seed_c_hex": to_hex(&ext.seed_c),
            "c_i": ext.c_i.to_vec(),
        }
    })
}

fn build_ring_256_v2_json() -> Value {
    // 1. Fp64 vectors
    let fp_pairs: Vec<(u64, u64)> = vec![
        (0, 1),
        (MODULUS - 1, 1),
        (MODULUS - 1, MODULUS - 1),
        (0x1234_5678_9ABC_DEF0, 0xFEDC_BA98_7654_3210),
        (I_ROOT, I_ROOT),
        (2, (MODULUS - 1) / 2),
    ];
    let fp64_vectors: Vec<Value> = fp_pairs
        .iter()
        .map(|&(a_u, b_u)| {
            let a = Fp64::from_u64(a_u);
            let b = Fp64::from_u64(b_u);
            json!({
                "a": a.to_u64(),
                "b": b.to_u64(),
                "add": a.add(b).to_u64(),
                "sub": a.sub(b).to_u64(),
                "mul": a.mul(b).to_u64(),
                "neg_a": a.neg().to_u64(),
                "inv_a": a.inv().map(|x| x.to_u64()),
            })
        })
        .collect();

    // 2. Fp64Ext2 (V^2 - 2) vectors
    let ext2_pairs = vec![
        (
            Fp64Ext2::new(Fp64::from_u64(3), Fp64::from_u64(5)),
            Fp64Ext2::new(Fp64::from_u64(7), Fp64::from_u64(11)),
        ),
        (
            Fp64Ext2::new(Fp64::from_u64(MODULUS - 1), Fp64::from_u64(MODULUS - 2)),
            Fp64Ext2::new(Fp64::from_u64(0x1234_5678_9ABC_DEF0), Fp64::from_u64(0x0FED_CBA9_8765_4321)),
        ),
    ];
    let ext2_vectors: Vec<Value> = ext2_pairs
        .iter()
        .map(|&(a, b)| {
            let inv_a = a.inv().map(|x| [x.c0.to_u64(), x.c1.to_u64()]);
            let add = a.add(b);
            let sub = a.sub(b);
            let mul = a.mul(b);
            json!({
                "a": [a.c0.to_u64(), a.c1.to_u64()],
                "b": [b.c0.to_u64(), b.c1.to_u64()],
                "add": [add.c0.to_u64(), add.c1.to_u64()],
                "sub": [sub.c0.to_u64(), sub.c1.to_u64()],
                "mul": [mul.c0.to_u64(), mul.c1.to_u64()],
                "inv_a": inv_a,
            })
        })
        .collect();

    // 3. Rq256 deterministic multiplication vectors (full + short + sparse + monomial)
    let mut a_c = [Fp64::ZERO; RING_DIM_256];
    let mut b_c = [Fp64::ZERO; RING_DIM_256];
    let mut short_b = [0i64; RING_DIM_256];
    for i in 0..RING_DIM_256 {
        a_c[i] = Fp64::from_u64((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(17));
        b_c[i] = Fp64::from_u64((i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9).wrapping_add(31));
        short_b[i] = ((i as i64 * 19_321) % 500_001) - 250_000;
    }
    let rq_a = Rq256::from_coeffs(a_c);
    let rq_b = Rq256::from_coeffs(b_c);
    let rq_prod = rq_a.mul(&rq_b);
    assert_eq!(rq_prod, rq_a.mul_schoolbook_u128(&rq_b));
    let rq_short_prod = rq_a.mul_by_short_i64(&short_b);
    let rq_mono_73 = rq_a.mul_monomial(73, 1);
    let rq_mono_200_neg = rq_a.mul_monomial(200, -1);

    // 4. S_64 subset R_{p,256} embedding & commutativity vectors
    let mut rho1 = [0i8; S64_DIM];
    let mut rho2 = [0i8; S64_DIM];
    for t in 0..36 {
        rho1[t] = match t % 4 {
            0 => 1,
            1 => -1,
            2 => 2,
            _ => -2,
        };
        rho2[(t * 5 + 3) % S64_DIM] = if t % 2 == 0 { 1 } else { -2 };
    }
    let emb1 = embed_s64_in_rq256(&rho1);
    let emb2 = embed_s64_in_rq256(&rho2);
    let s64_mul_a = mul_s64_rq256(&rho1, &rq_a);
    assert_eq!(s64_mul_a, emb1.mul(&rq_a));
    assert_eq!(s64_mul_a, rq_a.mul(&emb1));
    let comm_lhs = emb1.mul(&rq_a).mul(&emb2);
    let comm_rhs = emb2.mul(&rq_a).mul(&emb1);
    assert_eq!(comm_lhs, comm_rhs);

    // 5. Fold255 vectors
    let fold_seeds: Vec<[u8; 32]> = vec![
        [0x00u8; 32],
        [0xFFu8; 32],
        {
            let mut s = [0u8; 32];
            for i in 0..16 {
                s[i] = 0xFF; // hw=128, bit255=0
            }
            s
        },
        {
            let mut s = [0u8; 32];
            for i in 16..32 {
                s[i] = 0xFF; // hw=128, bit255=1 -> flipped to match above!
            }
            s
        },
        Shake256::digest::<32>(b"FLUXE-PQ-FOLD255-KAT-V2"),
    ];
    let fold255_vectors: Vec<Value> = fold_seeds
        .iter()
        .map(|s| {
            let c = fold255(s);
            assert!(is_valid_c255(&c));
            let weight: usize = c.iter().map(|&b| b as usize).sum();
            json!({
                "seed_hex": to_hex(s),
                "c_bits": c.to_vec(),
                "weight": weight,
            })
        })
        .collect();

    json!({
        "protocol_version": PROTOCOL_VERSION_V2,
        "modulus_p": MODULUS,
        "i_root": I_ROOT,
        "ext2_non_residue": 2,
        "ring_dim": RING_DIM_256,
        "ls_invertibility_bound": 3_037_000_499u64,
        "ntt256_primes": [TABLES_256[0].q, TABLES_256[1].q, TABLES_256[2].q],
        "ntt256_q0_inv_q1": 1_932_310_786u64,
        "ntt256_q01_inv_q2": 1_774_095_118u64,
        "fp64_vectors": fp64_vectors,
        "fp64_ext2_vectors": ext2_vectors,
        "rq256_vectors": {
            "a": fp_slice_u64(&rq_a.coeffs),
            "b": fp_slice_u64(&rq_b.coeffs),
            "prod_ab": fp_slice_u64(&rq_prod.coeffs),
            "short_b": short_b.to_vec(),
            "prod_a_short_b": fp_slice_u64(&rq_short_prod.coeffs),
            "mono_73_pos": fp_slice_u64(&rq_mono_73.coeffs),
            "mono_200_neg": fp_slice_u64(&rq_mono_200_neg.coeffs),
        },
        "s64_subring_vectors": {
            "rho1": rho1.to_vec(),
            "rho2": rho2.to_vec(),
            "emb1_mul_a": fp_slice_u64(&s64_mul_a.coeffs),
            "comm_emb1_a_emb2": fp_slice_u64(&comm_lhs.coeffs),
        },
        "fold255_vectors": fold255_vectors,
    })
}

fn build_client_fs_v2_json(
    matrix_seed: [u8; 32],
    pp: &ClientPublicParamsV2,
    spend_proof_bytes: &[u8],
    spend_pub: &PublicInputs,
    spend_rng: &[u8; 32],
    spend_ext: &VerifiedClientExtractV2,
    dummy_proof_bytes: &[u8],
    dummy_rng: &[u8; 32],
    dummy_ext: &VerifiedClientExtractV2,
) -> Value {
    // 1. Poseidon2-Q64 KAT vectors
    let p2 = Poseidon2Params::new();
    let p2_inputs: Vec<[Fp64; POSEIDON2_T]> = vec![
        [Fp64::ZERO; POSEIDON2_T],
        core::array::from_fn(|i| Fp64::from_u64(i as u64)),
        core::array::from_fn(|i| {
            Fp64::from_u64((i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        }),
    ];
    let p2_perm_vectors: Vec<Value> = p2_inputs
        .iter()
        .map(|inp| {
            let mut st = *inp;
            poseidon2_permute(&mut st, &p2);
            json!({
                "in": fp_slice_u64(inp),
                "out": fp_slice_u64(&st),
            })
        })
        .collect();

    let mut sponge = Poseidon2Sponge::new_with_params(p2.clone(), b"FLUXE-PQ-POSEIDON2-SPONGE-KAT-V2");
    for i in 0..11u64 {
        sponge.absorb(Fp64::from_u64(i * 1000 + 7));
    }
    let sponge_out: Vec<u64> = (0..6).map(|_| sponge.squeeze_fp64().to_u64()).collect();

    // 2. A_ring & 4-perm SHAKE256 FS KAT using the genuine spend extract
    let fs_msg_440b = build_fs_v2_message(spend_pub, &spend_ext.h_u, &spend_ext.h_fold);
    let (fs_seed_c, fs_c_i) = derive_fs_v2_challenge(spend_pub, &spend_ext.h_u, &spend_ext.h_fold);
    assert_eq!(fs_seed_c, spend_ext.seed_c);
    assert_eq!(fs_c_i, spend_ext.c_i);

    // 3. Stage-B D_pub KAT over [spend_pub, DUMMY_NOOP_PUB]
    let d_pub_2 = compute_d_pub_v2(&[*spend_pub, DUMMY_NOOP_PUB]);

    json!({
        "protocol_version": PROTOCOL_VERSION_V2,
        "max_client_proof_bytes": MAX_CLIENT_PROOF_V2_BYTES,
        "b_l2_sq": B_L2_SQ_V2.to_string(),
        "l2_slack_bits": 45,
        "l2_slack_top_weight_T": 7_407_813_955_585u64,
        "matrix_seed_hex": to_hex(&matrix_seed),
        "dummy_noop_pub_hex": to_hex(&DUMMY_NOOP_PUB.to_bytes()),
        "poseidon2_q64_kats": {
            "t": POSEIDON2_T,
            "rate": POSEIDON2_RATE,
            "cap": POSEIDON2_CAP,
            "r_f": POSEIDON2_RF_HALF * 2,
            "r_p": POSEIDON2_RP,
            "diag": fp_slice_u64(&p2.diag),
            "rc_front": p2.rc_front.iter().map(|r| fp_slice_u64(r)).collect::<Vec<_>>(),
            "rc_partial": fp_slice_u64(&p2.rc_partial),
            "rc_back": p2.rc_back.iter().map(|r| fp_slice_u64(r)).collect::<Vec<_>>(),
            "perm_vectors": p2_perm_vectors,
            "sponge_kat_out_6": sponge_out,
        },
        "a_ring_kats": {
            "a_base_first_32": fp_slice_u64(&pp.a_ring.a_base[..32]),
            "spend_u_labels": spend_ext.u_labels.to_vec(),
            "spend_h_u": fp_slice_u64(&spend_ext.h_u),
        },
        "fs_shake256_4perm_kat": {
            "pub_inputs_hex": to_hex(&spend_pub.to_bytes()),
            "h_u": fp_slice_u64(&spend_ext.h_u),
            "h_fold": fp_slice_u64(&spend_ext.h_fold),
            "fs_msg_440b_hex": to_hex(&fs_msg_440b),
            "seed_c_hex": to_hex(&fs_seed_c),
            "c_i": fs_c_i.to_vec(),
            "d_pub_2slots_hex": to_hex(&d_pub_2),
        },
        "golden_client_proofs": [
            extract_to_json("spend_2in2out", spend_rng, spend_pub, spend_proof_bytes, spend_ext),
            extract_to_json("dummy_noop", dummy_rng, &DUMMY_NOOP_PUB, dummy_proof_bytes, dummy_ext),
        ],
    })
}

fn main() {
    let out_dir = PathBuf::from("/home/ubuntu/teamwork_projects/fluxe_pq_workspace/golden_fixtures");
    fs::create_dir_all(&out_dir).expect("create golden_fixtures dir");

    let matrix_seed = [0x42u8; 32];
    let pp = ClientPublicParamsV2::from_seed(matrix_seed);

    let (spend_wit, spend_pub) = build_golden_spend_witness(&pp);
    let spend_rng = [0x99u8; 32];
    let spend_proof =
        prove_client_proof_v2(&pp, &spend_pub, &spend_wit, &spend_rng).expect("prove spend v2");
    let spend_bytes = spend_proof.to_bytes().expect("encode spend v2");
    let spend_ext =
        verify_client_proof_v2_extract(&pp, &spend_pub, &spend_proof).expect("verify spend v2");

    let dummy_rng = [0xAAu8; 32];
    let dummy_proof =
        prove_client_proof_v2(&pp, &DUMMY_NOOP_PUB, &SpendWitness::dummy_noop(), &dummy_rng)
            .expect("prove dummy v2");
    let dummy_bytes = dummy_proof.to_bytes().expect("encode dummy v2");
    let dummy_ext = verify_client_proof_v2_extract(&pp, &DUMMY_NOOP_PUB, &dummy_proof)
        .expect("verify dummy v2");

    let ring_json = build_ring_256_v2_json();
    let client_json = build_client_fs_v2_json(
        matrix_seed,
        &pp,
        &spend_bytes,
        &spend_pub,
        &spend_rng,
        &spend_ext,
        &dummy_bytes,
        &dummy_rng,
        &dummy_ext,
    );

    fs::write(
        out_dir.join("ring_256_v2.json"),
        serde_json::to_string_pretty(&ring_json).unwrap(),
    )
    .expect("write ring_256_v2.json");
    fs::write(
        out_dir.join("client_fs_v2.json"),
        serde_json::to_string_pretty(&client_json).unwrap(),
    )
    .expect("write client_fs_v2.json");
    fs::write(out_dir.join("client_proof_v2.bin"), &spend_bytes)
        .expect("write client_proof_v2.bin");
    fs::write(out_dir.join("client_proof_v2_dummy.bin"), &dummy_bytes)
        .expect("write client_proof_v2_dummy.bin");

    println!(
        "Generated Wave-2 golden fixtures in {}: spend_proof={} B, dummy_proof={} B, spend_l2_sq={}, spend_hints={} B",
        out_dir.display(),
        spend_bytes.len(),
        dummy_bytes.len(),
        spend_ext.l2_sq,
        spend_proof.u_hints.len(),
    );
}
