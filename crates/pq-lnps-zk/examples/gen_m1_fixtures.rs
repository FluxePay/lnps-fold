use pq_fold::FoldProof;
use pq_lnps_zk::{ClientPublicParams, prove_client_proof, verify_client_proof};
use pq_ring::Fp64;
use pq_spend_circuit::{
    CCS_NUM_CONS, CCS_NUM_VARS, HASH_FP_ELEMS, MERKLE_DEPTH, MerklePath, NoteWitness, SpendWitness,
    build_ccs_witness,
};
use pq_wire::{DUMMY_NOOP_PUB, MAX_CLIENT_PROOF_BYTES};
use std::path::Path;

fn to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

fn main() {
    let pp_seed = [0x42u8; 32];
    let pp = ClientPublicParams::from_seed(pp_seed);

    // 1. Canonical 2-in-2-out spend witness & proof
    let in0 = NoteWitness {
        value: 1_000_000,
        asset_id: 7,
        owner_pk: [0x22u8; 32],
        rho: [0x33u8; 32],
        r_cm: [0x44u8; 32],
    };
    let in1 = NoteWitness {
        value: 500_000,
        asset_id: 7,
        owner_pk: [0x55u8; 32],
        rho: [0x66u8; 32],
        r_cm: [0x77u8; 32],
    };
    let cm0 = pp.circuit.ajtai_note_commit(&in0);
    let cm1 = pp.circuit.ajtai_note_commit(&in1);
    let mut p0_sibs = [[Fp64::ZERO; 14]; 32];
    let mut p1_sibs = [[Fp64::ZERO; 14]; 32];
    let mut cur0 = cm0;
    let mut cur1 = cm1;
    for lvl in 0..31 {
        p0_sibs[lvl] = [Fp64::from_u64((lvl + 3) as u64); 14];
        p1_sibs[lvl] = [Fp64::from_u64((lvl + 41) as u64); 14];
        cur0 = pp.circuit.ajtai_merkle_compress(&cur0, &p0_sibs[lvl]);
        cur1 = pp.circuit.ajtai_merkle_compress(&p1_sibs[lvl], &cur1);
    }
    p0_sibs[31] = cur1;
    p1_sibs[31] = cur0;

    let spend_wit = SpendWitness {
        in_notes: [in0, in1],
        out_notes: [
            NoteWitness {
                value: 900_000,
                asset_id: 7,
                owner_pk: [0x88u8; 32],
                rho: [0x99u8; 32],
                r_cm: [0xAAu8; 32],
            },
            NoteWitness {
                value: 590_000,
                asset_id: 7,
                owner_pk: [0xBBu8; 32],
                rho: [0xCCu8; 32],
                r_cm: [0xDDu8; 32],
            },
        ],
        nk: [[0x11u8; 32], [0x12u8; 32]],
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
    let (spend_pub, spend_digests) = spend_wit.compute_public_inputs(&pp.circuit).unwrap();
    let spend_proof = prove_client_proof(&pp, &spend_pub, &spend_wit, &[0x55u8; 32]).unwrap();
    verify_client_proof(&spend_pub, &spend_proof, &pp).unwrap();
    let spend_proof_bytes = spend_proof.to_bytes().unwrap();

    // 2. Canonical DUMMY_NOOP_PUB & DUMMY_NOOP_PROOF
    let dummy_wit = SpendWitness::dummy_noop();
    let (_, dummy_digests) =
        build_ccs_witness(&dummy_wit, &pp.circuit, &DUMMY_NOOP_PUB, &[0x11u8; 32]).unwrap();
    let dummy_proof =
        prove_client_proof(&pp, &DUMMY_NOOP_PUB, &dummy_wit, &[0x66u8; 32]).unwrap();
    verify_client_proof(&DUMMY_NOOP_PUB, &dummy_proof, &pp).unwrap();
    let dummy_proof_bytes = dummy_proof.to_bytes().unwrap();

    let json = serde_json::json!({
        "version": 1,
        "pp_seed_hex": to_hex(&pp_seed),
        "circuit_params": {
            "merkle_depth": MERKLE_DEPTH,
            "hash_fp_elems": HASH_FP_ELEMS,
            "ccs_num_vars": CCS_NUM_VARS,
            "ccs_num_cons": CCS_NUM_CONS,
            "fold_proof_bytes": FoldProof::EXPECTED_BYTES,
            "max_client_proof_bytes": MAX_CLIENT_PROOF_BYTES,
        },
        "spend_fixture": {
            "pub_inputs_hex": to_hex(&spend_pub.to_bytes()),
            "digests_hex": to_hex(&spend_digests.to_bytes()),
            "h_lat_hex": to_hex(&spend_proof.h_lat),
            "z_digest_hex": to_hex(&spend_proof.z_digest),
            "proof_bytes_len": spend_proof_bytes.len(),
            "proof_hex": to_hex(&spend_proof_bytes),
        },
        "dummy_noop_fixture": {
            "pub_inputs_hex": to_hex(&DUMMY_NOOP_PUB.to_bytes()),
            "digests_hex": to_hex(&dummy_digests.to_bytes()),
            "h_lat_hex": to_hex(&dummy_proof.h_lat),
            "z_digest_hex": to_hex(&dummy_proof.z_digest),
            "proof_bytes_len": dummy_proof_bytes.len(),
            "proof_hex": to_hex(&dummy_proof_bytes),
        }
    });

    let out_dir = Path::new("/home/ubuntu/teamwork_projects/fluxe_pq_workspace/golden_fixtures");
    std::fs::write(
        out_dir.join("spend_circuit_v1.json"),
        serde_json::to_string_pretty(&json).unwrap(),
    )
    .unwrap();
    std::fs::write(out_dir.join("client_proof_v1.bin"), &dummy_proof_bytes).unwrap();
    println!(
        "Wrote spend_circuit_v1.json and client_proof_v1.bin (spend={} B, dummy_noop={} B)",
        spend_proof_bytes.len(),
        dummy_proof_bytes.len()
    );
}
