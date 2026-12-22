#![cfg(target_arch = "wasm32")]

//! Independent Milestone 1 black-box WASM acceptance tests for `pq-wasm-sdk`.

use js_sys::{Date, Uint8Array};
use pq_lnps_zk::v2::ClientPublicParamsV2;
use pq_ring::Fp64;
use pq_spend_circuit::{HASH_FP_ELEMS, MERKLE_DEPTH, MerklePath, NoteWitness, SpendWitness};
use pq_wasm_sdk::{
    init_matrix_cache, prove_shielded_tx, verify_shielded_tx_sync, wasm_linear_memory_bytes,
    wasm_peak_heap_bytes, wasm_protocol_version, wasm_reset_peak_heap,
};
use pq_wire::DUMMY_NOOP_PUB;
use pq_wire::v2::{MAX_CLIENT_PROOF_V2_BYTES, PROTOCOL_VERSION_V2};
use wasm_bindgen_futures::JsFuture;
use wasm_bindgen_test::*;

wasm_bindgen_test_configure!(run_in_node_experimental);

#[wasm_bindgen_test]
async fn m1_wasm_blackbox_prove_verify_tamper_and_heap() {
    assert_eq!(wasm_protocol_version(), PROTOCOL_VERSION_V2);
    let seed = [0x42u8; 32];
    let key1 = JsFuture::from(init_matrix_cache(&seed)).await.unwrap();
    let key2 = JsFuture::from(init_matrix_cache(&seed)).await.unwrap();
    assert_eq!(key1.as_string(), key2.as_string());

    let pp_c = ClientPublicParamsV2::from_seed(seed).circuit;
    wasm_reset_peak_heap();
    let in0 = NoteWitness {
        value: 2_000_000,
        asset_id: 9,
        owner_pk: [0x11u8; 32],
        rho: [0x22u8; 32],
        r_cm: [0x33u8; 32],
    };
    let in1 = NoteWitness {
        value: 1_000_000,
        asset_id: 9,
        owner_pk: [0x44u8; 32],
        rho: [0x55u8; 32],
        r_cm: [0x66u8; 32],
    };
    let cm0 = pp_c.ajtai_note_commit(&in0);
    let cm1 = pp_c.ajtai_note_commit(&in1);
    let mut p0_sibs = [[Fp64::ZERO; HASH_FP_ELEMS]; MERKLE_DEPTH];
    let mut p1_sibs = [[Fp64::ZERO; HASH_FP_ELEMS]; MERKLE_DEPTH];
    let mut cur0 = cm0;
    let mut cur1 = cm1;
    for lvl in 0..(MERKLE_DEPTH - 1) {
        p0_sibs[lvl] = [Fp64::from_u64((lvl + 11) as u64); HASH_FP_ELEMS];
        p1_sibs[lvl] = [Fp64::from_u64((lvl + 57) as u64); HASH_FP_ELEMS];
        cur0 = pp_c.ajtai_merkle_compress(&cur0, &p0_sibs[lvl]);
        cur1 = pp_c.ajtai_merkle_compress(&p1_sibs[lvl], &cur1);
    }
    p0_sibs[MERKLE_DEPTH - 1] = cur1;
    p1_sibs[MERKLE_DEPTH - 1] = cur0;

    let wit = SpendWitness {
        in_notes: [in0, in1],
        out_notes: [
            NoteWitness {
                value: 1_800_000,
                asset_id: 9,
                owner_pk: [0x77u8; 32],
                rho: [0x88u8; 32],
                r_cm: [0x99u8; 32],
            },
            NoteWitness {
                value: 1_195_000,
                asset_id: 9,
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
        fee: 5_000,
    };
    let (pub_inputs, _) = wit.compute_public_inputs(&pp_c).unwrap();
    let wit_json = serde_json::to_string(&wit).unwrap();
    let pub_bytes = pub_inputs.to_bytes();

    let t0 = Date::now();
    let proof_js = JsFuture::from(prove_shielded_tx(
        wit_json,
        pub_bytes.to_vec(),
        vec![0xABu8; 32],
        None,
    ))
    .await
    .unwrap();
    let prove_ms = Date::now() - t0;

    let proof_u8 = Uint8Array::new(&proof_js);
    let mut proof_bytes = vec![0u8; proof_u8.length() as usize];
    proof_u8.copy_to(&mut proof_bytes);

    assert!(proof_bytes.len() <= MAX_CLIENT_PROOF_V2_BYTES);
    assert_eq!(proof_bytes[0], PROTOCOL_VERSION_V2);
    assert!(verify_shielded_tx_sync(&pub_bytes, &proof_bytes).unwrap());

    // Tamper pub_inputs, header flags, digests, z_s, and u_hints
    let mut bad_pub = pub_bytes;
    bad_pub[160] ^= 1;
    assert!(!verify_shielded_tx_sync(&bad_pub, &proof_bytes).unwrap());

    let mut bad_flags = proof_bytes.clone();
    bad_flags[1] ^= 1;
    assert!(verify_shielded_tx_sync(&pub_bytes, &bad_flags).is_err());

    let mut bad_digests = proof_bytes.clone();
    bad_digests[20] ^= 1;
    assert!(!verify_shielded_tx_sync(&pub_bytes, &bad_digests).unwrap());

    let mut bad_zs = proof_bytes.clone();
    let zs_idx = bad_zs.len() - 500;
    bad_zs[zs_idx] ^= 1;
    assert!(!verify_shielded_tx_sync(&pub_bytes, &bad_zs).unwrap());

    let mut bad_body = proof_bytes.clone();
    let last = bad_body.len() - 4;
    bad_body[last] ^= 1;
    assert!(!verify_shielded_tx_sync(&pub_bytes, &bad_body).unwrap());

    // DUMMY_NOOP_PUB in WASM
    let dummy_json = serde_json::to_string(&SpendWitness::dummy_noop()).unwrap();
    let dummy_pub_bytes = DUMMY_NOOP_PUB.to_bytes();
    let dummy_js = JsFuture::from(prove_shielded_tx(
        dummy_json,
        dummy_pub_bytes.to_vec(),
        vec![0xCDu8; 32],
        None,
    ))
    .await
    .unwrap();
    let dummy_u8 = Uint8Array::new(&dummy_js);
    let mut dummy_bytes = vec![0u8; dummy_u8.length() as usize];
    dummy_u8.copy_to(&mut dummy_bytes);
    assert!(dummy_bytes.len() <= MAX_CLIENT_PROOF_V2_BYTES);
    assert_eq!(dummy_bytes[0], PROTOCOL_VERSION_V2);
    assert!(verify_shielded_tx_sync(&dummy_pub_bytes, &dummy_bytes).unwrap());

    let peak_heap = wasm_peak_heap_bytes();
    let lin_mem = wasm_linear_memory_bytes();
    assert!(peak_heap < 65 * 1024 * 1024);
    assert!(lin_mem < 65 * 1024 * 1024);

    wasm_bindgen_test::console_log!(
        "M1 WASM simd128 acceptance: spend_proof={} B, dummy_proof={} B, prove_time={:.1} ms, peak_heap={:.2} MiB ({} B), linear_mem={:.2} MiB ({} B)",
        proof_bytes.len(),
        dummy_bytes.len(),
        prove_ms,
        peak_heap as f64 / (1024.0 * 1024.0),
        peak_heap,
        lin_mem as f64 / (1024.0 * 1024.0),
        lin_mem
    );
}
