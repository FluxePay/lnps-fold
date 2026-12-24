#![cfg(target_arch = "wasm32")]

use js_sys::{Date, Uint8Array};
use lnps_zk::ClientPublicParams;
use lnps_ring::Fp64;
use lnps_spend_circuit::{MerklePath, NoteWitness, SpendWitness};
use lnps_wasm_sdk::{
    init_matrix_cache, protocol_version, prove_shielded_tx, verify_shielded_tx_sync,
    wasm_linear_memory_bytes, wasm_peak_heap_bytes, wasm_protocol_version, wasm_reset_peak_heap,
};
use lnps_wire::{DUMMY_NOOP_PUB, MAX_CLIENT_PROOF_BYTES, PROTOCOL_VERSION};
use wasm_bindgen_futures::JsFuture;
use wasm_bindgen_test::*;

wasm_bindgen_test_configure!(run_in_node_experimental);

#[wasm_bindgen_test]
async fn wasm_init_cache_prove_verify_and_measure_heap_and_latency() {
    assert_eq!(protocol_version(), PROTOCOL_VERSION);
    assert_eq!(wasm_protocol_version(), PROTOCOL_VERSION);
    let seed = [0x77u8; 32];
    let key1 = JsFuture::from(init_matrix_cache(&seed)).await.unwrap();
    let key2 = JsFuture::from(init_matrix_cache(&seed)).await.unwrap();
    assert_eq!(key1.as_string(), key2.as_string());

    let pp_c = ClientPublicParams::from_seed(seed).circuit;
    wasm_reset_peak_heap();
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
    let cm0 = pp_c.ajtai_note_commit(&in0);
    let cm1 = pp_c.ajtai_note_commit(&in1);
    let mut p0_sibs = [[Fp64::ZERO; 14]; 32];
    let mut p1_sibs = [[Fp64::ZERO; 14]; 32];
    let mut cur0 = cm0;
    let mut cur1 = cm1;
    for lvl in 0..31 {
        p0_sibs[lvl] = [Fp64::from_u64((lvl + 3) as u64); 14];
        p1_sibs[lvl] = [Fp64::from_u64((lvl + 41) as u64); 14];
        cur0 = pp_c.ajtai_merkle_compress(&cur0, &p0_sibs[lvl]);
        cur1 = pp_c.ajtai_merkle_compress(&p1_sibs[lvl], &cur1);
    }
    p0_sibs[31] = cur1;
    p1_sibs[31] = cur0;

    let wit = SpendWitness {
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
    let (pub_inputs, _) = wit.compute_public_inputs(&pp_c).unwrap();
    let wit_json = serde_json::to_string(&wit).unwrap();
    let pub_bytes = pub_inputs.to_bytes();

    let t0 = Date::now();
    let proof_js = JsFuture::from(prove_shielded_tx(
        wit_json,
        pub_bytes.to_vec(),
        vec![0x55u8; 32],
        None,
    ))
    .await
    .unwrap();
    let elapsed_ms = Date::now() - t0;

    let proof_u8 = Uint8Array::new(&proof_js);
    let mut proof_bytes = vec![0u8; proof_u8.length() as usize];
    proof_u8.copy_to(&mut proof_bytes);

    assert!(
        proof_bytes.len() <= MAX_CLIENT_PROOF_BYTES,
        "WASM proof size {} > {}",
        proof_bytes.len(),
        MAX_CLIENT_PROOF_BYTES
    );
    assert_eq!(proof_bytes[0], PROTOCOL_VERSION);
    assert!(verify_shielded_tx_sync(&pub_bytes, &proof_bytes).unwrap());

    // Tampered public inputs must verify false
    let mut bad_pub = pub_bytes;
    bad_pub[160] ^= 1;
    assert!(!verify_shielded_tx_sync(&bad_pub, &proof_bytes).unwrap());

    // Tampered header flags rejected
    let mut bad_flags = proof_bytes.clone();
    bad_flags[1] |= 0x02;
    assert!(verify_shielded_tx_sync(&pub_bytes, &bad_flags).is_err());

    // DUMMY_NOOP_PUB in WASM
    let dummy_json = serde_json::to_string(&SpendWitness::dummy_noop()).unwrap();
    let dummy_pub_bytes = DUMMY_NOOP_PUB.to_bytes();
    let dummy_js = JsFuture::from(prove_shielded_tx(
        dummy_json,
        dummy_pub_bytes.to_vec(),
        vec![0x66u8; 32],
        None,
    ))
    .await
    .unwrap();
    let dummy_u8 = Uint8Array::new(&dummy_js);
    let mut dummy_bytes = vec![0u8; dummy_u8.length() as usize];
    dummy_u8.copy_to(&mut dummy_bytes);
    assert!(dummy_bytes.len() <= MAX_CLIENT_PROOF_BYTES);
    assert_eq!(dummy_bytes[0], PROTOCOL_VERSION);
    assert!(verify_shielded_tx_sync(&dummy_pub_bytes, &dummy_bytes).unwrap());

    let peak_heap = wasm_peak_heap_bytes();
    let lin_mem = wasm_linear_memory_bytes();
    assert!(
        peak_heap < 65 * 1024 * 1024,
        "WASM peak heap {} B exceeded 65 MiB!",
        peak_heap
    );
    assert!(
        lin_mem < 65 * 1024 * 1024,
        "WASM linear memory {} B exceeded 65 MiB!",
        lin_mem
    );

    wasm_bindgen_test::console_log!(
        "WASM simd128 prove metrics: proof={} B, prove_time={:.1} ms, peak_heap={:.2} MiB, linear_mem={:.2} MiB",
        proof_bytes.len(),
        elapsed_ms,
        peak_heap as f64 / (1024.0 * 1024.0),
        lin_mem as f64 / (1024.0 * 1024.0),
    );
}
