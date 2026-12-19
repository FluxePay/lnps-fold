use pq_lnps_zk::{ClientPublicParams, verify_client_proof};
use pq_wire::{ClientPqProof, DUMMY_NOOP_PUB, PublicInputs};
use std::path::Path;

fn from_hex(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0);
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

#[test]
fn m1_golden_fixtures_verify_cleanly() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../golden_fixtures");
    let json_raw = std::fs::read_to_string(dir.join("spend_circuit_v1.json")).unwrap();
    let v: serde_json::Value = serde_json::from_str(&json_raw).unwrap();

    let pp_seed: [u8; 32] = from_hex(v["pp_seed_hex"].as_str().unwrap())
        .try_into()
        .unwrap();
    let pp = ClientPublicParams::from_seed(pp_seed);

    let bin_bytes = std::fs::read(dir.join("client_proof_v1.bin")).unwrap();
    let bin_proof = ClientPqProof::from_bytes(&bin_bytes).unwrap();
    verify_client_proof(&DUMMY_NOOP_PUB, &bin_proof, &pp).unwrap();

    let spend_pub_bytes: [u8; 168] = from_hex(v["spend_fixture"]["pub_inputs_hex"].as_str().unwrap())
        .try_into()
        .unwrap();
    let spend_pub = PublicInputs::from_bytes(&spend_pub_bytes).unwrap();
    let spend_proof_bytes = from_hex(v["spend_fixture"]["proof_hex"].as_str().unwrap());
    let spend_proof = ClientPqProof::from_bytes(&spend_proof_bytes).unwrap();
    verify_client_proof(&spend_pub, &spend_proof, &pp).unwrap();

    let dummy_hex_bytes = from_hex(v["dummy_noop_fixture"]["proof_hex"].as_str().unwrap());
    assert_eq!(dummy_hex_bytes, bin_bytes);
}
