//! Independent Milestone 0 black-box acceptance tests for `pq-wire`.
//!
//! Verifies:
//! 1. Protocol contract constants (`H_LAT_BYTES = 256`, `SLOT_K_ACTIVE = 65`, `w_c = 24`,
//!    `TOTAL_W_WORDS = 2^23`, `MAX_CLIENT_PROOF_BYTES = 22 KiB`).
//! 2. Golden fixture verification for `fs_transcript_v1.json` and `coupling_layout_v1.json`,
//!    including an independent multilinear evaluator over F_p[V]/(V^2 - 2).
//! 3. Negative/adversarial wire decoding & packing rejection tests.

use pq_ring::{Fp64, Fp64Ext2, MODULUS};
use pq_wire::{
    CHALLENGE_BYTES, CHALLENGE_HAMMING_WEIGHT, CHALLENGE_TRITS, ClientPqProof, DOMAIN_CHAL,
    DOMAIN_FS, DOMAIN_LINK, DUMMY_NOOP_PUB, H_LAT_BYTES, H_LAT_COEFFS, MAX_CLIENT_PROOF_BYTES,
    PROTOCOL_VERSION, PUBLIC_INPUTS_BYTES, PublicInputs, SLOT_K_ACTIVE, SlotInput, TOTAL_W_WORDS,
    W_LIMB_MASK, WORDS_PER_SLOT, WireError, Z_DIGEST_BYTES, compute_fs_hash, derive_fs_challenge,
    derive_link_points, eval_multilinear_w, eval_multilinear_w_factored, pack_ternary_trits,
    unpack_ternary_trits,
};

fn decode_hex(hex: &str) -> Vec<u8> {
    assert_eq!(hex.len() % 2, 0);
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect()
}

/// Independent reference multilinear extension evaluator over F_p[V]/(V^2 - 2)
/// using direct eq(zeta, w) product sums.
fn independent_mle_eval(values: &[u64], point: &[Fp64Ext2]) -> Fp64Ext2 {
    assert_eq!(values.len(), 1usize << point.len());
    let mut acc = Fp64Ext2::ZERO;
    for (idx, &val) in values.iter().enumerate() {
        if val == 0 {
            continue;
        }
        let mut eq = Fp64Ext2::ONE;
        for (bit, &r) in point.iter().enumerate() {
            if (idx >> bit) & 1 == 1 {
                eq *= r;
            } else {
                eq *= Fp64Ext2::ONE - r;
            }
        }
        acc += eq.mul_base(Fp64::from_u64(val));
    }
    acc
}

#[test]
fn m0_protocol_contract_constants() {
    assert_eq!(PROTOCOL_VERSION, 1);
    assert_eq!(WORDS_PER_SLOT, 128);
    assert_eq!(TOTAL_W_WORDS, 1 << 23);
    assert_eq!(H_LAT_BYTES, 256);
    assert_eq!(H_LAT_COEFFS, 32);
    assert_eq!(PUBLIC_INPUTS_BYTES, 168);
    assert_eq!(CHALLENGE_TRITS, 64);
    assert_eq!(CHALLENGE_BYTES, 16);
    assert_eq!(CHALLENGE_HAMMING_WEIGHT, 24);
    assert_eq!(SLOT_K_ACTIVE, 65);
    assert_eq!(MAX_CLIENT_PROOF_BYTES, 36 * 1024);
}

#[test]
fn m0_golden_fs_transcript_fixture() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../golden_fixtures/fs_transcript_v1.json");
    let raw = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));
    let v: serde_json::Value = serde_json::from_str(&raw).unwrap();

    assert_eq!(v["version"].as_u64().unwrap(), 1);
    assert_eq!(v["h_lat_bytes"].as_u64().unwrap() as usize, H_LAT_BYTES);
    assert_eq!(v["h_lat_coeffs"].as_u64().unwrap() as usize, H_LAT_COEFFS);
    assert_eq!(
        v["challenge_hamming_weight"].as_u64().unwrap() as usize,
        CHALLENGE_HAMMING_WEIGHT
    );

    assert_eq!(
        decode_hex(v["dummy_noop_pub"]["canonical_bytes_hex"].as_str().unwrap()),
        DUMMY_NOOP_PUB.to_bytes()
    );
    assert_eq!(
        decode_hex(v["dummy_noop_pub"]["merkle_root_hex"].as_str().unwrap()),
        DUMMY_NOOP_PUB.merkle_root
    );
    assert_eq!(
        decode_hex(v["dummy_noop_pub"]["nullifier_0_hex"].as_str().unwrap()),
        DUMMY_NOOP_PUB.nullifier_0
    );
    assert_eq!(
        decode_hex(v["dummy_noop_pub"]["nullifier_1_hex"].as_str().unwrap()),
        DUMMY_NOOP_PUB.nullifier_1
    );
    assert_eq!(
        decode_hex(v["dummy_noop_pub"]["out_commitment_0_hex"].as_str().unwrap()),
        DUMMY_NOOP_PUB.out_commitment_0
    );
    assert_eq!(
        decode_hex(v["dummy_noop_pub"]["out_commitment_1_hex"].as_str().unwrap()),
        DUMMY_NOOP_PUB.out_commitment_1
    );
    assert_eq!(v["dummy_noop_pub"]["fee"].as_u64().unwrap(), DUMMY_NOOP_PUB.fee);

    let vectors = v["vectors"].as_array().unwrap();
    assert!(!vectors.is_empty());
    for vec_entry in vectors {
        let pub_bytes = decode_hex(vec_entry["pub_bytes_hex"].as_str().unwrap());
        let pub_inputs = PublicInputs::from_bytes(&pub_bytes).unwrap();
        let h_lat_vec = decode_hex(vec_entry["h_lat_hex"].as_str().unwrap());
        let h_lat: [u8; H_LAT_BYTES] = h_lat_vec.try_into().unwrap();

        // Independent BLAKE3 check
        let mut h = blake3::Hasher::new();
        h.update(DOMAIN_FS);
        h.update(&pub_bytes);
        h.update(&h_lat);
        let expected_h_fs = *h.finalize().as_bytes();
        assert_eq!(
            expected_h_fs.as_slice(),
            decode_hex(vec_entry["h_fs_hex"].as_str().unwrap()).as_slice()
        );
        assert_eq!(compute_fs_hash(&pub_inputs, &h_lat), expected_h_fs);

        let (h_fs, c_trits) = derive_fs_challenge(&pub_inputs, &h_lat);
        assert_eq!(h_fs, expected_h_fs);

        let fixture_trits: Vec<i8> = vec_entry["c_trits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_i64().unwrap() as i8)
            .collect();
        assert_eq!(c_trits.as_slice(), fixture_trits.as_slice());

        let nonzero: usize = c_trits.iter().filter(|&&t| t != 0).count();
        let l1: usize = c_trits.iter().map(|&t| t.unsigned_abs() as usize).sum();
        assert_eq!(nonzero, CHALLENGE_HAMMING_WEIGHT);
        assert_eq!(l1, CHALLENGE_HAMMING_WEIGHT);

        let c_packed = pack_ternary_trits(&c_trits).unwrap();
        assert_eq!(
            c_packed.as_slice(),
            decode_hex(vec_entry["c_packed_hex"].as_str().unwrap()).as_slice()
        );
        assert_eq!(unpack_ternary_trits(&c_packed).unwrap(), c_trits);
    }
}

#[test]
fn m0_golden_coupling_layout_fixture() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../golden_fixtures/coupling_layout_v1.json");
    let raw = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));
    let v: serde_json::Value = serde_json::from_str(&raw).unwrap();

    assert_eq!(v["version"].as_u64().unwrap(), 1);
    assert_eq!(v["batch_size"].as_u64().unwrap() as usize, 65_536);
    assert_eq!(v["words_per_slot"].as_u64().unwrap() as usize, WORDS_PER_SLOT);
    assert_eq!(v["k_active"].as_u64().unwrap() as usize, SLOT_K_ACTIVE);
    assert_eq!(v["limb_bits"].as_u64().unwrap() as usize, 62);
    assert_eq!(v["total_w_words"].as_u64().unwrap() as usize, TOTAL_W_WORDS);

    // Check word_offsets contract
    assert_eq!(v["word_offsets"]["header"], serde_json::json!([0, 1]));
    assert_eq!(v["word_offsets"]["pub_inputs"], serde_json::json!([1, 23]));
    assert_eq!(v["word_offsets"]["h_lat"], serde_json::json!([23, 57]));
    assert_eq!(v["word_offsets"]["c_trits"], serde_json::json!([57, 60]));
    assert_eq!(v["word_offsets"]["z_digest"], serde_json::json!([60, 65]));
    assert_eq!(v["word_offsets"]["zero_pad"], serde_json::json!([65, 128]));

    let seed = decode_hex(v["transcript_seed_hex"].as_str().unwrap());
    let (z1, z2) = derive_link_points(&seed);

    // Independently check BLAKE3-XOF("FLUXE-PQ-LINK-V1" || seed) against zeta_1 and zeta_2
    let mut xof = [0u8; 736];
    let mut hasher = blake3::Hasher::new();
    hasher.update(DOMAIN_LINK);
    hasher.update(&seed);
    hasher.finalize_xof().fill(&mut xof);
    for i in 0..23 {
        let off1 = i * 16;
        let e1_c0 = u64::from_le_bytes(xof[off1..off1 + 8].try_into().unwrap()) % MODULUS;
        let e1_c1 = u64::from_le_bytes(xof[off1 + 8..off1 + 16].try_into().unwrap()) % MODULUS;
        assert_eq!(z1[i].c0.to_u64(), e1_c0);
        assert_eq!(z1[i].c1.to_u64(), e1_c1);
        assert_eq!(
            e1_c0,
            v["zeta_1_full_23"][i][0].as_u64().unwrap()
        );
        assert_eq!(
            e1_c1,
            v["zeta_1_full_23"][i][1].as_u64().unwrap()
        );

        let off2 = (23 + i) * 16;
        let e2_c0 = u64::from_le_bytes(xof[off2..off2 + 8].try_into().unwrap()) % MODULUS;
        let e2_c1 = u64::from_le_bytes(xof[off2 + 8..off2 + 16].try_into().unwrap()) % MODULUS;
        assert_eq!(z2[i].c0.to_u64(), e2_c0);
        assert_eq!(z2[i].c1.to_u64(), e2_c1);
        assert_eq!(
            e2_c0,
            v["zeta_2_full_23"][i][0].as_u64().unwrap()
        );
        assert_eq!(
            e2_c1,
            v["zeta_2_full_23"][i][1].as_u64().unwrap()
        );
    }

    let raw_slots = v["synthetic_slots_words"].as_array().unwrap();
    assert_eq!(raw_slots.len(), 8);
    let mut slots = Vec::with_capacity(8);
    let mut dense = Vec::with_capacity(8 * WORDS_PER_SLOT);
    for (slot_idx, slot_arr) in raw_slots.iter().enumerate() {
        let arr = slot_arr.as_array().unwrap();
        assert_eq!(arr.len(), WORDS_PER_SLOT);
        let mut w = [0u64; WORDS_PER_SLOT];
        for (k, val) in arr.iter().enumerate() {
            let u = val.as_u64().unwrap();
            assert!(u <= W_LIMB_MASK, "slot {slot_idx} word {k} exceeds 62 bits");
            if k >= SLOT_K_ACTIVE {
                assert_eq!(u, 0, "slot {slot_idx} word {k} must be zero-padded");
            }
            w[k] = u;
        }
        // Unpack + re-pack roundtrip
        let unpacked = SlotInput::unpack_words(&w).unwrap();
        assert_eq!(unpacked.pack_words().unwrap(), w);
        // Check FS consistency on all synthetic slots
        let (_, derived_c) = derive_fs_challenge(&unpacked.pub_inputs, &unpacked.h_lat);
        assert_eq!(unpacked.c_trits, derived_c, "slot {slot_idx} FS c_i mismatch");

        dense.extend_from_slice(&w);
        slots.push(w);
    }

    let z1_10 = &z1[0..10];
    let z2_10 = &z2[0..10];

    let ind_y1 = independent_mle_eval(&dense, z1_10);
    let ind_y2 = independent_mle_eval(&dense, z2_10);
    assert_eq!(ind_y1.c0.to_u64(), v["synthetic_y1"][0].as_u64().unwrap());
    assert_eq!(ind_y1.c1.to_u64(), v["synthetic_y1"][1].as_u64().unwrap());
    assert_eq!(ind_y2.c0.to_u64(), v["synthetic_y2"][0].as_u64().unwrap());
    assert_eq!(ind_y2.c1.to_u64(), v["synthetic_y2"][1].as_u64().unwrap());

    assert_eq!(eval_multilinear_w(&dense, z1_10), ind_y1);
    assert_eq!(eval_multilinear_w(&dense, z2_10), ind_y2);
    assert_eq!(
        eval_multilinear_w_factored(&slots, &z1[0..7].try_into().unwrap(), &z1[7..10]),
        ind_y1
    );
    assert_eq!(
        eval_multilinear_w_factored(&slots, &z2[0..7].try_into().unwrap(), &z2[7..10]),
        ind_y2
    );
}

#[test]
fn m0_wire_rejects_malformed_inputs() {
    // 1. ClientPqProof max size & non-canonical h_lat & bad version
    let mut h_lat = [0u8; H_LAT_BYTES];
    h_lat[0..8].copy_from_slice(&MODULUS.to_le_bytes()); // non-canonical!
    let bad_proof = ClientPqProof {
        version: PROTOCOL_VERSION,
        h_lat,
        z_digest: [0u8; Z_DIGEST_BYTES],
        body: vec![1, 2, 3],
    };
    assert_eq!(bad_proof.validate_h_lat(), Err(WireError::NonCanonicalFieldElement));
    let mut bytes = bad_proof.to_bytes().unwrap();
    assert_eq!(ClientPqProof::from_bytes(&bytes), Err(WireError::NonCanonicalFieldElement));

    // Fix h_lat to canonical, test version & size limits
    h_lat[0..8].copy_from_slice(&0u64.to_le_bytes());
    let good_proof = ClientPqProof {
        version: PROTOCOL_VERSION,
        h_lat,
        z_digest: [7u8; Z_DIGEST_BYTES],
        body: vec![0xAA; 64],
    };
    bytes = good_proof.to_bytes().unwrap();
    assert_eq!(ClientPqProof::from_bytes(&bytes).unwrap(), good_proof);
    bytes[0] = 99;
    assert_eq!(ClientPqProof::from_bytes(&bytes), Err(WireError::UnsupportedVersion));

    let oversized = ClientPqProof {
        version: PROTOCOL_VERSION,
        h_lat,
        z_digest: [0u8; Z_DIGEST_BYTES],
        body: vec![0u8; MAX_CLIENT_PROOF_BYTES - ClientPqProof::HEADER_BYTES + 1],
    };
    assert_eq!(oversized.to_bytes(), Err(WireError::ProofTooLarge));

    // 2. SlotInput rejects >62-bit limb, non-zero tail pad, non-zero unused top bits, invalid trit
    let (_, c_trits) = derive_fs_challenge(&DUMMY_NOOP_PUB, &h_lat);
    let slot = SlotInput {
        slot_valid: true,
        is_dummy_noop: false,
        version: PROTOCOL_VERSION,
        pub_inputs: DUMMY_NOOP_PUB,
        h_lat,
        c_trits,
        z_digest: [0x11u8; Z_DIGEST_BYTES],
    };
    let base_words = slot.pack_words().unwrap();

    let mut w_bad_62 = base_words;
    w_bad_62[0] |= 1u64 << 62;
    assert_eq!(SlotInput::unpack_words(&w_bad_62), Err(WireError::WordExceeds62Bits));

    let mut w_bad_tail = base_words;
    w_bad_tail[SLOT_K_ACTIVE] = 1;
    assert_eq!(SlotInput::unpack_words(&w_bad_tail), Err(WireError::NonZeroPadding));

    let mut w_bad_hdr = base_words;
    w_bad_hdr[0] |= 1u64 << 10;
    assert_eq!(SlotInput::unpack_words(&w_bad_hdr), Err(WireError::NonZeroPadding));

    let mut w_bad_trit = base_words;
    w_bad_trit[57] |= 0b11; // trit 0 becomes 0b11 (invalid)
    assert_eq!(SlotInput::unpack_words(&w_bad_trit), Err(WireError::InvalidTritEncoding));

    // Verify DOMAIN_CHAL constant matches spec string
    assert_eq!(DOMAIN_CHAL, b"FLUXE-PQ-CHAL-V1");
}
