use pq_ring::{Fp64, Fp64Ext2, Rq, I_ROOT, MODULUS, RING_DIM};
use pq_wire::{
    derive_fs_challenge, derive_link_points, eval_multilinear_w, eval_multilinear_w_factored,
    pack_ternary_trits, PublicInputs, SlotInput, BATCH_SIZE, CHALLENGE_HAMMING_WEIGHT,
    DOMAIN_AFS, DOMAIN_CHAL, DOMAIN_FS, DOMAIN_LINK, DOMAIN_ZDIGEST, DUMMY_NOOP_PUB, H_LAT_BYTES,
    H_LAT_COEFFS, PROTOCOL_VERSION, SLOT_K_ACTIVE, SLOT_WORD_CHAL_LEN, SLOT_WORD_CHAL_START,
    SLOT_WORD_HEADER, SLOT_WORD_HLAT_LEN, SLOT_WORD_HLAT_START, SLOT_WORD_PUB_LEN,
    SLOT_WORD_PUB_START, SLOT_WORD_ZDIGEST_LEN, SLOT_WORD_ZDIGEST_START, TOTAL_W_WORDS,
    WORDS_PER_SLOT, W_LIMB_BITS, Z_DIGEST_BYTES,
};
use serde_json::json;
use std::fs;
use std::path::PathBuf;

fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn synth_rq_u64(seed: u64) -> Rq {
    let mut coeffs = [Fp64::ZERO; RING_DIM];
    let mut state = seed;
    for c in &mut coeffs {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *c = Fp64::from_u64(state);
    }
    Rq::from_coeffs(coeffs)
}

fn synth_rq_bounded(seed: u64, max_abs: i64) -> Rq {
    let mut coeffs = [Fp64::ZERO; RING_DIM];
    let mut state = seed;
    let span = (2 * max_abs + 1) as u64;
    for c in &mut coeffs {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let v = (state % span) as i64 - max_abs;
        *c = Fp64::from_i64(v);
    }
    Rq::from_coeffs(coeffs)
}

fn main() {
    let out_dir = PathBuf::from("/home/ubuntu/teamwork_projects/fluxe_pq_workspace/golden_fixtures");
    fs::create_dir_all(&out_dir).unwrap();

    // 1. ring_arithmetic_v1.json
    let a = Fp64::from_u64(0x1234_5678_9ABC_DEF0);
    let b = Fp64::from_u64(MODULUS - 7);
    let z = Fp64Ext2::new(a, b);
    let w = Fp64Ext2::new(Fp64::from_u64(987654321098765), Fp64::from_u64(424242424242));

    let rq_a = synth_rq_u64(0xA1A2_A3A4_A5A6_A7A8);
    let rq_b_short = synth_rq_bounded(0xB1B2_B3B4_B5B6_B7B8, 1 << 20);
    let rq_b_i31 = synth_rq_bounded(0xC1C2_C3C4_C5C6_C7C8, (1 << 31) - 1);
    let rq_b_full = synth_rq_u64(0xD1D2_D3D4_D5D6_D7D8);

    let ring_json = json!({
        "version": 1,
        "modulus_p_dec": MODULUS.to_string(),
        "modulus_p_hex": format!("0x{MODULUS:016x}"),
        "ext2_irreducible": "V^2 - 2",
        "ring_polynomial": "X^64 + 1",
        "i_root_dec": I_ROOT.to_string(),
        "ring_factors": [
            format!("X^32 - {I_ROOT}"),
            format!("X^32 + {I_ROOT}")
        ],
        "ntt_primes": pq_ring::ntt::NTT_PRIMES,
        "prng_seed_50k": "0x525135304b5f5051",
        "fp64": {
            "a": a.to_u64(),
            "b": b.to_u64(),
            "add": a.add(b).to_u64(),
            "sub": a.sub(b).to_u64(),
            "mul": a.mul(b).to_u64(),
            "a_inv": a.inv().unwrap().to_u64()
        },
        "fp64_ext2": {
            "z": [z.c0.to_u64(), z.c1.to_u64()],
            "w": [w.c0.to_u64(), w.c1.to_u64()],
            "add": [(z + w).c0.to_u64(), (z + w).c1.to_u64()],
            "sub": [(z - w).c0.to_u64(), (z - w).c1.to_u64()],
            "mul": [(z * w).c0.to_u64(), (z * w).c1.to_u64()],
            "sq": [z.sq().c0.to_u64(), z.sq().c1.to_u64()],
            "z_inv": [z.inv().unwrap().c0.to_u64(), z.inv().unwrap().c1.to_u64()],
            "frobenius": [z.frobenius().c0.to_u64(), z.frobenius().c1.to_u64()]
        },
        "rq_single_pass": {
            "a": rq_a.coeffs.iter().map(|x| x.to_u64()).collect::<Vec<_>>(),
            "b": rq_b_short.coeffs.iter().map(|x| x.to_u64()).collect::<Vec<_>>(),
            "product": rq_a.mul_single_pass(&rq_b_short).coeffs.iter().map(|x| x.to_u64()).collect::<Vec<_>>()
        },
        "rq_limb_split_2ntt": {
            "a": rq_a.coeffs.iter().map(|x| x.to_u64()).collect::<Vec<_>>(),
            "b": rq_b_i31.coeffs.iter().map(|x| x.to_u64()).collect::<Vec<_>>(),
            "product": rq_a.mul_limb_split(&rq_b_i31).coeffs.iter().map(|x| x.to_u64()).collect::<Vec<_>>()
        },
        "rq_limb_split_karatsuba": {
            "a": rq_a.coeffs.iter().map(|x| x.to_u64()).collect::<Vec<_>>(),
            "b": rq_b_full.coeffs.iter().map(|x| x.to_u64()).collect::<Vec<_>>(),
            "product": Rq::mul_karatsuba_32bit(&rq_a, &rq_b_full).coeffs.iter().map(|x| x.to_u64()).collect::<Vec<_>>()
        }
    });
    fs::write(
        out_dir.join("ring_arithmetic_v1.json"),
        serde_json::to_string_pretty(&ring_json).unwrap(),
    )
    .unwrap();

    // 2. fs_transcript_v1.json
    let make_h_lat = |seed: u64| -> [u8; H_LAT_BYTES] {
        let mut out = [0u8; H_LAT_BYTES];
        for i in 0..H_LAT_COEFFS {
            let v = Fp64::from_u64(seed.wrapping_mul(i as u64 + 1).wrapping_add(0x9E37_79B9_7F4A_7C15));
            out[i * 8..(i + 1) * 8].copy_from_slice(&v.to_u64().to_le_bytes());
        }
        out
    };
    let pub1 = PublicInputs {
        merkle_root: [0x11; 32],
        nullifier_0: [0x22; 32],
        nullifier_1: [0x33; 32],
        out_commitment_0: [0x44; 32],
        out_commitment_1: [0x55; 32],
        fee: 1000,
    };
    let h_lat_0 = make_h_lat(0x1001);
    let h_lat_1 = make_h_lat(0x2002);
    let (h_fs_0, c_0) = derive_fs_challenge(&DUMMY_NOOP_PUB, &h_lat_0);
    let (h_fs_1, c_1) = derive_fs_challenge(&pub1, &h_lat_1);

    let fs_json = json!({
        "version": PROTOCOL_VERSION,
        "h_lat_bytes": H_LAT_BYTES,
        "h_lat_coeffs": H_LAT_COEFFS,
        "challenge_hamming_weight": CHALLENGE_HAMMING_WEIGHT,
        "domains": {
            "afs": String::from_utf8_lossy(DOMAIN_AFS),
            "fs": String::from_utf8_lossy(DOMAIN_FS),
            "chal": String::from_utf8_lossy(DOMAIN_CHAL),
            "zdigest": String::from_utf8_lossy(DOMAIN_ZDIGEST),
            "link": String::from_utf8_lossy(DOMAIN_LINK)
        },
        "dummy_noop_pub": {
            "merkle_root_hex": to_hex(&DUMMY_NOOP_PUB.merkle_root),
            "nullifier_0_hex": to_hex(&DUMMY_NOOP_PUB.nullifier_0),
            "nullifier_1_hex": to_hex(&DUMMY_NOOP_PUB.nullifier_1),
            "out_commitment_0_hex": to_hex(&DUMMY_NOOP_PUB.out_commitment_0),
            "out_commitment_1_hex": to_hex(&DUMMY_NOOP_PUB.out_commitment_1),
            "fee": DUMMY_NOOP_PUB.fee,
            "canonical_bytes_hex": to_hex(&DUMMY_NOOP_PUB.to_bytes())
        },
        "vectors": [
            {
                "label": "dummy_noop",
                "pub_bytes_hex": to_hex(&DUMMY_NOOP_PUB.to_bytes()),
                "h_lat_hex": to_hex(&h_lat_0),
                "h_fs_hex": to_hex(&h_fs_0),
                "c_trits": c_0.to_vec(),
                "c_packed_hex": to_hex(&pack_ternary_trits(&c_0).unwrap())
            },
            {
                "label": "synthetic_spend",
                "pub_bytes_hex": to_hex(&pub1.to_bytes()),
                "h_lat_hex": to_hex(&h_lat_1),
                "h_fs_hex": to_hex(&h_fs_1),
                "c_trits": c_1.to_vec(),
                "c_packed_hex": to_hex(&pack_ternary_trits(&c_1).unwrap())
            }
        ]
    });
    fs::write(
        out_dir.join("fs_transcript_v1.json"),
        serde_json::to_string_pretty(&fs_json).unwrap(),
    )
    .unwrap();

    // 3. coupling_layout_v1.json
    let mut slots = Vec::with_capacity(8);
    for s in 0..8usize {
        let is_dummy = s >= 6;
        let pub_in = if is_dummy { DUMMY_NOOP_PUB } else {
            PublicInputs {
                merkle_root: [s as u8 + 1; 32],
                nullifier_0: [s as u8 + 0x10; 32],
                nullifier_1: [s as u8 + 0x20; 32],
                out_commitment_0: [s as u8 + 0x30; 32],
                out_commitment_1: [s as u8 + 0x40; 32],
                fee: (s as u64 + 1) * 500,
            }
        };
        let hl = make_h_lat(0x3000 + s as u64);
        let (_, ct) = derive_fs_challenge(&pub_in, &hl);
        let zd = [s as u8 + 0xA0; Z_DIGEST_BYTES];
        let slot = SlotInput {
            slot_valid: true,
            is_dummy_noop: is_dummy,
            version: PROTOCOL_VERSION,
            pub_inputs: pub_in,
            h_lat: hl,
            c_trits: ct,
            z_digest: zd,
        };
        slots.push(slot.pack_words().unwrap());
    }
    let dense_w: Vec<u64> = slots.iter().flat_map(|w| w.iter().copied()).collect();
    let link_seed = b"FLUXE-PQ-M0-SYNTHETIC-LINK-V1";
    let (z1_full, z2_full) = derive_link_points(link_seed);
    let y1 = eval_multilinear_w(&dense_w, &z1_full[0..10]);
    let y2 = eval_multilinear_w(&dense_w, &z2_full[0..10]);
    let y1_fac = eval_multilinear_w_factored(&slots, &z1_full[0..7].try_into().unwrap(), &z1_full[7..10]);
    let y2_fac = eval_multilinear_w_factored(&slots, &z2_full[0..7].try_into().unwrap(), &z2_full[7..10]);
    assert_eq!(y1, y1_fac);
    assert_eq!(y2, y2_fac);

    let coupling_json = json!({
        "version": PROTOCOL_VERSION,
        "batch_size": BATCH_SIZE,
        "words_per_slot": WORDS_PER_SLOT,
        "total_w_words": TOTAL_W_WORDS,
        "limb_bits": W_LIMB_BITS,
        "k_active": SLOT_K_ACTIVE,
        "word_offsets": {
            "header": [SLOT_WORD_HEADER, SLOT_WORD_HEADER + 1],
            "pub_inputs": [SLOT_WORD_PUB_START, SLOT_WORD_PUB_START + SLOT_WORD_PUB_LEN],
            "h_lat": [SLOT_WORD_HLAT_START, SLOT_WORD_HLAT_START + SLOT_WORD_HLAT_LEN],
            "c_trits": [SLOT_WORD_CHAL_START, SLOT_WORD_CHAL_START + SLOT_WORD_CHAL_LEN],
            "z_digest": [SLOT_WORD_ZDIGEST_START, SLOT_WORD_ZDIGEST_START + SLOT_WORD_ZDIGEST_LEN],
            "zero_pad": [SLOT_K_ACTIVE, WORDS_PER_SLOT]
        },
        "transcript_seed_hex": to_hex(link_seed),
        "zeta_1_full_23": z1_full.iter().map(|e| [e.c0.to_u64(), e.c1.to_u64()]).collect::<Vec<_>>(),
        "zeta_2_full_23": z2_full.iter().map(|e| [e.c0.to_u64(), e.c1.to_u64()]).collect::<Vec<_>>(),
        "synthetic_num_slots": 8,
        "synthetic_slots_words": slots.iter().map(|s| s.to_vec()).collect::<Vec<_>>(),
        "synthetic_y1": [y1.c0.to_u64(), y1.c1.to_u64()],
        "synthetic_y2": [y2.c0.to_u64(), y2.c1.to_u64()]
    });
    fs::write(
        out_dir.join("coupling_layout_v1.json"),
        serde_json::to_string_pretty(&coupling_json).unwrap(),
    )
    .unwrap();
    println!("Generated M0 golden fixtures in {}", out_dir.display());
}
