//! Independent Milestone 1 black-box acceptance tests for `pq-lnps-zk` (and full `fluxe-pq-client`).
//!
//! Verifies:
//! 1. Golden fixtures (`spend_circuit_v1.json`, `client_proof_v1.bin` / `DUMMY_NOOP_PROOF`) decode
//!    cleanly and pass `verify_client_proof` against `DUMMY_NOOP_PUB` and valid spend inputs,
//!    and records exact `ClientPqProof` byte lengths.
//! 2. Fresh 2-in-2-out spend proof generation + verification with independent witness.
//! 3. Adversarial tamper suite: mutated `pub_inputs`, tampered `h_lat`, tampered `z_digest`,
//!    tampered `z_i` / Golomb-Rice norm overflow (`||z_i||_inf = B_Z_INF + 1` and `||z_i||_2^2 > B_Z_L2_SQ`),
//!    tampered `fold_proof`, wrong `seed_32b`, and bad wire version all deterministically fail.
//! 4. Independent statistical ZK test (10,000 bimodal rejection-sampled marginals across two
//!    distinct secret witnesses `s_0 != s_1` -> Chi-squared & symmetric KL-divergence).

use pq_fold::{FoldProof, M_ACC_COEFFS};
use pq_lnps_zk::{
    B_Z_INF, B_Z_L2_SQ, ClientPublicParams, ClientVerifyError, DiscreteGaussianSampler, GAUSS_SIGMA,
    N_ZK_RQ, SamplerRng, encode_z_golomb_rice, prove_client_proof, sample_bimodal_rejection_ct,
    verify_client_proof,
};
use pq_ring::Fp64;
use pq_spend_circuit::{
    CCS_NUM_CONS, CCS_NUM_VARS, HASH_FP_ELEMS, MERKLE_DEPTH, MerklePath, NoteWitness, SpendWitness,
};
use pq_wire::{
    ClientPqProof, DUMMY_NOOP_PUB, H_LAT_BYTES, MAX_CLIENT_PROOF_BYTES, PublicInputs,
    compute_z_digest,
};
use std::path::Path;
use std::sync::OnceLock;

struct M1GoldenFixture {
    json: serde_json::Value,
    pp: ClientPublicParams,
    bin_bytes: Vec<u8>,
    bin_proof: ClientPqProof,
    spend_pub: PublicInputs,
    spend_proof_bytes: Vec<u8>,
    spend_proof: ClientPqProof,
}

fn shared_m1_golden() -> &'static M1GoldenFixture {
    static FIXTURE: OnceLock<M1GoldenFixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../golden_fixtures");
        let json_raw = std::fs::read_to_string(dir.join("spend_circuit_v1.json")).unwrap();
        let json: serde_json::Value = serde_json::from_str(&json_raw).unwrap();
        let pp_seed: [u8; 32] = from_hex(json["pp_seed_hex"].as_str().unwrap())
            .try_into()
            .unwrap();
        let pp = ClientPublicParams::from_seed(pp_seed);

        let bin_bytes = std::fs::read(dir.join("client_proof_v1.bin")).unwrap();
        let bin_proof = ClientPqProof::from_bytes(&bin_bytes).unwrap();

        let spend_pub_bytes: [u8; 168] =
            from_hex(json["spend_fixture"]["pub_inputs_hex"].as_str().unwrap())
                .try_into()
                .unwrap();
        let spend_pub = PublicInputs::from_bytes(&spend_pub_bytes).unwrap();
        let spend_proof_bytes = from_hex(json["spend_fixture"]["proof_hex"].as_str().unwrap());
        let spend_proof = ClientPqProof::from_bytes(&spend_proof_bytes).unwrap();

        M1GoldenFixture {
            json,
            pp,
            bin_bytes,
            bin_proof,
            spend_pub,
            spend_proof_bytes,
            spend_proof,
        }
    })
}

fn from_hex(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0);
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn build_test_spend(pp: &ClientPublicParams, tag: u8) -> (SpendWitness, PublicInputs) {
    let in0 = NoteWitness {
        value: 2_500_000,
        asset_id: 42,
        owner_pk: [tag ^ 0x1A; 32],
        rho: [tag ^ 0x2B; 32],
        r_cm: [tag ^ 0x3C; 32],
    };
    let in1 = NoteWitness {
        value: 1_250_000,
        asset_id: 42,
        owner_pk: [tag ^ 0x4D; 32],
        rho: [tag ^ 0x5E; 32],
        r_cm: [tag ^ 0x6F; 32],
    };
    let cm0 = pp.circuit.ajtai_note_commit(&in0);
    let cm1 = pp.circuit.ajtai_note_commit(&in1);

    let mut p0_sibs = [[Fp64::ZERO; HASH_FP_ELEMS]; MERKLE_DEPTH];
    let mut p1_sibs = [[Fp64::ZERO; HASH_FP_ELEMS]; MERKLE_DEPTH];
    let mut cur0 = cm0;
    let mut cur1 = cm1;
    let mut d0 = [0u8; MERKLE_DEPTH];
    let mut d1 = [0u8; MERKLE_DEPTH];
    for lvl in 0..(MERKLE_DEPTH - 1) {
        d0[lvl] = (lvl as u8) & 1;
        d1[lvl] = ((lvl + 1) as u8) & 1;
        p0_sibs[lvl] = [Fp64::from_u64((lvl as u64) + 101); HASH_FP_ELEMS];
        p1_sibs[lvl] = [Fp64::from_u64((lvl as u64) + 202); HASH_FP_ELEMS];
        cur0 = if d0[lvl] == 0 {
            pp.circuit.ajtai_merkle_compress(&cur0, &p0_sibs[lvl])
        } else {
            pp.circuit.ajtai_merkle_compress(&p0_sibs[lvl], &cur0)
        };
        cur1 = if d1[lvl] == 0 {
            pp.circuit.ajtai_merkle_compress(&cur1, &p1_sibs[lvl])
        } else {
            pp.circuit.ajtai_merkle_compress(&p1_sibs[lvl], &cur1)
        };
    }
    d0[MERKLE_DEPTH - 1] = 0;
    d1[MERKLE_DEPTH - 1] = 1;
    p0_sibs[MERKLE_DEPTH - 1] = cur1;
    p1_sibs[MERKLE_DEPTH - 1] = cur0;

    let wit = SpendWitness {
        in_notes: [in0, in1],
        out_notes: [
            NoteWitness {
                value: 3_000_000,
                asset_id: 42,
                owner_pk: [tag ^ 0x71; 32],
                rho: [tag ^ 0x82; 32],
                r_cm: [tag ^ 0x93; 32],
            },
            NoteWitness {
                value: 745_000,
                asset_id: 42,
                owner_pk: [tag ^ 0xA4; 32],
                rho: [tag ^ 0xB5; 32],
                r_cm: [tag ^ 0xC6; 32],
            },
        ],
        nk: [[tag ^ 0xD7; 32], [tag ^ 0xE8; 32]],
        merkle_paths: [
            MerklePath {
                siblings: p0_sibs.to_vec(),
                dir_bits: d0,
            },
            MerklePath {
                siblings: p1_sibs.to_vec(),
                dir_bits: d1,
            },
        ],
        fee: 5_000,
    };
    let (pub_inputs, _) = wit.compute_public_inputs(&pp.circuit).unwrap();
    (wit, pub_inputs)
}

#[test]
fn m1_golden_fixtures_decode_and_verify() {
    let fx = shared_m1_golden();
    let v = &fx.json;
    let pp = &fx.pp;

    assert_eq!(v["version"].as_u64().unwrap(), 1);
    assert_eq!(
        v["circuit_params"]["merkle_depth"].as_u64().unwrap() as usize,
        MERKLE_DEPTH
    );
    assert_eq!(
        v["circuit_params"]["hash_fp_elems"].as_u64().unwrap() as usize,
        HASH_FP_ELEMS
    );
    assert_eq!(
        v["circuit_params"]["ccs_num_vars"].as_u64().unwrap() as usize,
        CCS_NUM_VARS
    );
    assert_eq!(
        v["circuit_params"]["ccs_num_cons"].as_u64().unwrap() as usize,
        CCS_NUM_CONS
    );
    assert_eq!(
        v["circuit_params"]["max_client_proof_bytes"].as_u64().unwrap() as usize,
        MAX_CLIENT_PROOF_BYTES
    );

    // 1. DUMMY_NOOP_PROOF (`client_proof_v1.bin`)
    let dummy_len = v["dummy_noop_fixture"]["proof_bytes_len"].as_u64().unwrap() as usize;
    assert_eq!(fx.bin_bytes.len(), dummy_len);
    assert!(
        fx.bin_bytes.len() <= MAX_CLIENT_PROOF_BYTES,
        "dummy proof {} B > max {} B",
        fx.bin_bytes.len(),
        MAX_CLIENT_PROOF_BYTES
    );
    verify_client_proof(&DUMMY_NOOP_PUB, &fx.bin_proof, pp).unwrap();

    // 2. Spend fixture
    let spend_len = v["spend_fixture"]["proof_bytes_len"].as_u64().unwrap() as usize;
    assert_eq!(fx.spend_proof_bytes.len(), spend_len);
    assert!(fx.spend_proof_bytes.len() <= MAX_CLIENT_PROOF_BYTES);
    verify_client_proof(&fx.spend_pub, &fx.spend_proof, pp).unwrap();

    // 3. Fresh independent spend prove + verify
    let (wit, pub_inputs) = build_test_spend(pp, 0x3A);
    let t0 = std::time::Instant::now();
    let fresh_proof = prove_client_proof(pp, &pub_inputs, &wit, &[0x9Cu8; 32]).unwrap();
    let prove_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let fresh_bytes = fresh_proof.to_bytes().unwrap();
    assert!(fresh_bytes.len() <= MAX_CLIENT_PROOF_BYTES);
    verify_client_proof(&pub_inputs, &fresh_proof, pp).unwrap();

    println!(
        "M1 ClientPqProof sizes: golden_spend={} B, golden_dummy={} B, fresh_spend={} B (contract_max={} B, prove_time={prove_ms:.1} ms)",
        fx.spend_proof_bytes.len(),
        fx.bin_bytes.len(),
        fresh_bytes.len(),
        MAX_CLIENT_PROOF_BYTES
    );
}

#[test]
fn m1_adversarial_tamper_suite() {
    let fx = shared_m1_golden();
    let pp = &fx.pp;
    let spend_pub = fx.spend_pub;
    let spend_proof = &fx.spend_proof;
    verify_client_proof(&spend_pub, spend_proof, pp).unwrap();

    // 1. Mutated pub_inputs (fee, merkle_root, nullifier_0, out_commitment_1)
    let mut bad_fee = spend_pub;
    bad_fee.fee += 1;
    assert!(verify_client_proof(&bad_fee, spend_proof, pp).is_err());

    let mut bad_root = spend_pub;
    bad_root.merkle_root[0] ^= 0x80;
    assert!(verify_client_proof(&bad_root, spend_proof, pp).is_err());

    let mut bad_nf = spend_pub;
    bad_nf.nullifier_0[15] ^= 0x01;
    assert!(verify_client_proof(&bad_nf, spend_proof, pp).is_err());

    let mut bad_cm = spend_pub;
    bad_cm.out_commitment_1[31] ^= 0x01;
    assert!(verify_client_proof(&bad_cm, spend_proof, pp).is_err());

    // 2. Tampered h_lat (bit flip + non-canonical u64 >= MODULUS)
    let mut bad_hlat = spend_proof.clone();
    bad_hlat.h_lat[0] ^= 1;
    assert_eq!(
        verify_client_proof(&spend_pub, &bad_hlat, pp),
        Err(ClientVerifyError::InvalidStage1Hash)
    );
    let mut noncanon_hlat = spend_proof.clone();
    noncanon_hlat.h_lat[0..8].copy_from_slice(&pq_ring::MODULUS.to_le_bytes());
    assert!(verify_client_proof(&spend_pub, &noncanon_hlat, pp).is_err());

    // 3. Tampered z_digest
    let mut bad_zd = spend_proof.clone();
    bad_zd.z_digest[0] ^= 1;
    assert_eq!(
        verify_client_proof(&spend_pub, &bad_zd, pp),
        Err(ClientVerifyError::InvalidZDigest)
    );

    // 4. Tampered fold_proof inside body[0..FoldProof::EXPECTED_BYTES]
    let mut bad_fold = spend_proof.clone();
    bad_fold.body[FoldProof::EXPECTED_BYTES / 2] ^= 0x40;
    assert!(verify_client_proof(&spend_pub, &bad_fold, pp).is_err());

    // 5. Tampered z_i Golomb-Rice payload & explicit norm overflow (||z_i||_inf = B_Z_INF + 1, and L2 overflow)
    let fixed_prefix_len = FoldProof::EXPECTED_BYTES + N_ZK_RQ * 64 * 8 + 63 * 16;
    let mut bad_z_bit = spend_proof.clone();
    let tail_idx = bad_z_bit.body.len() - 4;
    bad_z_bit.body[tail_idx] ^= 0x01;
    assert!(verify_client_proof(&spend_pub, &bad_z_bit, pp).is_err());

    // 5a. Norm overflow: z_ints[0] = B_Z_INF + 1 with valid Golomb-Rice & matching z_digest
    let mut over_inf = vec![0i64; M_ACC_COEFFS];
    over_inf[0] = B_Z_INF + 1;
    let over_inf_enc = encode_z_golomb_rice(&over_inf);
    let over_inf_fp: Vec<Fp64> = over_inf.iter().map(|&x| Fp64::from_i64(x)).collect();
    let mut over_inf_proof = spend_proof.clone();
    over_inf_proof.body.truncate(fixed_prefix_len);
    over_inf_proof.body.extend_from_slice(&over_inf_enc);
    over_inf_proof.z_digest = compute_z_digest(&over_inf_fp);
    assert_eq!(
        verify_client_proof(&spend_pub, &over_inf_proof, pp),
        Err(ClientVerifyError::NormBoundExceeded)
    );

    // 5b. L2 norm overflow: 375 coords at 3 * GAUSS_SIGMA (<= B_Z_INF), rest 0 (stays <= MAX_CLIENT_PROOF_BYTES)
    // l2_sq = 375 * 9 * sigma^2 = 3375 * sigma^2 > 3364 * sigma^2 = B_Z_L2_SQ
    let mut over_l2 = vec![0i64; M_ACC_COEFFS];
    for slot in &mut over_l2[..375] {
        *slot = 3 * GAUSS_SIGMA;
    }
    let over_l2_enc = encode_z_golomb_rice(&over_l2);
    let over_l2_fp: Vec<Fp64> = over_l2.iter().map(|&x| Fp64::from_i64(x)).collect();
    let mut over_l2_proof = spend_proof.clone();
    over_l2_proof.body.truncate(fixed_prefix_len);
    over_l2_proof.body.extend_from_slice(&over_l2_enc);
    over_l2_proof.z_digest = compute_z_digest(&over_l2_fp);
    assert!(
        over_l2.iter().all(|&x| x.abs() <= B_Z_INF),
        "must stay below Linf bound to isolate L2 overflow"
    );
    let l2_sq: u128 = over_l2
        .iter()
        .map(|&x| (x as i128 * x as i128) as u128)
        .sum();
    assert!(l2_sq > B_Z_L2_SQ);
    assert_eq!(
        verify_client_proof(&spend_pub, &over_l2_proof, pp),
        Err(ClientVerifyError::NormBoundExceeded)
    );

    // 6. Wrong seed_32b
    let wrong_pp = ClientPublicParams::from_seed([0x99u8; 32]);
    assert!(verify_client_proof(&spend_pub, spend_proof, &wrong_pp).is_err());

    // 7. Unsupported version & oversized proof
    let mut bad_ver = spend_proof.clone();
    bad_ver.version = 2;
    assert!(verify_client_proof(&spend_pub, &bad_ver, pp).is_err());

    let mut oversized = spend_proof.clone();
    oversized
        .body
        .resize(MAX_CLIENT_PROOF_BYTES - H_LAT_BYTES, 0);
    assert!(verify_client_proof(&spend_pub, &oversized, pp).is_err());
}

#[test]
fn m1_independent_statistical_zk_10k_bimodal() {
    let sampler = DiscreteGaussianSampler::new();
    let dim = 64usize;
    let s0: Vec<i64> = (0..dim)
        .map(|i| if i % 3 == 0 { 175_000 } else { -125_000 })
        .collect();
    let s1: Vec<i64> = (0..dim)
        .map(|i| if i % 2 == 0 { -160_000 } else { 145_000 })
        .collect();
    assert_ne!(s0, s1);

    // t_bound >= max(||s0||_2, ||s1||_2)
    let t_bound = 200_000u128 * 8;
    let mut rng0 = SamplerRng::from_seed(b"M1-BLACKBOX-ZK-S0", &[0xA1u8; 32]);
    let mut rng1 = SamplerRng::from_seed(b"M1-BLACKBOX-ZK-S1", &[0xB2u8; 32]);

    const SAMPLES: usize = 10_000;
    const BINS: usize = 24;
    let coords = [0usize, 17, 63];
    let mut counts0 = [[0usize; BINS]; 3];
    let mut counts1 = [[0usize; BINS]; 3];

    let bin_of = |x: i64| -> usize {
        let lo = -3i64 * GAUSS_SIGMA;
        let hi = 3i64 * GAUSS_SIGMA;
        let clamped = x.clamp(lo, hi - 1);
        let num = (clamped - lo) as i128 * (BINS as i128);
        let den = (hi - lo) as i128;
        (num / den) as usize
    };

    for _ in 0..SAMPLES {
        let (z0, _) = sample_bimodal_rejection_ct(&sampler, &s0, t_bound, &mut rng0);
        let (z1, _) = sample_bimodal_rejection_ct(&sampler, &s1, t_bound, &mut rng1);
        for (c_idx, &coord) in coords.iter().enumerate() {
            counts0[c_idx][bin_of(z0[coord])] += 1;
            counts1[c_idx][bin_of(z1[coord])] += 1;
        }
    }

    for (c_idx, &coord) in coords.iter().enumerate() {
        let mut chi2 = 0.0f64;
        let mut kl_sym = 0.0f64;
        for b in 0..BINS {
            let c0 = counts0[c_idx][b] as f64;
            let c1 = counts1[c_idx][b] as f64;
            assert!(c0 > 10.0 && c1 > 10.0, "sparse bin {b} on coord {coord}: {c0}, {c1}");
            chi2 += (c0 - c1) * (c0 - c1) / (c0 + c1);
            let p0 = c0 / (SAMPLES as f64);
            let p1 = c1 / (SAMPLES as f64);
            kl_sym += 0.5 * (p0 * (p0 / p1).ln() + p1 * (p1 / p0).ln());
        }
        println!(
            "M1 independent ZK marginal[coord={coord}] (n={SAMPLES}, df={}): chi2={chi2:.4}, sym_KL={kl_sym:.6}",
            BINS - 1
        );
        // chi2 critical value at df=23, p=0.001 is 49.73
        assert!(chi2 < 52.0, "coord {coord} chi2={chi2:.4} too large");
        assert!(kl_sym < 0.004, "coord {coord} sym_KL={kl_sym:.6} too large");
    }
}
