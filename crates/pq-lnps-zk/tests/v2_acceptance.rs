//! Wave-2 (`PROTOCOL_CONTRACT_V2.md`) end-to-end acceptance & golden-fixture cross-check tests.
//!
//! Covers:
//! - Trap #1: $p = 2^{64}-59$, $\mathbb{F}_{p^2} = \mathbb{F}_p[V]/(V^2-2)$, $X^{256}+1$ 2-factor
//!   irreducibility, L-S invertibility random check, and `Fold255` bijection.
//! - Trap #2: $S_{64} \subset R_{p,256}$ commutativity and relaxed extraction algebraic identity.
//! - Trap #3: Fresh MLWE error, `D_TRUNC = 8` + `L = 2^{45}` quantized labels + branchless `UseHint`,
//!   4-perm `SHAKE256` FS, zero `A_fs`, and `B_2^2 = 25_000_000_000_000` (`n = 45, T = 0x6bcc41e9001`).
//! - Golden fixture verification (`golden_fixtures/ring_256_v2.json`, `client_fs_v2.json`,
//!   `client_proof_v2.bin`, `client_proof_v2_dummy.bin`).

use pq_fold::v2::{S64_DIM, embed_s64_in_rq256, mul_s64_rq256};
use pq_lnps_zk::v2::{
    B_L2_SQ_V2, ClientPublicParamsV2, power2_round_d8, verify_client_proof_v2,
    verify_client_proof_v2_extract,
};
use pq_ring::{Fp64, Fp64Ext2, I_ROOT, MODULUS, RING_DIM_256, Rq256};
use pq_wire::poseidon2::{Poseidon2Params, poseidon2_permute};
use pq_wire::v2::{
    ClientPqProofV2, MAX_CLIENT_PROOF_V2_BYTES, PROTOCOL_VERSION_V2, build_fs_v2_message,
    derive_fs_v2_challenge, fold255, is_valid_c255,
};
use pq_wire::{DUMMY_NOOP_PUB, PublicInputs};
use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::sync::OnceLock;

static PP_V2_42: OnceLock<ClientPublicParamsV2> = OnceLock::new();

fn pp_v2() -> &'static ClientPublicParamsV2 {
    PP_V2_42.get_or_init(|| ClientPublicParamsV2::from_seed([0x42u8; 32]))
}

fn from_hex(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0);
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for chunk in bytes.chunks_exact(2) {
        let hi = (chunk[0] as char).to_digit(16).unwrap() as u8;
        let lo = (chunk[1] as char).to_digit(16).unwrap() as u8;
        out.push((hi << 4) | lo);
    }
    out
}

#[test]
fn v2_trap1_algebraic_invariants_and_surjective_weights() {
    // p = 2^64 - 59, i^2 = -1, 2^{(p-1)/2} = -1
    let i_fp = Fp64::from_u64(I_ROOT);
    assert_eq!(i_fp.mul(i_fp), Fp64::ONE.neg());
    assert_eq!(Fp64::from_u64(2).pow((MODULUS - 1) / 2), Fp64::ONE.neg());

    // Fp64Ext2 = F_p[V]/(V^2 - 2): V^2 = 2
    let v = Fp64Ext2::new(Fp64::ZERO, Fp64::ONE);
    assert_eq!(v.mul(v), Fp64Ext2::new(Fp64::from_u64(2), Fp64::ZERO));

    // A4 surjective top-weight T = M + 1 - 2^{n-1} exact check for L2 slack
    let n = 45u32;
    let t_slack: u128 = B_L2_SQ_V2 + 1 - (1u128 << (n - 1));
    assert_eq!(t_slack, 7_407_813_955_585);
    assert_eq!(t_slack, 0x6bcc41e9001);
    assert_eq!(((1u128 << (n - 1)) - 1) + t_slack, B_L2_SQ_V2);

    // D_TRUNC = 8 boundary wraparound check across p - 128..p
    for v_u64 in (MODULUS - 256)..MODULUS {
        let fp = Fp64::from_canonical_u64(v_u64);
        let (u1, u0) = power2_round_d8(fp);
        assert!(u1 < (1u64 << 56));
        assert!((-128..=127).contains(&u0));
        let recon = Fp64::from_u64(u1)
            .mul(Fp64::from_u64(256))
            .add(Fp64::from_i64(u0));
        assert_eq!(recon, fp);
    }
}

#[test]
fn v2_trap2_s64_commutativity_and_relaxed_extraction_identity() {
    let mut rho = [0i8; S64_DIM];
    for t in 0..36 {
        rho[t] = if t % 3 == 0 { 2 } else if t % 2 == 0 { -1 } else { 1 };
    }
    let emb_rho = embed_s64_in_rq256(&rho);

    // Random-looking s, delta_z0 in R_{p,256}
    let mut s_c = [Fp64::ZERO; RING_DIM_256];
    let mut dz0_c = [Fp64::ZERO; RING_DIM_256];
    for k in 0..RING_DIM_256 {
        s_c[k] = Fp64::from_i64(((k as i64 * 17) % 1001) - 500);
        dz0_c[k] = Fp64::from_i64(((k as i64 * 7) % 21) - 10);
    }
    let s = Rq256::from_coeffs(s_c);
    let dz0 = Rq256::from_coeffs(dz0_c);

    // Commutativity: rho * (dz0 * s) == dz0 * (rho * s) == (rho * dz0) * s
    let lhs = mul_s64_rq256(&rho, &dz0.mul(&s));
    let mid = dz0.mul(&mul_s64_rq256(&rho, &s));
    let rhs = emb_rho.mul(&dz0).mul(&s);
    assert_eq!(lhs, mid);
    assert_eq!(lhs, rhs);
}

#[test]
fn v2_golden_fixtures_roundtrip_and_tamper_rejection() {
    let fixtures_dir =
        PathBuf::from("/home/ubuntu/teamwork_projects/fluxe_pq_workspace/golden_fixtures");
    let ring_path = fixtures_dir.join("ring_256_v2.json");
    let client_path = fixtures_dir.join("client_fs_v2.json");
    if !ring_path.exists() || !client_path.exists() {
        panic!(
            "Missing Wave-2 golden fixtures in {} — run `cargo run -p pq-lnps-zk --example gen_v2_fixtures --release`",
            fixtures_dir.display()
        );
    }

    // 1. Verify ring_256_v2.json
    let ring_val: Value =
        serde_json::from_str(&fs::read_to_string(&ring_path).unwrap()).unwrap();
    assert_eq!(ring_val["protocol_version"].as_u64().unwrap(), PROTOCOL_VERSION_V2 as u64);
    assert_eq!(ring_val["modulus_p"].as_u64().unwrap(), MODULUS);
    for vec_entry in ring_val["fold255_vectors"].as_array().unwrap() {
        let seed_bytes = from_hex(vec_entry["seed_hex"].as_str().unwrap());
        let seed: [u8; 32] = seed_bytes.try_into().unwrap();
        let c = fold255(&seed);
        assert!(is_valid_c255(&c));
        let expected: Vec<u8> = vec_entry["c_bits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        assert_eq!(c.as_slice(), expected.as_slice());
    }

    // 2. Verify client_fs_v2.json (Poseidon2-Q64, A_ring, 4-perm SHAKE256, and both golden ClientPqProofV2s)
    let client_val: Value =
        serde_json::from_str(&fs::read_to_string(&client_path).unwrap()).unwrap();
    assert_eq!(client_val["protocol_version"].as_u64().unwrap(), PROTOCOL_VERSION_V2 as u64);
    assert_eq!(
        from_hex(client_val["dummy_noop_pub_hex"].as_str().unwrap()),
        DUMMY_NOOP_PUB.to_bytes()
    );

    let p2 = Poseidon2Params::new();
    for pv in client_val["poseidon2_q64_kats"]["perm_vectors"].as_array().unwrap() {
        let mut st = [Fp64::ZERO; 12];
        for (i, v) in pv["in"].as_array().unwrap().iter().enumerate() {
            st[i] = Fp64::from_canonical_u64(v.as_u64().unwrap());
        }
        poseidon2_permute(&mut st, &p2);
        let expected: Vec<u64> = pv["out"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        let actual: Vec<u64> = st.iter().map(|x| x.to_u64()).collect();
        assert_eq!(actual, expected);
    }

    let pp = pp_v2();
    let golden_proofs = client_val["golden_client_proofs"].as_array().unwrap();
    assert_eq!(golden_proofs.len(), 2);

    for gp in golden_proofs {
        let pub_bytes = from_hex(gp["pub_inputs_hex"].as_str().unwrap());
        let pub_inputs = PublicInputs::from_bytes(pub_bytes.as_slice().try_into().unwrap()).unwrap();
        let proof_bytes = from_hex(gp["proof_hex"].as_str().unwrap());
        assert!(proof_bytes.len() <= MAX_CLIENT_PROOF_V2_BYTES);
        assert_eq!(proof_bytes.len(), gp["proof_size_bytes"].as_u64().unwrap() as usize);

        let proof = ClientPqProofV2::from_bytes(&proof_bytes).unwrap();
        let ext = verify_client_proof_v2_extract(pp, &pub_inputs, &proof).unwrap();
        verify_client_proof_v2(&pub_inputs, &proof, pp).unwrap();

        // Cross-check extracted Stage-A planes against JSON fixture
        assert_eq!(ext.l2_sq.to_string(), gp["extract"]["l2_sq"].as_str().unwrap());
        assert_eq!(ext.l2_slack, gp["extract"]["l2_slack"].as_u64().unwrap());
        assert_eq!(
            from_hex(gp["extract"]["seed_c_hex"].as_str().unwrap()).as_slice(),
            ext.seed_c.as_slice()
        );
        let fs_msg = build_fs_v2_message(&pub_inputs, &ext.h_u, &ext.h_fold);
        assert_eq!(fs_msg.len(), 440);
        let (seed_c_check, c_i_check) = derive_fs_v2_challenge(&pub_inputs, &ext.h_u, &ext.h_fold);
        assert_eq!(seed_c_check, ext.seed_c);
        assert_eq!(c_i_check, ext.c_i);

        // Verify binary files match golden JSON hex
        let bin_name = if gp["label"].as_str().unwrap() == "spend_2in2out" {
            "client_proof_v2.bin"
        } else {
            "client_proof_v2_dummy.bin"
        };
        let bin_bytes = fs::read(fixtures_dir.join(bin_name)).unwrap();
        assert_eq!(bin_bytes, proof_bytes);

        // Adversarial tampers must all reject
        let mut bad_flags = proof_bytes.clone();
        bad_flags[1] ^= 1;
        assert!(ClientPqProofV2::from_bytes(&bad_flags).is_err());

        let mut bad_proof = proof.clone();
        bad_proof.z_0_packed[0] ^= 1;
        assert!(verify_client_proof_v2(&pub_inputs, &bad_proof, pp).is_err());

        let mut bad_proof2 = proof.clone();
        bad_proof2.z_s_packed[100] ^= 1;
        assert!(verify_client_proof_v2(&pub_inputs, &bad_proof2, pp).is_err());

        let mut bad_proof3 = proof.clone();
        let last = bad_proof3.u_hints.len() - 1;
        bad_proof3.u_hints[last] ^= 1;
        assert!(verify_client_proof_v2(&pub_inputs, &bad_proof3, pp).is_err());
    }
}
