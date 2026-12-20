//! Independent Milestone 0 black-box acceptance tests for `pq-ring`.
//!
//! Verifies:
//! 1. Exact 2-factor irreducibility of X^64 + 1 = (X^32 - i)(X^32 + i) over F_p (p = 2^64 - 59)
//!    via direct Rabin irreducibility testing in F_p[X].
//! 2. Irreducibility of V^2 - 2 (and reducibility of V^2 + 1) over F_p, plus Fp64Ext2 field laws.
//! 3. Bit-exact equality between `pq-ring`'s 3-prime NTT multiplier (single-pass ||b||_inf <= 2^20
//!    and limb-split ||b||_inf > 2^20) and an independent schoolbook u128 negacyclic multiplier
//!    across 50,000 random pairs.
//! 4. Golden fixture verification against `golden_fixtures/ring_arithmetic_v1.json`.

use pq_ring::{Fp64, Fp64Ext2, I_ROOT, MODULUS, Rq, RING_DIM, SINGLE_PASS_LINF_THRESHOLD};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

const P_U128: u128 = MODULUS as u128;

#[inline]
fn ref_add_mod_p(a: u64, b: u64) -> u64 {
    let s = (a as u128) + (b as u128);
    if s >= P_U128 {
        (s - P_U128) as u64
    } else {
        s as u64
    }
}

#[inline]
fn ref_sub_mod_p(a: u64, b: u64) -> u64 {
    if a >= b {
        a - b
    } else {
        ((a as u128) + P_U128 - (b as u128)) as u64
    }
}

#[inline]
fn ref_mul_mod_p(a: u64, b: u64) -> u64 {
    (((a as u128) * (b as u128)) % P_U128) as u64
}

fn ref_pow_mod_p(mut base: u64, mut exp: u64) -> u64 {
    let mut acc = 1u64;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = ref_mul_mod_p(acc, base);
        }
        base = ref_mul_mod_p(base, base);
        exp >>= 1;
    }
    acc
}

/// Independent schoolbook negacyclic multiplication in Z_p[X]/(X^64 + 1) using u128 arithmetic.
fn independent_schoolbook_negacyclic_u128(a: &[u64; 64], b: &[u64; 64]) -> [u64; 64] {
    let mut out = [0u64; 64];
    for k in 0..64 {
        let mut pos_sum = 0u128;
        let mut neg_sum = 0u128;
        for i in 0..=k {
            pos_sum += ((a[i] as u128) * (b[k - i] as u128)) % P_U128;
        }
        for i in (k + 1)..64 {
            neg_sum += ((a[i] as u128) * (b[64 + k - i] as u128)) % P_U128;
        }
        let pos = (pos_sum % P_U128) as u64;
        let neg = (neg_sum % P_U128) as u64;
        out[k] = ref_sub_mod_p(pos, neg);
    }
    out
}

/// Variable-length polynomial over F_p (index = degree, trimmed of leading zeros).
type Poly = Vec<u64>;

fn poly_trim(p: &mut Poly) {
    while p.last() == Some(&0) {
        p.pop();
    }
}

fn poly_sub(a: &[u64], b: &[u64]) -> Poly {
    let n = a.len().max(b.len());
    let mut out = vec![0u64; n];
    for i in 0..n {
        let av = *a.get(i).unwrap_or(&0);
        let bv = *b.get(i).unwrap_or(&0);
        out[i] = ref_sub_mod_p(av, bv);
    }
    poly_trim(&mut out);
    out
}

fn poly_rem(a: &[u64], m: &[u64]) -> Poly {
    let mut r = a.to_vec();
    poly_trim(&mut r);
    let deg_m = m.len() - 1;
    let lc_m = m[deg_m];
    let lc_inv = ref_pow_mod_p(lc_m, MODULUS - 2);
    while r.len() >= m.len() && !r.is_empty() {
        let shift = r.len() - m.len();
        let coeff = ref_mul_mod_p(*r.last().unwrap(), lc_inv);
        for (i, &mv) in m.iter().enumerate() {
            let sub = ref_mul_mod_p(coeff, mv);
            r[shift + i] = ref_sub_mod_p(r[shift + i], sub);
        }
        poly_trim(&mut r);
    }
    r
}

fn poly_mul_mod(a: &[u64], b: &[u64], m: &[u64]) -> Poly {
    if a.is_empty() || b.is_empty() {
        return vec![];
    }
    let mut prod = vec![0u64; a.len() + b.len() - 1];
    for (i, &av) in a.iter().enumerate() {
        if av == 0 {
            continue;
        }
        for (j, &bv) in b.iter().enumerate() {
            prod[i + j] = ref_add_mod_p(prod[i + j], ref_mul_mod_p(av, bv));
        }
    }
    poly_rem(&prod, m)
}

fn poly_pow_mod(base: &[u64], mut exp: u64, m: &[u64]) -> Poly {
    let mut acc = vec![1u64];
    let mut b = poly_rem(base, m);
    while exp > 0 {
        if exp & 1 == 1 {
            acc = poly_mul_mod(&acc, &b, m);
        }
        b = poly_mul_mod(&b, &b, m);
        exp >>= 1;
    }
    acc
}

fn poly_frob_p_pow(poly: &[u64], k: usize, m: &[u64]) -> Poly {
    let mut cur = poly_rem(poly, m);
    for _ in 0..k {
        cur = poly_pow_mod(&cur, MODULUS, m);
    }
    cur
}

fn poly_gcd(mut a: Poly, mut b: Poly) -> Poly {
    poly_trim(&mut a);
    poly_trim(&mut b);
    while !b.is_empty() {
        let r = poly_rem(&a, &b);
        a = b;
        b = r;
    }
    if let Some(&lc) = a.last() {
        let inv = ref_pow_mod_p(lc, MODULUS - 2);
        for c in &mut a {
            *c = ref_mul_mod_p(*c, inv);
        }
    }
    a
}

#[test]
fn m0_x64_plus_1_exact_two_degree32_irreducibles_via_rabin() {
    assert_eq!(MODULUS as u128, (1u128 << 64) - 59);
    assert_eq!(MODULUS % 8, 5);
    assert_eq!(((MODULUS - 1) / 4) % 2, 1);

    let neg_one = MODULUS - 1;
    assert_eq!(ref_mul_mod_p(I_ROOT, I_ROOT), neg_one);
    assert_eq!(ref_pow_mod_p(I_ROOT, (MODULUS - 1) / 2), neg_one);

    // Check product (X^32 - i)(X^32 + i) == X^64 + 1 mod p
    // Constant terms: (-i)*(+i) = -i^2 = +1 mod p; X^32 terms cancel.
    assert_eq!(ref_mul_mod_p(ref_sub_mod_p(0, I_ROOT), I_ROOT), 1);

    // Rabin irreducibility test over F_p for f1(X) = X^32 - i and f2(X) = X^32 + i.
    // Degree 32 = 2^5 has only one prime divisor q = 2, so f(X) is irreducible iff:
    //   1) gcd(X^(p^16) - X mod f(X), f(X)) == 1
    //   2) X^(p^32) - X === 0 mod f(X)
    let x_poly = vec![0u64, 1u64];
    for &(label, c0) in &[("X^32 - i", ref_sub_mod_p(0, I_ROOT)), ("X^32 + i", I_ROOT)] {
        let mut f = vec![0u64; 33];
        f[0] = c0;
        f[32] = 1;

        let x_p16 = poly_frob_p_pow(&x_poly, 16, &f);
        let diff_16 = poly_sub(&x_p16, &x_poly);
        assert!(
            !diff_16.is_empty(),
            "{label} must not divide X^(p^16) - X"
        );
        let g = poly_gcd(diff_16, f.clone());
        assert_eq!(g, vec![1u64], "{label} is reducible (gcd != 1 at p^16)!");

        let x_p32 = poly_frob_p_pow(&x_p16, 16, &f);
        let diff_32 = poly_sub(&x_p32, &x_poly);
        assert!(
            diff_32.is_empty(),
            "{label} failed X^(p^32) == X mod f(X) check!"
        );
    }
}

#[test]
fn m0_ext2_v2_minus_2_irreducible_and_v2_plus_1_reducible() {
    let half_p_minus_1 = (MODULUS - 1) / 2;
    // 2^((p-1)/2) == -1 mod p => 2 is QNR => V^2 - 2 irreducible
    assert_eq!(ref_pow_mod_p(2, half_p_minus_1), MODULUS - 1);
    assert_eq!(Fp64::TWO.pow(half_p_minus_1), Fp64::ZERO - Fp64::ONE);

    // (-1)^((p-1)/2) == +1 mod p => -1 is QR => V^2 + 1 = (V - i)(V + i) reducible
    assert_eq!(ref_pow_mod_p(MODULUS - 1, half_p_minus_1), 1);
    assert_eq!((Fp64::ZERO - Fp64::ONE).pow(half_p_minus_1), Fp64::ONE);

    // Verify Fp64Ext2 arithmetic against independent V^2 = 2 formulas
    assert_eq!(Fp64Ext2::V * Fp64Ext2::V, Fp64Ext2::from_base(Fp64::TWO));
    let mut rng = ChaCha20Rng::seed_from_u64(0x4D30_4558_5432_5632);
    for _ in 0..1000 {
        let a0 = rng.r#gen::<u64>() % MODULUS;
        let a1 = rng.r#gen::<u64>() % MODULUS;
        let b0 = rng.r#gen::<u64>() % MODULUS;
        let b1 = rng.r#gen::<u64>() % MODULUS;
        let a = Fp64Ext2::new(Fp64::from_u64(a0), Fp64::from_u64(a1));
        let b = Fp64Ext2::new(Fp64::from_u64(b0), Fp64::from_u64(b1));

        let c = a * b;
        let exp_c0 = ref_add_mod_p(ref_mul_mod_p(a0, b0), ref_mul_mod_p(2, ref_mul_mod_p(a1, b1)));
        let exp_c1 = ref_add_mod_p(ref_mul_mod_p(a0, b1), ref_mul_mod_p(a1, b0));
        assert_eq!(c.c0.to_u64(), exp_c0);
        assert_eq!(c.c1.to_u64(), exp_c1);

        if a != Fp64Ext2::ZERO {
            assert_eq!(a * a.inv().unwrap(), Fp64Ext2::ONE);
        }
    }
}

#[test]
fn m0_rq_50000_pairs_bit_exact_against_independent_schoolbook_u128() {
    assert_eq!(RING_DIM, 64);
    assert_eq!(SINGLE_PASS_LINF_THRESHOLD, 1 << 20);

    let mut rng = ChaCha20Rng::seed_from_u64(0x5251_3530_4B5F_5051);

    // 25,000 single-pass pairs (||b||_inf <= 2^20, full 64-bit a)
    for idx in 0..25_000 {
        let mut a_raw = [0u64; 64];
        let mut b_raw = [0u64; 64];
        let mut a_fp = [Fp64::ZERO; 64];
        let mut b_fp = [Fp64::ZERO; 64];
        for j in 0..64 {
            let av = rng.r#gen::<u64>() % MODULUS;
            let mag: i64 = rng.gen_range(-(1i64 << 20)..=(1i64 << 20));
            let bv = Fp64::from_i64(mag).to_u64();
            a_raw[j] = av;
            b_raw[j] = bv;
            a_fp[j] = Fp64::from_canonical_u64(av);
            b_fp[j] = Fp64::from_canonical_u64(bv);
        }
        let expected = independent_schoolbook_negacyclic_u128(&a_raw, &b_raw);
        let a = Rq::from_coeffs(a_fp);
        let b = Rq::from_coeffs(b_fp);

        let got_auto = a.mul(&b);
        let got_single = a.mul_single_pass(&b);
        let got_split = a.mul_limb_split(&b);
        for j in 0..64 {
            assert_eq!(got_auto.coeffs[j].to_u64(), expected[j], "auto single pair {idx} coeff {j}");
            assert_eq!(got_single.coeffs[j].to_u64(), expected[j], "single pair {idx} coeff {j}");
            assert_eq!(got_split.coeffs[j].to_u64(), expected[j], "split(short) pair {idx} coeff {j}");
        }
    }

    // 25,000 limb-split pairs (12,500 2-NTT |b|<2^31 + 12,500 full 64-bit Karatsuba)
    for idx in 0..25_000 {
        let mut a_raw = [0u64; 64];
        let mut b_raw = [0u64; 64];
        let mut a_fp = [Fp64::ZERO; 64];
        let mut b_fp = [Fp64::ZERO; 64];
        for j in 0..64 {
            let av = rng.r#gen::<u64>() % MODULUS;
            let bv = if idx < 12_500 {
                let mag: i64 = rng.gen_range(-((1i64 << 31) - 1)..=(1i64 << 31) - 1);
                Fp64::from_i64(mag).to_u64()
            } else {
                rng.r#gen::<u64>() % MODULUS
            };
            a_raw[j] = av;
            b_raw[j] = bv;
            a_fp[j] = Fp64::from_canonical_u64(av);
            b_fp[j] = Fp64::from_canonical_u64(bv);
        }
        // Guarantee at least one coefficient exceeds 2^20 in the limb-split batch
        let forced = if idx < 12_500 { (1u64 << 20) + 1 } else { MODULUS - (1u64 << 21) };
        b_raw[0] = forced;
        b_fp[0] = Fp64::from_canonical_u64(forced);

        let expected = independent_schoolbook_negacyclic_u128(&a_raw, &b_raw);
        let a = Rq::from_coeffs(a_fp);
        let b = Rq::from_coeffs(b_fp);

        let got_auto = a.mul(&b);
        let got_split = a.mul_limb_split(&b);
        let got_kara = Rq::mul_karatsuba_32bit(&a, &b);
        for j in 0..64 {
            assert_eq!(got_auto.coeffs[j].to_u64(), expected[j], "auto wide pair {idx} coeff {j}");
            assert_eq!(got_split.coeffs[j].to_u64(), expected[j], "split wide pair {idx} coeff {j}");
            assert_eq!(got_kara.coeffs[j].to_u64(), expected[j], "kara wide pair {idx} coeff {j}");
        }
    }
}

#[test]
fn m0_golden_ring_arithmetic_fixture_exact_match() {
    let fixture_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../golden_fixtures/ring_arithmetic_v1.json");
    let raw = std::fs::read_to_string(&fixture_path)
        .unwrap_or_else(|e| panic!("failed reading {}: {e}", fixture_path.display()));
    let v: serde_json::Value = serde_json::from_str(&raw).unwrap();

    assert_eq!(v["version"].as_u64().unwrap(), 1);
    assert_eq!(v["modulus_p_dec"].as_str().unwrap(), MODULUS.to_string());
    assert_eq!(v["modulus_p_hex"].as_str().unwrap(), "0xffffffffffffffc5");
    assert_eq!(v["i_root_dec"].as_str().unwrap(), I_ROOT.to_string());
    assert_eq!(v["ext2_irreducible"].as_str().unwrap(), "V^2 - 2");
    assert_eq!(v["ring_polynomial"].as_str().unwrap(), "X^64 + 1");
    assert_eq!(v["prng_seed_50k"].as_str().unwrap(), "0x525135304b5f5051");

    // Fp64 vectors
    let a = Fp64::from_u64(v["fp64"]["a"].as_u64().unwrap());
    let b = Fp64::from_u64(v["fp64"]["b"].as_u64().unwrap());
    assert_eq!((a + b).to_u64(), v["fp64"]["add"].as_u64().unwrap());
    assert_eq!((a - b).to_u64(), v["fp64"]["sub"].as_u64().unwrap());
    assert_eq!((a * b).to_u64(), v["fp64"]["mul"].as_u64().unwrap());
    assert_eq!(a.inv().unwrap().to_u64(), v["fp64"]["a_inv"].as_u64().unwrap());

    // Fp64Ext2 vectors
    let parse_ext2 = |arr: &serde_json::Value| {
        Fp64Ext2::new(
            Fp64::from_u64(arr[0].as_u64().unwrap()),
            Fp64::from_u64(arr[1].as_u64().unwrap()),
        )
    };
    let z = parse_ext2(&v["fp64_ext2"]["z"]);
    let w = parse_ext2(&v["fp64_ext2"]["w"]);
    assert_eq!(z + w, parse_ext2(&v["fp64_ext2"]["add"]));
    assert_eq!(z - w, parse_ext2(&v["fp64_ext2"]["sub"]));
    assert_eq!(z * w, parse_ext2(&v["fp64_ext2"]["mul"]));
    assert_eq!(z.sq(), parse_ext2(&v["fp64_ext2"]["sq"]));
    assert_eq!(z.frobenius(), parse_ext2(&v["fp64_ext2"]["frobenius"]));
    assert_eq!(z.inv().unwrap(), parse_ext2(&v["fp64_ext2"]["z_inv"]));

    // Rq single-pass, 2-NTT limb-split, and Karatsuba 3-NTT vectors
    let parse_rq = |arr: &serde_json::Value| -> ([u64; 64], Rq) {
        let slice = arr.as_array().unwrap();
        assert_eq!(slice.len(), 64);
        let mut raw_u64 = [0u64; 64];
        let mut coeffs = [Fp64::ZERO; 64];
        for (i, item) in slice.iter().enumerate() {
            let val = item.as_u64().unwrap();
            assert!(val < MODULUS);
            raw_u64[i] = val;
            coeffs[i] = Fp64::from_canonical_u64(val);
        }
        (raw_u64, Rq::from_coeffs(coeffs))
    };

    for key in ["rq_single_pass", "rq_limb_split_2ntt", "rq_limb_split_karatsuba"] {
        let (a_raw, a_rq) = parse_rq(&v[key]["a"]);
        let (b_raw, b_rq) = parse_rq(&v[key]["b"]);
        let (exp_raw, exp_rq) = parse_rq(&v[key]["product"]);
        assert_eq!(independent_schoolbook_negacyclic_u128(&a_raw, &b_raw), exp_raw, "schoolbook vs fixture {key}");
        assert_eq!(a_rq.mul(&b_rq), exp_rq, "auto mul vs fixture {key}");
        if key == "rq_single_pass" {
            assert_eq!(a_rq.mul_single_pass(&b_rq), exp_rq);
        } else if key == "rq_limb_split_2ntt" {
            assert_eq!(a_rq.mul_limb_split(&b_rq), exp_rq);
        } else {
            assert_eq!(Rq::mul_karatsuba_32bit(&a_rq, &b_rq), exp_rq);
        }
    }
}
