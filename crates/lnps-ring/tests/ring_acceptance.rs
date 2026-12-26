//! Black-box acceptance tests for `lnps-ring` (`Fp64`, `Fp64Ext2`, and `Rq256`).


#[cfg(not(target_arch = "wasm32"))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

use lnps_ring::{
    Fp64, Fp64Ext2, I_ROOT, MODULUS, RING_DIM_256, Rq256, SINGLE_PASS_256_LINF_THRESHOLD,
};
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

fn independent_schoolbook_negacyclic_256(a: &[u64; 256], b: &[u64; 256]) -> [u64; 256] {
    let mut out = [0u64; 256];
    for k in 0..256 {
        let mut pos_sum = 0u128;
        let mut neg_sum = 0u128;
        for i in 0..=k {
            pos_sum += ((a[i] as u128) * (b[k - i] as u128)) % P_U128;
        }
        for i in (k + 1)..256 {
            neg_sum += ((a[i] as u128) * (b[256 + k - i] as u128)) % P_U128;
        }
        let pos = (pos_sum % P_U128) as u64;
        let neg = (neg_sum % P_U128) as u64;
        out[k] = ref_sub_mod_p(pos, neg);
    }
    out
}

#[test]
fn ext2_v2_minus_2_irreducible_and_v2_plus_1_reducible() {
    let half_p_minus_1 = (MODULUS - 1) / 2;
    assert_eq!(ref_pow_mod_p(2, half_p_minus_1), MODULUS - 1);
    assert_eq!(Fp64::TWO.pow(half_p_minus_1), Fp64::ZERO - Fp64::ONE);
    assert_eq!(ref_pow_mod_p(MODULUS - 1, half_p_minus_1), 1);
    assert_eq!((Fp64::ZERO - Fp64::ONE).pow(half_p_minus_1), Fp64::ONE);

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
        let exp_c0 = ref_add_mod_p(
            ref_mul_mod_p(a0, b0),
            ref_mul_mod_p(2, ref_mul_mod_p(a1, b1)),
        );
        let exp_c1 = ref_add_mod_p(ref_mul_mod_p(a0, b1), ref_mul_mod_p(a1, b0));
        assert_eq!(c.c0.to_u64(), exp_c0);
        assert_eq!(c.c1.to_u64(), exp_c1);

        if a != Fp64Ext2::ZERO {
            assert_eq!(a * a.inv().unwrap(), Fp64Ext2::ONE);
        }
    }
}

#[test]
fn x256_plus_1_exact_two_factor_structure() {
    assert_eq!(MODULUS as u128, (1u128 << 64) - 59);
    assert_eq!(MODULUS % 8, 5);
    assert_eq!(((MODULUS - 1) / 4) % 2, 1);

    let neg_one = MODULUS - 1;
    assert_eq!(ref_mul_mod_p(I_ROOT, I_ROOT), neg_one);
    assert_eq!(ref_pow_mod_p(I_ROOT, (MODULUS - 1) / 2), neg_one);
    assert_eq!(ref_mul_mod_p(ref_sub_mod_p(0, I_ROOT), I_ROOT), 1);

    let p_mod_512 = MODULUS % 512;
    let mut pow_p = 1u64;
    for r in 1..=128 {
        pow_p = (pow_p * p_mod_512) % 512;
        if r < 128 {
            assert_ne!(pow_p, 1);
        } else {
            assert_eq!(pow_p, 1);
        }
    }
}

#[test]
fn rq256_pairs_bit_exact_against_independent_schoolbook_u128() {
    assert_eq!(RING_DIM_256, 256);
    assert_eq!(SINGLE_PASS_256_LINF_THRESHOLD, 1 << 20);

    let mut rng = ChaCha20Rng::seed_from_u64(0x5251_3235_365F_4143);

    // 500 single-pass pairs (||b||_inf <= 2^20, full 64-bit a)
    for idx in 0..500 {
        let mut a_raw = [0u64; 256];
        let mut b_raw = [0u64; 256];
        let mut a_fp = [Fp64::ZERO; 256];
        let mut b_fp = [Fp64::ZERO; 256];
        for j in 0..256 {
            let av = rng.r#gen::<u64>() % MODULUS;
            let mag: i64 = rng.gen_range(-(1i64 << 20)..=(1i64 << 20));
            let bv = Fp64::from_i64(mag).to_u64();
            a_raw[j] = av;
            b_raw[j] = bv;
            a_fp[j] = Fp64::from_canonical_u64(av);
            b_fp[j] = Fp64::from_canonical_u64(bv);
        }
        let expected = independent_schoolbook_negacyclic_256(&a_raw, &b_raw);
        let a = Rq256::from_coeffs(a_fp);
        let b = Rq256::from_coeffs(b_fp);

        let got_auto = a.mul(&b);
        let got_single = a.mul_single_pass(&b);
        let got_split = a.mul_limb_split(&b);
        for j in 0..256 {
            assert_eq!(got_auto.coeffs[j].to_u64(), expected[j], "auto single pair {idx} coeff {j}");
            assert_eq!(got_single.coeffs[j].to_u64(), expected[j], "single pair {idx} coeff {j}");
            assert_eq!(got_split.coeffs[j].to_u64(), expected[j], "split(short) pair {idx} coeff {j}");
        }
    }

    // 500 limb-split pairs (250 2-NTT |b|<2^31 + 250 full 64-bit Karatsuba)
    for idx in 0..500 {
        let mut a_raw = [0u64; 256];
        let mut b_raw = [0u64; 256];
        let mut a_fp = [Fp64::ZERO; 256];
        let mut b_fp = [Fp64::ZERO; 256];
        for j in 0..256 {
            let av = rng.r#gen::<u64>() % MODULUS;
            let bv = if idx < 250 {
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
        let forced = if idx < 250 {
            (1u64 << 20) + 1
        } else {
            MODULUS - (1u64 << 21)
        };
        b_raw[0] = forced;
        b_fp[0] = Fp64::from_canonical_u64(forced);

        let expected = independent_schoolbook_negacyclic_256(&a_raw, &b_raw);
        let a = Rq256::from_coeffs(a_fp);
        let b = Rq256::from_coeffs(b_fp);

        let got_auto = a.mul(&b);
        let got_split = a.mul_limb_split(&b);
        let got_kara = Rq256::mul_karatsuba_32bit(&a, &b);
        for j in 0..256 {
            assert_eq!(got_auto.coeffs[j].to_u64(), expected[j], "auto wide pair {idx} coeff {j}");
            assert_eq!(got_split.coeffs[j].to_u64(), expected[j], "split wide pair {idx} coeff {j}");
            assert_eq!(got_kara.coeffs[j].to_u64(), expected[j], "kara wide pair {idx} coeff {j}");
        }
    }
}
