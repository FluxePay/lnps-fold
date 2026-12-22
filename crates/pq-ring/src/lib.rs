//! `pq-ring`: Constant-time algebraic primitives for `SPEC-PQ-FLUXE-AGG`.
//!
//! - [`Fp64`]: Prime field $\mathbb{F}_p$ with $p = 2^{64} - 59$.
//! - [`Fp64Ext2`]: Quadratic extension $\mathbb{F}_{p^2} = \mathbb{F}_p[V] / (V^2 - 2)$.
//! - [`Rq`]: Protocol ring $R_p = \mathbb{Z}_p[X] / (X^{64} + 1)$ using a 3-prime 31-bit
//!   negacyclic NTT exact integer convolution (direct single-pass + automatic 32-bit
//!   limb-split / Karatsuba + Garner CRT) with SIMD kernels for `wasm32` `simd128`,
//!   `aarch64` NEON, and `x86_64` AVX2 / AVX-512.

#![cfg_attr(not(feature = "std"), no_std)]

pub mod fp64;
pub mod fp64ext2;
pub mod ntt;
pub mod ntt256;
pub mod rq;
pub mod rq256;

pub use fp64::{Fp64, I_ROOT, MODULUS, OFFSET};
pub use fp64ext2::Fp64Ext2;
pub use rq::{RING_DIM, Rq, SINGLE_PASS_LINF_THRESHOLD};
pub use rq256::{
    RING_DIM_256, Rq256, Rq256LimbNtt, SINGLE_PASS_256_LINF_THRESHOLD, ShortNtt256,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ntt::{scalar, TABLES};
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha20Rng;

    #[test]
    fn fp64_pseudo_mersenne_invariants() {
        assert_eq!(MODULUS as u128, (1u128 << 64) - 59);
        assert_eq!(MODULUS, 0xFFFF_FFFF_FFFF_FFC5);
        assert_eq!(MODULUS % 8, 5);
        let p_minus_1_over_4 = (MODULUS - 1) / 4;
        assert_eq!(p_minus_1_over_4 % 2, 1);

        // Edge reductions
        assert_eq!(Fp64::from_u64(MODULUS), Fp64::ZERO);
        assert_eq!(Fp64::from_u64(u64::MAX), Fp64::from_u64(58));
        assert_eq!(Fp64::from_u128(1u128 << 64), Fp64::from_u64(59));
        assert_eq!(
            Fp64::from_u128(u128::MAX),
            Fp64::from_u64(58).mul(Fp64::from_u64(59)).add(Fp64::from_u64(58))
        );

        // Constant-time select & eq & neg
        let a = Fp64::from_u64(12345);
        let b = Fp64::from_u64(MODULUS - 1);
        assert_eq!(Fp64::ct_select(a, b, 1), a);
        assert_eq!(Fp64::ct_select(a, b, 0), b);
        assert_eq!(a.ct_eq(a), 1);
        assert_eq!(a.ct_eq(b), 0);
        assert_eq!(Fp64::ZERO.neg(), Fp64::ZERO);
        assert_eq!(b.add(Fp64::ONE), Fp64::ZERO);
        assert_eq!(Fp64::ZERO.sub(Fp64::ONE), b);

        // Random field ops and inversion
        let mut rng = ChaCha20Rng::seed_from_u64(0x5051_464C_5558_4501);
        for _ in 0..1000 {
            let x = Fp64::from_u64(rng.r#gen());
            let y = Fp64::from_u64(rng.r#gen());
            assert_eq!(x.add(y).sub(y), x);
            assert_eq!(x.sub(y).add(y), x);
            if x != Fp64::ZERO {
                let xi = x.inv().unwrap();
                assert_eq!(x.mul(xi), Fp64::ONE);
            }
        }
    }

    #[test]
    fn ext2_v2_minus_2_irreducibility_and_arithmetic() {
        // Verify 2^((p-1)/2) == -1 mod p -> V^2 - 2 is irreducible over F_p
        let exp = (MODULUS - 1) / 2;
        assert_eq!(Fp64::TWO.pow(exp), Fp64::ZERO.sub(Fp64::ONE));
        // Confirm V^2 + 1 IS reducible (-1 is a quadratic residue mod p)
        assert_eq!(Fp64::ZERO.sub(Fp64::ONE).pow(exp), Fp64::ONE);

        // Verify V^2 == 2 in Fp64Ext2
        assert_eq!(Fp64Ext2::V.sq(), Fp64Ext2::from_base(Fp64::TWO));

        // Verify Frobenius: (a + bV)^p == a - bV
        let mut rng = ChaCha20Rng::seed_from_u64(0x4558_5432_5632_3031);
        for _ in 0..100 {
            let z = Fp64Ext2::new(Fp64::from_u64(rng.r#gen()), Fp64::from_u64(rng.r#gen()));
            let w = Fp64Ext2::new(Fp64::from_u64(rng.r#gen()), Fp64::from_u64(rng.r#gen()));
            assert_eq!(z.pow(MODULUS as u128), z.frobenius());
            if z != Fp64Ext2::ZERO {
                let zi = z.inv().unwrap();
                assert_eq!(z.mul(zi), Fp64Ext2::ONE);
            }
            assert_eq!(z.add(w).mul(z), z.sq().add(w.mul(z)));
        }
    }

    #[test]
    fn x64_plus_1_exact_two_factor_irreducibility_mod_p() {
        // Since p === 5 (mod 8), (p-1)/4 is odd.
        // Thus 4 || (p-1), so there exists i with i^2 == -1 mod p, and i is a non-square.
        let i_root = Fp64::from_u64(I_ROOT);
        let neg_one = Fp64::ZERO.sub(Fp64::ONE);
        assert_eq!(i_root.sq(), neg_one);

        // Non-square check: i^((p-1)/2) == -1 mod p
        assert_eq!(i_root.pow((MODULUS - 1) / 2), neg_one);
        // Also (-i)^((p-1)/2) == -1 mod p
        assert_eq!(i_root.neg().pow((MODULUS - 1) / 2), neg_one);

        // By Serret/Rabin criterion for binomial X^{2^k} - a over F_p (p odd):
        // X^{32} - i is irreducible over F_p iff i is not a 2nd power (since 32 = 2^5 and p === 1 mod 4).
        // Let's also explicitly verify no roots of X^{32} - i or X^{32} + i exist in F_{p^2}, F_{p^4}, F_{p^8}, F_{p^16}:
        // Order of i in F_p^* is 4. So order of any root of X^{32} - i is 4 * 32 = 128.
        // For X^{32} - i to have a factor of degree r <= 16 over F_p, p^r - 1 must be divisible by 128
        // (actually (p^r - 1) / (p - 1) must make i a 2^k-th power in F_{p^r} for some k >= 1).
        // Since p === 5 (mod 8):
        //   p - 1 === 4 (mod 8) -> v_2(p - 1) = 2
        //   p^2 - 1 = (p-1)(p+1) === 4 * 6 = 24 (mod 16) -> v_2(p^2 - 1) = 3 (only 8 | p^2-1, so only X^2 - i? Wait: 4 * 2 = 8, still not 128!)
        //   Let's check v_2(p^r - 1) for r = 1..32!
        //   v_2(p^{16} - 1) = v_2(p^2 - 1) + 3 = 3 + 3 = 6 -> 2^6 = 64 < 128!
        //   v_2(p^{32} - 1) = 7 -> 128 | (p^{32} - 1)!!
        // So the multiplicative order 128 divides p^r - 1 ONLY starting at r = 32!
        // Let's verify in F_p / mod 128 arithmetic directly:
        let p_mod_128 = MODULUS % 128;
        let mut pow_p = 1u64;
        for r in 1..=32 {
            pow_p = (pow_p * p_mod_128) % 128;
            if r < 32 {
                assert_ne!(pow_p, 1, "X^32 +/- i would split at degree {r}!");
            } else {
                assert_eq!(pow_p, 1);
            }
        }
        // Hence X^64 + 1 = (X^32 - i)(X^32 + i) has EXACTLY two irreducible degree-32 factors over F_p!
    }

    #[test]
    fn ntt_roundtrip_and_kernel_parity() {
        let mut rng = ChaCha20Rng::seed_from_u64(0x4E54_545F_5445_5354);
        for table in &TABLES {
            for _ in 0..200 {
                let mut a = [0u32; RING_DIM];
                for slot in &mut a {
                    *slot = rng.gen_range(0..table.q);
                }
                let mut a_simd = a;
                let mut a_scalar = a;

                ntt::ntt_forward(&mut a_simd, table);
                scalar::ntt_forward(&mut a_scalar, table);
                assert_eq!(a_simd, a_scalar, "forward NTT kernel mismatch");

                let mut b = [0u32; RING_DIM];
                for slot in &mut b {
                    *slot = rng.gen_range(0..table.q);
                }
                let mut b_simd = b;
                let mut b_scalar = b;
                ntt::ntt_forward(&mut b_simd, table);
                scalar::ntt_forward(&mut b_scalar, table);

                let mut c_simd = [0u32; RING_DIM];
                let mut c_scalar = [0u32; RING_DIM];
                ntt::pointwise_mont_mul(&mut c_simd, &a_simd, &b_simd, table);
                scalar::pointwise_mont_mul(&mut c_scalar, &a_scalar, &b_scalar, table);
                assert_eq!(c_simd, c_scalar, "pointwise mont mul mismatch");

                ntt::ntt_inverse_mont(&mut c_simd, table);
                scalar::ntt_inverse_mont(&mut c_scalar, table);
                assert_eq!(c_simd, c_scalar, "inverse NTT kernel mismatch");

                // Plain roundtrip check
                let mut rt = a;
                scalar::ntt_forward(&mut rt, table);
                scalar::ntt_inverse_plain(&mut rt, table);
                assert_eq!(rt, a);
            }
        }
    }

    #[test]
    fn rq_mul_50000_random_pairs_single_pass_and_limb_split() {
        let mut rng = ChaCha20Rng::seed_from_u64(0x5251_3530_4B5F_5051);

        // 25,000 random pairs in single-pass regime (||b||_inf <= 2^20, full 64-bit a)
        for idx in 0..25_000 {
            let mut a_arr = [Fp64::ZERO; RING_DIM];
            let mut b_arr = [Fp64::ZERO; RING_DIM];
            for j in 0..RING_DIM {
                a_arr[j] = Fp64::from_u64(rng.r#gen());
                let mag: i64 = rng.gen_range(-(1i64 << 20)..=(1i64 << 20));
                b_arr[j] = Fp64::from_i64(mag);
            }
            let a = Rq::from_coeffs(a_arr);
            let b = Rq::from_coeffs(b_arr);

            let oracle = a.mul_schoolbook_u128(&b);
            let single = a.mul_single_pass(&b);
            let auto = a.mul(&b);
            let split = a.mul_limb_split(&b);
            assert_eq!(single, oracle, "single-pass mismatch at pair {idx}");
            assert_eq!(auto, oracle, "auto dispatch mismatch (short) at pair {idx}");
            assert_eq!(split, oracle, "limb-split mismatch (short) at pair {idx}");
        }

        // 25,000 random pairs in limb-split regime (both > 2^20: 12,500 with 2-NTT |b|<2^31 and 12,500 full 64-bit x 64-bit Karatsuba)
        for idx in 0..25_000 {
            let mut a_arr = [Fp64::ZERO; RING_DIM];
            let mut b_arr = [Fp64::ZERO; RING_DIM];
            if idx < 12_500 {
                // 2-NTT regime: 2^20 < ||b||_inf < 2^31 (e.g. LNPS Gaussian noise)
                for j in 0..RING_DIM {
                    a_arr[j] = Fp64::from_u64(rng.r#gen());
                    let mag: i64 = rng.gen_range(-((1i64 << 31) - 1)..=(1i64 << 31) - 1);
                    b_arr[j] = Fp64::from_i64(mag);
                }
            } else {
                // 3-NTT Karatsuba regime: full R_p x R_p
                for j in 0..RING_DIM {
                    a_arr[j] = Fp64::from_u64(rng.r#gen());
                    b_arr[j] = Fp64::from_u64(rng.r#gen());
                }
            }
            let a = Rq::from_coeffs(a_arr);
            let b = Rq::from_coeffs(b_arr);

            let oracle = a.mul_schoolbook_u128(&b);
            let split = a.mul_limb_split(&b);
            let auto = a.mul(&b);
            let kara = Rq::mul_karatsuba_32bit(&a, &b);
            assert_eq!(split, oracle, "limb-split mismatch at pair {idx}");
            assert_eq!(auto, oracle, "auto dispatch mismatch (wide) at pair {idx}");
            assert_eq!(kara, oracle, "karatsuba mismatch at pair {idx}");
        }
    }

    #[test]
    fn x256_plus_1_exact_two_factor_irreducibility_mod_p() {
        // p = 2^64 - 59 === 5 (mod 8) => v_2(p - 1) = 2.
        // Thus i^2 == -1 mod p exists and is non-square (i^((p-1)/2) == -1 mod p).
        let i_root = Fp64::from_u64(I_ROOT);
        let neg_one = Fp64::ZERO.sub(Fp64::ONE);
        assert_eq!(i_root.sq(), neg_one);
        assert_eq!(i_root.pow((MODULUS - 1) / 2), neg_one);
        assert_eq!(i_root.neg().pow((MODULUS - 1) / 2), neg_one);

        // Multiplicative order of any root of X^128 +/- i is 4 * 128 = 512.
        // X^128 +/- i is irreducible over F_p iff the smallest r >= 1 with 512 | (p^r - 1) is r = 128.
        let p_mod_512 = MODULUS % 512;
        let mut pow_p = 1u64;
        for r in 1..=128 {
            pow_p = (pow_p * p_mod_512) % 512;
            if r < 128 {
                assert_ne!(pow_p, 1, "X^128 +/- i would split at degree {r}!");
            } else {
                assert_eq!(pow_p, 1);
            }
        }
        // Hence X^256 + 1 = (X^128 - i)(X^128 + i) has EXACTLY two irreducible degree-128 factors,
        // and by Lyubashevsky-Seiler every nonzero x with ||x||_inf < sqrt(p/2) (~3.037e9) is invertible.
    }

    #[test]
    fn ntt256_roundtrip_and_kernel_parity() {
        let mut rng = ChaCha20Rng::seed_from_u64(0x4E54_5432_3536_5F54);
        for table in &ntt256::TABLES_256 {
            for _ in 0..100 {
                let mut a = [0u32; RING_DIM_256];
                for slot in &mut a {
                    *slot = rng.gen_range(0..table.q);
                }
                let mut a_simd = a;
                let mut a_scalar = a;

                ntt256::ntt_forward(&mut a_simd, table);
                ntt256::scalar::ntt_forward(&mut a_scalar, table);
                assert_eq!(a_simd, a_scalar, "ntt256 forward kernel mismatch");

                let mut b = [0u32; RING_DIM_256];
                for slot in &mut b {
                    *slot = rng.gen_range(0..table.q);
                }
                let mut b_simd = b;
                let mut b_scalar = b;
                ntt256::ntt_forward(&mut b_simd, table);
                ntt256::scalar::ntt_forward(&mut b_scalar, table);

                let mut c_simd = [0u32; RING_DIM_256];
                let mut c_scalar = [0u32; RING_DIM_256];
                ntt256::pointwise_mont_mul(&mut c_simd, &a_simd, &b_simd, table);
                ntt256::scalar::pointwise_mont_mul(&mut c_scalar, &a_scalar, &b_scalar, table);
                assert_eq!(c_simd, c_scalar, "ntt256 pointwise mont mul mismatch");

                ntt256::ntt_inverse_mont(&mut c_simd, table);
                ntt256::scalar::ntt_inverse_mont(&mut c_scalar, table);
                assert_eq!(c_simd, c_scalar, "ntt256 inverse mont mismatch");

                // Plain roundtrip check (both SIMD and scalar)
                let mut rt_simd = a;
                let mut rt_scalar = a;
                ntt256::ntt_forward(&mut rt_simd, table);
                ntt256::ntt_inverse_plain(&mut rt_simd, table);
                ntt256::scalar::ntt_forward(&mut rt_scalar, table);
                ntt256::scalar::ntt_inverse_plain(&mut rt_scalar, table);
                assert_eq!(rt_simd, a);
                assert_eq!(rt_scalar, a);
            }
        }
    }

    #[test]
    fn rq256_mul_single_pass_limb_split_sparse_and_cached_dot() {
        let mut rng = ChaCha20Rng::seed_from_u64(0x5251_3235_365F_5051);

        // 1. Single-pass short-by-arbitrary (||b||_inf <= 2^20)
        for idx in 0..400 {
            let mut a_arr = [Fp64::ZERO; RING_DIM_256];
            let mut b_arr = [Fp64::ZERO; RING_DIM_256];
            let mut b_i64 = [0i64; RING_DIM_256];
            for j in 0..RING_DIM_256 {
                a_arr[j] = Fp64::from_u64(rng.r#gen());
                let mag: i64 = rng.gen_range(-(1i64 << 20)..=(1i64 << 20));
                b_i64[j] = mag;
                b_arr[j] = Fp64::from_i64(mag);
            }
            let a = Rq256::from_coeffs(a_arr);
            let b = Rq256::from_coeffs(b_arr);
            let oracle = a.mul_schoolbook_u128(&b);
            assert_eq!(a.mul_single_pass(&b), oracle, "single-pass mismatch at {idx}");
            assert_eq!(a.mul_by_short_i64(&b_i64), oracle, "short_i64 mismatch at {idx}");
            assert_eq!(a.mul(&b), oracle, "auto dispatch mismatch (short) at {idx}");
            assert_eq!(a.mul_limb_split(&b), oracle, "limb-split mismatch (short) at {idx}");
        }

        // 2. 2-NTT limb-split (|b| < 2^31) and 3-NTT Karatsuba (full 64-bit x 64-bit)
        for idx in 0..400 {
            let mut a_arr = [Fp64::ZERO; RING_DIM_256];
            let mut b_arr = [Fp64::ZERO; RING_DIM_256];
            for j in 0..RING_DIM_256 {
                a_arr[j] = Fp64::from_u64(rng.r#gen());
                if idx < 200 {
                    let mag: i64 = rng.gen_range(-((1i64 << 31) - 1)..=(1i64 << 31) - 1);
                    b_arr[j] = Fp64::from_i64(mag);
                } else {
                    b_arr[j] = Fp64::from_u64(rng.r#gen());
                }
            }
            let a = Rq256::from_coeffs(a_arr);
            let b = Rq256::from_coeffs(b_arr);
            let oracle = a.mul_schoolbook_u128(&b);
            assert_eq!(a.mul_limb_split(&b), oracle, "limb-split mismatch at {idx}");
            assert_eq!(a.mul(&b), oracle, "auto dispatch mismatch (wide) at {idx}");
            assert_eq!(Rq256::mul_karatsuba_32bit(&a, &b), oracle, "karatsuba mismatch at {idx}");
        }

        // 3. Sparse weight-32 ternary & monomial rotation
        for _ in 0..50 {
            let mut a_arr = [Fp64::ZERO; RING_DIM_256];
            for j in 0..RING_DIM_256 {
                a_arr[j] = Fp64::from_u64(rng.r#gen());
            }
            let a = Rq256::from_coeffs(a_arr);
            let shift = rng.gen_range(0..RING_DIM_256);
            let mut m_arr = [Fp64::ZERO; RING_DIM_256];
            m_arr[shift] = Fp64::ONE;
            let mono = Rq256::from_coeffs(m_arr);
            assert_eq!(a.mul_monomial(shift, 1), a.mul_schoolbook_u128(&mono));
            assert_eq!(a.mul_monomial(shift, -1), a.mul_schoolbook_u128(&mono).neg());

            let mut pos = [0u8; 16];
            let mut neg = [0u8; 16];
            let mut t_arr = [Fp64::ZERO; RING_DIM_256];
            for k in 0..16 {
                let p_idx = (k * 16 + rng.gen_range(0..8)) as u8;
                let n_idx = (k * 16 + 8 + rng.gen_range(0..8)) as u8;
                pos[k] = p_idx;
                neg[k] = n_idx;
                t_arr[p_idx as usize] = Fp64::ONE;
                t_arr[n_idx as usize] = Fp64::ONE.neg();
            }
            let t_rq = Rq256::from_coeffs(t_arr);
            assert_eq!(a.mul_sparse_ternary(&pos, &neg), a.mul_schoolbook_u128(&t_rq));
        }

        // 4. Cached limb NTT dot product over 8 rings (matching outer ZK ell = 8)
        let mut row_rq = [Rq256::ZERO; 8];
        let mut row_ntt = [Rq256LimbNtt::from_rq256(&Rq256::ZERO); 8];
        let mut y_ntt = [ShortNtt256::from_i64_slice(&[0i64; RING_DIM_256]); 8];
        let mut expected = Rq256::ZERO;
        for c in 0..8 {
            let mut a_arr = [Fp64::ZERO; RING_DIM_256];
            let mut y_i64 = [0i64; RING_DIM_256];
            for j in 0..RING_DIM_256 {
                a_arr[j] = Fp64::from_u64(rng.r#gen());
                y_i64[j] = rng.gen_range(-2_000_000i64..=2_000_000i64);
            }
            row_rq[c] = Rq256::from_coeffs(a_arr);
            row_ntt[c] = Rq256LimbNtt::from_rq256(&row_rq[c]);
            y_ntt[c] = ShortNtt256::from_i64_slice(&y_i64);
            expected = expected.add(&row_rq[c].mul_schoolbook_u128(&Rq256::from_i64_slice(&y_i64)));
        }
        assert_eq!(Rq256LimbNtt::dot_short(&row_ntt, &y_ntt), expected);
    }
}
