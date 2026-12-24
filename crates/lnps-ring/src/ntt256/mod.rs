//! 3-prime 31-bit negacyclic NTT over $\mathbb{Z}[X]/(X^{256} + 1)$
//! with architecture-specific SIMD kernels (`wasm32` `simd128`, `aarch64` NEON,
//! `x86_64` AVX2 / AVX-512F) and portable scalar fallback.

pub mod scalar;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub mod wasm_simd128;

#[cfg(target_arch = "aarch64")]
pub mod aarch64_neon;

#[cfg(target_arch = "x86_64")]
pub mod x86_avx2;

pub const N256: usize = 256;

/// Locked 3 NTT primes $< 2^{31}$ with $q_k \equiv 1 \pmod{512}$ for negacyclic $N = 256$.
pub const NTT256_PRIMES: [u32; 3] = [2_147_483_137, 2_147_478_017, 2_147_473_921];
/// Primitive 512th roots of unity $\psi_k \bmod q_k$ ($\psi_k^{256} \equiv -1 \pmod{q_k}$).
pub const NTT256_PSIS: [u32; 3] = [883_699_363, 1_553_835_557, 917_601_939];

/// Garner CRT constants for reconstructing a centered integer in $(-Q/2, Q/2]$
/// from residues mod $(q_0, q_1, q_2)$:
/// - $Q = q_0 q_1 q_2 \approx 2^{93.0000}$
/// - $q_0^{-1} \bmod q_1 = 1932310786$
/// - $(q_0 q_1)^{-1} \bmod q_2 = 1774095118$
pub const Q0_256: u32 = NTT256_PRIMES[0];
pub const Q1_256: u32 = NTT256_PRIMES[1];
pub const Q2_256: u32 = NTT256_PRIMES[2];
pub const Q0_INV_Q1_256: u32 = 1_932_310_786;
pub const Q01_INV_Q2_256: u32 = 1_774_095_118;
pub const Q0_Q1_U128_256: u128 = (Q0_256 as u128) * (Q1_256 as u128);
pub const Q_TOTAL_256: u128 = Q0_Q1_U128_256 * (Q2_256 as u128);
pub const Q_HALF_256: u128 = Q_TOTAL_256 / 2;

/// Compile-time precomputed NTT tables for a single 31-bit prime $q < 2^{31}$, $N = 256$.
#[repr(C, align(64))]
pub struct PrimeNtt256Table {
    pub q: u32,
    /// $-q^{-1} \bmod 2^{32}$ for Montgomery reduction with $R = 2^{32}$.
    pub q_inv_neg: u32,
    /// $256^{-1} \bmod q$ and its Shoup precomputation.
    pub n_inv: u32,
    pub n_inv_shoup: u32,
    /// $(256^{-1} \cdot 2^{32}) \bmod q$ and its Shoup precomputation (undoes `mont_mul`).
    pub n_inv_mont: u32,
    pub n_inv_mont_shoup: u32,
    /// Forward CT twiddles `zetas[1..256]` (`zetas[k] = psi^bitrev8(k) mod q`).
    pub zetas: [u32; N256],
    pub zetas_shoup: [u32; N256],
    /// Inverse GS twiddles in forward-block order for stages `len = 1..=128` (255 entries at `0..255`).
    pub gs_inv_zetas: [u32; N256],
    pub gs_inv_shoup: [u32; N256],
}

const fn pow_mod_u32(base: u32, mut exp: u32, q: u32) -> u32 {
    let mut acc: u64 = 1;
    let mut b: u64 = base as u64;
    let m: u64 = q as u64;
    while exp > 0 {
        if (exp & 1) == 1 {
            acc = (acc * b) % m;
        }
        b = (b * b) % m;
        exp >>= 1;
    }
    acc as u32
}

const fn inv_mod_2_32(q: u32) -> u32 {
    let mut inv: u32 = 1;
    let mut i = 0;
    while i < 5 {
        inv = inv.wrapping_mul(2u32.wrapping_sub(q.wrapping_mul(inv)));
        i += 1;
    }
    inv
}

const fn bitrev8(mut x: usize) -> u32 {
    let mut r = 0u32;
    let mut i = 0;
    while i < 8 {
        r = (r << 1) | ((x & 1) as u32);
        x >>= 1;
        i += 1;
    }
    r
}

const fn shoup(w: u32, q: u32) -> u32 {
    (((w as u64) << 32) / (q as u64)) as u32
}

impl PrimeNtt256Table {
    pub const fn new(q: u32, psi: u32) -> Self {
        let mut zetas = [0u32; N256];
        let mut zetas_shoup = [0u32; N256];
        let mut zetas_inv = [0u32; N256];

        let mut k = 1;
        while k < N256 {
            let z = pow_mod_u32(psi, bitrev8(k), q);
            zetas[k] = z;
            zetas_shoup[k] = shoup(z, q);
            zetas_inv[k] = pow_mod_u32(z, q - 2, q);
            k += 1;
        }

        let mut gs_inv_zetas = [0u32; N256];
        let mut gs_inv_shoup = [0u32; N256];
        let mut out_idx = 0;
        let mut len = 1;
        while len <= 128 {
            let base = N256 / (2 * len);
            let cnt = base;
            let mut j = 0;
            while j < cnt {
                let zi = zetas_inv[base + j];
                gs_inv_zetas[out_idx] = zi;
                gs_inv_shoup[out_idx] = shoup(zi, q);
                out_idx += 1;
                j += 1;
            }
            len <<= 1;
        }

        let q_inv_neg = inv_mod_2_32(q).wrapping_neg();
        let n_inv = pow_mod_u32(N256 as u32, q - 2, q);
        let n_inv_shoup = shoup(n_inv, q);
        let n_inv_mont = (((n_inv as u64) << 32) % (q as u64)) as u32;
        let n_inv_mont_shoup = shoup(n_inv_mont, q);

        Self {
            q,
            q_inv_neg,
            n_inv,
            n_inv_shoup,
            n_inv_mont,
            n_inv_mont_shoup,
            zetas,
            zetas_shoup,
            gs_inv_zetas,
            gs_inv_shoup,
        }
    }
}

pub static TABLES_256: [PrimeNtt256Table; 3] = [
    PrimeNtt256Table::new(NTT256_PRIMES[0], NTT256_PSIS[0]),
    PrimeNtt256Table::new(NTT256_PRIMES[1], NTT256_PSIS[1]),
    PrimeNtt256Table::new(NTT256_PRIMES[2], NTT256_PSIS[2]),
];

/// Dispatches forward negacyclic NTT ($N = 256$) mod `table.q` to the best available SIMD kernel.
#[inline]
pub fn ntt_forward(a: &mut [u32; N256], table: &PrimeNtt256Table) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { wasm_simd128::ntt_forward(a, table) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { aarch64_neon::ntt_forward(a, table) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86_avx2::has_avx512f() {
            unsafe { x86_avx2::ntt_forward_avx512(a, table) };
            return;
        }
        if x86_avx2::has_avx2() {
            unsafe { x86_avx2::ntt_forward_avx2(a, table) };
            return;
        }
    }
    #[allow(unreachable_code)]
    scalar::ntt_forward(a, table);
}

/// Dispatches inverse negacyclic NTT ($N = 256$, scaling by `256^-1 * 2^32 mod q` to cancel `mont_mul`)
/// to the best available SIMD kernel.
#[inline]
pub fn ntt_inverse_mont(a: &mut [u32; N256], table: &PrimeNtt256Table) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { wasm_simd128::ntt_inverse_mont(a, table) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { aarch64_neon::ntt_inverse_mont(a, table) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86_avx2::has_avx512f() {
            unsafe { x86_avx2::ntt_inverse_mont_avx512(a, table) };
            return;
        }
        if x86_avx2::has_avx2() {
            unsafe { x86_avx2::ntt_inverse_mont_avx2(a, table) };
            return;
        }
    }
    #[allow(unreachable_code)]
    scalar::ntt_inverse_mont(a, table);
}

/// Dispatches inverse negacyclic NTT ($N = 256$, scaling by `256^-1 mod q` for plain pointwise products)
/// to the best available SIMD kernel.
#[inline]
pub fn ntt_inverse_plain(a: &mut [u32; N256], table: &PrimeNtt256Table) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { wasm_simd128::ntt_inverse_plain(a, table) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { aarch64_neon::ntt_inverse_plain(a, table) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86_avx2::has_avx512f() {
            unsafe { x86_avx2::ntt_inverse_plain_avx512(a, table) };
            return;
        }
        if x86_avx2::has_avx2() {
            unsafe { x86_avx2::ntt_inverse_plain_avx2(a, table) };
            return;
        }
    }
    #[allow(unreachable_code)]
    scalar::ntt_inverse_plain(a, table);
}

/// Dispatches pointwise Montgomery product `c[i] = a[i] * b[i] * 2^-32 mod q`.
#[inline]
pub fn pointwise_mont_mul(
    c: &mut [u32; N256],
    a: &[u32; N256],
    b: &[u32; N256],
    table: &PrimeNtt256Table,
) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { wasm_simd128::pointwise_mont_mul(c, a, b, table) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { aarch64_neon::pointwise_mont_mul(c, a, b, table) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86_avx2::has_avx512f() {
            unsafe { x86_avx2::pointwise_mont_mul_avx512(c, a, b, table) };
            return;
        }
        if x86_avx2::has_avx2() {
            unsafe { x86_avx2::pointwise_mont_mul_avx2(c, a, b, table) };
            return;
        }
    }
    #[allow(unreachable_code)]
    scalar::pointwise_mont_mul(c, a, b, table);
}

/// Constant-time Garner CRT reconstruction of a signed integer in $(-Q/2, Q/2]$
/// from canonical residues $(r_0, r_1, r_2) \in [0, q_0) \times [0, q_1) \times [0, q_2)$.
#[inline(always)]
pub fn garner_crt_signed_256(r0: u32, r1: u32, r2: u32) -> i128 {
    // q_1 = 2^31 - 5631, q_2 = 2^31 - 9727
    const D1: u64 = (1u64 << 31) - (Q1_256 as u64); // 5631
    const D2: u64 = (1u64 << 31) - (Q2_256 as u64); // 9727

    #[inline(always)]
    const fn mod_q62(x: u64, q: u64, d: u64) -> u64 {
        let t1 = (x & 0x7FFF_FFFF) + d * (x >> 31);
        let t2 = (t1 & 0x7FFF_FFFF) + d * (t1 >> 31);
        let t3 = (t2 & 0x7FFF_FFFF) + d * (t2 >> 31);
        if t3 >= q { t3 - q } else { t3 }
    }

    let v0 = r0 as u64;
    // Q0 - Q1 = 5120 < Q1, so v0 % Q1 needs at most one subtraction.
    let v0_mod_q1 = if v0 >= Q1_256 as u64 { v0 - Q1_256 as u64 } else { v0 };
    let t1 = sub_mod_u64(r1 as u64, v0_mod_q1, Q1_256 as u64);
    let v1 = mod_q62(t1 * (Q0_INV_Q1_256 as u64), Q1_256 as u64, D1);

    let v01 = v0 + v1 * (Q0_256 as u64); // < Q0 * Q1 < 2^62
    let u = mod_q62(v01, Q2_256 as u64, D2);
    let t2 = sub_mod_u64(r2 as u64, u, Q2_256 as u64);
    let v2 = mod_q62(t2 * (Q01_INV_Q2_256 as u64), Q2_256 as u64, D2);

    let x_u128 = (v01 as u128) + (v2 as u128) * Q0_Q1_U128_256;
    let over = ((Q_HALF_256.wrapping_sub(x_u128)) >> 127) as u128;
    let mask = 0u128.wrapping_sub(over);
    (x_u128 as i128).wrapping_sub((Q_TOTAL_256 & mask) as i128)
}

#[inline(always)]
const fn sub_mod_u64(a: u64, b: u64, m: u64) -> u64 {
    let (diff, borrow) = a.overflowing_sub(b);
    let mask = 0u64.wrapping_sub(borrow as u64);
    diff.wrapping_add(m & mask)
}
