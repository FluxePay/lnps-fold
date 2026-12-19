//! 3-prime 31-bit negacyclic NTT over $\mathbb{Z}[X]/(X^{64} + 1)$
//! with architecture-specific SIMD kernels (`wasm32` `simd128`, `aarch64` NEON,
//! `x86_64` AVX2 / AVX-512) and portable scalar fallback.

pub mod scalar;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub mod wasm_simd128;

#[cfg(target_arch = "aarch64")]
pub mod aarch64_neon;

#[cfg(target_arch = "x86_64")]
pub mod x86_avx2;

pub const N: usize = 64;

/// Locked 3 NTT primes $< 2^{31}$ with $q_k \equiv 1 \pmod{128}$.
pub const NTT_PRIMES: [u32; 3] = [2_147_483_137, 2_147_479_937, 2_147_479_681];
pub const NTT_PSIS: [u32; 3] = [1_024_629_013, 1_036_818_207, 1_571_360_147];

/// Garner CRT constants for reconstructing a centered integer in $(-Q/2, Q/2)$
/// from residues mod $(q_0, q_1, q_2)$:
/// - $Q = q_0 q_1 q_2 \approx 2^{93.0000}$
/// - $q_0^{-1} \bmod q_1 = 85228110$
/// - $(q_0 q_1)^{-1} \bmod q_2 = 189206937$
pub const Q0: u32 = NTT_PRIMES[0];
pub const Q1: u32 = NTT_PRIMES[1];
pub const Q2: u32 = NTT_PRIMES[2];
pub const Q0_INV_Q1: u32 = 85_228_110;
pub const Q01_INV_Q2: u32 = 189_206_937;
pub const Q0_Q1_U128: u128 = (Q0 as u128) * (Q1 as u128);
pub const Q_TOTAL: u128 = Q0_Q1_U128 * (Q2 as u128);
pub const Q_HALF: u128 = Q_TOTAL / 2;

/// Compile-time precomputed NTT tables for a single 31-bit prime $q < 2^{31}$.
#[repr(C, align(64))]
pub struct PrimeNttTable {
    pub q: u32,
    /// $-q^{-1} \bmod 2^{32}$ for Montgomery reduction with $R = 2^{32}$.
    pub q_inv_neg: u32,
    /// $64^{-1} \bmod q$ and its Shoup precomputation.
    pub n_inv: u32,
    pub n_inv_shoup: u32,
    /// $(64^{-1} \cdot 2^{32}) \bmod q$ and its Shoup precomputation (undoes `mont_mul`).
    pub n_inv_mont: u32,
    pub n_inv_mont_shoup: u32,
    /// Forward CT twiddles `zetas[1..64]` (`zetas[k] = psi^bitrev6(k) mod q`).
    pub zetas: [u32; 64],
    pub zetas_shoup: [u32; 64],
    /// Inverse GS twiddles in forward-block order for stages `len = 1, 2, 4, 8, 16, 32` (63 entries at `0..63`).
    pub gs_inv_zetas: [u32; 64],
    pub gs_inv_shoup: [u32; 64],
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
    // Newton-Raphson for q^{-1} mod 2^32 (q is odd)
    let mut inv: u32 = 1;
    let mut i = 0;
    while i < 5 {
        inv = inv.wrapping_mul(2u32.wrapping_sub(q.wrapping_mul(inv)));
        i += 1;
    }
    inv
}

const fn bitrev6(mut x: usize) -> u32 {
    let mut r = 0u32;
    let mut i = 0;
    while i < 6 {
        r = (r << 1) | ((x & 1) as u32);
        x >>= 1;
        i += 1;
    }
    r
}

const fn shoup(w: u32, q: u32) -> u32 {
    (((w as u64) << 32) / (q as u64)) as u32
}

impl PrimeNttTable {
    pub const fn new(q: u32, psi: u32) -> Self {
        let mut zetas = [0u32; 64];
        let mut zetas_shoup = [0u32; 64];
        let mut zetas_inv = [0u32; 64];

        let mut k = 1;
        while k < 64 {
            let z = pow_mod_u32(psi, bitrev6(k), q);
            zetas[k] = z;
            zetas_shoup[k] = shoup(z, q);
            zetas_inv[k] = pow_mod_u32(z, q - 2, q);
            k += 1;
        }

        let mut gs_inv_zetas = [0u32; 64];
        let mut gs_inv_shoup = [0u32; 64];
        let mut out_idx = 0;
        let mut len = 1;
        while len <= 32 {
            let base = 64 / (2 * len);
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
        let n_inv = pow_mod_u32(64, q - 2, q);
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

pub static TABLES: [PrimeNttTable; 3] = [
    PrimeNttTable::new(NTT_PRIMES[0], NTT_PSIS[0]),
    PrimeNttTable::new(NTT_PRIMES[1], NTT_PSIS[1]),
    PrimeNttTable::new(NTT_PRIMES[2], NTT_PSIS[2]),
];

/// Dispatches forward negacyclic NTT mod `table.q` to the best available SIMD kernel.
#[inline]
pub fn ntt_forward(a: &mut [u32; N], table: &PrimeNttTable) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // SAFETY: `simd128` target feature is statically enabled.
        unsafe { wasm_simd128::ntt_forward(a, table) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on AArch64.
        unsafe { aarch64_neon::ntt_forward(a, table) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86_avx2::has_avx512f() {
            // SAFETY: AVX-512F detected at runtime (or compile time).
            unsafe { x86_avx2::ntt_forward_avx512(a, table) };
            return;
        }
        if x86_avx2::has_avx2() {
            // SAFETY: AVX2 detected at runtime (or compile time).
            unsafe { x86_avx2::ntt_forward_avx2(a, table) };
            return;
        }
    }
    #[allow(unreachable_code)]
    scalar::ntt_forward(a, table);
}

/// Dispatches inverse negacyclic NTT (scaling by `64^-1 * 2^32 mod q` to cancel `mont_mul`)
/// to the best available SIMD kernel.
#[inline]
pub fn ntt_inverse_mont(a: &mut [u32; N], table: &PrimeNttTable) {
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

/// Dispatches pointwise Montgomery product `c[i] = a[i] * b[i] * 2^-32 mod q`.
#[inline]
pub fn pointwise_mont_mul(c: &mut [u32; N], a: &[u32; N], b: &[u32; N], table: &PrimeNttTable) {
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

/// Constant-time Garner CRT reconstruction of a signed integer in $(-Q/2, Q/2)$
/// from canonical residues $(r_0, r_1, r_2) \in [0, q_0) \times [0, q_1) \times [0, q_2)$.
#[inline(always)]
pub fn garner_crt_signed(r0: u32, r1: u32, r2: u32) -> i128 {
    let v0 = r0 as u64;
    // t1 = (r1 - (v0 mod q1)) mod q1
    let v0_mod_q1 = v0 % (Q1 as u64);
    let t1 = sub_mod_u64(r1 as u64, v0_mod_q1, Q1 as u64);
    let v1 = (t1 * (Q0_INV_Q1 as u64)) % (Q1 as u64);

    // u = (v0 + v1 * q0) mod q2; note v0 + v1 * q0 < q0 * q1 < 2^62
    let v01 = v0 + v1 * (Q0 as u64);
    let u = v01 % (Q2 as u64);
    let t2 = sub_mod_u64(r2 as u64, u, Q2 as u64);
    let v2 = (t2 * (Q01_INV_Q2 as u64)) % (Q2 as u64);

    let x_u128 = (v01 as u128) + (v2 as u128) * Q0_Q1_U128;
    // Center into (-Q/2, Q/2] in constant time
    let over = ((Q_HALF.wrapping_sub(x_u128)) >> 127) as u128;
    let mask = 0u128.wrapping_sub(over);
    (x_u128 as i128).wrapping_sub((Q_TOTAL & mask) as i128)
}

#[inline(always)]
const fn sub_mod_u64(a: u64, b: u64, m: u64) -> u64 {
    let (diff, borrow) = a.overflowing_sub(b);
    let mask = 0u64.wrapping_sub(borrow as u64);
    diff.wrapping_add(m & mask)
}
