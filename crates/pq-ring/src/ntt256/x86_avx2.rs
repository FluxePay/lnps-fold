//! `x86_64` AVX2 and AVX-512F negacyclic NTT kernels ($N = 256$, $q < 2^{31}$).

use core::arch::x86_64::*;

use super::{N256, PrimeNtt256Table, scalar};
#[inline]
pub fn has_avx2() -> bool {
    #[cfg(feature = "std")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "avx2")
    }
}

#[inline]
pub fn has_avx512f() -> bool {
    #[cfg(feature = "std")]
    {
        std::is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "avx512f")
    }
}

#[inline(always)]
unsafe fn add_mod_x8(a: __m256i, b: __m256i, q: __m256i) -> __m256i {
    unsafe {
        let s = _mm256_add_epi32(a, b);
        _mm256_min_epu32(s, _mm256_sub_epi32(s, q))
    }
}

#[inline(always)]
unsafe fn sub_mod_x8(a: __m256i, b: __m256i, q: __m256i) -> __m256i {
    unsafe {
        let d = _mm256_sub_epi32(a, b);
        _mm256_min_epu32(d, _mm256_add_epi32(d, q))
    }
}

#[inline(always)]
unsafe fn mul_shoup_x8(a: __m256i, w: __m256i, w_shoup: __m256i, q: __m256i) -> __m256i {
    unsafe {
        let even_prod = _mm256_mul_epu32(a, w_shoup);
        let a_odd = _mm256_srli_epi64::<32>(a);
        let ws_odd = _mm256_srli_epi64::<32>(w_shoup);
        let odd_prod = _mm256_mul_epu32(a_odd, ws_odd);
        let even_hi = _mm256_srli_epi64::<32>(even_prod);
        let q_approx = _mm256_blend_epi32::<0xAA>(even_hi, odd_prod);
        let t = _mm256_mullo_epi32(a, w);
        let p = _mm256_mullo_epi32(q_approx, q);
        let res = _mm256_sub_epi32(t, p);
        _mm256_min_epu32(res, _mm256_sub_epi32(res, q))
    }
}

#[inline(always)]
unsafe fn mont_mul_x8(a: __m256i, b: __m256i, q: __m256i, q_inv_neg: __m256i) -> __m256i {
    unsafe {
        let t_even = _mm256_mul_epu32(a, b);
        let a_odd = _mm256_srli_epi64::<32>(a);
        let b_odd = _mm256_srli_epi64::<32>(b);
        let t_odd = _mm256_mul_epu32(a_odd, b_odd);

        let ab_lo = _mm256_mullo_epi32(a, b);
        let m = _mm256_mullo_epi32(ab_lo, q_inv_neg);
        let m_odd = _mm256_srli_epi64::<32>(m);
        let mq_even = _mm256_mul_epu32(m, q);
        let mq_odd = _mm256_mul_epu32(m_odd, q);

        let sum_even = _mm256_add_epi64(t_even, mq_even);
        let sum_odd = _mm256_add_epi64(t_odd, mq_odd);
        let u_even = _mm256_srli_epi64::<32>(sum_even);
        let u = _mm256_blend_epi32::<0xAA>(u_even, sum_odd);
        _mm256_min_epu32(u, _mm256_sub_epi32(u, q))
    }
}

#[target_feature(enable = "avx2")]
pub unsafe fn ntt_forward_avx2(a: &mut [u32; N256], table: &PrimeNtt256Table) {
    unsafe {
        let q_vec = _mm256_set1_epi32(table.q as i32);
        let ptr = a.as_mut_ptr() as *mut __m256i;

        let mut k = 1usize;
        let mut len = 128usize;
        while len >= 8 {
            let mut start = 0usize;
            while start < N256 {
                let z = _mm256_set1_epi32(table.zetas[k] as i32);
                let zs = _mm256_set1_epi32(table.zetas_shoup[k] as i32);
                k += 1;
                let mut j = start;
                while j < start + len {
                    let u = _mm256_loadu_si256(ptr.add(j / 8));
                    let v = _mm256_loadu_si256(ptr.add((j + len) / 8));
                    let t = mul_shoup_x8(v, z, zs, q_vec);
                    _mm256_storeu_si256(ptr.add(j / 8), add_mod_x8(u, t, q_vec));
                    _mm256_storeu_si256(ptr.add((j + len) / 8), sub_mod_x8(u, t, q_vec));
                    j += 8;
                }
                start += 2 * len;
            }
            len >>= 1;
        }

        // len = 4, 2, 1
        let q = table.q;
        while len >= 1 {
            let mut start = 0usize;
            while start < N256 {
                let z = table.zetas[k];
                let zs = table.zetas_shoup[k];
                k += 1;
                let mut j = start;
                while j < start + len {
                    let t = scalar::mul_shoup(a[j + len], z, zs, q);
                    a[j + len] = scalar::sub_mod(a[j], t, q);
                    a[j] = scalar::add_mod(a[j], t, q);
                    j += 1;
                }
                start += 2 * len;
            }
            len >>= 1;
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn ntt_inverse_with_scale_avx2(
    a: &mut [u32; N256],
    table: &PrimeNtt256Table,
    scale_val: u32,
    scale_shoup_val: u32,
) {
    unsafe {
        let q = table.q;
        let mut idx = 0usize;
        let mut len = 1usize;

        while len <= 4 {
            let mut start = 0usize;
            while start < N256 {
                let zi = table.gs_inv_zetas[idx];
                let zis = table.gs_inv_shoup[idx];
                idx += 1;
                let mut j = start;
                while j < start + len {
                    let t = a[j];
                    let u = a[j + len];
                    a[j] = scalar::add_mod(t, u, q);
                    let diff = scalar::sub_mod(t, u, q);
                    a[j + len] = scalar::mul_shoup(diff, zi, zis, q);
                    j += 1;
                }
                start += 2 * len;
            }
            len <<= 1;
        }

        let q_vec = _mm256_set1_epi32(q as i32);
        let ptr = a.as_mut_ptr() as *mut __m256i;
        while len <= 128 {
            let mut start = 0usize;
            while start < N256 {
                let w = _mm256_set1_epi32(table.gs_inv_zetas[idx] as i32);
                let ws = _mm256_set1_epi32(table.gs_inv_shoup[idx] as i32);
                idx += 1;
                let mut j = start;
                while j < start + len {
                    let u = _mm256_loadu_si256(ptr.add(j / 8));
                    let v = _mm256_loadu_si256(ptr.add((j + len) / 8));
                    _mm256_storeu_si256(ptr.add(j / 8), add_mod_x8(u, v, q_vec));
                    let diff = sub_mod_x8(u, v, q_vec);
                    _mm256_storeu_si256(ptr.add((j + len) / 8), mul_shoup_x8(diff, w, ws, q_vec));
                    j += 8;
                }
                start += 2 * len;
            }
            len <<= 1;
        }

        let scale = _mm256_set1_epi32(scale_val as i32);
        let scale_s = _mm256_set1_epi32(scale_shoup_val as i32);
        let mut i = 0usize;
        while i < 32 {
            let v = _mm256_loadu_si256(ptr.add(i));
            _mm256_storeu_si256(ptr.add(i), mul_shoup_x8(v, scale, scale_s, q_vec));
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2")]
pub unsafe fn ntt_inverse_mont_avx2(a: &mut [u32; N256], table: &PrimeNtt256Table) {
    unsafe { ntt_inverse_with_scale_avx2(a, table, table.n_inv_mont, table.n_inv_mont_shoup) }
}

#[target_feature(enable = "avx2")]
pub unsafe fn ntt_inverse_plain_avx2(a: &mut [u32; N256], table: &PrimeNtt256Table) {
    unsafe { ntt_inverse_with_scale_avx2(a, table, table.n_inv, table.n_inv_shoup) }
}

#[target_feature(enable = "avx2")]
pub unsafe fn pointwise_mont_mul_avx2(
    c: &mut [u32; N256],
    a: &[u32; N256],
    b: &[u32; N256],
    table: &PrimeNtt256Table,
) {
    unsafe {
        let q_vec = _mm256_set1_epi32(table.q as i32);
        let q_inv_vec = _mm256_set1_epi32(table.q_inv_neg as i32);
        let pa = a.as_ptr() as *const __m256i;
        let pb = b.as_ptr() as *const __m256i;
        let pc = c.as_mut_ptr() as *mut __m256i;
        let mut i = 0usize;
        while i < 32 {
            let va = _mm256_loadu_si256(pa.add(i));
            let vb = _mm256_loadu_si256(pb.add(i));
            _mm256_storeu_si256(pc.add(i), mont_mul_x8(va, vb, q_vec, q_inv_vec));
            i += 1;
        }
    }
}

// === AVX-512F 16-wide kernels ===

#[inline(always)]
unsafe fn add_mod_x16(a: __m512i, b: __m512i, q: __m512i) -> __m512i {
    unsafe {
        let s = _mm512_add_epi32(a, b);
        _mm512_min_epu32(s, _mm512_sub_epi32(s, q))
    }
}

#[inline(always)]
unsafe fn sub_mod_x16(a: __m512i, b: __m512i, q: __m512i) -> __m512i {
    unsafe {
        let d = _mm512_sub_epi32(a, b);
        _mm512_min_epu32(d, _mm512_add_epi32(d, q))
    }
}

#[inline(always)]
unsafe fn mul_shoup_x16(a: __m512i, w: __m512i, w_shoup: __m512i, q: __m512i) -> __m512i {
    unsafe {
        let even_prod = _mm512_mul_epu32(a, w_shoup);
        let a_odd = _mm512_srli_epi64::<32>(a);
        let ws_odd = _mm512_srli_epi64::<32>(w_shoup);
        let odd_prod = _mm512_mul_epu32(a_odd, ws_odd);
        let even_hi = _mm512_srli_epi64::<32>(even_prod);
        let q_approx = _mm512_mask_blend_epi32(0xAAAA, even_hi, odd_prod);
        let t = _mm512_mullo_epi32(a, w);
        let p = _mm512_mullo_epi32(q_approx, q);
        let res = _mm512_sub_epi32(t, p);
        _mm512_min_epu32(res, _mm512_sub_epi32(res, q))
    }
}

#[inline(always)]
unsafe fn mont_mul_x16(a: __m512i, b: __m512i, q: __m512i, q_inv_neg: __m512i) -> __m512i {
    unsafe {
        let t_even = _mm512_mul_epu32(a, b);
        let a_odd = _mm512_srli_epi64::<32>(a);
        let b_odd = _mm512_srli_epi64::<32>(b);
        let t_odd = _mm512_mul_epu32(a_odd, b_odd);

        let ab_lo = _mm512_mullo_epi32(a, b);
        let m = _mm512_mullo_epi32(ab_lo, q_inv_neg);
        let m_odd = _mm512_srli_epi64::<32>(m);
        let mq_even = _mm512_mul_epu32(m, q);
        let mq_odd = _mm512_mul_epu32(m_odd, q);

        let sum_even = _mm512_add_epi64(t_even, mq_even);
        let sum_odd = _mm512_add_epi64(t_odd, mq_odd);
        let u_even = _mm512_srli_epi64::<32>(sum_even);
        let u = _mm512_mask_blend_epi32(0xAAAA, u_even, sum_odd);
        _mm512_min_epu32(u, _mm512_sub_epi32(u, q))
    }
}

#[target_feature(enable = "avx512f")]
pub unsafe fn ntt_forward_avx512(a: &mut [u32; N256], table: &PrimeNtt256Table) {
    unsafe {
        let q_vec = _mm512_set1_epi32(table.q as i32);
        let ptr = a.as_mut_ptr() as *mut __m512i;

        let mut k = 1usize;
        let mut len = 128usize;
        while len >= 16 {
            let mut start = 0usize;
            while start < N256 {
                let z = _mm512_set1_epi32(table.zetas[k] as i32);
                let zs = _mm512_set1_epi32(table.zetas_shoup[k] as i32);
                k += 1;
                let mut j = start;
                while j < start + len {
                    let u = _mm512_loadu_si512(ptr.add(j / 16));
                    let v = _mm512_loadu_si512(ptr.add((j + len) / 16));
                    let t = mul_shoup_x16(v, z, zs, q_vec);
                    _mm512_storeu_si512(ptr.add(j / 16), add_mod_x16(u, t, q_vec));
                    _mm512_storeu_si512(ptr.add((j + len) / 16), sub_mod_x16(u, t, q_vec));
                    j += 16;
                }
                start += 2 * len;
            }
            len >>= 1;
        }

        let q = table.q;
        while len >= 1 {
            let mut start = 0usize;
            while start < N256 {
                let z = table.zetas[k];
                let zs = table.zetas_shoup[k];
                k += 1;
                let mut j = start;
                while j < start + len {
                    let t = scalar::mul_shoup(a[j + len], z, zs, q);
                    a[j + len] = scalar::sub_mod(a[j], t, q);
                    a[j] = scalar::add_mod(a[j], t, q);
                    j += 1;
                }
                start += 2 * len;
            }
            len >>= 1;
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn ntt_inverse_with_scale_avx512(
    a: &mut [u32; N256],
    table: &PrimeNtt256Table,
    scale_val: u32,
    scale_shoup_val: u32,
) {
    unsafe {
        let q = table.q;
        let mut idx = 0usize;
        let mut len = 1usize;

        while len <= 8 {
            let mut start = 0usize;
            while start < N256 {
                let zi = table.gs_inv_zetas[idx];
                let zis = table.gs_inv_shoup[idx];
                idx += 1;
                let mut j = start;
                while j < start + len {
                    let t = a[j];
                    let u = a[j + len];
                    a[j] = scalar::add_mod(t, u, q);
                    let diff = scalar::sub_mod(t, u, q);
                    a[j + len] = scalar::mul_shoup(diff, zi, zis, q);
                    j += 1;
                }
                start += 2 * len;
            }
            len <<= 1;
        }

        let q_vec = _mm512_set1_epi32(q as i32);
        let ptr = a.as_mut_ptr() as *mut __m512i;
        while len <= 128 {
            let mut start = 0usize;
            while start < N256 {
                let w = _mm512_set1_epi32(table.gs_inv_zetas[idx] as i32);
                let ws = _mm512_set1_epi32(table.gs_inv_shoup[idx] as i32);
                idx += 1;
                let mut j = start;
                while j < start + len {
                    let u = _mm512_loadu_si512(ptr.add(j / 16));
                    let v = _mm512_loadu_si512(ptr.add((j + len) / 16));
                    _mm512_storeu_si512(ptr.add(j / 16), add_mod_x16(u, v, q_vec));
                    let diff = sub_mod_x16(u, v, q_vec);
                    _mm512_storeu_si512(ptr.add((j + len) / 16), mul_shoup_x16(diff, w, ws, q_vec));
                    j += 16;
                }
                start += 2 * len;
            }
            len <<= 1;
        }

        let scale = _mm512_set1_epi32(scale_val as i32);
        let scale_s = _mm512_set1_epi32(scale_shoup_val as i32);
        let mut i = 0usize;
        while i < 16 {
            let v = _mm512_loadu_si512(ptr.add(i));
            _mm512_storeu_si512(ptr.add(i), mul_shoup_x16(v, scale, scale_s, q_vec));
            i += 1;
        }
    }
}

#[target_feature(enable = "avx512f")]
pub unsafe fn ntt_inverse_mont_avx512(a: &mut [u32; N256], table: &PrimeNtt256Table) {
    unsafe { ntt_inverse_with_scale_avx512(a, table, table.n_inv_mont, table.n_inv_mont_shoup) }
}

#[target_feature(enable = "avx512f")]
pub unsafe fn ntt_inverse_plain_avx512(a: &mut [u32; N256], table: &PrimeNtt256Table) {
    unsafe { ntt_inverse_with_scale_avx512(a, table, table.n_inv, table.n_inv_shoup) }
}

#[target_feature(enable = "avx512f")]
pub unsafe fn pointwise_mont_mul_avx512(
    c: &mut [u32; N256],
    a: &[u32; N256],
    b: &[u32; N256],
    table: &PrimeNtt256Table,
) {
    unsafe {
        let q_vec = _mm512_set1_epi32(table.q as i32);
        let q_inv_vec = _mm512_set1_epi32(table.q_inv_neg as i32);
        let pa = a.as_ptr() as *const __m512i;
        let pb = b.as_ptr() as *const __m512i;
        let pc = c.as_mut_ptr() as *mut __m512i;
        let mut i = 0usize;
        while i < 16 {
            let va = _mm512_loadu_si512(pa.add(i));
            let vb = _mm512_loadu_si512(pb.add(i));
            _mm512_storeu_si512(pc.add(i), mont_mul_x16(va, vb, q_vec, q_inv_vec));
            i += 1;
        }
    }
}
