//! `aarch64` NEON negacyclic NTT kernel ($N = 256$, $q < 2^{31}$).

use core::arch::aarch64::*;

use super::{N256, PrimeNtt256Table};

#[inline(always)]
unsafe fn add_mod_x4(a: uint32x4_t, b: uint32x4_t, q: uint32x4_t) -> uint32x4_t {
    unsafe {
        let s = vaddq_u32(a, b);
        vminq_u32(s, vsubq_u32(s, q))
    }
}

#[inline(always)]
unsafe fn sub_mod_x4(a: uint32x4_t, b: uint32x4_t, q: uint32x4_t) -> uint32x4_t {
    unsafe {
        let d = vsubq_u32(a, b);
        vminq_u32(d, vaddq_u32(d, q))
    }
}

#[inline(always)]
unsafe fn mul_shoup_x4(
    a: uint32x4_t,
    w: uint32x4_t,
    w_shoup: uint32x4_t,
    q: uint32x4_t,
) -> uint32x4_t {
    unsafe {
        let lo = vmull_u32(vget_low_u32(a), vget_low_u32(w_shoup));
        let hi = vmull_high_u32(a, w_shoup);
        let q_approx = vuzp2q_u32(vreinterpretq_u32_u64(lo), vreinterpretq_u32_u64(hi));
        let t = vmulq_u32(a, w);
        let p = vmulq_u32(q_approx, q);
        let res = vsubq_u32(t, p);
        vminq_u32(res, vsubq_u32(res, q))
    }
}

#[inline(always)]
unsafe fn mont_mul_x4(
    a: uint32x4_t,
    b: uint32x4_t,
    q: uint32x4_t,
    q_inv_neg: uint32x4_t,
) -> uint32x4_t {
    unsafe {
        let t_lo = vmull_u32(vget_low_u32(a), vget_low_u32(b));
        let t_hi = vmull_high_u32(a, b);
        let m = vmulq_u32(vmulq_u32(a, b), q_inv_neg);
        let mq_lo = vmull_u32(vget_low_u32(m), vget_low_u32(q));
        let mq_hi = vmull_high_u32(m, q);
        let sum_lo = vaddq_u64(t_lo, mq_lo);
        let sum_hi = vaddq_u64(t_hi, mq_hi);
        let u = vuzp2q_u32(vreinterpretq_u32_u64(sum_lo), vreinterpretq_u32_u64(sum_hi));
        vminq_u32(u, vsubq_u32(u, q))
    }
}

#[target_feature(enable = "neon")]
pub unsafe fn ntt_forward(a: &mut [u32; N256], table: &PrimeNtt256Table) {
    unsafe {
        let q_vec = vdupq_n_u32(table.q);
        let ptr = a.as_mut_ptr();

        let mut k = 1usize;
        let mut len = 128usize;
        while len >= 4 {
            let mut start = 0usize;
            while start < N256 {
                let z = vdupq_n_u32(table.zetas[k]);
                let zs = vdupq_n_u32(table.zetas_shoup[k]);
                k += 1;
                let mut j = start;
                while j < start + len {
                    let u = vld1q_u32(ptr.add(j));
                    let v = vld1q_u32(ptr.add(j + len));
                    let t = mul_shoup_x4(v, z, zs, q_vec);
                    vst1q_u32(ptr.add(j), add_mod_x4(u, t, q_vec));
                    vst1q_u32(ptr.add(j + len), sub_mod_x4(u, t, q_vec));
                    j += 4;
                }
                start += 2 * len;
            }
            len >>= 1;
        }

        // len == 2
        let mut start = 0usize;
        while start < N256 {
            let x = vld1q_u32(ptr.add(start));
            let y = vld1q_u32(ptr.add(start + 4));
            let z0 = table.zetas[k];
            let z1 = table.zetas[k + 1];
            let zs0 = table.zetas_shoup[k];
            let zs1 = table.zetas_shoup[k + 1];
            k += 2;
            let w = vreinterpretq_u32_u64(vcombine_u64(
                vdup_n_u64((z0 as u64) | ((z0 as u64) << 32)),
                vdup_n_u64((z1 as u64) | ((z1 as u64) << 32)),
            ));
            let ws = vreinterpretq_u32_u64(vcombine_u64(
                vdup_n_u64((zs0 as u64) | ((zs0 as u64) << 32)),
                vdup_n_u64((zs1 as u64) | ((zs1 as u64) << 32)),
            ));
            let lo = vreinterpretq_u32_u64(vuzp1q_u64(
                vreinterpretq_u64_u32(x),
                vreinterpretq_u64_u32(y),
            ));
            let hi = vreinterpretq_u32_u64(vuzp2q_u64(
                vreinterpretq_u64_u32(x),
                vreinterpretq_u64_u32(y),
            ));
            let t = mul_shoup_x4(hi, w, ws, q_vec);
            let out_lo = add_mod_x4(lo, t, q_vec);
            let out_hi = sub_mod_x4(lo, t, q_vec);
            vst1q_u32(
                ptr.add(start),
                vreinterpretq_u32_u64(vzip1q_u64(
                    vreinterpretq_u64_u32(out_lo),
                    vreinterpretq_u64_u32(out_hi),
                )),
            );
            vst1q_u32(
                ptr.add(start + 4),
                vreinterpretq_u32_u64(vzip2q_u64(
                    vreinterpretq_u64_u32(out_lo),
                    vreinterpretq_u64_u32(out_hi),
                )),
            );
            start += 8;
        }

        // len == 1
        start = 0;
        while start < N256 {
            let x = vld1q_u32(ptr.add(start));
            let y = vld1q_u32(ptr.add(start + 4));
            let w = vld1q_u32(table.zetas.as_ptr().add(k));
            let ws = vld1q_u32(table.zetas_shoup.as_ptr().add(k));
            k += 4;
            let even = vuzp1q_u32(x, y);
            let odd = vuzp2q_u32(x, y);
            let t = mul_shoup_x4(odd, w, ws, q_vec);
            let out_even = add_mod_x4(even, t, q_vec);
            let out_odd = sub_mod_x4(even, t, q_vec);
            vst1q_u32(ptr.add(start), vzip1q_u32(out_even, out_odd));
            vst1q_u32(ptr.add(start + 4), vzip2q_u32(out_even, out_odd));
            start += 8;
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn ntt_inverse_with_scale(
    a: &mut [u32; N256],
    table: &PrimeNtt256Table,
    scale_val: u32,
    scale_shoup_val: u32,
) {
    unsafe {
        let q_vec = vdupq_n_u32(table.q);
        let ptr = a.as_mut_ptr();
        let mut idx = 0usize;

        // len == 1
        let mut start = 0usize;
        while start < N256 {
            let x = vld1q_u32(ptr.add(start));
            let y = vld1q_u32(ptr.add(start + 4));
            let w = vld1q_u32(table.gs_inv_zetas.as_ptr().add(idx));
            let ws = vld1q_u32(table.gs_inv_shoup.as_ptr().add(idx));
            idx += 4;
            let even = vuzp1q_u32(x, y);
            let odd = vuzp2q_u32(x, y);
            let out_even = add_mod_x4(even, odd, q_vec);
            let diff = sub_mod_x4(even, odd, q_vec);
            let out_odd = mul_shoup_x4(diff, w, ws, q_vec);
            vst1q_u32(ptr.add(start), vzip1q_u32(out_even, out_odd));
            vst1q_u32(ptr.add(start + 4), vzip2q_u32(out_even, out_odd));
            start += 8;
        }

        // len == 2
        start = 0;
        while start < N256 {
            let x = vld1q_u32(ptr.add(start));
            let y = vld1q_u32(ptr.add(start + 4));
            let z0 = table.gs_inv_zetas[idx];
            let z1 = table.gs_inv_zetas[idx + 1];
            let zs0 = table.gs_inv_shoup[idx];
            let zs1 = table.gs_inv_shoup[idx + 1];
            idx += 2;
            let w = vreinterpretq_u32_u64(vcombine_u64(
                vdup_n_u64((z0 as u64) | ((z0 as u64) << 32)),
                vdup_n_u64((z1 as u64) | ((z1 as u64) << 32)),
            ));
            let ws = vreinterpretq_u32_u64(vcombine_u64(
                vdup_n_u64((zs0 as u64) | ((zs0 as u64) << 32)),
                vdup_n_u64((zs1 as u64) | ((zs1 as u64) << 32)),
            ));
            let lo = vreinterpretq_u32_u64(vuzp1q_u64(
                vreinterpretq_u64_u32(x),
                vreinterpretq_u64_u32(y),
            ));
            let hi = vreinterpretq_u32_u64(vuzp2q_u64(
                vreinterpretq_u64_u32(x),
                vreinterpretq_u64_u32(y),
            ));
            let out_lo = add_mod_x4(lo, hi, q_vec);
            let diff = sub_mod_x4(lo, hi, q_vec);
            let out_hi = mul_shoup_x4(diff, w, ws, q_vec);
            vst1q_u32(
                ptr.add(start),
                vreinterpretq_u32_u64(vzip1q_u64(
                    vreinterpretq_u64_u32(out_lo),
                    vreinterpretq_u64_u32(out_hi),
                )),
            );
            vst1q_u32(
                ptr.add(start + 4),
                vreinterpretq_u32_u64(vzip2q_u64(
                    vreinterpretq_u64_u32(out_lo),
                    vreinterpretq_u64_u32(out_hi),
                )),
            );
            start += 8;
        }

        // len = 4..=128
        let mut len = 4usize;
        while len <= 128 {
            let mut start = 0usize;
            while start < N256 {
                let w = vdupq_n_u32(table.gs_inv_zetas[idx]);
                let ws = vdupq_n_u32(table.gs_inv_shoup[idx]);
                idx += 1;
                let mut j = start;
                while j < start + len {
                    let u = vld1q_u32(ptr.add(j));
                    let v = vld1q_u32(ptr.add(j + len));
                    vst1q_u32(ptr.add(j), add_mod_x4(u, v, q_vec));
                    let diff = sub_mod_x4(u, v, q_vec);
                    vst1q_u32(ptr.add(j + len), mul_shoup_x4(diff, w, ws, q_vec));
                    j += 4;
                }
                start += 2 * len;
            }
            len <<= 1;
        }

        let scale = vdupq_n_u32(scale_val);
        let scale_s = vdupq_n_u32(scale_shoup_val);
        let mut i = 0usize;
        while i < N256 {
            let v = vld1q_u32(ptr.add(i));
            vst1q_u32(ptr.add(i), mul_shoup_x4(v, scale, scale_s, q_vec));
            i += 4;
        }
    }
}

#[target_feature(enable = "neon")]
pub unsafe fn ntt_inverse_mont(a: &mut [u32; N256], table: &PrimeNtt256Table) {
    unsafe { ntt_inverse_with_scale(a, table, table.n_inv_mont, table.n_inv_mont_shoup) }
}

#[target_feature(enable = "neon")]
pub unsafe fn ntt_inverse_plain(a: &mut [u32; N256], table: &PrimeNtt256Table) {
    unsafe { ntt_inverse_with_scale(a, table, table.n_inv, table.n_inv_shoup) }
}

#[target_feature(enable = "neon")]
pub unsafe fn pointwise_mont_mul(
    c: &mut [u32; N256],
    a: &[u32; N256],
    b: &[u32; N256],
    table: &PrimeNtt256Table,
) {
    unsafe {
        let q_vec = vdupq_n_u32(table.q);
        let q_inv_vec = vdupq_n_u32(table.q_inv_neg);
        let mut i = 0usize;
        while i < N256 {
            let va = vld1q_u32(a.as_ptr().add(i));
            let vb = vld1q_u32(b.as_ptr().add(i));
            vst1q_u32(c.as_mut_ptr().add(i), mont_mul_x4(va, vb, q_vec, q_inv_vec));
            i += 4;
        }
    }
}
