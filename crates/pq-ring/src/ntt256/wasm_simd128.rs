//! `wasm32` `simd128` (`i32x4`) negacyclic NTT kernel ($N = 256$, $q < 2^{31}$).

use core::arch::wasm32::*;

use super::{N256, PrimeNtt256Table};

const VECS: usize = N256 / 4; // 64 v128 lanes

#[inline(always)]
unsafe fn add_mod_x4(a: v128, b: v128, q: v128) -> v128 {
    let s = i32x4_add(a, b);
    u32x4_min(s, i32x4_sub(s, q))
}

#[inline(always)]
unsafe fn sub_mod_x4(a: v128, b: v128, q: v128) -> v128 {
    let d = i32x4_sub(a, b);
    u32x4_min(d, i32x4_add(d, q))
}

#[inline(always)]
unsafe fn mul_shoup_x4(a: v128, w: v128, w_shoup: v128, q: v128) -> v128 {
    let lo = u64x2_extmul_low_u32x4(a, w_shoup);
    let hi = u64x2_extmul_high_u32x4(a, w_shoup);
    let q_approx = i32x4_shuffle::<1, 3, 5, 7>(lo, hi);
    let t = i32x4_mul(a, w);
    let p = i32x4_mul(q_approx, q);
    let res = i32x4_sub(t, p);
    u32x4_min(res, i32x4_sub(res, q))
}

#[inline(always)]
unsafe fn mont_mul_x4(a: v128, b: v128, q: v128, q_inv_neg: v128) -> v128 {
    let t_lo = u64x2_extmul_low_u32x4(a, b);
    let t_hi = u64x2_extmul_high_u32x4(a, b);
    let m = i32x4_mul(i32x4_mul(a, b), q_inv_neg);
    let mq_lo = u64x2_extmul_low_u32x4(m, q);
    let mq_hi = u64x2_extmul_high_u32x4(m, q);
    let sum_lo = i64x2_add(t_lo, mq_lo);
    let sum_hi = i64x2_add(t_hi, mq_hi);
    let u = i32x4_shuffle::<1, 3, 5, 7>(sum_lo, sum_hi);
    u32x4_min(u, i32x4_sub(u, q))
}

#[target_feature(enable = "simd128")]
pub unsafe fn ntt_forward(a: &mut [u32; N256], table: &PrimeNtt256Table) {
    unsafe {
        let q_vec = u32x4_splat(table.q);
        let ptr = a.as_mut_ptr() as *mut v128;

        let mut k = 1usize;
        let mut len = 128usize;
        while len >= 4 {
            let step_v = len / 4;
            let mut start_v = 0usize;
            while start_v < VECS {
                let z = u32x4_splat(table.zetas[k]);
                let zs = u32x4_splat(table.zetas_shoup[k]);
                k += 1;
                let mut j = start_v;
                while j < start_v + step_v {
                    let u = v128_load(ptr.add(j));
                    let v = v128_load(ptr.add(j + step_v));
                    let t = mul_shoup_x4(v, z, zs, q_vec);
                    v128_store(ptr.add(j), add_mod_x4(u, t, q_vec));
                    v128_store(ptr.add(j + step_v), sub_mod_x4(u, t, q_vec));
                    j += 1;
                }
                start_v += 2 * step_v;
            }
            len >>= 1;
        }

        // len == 2: k = 64..128
        let mut v_idx = 0usize;
        while v_idx < VECS {
            let x = v128_load(ptr.add(v_idx));
            let y = v128_load(ptr.add(v_idx + 1));
            let z0 = table.zetas[k];
            let z1 = table.zetas[k + 1];
            let zs0 = table.zetas_shoup[k];
            let zs1 = table.zetas_shoup[k + 1];
            k += 2;
            let w = u32x4(z0, z0, z1, z1);
            let ws = u32x4(zs0, zs0, zs1, zs1);
            let lo = i32x4_shuffle::<0, 1, 4, 5>(x, y);
            let hi = i32x4_shuffle::<2, 3, 6, 7>(x, y);
            let t = mul_shoup_x4(hi, w, ws, q_vec);
            let out_lo = add_mod_x4(lo, t, q_vec);
            let out_hi = sub_mod_x4(lo, t, q_vec);
            v128_store(ptr.add(v_idx), i32x4_shuffle::<0, 1, 4, 5>(out_lo, out_hi));
            v128_store(
                ptr.add(v_idx + 1),
                i32x4_shuffle::<2, 3, 6, 7>(out_lo, out_hi),
            );
            v_idx += 2;
        }

        // len == 1: k = 128..256
        v_idx = 0;
        while v_idx < VECS {
            let x = v128_load(ptr.add(v_idx));
            let y = v128_load(ptr.add(v_idx + 1));
            let w = u32x4(
                table.zetas[k],
                table.zetas[k + 1],
                table.zetas[k + 2],
                table.zetas[k + 3],
            );
            let ws = u32x4(
                table.zetas_shoup[k],
                table.zetas_shoup[k + 1],
                table.zetas_shoup[k + 2],
                table.zetas_shoup[k + 3],
            );
            k += 4;
            let even = i32x4_shuffle::<0, 2, 4, 6>(x, y);
            let odd = i32x4_shuffle::<1, 3, 5, 7>(x, y);
            let t = mul_shoup_x4(odd, w, ws, q_vec);
            let out_even = add_mod_x4(even, t, q_vec);
            let out_odd = sub_mod_x4(even, t, q_vec);
            v128_store(
                ptr.add(v_idx),
                i32x4_shuffle::<0, 4, 1, 5>(out_even, out_odd),
            );
            v128_store(
                ptr.add(v_idx + 1),
                i32x4_shuffle::<2, 6, 3, 7>(out_even, out_odd),
            );
            v_idx += 2;
        }
    }
}

#[target_feature(enable = "simd128")]
unsafe fn ntt_inverse_with_scale(
    a: &mut [u32; N256],
    table: &PrimeNtt256Table,
    scale_val: u32,
    scale_shoup_val: u32,
) {
    unsafe {
        let q_vec = u32x4_splat(table.q);
        let ptr = a.as_mut_ptr() as *mut v128;

        let mut idx = 0usize;

        // len == 1
        let mut v_idx = 0usize;
        while v_idx < VECS {
            let x = v128_load(ptr.add(v_idx));
            let y = v128_load(ptr.add(v_idx + 1));
            let w = u32x4(
                table.gs_inv_zetas[idx],
                table.gs_inv_zetas[idx + 1],
                table.gs_inv_zetas[idx + 2],
                table.gs_inv_zetas[idx + 3],
            );
            let ws = u32x4(
                table.gs_inv_shoup[idx],
                table.gs_inv_shoup[idx + 1],
                table.gs_inv_shoup[idx + 2],
                table.gs_inv_shoup[idx + 3],
            );
            idx += 4;
            let even = i32x4_shuffle::<0, 2, 4, 6>(x, y);
            let odd = i32x4_shuffle::<1, 3, 5, 7>(x, y);
            let out_even = add_mod_x4(even, odd, q_vec);
            let diff = sub_mod_x4(even, odd, q_vec);
            let out_odd = mul_shoup_x4(diff, w, ws, q_vec);
            v128_store(
                ptr.add(v_idx),
                i32x4_shuffle::<0, 4, 1, 5>(out_even, out_odd),
            );
            v128_store(
                ptr.add(v_idx + 1),
                i32x4_shuffle::<2, 6, 3, 7>(out_even, out_odd),
            );
            v_idx += 2;
        }

        // len == 2
        v_idx = 0;
        while v_idx < VECS {
            let x = v128_load(ptr.add(v_idx));
            let y = v128_load(ptr.add(v_idx + 1));
            let z0 = table.gs_inv_zetas[idx];
            let z1 = table.gs_inv_zetas[idx + 1];
            let zs0 = table.gs_inv_shoup[idx];
            let zs1 = table.gs_inv_shoup[idx + 1];
            idx += 2;
            let w = u32x4(z0, z0, z1, z1);
            let ws = u32x4(zs0, zs0, zs1, zs1);
            let lo = i32x4_shuffle::<0, 1, 4, 5>(x, y);
            let hi = i32x4_shuffle::<2, 3, 6, 7>(x, y);
            let out_lo = add_mod_x4(lo, hi, q_vec);
            let diff = sub_mod_x4(lo, hi, q_vec);
            let out_hi = mul_shoup_x4(diff, w, ws, q_vec);
            v128_store(ptr.add(v_idx), i32x4_shuffle::<0, 1, 4, 5>(out_lo, out_hi));
            v128_store(
                ptr.add(v_idx + 1),
                i32x4_shuffle::<2, 3, 6, 7>(out_lo, out_hi),
            );
            v_idx += 2;
        }

        // len = 4..=128
        let mut len = 4usize;
        while len <= 128 {
            let step_v = len / 4;
            let mut start_v = 0usize;
            while start_v < VECS {
                let w = u32x4_splat(table.gs_inv_zetas[idx]);
                let ws = u32x4_splat(table.gs_inv_shoup[idx]);
                idx += 1;
                let mut j = start_v;
                while j < start_v + step_v {
                    let u = v128_load(ptr.add(j));
                    let v = v128_load(ptr.add(j + step_v));
                    v128_store(ptr.add(j), add_mod_x4(u, v, q_vec));
                    let diff = sub_mod_x4(u, v, q_vec);
                    v128_store(ptr.add(j + step_v), mul_shoup_x4(diff, w, ws, q_vec));
                    j += 1;
                }
                start_v += 2 * step_v;
            }
            len <<= 1;
        }

        let scale = u32x4_splat(scale_val);
        let scale_s = u32x4_splat(scale_shoup_val);
        let mut i = 0usize;
        while i < VECS {
            let v = v128_load(ptr.add(i));
            v128_store(ptr.add(i), mul_shoup_x4(v, scale, scale_s, q_vec));
            i += 1;
        }
    }
}

#[target_feature(enable = "simd128")]
pub unsafe fn ntt_inverse_mont(a: &mut [u32; N256], table: &PrimeNtt256Table) {
    unsafe { ntt_inverse_with_scale(a, table, table.n_inv_mont, table.n_inv_mont_shoup) }
}

#[target_feature(enable = "simd128")]
pub unsafe fn ntt_inverse_plain(a: &mut [u32; N256], table: &PrimeNtt256Table) {
    unsafe { ntt_inverse_with_scale(a, table, table.n_inv, table.n_inv_shoup) }
}

#[target_feature(enable = "simd128")]
pub unsafe fn pointwise_mont_mul(
    c: &mut [u32; N256],
    a: &[u32; N256],
    b: &[u32; N256],
    table: &PrimeNtt256Table,
) {
    unsafe {
        let q_vec = u32x4_splat(table.q);
        let q_inv_vec = u32x4_splat(table.q_inv_neg);
        let pa = a.as_ptr() as *const v128;
        let pb = b.as_ptr() as *const v128;
        let pc = c.as_mut_ptr() as *mut v128;
        let mut i = 0usize;
        while i < VECS {
            let va = v128_load(pa.add(i));
            let vb = v128_load(pb.add(i));
            v128_store(pc.add(i), mont_mul_x4(va, vb, q_vec, q_inv_vec));
            i += 1;
        }
    }
}
