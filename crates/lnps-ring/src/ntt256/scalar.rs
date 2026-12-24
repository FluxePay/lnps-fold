//! Portable constant-time scalar negacyclic NTT kernel ($N = 256$, $q < 2^{31}$).

use super::{N256, PrimeNtt256Table};
#[inline(always)]
pub const fn add_mod(a: u32, b: u32, q: u32) -> u32 {
    let s = a.wrapping_add(b);
    let (d, borrow) = s.overflowing_sub(q);
    let mask = 0u32.wrapping_sub(borrow as u32);
    (s & mask) | (d & !mask)
}

#[inline(always)]
pub const fn sub_mod(a: u32, b: u32, q: u32) -> u32 {
    let (d, borrow) = a.overflowing_sub(b);
    let mask = 0u32.wrapping_sub(borrow as u32);
    d.wrapping_add(q & mask)
}

#[inline(always)]
pub const fn mul_shoup(a: u32, w: u32, w_shoup: u32, q: u32) -> u32 {
    let q_approx = (((a as u64) * (w_shoup as u64)) >> 32) as u32;
    let res = a.wrapping_mul(w).wrapping_sub(q_approx.wrapping_mul(q));
    let (d, borrow) = res.overflowing_sub(q);
    let mask = 0u32.wrapping_sub(borrow as u32);
    (res & mask) | (d & !mask)
}

#[inline(always)]
pub const fn mont_mul(a: u32, b: u32, q: u32, q_inv_neg: u32) -> u32 {
    let t = (a as u64) * (b as u64);
    let m = (t as u32).wrapping_mul(q_inv_neg);
    let u = ((t + (m as u64) * (q as u64)) >> 32) as u32;
    let (d, borrow) = u.overflowing_sub(q);
    let mask = 0u32.wrapping_sub(borrow as u32);
    (u & mask) | (d & !mask)
}

pub fn ntt_forward(a: &mut [u32; N256], table: &PrimeNtt256Table) {
    let q = table.q;
    let mut k = 1usize;
    let mut len = 128usize;
    while len >= 1 {
        let mut start = 0usize;
        while start < N256 {
            let z = table.zetas[k];
            let zs = table.zetas_shoup[k];
            k += 1;
            let mut j = start;
            while j < start + len {
                let t = mul_shoup(a[j + len], z, zs, q);
                a[j + len] = sub_mod(a[j], t, q);
                a[j] = add_mod(a[j], t, q);
                j += 1;
            }
            start += 2 * len;
        }
        len >>= 1;
    }
}

pub fn ntt_inverse_with_scale(
    a: &mut [u32; N256],
    table: &PrimeNtt256Table,
    scale: u32,
    scale_shoup: u32,
) {
    let q = table.q;
    let mut idx = 0usize;
    let mut len = 1usize;
    while len <= 128 {
        let mut start = 0usize;
        while start < N256 {
            let zi = table.gs_inv_zetas[idx];
            let zis = table.gs_inv_shoup[idx];
            idx += 1;
            let mut j = start;
            while j < start + len {
                let t = a[j];
                let u = a[j + len];
                a[j] = add_mod(t, u, q);
                let diff = sub_mod(t, u, q);
                a[j + len] = mul_shoup(diff, zi, zis, q);
                j += 1;
            }
            start += 2 * len;
        }
        len <<= 1;
    }
    let mut j = 0;
    while j < N256 {
        a[j] = mul_shoup(a[j], scale, scale_shoup, q);
        j += 1;
    }
}

#[inline]
pub fn ntt_inverse_mont(a: &mut [u32; N256], table: &PrimeNtt256Table) {
    ntt_inverse_with_scale(a, table, table.n_inv_mont, table.n_inv_mont_shoup);
}

#[inline]
pub fn ntt_inverse_plain(a: &mut [u32; N256], table: &PrimeNtt256Table) {
    ntt_inverse_with_scale(a, table, table.n_inv, table.n_inv_shoup);
}

pub fn pointwise_mont_mul(
    c: &mut [u32; N256],
    a: &[u32; N256],
    b: &[u32; N256],
    table: &PrimeNtt256Table,
) {
    let q = table.q;
    let q_inv_neg = table.q_inv_neg;
    let mut i = 0;
    while i < N256 {
        c[i] = mont_mul(a[i], b[i], q, q_inv_neg);
        i += 1;
    }
}
