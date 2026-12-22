//! Pretzel-style quantized commitment labels, `u_i = 2^d u_{1,i} + u_{0,i}` truncation,
//! branchless `UseHint`, and compact local-hint coding over $\mathbb{F}_p$ ($p = 2^{64} - 59$).
//!
//! All primitives are `no_std` + `alloc` and branchless in the secret-dependent path.

extern crate alloc;

use alloc::vec::Vec;
use pq_ring::{Fp64, MODULUS};

/// Centered power-of-two rounding mod $p = 2^{64} - 59$:
/// splits canonical $u \in [0, p)$ into $(u_1, u_0)$ such that:
/// - $2^d u_1 + u_0 \equiv u \pmod p$
/// - $u_0 \in (-2^{d-1}, 2^{d-1}]$
/// - $u_1 \in [0, 2^{64 - d})$ (fits in exact `64 - d` bits; zero overflow bit!).
#[inline]
pub fn power2_round(u: Fp64, d: u32) -> (u64, i64) {
    debug_assert!((8..=56).contains(&d));
    let u_val = u.to_u64() as u128;
    let half = 1u128 << (d - 1);
    let max_u1 = 1u128 << (64 - d);
    let u1_raw = (u_val + half - 1) >> d;
    if u1_raw == max_u1 {
        // Wrap to u1 = 0, u0 = u - p in [-half + 60, -1]
        (0u64, (u_val as i128 - MODULUS as i128) as i64)
    } else {
        let u0 = (u_val as i128) - ((u1_raw << d) as i128);
        (u1_raw as u64, u0 as i64)
    }
}

/// Reconstruct $2^d u_1 \bmod p$ from truncated `u_1 < 2^{64 - d}`.
#[inline]
pub fn expand_u1(u1: u64, d: u32) -> Fp64 {
    debug_assert!((8..=56).contains(&d));
    debug_assert!(u1 < (1u64 << (64 - d)));
    Fp64::from_u128((u1 as u128) << d)
}

/// Uniform quantizer over $[0, p)$ into $L_Q = 2^{b_Q}$ cells of width $W = 2^{64 - b_Q}$
/// (with the final cell `[p - (W - 59), p)` having width `W - 59`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct QuantizerParams {
    /// Number of high bits kept as commitment label `U in [0, 2^{label_bits})`.
    pub label_bits: u32,
}

impl QuantizerParams {
    #[inline]
    pub const fn new(label_bits: u32) -> Self {
        Self { label_bits }
    }

    #[inline]
    pub const fn shift(&self) -> u32 {
        64 - self.label_bits
    }

    #[inline]
    pub const fn num_labels(&self) -> u64 {
        1u64 << self.label_bits
    }

    #[inline]
    pub const fn label_mask(&self) -> u64 {
        (1u64 << self.label_bits) - 1
    }

    #[inline]
    pub const fn cell_width(&self) -> u64 {
        1u64 << self.shift()
    }

    /// Cell label $Q(x) = \lfloor x / 2^{64 - b_Q} \rfloor \in [0, 2^{b_Q})$.
    /// Zero divisions, zero branches, exact bit-slice of canonical $x \in [0, p)$.
    #[inline(always)]
    pub const fn q_label(&self, x: Fp64) -> u64 {
        x.to_u64() >> self.shift()
    }

    /// Canonical cell center $C(U) \in [0, p)$ for label $U \in [0, 2^{b_Q})$.
    #[inline(always)]
    pub const fn center(&self, label: u64) -> Fp64 {
        let shift = self.shift();
        let half = 1u64 << (shift - 1);
        let c = (label << shift) + half;
        // For label = 2^{b_Q} - 1, c = 2^{64} - half < 2^{64} - 59 = p whenever shift >= 7
        Fp64::from_canonical_u64(c)
    }

    /// Signed distance mod $p$ in $(-p/2, p/2]$ between `a` and `b`.
    #[inline(always)]
    pub fn center_diff_mod_p(a: Fp64, b: Fp64) -> i64 {
        a.sub(b).to_centered_i64()
    }

    /// Compute local hint $h = (U_{\text{target}} - Q(x_{\text{pub}})) \bmod 2^{b_Q}$
    /// centered into $\{-1, 0, +1\}$. Returns `None` if $|h| > 1$.
    #[inline]
    pub fn make_hint(&self, target_label: u64, x_pub: Fp64) -> Option<i8> {
        let mask = self.label_mask();
        let base_label = self.q_label(x_pub);
        let diff = target_label.wrapping_sub(base_label) & mask;
        if diff == 0 {
            Some(0)
        } else if diff == 1 {
            Some(1)
        } else if diff == mask {
            Some(-1)
        } else {
            None
        }
    }

    /// Branchless `UseHint`: recovers $U = (Q(x_{\text{pub}}) + h) \bmod 2^{b_Q}$
    /// for $h \in \{-1, 0, +1\}$ with zero data-dependent branches.
    #[inline(always)]
    pub const fn use_hint_branchless(&self, x_pub: Fp64, hint: i8) -> u64 {
        let base = self.q_label(x_pub);
        base.wrapping_add(hint as i64 as u64) & self.label_mask()
    }

    /// Reconstruct residual $r_e = \text{center}_p(C(U) - x_{\text{pub}})$.
    #[inline(always)]
    pub fn recover_residual(&self, label: u64, x_pub: Fp64) -> i64 {
        Self::center_diff_mod_p(self.center(label), x_pub)
    }
}

/// Compact prefix-free coding for ternary hints $h \in \{-1, 0, +1\}$:
/// - `0`  -> bit `0` (1 bit)
/// - `+1` -> bits `1, 0` (2 bits)
/// - `-1` -> bits `1, 1` (2 bits)
///
/// Achieves `1 + p(h != 0)` bits/coeff (~1.3 b/coeff = ~83 B for 512 coeffs).
pub fn encode_ternary_hints(hints: &[i8]) -> Vec<u8> {
    let mut out = Vec::with_capacity((hints.len() * 2).div_ceil(8));
    let mut cur = 0u8;
    let mut bits = 0u8;
    let mut push_bit = |b: u8| {
        cur |= (b & 1) << bits;
        bits += 1;
        if bits == 8 {
            out.push(cur);
            cur = 0;
            bits = 0;
        }
    };
    for &h in hints {
        match h {
            0 => push_bit(0),
            1 => {
                push_bit(1);
                push_bit(0);
            }
            -1 => {
                push_bit(1);
                push_bit(1);
            }
            _ => unreachable!("hint must be in {{-1, 0, +1}}"),
        }
    }
    if bits > 0 {
        out.push(cur);
    }
    out
}

/// Canonical decoder for ternary hints (`encode_ternary_hints`), rejecting trailing non-zero padding
/// or truncated/overlong streams.
pub fn decode_ternary_hints(bytes: &[u8], expected_len: usize) -> Option<Vec<i8>> {
    let mut out = Vec::with_capacity(expected_len);
    let mut byte_pos = 0usize;
    let mut bit_pos = 0u8;
    for _ in 0..expected_len {
        if byte_pos >= bytes.len() {
            return None;
        }
        let b0 = (bytes[byte_pos] >> bit_pos) & 1;
        bit_pos += 1;
        if bit_pos == 8 {
            bit_pos = 0;
            byte_pos += 1;
        }
        if b0 == 0 {
            out.push(0);
        } else {
            if byte_pos >= bytes.len() {
                return None;
            }
            let b1 = (bytes[byte_pos] >> bit_pos) & 1;
            bit_pos += 1;
            if bit_pos == 8 {
                bit_pos = 0;
                byte_pos += 1;
            }
            out.push(if b1 == 0 { 1 } else { -1 });
        }
    }
    // Enforce canonical zero padding in trailing bits and exact byte length
    if bit_pos != 0 {
        if byte_pos >= bytes.len() {
            return None;
        }
        if (bytes[byte_pos] >> bit_pos) != 0 {
            return None;
        }
        byte_pos += 1;
    }
    if byte_pos != bytes.len() {
        return None;
    }
    Some(out)
}

/// Bit-pack `u1` truncated commitment coefficients (`64 - d` bits each) LSB-first.
pub fn pack_u1_coeffs(u1s: &[u64], bits_per_coeff: u32) -> Vec<u8> {
    let total_bits = u1s.len() * (bits_per_coeff as usize);
    let mut out = alloc::vec![0u8; total_bits.div_ceil(8)];
    let mut bit_cursor = 0usize;
    for &val in u1s {
        debug_assert!(bits_per_coeff == 64 || val < (1u64 << bits_per_coeff));
        for b in 0..(bits_per_coeff as usize) {
            if ((val >> b) & 1) != 0 {
                out[bit_cursor >> 3] |= 1u8 << (bit_cursor & 7);
            }
            bit_cursor += 1;
        }
    }
    out
}

/// Unpack `expected_len` `u1` coefficients (`bits_per_coeff` bits each), rejecting non-zero padding.
pub fn unpack_u1_coeffs(bytes: &[u8], expected_len: usize, bits_per_coeff: u32) -> Option<Vec<u64>> {
    let total_bits = expected_len * (bits_per_coeff as usize);
    if bytes.len() != total_bits.div_ceil(8) {
        return None;
    }
    let mut out = Vec::with_capacity(expected_len);
    let mut bit_cursor = 0usize;
    for _ in 0..expected_len {
        let mut v = 0u64;
        for b in 0..(bits_per_coeff as usize) {
            let bit = ((bytes[bit_cursor >> 3] >> (bit_cursor & 7)) & 1) as u64;
            v |= bit << b;
            bit_cursor += 1;
        }
        out.push(v);
    }
    // Enforce trailing padding bits are zero
    while bit_cursor < bytes.len() * 8 {
        if ((bytes[bit_cursor >> 3] >> (bit_cursor & 7)) & 1) != 0 {
            return None;
        }
        bit_cursor += 1;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha20Rng;

    #[test]
    fn power2_round_exact_mod_p_including_boundaries() {
        let mut rng = ChaCha20Rng::seed_from_u64(0x5032_524F_554E_4431);
        for d in [16u32, 24, 28, 32, 40] {
            let half = 1i64 << (d - 1);
            let max_u1 = 1u64 << (64 - d);
            let edges = [
                0u64,
                1,
                (half as u64) - 1,
                half as u64,
                (half as u64) + 1,
                MODULUS - (half as u64) - 1,
                MODULUS - (half as u64),
                MODULUS - (half as u64) + 1,
                MODULUS - 2,
                MODULUS - 1,
            ];
            for &raw in &edges {
                let u = Fp64::from_canonical_u64(raw);
                let (u1, u0) = power2_round(u, d);
                assert!(u1 < max_u1);
                assert!(u0 > -half && u0 <= half, "d={d} raw={raw} u0={u0}");
                let recon = expand_u1(u1, d).add(Fp64::from_i64(u0));
                assert_eq!(recon, u, "d={d} raw={raw}");
            }
            for _ in 0..5000 {
                let u = Fp64::from_u64(rng.r#gen());
                let (u1, u0) = power2_round(u, d);
                assert!(u1 < max_u1);
                assert!(u0 > -half && u0 <= half);
                assert_eq!(expand_u1(u1, d).add(Fp64::from_i64(u0)), u);
            }
        }
    }

    #[test]
    fn quantize_make_use_hint_and_codec_roundtrip() {
        let mut rng = ChaCha20Rng::seed_from_u64(0x5155_414E_545F_4849);
        let q = QuantizerParams::new(28); // 2^28 labels, cell width 2^36
        let max_delta = (q.cell_width() / 8) as i64; // <= W/8 => hint always in {-1, 0, +1}, ~25% nonzero

        let mut hints = Vec::with_capacity(512);
        let mut nonzeros = 0usize;
        for _ in 0..512 {
            let t = Fp64::from_u64(rng.r#gen());
            let delta = rng.gen_range(-max_delta..=max_delta);
            let x_pub = t.sub(Fp64::from_i64(delta));
            let label = q.q_label(t);
            let h = q.make_hint(label, x_pub).expect("delta < W/2 must produce valid hint");
            if h != 0 {
                nonzeros += 1;
            }
            assert_eq!(q.use_hint_branchless(x_pub, h), label);
            let r_e = q.recover_residual(label, x_pub);
            assert!(r_e.unsigned_abs() <= (q.cell_width() / 2) + (max_delta as u64) + 64);
            hints.push(h);
        }

        let enc = encode_ternary_hints(&hints);
        let dec = decode_ternary_hints(&enc, 512).unwrap();
        assert_eq!(dec, hints);
        let bits_per_coeff = (enc.len() * 8) as f64 / 512.0;
        std::println!(
            "Quantized hint test (512 coeffs, nonzeros={nonzeros}): encoded={} B ({bits_per_coeff:.2} b/coeff)",
            enc.len()
        );
        assert!(enc.len() <= 105, "hint size {} B too large", enc.len());

        // Pack/unpack u1 roundtrip (e.g. 512 coeffs * 36 bits = 2,304 B)
        let u1s: Vec<u64> = (0..512).map(|_| rng.gen_range(0..(1u64 << 36))).collect();
        let packed = pack_u1_coeffs(&u1s, 36);
        assert_eq!(packed.len(), 512 * 36 / 8);
        assert_eq!(unpack_u1_coeffs(&packed, 512, 36).unwrap(), u1s);
    }
}
