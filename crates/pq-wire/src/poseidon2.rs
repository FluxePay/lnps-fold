//! Standardized `Poseidon2-Q64` algebraic permutation & duplex sponge over $\mathbb{F}_p$ ($p = 2^{64} - 59$).
//!
//! Parameters locked by `PROTOCOL_CONTRACT_V2.md` §2.4:
//! - State width $t = 12$ (`rate = 8`, `capacity = 4` = 256 bits -> 128-bit PQ collision resistance)
//! - S-box: $x \mapsto x^5$ (bijection since $\gcd(p - 1, 5) = 1$)
//! - Rounds: $R_F = 8$ external full rounds (`4` front + `4` back), $R_P = 22$ internal partial rounds
//! - External MDS $M_E$: 3 blocks of $\mathrm{circ}(2, 3, 1, 1)$ + 4-lane block-sum addition (applied initially and after each full round)
//! - Internal $M_I$: $x_j \mapsto d_j x_j + \sum_{k=0}^{11} x_k$ with `d_0..11` from `SHAKE256("FLUXE-PQ-POSEIDON2-Q64-DIAG-V2")`
//! - Round constants from `SHAKE256("FLUXE-PQ-POSEIDON2-Q64-RC-V2")` (`118` canonical `Fp64`).

use pq_ring::{Fp64, Fp64Ext2};

use crate::shake256::Shake256;

pub const POSEIDON2_T: usize = 12;
pub const POSEIDON2_RATE: usize = 8;
pub const POSEIDON2_CAP: usize = 4;
pub const POSEIDON2_RF_HALF: usize = 4;
pub const POSEIDON2_RP: usize = 22;
pub const POSEIDON2_NUM_RC: usize = 2 * POSEIDON2_RF_HALF * POSEIDON2_T + POSEIDON2_RP; // 118

pub const DOMAIN_POSEIDON2_DIAG: &[u8] = b"FLUXE-PQ-POSEIDON2-Q64-DIAG-V2";
pub const DOMAIN_POSEIDON2_RC: &[u8] = b"FLUXE-PQ-POSEIDON2-Q64-RC-V2";

/// Precomputed `Poseidon2-Q64` round constants and internal diagonal matrix.
#[derive(Clone, Debug)]
pub struct Poseidon2Params {
    pub diag: [Fp64; POSEIDON2_T],
    pub rc_front: [[Fp64; POSEIDON2_T]; POSEIDON2_RF_HALF],
    pub rc_partial: [Fp64; POSEIDON2_RP],
    pub rc_back: [[Fp64; POSEIDON2_T]; POSEIDON2_RF_HALF],
}

impl Poseidon2Params {
    /// Deterministic construction from locked `SHAKE256` domain tags.
    pub fn new() -> Self {
        let diag_raw = Shake256::digest::<{ POSEIDON2_T * 8 }>(DOMAIN_POSEIDON2_DIAG);
        let mut diag = [Fp64::ZERO; POSEIDON2_T];
        for i in 0..POSEIDON2_T {
            let v = u64::from_le_bytes(diag_raw[i * 8..(i + 1) * 8].try_into().unwrap());
            diag[i] = Fp64::from_u64(v);
            debug_assert!(diag[i] != Fp64::ZERO);
        }

        let rc_raw = Shake256::digest::<{ POSEIDON2_NUM_RC * 8 }>(DOMAIN_POSEIDON2_RC);
        let mut idx = 0usize;
        let mut next_fp = || {
            let v = u64::from_le_bytes(rc_raw[idx * 8..(idx + 1) * 8].try_into().unwrap());
            idx += 1;
            Fp64::from_u64(v)
        };

        let mut rc_front = [[Fp64::ZERO; POSEIDON2_T]; POSEIDON2_RF_HALF];
        for row in &mut rc_front {
            for slot in row.iter_mut() {
                *slot = next_fp();
            }
        }
        let mut rc_partial = [Fp64::ZERO; POSEIDON2_RP];
        for slot in &mut rc_partial {
            *slot = next_fp();
        }
        let mut rc_back = [[Fp64::ZERO; POSEIDON2_T]; POSEIDON2_RF_HALF];
        for row in &mut rc_back {
            for slot in row.iter_mut() {
                *slot = next_fp();
            }
        }
        debug_assert_eq!(idx, POSEIDON2_NUM_RC);

        Self {
            diag,
            rc_front,
            rc_partial,
            rc_back,
        }
    }
}

impl Default for Poseidon2Params {
    fn default() -> Self {
        Self::new()
    }
}

#[inline(always)]
fn sbox5(x: Fp64) -> Fp64 {
    let x2 = x.mul(x);
    let x4 = x2.mul(x2);
    x4.mul(x)
}

/// Apply standard Poseidon2 4x4 MDS matrix `circ(2, 3, 1, 1)` to a 4-lane block:
/// `y0 = 2 x0 + 3 x1 +   x2 +   x3`
/// `y1 =   x0 + 2 x1 + 3 x2 +   x3`
/// `y2 =   x0 +   x1 + 2 x2 + 3 x3`
/// `y3 = 3 x0 +   x1 +   x2 + 2 x3`
#[inline(always)]
fn apply_m4(x: &mut [Fp64]) {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];
    let sum = x0.add(x1).add(x2).add(x3);
    x[0] = sum.add(x0).add(x1.double());
    x[1] = sum.add(x1).add(x2.double());
    x[2] = sum.add(x2).add(x3.double());
    x[3] = sum.add(x3).add(x0.double());
}

/// External MDS layer $M_E$ on 12 lanes: `M_4` on each 4-lane block + 4-lane block-sum addition.
#[inline]
pub fn apply_external_mds(state: &mut [Fp64; POSEIDON2_T]) {
    apply_m4(&mut state[0..4]);
    apply_m4(&mut state[4..8]);
    apply_m4(&mut state[8..12]);
    for j in 0..4 {
        let s = state[j].add(state[j + 4]).add(state[j + 8]);
        state[j] = state[j].add(s);
        state[j + 4] = state[j + 4].add(s);
        state[j + 8] = state[j + 8].add(s);
    }
}

/// Internal MDS layer $M_I$ on 12 lanes: $x_j \mapsto d_j x_j + \sum_{k=0}^{11} x_k$.
#[inline]
pub fn apply_internal_mds(state: &mut [Fp64; POSEIDON2_T], diag: &[Fp64; POSEIDON2_T]) {
    let mut sum = Fp64::ZERO;
    for &x in state.iter() {
        sum = sum.add(x);
    }
    for j in 0..POSEIDON2_T {
        state[j] = state[j].mul(diag[j]).add(sum);
    }
}

/// In-place `Poseidon2-Q64` permutation (`t=12, R_F=8, R_P=22, x^5`).
pub fn poseidon2_permute(state: &mut [Fp64; POSEIDON2_T], params: &Poseidon2Params) {
    // Initial external linear layer (standard Poseidon2)
    apply_external_mds(state);

    // Front 4 full rounds
    for r in 0..POSEIDON2_RF_HALF {
        let rc = &params.rc_front[r];
        for j in 0..POSEIDON2_T {
            state[j] = sbox5(state[j].add(rc[j]));
        }
        apply_external_mds(state);
    }

    // 22 partial rounds (S-box on lane 0 only)
    for r in 0..POSEIDON2_RP {
        state[0] = sbox5(state[0].add(params.rc_partial[r]));
        apply_internal_mds(state, &params.diag);
    }

    // Back 4 full rounds
    for r in 0..POSEIDON2_RF_HALF {
        let rc = &params.rc_back[r];
        for j in 0..POSEIDON2_T {
            state[j] = sbox5(state[j].add(rc[j]));
        }
        apply_external_mds(state);
    }
}

/// Deterministic duplex sponge over `Poseidon2-Q64` (`rate = 8, capacity = 4`).
///
/// Duplex rule (1-to-1 aligned with Stage-A `Poseidon2-GKR`):
/// - Absorbing adds `Fp64` elements into `state[0..8]`; when `pos == 8`, permutes and resets `pos = 0`.
/// - Transitioning from absorb to squeeze permutes once (if `pos > 0` or `never_permuted`), resets `pos = 0`.
/// - Squeezing reads `state[pos]`; when `pos == 8`, permutes and resets `pos = 0`.
/// - Transitioning from squeeze back to absorb resets `pos = 0` (absorbing into rate lanes on top of the
///   already-permuted state; capacity lanes `8..12` remain untouched).
#[derive(Clone, Debug)]
pub struct Poseidon2Sponge {
    params: Poseidon2Params,
    pub state: [Fp64; POSEIDON2_T],
    pos: usize,
    squeezing: bool,
    pub perm_count: usize,
}

impl Poseidon2Sponge {
    pub fn new_with_params(params: Poseidon2Params, domain: &[u8]) -> Self {
        let mut s = Self {
            params,
            state: [Fp64::ZERO; POSEIDON2_T],
            pos: 0,
            squeezing: false,
            perm_count: 0,
        };
        // Domain-separate capacity lanes 8..12 via SHAKE256(domain)
        let dom_bytes = Shake256::digest::<{ POSEIDON2_CAP * 8 }>(domain);
        for k in 0..POSEIDON2_CAP {
            let v = u64::from_le_bytes(dom_bytes[k * 8..(k + 1) * 8].try_into().unwrap());
            s.state[POSEIDON2_RATE + k] = Fp64::from_u64(v);
        }
        s
    }

    pub fn new(domain: &[u8]) -> Self {
        Self::new_with_params(Poseidon2Params::new(), domain)
    }

    #[inline]
    fn permute(&mut self) {
        poseidon2_permute(&mut self.state, &self.params);
        self.perm_count += 1;
        self.pos = 0;
    }

    #[inline]
    pub fn absorb(&mut self, x: Fp64) {
        if self.squeezing {
            self.pos = 0;
            self.squeezing = false;
        }
        self.state[self.pos] = self.state[self.pos].add(x);
        self.pos += 1;
        if self.pos == POSEIDON2_RATE {
            self.permute();
        }
    }

    pub fn absorb_slice(&mut self, xs: &[Fp64]) {
        for &x in xs {
            self.absorb(x);
        }
    }

    #[inline]
    pub fn absorb_ext2(&mut self, x: Fp64Ext2) {
        self.absorb(x.c0);
        self.absorb(x.c1);
    }

    pub fn absorb_ext2_slice(&mut self, xs: &[Fp64Ext2]) {
        for &x in xs {
            self.absorb_ext2(x);
        }
    }

    /// Absorb an exact multiple of 8 bytes as LE `u64` reduced into `Fp64`.
    pub fn absorb_bytes_u64_le(&mut self, bytes: &[u8]) {
        debug_assert_eq!(bytes.len() % 8, 0);
        for chunk in bytes.chunks_exact(8) {
            let v = u64::from_le_bytes(chunk.try_into().unwrap());
            self.absorb(Fp64::from_u64(v));
        }
    }

    #[inline]
    pub fn squeeze_fp64(&mut self) -> Fp64 {
        if !self.squeezing {
            if self.pos > 0 || self.perm_count == 0 {
                self.permute();
            }
            self.squeezing = true;
        } else if self.pos == POSEIDON2_RATE {
            self.permute();
        }
        let out = self.state[self.pos];
        self.pos += 1;
        out
    }

    #[inline]
    pub fn squeeze_ext2(&mut self) -> Fp64Ext2 {
        let c0 = self.squeeze_fp64();
        let c1 = self.squeeze_fp64();
        Fp64Ext2::new(c0, c1)
    }

    pub fn squeeze_ext2_vec(&mut self, n: usize) -> alloc::vec::Vec<Fp64Ext2> {
        let mut out = alloc::vec::Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.squeeze_ext2());
        }
        out
    }

    /// Squeeze 4 `Fp64` elements (`32 B` digest, e.g. `h_fold_i`).
    pub fn squeeze_digest_4(&mut self) -> [Fp64; 4] {
        [
            self.squeeze_fp64(),
            self.squeeze_fp64(),
            self.squeeze_fp64(),
            self.squeeze_fp64(),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poseidon2_q64_invertible_sbox_and_distinct_diag_and_determinism() {
        let params = Poseidon2Params::new();
        // Verify all diag entries are nonzero and pairwise distinct
        for i in 0..POSEIDON2_T {
            assert_ne!(params.diag[i], Fp64::ZERO);
            for j in (i + 1)..POSEIDON2_T {
                assert_ne!(params.diag[i], params.diag[j]);
            }
        }
        // Verify x -> x^5 is a bijection on F_p: gcd(p - 1, 5) == 1
        assert_eq!((pq_ring::MODULUS - 1) % 5, 1);

        // Verify permutation determinism & diffusion
        let mut s1 = [Fp64::ZERO; POSEIDON2_T];
        let mut s2 = [Fp64::ZERO; POSEIDON2_T];
        s2[0] = Fp64::ONE;
        poseidon2_permute(&mut s1, &params);
        poseidon2_permute(&mut s2, &params);
        for j in 0..POSEIDON2_T {
            assert_ne!(s1[j], Fp64::ZERO);
            assert_ne!(s1[j], s2[j]);
        }

        // Verify sponge absorb/squeeze determinism
        let mut sp1 = Poseidon2Sponge::new(b"FLUXE-PQ-FOLD-V2");
        let mut sp2 = Poseidon2Sponge::new(b"FLUXE-PQ-FOLD-V2");
        for i in 0..25u64 {
            sp1.absorb(Fp64::from_u64(i * 17 + 3));
            sp2.absorb(Fp64::from_u64(i * 17 + 3));
        }
        assert_eq!(sp1.squeeze_digest_4(), sp2.squeeze_digest_4());
    }

    #[test]
    fn poseidon2_v3_t24_mi_invertible_symmetric_and_determinism() {
        let params = Poseidon2V3Params::new();
        // 1. d_j != 0 and pairwise distinct
        for i in 0..POSEIDON2_V3_T {
            assert_ne!(params.diag[i], Fp64::ZERO);
            for j in (i + 1)..POSEIDON2_V3_T {
                assert_ne!(params.diag[i], params.diag[j]);
            }
        }

        // 2. 1 + sum_{j=0}^{23} d_j^{-1} != 0 mod p (Sherman-Morrison invertibility of diag(d) + J)
        let mut inv_sum = Fp64::ONE;
        for i in 0..POSEIDON2_V3_T {
            inv_sum = inv_sum.add(params.diag[i].inv().unwrap());
        }
        assert_ne!(inv_sum, Fp64::ZERO);

        // 3. Verify M_I^T = M_I (symmetry via bilinear form: <M_I x, y> == <x, M_I y>)
        let mut x = [Fp64::ZERO; POSEIDON2_V3_T];
        let mut y = [Fp64::ZERO; POSEIDON2_V3_T];
        for i in 0..POSEIDON2_V3_T {
            x[i] = Fp64::from_u64((i as u64) * 31 + 7);
            y[i] = Fp64::from_u64((i as u64) * 53 + 11);
        }
        let mut mi_x = x;
        apply_internal_mds_v3(&mut mi_x, &params.diag);
        let mut mi_y = y;
        apply_internal_mds_v3(&mut mi_y, &params.diag);
        let mut lhs = Fp64::ZERO;
        let mut rhs = Fp64::ZERO;
        for i in 0..POSEIDON2_V3_T {
            lhs = lhs.add(mi_x[i].mul(y[i]));
            rhs = rhs.add(x[i].mul(mi_y[i]));
        }
        assert_eq!(lhs, rhs);

        // 4. Verify permutation determinism & diffusion
        let mut s1 = [Fp64::ZERO; POSEIDON2_V3_T];
        let mut s2 = [Fp64::ZERO; POSEIDON2_V3_T];
        s2[0] = Fp64::ONE;
        poseidon2_v3_permute(&mut s1, &params);
        poseidon2_v3_permute(&mut s2, &params);
        for j in 0..POSEIDON2_V3_T {
            assert_ne!(s1[j], Fp64::ZERO);
            assert_ne!(s1[j], s2[j]);
        }

        // 5. Verify V3 sponge absorb/squeeze determinism across multiple rate-20 blocks
        let mut sp1 = Poseidon2V3Sponge::new(b"FLUXE-PQ-P2-V3-T24");
        let mut sp2 = Poseidon2V3Sponge::new(b"FLUXE-PQ-P2-V3-T24");
        for i in 0..45u64 {
            sp1.absorb(Fp64::from_u64(i * 19 + 5));
            sp2.absorb(Fp64::from_u64(i * 19 + 5));
        }
        assert_eq!(sp1.perm_count, 2); // 45 / 20 = 2 full rate blocks absorbed
        assert_eq!(sp1.squeeze_digest_4(), sp2.squeeze_digest_4());
        assert_eq!(sp1.perm_count, 3); // transition absorb->squeeze flushed partial 5 elements
    }
}

// =============================================================================
// Poseidon2-Q64 V3 (t = 24, rate = 20, cap = 4)
// =============================================================================

pub const POSEIDON2_V3_T: usize = 24;
pub const POSEIDON2_V3_RATE: usize = 20;
pub const POSEIDON2_V3_CAP: usize = 4;
pub const POSEIDON2_V3_RF_HALF: usize = 4;
pub const POSEIDON2_V3_RP: usize = 22;
pub const POSEIDON2_V3_NUM_RC: usize = 2 * POSEIDON2_V3_RF_HALF * POSEIDON2_V3_T + POSEIDON2_V3_RP; // 214

pub const DOMAIN_POSEIDON2_V3_DIAG: &[u8] = b"FLUXE-PQ-P2-V3-T24-DIAG";
pub const DOMAIN_POSEIDON2_V3_RC: &[u8] = b"FLUXE-PQ-P2-V3-T24-RC";

/// Precomputed `Poseidon2-Q64 V3` round constants and internal diagonal matrix (`t = 24`).
#[derive(Clone, Debug)]
pub struct Poseidon2V3Params {
    pub diag: [Fp64; POSEIDON2_V3_T],
    pub rc_front: [[Fp64; POSEIDON2_V3_T]; POSEIDON2_V3_RF_HALF],
    pub rc_partial: [Fp64; POSEIDON2_V3_RP],
    pub rc_back: [[Fp64; POSEIDON2_V3_T]; POSEIDON2_V3_RF_HALF],
}

impl Poseidon2V3Params {
    /// Deterministic construction from locked V3 `SHAKE256` domain tags.
    pub fn new() -> Self {
        let diag_raw = Shake256::digest::<{ POSEIDON2_V3_T * 8 }>(DOMAIN_POSEIDON2_V3_DIAG);
        let mut diag = [Fp64::ZERO; POSEIDON2_V3_T];
        for i in 0..POSEIDON2_V3_T {
            let v = u64::from_le_bytes(diag_raw[i * 8..(i + 1) * 8].try_into().unwrap());
            diag[i] = Fp64::from_u64(v);
            debug_assert!(diag[i] != Fp64::ZERO);
        }

        let rc_raw = Shake256::digest::<{ POSEIDON2_V3_NUM_RC * 8 }>(DOMAIN_POSEIDON2_V3_RC);
        let mut idx = 0usize;
        let mut next_fp = || {
            let v = u64::from_le_bytes(rc_raw[idx * 8..(idx + 1) * 8].try_into().unwrap());
            idx += 1;
            Fp64::from_u64(v)
        };

        let mut rc_front = [[Fp64::ZERO; POSEIDON2_V3_T]; POSEIDON2_V3_RF_HALF];
        for row in &mut rc_front {
            for slot in row.iter_mut() {
                *slot = next_fp();
            }
        }
        let mut rc_partial = [Fp64::ZERO; POSEIDON2_V3_RP];
        for slot in &mut rc_partial {
            *slot = next_fp();
        }
        let mut rc_back = [[Fp64::ZERO; POSEIDON2_V3_T]; POSEIDON2_V3_RF_HALF];
        for row in &mut rc_back {
            for slot in row.iter_mut() {
                *slot = next_fp();
            }
        }
        debug_assert_eq!(idx, POSEIDON2_V3_NUM_RC);

        Self {
            diag,
            rc_front,
            rc_partial,
            rc_back,
        }
    }
}

impl Default for Poseidon2V3Params {
    fn default() -> Self {
        Self::new()
    }
}

/// External MDS layer $M_E = (I + J_6)(I_6 \otimes M_4)$ on 24 lanes.
#[inline]
pub fn apply_external_mds_v3(state: &mut [Fp64; POSEIDON2_V3_T]) {
    for b in 0..6 {
        let base = b * 4;
        apply_m4(&mut state[base..base + 4]);
    }
    for j in 0..4 {
        let s = (state[j].to_u64() as u128)
            + (state[j + 4].to_u64() as u128)
            + (state[j + 8].to_u64() as u128)
            + (state[j + 12].to_u64() as u128)
            + (state[j + 16].to_u64() as u128)
            + (state[j + 20].to_u64() as u128);
        let sf = Fp64::from_u128(s);
        for b in 0..6 {
            state[j + b * 4] = state[j + b * 4].add(sf);
        }
    }
}

/// Internal MDS layer $M_I$ on 24 lanes: $x_j \mapsto d_j x_j + \sum_{k=0}^{23} x_k$.
#[inline]
pub fn apply_internal_mds_v3(state: &mut [Fp64; POSEIDON2_V3_T], diag: &[Fp64; POSEIDON2_V3_T]) {
    let mut sum = 0u128;
    for &x in state.iter() {
        sum += x.to_u64() as u128;
    }
    let sf = Fp64::from_u128(sum);
    for j in 0..POSEIDON2_V3_T {
        state[j] = state[j].mul(diag[j]).add(sf);
    }
}

/// In-place `Poseidon2-Q64 V3` permutation (`t=24, R_F=8, R_P=22, x^5`).
pub fn poseidon2_v3_permute(state: &mut [Fp64; POSEIDON2_V3_T], params: &Poseidon2V3Params) {
    apply_external_mds_v3(state);

    for r in 0..POSEIDON2_V3_RF_HALF {
        let rc = &params.rc_front[r];
        for j in 0..POSEIDON2_V3_T {
            state[j] = sbox5(state[j].add(rc[j]));
        }
        apply_external_mds_v3(state);
    }

    for r in 0..POSEIDON2_V3_RP {
        state[0] = sbox5(state[0].add(params.rc_partial[r]));
        apply_internal_mds_v3(state, &params.diag);
    }

    for r in 0..POSEIDON2_V3_RF_HALF {
        let rc = &params.rc_back[r];
        for j in 0..POSEIDON2_V3_T {
            state[j] = sbox5(state[j].add(rc[j]));
        }
        apply_external_mds_v3(state);
    }
}

/// Deterministic duplex sponge over `Poseidon2-Q64 V3` (`t = 24, rate = 20, capacity = 4`).
#[derive(Clone, Debug)]
pub struct Poseidon2V3Sponge {
    params: Poseidon2V3Params,
    pub state: [Fp64; POSEIDON2_V3_T],
    pos: usize,
    squeezing: bool,
    pub perm_count: usize,
}

impl Poseidon2V3Sponge {
    pub fn new_with_params(params: Poseidon2V3Params, domain: &[u8]) -> Self {
        let mut s = Self {
            params,
            state: [Fp64::ZERO; POSEIDON2_V3_T],
            pos: 0,
            squeezing: false,
            perm_count: 0,
        };
        // Domain-separate capacity lanes 20..24 via SHAKE256(domain)
        let dom_bytes = Shake256::digest::<{ POSEIDON2_V3_CAP * 8 }>(domain);
        for k in 0..POSEIDON2_V3_CAP {
            let v = u64::from_le_bytes(dom_bytes[k * 8..(k + 1) * 8].try_into().unwrap());
            s.state[POSEIDON2_V3_RATE + k] = Fp64::from_u64(v);
        }
        s
    }

    pub fn new(domain: &[u8]) -> Self {
        Self::new_with_params(Poseidon2V3Params::new(), domain)
    }

    #[inline]
    fn permute(&mut self) {
        poseidon2_v3_permute(&mut self.state, &self.params);
        self.perm_count += 1;
        self.pos = 0;
    }

    #[inline]
    pub fn absorb(&mut self, x: Fp64) {
        if self.squeezing {
            self.pos = 0;
            self.squeezing = false;
        }
        self.state[self.pos] = self.state[self.pos].add(x);
        self.pos += 1;
        if self.pos == POSEIDON2_V3_RATE {
            self.permute();
        }
    }

    pub fn absorb_slice(&mut self, xs: &[Fp64]) {
        for &x in xs {
            self.absorb(x);
        }
    }

    #[inline]
    pub fn absorb_ext2(&mut self, x: Fp64Ext2) {
        self.absorb(x.c0);
        self.absorb(x.c1);
    }

    pub fn absorb_ext2_slice(&mut self, xs: &[Fp64Ext2]) {
        for &x in xs {
            self.absorb_ext2(x);
        }
    }

    pub fn absorb_bytes_u64_le(&mut self, bytes: &[u8]) {
        debug_assert_eq!(bytes.len() % 8, 0);
        for chunk in bytes.chunks_exact(8) {
            let v = u64::from_le_bytes(chunk.try_into().unwrap());
            self.absorb(Fp64::from_u64(v));
        }
    }

    #[inline]
    pub fn squeeze_fp64(&mut self) -> Fp64 {
        if !self.squeezing {
            if self.pos > 0 || self.perm_count == 0 {
                self.permute();
            }
            self.squeezing = true;
        } else if self.pos == POSEIDON2_V3_RATE {
            self.permute();
        }
        let out = self.state[self.pos];
        self.pos += 1;
        out
    }

    #[inline]
    pub fn squeeze_ext2(&mut self) -> Fp64Ext2 {
        let c0 = self.squeeze_fp64();
        let c1 = self.squeeze_fp64();
        Fp64Ext2::new(c0, c1)
    }

    pub fn squeeze_ext2_vec(&mut self, n: usize) -> alloc::vec::Vec<Fp64Ext2> {
        let mut out = alloc::vec::Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.squeeze_ext2());
        }
        out
    }

    pub fn squeeze_digest_4(&mut self) -> [Fp64; 4] {
        [
            self.squeeze_fp64(),
            self.squeeze_fp64(),
            self.squeeze_fp64(),
            self.squeeze_fp64(),
        ]
    }
}
