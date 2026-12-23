//! `pq-wire`: Canonical `no_std` (`alloc`) wire formats (`<= 65 KiB` typical with Golomb-Rice
//! `k = 15` coding on `z_s`, `K1 = 4`, `K2 = 4`, `m_s = 32` rings / `8,192` scalars),
//! `A_ring` binary Ring-SIS pre-hash, 4-permutation `SHAKE256` client Fiat-Shamir,
//! `Fold255` challenge bijection, `Poseidon2-Q64` (`t=24, rate=20`), Stage-B public batch
//! digest `D_pub`, and `DUMMY_NOOP_PUB` constants.
//!
//! Zero server dependencies.

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod poseidon2;
pub mod shake256;

use alloc::vec;
use alloc::vec::Vec;
use pq_ring::{Fp64, Fp64Ext2, MODULUS, RING_DIM_256};
use serde::{Deserialize, Serialize};

use crate::shake256::Shake256;

pub const PROTOCOL_VERSION: u8 = 1;
pub const BATCH_SIZE: usize = 65_536;
pub const PUBLIC_INPUTS_BYTES: usize = 168;

pub const FLAG_ZS_RAW: u8 = 0x01;
pub const MAX_CLIENT_PROOF_BYTES: usize = 81_920; // 80 KiB hard ceiling (~64.2 KiB typical)

// Client FS, A_ring, and Stage-B public digest domain separation tags
pub const DOMAIN_FS: &[u8; 16] = b"FLUXE-PQ-FS-V3\0\0";
pub const DOMAIN_ARING: &[u8] = b"FLUXE-PQ-ARING-V3";
pub const DOMAIN_PUB: &[u8; 16] = b"FLUXE-PQ-PUB-V3\0";

pub const H_U_COEFFS: usize = 28; // 28 Fp64 = 224 B (162.445b PQ SIS)
pub const H_U_BYTES: usize = H_U_COEFFS * 8; // 224 B
pub const H_FOLD_COEFFS: usize = 4; // 4 Fp64 = 32 B
pub const H_FOLD_BYTES: usize = H_FOLD_COEFFS * 8; // 32 B
pub const FS_MSG_BYTES: usize = 16 + PUBLIC_INPUTS_BYTES + H_U_BYTES + H_FOLD_BYTES; // 440 B -> 4 Keccak perms

pub const ARING_BASE_LEN: usize = 65_536;
pub const U_LABEL_COEFFS: usize = 512; // 2 * 256
pub const U_LABEL_BITS: usize = 45; // L = 2^45
pub const U_LABEL_CHUNKS: usize = 90; // 512 * 45 / 256 = 90 chunks of 256 bits

// Structural sizes
pub const K1: usize = 4;
pub const K2: usize = 4;
pub const M_S_RINGS: usize = 32;
pub const M_S_SCALARS: usize = M_S_RINGS * RING_DIM_256; // 8,192
pub const B_ZS: i64 = 250_000;
pub const B_Z0: i64 = 31;

// Wire field sizes
pub const CLIENT_HEADER_BYTES: usize = 16;
pub const CLIENT_DIGESTS_BYTES: usize = 560;
pub const CLIENT_T1_COEFFS: usize = K1 * 512; // 2,048 Fp64 = 16,384 B
pub const CLIENT_R1_ROW_ROUNDS: usize = 17;
pub const CLIENT_R1_COL_ROUNDS: usize = 17;
pub const CLIENT_P1_COEFFS: usize = K1 * 64 - 1; // 255 Ext2 = 4,080 B
pub const CLIENT_U2_COEFFS: usize = K2 * 512; // 2,048 Fp64 = 16,384 B
pub const CLIENT_R2_ROUNDS: usize = 15;
pub const CLIENT_P2_COEFFS: usize = K2 * 64 - 1; // 255 Ext2 = 4,080 B
pub const CLIENT_PS_REST_COEFFS: usize = 255; // 255 Ext2 = 4,080 B
pub const CLIENT_Z0_PACKED_BYTES: usize = 256 * 6 / 8; // 192 B

pub const CLIENT_ZS_RAW_BYTES: usize = M_S_SCALARS * 19 / 8; // 19,456 B
pub const CLIENT_ZS_SIGNS_BYTES: usize = M_S_SCALARS / 8; // 1,024 B
pub const CLIENT_ZS_LO15_BYTES: usize = M_S_SCALARS * 15 / 8; // 15,360 B
pub const CLIENT_ZS_MIN_GR_BYTES: usize =
    CLIENT_ZS_SIGNS_BYTES + CLIENT_ZS_LO15_BYTES + (M_S_SCALARS / 8); // 17,408 B
pub const CLIENT_MAX_HINTS_BYTES: usize = 128;

pub const CLIENT_FIXED_BYTES: usize = CLIENT_HEADER_BYTES
    + CLIENT_DIGESTS_BYTES
    + CLIENT_T1_COEFFS * 8
    + (CLIENT_R1_ROW_ROUNDS * 3 + 3) * 16
    + (CLIENT_R1_COL_ROUNDS * 2 + 1) * 16
    + CLIENT_P1_COEFFS * 16
    + CLIENT_U2_COEFFS * 8
    + (CLIENT_R2_ROUNDS * 2 + 1) * 16
    + CLIENT_P2_COEFFS * 16
    + CLIENT_PS_REST_COEFFS * 16
    + CLIENT_Z0_PACKED_BYTES
    + 2 // u16 z_s_coded_len
    + 2; // u16 hints_len -> 47,700 B

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum WireError {
    InvalidLength,
    NonCanonicalFieldElement,
    NonZeroPadding,
    UnsupportedVersion,
    ProofTooLarge,
}

/// Public inputs for a 2-in-2-out Fluxe PQ shielded spend (`168` canonical bytes).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct PublicInputs {
    pub merkle_root: [u8; 32],
    pub nullifier_0: [u8; 32],
    pub nullifier_1: [u8; 32],
    pub out_commitment_0: [u8; 32],
    pub out_commitment_1: [u8; 32],
    pub fee: u64,
}

/// Canonical `DUMMY_NOOP_PUB` used to deterministically replace malformed or empty
/// slots in Stage-A (`fluxe-stage-a-prover`).
pub const DUMMY_NOOP_PUB: PublicInputs = PublicInputs {
    merkle_root: [0u8; 32],
    nullifier_0: [
        0x71, 0x0e, 0x9b, 0x52, 0x3c, 0x84, 0x1a, 0x6f, 0xd0, 0x4b, 0x2e, 0x93, 0x58, 0xc7, 0x11,
        0x8a, 0x44, 0x29, 0xe6, 0x05, 0x7d, 0xb2, 0x39, 0xf1, 0x6c, 0x80, 0x54, 0xa3, 0x1e, 0x97,
        0x2b, 0x00,
    ],
    nullifier_1: [
        0x71, 0x0e, 0x9b, 0x52, 0x3c, 0x84, 0x1a, 0x6f, 0xd0, 0x4b, 0x2e, 0x93, 0x58, 0xc7, 0x11,
        0x8a, 0x44, 0x29, 0xe6, 0x05, 0x7d, 0xb2, 0x39, 0xf1, 0x6c, 0x80, 0x54, 0xa3, 0x1e, 0x97,
        0x2b, 0x01,
    ],
    out_commitment_0: [
        0x9a, 0x55, 0xc2, 0x18, 0x4e, 0x73, 0xb0, 0x2d, 0x61, 0x8f, 0x04, 0xd9, 0x37, 0x6e, 0xa2,
        0x5c, 0x88, 0x14, 0x3b, 0xf0, 0x69, 0xc5, 0x20, 0x7a, 0xe1, 0x48, 0x93, 0x0d, 0xb6, 0x52,
        0x7f, 0x00,
    ],
    out_commitment_1: [
        0x9a, 0x55, 0xc2, 0x18, 0x4e, 0x73, 0xb0, 0x2d, 0x61, 0x8f, 0x04, 0xd9, 0x37, 0x6e, 0xa2,
        0x5c, 0x88, 0x14, 0x3b, 0xf0, 0x69, 0xc5, 0x20, 0x7a, 0xe1, 0x48, 0x93, 0x0d, 0xb6, 0x52,
        0x7f, 0x01,
    ],
    fee: 0,
};

impl PublicInputs {
    pub fn to_bytes(&self) -> [u8; PUBLIC_INPUTS_BYTES] {
        let mut out = [0u8; PUBLIC_INPUTS_BYTES];
        out[0..32].copy_from_slice(&self.merkle_root);
        out[32..64].copy_from_slice(&self.nullifier_0);
        out[64..96].copy_from_slice(&self.nullifier_1);
        out[96..128].copy_from_slice(&self.out_commitment_0);
        out[128..160].copy_from_slice(&self.out_commitment_1);
        out[160..168].copy_from_slice(&self.fee.to_le_bytes());
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, WireError> {
        if bytes.len() != PUBLIC_INPUTS_BYTES {
            return Err(WireError::InvalidLength);
        }
        let mut merkle_root = [0u8; 32];
        let mut nullifier_0 = [0u8; 32];
        let mut nullifier_1 = [0u8; 32];
        let mut out_commitment_0 = [0u8; 32];
        let mut out_commitment_1 = [0u8; 32];
        merkle_root.copy_from_slice(&bytes[0..32]);
        nullifier_0.copy_from_slice(&bytes[32..64]);
        nullifier_1.copy_from_slice(&bytes[64..96]);
        out_commitment_0.copy_from_slice(&bytes[96..128]);
        out_commitment_1.copy_from_slice(&bytes[128..160]);
        let fee = u64::from_le_bytes(bytes[160..168].try_into().unwrap());
        Ok(Self {
            merkle_root,
            nullifier_0,
            nullifier_1,
            out_commitment_0,
            out_commitment_1,
            fee,
        })
    }
}

/// Deterministic constant-time bijection `Fold255(seed: [u8; 32]) -> [u8; 256]` onto $\mathcal{C}_{255}$:
/// $\{ c \in \{0,1\}^{256} : \mathrm{wt}(c) < 128 \} \cup \{ \mathrm{wt}(c) = 128 \land c_{255} = 0 \}$.
#[inline]
pub fn fold255(seed: &[u8; 32]) -> [u8; RING_DIM_256] {
    let mut b = [0u8; RING_DIM_256];
    let mut hw = 0usize;
    let mut k = 0usize;
    while k < RING_DIM_256 {
        let bit = (seed[k >> 3] >> (k & 7)) & 1;
        b[k] = bit;
        hw += bit as usize;
        k += 1;
    }
    let flip = ((hw > 128) | ((hw == 128) & (b[255] == 1))) as u8;
    let mut c = [0u8; RING_DIM_256];
    let mut k = 0usize;
    while k < RING_DIM_256 {
        c[k] = b[k] ^ flip;
        k += 1;
    }
    c
}

/// Verify that `c` is a valid member of $\mathcal{C}_{255}$.
#[inline]
pub fn is_valid_c255(c: &[u8; RING_DIM_256]) -> bool {
    let mut hw = 0usize;
    for &bit in c {
        if bit > 1 {
            return false;
        }
        hw += bit as usize;
    }
    hw < 128 || (hw == 128 && c[255] == 0)
}

/// Structured binary Ring-SIS matrix `A_ring` (`n = 28`, `m = 23,040` bits, `162.445`-bit PQ SIS)
/// backed by a single 65,536-element `Fp64` table (`512 KiB`).
#[derive(Clone, Debug)]
pub struct ARingPrehash {
    pub seed_32b: [u8; 32],
    pub a_base: Vec<Fp64>,
}

impl ARingPrehash {
    pub fn from_seed(seed_32b: [u8; 32]) -> Self {
        let mut h = Shake256::new();
        h.update(DOMAIN_ARING);
        h.update(&seed_32b);
        let mut r = h.finalize_xof();
        let mut raw = vec![0u8; ARING_BASE_LEN * 8];
        r.read(&mut raw);
        let mut a_base = Vec::with_capacity(ARING_BASE_LEN);
        for chunk in raw.chunks_exact(8) {
            a_base.push(Fp64::from_u64(u64::from_le_bytes(chunk.try_into().unwrap())));
        }
        Self { seed_32b, a_base }
    }

    /// Compute `h_U = A_ring * bits(U_i)` (`28` `Fp64` elements).
    pub fn hash_u_labels(&self, u_labels: &[u64; U_LABEL_COEFFS]) -> [Fp64; H_U_COEFFS] {
        let mut chunk_words = [[0u64; 4]; U_LABEL_CHUNKS];
        for ring_idx in 0..2 {
            let u_ring = &u_labels[ring_idx * RING_DIM_256..(ring_idx + 1) * RING_DIM_256];
            for bit_plane in 0..U_LABEL_BITS {
                let s = ring_idx * U_LABEL_BITS + bit_plane;
                for w in 0..4 {
                    let mut mask = 0u64;
                    let base = w * 64;
                    for lane in 0..64 {
                        let bit = (u_ring[base + lane] >> bit_plane) & 1;
                        mask |= bit << lane;
                    }
                    chunk_words[s][w] = mask;
                }
            }
        }

        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { hash_u_labels_avx2(&self.a_base, &chunk_words) };
        }

        let mask_idx = ARING_BASE_LEN - 1;
        let mut out = [Fp64::ZERO; H_U_COEFFS];
        for r in 0..H_U_COEFFS {
            let mut acc = 0u128;
            for s in 0..U_LABEL_CHUNKS {
                let start = ((r * U_LABEL_CHUNKS + s) * RING_DIM_256) & mask_idx;
                let a_slice = &self.a_base[start..start + RING_DIM_256];
                for w in 0..4 {
                    let mut bits = chunk_words[s][w];
                    let base = w * 64;
                    while bits != 0 {
                        let tz = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        acc += a_slice[base + tz].to_u64() as u128;
                    }
                }
            }
            out[r] = Fp64::from_u128(acc);
        }
        out
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn hash_u_labels_avx2(
    a_base: &[Fp64],
    chunk_words: &[[u64; 4]; U_LABEL_CHUNKS],
) -> [Fp64; H_U_COEFFS] {
    use core::arch::x86_64::*;
    const fn make_lut() -> [[u64; 4]; 16] {
        let mut t = [[0u64; 4]; 16];
        let mut n = 0usize;
        while n < 16 {
            let mut j = 0usize;
            while j < 4 {
                t[n][j] = if ((n >> j) & 1) != 0 { u64::MAX } else { 0 };
                j += 1;
            }
            n += 1;
        }
        t
    }
    static LUT: [[u64; 4]; 16] = make_lut();

    unsafe {
        let m32 = _mm256_set1_epi64x(0xFFFF_FFFFi64);
        let mask_idx = ARING_BASE_LEN - 1;
        let mut acc_lo = [_mm256_setzero_si256(); H_U_COEFFS];
        let mut acc_hi = [_mm256_setzero_si256(); H_U_COEFFS];
        let mut blk_masks = [_mm256_setzero_si256(); 10 * 64];

        let mut s_blk = 0usize;
        while s_blk < U_LABEL_CHUNKS {
            for b in 0..10 {
                let s = s_blk + b;
                let dst = &mut blk_masks[b * 64..(b + 1) * 64];
                for w in 0..4 {
                    let word = chunk_words[s][w];
                    for nib in 0..16 {
                        let idx = ((word >> (nib * 4)) & 0xF) as usize;
                        dst[w * 16 + nib] =
                            _mm256_loadu_si256(LUT[idx].as_ptr() as *const __m256i);
                    }
                }
            }
            for r in 0..H_U_COEFFS {
                let mut alo = acc_lo[r];
                let mut ahi = acc_hi[r];
                for b in 0..10 {
                    let s = s_blk + b;
                    let start = ((r * U_LABEL_CHUNKS + s) * RING_DIM_256) & mask_idx;
                    let a_ptr = a_base.as_ptr().add(start) as *const __m256i;
                    let m_ptr = blk_masks.as_ptr().add(b * 64);
                    for c in 0..64 {
                        let av = _mm256_loadu_si256(a_ptr.add(c));
                        let mv = *m_ptr.add(c);
                        let masked = _mm256_and_si256(av, mv);
                        alo = _mm256_add_epi64(alo, _mm256_and_si256(masked, m32));
                        ahi = _mm256_add_epi64(ahi, _mm256_srli_epi64(masked, 32));
                    }
                }
                acc_lo[r] = alo;
                acc_hi[r] = ahi;
            }
            s_blk += 10;
        }

        let mut out = [Fp64::ZERO; H_U_COEFFS];
        for r in 0..H_U_COEFFS {
            let mut t0 = [0u64; 4];
            let mut t1 = [0u64; 4];
            _mm256_storeu_si256(t0.as_mut_ptr() as *mut __m256i, acc_lo[r]);
            _mm256_storeu_si256(t1.as_mut_ptr() as *mut __m256i, acc_hi[r]);
            let h0 = (t0[0] + t0[1] + t0[2] + t0[3]) as u128;
            let h1 = (t1[0] + t1[1] + t1[2] + t1[3]) as u128;
            out[r] = Fp64::from_u128(h0 + (h1 << 32));
        }
        out
    }
}

/// Build the exact `440`-byte client FS message:
/// `DOMAIN_FS [16 B] || pub_i [168 B] || h_U [224 B] || h_fold_i [32 B]`.
pub fn build_fs_message(
    pub_inputs: &PublicInputs,
    h_u: &[Fp64; H_U_COEFFS],
    h_fold: &[Fp64; H_FOLD_COEFFS],
) -> [u8; FS_MSG_BYTES] {
    let mut msg = [0u8; FS_MSG_BYTES];
    msg[0..16].copy_from_slice(DOMAIN_FS);
    msg[16..184].copy_from_slice(&pub_inputs.to_bytes());
    let mut off = 184;
    for &x in h_u {
        msg[off..off + 8].copy_from_slice(&x.to_u64().to_le_bytes());
        off += 8;
    }
    for &x in h_fold {
        msg[off..off + 8].copy_from_slice(&x.to_u64().to_le_bytes());
        off += 8;
    }
    debug_assert_eq!(off, FS_MSG_BYTES);
    msg
}

/// Derive `(seed_c, c_i in C_255)` via exact 4-permutation `SHAKE256`.
pub fn derive_fs_challenge(
    pub_inputs: &PublicInputs,
    h_u: &[Fp64; H_U_COEFFS],
    h_fold: &[Fp64; H_FOLD_COEFFS],
) -> ([u8; 32], [u8; RING_DIM_256]) {
    let msg = build_fs_message(pub_inputs, h_u, h_fold);
    let seed_c = Shake256::digest::<32>(&msg);
    let c_i = fold255(&seed_c);
    (seed_c, c_i)
}

/// Compute Stage-B public batch digest `D_pub` (`32 B`):
/// `SHAKE256(DOMAIN_PUB || N (u64 LE) || pub_0 || ... || pub_{N-1})`.
pub fn compute_d_pub(pubs: &[PublicInputs]) -> [u8; 32] {
    let mut h = Shake256::new();
    h.update(DOMAIN_PUB);
    h.update(&(pubs.len() as u64).to_le_bytes());
    for p in pubs {
        h.update(&p.to_bytes());
    }
    let mut out = [0u8; 32];
    h.finalize_xof().read(&mut out);
    out
}

/// Canonical encoding of `z_s` (`8,192` signed scalars in `[-250_000, 250_000]`):
/// - Golomb-Rice `k = 15`: `signs (1,024 B) || lo15 (15,360 B) || unary_q (LSB-first, 0-padded)`,
/// - Falls back to `FLAG_ZS_RAW` (exact `19,456 B`, 19-bit biased `+ 250_000`) if GR reaches `19,456 B`.
pub fn encode_zs(z_s: &[i64]) -> Result<(u8, Vec<u8>), WireError> {
    if z_s.len() != M_S_SCALARS {
        return Err(WireError::InvalidLength);
    }
    let mut signs = vec![0u8; CLIENT_ZS_SIGNS_BYTES];
    let mut lo15 = vec![0u8; CLIENT_ZS_LO15_BYTES];
    let mut unary = Vec::with_capacity(M_S_SCALARS / 4);

    let mut lo_bit_pos = 0usize;
    let mut u_byte = 0u8;
    let mut u_bit = 0u8;

    for (j, &val) in z_s.iter().enumerate() {
        if val < -B_ZS || val > B_ZS {
            return Err(WireError::InvalidLength);
        }
        let abs = val.unsigned_abs();
        if val < 0 {
            signs[j >> 3] |= 1u8 << (j & 7);
        }
        let low = abs & 0x7FFF;
        for b in 0..15 {
            if (low >> b) & 1 != 0 {
                lo15[lo_bit_pos >> 3] |= 1u8 << (lo_bit_pos & 7);
            }
            lo_bit_pos += 1;
        }
        let q = (abs >> 15) as u8;
        for _ in 0..q {
            u_byte |= 1u8 << u_bit;
            u_bit += 1;
            if u_bit == 8 {
                unary.push(u_byte);
                u_byte = 0;
                u_bit = 0;
            }
        }
        // terminating 0-bit
        u_bit += 1;
        if u_bit == 8 {
            unary.push(u_byte);
            u_byte = 0;
            u_bit = 0;
        }
    }
    if u_bit > 0 {
        unary.push(u_byte);
    }

    let gr_len = CLIENT_ZS_SIGNS_BYTES + CLIENT_ZS_LO15_BYTES + unary.len();
    if gr_len < CLIENT_ZS_RAW_BYTES {
        let mut out = Vec::with_capacity(gr_len);
        out.extend_from_slice(&signs);
        out.extend_from_slice(&lo15);
        out.extend_from_slice(&unary);
        Ok((0u8, out))
    } else {
        Ok((FLAG_ZS_RAW, encode_zs_raw(z_s)?))
    }
}

/// Raw canonical 19-bit shifted encoding (`z_s + 250_000 in [0, 500_000]`), `19,456 B`.
pub fn encode_zs_raw(z_s: &[i64]) -> Result<Vec<u8>, WireError> {
    if z_s.len() != M_S_SCALARS {
        return Err(WireError::InvalidLength);
    }
    let mut out = vec![0u8; CLIENT_ZS_RAW_BYTES];
    let mut bit_pos = 0usize;
    for &val in z_s {
        if val < -B_ZS || val > B_ZS {
            return Err(WireError::InvalidLength);
        }
        let u = (val + B_ZS) as u64;
        for b in 0..19 {
            if (u >> b) & 1 != 0 {
                out[bit_pos >> 3] |= 1u8 << (bit_pos & 7);
            }
            bit_pos += 1;
        }
    }
    Ok(out)
}

/// Strict canonical decoding of `z_s` (`8,192` scalars in `[-250_000, 250_000]`).
///
/// Rejects:
/// - unknown flag bits (`flags & !FLAG_ZS_RAW != 0`),
/// - length mismatch (`> 19,456 B` or `< 17,408 B` for GR, `!= 19,456 B` for raw),
/// - `-0` (`sign == 1 && abs == 0`),
/// - overlong unary quotients (`q > 7`),
/// - `|z_s[j]| > 250_000`,
/// - non-zero padding bits in final unary byte or extra trailing bytes.
pub fn decode_zs(flags: u8, coded: &[u8]) -> Result<Vec<i64>, WireError> {
    if (flags & !FLAG_ZS_RAW) != 0 {
        return Err(WireError::InvalidLength);
    }
    if (flags & FLAG_ZS_RAW) != 0 {
        if coded.len() != CLIENT_ZS_RAW_BYTES {
            return Err(WireError::InvalidLength);
        }
        let mut out = Vec::with_capacity(M_S_SCALARS);
        let mut bit_pos = 0usize;
        let last_safe = M_S_SCALARS - 2;
        for j in 0..M_S_SCALARS {
            let byte_idx = bit_pos >> 3;
            let shift = bit_pos & 7;
            let raw_u32 = if j < last_safe {
                u32::from_le_bytes([
                    coded[byte_idx],
                    coded[byte_idx + 1],
                    coded[byte_idx + 2],
                    coded[byte_idx + 3],
                ])
            } else {
                let mut b = [0u8; 4];
                let rem = (coded.len() - byte_idx).min(4);
                b[..rem].copy_from_slice(&coded[byte_idx..byte_idx + rem]);
                u32::from_le_bytes(b)
            };
            let u = ((raw_u32 >> shift) & 0x7_FFFF) as u64;
            bit_pos += 19;
            if u > (2 * B_ZS) as u64 {
                return Err(WireError::InvalidLength);
            }
            out.push(u as i64 - B_ZS);
        }
        return Ok(out);
    }

    if coded.len() < CLIENT_ZS_MIN_GR_BYTES || coded.len() >= CLIENT_ZS_RAW_BYTES {
        return Err(WireError::InvalidLength);
    }
    let signs = &coded[0..CLIENT_ZS_SIGNS_BYTES];
    let lo15 = &coded[CLIENT_ZS_SIGNS_BYTES..CLIENT_ZS_SIGNS_BYTES + CLIENT_ZS_LO15_BYTES];
    let unary = &coded[CLIENT_ZS_SIGNS_BYTES + CLIENT_ZS_LO15_BYTES..];

    let mut out = Vec::with_capacity(M_S_SCALARS);
    let mut lo_bit_pos = 0usize;
    let mut u_byte_idx = 0usize;
    let mut u_buf = 0u64;
    let mut u_bits_left = 0u32;
    let lo_fast_end = M_S_SCALARS - 2;

    for j in 0..M_S_SCALARS {
        while u_bits_left < 8 && u_byte_idx < unary.len() {
            u_buf |= (unary[u_byte_idx] as u64) << u_bits_left;
            u_bits_left += 8;
            u_byte_idx += 1;
        }
        if u_bits_left == 0 {
            return Err(WireError::InvalidLength);
        }
        let q = u_buf.trailing_ones();
        if q > 7 || q + 1 > u_bits_left {
            return Err(WireError::InvalidLength);
        }
        u_buf >>= q + 1;
        u_bits_left -= q + 1;

        let lo_byte = lo_bit_pos >> 3;
        let lo_shift = lo_bit_pos & 7;
        let lo_word = if j < lo_fast_end {
            u32::from_le_bytes([
                lo15[lo_byte],
                lo15[lo_byte + 1],
                lo15[lo_byte + 2],
                lo15[lo_byte + 3],
            ])
        } else {
            let mut b = [0u8; 4];
            let rem = (lo15.len() - lo_byte).min(4);
            b[..rem].copy_from_slice(&lo15[lo_byte..lo_byte + rem]);
            u32::from_le_bytes(b)
        };
        let low = (lo_word >> lo_shift) & 0x7FFF;
        lo_bit_pos += 15;

        let abs = (q << 15) | low;
        if abs > B_ZS as u32 {
            return Err(WireError::InvalidLength);
        }
        let sign = (signs[j >> 3] >> (j & 7)) & 1;
        if abs == 0 && sign != 0 {
            return Err(WireError::InvalidLength);
        }
        let signed = if sign != 0 { -(abs as i64) } else { abs as i64 };
        out.push(signed);
    }

    // Reject non-zero trailing padding bits and any trailing bytes beyond the final byte
    if u_byte_idx != unary.len() || u_bits_left >= 8 || u_buf != 0 {
        return Err(WireError::InvalidLength);
    }

    Ok(out)
}

/// Canonical `ClientPqProof` wire envelope (`PROTOCOL_VERSION = 1`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ClientPqProof {
    pub version: u8,
    pub flags: u8,
    pub reserved: [u8; 14],
    pub digests_bytes: [u8; CLIENT_DIGESTS_BYTES],
    pub t1: Vec<Fp64>,
    pub r1_row_sc: Vec<[Fp64Ext2; 3]>,
    pub r1_row_evals: [Fp64Ext2; 3],
    pub r1_col_sc: Vec<[Fp64Ext2; 2]>,
    pub r1_col_w_eval: Fp64Ext2,
    pub p1_coeffs: Vec<Fp64Ext2>,
    pub u2: Vec<Fp64>,
    pub r2_sc: Vec<[Fp64Ext2; 2]>,
    pub r2_w_eval: Fp64Ext2,
    pub p2_coeffs: Vec<Fp64Ext2>,
    pub p_s_rest: Vec<Fp64Ext2>,
    pub z_0_packed: [u8; CLIENT_Z0_PACKED_BYTES],
    pub z_s_coded: Vec<u8>,
    pub u_hints: Vec<u8>,
}

impl ClientPqProof {
    pub fn to_bytes(&self) -> Result<Vec<u8>, WireError> {
        if self.version != PROTOCOL_VERSION {
            return Err(WireError::UnsupportedVersion);
        }
        if (self.flags & !FLAG_ZS_RAW) != 0 || self.reserved != [0u8; 14] {
            return Err(WireError::NonZeroPadding);
        }
        if self.t1.len() != CLIENT_T1_COEFFS
            || self.r1_row_sc.len() != CLIENT_R1_ROW_ROUNDS
            || self.r1_col_sc.len() != CLIENT_R1_COL_ROUNDS
            || self.p1_coeffs.len() != CLIENT_P1_COEFFS
            || self.u2.len() != CLIENT_U2_COEFFS
            || self.r2_sc.len() != CLIENT_R2_ROUNDS
            || self.p2_coeffs.len() != CLIENT_P2_COEFFS
            || self.p_s_rest.len() != CLIENT_PS_REST_COEFFS
            || self.u_hints.len() > CLIENT_MAX_HINTS_BYTES
        {
            return Err(WireError::InvalidLength);
        }
        // Validate z_s_coded canonicality
        let _ = decode_zs(self.flags, &self.z_s_coded)?;

        let total = CLIENT_FIXED_BYTES + self.z_s_coded.len() + self.u_hints.len();
        if total > MAX_CLIENT_PROOF_BYTES {
            return Err(WireError::ProofTooLarge);
        }
        let mut out = Vec::with_capacity(total);
        out.push(self.version);
        out.push(self.flags);
        out.extend_from_slice(&self.reserved);
        out.extend_from_slice(&self.digests_bytes);
        for x in &self.t1 {
            out.extend_from_slice(&x.to_u64().to_le_bytes());
        }
        for [c0, c2, c3] in &self.r1_row_sc {
            for c in [c0, c2, c3] {
                out.extend_from_slice(&c.c0.to_u64().to_le_bytes());
                out.extend_from_slice(&c.c1.to_u64().to_le_bytes());
            }
        }
        for c in &self.r1_row_evals {
            out.extend_from_slice(&c.c0.to_u64().to_le_bytes());
            out.extend_from_slice(&c.c1.to_u64().to_le_bytes());
        }
        for [c0, c2] in &self.r1_col_sc {
            for c in [c0, c2] {
                out.extend_from_slice(&c.c0.to_u64().to_le_bytes());
                out.extend_from_slice(&c.c1.to_u64().to_le_bytes());
            }
        }
        out.extend_from_slice(&self.r1_col_w_eval.c0.to_u64().to_le_bytes());
        out.extend_from_slice(&self.r1_col_w_eval.c1.to_u64().to_le_bytes());
        for c in &self.p1_coeffs {
            out.extend_from_slice(&c.c0.to_u64().to_le_bytes());
            out.extend_from_slice(&c.c1.to_u64().to_le_bytes());
        }
        for x in &self.u2 {
            out.extend_from_slice(&x.to_u64().to_le_bytes());
        }
        for [c0, c2] in &self.r2_sc {
            for c in [c0, c2] {
                out.extend_from_slice(&c.c0.to_u64().to_le_bytes());
                out.extend_from_slice(&c.c1.to_u64().to_le_bytes());
            }
        }
        out.extend_from_slice(&self.r2_w_eval.c0.to_u64().to_le_bytes());
        out.extend_from_slice(&self.r2_w_eval.c1.to_u64().to_le_bytes());
        for c in &self.p2_coeffs {
            out.extend_from_slice(&c.c0.to_u64().to_le_bytes());
            out.extend_from_slice(&c.c1.to_u64().to_le_bytes());
        }
        for c in &self.p_s_rest {
            out.extend_from_slice(&c.c0.to_u64().to_le_bytes());
            out.extend_from_slice(&c.c1.to_u64().to_le_bytes());
        }
        out.extend_from_slice(&self.z_0_packed);
        out.extend_from_slice(&(self.z_s_coded.len() as u16).to_le_bytes());
        out.extend_from_slice(&(self.u_hints.len() as u16).to_le_bytes());
        out.extend_from_slice(&self.z_s_coded);
        out.extend_from_slice(&self.u_hints);
        Ok(out)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, WireError> {
        if bytes.len() < CLIENT_FIXED_BYTES || bytes.len() > MAX_CLIENT_PROOF_BYTES {
            return Err(WireError::InvalidLength);
        }
        let version = bytes[0];
        if version != PROTOCOL_VERSION {
            return Err(WireError::UnsupportedVersion);
        }
        let flags = bytes[1];
        if (flags & !FLAG_ZS_RAW) != 0 {
            return Err(WireError::InvalidLength);
        }
        let mut reserved = [0u8; 14];
        reserved.copy_from_slice(&bytes[2..16]);
        if reserved != [0u8; 14] {
            return Err(WireError::NonZeroPadding);
        }
        let mut off = 16usize;

        let read_fp64 = |b: &[u8], off: &mut usize| -> Result<Fp64, WireError> {
            let v = u64::from_le_bytes(b[*off..*off + 8].try_into().unwrap());
            *off += 8;
            if v >= MODULUS {
                return Err(WireError::NonCanonicalFieldElement);
            }
            Ok(Fp64::from_canonical_u64(v))
        };
        let read_ext2 = |b: &[u8], off: &mut usize| -> Result<Fp64Ext2, WireError> {
            let c0 = read_fp64(b, off)?;
            let c1 = read_fp64(b, off)?;
            Ok(Fp64Ext2::new(c0, c1))
        };

        let mut digests_bytes = [0u8; CLIENT_DIGESTS_BYTES];
        digests_bytes.copy_from_slice(&bytes[off..off + CLIENT_DIGESTS_BYTES]);
        for chunk in digests_bytes.chunks_exact(8) {
            if u64::from_le_bytes(chunk.try_into().unwrap()) >= MODULUS {
                return Err(WireError::NonCanonicalFieldElement);
            }
        }
        off += CLIENT_DIGESTS_BYTES;

        let mut t1 = Vec::with_capacity(CLIENT_T1_COEFFS);
        for _ in 0..CLIENT_T1_COEFFS {
            t1.push(read_fp64(bytes, &mut off)?);
        }
        let mut r1_row_sc = Vec::with_capacity(CLIENT_R1_ROW_ROUNDS);
        for _ in 0..CLIENT_R1_ROW_ROUNDS {
            r1_row_sc.push([
                read_ext2(bytes, &mut off)?,
                read_ext2(bytes, &mut off)?,
                read_ext2(bytes, &mut off)?,
            ]);
        }
        let r1_row_evals = [
            read_ext2(bytes, &mut off)?,
            read_ext2(bytes, &mut off)?,
            read_ext2(bytes, &mut off)?,
        ];
        let mut r1_col_sc = Vec::with_capacity(CLIENT_R1_COL_ROUNDS);
        for _ in 0..CLIENT_R1_COL_ROUNDS {
            r1_col_sc.push([read_ext2(bytes, &mut off)?, read_ext2(bytes, &mut off)?]);
        }
        let r1_col_w_eval = read_ext2(bytes, &mut off)?;
        let mut p1_coeffs = Vec::with_capacity(CLIENT_P1_COEFFS);
        for _ in 0..CLIENT_P1_COEFFS {
            p1_coeffs.push(read_ext2(bytes, &mut off)?);
        }
        let mut u2 = Vec::with_capacity(CLIENT_U2_COEFFS);
        for _ in 0..CLIENT_U2_COEFFS {
            u2.push(read_fp64(bytes, &mut off)?);
        }
        let mut r2_sc = Vec::with_capacity(CLIENT_R2_ROUNDS);
        for _ in 0..CLIENT_R2_ROUNDS {
            r2_sc.push([read_ext2(bytes, &mut off)?, read_ext2(bytes, &mut off)?]);
        }
        let r2_w_eval = read_ext2(bytes, &mut off)?;
        let mut p2_coeffs = Vec::with_capacity(CLIENT_P2_COEFFS);
        for _ in 0..CLIENT_P2_COEFFS {
            p2_coeffs.push(read_ext2(bytes, &mut off)?);
        }
        let mut p_s_rest = Vec::with_capacity(CLIENT_PS_REST_COEFFS);
        for _ in 0..CLIENT_PS_REST_COEFFS {
            p_s_rest.push(read_ext2(bytes, &mut off)?);
        }
        let mut z_0_packed = [0u8; CLIENT_Z0_PACKED_BYTES];
        z_0_packed.copy_from_slice(&bytes[off..off + CLIENT_Z0_PACKED_BYTES]);
        off += CLIENT_Z0_PACKED_BYTES;

        let z_s_len = u16::from_le_bytes(bytes[off..off + 2].try_into().unwrap()) as usize;
        off += 2;
        let hints_len = u16::from_le_bytes(bytes[off..off + 2].try_into().unwrap()) as usize;
        off += 2;
        if hints_len > CLIENT_MAX_HINTS_BYTES || off + z_s_len + hints_len != bytes.len() {
            return Err(WireError::InvalidLength);
        }
        let z_s_coded = bytes[off..off + z_s_len].to_vec();
        off += z_s_len;
        let _ = decode_zs(flags, &z_s_coded)?;
        let u_hints = bytes[off..off + hints_len].to_vec();

        Ok(Self {
            version,
            flags,
            reserved,
            digests_bytes,
            t1,
            r1_row_sc,
            r1_row_evals,
            r1_col_sc,
            r1_col_w_eval,
            p1_coeffs,
            u2,
            r2_sc,
            r2_w_eval,
            p2_coeffs,
            p_s_rest,
            z_0_packed,
            z_s_coded,
            u_hints,
        })
    }

    pub fn decode_z_s(&self) -> Result<Vec<i64>, WireError> {
        decode_zs(self.flags, &self.z_s_coded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dummy_noop_pub_roundtrips_cleanly() {
        let bytes = DUMMY_NOOP_PUB.to_bytes();
        assert_eq!(bytes.len(), PUBLIC_INPUTS_BYTES);
        assert_eq!(PublicInputs::from_bytes(&bytes).unwrap(), DUMMY_NOOP_PUB);
    }

    #[test]
    fn fold255_bijection_and_edge_cases() {
        let c0 = fold255(&[0u8; 32]);
        assert!(is_valid_c255(&c0));
        assert_eq!(c0.iter().map(|&x| x as usize).sum::<usize>(), 0);

        let c1 = fold255(&[0xFFu8; 32]);
        assert_eq!(c1, c0);

        let mut s_a = [0u8; 32];
        for slot in s_a.iter_mut().take(16) {
            *slot = 0xFF;
        }
        let mut s_b = [0u8; 32];
        for slot in s_b.iter_mut().skip(16) {
            *slot = 0xFF;
        }
        let ca = fold255(&s_a);
        let cb = fold255(&s_b);
        assert!(is_valid_c255(&ca));
        assert_eq!(ca, cb);
        assert_eq!(ca[255], 0);
        assert_eq!(ca.iter().map(|&x| x as usize).sum::<usize>(), 128);

        for idx in 0u8..64 {
            let s = Shake256::digest::<32>(&[b"FOLD255-TEST".as_slice(), &[idx]].concat());
            let mut s_comp = [0u8; 32];
            for i in 0..32 {
                s_comp[i] = !s[i];
            }
            let c_a = fold255(&s);
            let c_b = fold255(&s_comp);
            assert!(is_valid_c255(&c_a));
            assert_eq!(c_a, c_b);
        }
    }

    #[test]
    fn a_ring_and_4perm_shake256_fs_determinism() {
        let a_ring = ARingPrehash::from_seed([0x42u8; 32]);
        let mut u_labels = [0u64; U_LABEL_COEFFS];
        for i in 0..U_LABEL_COEFFS {
            u_labels[i] =
                ((i as u64).wrapping_mul(0x1234_5678_9ABC)) & ((1u64 << U_LABEL_BITS) - 1);
        }
        let h_u = a_ring.hash_u_labels(&u_labels);
        for r in 0..H_U_COEFFS {
            let mut expected = Fp64::ZERO;
            for ring_idx in 0..2 {
                for bit_plane in 0..U_LABEL_BITS {
                    let s = ring_idx * U_LABEL_BITS + bit_plane;
                    for t in 0..RING_DIM_256 {
                        let bit = (u_labels[ring_idx * RING_DIM_256 + t] >> bit_plane) & 1;
                        if bit != 0 {
                            let idx = ((r * U_LABEL_CHUNKS + s) * RING_DIM_256 + t) % ARING_BASE_LEN;
                            expected = expected.add(a_ring.a_base[idx]);
                        }
                    }
                }
            }
            assert_eq!(h_u[r], expected, "h_U mismatch at row {r}");
        }

        let h_fold = [
            Fp64::from_u64(1),
            Fp64::from_u64(2),
            Fp64::from_u64(3),
            Fp64::from_u64(4),
        ];
        let (seed_c, c_i) = derive_fs_challenge(&DUMMY_NOOP_PUB, &h_u, &h_fold);
        assert!(is_valid_c255(&c_i));
        assert_eq!(fold255(&seed_c), c_i);
        assert_eq!(FS_MSG_BYTES, 440);
    }

    #[test]
    fn zs_gr_k15_roundtrip_and_canonical_rejection() {
        let mut z_s = vec![0i64; M_S_SCALARS];
        for (i, slot) in z_s.iter_mut().enumerate() {
            let v = match i {
                0 => 0,
                1 => 250_000,
                2 => -250_000,
                3 => 32_767,
                4 => -32_768,
                _ => match i % 5 {
                    0 => 0,
                    1 => ((i as i64) * 37) % 30_000,
                    2 => -(((i as i64) * 53) % 30_000),
                    3 => ((i as i64) * 71) % 60_000,
                    _ => -(((i as i64) * 97) % 60_000),
                },
            };
            *slot = v;
        }
        let (flags, coded) = encode_zs(&z_s).unwrap();
        assert_eq!(flags, 0);
        assert!(coded.len() < CLIENT_ZS_RAW_BYTES);
        let decoded = decode_zs(flags, &coded).unwrap();
        assert_eq!(decoded, z_s);

        assert!(decode_zs(0x02, &coded).is_err());

        let mut neg_zero = coded.clone();
        neg_zero[0] |= 0x01;
        assert!(decode_zs(0, &neg_zero).is_err());

        let mut bad_tail = coded.clone();
        let last = bad_tail.len() - 1;
        bad_tail[last] ^= 0x80;
        assert!(decode_zs(0, &bad_tail).is_err());

        let mut trailing_byte = coded.clone();
        trailing_byte.push(0);
        assert!(decode_zs(0, &trailing_byte).is_err());

        let mut overlong = coded.clone();
        overlong[CLIENT_ZS_SIGNS_BYTES + CLIENT_ZS_LO15_BYTES] = 0xFF;
        assert!(decode_zs(0, &overlong).is_err());

        let raw = encode_zs_raw(&z_s).unwrap();
        assert_eq!(decode_zs(FLAG_ZS_RAW, &raw).unwrap(), z_s);
        let mut bad_raw = vec![0xFFu8; CLIENT_ZS_RAW_BYTES];
        assert!(decode_zs(FLAG_ZS_RAW, &bad_raw).is_err());
        bad_raw.push(0);
        assert!(decode_zs(FLAG_ZS_RAW, &bad_raw).is_err());

        let worst = vec![250_000i64; M_S_SCALARS];
        let (wf, wc) = encode_zs(&worst).unwrap();
        assert_eq!(wf, FLAG_ZS_RAW);
        assert_eq!(wc.len(), CLIENT_ZS_RAW_BYTES);
        assert_eq!(decode_zs(wf, &wc).unwrap(), worst);
    }

    #[test]
    fn client_pq_proof_wire_roundtrip_and_tamper() {
        let z_s = vec![123i64; M_S_SCALARS];
        let (flags, z_s_coded) = encode_zs(&z_s).unwrap();
        let proof = ClientPqProof {
            version: PROTOCOL_VERSION,
            flags,
            reserved: [0u8; 14],
            digests_bytes: [0u8; CLIENT_DIGESTS_BYTES],
            t1: vec![Fp64::ONE; CLIENT_T1_COEFFS],
            r1_row_sc: vec![[Fp64Ext2::ZERO; 3]; CLIENT_R1_ROW_ROUNDS],
            r1_row_evals: [Fp64Ext2::ZERO; 3],
            r1_col_sc: vec![[Fp64Ext2::ZERO; 2]; CLIENT_R1_COL_ROUNDS],
            r1_col_w_eval: Fp64Ext2::ZERO,
            p1_coeffs: vec![Fp64Ext2::ZERO; CLIENT_P1_COEFFS],
            u2: vec![Fp64::from_u64(7); CLIENT_U2_COEFFS],
            r2_sc: vec![[Fp64Ext2::ZERO; 2]; CLIENT_R2_ROUNDS],
            r2_w_eval: Fp64Ext2::ZERO,
            p2_coeffs: vec![Fp64Ext2::ZERO; CLIENT_P2_COEFFS],
            p_s_rest: vec![Fp64Ext2::ZERO; CLIENT_PS_REST_COEFFS],
            z_0_packed: [0u8; CLIENT_Z0_PACKED_BYTES],
            z_s_coded,
            u_hints: vec![0u8; 64],
        };
        let bytes = proof.to_bytes().unwrap();
        assert_eq!(
            bytes.len(),
            CLIENT_FIXED_BYTES + proof.z_s_coded.len() + 64
        );
        let decoded = ClientPqProof::from_bytes(&bytes).unwrap();
        assert_eq!(decoded, proof);

        let mut bad_ver = bytes.clone();
        bad_ver[0] = 2;
        assert_eq!(
            ClientPqProof::from_bytes(&bad_ver),
            Err(WireError::UnsupportedVersion)
        );

        let mut bad_fp = bytes.clone();
        bad_fp[16..24].copy_from_slice(&MODULUS.to_le_bytes());
        assert_eq!(
            ClientPqProof::from_bytes(&bad_fp),
            Err(WireError::NonCanonicalFieldElement)
        );

        for pos in [2usize, 15] {
            let mut bad_res = bytes.clone();
            bad_res[pos] ^= 0x01;
            assert_eq!(
                ClientPqProof::from_bytes(&bad_res),
                Err(WireError::NonZeroPadding)
            );
        }
    }
}
