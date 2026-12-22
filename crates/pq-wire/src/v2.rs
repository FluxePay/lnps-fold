//! Wave-2 (`PROTOCOL_VERSION = 2`) canonical wire formats, `Fold255` challenge bijection,
//! structured binary Ring-SIS `A_ring` pre-hash (`h_U`), 4-permutation `SHAKE256` client FS,
//! and Stage-B public batch digest `D_pub` (`PROTOCOL_CONTRACT_V2.md`).

use alloc::vec;
use alloc::vec::Vec;
use pq_ring::{Fp64, Fp64Ext2, MODULUS, RING_DIM_256};

use crate::shake256::Shake256;
use crate::{PublicInputs, WireError};

pub const PROTOCOL_VERSION_V2: u8 = 2;
pub const MAX_CLIENT_PROOF_V2_BYTES: usize = 81_920; // 80 KiB (typical ~76.2 KiB)

// Client FS v2 constants (PROTOCOL_CONTRACT_V2.md §3.4)
pub const DOMAIN_FS_V2: &[u8; 16] = b"FLUXE-PQ-FS-V2\0\0";
pub const DOMAIN_ARING_V2: &[u8] = b"FLUXE-PQ-ARING-V2";
pub const DOMAIN_PUB_V2: &[u8; 16] = b"FLUXE-PQ-PUB-V2\0";

pub const H_U_COEFFS: usize = 28; // 28 Fp64 = 224 B (162.445b PQ SIS)
pub const H_U_BYTES: usize = H_U_COEFFS * 8; // 224 B
pub const H_FOLD_COEFFS: usize = 4; // 4 Fp64 = 32 B
pub const H_FOLD_BYTES: usize = H_FOLD_COEFFS * 8; // 32 B
pub const FS_V2_MSG_BYTES: usize = 16 + 168 + H_U_BYTES + H_FOLD_BYTES; // exact 440 B -> 4 Keccak perms

pub const ARING_BASE_LEN: usize = 65_536;
pub const U_LABEL_COEFFS: usize = 512; // 2 * 256
pub const U_LABEL_BITS: usize = 45; // L = 2^45
pub const U_LABEL_CHUNKS: usize = 90; // 512 * 45 / 256 = 90 chunks of 256 bits

// Wire v2 fixed field sizes (§3.5)
pub const CLIENT_V2_HEADER_BYTES: usize = 16;
pub const CLIENT_V2_DIGESTS_BYTES: usize = 560;
pub const CLIENT_V2_T1_COEFFS: usize = 4 * 512; // 2,048 Fp64 = 16,384 B
pub const CLIENT_V2_R1_ROW_ROUNDS: usize = 17;
pub const CLIENT_V2_R1_COL_ROUNDS: usize = 17;
pub const CLIENT_V2_P1_COEFFS: usize = 4 * 64 - 1; // 255 Ext2 = 4,080 B
pub const CLIENT_V2_U2_COEFFS: usize = 8 * 512; // 4,096 Fp64 = 32,768 B
pub const CLIENT_V2_R2_ROUNDS: usize = 15;
pub const CLIENT_V2_P2_COEFFS: usize = 8 * 64 - 1; // 511 Ext2 = 8,176 B
pub const CLIENT_V2_PS_REST_COEFFS: usize = 255; // 255 Ext2 = 4,080 B
pub const CLIENT_V2_Z0_PACKED_BYTES: usize = 256 * 6 / 8; // 192 B
pub const CLIENT_V2_ZS_PACKED_BYTES: usize = 4096 * 19 / 8; // 9,728 B
pub const CLIENT_V2_MAX_HINTS_BYTES: usize = 128;

pub const CLIENT_V2_FIXED_BYTES: usize = CLIENT_V2_HEADER_BYTES
    + CLIENT_V2_DIGESTS_BYTES
    + CLIENT_V2_T1_COEFFS * 8
    + (CLIENT_V2_R1_ROW_ROUNDS * 3 + 3) * 16
    + (CLIENT_V2_R1_COL_ROUNDS * 2 + 1) * 16
    + CLIENT_V2_P1_COEFFS * 16
    + CLIENT_V2_U2_COEFFS * 8
    + (CLIENT_V2_R2_ROUNDS * 2 + 1) * 16
    + CLIENT_V2_P2_COEFFS * 16
    + CLIENT_V2_PS_REST_COEFFS * 16
    + CLIENT_V2_Z0_PACKED_BYTES
    + CLIENT_V2_ZS_PACKED_BYTES
    + 2; // u16 hints_len -> 77,946 B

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
/// backed by a single 65,536-element `Fp64` table (`512 KiB`, eliminating the 8 MiB v1 `A_fs`!).
#[derive(Clone, Debug)]
pub struct ARingPrehash {
    pub seed_32b: [u8; 32],
    pub a_base: Vec<Fp64>,
}

impl ARingPrehash {
    pub fn from_seed(seed_32b: [u8; 32]) -> Self {
        let mut h = Shake256::new();
        h.update(DOMAIN_ARING_V2);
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

    /// Compute `h_U = A_ring * bits(U_i)` (`28` `Fp64` elements) per `PROTOCOL_CONTRACT_V2.md` §3.4.
    ///
    /// Bit-plane chunking (`90` chunks of `256` bits matching Stage-A `G` slices `403..493`):
    /// chunk `s = ring_idx * 45 + bit_plane` (`ring_idx in 0..2`, `bit_plane in 0..45`),
    /// lane `t in 0..256`: `b_s[t] = (u_labels[ring_idx * 256 + t] >> bit_plane) & 1`.
    pub fn hash_u_labels(&self, u_labels: &[u64; U_LABEL_COEFFS]) -> [Fp64; H_U_COEFFS] {
        // Pack 90 chunks into 4 u64 bitmasks each (360 u64 words) for fast inner loop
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

        let mask_idx = ARING_BASE_LEN - 1; // 65535
        let mut out = [Fp64::ZERO; H_U_COEFFS];
        for r in 0..H_U_COEFFS {
            let mut acc = 0u128;
            for s in 0..U_LABEL_CHUNKS {
                let start = ((r * U_LABEL_CHUNKS + s) * RING_DIM_256) & mask_idx;
                // Note start is always a multiple of 256, so start..start+256 never wraps 65536!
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

/// Build the exact `440`-byte client FS v2 message (`PROTOCOL_CONTRACT_V2.md` §3.4):
/// `b"FLUXE-PQ-FS-V2\0\0" [16 B] || pub_i [168 B] || h_U [224 B] || h_fold_i [32 B]`.
pub fn build_fs_v2_message(
    pub_inputs: &PublicInputs,
    h_u: &[Fp64; H_U_COEFFS],
    h_fold: &[Fp64; H_FOLD_COEFFS],
) -> [u8; FS_V2_MSG_BYTES] {
    let mut msg = [0u8; FS_V2_MSG_BYTES];
    msg[0..16].copy_from_slice(DOMAIN_FS_V2);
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
    debug_assert_eq!(off, FS_V2_MSG_BYTES);
    msg
}

/// Derive `(seed_c, c_i in C_255)` via exact 4-permutation `SHAKE256` (§3.4).
pub fn derive_fs_v2_challenge(
    pub_inputs: &PublicInputs,
    h_u: &[Fp64; H_U_COEFFS],
    h_fold: &[Fp64; H_FOLD_COEFFS],
) -> ([u8; 32], [u8; RING_DIM_256]) {
    let msg = build_fs_v2_message(pub_inputs, h_u, h_fold);
    let seed_c = Shake256::digest::<32>(&msg);
    let c_i = fold255(&seed_c);
    (seed_c, c_i)
}

/// Compute Stage-B public batch digest `D_pub` (`32 B`, §5.1):
/// `SHAKE256("FLUXE-PQ-PUB-V2\0" || N (u64 LE) || pub_0 || ... || pub_{N-1})`.
pub fn compute_d_pub_v2(pubs: &[PublicInputs]) -> [u8; 32] {
    let mut h = Shake256::new();
    h.update(DOMAIN_PUB_V2);
    h.update(&(pubs.len() as u64).to_le_bytes());
    for p in pubs {
        h.update(&p.to_bytes());
    }
    let mut out = [0u8; 32];
    h.finalize_xof().read(&mut out);
    out
}

/// Canonical `ClientPqProofV2` wire envelope (`PROTOCOL_CONTRACT_V2.md` §3.5, `<= 80 KiB`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ClientPqProofV2 {
    pub version: u8,
    pub flags: u8,
    pub reserved: [u8; 14],
    /// `SpendPublicDigests` (`560 B`)
    pub digests_bytes: [u8; CLIENT_V2_DIGESTS_BYTES],
    /// Level-1 commitments `t^{(1)}_0..3` (`2,048` `Fp64`)
    pub t1: Vec<Fp64>,
    /// `17` deg-3 row sumcheck rounds `[(c0, c2, c3)]`
    pub r1_row_sc: Vec<[Fp64Ext2; 3]>,
    pub r1_row_evals: [Fp64Ext2; 3],
    /// `17` deg-2 col sumcheck rounds `[(c0, c2)]`
    pub r1_col_sc: Vec<[Fp64Ext2; 2]>,
    pub r1_col_w_eval: Fp64Ext2,
    /// `255` `Ext2` ($S_{64}$ trace, omitting $P^{(1)}_3[0]$)
    pub p1_coeffs: Vec<Fp64Ext2>,
    /// Level-2 commitments `u_{2,0..7}` (`4,096` `Fp64`)
    pub u2: Vec<Fp64>,
    /// `15` deg-2 Level-2 sumcheck rounds `[(c0, c2)]`
    pub r2_sc: Vec<[Fp64Ext2; 2]>,
    pub r2_w_eval: Fp64Ext2,
    /// `511` `Ext2` ($S_{64}$ trace, omitting $P^{(2)}_7[0]$)
    pub p2_coeffs: Vec<Fp64Ext2>,
    /// `255` `Ext2` ($P_s[1..256]$; $P_s[0] = v_{\text{final}}$)
    pub p_s_rest: Vec<Fp64Ext2>,
    /// `256` signed 6-bit ints (`z_0 + 31 in [0, 62]`) packed LSB-first (`192 B`)
    pub z_0_packed: [u8; CLIENT_V2_Z0_PACKED_BYTES],
    /// `4,096` signed 19-bit ints (`z_s + 250_000 in [0, 500_000]`) packed LSB-first (`9,728 B`)
    pub z_s_packed: Vec<u8>,
    /// Compact `U_i` ternary hints (`64 B` primary mask + sign bits, `<= 128 B`)
    pub u_hints: Vec<u8>,
}

impl ClientPqProofV2 {
    pub fn to_bytes(&self) -> Result<Vec<u8>, WireError> {
        if self.version != PROTOCOL_VERSION_V2 {
            return Err(WireError::UnsupportedVersion);
        }
        if self.t1.len() != CLIENT_V2_T1_COEFFS
            || self.r1_row_sc.len() != CLIENT_V2_R1_ROW_ROUNDS
            || self.r1_col_sc.len() != CLIENT_V2_R1_COL_ROUNDS
            || self.p1_coeffs.len() != CLIENT_V2_P1_COEFFS
            || self.u2.len() != CLIENT_V2_U2_COEFFS
            || self.r2_sc.len() != CLIENT_V2_R2_ROUNDS
            || self.p2_coeffs.len() != CLIENT_V2_P2_COEFFS
            || self.p_s_rest.len() != CLIENT_V2_PS_REST_COEFFS
            || self.z_s_packed.len() != CLIENT_V2_ZS_PACKED_BYTES
            || self.u_hints.len() > CLIENT_V2_MAX_HINTS_BYTES
        {
            return Err(WireError::InvalidLength);
        }
        let total = CLIENT_V2_FIXED_BYTES + self.u_hints.len();
        if total > MAX_CLIENT_PROOF_V2_BYTES {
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
        out.extend_from_slice(&self.z_s_packed);
        out.extend_from_slice(&(self.u_hints.len() as u16).to_le_bytes());
        out.extend_from_slice(&self.u_hints);
        debug_assert_eq!(out.len(), total);
        Ok(out)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, WireError> {
        if bytes.len() < CLIENT_V2_FIXED_BYTES || bytes.len() > MAX_CLIENT_PROOF_V2_BYTES {
            return Err(WireError::InvalidLength);
        }
        let version = bytes[0];
        if version != PROTOCOL_VERSION_V2 {
            return Err(WireError::UnsupportedVersion);
        }
        let flags = bytes[1];
        if flags != 0 {
            return Err(WireError::NonZeroPadding);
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

        let mut digests_bytes = [0u8; CLIENT_V2_DIGESTS_BYTES];
        digests_bytes.copy_from_slice(&bytes[off..off + CLIENT_V2_DIGESTS_BYTES]);
        // Validate canonical Fp64 inside digests
        for chunk in digests_bytes.chunks_exact(8) {
            if u64::from_le_bytes(chunk.try_into().unwrap()) >= MODULUS {
                return Err(WireError::NonCanonicalFieldElement);
            }
        }
        off += CLIENT_V2_DIGESTS_BYTES;

        let mut t1 = Vec::with_capacity(CLIENT_V2_T1_COEFFS);
        for _ in 0..CLIENT_V2_T1_COEFFS {
            t1.push(read_fp64(bytes, &mut off)?);
        }
        let mut r1_row_sc = Vec::with_capacity(CLIENT_V2_R1_ROW_ROUNDS);
        for _ in 0..CLIENT_V2_R1_ROW_ROUNDS {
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
        let mut r1_col_sc = Vec::with_capacity(CLIENT_V2_R1_COL_ROUNDS);
        for _ in 0..CLIENT_V2_R1_COL_ROUNDS {
            r1_col_sc.push([read_ext2(bytes, &mut off)?, read_ext2(bytes, &mut off)?]);
        }
        let r1_col_w_eval = read_ext2(bytes, &mut off)?;
        let mut p1_coeffs = Vec::with_capacity(CLIENT_V2_P1_COEFFS);
        for _ in 0..CLIENT_V2_P1_COEFFS {
            p1_coeffs.push(read_ext2(bytes, &mut off)?);
        }
        let mut u2 = Vec::with_capacity(CLIENT_V2_U2_COEFFS);
        for _ in 0..CLIENT_V2_U2_COEFFS {
            u2.push(read_fp64(bytes, &mut off)?);
        }
        let mut r2_sc = Vec::with_capacity(CLIENT_V2_R2_ROUNDS);
        for _ in 0..CLIENT_V2_R2_ROUNDS {
            r2_sc.push([read_ext2(bytes, &mut off)?, read_ext2(bytes, &mut off)?]);
        }
        let r2_w_eval = read_ext2(bytes, &mut off)?;
        let mut p2_coeffs = Vec::with_capacity(CLIENT_V2_P2_COEFFS);
        for _ in 0..CLIENT_V2_P2_COEFFS {
            p2_coeffs.push(read_ext2(bytes, &mut off)?);
        }
        let mut p_s_rest = Vec::with_capacity(CLIENT_V2_PS_REST_COEFFS);
        for _ in 0..CLIENT_V2_PS_REST_COEFFS {
            p_s_rest.push(read_ext2(bytes, &mut off)?);
        }
        let mut z_0_packed = [0u8; CLIENT_V2_Z0_PACKED_BYTES];
        z_0_packed.copy_from_slice(&bytes[off..off + CLIENT_V2_Z0_PACKED_BYTES]);
        off += CLIENT_V2_Z0_PACKED_BYTES;
        let z_s_packed = bytes[off..off + CLIENT_V2_ZS_PACKED_BYTES].to_vec();
        off += CLIENT_V2_ZS_PACKED_BYTES;
        let hints_len = u16::from_le_bytes(bytes[off..off + 2].try_into().unwrap()) as usize;
        off += 2;
        if hints_len > CLIENT_V2_MAX_HINTS_BYTES || off + hints_len != bytes.len() {
            return Err(WireError::InvalidLength);
        }
        let u_hints = bytes[off..].to_vec();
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
            z_s_packed,
            u_hints,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DUMMY_NOOP_PUB;

    #[test]
    fn fold255_bijection_and_edge_cases() {
        // All-zero seed -> all-zero (hw=0 < 128)
        let c0 = fold255(&[0u8; 32]);
        assert!(is_valid_c255(&c0));
        assert_eq!(c0.iter().map(|&x| x as usize).sum::<usize>(), 0);

        // All-ones seed -> flipped to all-zero!
        let c1 = fold255(&[0xFFu8; 32]);
        assert_eq!(c1, c0);

        // Exact weight-128 with bit 255 = 0 vs bit 255 = 1 (complements map to same c in C_255!)
        let mut s_a = [0u8; 32];
        for i in 0..16 {
            s_a[i] = 0xFF; // bits 0..128 are 1, bit 255 is 0
        }
        let mut s_b = [0u8; 32];
        for i in 16..32 {
            s_b[i] = 0xFF; // bits 128..256 are 1, bit 255 is 1
        }
        let ca = fold255(&s_a);
        let cb = fold255(&s_b);
        assert!(is_valid_c255(&ca));
        assert_eq!(ca, cb);
        assert_eq!(ca[255], 0);
        assert_eq!(ca.iter().map(|&x| x as usize).sum::<usize>(), 128);

        // Random complement-pair check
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
    fn a_ring_and_4perm_shake256_fs_v2_determinism() {
        let a_ring = ARingPrehash::from_seed([0x42u8; 32]);
        let mut u_labels = [0u64; U_LABEL_COEFFS];
        for i in 0..U_LABEL_COEFFS {
            u_labels[i] = ((i as u64).wrapping_mul(0x1234_5678_9ABC)) & ((1u64 << U_LABEL_BITS) - 1);
        }
        let h_u = a_ring.hash_u_labels(&u_labels);
        // Verify against naive direct formula from PROTOCOL_CONTRACT_V2.md §3.4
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
        let (seed_c, c_i) = derive_fs_v2_challenge(&DUMMY_NOOP_PUB, &h_u, &h_fold);
        assert!(is_valid_c255(&c_i));
        assert_eq!(fold255(&seed_c), c_i);
        assert_eq!(FS_V2_MSG_BYTES, 440);
    }
}
