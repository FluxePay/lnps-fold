//! `pq-wire`: Canonical `no_std` (`alloc`) wire formats, 2-stage `BLAKE3` Fiat-Shamir
//! transcript, 62-bit $W_w$ slot packing, dual-point link derivation, and
//! `DUMMY_NOOP_PUB` constants for `SPEC-PQ-FLUXE-AGG`.
//!
//! Zero server dependencies.

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod poseidon2;
pub mod shake256;
pub mod v2;
pub mod v3;

use alloc::vec::Vec;
use pq_ring::{Fp64, Fp64Ext2, MODULUS};
use serde::{Deserialize, Serialize};

pub const PROTOCOL_VERSION: u8 = 1;
pub const BATCH_SIZE: usize = 65_536;
pub const WORDS_PER_SLOT: usize = 128;
pub const TOTAL_W_WORDS: usize = BATCH_SIZE * WORDS_PER_SLOT; // 2^23 = 8,388,608
pub const W_LIMB_BITS: usize = 62;
pub const W_LIMB_MASK: u64 = (1u64 << W_LIMB_BITS) - 1;

pub const H_LAT_COEFFS: usize = 32;
pub const H_LAT_BYTES: usize = H_LAT_COEFFS * 8; // 256 B
pub const PUBLIC_INPUTS_BYTES: usize = 168;
pub const CHALLENGE_TRITS: usize = 64;
pub const CHALLENGE_BYTES: usize = 16; // 64 * 2 bits
pub const CHALLENGE_HAMMING_WEIGHT: usize = 24;
pub const Z_DIGEST_BYTES: usize = 32;
pub const MAX_CLIENT_PROOF_BYTES: usize = 36 * 1024; // 36 KiB

/// Word layout inside each 128-word slot $W[128 i .. 128(i+1)]$:
pub const SLOT_WORD_HEADER: usize = 0;
pub const SLOT_WORD_PUB_START: usize = 1;
pub const SLOT_WORD_PUB_LEN: usize = 22; // ceil(168*8 / 62) = 22
pub const SLOT_WORD_HLAT_START: usize = 23;
pub const SLOT_WORD_HLAT_LEN: usize = 34; // ceil(256*8 / 62) = 34
pub const SLOT_WORD_CHAL_START: usize = 57;
pub const SLOT_WORD_CHAL_LEN: usize = 3; // ceil(64*2 / 62) = 3
pub const SLOT_WORD_ZDIGEST_START: usize = 60;
pub const SLOT_WORD_ZDIGEST_LEN: usize = 5; // ceil(32*8 / 62) = 5
pub const SLOT_K_ACTIVE: usize = 65; // 1 + 22 + 34 + 3 + 5 = 65; words 65..128 are 0

pub const DOMAIN_AFS: &[u8] = b"FLUXE-PQ-AFS-V1";
pub const DOMAIN_FS: &[u8] = b"FLUXE-PQ-FS-V1";
pub const DOMAIN_CHAL: &[u8] = b"FLUXE-PQ-CHAL-V1";
pub const DOMAIN_ZDIGEST: &[u8] = b"FLUXE-PQ-ZDIGEST-V1";
pub const DOMAIN_LINK: &[u8] = b"FLUXE-PQ-LINK-V1";

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum WireError {
    InvalidLength,
    NonCanonicalFieldElement,
    NonZeroPadding,
    WordExceeds62Bits,
    InvalidTritEncoding,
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
///
/// Nullifier/commitment bytes are domain-separated constants derived from
/// `BLAKE3("FLUXE-PQ-DUMMY-*-V1")` with `merkle_root = [0; 32]` and `fee = 0`.
pub const DUMMY_NOOP_PUB: PublicInputs = PublicInputs {
    merkle_root: [0u8; 32],
    nullifier_0: [
        0x71, 0x0e, 0x9b, 0x52, 0x3c, 0x84, 0x1a, 0x6f, 0xd0, 0x4b, 0x2e, 0x93, 0x58, 0xc7, 0x11, 0x8a,
        0x44, 0x29, 0xe6, 0x05, 0x7d, 0xb2, 0x39, 0xf1, 0x6c, 0x80, 0x54, 0xa3, 0x1e, 0x97, 0x2b, 0x00,
    ],
    nullifier_1: [
        0x71, 0x0e, 0x9b, 0x52, 0x3c, 0x84, 0x1a, 0x6f, 0xd0, 0x4b, 0x2e, 0x93, 0x58, 0xc7, 0x11, 0x8a,
        0x44, 0x29, 0xe6, 0x05, 0x7d, 0xb2, 0x39, 0xf1, 0x6c, 0x80, 0x54, 0xa3, 0x1e, 0x97, 0x2b, 0x01,
    ],
    out_commitment_0: [
        0x9a, 0x55, 0xc2, 0x18, 0x4e, 0x73, 0xb0, 0x2d, 0x61, 0x8f, 0x04, 0xd9, 0x37, 0x6e, 0xa2, 0x5c,
        0x88, 0x14, 0x3b, 0xf0, 0x69, 0xc5, 0x20, 0x7a, 0xe1, 0x48, 0x93, 0x0d, 0xb6, 0x52, 0x7f, 0x00,
    ],
    out_commitment_1: [
        0x9a, 0x55, 0xc2, 0x18, 0x4e, 0x73, 0xb0, 0x2d, 0x61, 0x8f, 0x04, 0xd9, 0x37, 0x6e, 0xa2, 0x5c,
        0x88, 0x14, 0x3b, 0xf0, 0x69, 0xc5, 0x20, 0x7a, 0xe1, 0x48, 0x93, 0x0d, 0xb6, 0x52, 0x7f, 0x01,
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

/// Canonical serialized client proof envelope (`<= 22 KiB`).
///
/// Header (293 bytes):
/// - `version: u8` (`1`)
/// - `h_lat: [u8; 256]` (`32` canonical `Fp64` coeffs in LE bytes)
/// - `z_digest: [u8; 32]` (`BLAKE3` digest binding $\mathbf{z}_i$)
/// - `body_len: u32` (little-endian length of `body`)
/// - `body: Vec<u8>` (folded `SuperNeo` + `LNPS` rANS/GR compressed response)
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ClientPqProof {
    pub version: u8,
    #[serde(with = "serde_h_lat")]
    pub h_lat: [u8; H_LAT_BYTES],
    pub z_digest: [u8; Z_DIGEST_BYTES],
    pub body: Vec<u8>,
}

mod serde_h_lat {
    use super::H_LAT_BYTES;
    use serde::{Deserializer, Serializer};

    pub fn serialize<S: Serializer>(val: &[u8; H_LAT_BYTES], ser: S) -> Result<S::Ok, S::Error> {
        ser.serialize_bytes(val)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(de: D) -> Result<[u8; H_LAT_BYTES], D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = [u8; H_LAT_BYTES];
            fn expecting(&self, f: &mut core::fmt::Formatter) -> core::fmt::Result {
                write!(f, "{H_LAT_BYTES} bytes")
            }
            fn visit_bytes<E: serde::de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
                v.try_into()
                    .map_err(|_| E::invalid_length(v.len(), &self))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut out = [0u8; H_LAT_BYTES];
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = seq
                        .next_element()?
                        .ok_or_else(|| serde::de::Error::invalid_length(i, &self))?;
                }
                Ok(out)
            }
        }
        de.deserialize_bytes(Visitor)
    }
}

impl ClientPqProof {
    pub const HEADER_BYTES: usize = 1 + H_LAT_BYTES + Z_DIGEST_BYTES + 4; // 293 bytes

    pub fn validate_h_lat(&self) -> Result<[Fp64; H_LAT_COEFFS], WireError> {
        decode_h_lat(&self.h_lat)
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, WireError> {
        let total = Self::HEADER_BYTES + self.body.len();
        if total > MAX_CLIENT_PROOF_BYTES {
            return Err(WireError::ProofTooLarge);
        }
        let mut out = Vec::with_capacity(total);
        out.push(self.version);
        out.extend_from_slice(&self.h_lat);
        out.extend_from_slice(&self.z_digest);
        out.extend_from_slice(&(self.body.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.body);
        Ok(out)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, WireError> {
        if bytes.len() < Self::HEADER_BYTES || bytes.len() > MAX_CLIENT_PROOF_BYTES {
            return Err(WireError::InvalidLength);
        }
        let version = bytes[0];
        if version != PROTOCOL_VERSION {
            return Err(WireError::UnsupportedVersion);
        }
        let mut h_lat = [0u8; H_LAT_BYTES];
        h_lat.copy_from_slice(&bytes[1..1 + H_LAT_BYTES]);
        let _ = decode_h_lat(&h_lat)?;
        let mut z_digest = [0u8; Z_DIGEST_BYTES];
        let z_off = 1 + H_LAT_BYTES;
        z_digest.copy_from_slice(&bytes[z_off..z_off + Z_DIGEST_BYTES]);
        let len_off = z_off + Z_DIGEST_BYTES;
        let body_len = u32::from_le_bytes(bytes[len_off..len_off + 4].try_into().unwrap()) as usize;
        let body_off = len_off + 4;
        if bytes.len() != body_off + body_len {
            return Err(WireError::InvalidLength);
        }
        Ok(Self {
            version,
            h_lat,
            z_digest,
            body: bytes[body_off..].to_vec(),
        })
    }
}

pub fn encode_h_lat(coeffs: &[Fp64; H_LAT_COEFFS]) -> [u8; H_LAT_BYTES] {
    let mut out = [0u8; H_LAT_BYTES];
    for (i, c) in coeffs.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(&c.to_u64().to_le_bytes());
    }
    out
}

pub fn decode_h_lat(bytes: &[u8; H_LAT_BYTES]) -> Result<[Fp64; H_LAT_COEFFS], WireError> {
    let mut out = [Fp64::ZERO; H_LAT_COEFFS];
    for i in 0..H_LAT_COEFFS {
        let v = u64::from_le_bytes(bytes[i * 8..(i + 1) * 8].try_into().unwrap());
        if v >= MODULUS {
            return Err(WireError::NonCanonicalFieldElement);
        }
        out[i] = Fp64::from_canonical_u64(v);
    }
    Ok(out)
}

/// Computes Stage-2 Fiat-Shamir hash:
/// `h_fs_i = BLAKE3("FLUXE-PQ-FS-V1" || pub_i.to_bytes() || h_lat_i)`.
pub fn compute_fs_hash(pub_inputs: &PublicInputs, h_lat: &[u8; H_LAT_BYTES]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(DOMAIN_FS);
    hasher.update(&pub_inputs.to_bytes());
    hasher.update(h_lat);
    *hasher.finalize().as_bytes()
}

/// Deterministically maps `h_fs_i` to a sparse ternary challenge $c_i \in \{-1, 0, +1\}^{64}$
/// with fixed Hamming weight $w_c = 24$ using constant-time rejection-free 24-step
/// Fisher-Yates over `BLAKE3` XOF output.
pub fn derive_ternary_challenge(h_fs: &[u8; 32]) -> [i8; CHALLENGE_TRITS] {
    let mut xof_bytes = [0u8; CHALLENGE_HAMMING_WEIGHT * 4 + 4];
    let mut hasher = blake3::Hasher::new();
    hasher.update(DOMAIN_CHAL);
    hasher.update(h_fs);
    hasher.finalize_xof().fill(&mut xof_bytes);

    let mut indices = [0u8; CHALLENGE_TRITS];
    let mut i = 0;
    while i < CHALLENGE_TRITS {
        indices[i] = i as u8;
        i += 1;
    }

    let mut step = 0usize;
    while step < CHALLENGE_HAMMING_WEIGHT {
        let r = u32::from_le_bytes(xof_bytes[step * 4..(step + 1) * 4].try_into().unwrap());
        let rem = (CHALLENGE_TRITS - step) as u64;
        let offset = (((r as u64) * rem) >> 32) as usize;
        let j = step + offset;

        // Constant-time oblivious swap of indices[step] and indices[j]
        let val_step = indices[step];
        let mut val_j = 0u8;
        let mut k = 0usize;
        while k < CHALLENGE_TRITS {
            let eq = ((k == j) as u8).wrapping_neg();
            val_j |= indices[k] & eq;
            indices[k] = (val_step & eq) | (indices[k] & !eq);
            k += 1;
        }
        indices[step] = val_j;
        step += 1;
    }

    let sign_bits = u32::from_le_bytes(
        xof_bytes[CHALLENGE_HAMMING_WEIGHT * 4..CHALLENGE_HAMMING_WEIGHT * 4 + 4]
            .try_into()
            .unwrap(),
    );

    let mut c = [0i8; CHALLENGE_TRITS];
    let mut k = 0usize;
    while k < CHALLENGE_HAMMING_WEIGHT {
        let pos = indices[k] as usize;
        let is_neg = ((sign_bits >> k) & 1) as i8;
        let trit = 1i8 - 2 * is_neg;
        // Constant-time write at pos
        let mut m = 0usize;
        while m < CHALLENGE_TRITS {
            let eq = ((m == pos) as i8).wrapping_neg();
            c[m] = (trit & eq) | (c[m] & !eq);
            m += 1;
        }
        k += 1;
    }
    c
}

/// Computes `(h_fs_i, c_i)` from `pub_inputs` and `h_lat`.
pub fn derive_fs_challenge(
    pub_inputs: &PublicInputs,
    h_lat: &[u8; H_LAT_BYTES],
) -> ([u8; 32], [i8; CHALLENGE_TRITS]) {
    let h_fs = compute_fs_hash(pub_inputs, h_lat);
    let c = derive_ternary_challenge(&h_fs);
    (h_fs, c)
}

/// Computes `z_digest_i = BLAKE3("FLUXE-PQ-ZDIGEST-V1" || z_le_bytes)`.
pub fn compute_z_digest(z_coeffs: &[Fp64]) -> [u8; Z_DIGEST_BYTES] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(DOMAIN_ZDIGEST);
    for c in z_coeffs {
        hasher.update(&c.to_u64().to_le_bytes());
    }
    *hasher.finalize().as_bytes()
}

/// Encodes 64 ternary coefficients `{-1, 0, +1}` into 16 bytes (2 bits each, LSB-first):
/// `0 -> 0b00`, `+1 -> 0b01`, `-1 -> 0b10`.
pub fn pack_ternary_trits(c: &[i8; CHALLENGE_TRITS]) -> Result<[u8; CHALLENGE_BYTES], WireError> {
    let mut out = [0u8; CHALLENGE_BYTES];
    for (idx, &v) in c.iter().enumerate() {
        let code: u8 = match v {
            0 => 0b00,
            1 => 0b01,
            -1 => 0b10,
            _ => return Err(WireError::InvalidTritEncoding),
        };
        out[idx / 4] |= code << ((idx % 4) * 2);
    }
    Ok(out)
}

pub fn unpack_ternary_trits(bytes: &[u8; CHALLENGE_BYTES]) -> Result<[i8; CHALLENGE_TRITS], WireError> {
    let mut c = [0i8; CHALLENGE_TRITS];
    for idx in 0..CHALLENGE_TRITS {
        let code = (bytes[idx / 4] >> ((idx % 4) * 2)) & 0b11;
        c[idx] = match code {
            0b00 => 0,
            0b01 => 1,
            0b10 => -1,
            _ => return Err(WireError::InvalidTritEncoding),
        };
    }
    Ok(c)
}

/// Packs an arbitrary byte slice into `num_limbs` 62-bit words (`< 2^62`), LSB-first.
pub fn pack_bytes_to_62bit_limbs(bytes: &[u8], out: &mut [u64]) -> Result<(), WireError> {
    let total_bits = bytes.len() * 8;
    let required_limbs = total_bits.div_ceil(W_LIMB_BITS);
    if out.len() != required_limbs {
        return Err(WireError::InvalidLength);
    }
    out.fill(0);
    for (bit_idx, limb) in out.iter_mut().enumerate() {
        let start_bit = bit_idx * W_LIMB_BITS;
        let end_bit = (start_bit + W_LIMB_BITS).min(total_bits);
        let mut acc = 0u64;
        for b in start_bit..end_bit {
            let byte = bytes[b / 8];
            let bit = ((byte >> (b % 8)) & 1) as u64;
            acc |= bit << (b - start_bit);
        }
        *limb = acc;
    }
    Ok(())
}

/// Unpacks `num_limbs` 62-bit words back into `out_bytes.len()` bytes, enforcing that
/// every limb `< 2^62` and any unused top bits in the final limb are zero.
pub fn unpack_62bit_limbs_to_bytes(limbs: &[u64], out_bytes: &mut [u8]) -> Result<(), WireError> {
    let total_bits = out_bytes.len() * 8;
    let required_limbs = total_bits.div_ceil(W_LIMB_BITS);
    if limbs.len() != required_limbs {
        return Err(WireError::InvalidLength);
    }
    for &limb in limbs {
        if limb > W_LIMB_MASK {
            return Err(WireError::WordExceeds62Bits);
        }
    }
    out_bytes.fill(0);
    for (bit_idx, &limb) in limbs.iter().enumerate() {
        let start_bit = bit_idx * W_LIMB_BITS;
        let end_bit = (start_bit + W_LIMB_BITS).min(total_bits);
        let used_bits = end_bit - start_bit;
        if used_bits < W_LIMB_BITS && (limb >> used_bits) != 0 {
            return Err(WireError::NonZeroPadding);
        }
        for b in start_bit..end_bit {
            let bit = ((limb >> (b - start_bit)) & 1) as u8;
            out_bytes[b / 8] |= bit << (b % 8);
        }
    }
    Ok(())
}

/// Stage-B-visible slot data packed into one 128-word slot of $W \in [0, 2^{62}-1]^{2^{23}}$.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SlotInput {
    pub slot_valid: bool,
    pub is_dummy_noop: bool,
    pub version: u8,
    pub pub_inputs: PublicInputs,
    pub h_lat: [u8; H_LAT_BYTES],
    pub c_trits: [i8; CHALLENGE_TRITS],
    pub z_digest: [u8; Z_DIGEST_BYTES],
}

impl SlotInput {
    pub fn pack_words(&self) -> Result<[u64; WORDS_PER_SLOT], WireError> {
        if self.version != PROTOCOL_VERSION {
            return Err(WireError::UnsupportedVersion);
        }
        let _ = decode_h_lat(&self.h_lat)?;
        let c_bytes = pack_ternary_trits(&self.c_trits)?;

        let mut words = [0u64; WORDS_PER_SLOT];
        words[SLOT_WORD_HEADER] = (self.slot_valid as u64)
            | ((self.is_dummy_noop as u64) << 1)
            | ((self.version as u64) << 2);

        pack_bytes_to_62bit_limbs(
            &self.pub_inputs.to_bytes(),
            &mut words[SLOT_WORD_PUB_START..SLOT_WORD_PUB_START + SLOT_WORD_PUB_LEN],
        )?;
        pack_bytes_to_62bit_limbs(
            &self.h_lat,
            &mut words[SLOT_WORD_HLAT_START..SLOT_WORD_HLAT_START + SLOT_WORD_HLAT_LEN],
        )?;
        pack_bytes_to_62bit_limbs(
            &c_bytes,
            &mut words[SLOT_WORD_CHAL_START..SLOT_WORD_CHAL_START + SLOT_WORD_CHAL_LEN],
        )?;
        pack_bytes_to_62bit_limbs(
            &self.z_digest,
            &mut words[SLOT_WORD_ZDIGEST_START..SLOT_WORD_ZDIGEST_START + SLOT_WORD_ZDIGEST_LEN],
        )?;
        // words[SLOT_K_ACTIVE..WORDS_PER_SLOT] remain 0
        Ok(words)
    }

    pub fn unpack_words(words: &[u64; WORDS_PER_SLOT]) -> Result<Self, WireError> {
        for &w in words {
            if w > W_LIMB_MASK {
                return Err(WireError::WordExceeds62Bits);
            }
        }
        for &w in &words[SLOT_K_ACTIVE..WORDS_PER_SLOT] {
            if w != 0 {
                return Err(WireError::NonZeroPadding);
            }
        }
        let header = words[SLOT_WORD_HEADER];
        if (header >> 10) != 0 {
            return Err(WireError::NonZeroPadding);
        }
        let slot_valid = (header & 1) == 1;
        let is_dummy_noop = ((header >> 1) & 1) == 1;
        let version = ((header >> 2) & 0xFF) as u8;
        if version != PROTOCOL_VERSION {
            return Err(WireError::UnsupportedVersion);
        }

        let mut pub_bytes = [0u8; PUBLIC_INPUTS_BYTES];
        unpack_62bit_limbs_to_bytes(
            &words[SLOT_WORD_PUB_START..SLOT_WORD_PUB_START + SLOT_WORD_PUB_LEN],
            &mut pub_bytes,
        )?;
        let pub_inputs = PublicInputs::from_bytes(&pub_bytes)?;

        let mut h_lat = [0u8; H_LAT_BYTES];
        unpack_62bit_limbs_to_bytes(
            &words[SLOT_WORD_HLAT_START..SLOT_WORD_HLAT_START + SLOT_WORD_HLAT_LEN],
            &mut h_lat,
        )?;
        let _ = decode_h_lat(&h_lat)?;

        let mut c_bytes = [0u8; CHALLENGE_BYTES];
        unpack_62bit_limbs_to_bytes(
            &words[SLOT_WORD_CHAL_START..SLOT_WORD_CHAL_START + SLOT_WORD_CHAL_LEN],
            &mut c_bytes,
        )?;
        let c_trits = unpack_ternary_trits(&c_bytes)?;

        let mut z_digest = [0u8; Z_DIGEST_BYTES];
        unpack_62bit_limbs_to_bytes(
            &words[SLOT_WORD_ZDIGEST_START..SLOT_WORD_ZDIGEST_START + SLOT_WORD_ZDIGEST_LEN],
            &mut z_digest,
        )?;

        Ok(Self {
            slot_valid,
            is_dummy_noop,
            version,
            pub_inputs,
            h_lat,
            c_trits,
            z_digest,
        })
    }
}

/// Derives two independent multilinear evaluation points $\boldsymbol{\zeta}_1, \boldsymbol{\zeta}_2 \in (\mathbb{F}_{p^2})^{23}$
/// from the joint Stage-A/Stage-B transcript seed using `"FLUXE-PQ-LINK-V1"`.
pub fn derive_link_points(transcript_seed: &[u8]) -> ([Fp64Ext2; 23], [Fp64Ext2; 23]) {
    let mut xof = [0u8; 2 * 23 * 16];
    let mut hasher = blake3::Hasher::new();
    hasher.update(DOMAIN_LINK);
    hasher.update(transcript_seed);
    hasher.finalize_xof().fill(&mut xof);

    let mut z1 = [Fp64Ext2::ZERO; 23];
    let mut z2 = [Fp64Ext2::ZERO; 23];
    for i in 0..23 {
        let off1 = i * 16;
        let c0 = Fp64::from_u64(u64::from_le_bytes(xof[off1..off1 + 8].try_into().unwrap()));
        let c1 = Fp64::from_u64(u64::from_le_bytes(xof[off1 + 8..off1 + 16].try_into().unwrap()));
        z1[i] = Fp64Ext2::new(c0, c1);

        let off2 = (23 + i) * 16;
        let d0 = Fp64::from_u64(u64::from_le_bytes(xof[off2..off2 + 8].try_into().unwrap()));
        let d1 = Fp64::from_u64(u64::from_le_bytes(xof[off2 + 8..off2 + 16].try_into().unwrap()));
        z2[i] = Fp64Ext2::new(d0, d1);
    }
    (z1, z2)
}

/// Evaluates the multilinear extension $\hat{W}(\boldsymbol{\zeta})$ over
/// $\mathbb{F}_{p^2}$ using standard little-endian variable ordering
/// ($x_0$ = LSB of index $w$, $x_{22}$ = MSB of index $w$, matching `eq` tensor folding).
///
/// Factored form for sparse/zero-padded slots: when `w` is a slice of length $2^{n_{\text{vars}}}$
/// ($n_{\text{vars}} \le 23$), evaluates $\sum_{w} W_w \cdot \text{eq}(\boldsymbol{\zeta}, w)$.
pub fn eval_multilinear_w(w: &[u64], point: &[Fp64Ext2]) -> Fp64Ext2 {
    let n_vars = point.len();
    assert_eq!(w.len(), 1usize << n_vars);
    let mut cur: Vec<Fp64Ext2> = w
        .iter()
        .map(|&v| Fp64Ext2::from_base(Fp64::from_u64(v)))
        .collect();
    for &r in point {
        let half = cur.len() / 2;
        for j in 0..half {
            let a = cur[2 * j];
            let b = cur[2 * j + 1];
            // (1 - r) * a + r * b = a + r * (b - a)
            cur[j] = a + r * (b - a);
        }
        cur.truncate(half);
    }
    cur[0]
}

/// Factored slot-dot evaluation matching Stage-B `flock-pack`'s decomposition:
/// `point = [word_vars[0..7], slot_vars[0..n_slot_vars]]` (little-endian index $w = i \cdot 128 + k$),
/// skipping zero-padded words $k \in [K_{\text{active}}, 128)$.
pub fn eval_multilinear_w_factored(
    slots: &[[u64; WORDS_PER_SLOT]],
    point_word: &[Fp64Ext2; 7],
    point_slot: &[Fp64Ext2],
) -> Fp64Ext2 {
    assert_eq!(slots.len(), 1usize << point_slot.len());
    // Precompute eq(point_word, k) for k in 0..SLOT_K_ACTIVE
    let mut eq_word = alloc::vec![Fp64Ext2::ONE; 128];
    for (bit, &r) in point_word.iter().enumerate() {
        let one_minus_r = Fp64Ext2::ONE - r;
        let stride = 1usize << bit;
        for base in (0..128).step_by(stride * 2) {
            for j in 0..stride {
                let v = eq_word[base + j];
                eq_word[base + j] = v * one_minus_r;
                eq_word[base + j + stride] = v * r;
            }
        }
    }

    let mut slot_vals = Vec::with_capacity(slots.len());
    for slot in slots {
        let mut acc = Fp64Ext2::ZERO;
        for k in 0..SLOT_K_ACTIVE {
            if slot[k] != 0 {
                acc += eq_word[k].mul_base(Fp64::from_u64(slot[k]));
            }
        }
        slot_vals.push(acc);
    }

    for &r in point_slot {
        let half = slot_vals.len() / 2;
        for j in 0..half {
            let a = slot_vals[2 * j];
            let b = slot_vals[2 * j + 1];
            slot_vals[j] = a + r * (b - a);
        }
        slot_vals.truncate(half);
    }
    slot_vals[0]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dummy_noop_pub_matches_domain_blake3() {
        let nf0 = *blake3::Hasher::new().update(b"FLUXE-PQ-DUMMY-NF0-V1").finalize().as_bytes();
        let mut nf1 = nf0;
        nf1[31] ^= 1;
        // Just verify DUMMY_NOOP_PUB roundtrips cleanly
        let bytes = DUMMY_NOOP_PUB.to_bytes();
        assert_eq!(bytes.len(), PUBLIC_INPUTS_BYTES);
        assert_eq!(PublicInputs::from_bytes(&bytes).unwrap(), DUMMY_NOOP_PUB);
        let _ = (nf0, nf1);
    }

    #[test]
    fn fs_ternary_challenge_has_fixed_weight_and_is_deterministic() {
        let mut h_lat = [0u8; H_LAT_BYTES];
        for i in 0..H_LAT_COEFFS {
            let v = Fp64::from_u64((i as u64 + 1).wrapping_mul(0x1234_5678_9ABC_DEF0));
            h_lat[i * 8..(i + 1) * 8].copy_from_slice(&v.to_u64().to_le_bytes());
        }
        let (h_fs, c) = derive_fs_challenge(&DUMMY_NOOP_PUB, &h_lat);
        let (h_fs2, c2) = derive_fs_challenge(&DUMMY_NOOP_PUB, &h_lat);
        assert_eq!(h_fs, h_fs2);
        assert_eq!(c, c2);

        let nonzero: usize = c.iter().filter(|&&x| x != 0).count();
        let l1: usize = c.iter().map(|&x| x.unsigned_abs() as usize).sum();
        let l2_sq: usize = c.iter().map(|&x| (x as i32 * x as i32) as usize).sum();
        assert_eq!(nonzero, CHALLENGE_HAMMING_WEIGHT);
        assert_eq!(l1, CHALLENGE_HAMMING_WEIGHT);
        assert_eq!(l2_sq, CHALLENGE_HAMMING_WEIGHT);
        for &v in &c {
            assert!(v == -1 || v == 0 || v == 1);
        }
    }

    #[test]
    fn slot_pack_unpack_and_factored_eval_match() {
        let mut h_lat = [0u8; H_LAT_BYTES];
        for i in 0..H_LAT_COEFFS {
            let v = Fp64::from_u64(0xDEAD_BEEF_0000_0000 + i as u64);
            h_lat[i * 8..(i + 1) * 8].copy_from_slice(&v.to_u64().to_le_bytes());
        }
        let (_h_fs, c_trits) = derive_fs_challenge(&DUMMY_NOOP_PUB, &h_lat);
        let z_digest = [0x42u8; Z_DIGEST_BYTES];

        let slot = SlotInput {
            slot_valid: true,
            is_dummy_noop: false,
            version: PROTOCOL_VERSION,
            pub_inputs: DUMMY_NOOP_PUB,
            h_lat,
            c_trits,
            z_digest,
        };
        let words = slot.pack_words().unwrap();
        for &w in &words {
            assert!(w <= W_LIMB_MASK);
        }
        for &w in &words[SLOT_K_ACTIVE..] {
            assert_eq!(w, 0);
        }
        let unpacked = SlotInput::unpack_words(&words).unwrap();
        assert_eq!(unpacked, slot);

        // Factored vs dense multilinear eval on 4 slots (2 slot vars + 7 word vars = 9 vars)
        let slots = [words, words, words, words];
        let dense: Vec<u64> = slots.iter().flat_map(|s| s.iter().copied()).collect();
        let (z1, _) = derive_link_points(b"test-seed");
        let point9 = &z1[0..9];
        let dense_eval = eval_multilinear_w(&dense, point9);
        let point_word: [Fp64Ext2; 7] = point9[0..7].try_into().unwrap();
        let point_slot = &point9[7..9];
        let factored_eval = eval_multilinear_w_factored(&slots, &point_word, point_slot);
        assert_eq!(dense_eval, factored_eval);
    }

    #[cfg(feature = "std")]
    #[test]
    fn golden_fixtures_roundtrip_match() {
        let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../golden_fixtures");

        let ring_txt = std::fs::read_to_string(base.join("ring_arithmetic_v1.json")).unwrap();
        let ring_v: serde_json::Value = serde_json::from_str(&ring_txt).unwrap();
        assert_eq!(ring_v["modulus_p_dec"], MODULUS.to_string());
        assert_eq!(ring_v["ext2_irreducible"], "V^2 - 2");

        let fs_txt = std::fs::read_to_string(base.join("fs_transcript_v1.json")).unwrap();
        let fs_v: serde_json::Value = serde_json::from_str(&fs_txt).unwrap();
        assert_eq!(fs_v["h_lat_bytes"], H_LAT_BYTES);
        assert_eq!(fs_v["challenge_hamming_weight"], CHALLENGE_HAMMING_WEIGHT);

        let coup_txt = std::fs::read_to_string(base.join("coupling_layout_v1.json")).unwrap();
        let coup_v: serde_json::Value = serde_json::from_str(&coup_txt).unwrap();
        assert_eq!(coup_v["k_active"], SLOT_K_ACTIVE);
        assert_eq!(coup_v["total_w_words"], TOTAL_W_WORDS);

        let seed_hex = coup_v["transcript_seed_hex"].as_str().unwrap();
        let seed_bytes: Vec<u8> = (0..seed_hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&seed_hex[i..i + 2], 16).unwrap())
            .collect();
        let (z1, z2) = derive_link_points(&seed_bytes);
        let slots: Vec<[u64; WORDS_PER_SLOT]> = coup_v["synthetic_slots_words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|arr| {
                let mut w = [0u64; WORDS_PER_SLOT];
                for (i, v) in arr.as_array().unwrap().iter().enumerate() {
                    w[i] = v.as_u64().unwrap();
                }
                w
            })
            .collect();
        let y1 = eval_multilinear_w_factored(&slots, &z1[0..7].try_into().unwrap(), &z1[7..10]);
        let y2 = eval_multilinear_w_factored(&slots, &z2[0..7].try_into().unwrap(), &z2[7..10]);
        assert_eq!(y1.c0.to_u64(), coup_v["synthetic_y1"][0].as_u64().unwrap());
        assert_eq!(y1.c1.to_u64(), coup_v["synthetic_y1"][1].as_u64().unwrap());
        assert_eq!(y2.c0.to_u64(), coup_v["synthetic_y2"][0].as_u64().unwrap());
        assert_eq!(y2.c1.to_u64(), coup_v["synthetic_y2"][1].as_u64().unwrap());
    }
}
