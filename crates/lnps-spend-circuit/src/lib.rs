//! `lnps-spend-circuit`: 2-in-2-out shielded spend circuit in `SuperNeo`
//! pay-per-bit small-digit CCS format (`no_std` + `alloc`).
//!
//! Circuit relations over $\mathbb{F}_p$ ($p = 2^{64} - 59$):
//! - Two input notes with Ajtai note commitments (`14` $\mathbb{F}_p$ coeffs, $\ge 135$-bit PQ SIS)
//! - Two depth-32 Ajtai Merkle note membership paths (`32` levels each) sharing a common root
//! - Two lattice-PRF nullifiers (`A_prf * [nk || rho]`)
//! - Two output note Ajtai commitments
//! - 64-bit balance conservation ($v_{\text{in},0} + v_{\text{in},1} = v_{\text{out},0} + v_{\text{out},1} + \text{fee}$)
//!   decomposed into `16` 4-bit limbs with pay-per-bit range & carry constraints
//! - Asset-type equality across active notes

#![cfg_attr(not(feature = "std"), no_std)]


#[cfg(all(test, not(target_arch = "wasm32")))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;
use lnps_ring::{Fp64, Fp64Ext2};
use lnps_wire::{DUMMY_NOOP_PUB, PublicInputs};
use serde::{Deserialize, Serialize};

pub const MERKLE_DEPTH: usize = 32;
pub const HASH_FP_ELEMS: usize = 14;
pub const HASH_BITS: usize = HASH_FP_ELEMS * 64; // 896 bits
pub const HASH_BYTES: usize = HASH_FP_ELEMS * 8; // 112 B
pub const MERKLE_INPUT_BITS: usize = HASH_BITS * 2; // 1,792 bits

pub const NOTE_VALUE_BITS: usize = 64;
pub const NOTE_ASSET_BITS: usize = 64;
pub const NOTE_OWNER_BITS: usize = 256;
pub const NOTE_RHO_BITS: usize = 256;
pub const NOTE_RCM_BITS: usize = 256;
pub const NOTE_TOTAL_BITS: usize =
    NOTE_VALUE_BITS + NOTE_ASSET_BITS + NOTE_OWNER_BITS + NOTE_RHO_BITS + NOTE_RCM_BITS; // 896 bits

pub const NK_BITS: usize = 256;
pub const PRF_INPUT_BITS: usize = NK_BITS + NOTE_RHO_BITS; // 512 bits

pub const CCS_LOG_VARS: usize = 17;
pub const CCS_NUM_VARS: usize = 1 << CCS_LOG_VARS; // 131,072 (2,048 Rq)
pub const CCS_NUM_CONS: usize = 1 << CCS_LOG_VARS; // 131,072
pub const ACTIVE_MACRO_BLOCKS: usize = 30;
pub const MACRO_BLOCK_BITS: usize = 4096; // 64 Rq
pub const ACTIVE_WITNESS_BITS: usize = ACTIVE_MACRO_BLOCKS * MACRO_BLOCK_BITS; // 122,880

pub const DOMAIN_CIRCUIT_MERKLE: &[u8] = b"LNPS-SPEND-MERKLE";
pub const DOMAIN_CIRCUIT_NOTE: &[u8] = b"LNPS-SPEND-NOTE";
pub const DOMAIN_CIRCUIT_PRF: &[u8] = b"LNPS-SPEND-PRF";
pub const DOMAIN_MROOT_BIND: &[u8] = b"LNPS-SPEND-MROOT";
pub const DOMAIN_NF_BIND: &[u8] = b"LNPS-SPEND-NF";
pub const DOMAIN_CM_BIND: &[u8] = b"LNPS-SPEND-CM";

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum CircuitError {
    InvalidMerklePath,
    BalanceMismatch,
    AssetMismatch,
    PublicInputMismatch,
    NonCanonicalFieldElement,
    InvalidWitnessLength,
    ConstraintUnsatisfied(usize),
}

/// Deterministic public Ajtai matrices for the 2-in-2-out spend circuit.
#[derive(Clone, Debug)]
pub struct CircuitParams {
    pub seed_32b: [u8; 32],
    /// `HASH_FP_ELEMS x MERKLE_INPUT_BITS` (`14 x 1,792`)
    pub a_merkle: Vec<Fp64>,
    /// `HASH_FP_ELEMS x NOTE_TOTAL_BITS` (`14 x 896`)
    pub a_note: Vec<Fp64>,
    /// `HASH_FP_ELEMS x PRF_INPUT_BITS` (`14 x 512`)
    pub a_prf: Vec<Fp64>,
}

fn expand_fp64_matrix(domain: &[u8], seed_32b: &[u8; 32], rows: usize, cols: usize) -> Vec<Fp64> {
    let mut hasher = blake3::Hasher::new();
    hasher.update(domain);
    hasher.update(seed_32b);
    let mut xof = hasher.finalize_xof();
    let total = rows * cols;
    let mut raw = vec![0u8; total * 8];
    xof.fill(&mut raw);
    let mut out = Vec::with_capacity(total);
    for chunk in raw.chunks_exact(8) {
        out.push(Fp64::from_u64(u64::from_le_bytes(chunk.try_into().unwrap())));
    }
    out
}

impl CircuitParams {
    pub fn from_seed(seed_32b: [u8; 32]) -> Self {
        Self {
            seed_32b,
            a_merkle: expand_fp64_matrix(
                DOMAIN_CIRCUIT_MERKLE,
                &seed_32b,
                HASH_FP_ELEMS,
                MERKLE_INPUT_BITS,
            ),
            a_note: expand_fp64_matrix(
                DOMAIN_CIRCUIT_NOTE,
                &seed_32b,
                HASH_FP_ELEMS,
                NOTE_TOTAL_BITS,
            ),
            a_prf: expand_fp64_matrix(
                DOMAIN_CIRCUIT_PRF,
                &seed_32b,
                HASH_FP_ELEMS,
                PRF_INPUT_BITS,
            ),
        }
    }

    pub fn ajtai_note_commit(&self, note: &NoteWitness) -> [Fp64; HASH_FP_ELEMS] {
        let bits = note.to_bits();
        mat_mul_bits(&self.a_note, HASH_FP_ELEMS, NOTE_TOTAL_BITS, &bits)
    }

    pub fn ajtai_prf_nullifier(
        &self,
        nk: &[u8; 32],
        rho: &[u8; 32],
    ) -> [Fp64; HASH_FP_ELEMS] {
        let mut bits = [0u8; PRF_INPUT_BITS];
        unpack_bytes_bits(nk, &mut bits[0..256]);
        unpack_bytes_bits(rho, &mut bits[256..512]);
        mat_mul_bits(&self.a_prf, HASH_FP_ELEMS, PRF_INPUT_BITS, &bits)
    }

    pub fn ajtai_merkle_compress(
        &self,
        left: &[Fp64; HASH_FP_ELEMS],
        right: &[Fp64; HASH_FP_ELEMS],
    ) -> [Fp64; HASH_FP_ELEMS] {
        let mut bits = [0u8; MERKLE_INPUT_BITS];
        unpack_fp_slice_bits(left, &mut bits[0..HASH_BITS]);
        unpack_fp_slice_bits(right, &mut bits[HASH_BITS..MERKLE_INPUT_BITS]);
        mat_mul_bits(&self.a_merkle, HASH_FP_ELEMS, MERKLE_INPUT_BITS, &bits)
    }
}

#[inline]
fn mat_mul_bits(mat: &[Fp64], rows: usize, cols: usize, bits: &[u8]) -> [Fp64; HASH_FP_ELEMS] {
    debug_assert_eq!(rows, HASH_FP_ELEMS);
    debug_assert_eq!(bits.len(), cols);
    let mut out = [Fp64::ZERO; HASH_FP_ELEMS];
    for r in 0..HASH_FP_ELEMS {
        let row = &mat[r * cols..(r + 1) * cols];
        let mut acc = Fp64::ZERO;
        for c in 0..cols {
            let mask = 0u64.wrapping_sub((bits[c] & 1) as u64);
            let addend = Fp64::from_canonical_u64(row[c].to_u64() & mask);
            acc = acc.add(addend);
        }
        out[r] = acc;
    }
    out
}

#[inline]
fn unpack_bytes_bits(bytes: &[u8], out: &mut [u8]) {
    debug_assert_eq!(bytes.len() * 8, out.len());
    for (i, &b) in bytes.iter().enumerate() {
        for bit in 0..8 {
            out[i * 8 + bit] = (b >> bit) & 1;
        }
    }
}

#[inline]
fn unpack_u64_bits(val: u64, out: &mut [u8]) {
    debug_assert_eq!(out.len(), 64);
    for bit in 0..64 {
        out[bit] = ((val >> bit) & 1) as u8;
    }
}

#[inline]
fn unpack_fp_slice_bits(fps: &[Fp64; HASH_FP_ELEMS], out: &mut [u8]) {
    debug_assert_eq!(out.len(), HASH_BITS);
    for (idx, fp) in fps.iter().enumerate() {
        unpack_u64_bits(fp.to_u64(), &mut out[idx * 64..(idx + 1) * 64]);
    }
}

pub fn encode_ajtai_digest(fps: &[Fp64; HASH_FP_ELEMS]) -> [u8; HASH_BYTES] {
    let mut out = [0u8; HASH_BYTES];
    for (i, fp) in fps.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(&fp.to_u64().to_le_bytes());
    }
    out
}

pub fn decode_ajtai_digest(bytes: &[u8; HASH_BYTES]) -> Result<[Fp64; HASH_FP_ELEMS], CircuitError> {
    let mut out = [Fp64::ZERO; HASH_FP_ELEMS];
    for i in 0..HASH_FP_ELEMS {
        let v = u64::from_le_bytes(bytes[i * 8..(i + 1) * 8].try_into().unwrap());
        if v >= lnps_ring::MODULUS {
            return Err(CircuitError::NonCanonicalFieldElement);
        }
        out[i] = Fp64::from_canonical_u64(v);
    }
    Ok(out)
}

pub fn bind_ajtai_to_32b(domain: &[u8], fps: &[Fp64; HASH_FP_ELEMS]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(domain);
    hasher.update(&encode_ajtai_digest(fps));
    *hasher.finalize().as_bytes()
}

/// A shielded note.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct NoteWitness {
    pub value: u64,
    pub asset_id: u64,
    pub owner_pk: [u8; 32],
    pub rho: [u8; 32],
    pub r_cm: [u8; 32],
}

impl NoteWitness {
    pub fn to_bits(&self) -> [u8; NOTE_TOTAL_BITS] {
        let mut bits = [0u8; NOTE_TOTAL_BITS];
        unpack_u64_bits(self.value, &mut bits[0..64]);
        unpack_u64_bits(self.asset_id, &mut bits[64..128]);
        unpack_bytes_bits(&self.owner_pk, &mut bits[128..384]);
        unpack_bytes_bits(&self.rho, &mut bits[384..640]);
        unpack_bytes_bits(&self.r_cm, &mut bits[640..896]);
        bits
    }
}

/// Depth-32 Ajtai Merkle authentication path.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MerklePath {
    pub siblings: Vec<[Fp64; HASH_FP_ELEMS]>,
    pub dir_bits: [u8; MERKLE_DEPTH],
}

impl Default for MerklePath {
    fn default() -> Self {
        Self {
            siblings: vec![[Fp64::ZERO; HASH_FP_ELEMS]; MERKLE_DEPTH],
            dir_bits: [0u8; MERKLE_DEPTH],
        }
    }
}

impl MerklePath {
    pub fn compute_root(
        &self,
        params: &CircuitParams,
        leaf: &[Fp64; HASH_FP_ELEMS],
    ) -> Result<[Fp64; HASH_FP_ELEMS], CircuitError> {
        if self.siblings.len() != MERKLE_DEPTH {
            return Err(CircuitError::InvalidMerklePath);
        }
        let mut cur = *leaf;
        for level in 0..MERKLE_DEPTH {
            let d = self.dir_bits[level];
            if d > 1 {
                return Err(CircuitError::InvalidMerklePath);
            }
            let sib = &self.siblings[level];
            cur = if d == 0 {
                params.ajtai_merkle_compress(&cur, sib)
            } else {
                params.ajtai_merkle_compress(sib, &cur)
            };
        }
        Ok(cur)
    }
}

/// Full witness for a 2-in-2-out shielded spend transaction.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SpendWitness {
    pub in_notes: [NoteWitness; 2],
    pub out_notes: [NoteWitness; 2],
    pub nk: [[u8; 32]; 2],
    pub merkle_paths: [MerklePath; 2],
    pub fee: u64,
}

impl SpendWitness {
    /// Canonical all-zero spend witness corresponding to `DUMMY_NOOP_PUB`.
    pub fn dummy_noop() -> Self {
        Self {
            in_notes: [NoteWitness::default(), NoteWitness::default()],
            out_notes: [NoteWitness::default(), NoteWitness::default()],
            nk: [[0u8; 32]; 2],
            merkle_paths: [MerklePath::default(), MerklePath::default()],
            fee: 0,
        }
    }

    /// Computes `(PublicInputs, SpendPublicDigests)` for a real spend.
    pub fn compute_public_inputs(
        &self,
        params: &CircuitParams,
    ) -> Result<(PublicInputs, SpendPublicDigests), CircuitError> {
        let in_cm0 = params.ajtai_note_commit(&self.in_notes[0]);
        let in_cm1 = params.ajtai_note_commit(&self.in_notes[1]);
        let root0 = self.merkle_paths[0].compute_root(params, &in_cm0)?;
        let root1 = self.merkle_paths[1].compute_root(params, &in_cm1)?;
        if root0 != root1 {
            return Err(CircuitError::InvalidMerklePath);
        }
        let nf0 = params.ajtai_prf_nullifier(&self.nk[0], &self.in_notes[0].rho);
        let nf1 = params.ajtai_prf_nullifier(&self.nk[1], &self.in_notes[1].rho);
        let out_cm0 = params.ajtai_note_commit(&self.out_notes[0]);
        let out_cm1 = params.ajtai_note_commit(&self.out_notes[1]);

        let digests = SpendPublicDigests {
            merkle_root_ajtai: root0,
            nf0_ajtai: nf0,
            nf1_ajtai: nf1,
            out_cm0_ajtai: out_cm0,
            out_cm1_ajtai: out_cm1,
        };
        let pub_inputs = PublicInputs {
            merkle_root: bind_ajtai_to_32b(DOMAIN_MROOT_BIND, &digests.merkle_root_ajtai),
            nullifier_0: bind_ajtai_to_32b(DOMAIN_NF_BIND, &digests.nf0_ajtai),
            nullifier_1: bind_ajtai_to_32b(DOMAIN_NF_BIND, &digests.nf1_ajtai),
            out_commitment_0: bind_ajtai_to_32b(DOMAIN_CM_BIND, &digests.out_cm0_ajtai),
            out_commitment_1: bind_ajtai_to_32b(DOMAIN_CM_BIND, &digests.out_cm1_ajtai),
            fee: self.fee,
        };
        Ok((pub_inputs, digests))
    }
}

/// The 5 Ajtai public digests exposed in `ClientPqProof` and bound to `PublicInputs` via `BLAKE3`.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct SpendPublicDigests {
    pub merkle_root_ajtai: [Fp64; HASH_FP_ELEMS],
    pub nf0_ajtai: [Fp64; HASH_FP_ELEMS],
    pub nf1_ajtai: [Fp64; HASH_FP_ELEMS],
    pub out_cm0_ajtai: [Fp64; HASH_FP_ELEMS],
    pub out_cm1_ajtai: [Fp64; HASH_FP_ELEMS],
}

impl SpendPublicDigests {
    pub const BYTES: usize = 5 * HASH_BYTES; // 560 B

    pub fn to_bytes(&self) -> [u8; Self::BYTES] {
        let mut out = [0u8; Self::BYTES];
        out[0..HASH_BYTES].copy_from_slice(&encode_ajtai_digest(&self.merkle_root_ajtai));
        out[HASH_BYTES..2 * HASH_BYTES].copy_from_slice(&encode_ajtai_digest(&self.nf0_ajtai));
        out[2 * HASH_BYTES..3 * HASH_BYTES].copy_from_slice(&encode_ajtai_digest(&self.nf1_ajtai));
        out[3 * HASH_BYTES..4 * HASH_BYTES]
            .copy_from_slice(&encode_ajtai_digest(&self.out_cm0_ajtai));
        out[4 * HASH_BYTES..5 * HASH_BYTES]
            .copy_from_slice(&encode_ajtai_digest(&self.out_cm1_ajtai));
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CircuitError> {
        if bytes.len() != Self::BYTES {
            return Err(CircuitError::InvalidWitnessLength);
        }
        Ok(Self {
            merkle_root_ajtai: decode_ajtai_digest(bytes[0..HASH_BYTES].try_into().unwrap())?,
            nf0_ajtai: decode_ajtai_digest(bytes[HASH_BYTES..2 * HASH_BYTES].try_into().unwrap())?,
            nf1_ajtai: decode_ajtai_digest(
                bytes[2 * HASH_BYTES..3 * HASH_BYTES].try_into().unwrap(),
            )?,
            out_cm0_ajtai: decode_ajtai_digest(
                bytes[3 * HASH_BYTES..4 * HASH_BYTES].try_into().unwrap(),
            )?,
            out_cm1_ajtai: decode_ajtai_digest(
                bytes[4 * HASH_BYTES..5 * HASH_BYTES].try_into().unwrap(),
            )?,
        })
    }

    /// Verifies that these Ajtai digests match `pub_inputs` (or are all-zero for `DUMMY_NOOP_PUB`).
    pub fn verify_against_public_inputs(
        &self,
        pub_inputs: &PublicInputs,
    ) -> Result<(), CircuitError> {
        if *pub_inputs == DUMMY_NOOP_PUB {
            let zero = [Fp64::ZERO; HASH_FP_ELEMS];
            if self.merkle_root_ajtai != zero
                || self.nf0_ajtai != zero
                || self.nf1_ajtai != zero
                || self.out_cm0_ajtai != zero
                || self.out_cm1_ajtai != zero
            {
                return Err(CircuitError::PublicInputMismatch);
            }
            return Ok(());
        }
        if bind_ajtai_to_32b(DOMAIN_MROOT_BIND, &self.merkle_root_ajtai) != pub_inputs.merkle_root
            || bind_ajtai_to_32b(DOMAIN_NF_BIND, &self.nf0_ajtai) != pub_inputs.nullifier_0
            || bind_ajtai_to_32b(DOMAIN_NF_BIND, &self.nf1_ajtai) != pub_inputs.nullifier_1
            || bind_ajtai_to_32b(DOMAIN_CM_BIND, &self.out_cm0_ajtai)
                != pub_inputs.out_commitment_0
            || bind_ajtai_to_32b(DOMAIN_CM_BIND, &self.out_cm1_ajtai)
                != pub_inputs.out_commitment_1
        {
            return Err(CircuitError::PublicInputMismatch);
        }
        Ok(())
    }
}

/// Fixed witness variable offsets inside `w: [u8; CCS_NUM_VARS]`.
pub mod layout {
    use super::*;

    pub const OFF_IN_NOTE0: usize = 0;
    pub const OFF_IN_NOTE1: usize = OFF_IN_NOTE0 + NOTE_TOTAL_BITS; // 896
    pub const OFF_OUT_NOTE0: usize = OFF_IN_NOTE1 + NOTE_TOTAL_BITS; // 1,792
    pub const OFF_OUT_NOTE1: usize = OFF_OUT_NOTE0 + NOTE_TOTAL_BITS; // 2,688
    pub const OFF_NK0: usize = OFF_OUT_NOTE1 + NOTE_TOTAL_BITS; // 3,584
    pub const OFF_NK1: usize = OFF_NK0 + NK_BITS; // 3,840
    pub const OFF_FEE: usize = OFF_NK1 + NK_BITS; // 4,096
    pub const OFF_SUM_LIMB: usize = OFF_FEE + 64; // 4,160
    pub const OFF_CARRY_IN: usize = OFF_SUM_LIMB + 64; // 4,224 (15 bits)
    pub const OFF_CARRY_OUT: usize = OFF_CARRY_IN + 15; // 4,239 (30 bits)
    pub const OFF_IN_CM0: usize = OFF_CARRY_OUT + 30; // 4,269 (896 bits)
    pub const OFF_IN_CM1: usize = OFF_IN_CM0 + HASH_BITS; // 5,165 (896 bits)
    pub const OFF_ROOT: usize = OFF_IN_CM1 + HASH_BITS; // 6,061 (896 bits)

    // Path 0: 32 siblings (32*896), 31 intermediate cur (31*896), 32 dir bits
    pub const OFF_P0_SIB: usize = OFF_ROOT + HASH_BITS; // 6,957
    pub const OFF_P0_MID: usize = OFF_P0_SIB + MERKLE_DEPTH * HASH_BITS;
    pub const OFF_P0_DIR: usize = OFF_P0_MID + (MERKLE_DEPTH - 1) * HASH_BITS;

    // Path 1: 32 siblings, 31 intermediate cur, 32 dir bits
    pub const OFF_P1_SIB: usize = OFF_P0_DIR + MERKLE_DEPTH;
    pub const OFF_P1_MID: usize = OFF_P1_SIB + MERKLE_DEPTH * HASH_BITS;
    pub const OFF_P1_DIR: usize = OFF_P1_MID + (MERKLE_DEPTH - 1) * HASH_BITS;

    pub const END_CIRCUIT_VARS: usize = OFF_P1_DIR + MERKLE_DEPTH; // 119,917

    // Allocate 64 random hiding bits per active macro-block? Actually we put
    // 119,917..122,797 as binary hiding bits (`2,880` random bits = `96` bits/macro-block * 30).
    // Note: if we place blinding bits cleanly inside unused tail `119,917..122,797`,
    // all active witness vars are `0..122,797` and binary constraints cover `0..122,797`!
    pub const NUM_BINARY_VARS: usize = 122_797;
    pub const NUM_BLINDING_BITS: usize = NUM_BINARY_VARS - END_CIRCUIT_VARS; // 2,880

    #[inline]
    pub fn merkle_cur_offset(path: usize, level: usize) -> usize {
        if level == 0 {
            if path == 0 {
                OFF_IN_CM0
            } else {
                OFF_IN_CM1
            }
        } else if path == 0 {
            OFF_P0_MID + (level - 1) * HASH_BITS
        } else {
            OFF_P1_MID + (level - 1) * HASH_BITS
        }
    }

    #[inline]
    pub fn merkle_next_cur_offset(path: usize, level: usize) -> usize {
        if level == MERKLE_DEPTH - 1 {
            OFF_ROOT
        } else if path == 0 {
            OFF_P0_MID + level * HASH_BITS
        } else {
            OFF_P1_MID + level * HASH_BITS
        }
    }

    #[inline]
    pub fn merkle_sib_offset(path: usize, level: usize) -> usize {
        if path == 0 {
            OFF_P0_SIB + level * HASH_BITS
        } else {
            OFF_P1_SIB + level * HASH_BITS
        }
    }

    #[inline]
    pub fn merkle_dir_offset(path: usize, level: usize) -> usize {
        if path == 0 {
            OFF_P0_DIR + level
        } else {
            OFF_P1_DIR + level
        }
    }
}

/// Sparse non-bit constraint descriptor (explicitly covers Region 2 of CCS).
#[derive(Clone, Debug)]
struct LinearTerm {
    var: usize,
    coeff: Fp64,
}

#[derive(Clone, Debug)]
enum ExplicitConstraint {
    /// `sum_j coeff * w[var] + constant == 0` (encoded as `0 * 0 - (C) == 0` via `M_C w + b_C`)
    Linear {
        terms: Vec<LinearTerm>,
        constant: Fp64,
    },
    /// `w[a] * w[b] == 0`
    ProductZero { a: usize, b: usize },
    /// Ajtai Merkle transition `(path, level, row)`:
    /// `w[d] * ((A_L - A_R) (sib - cur))_r - (next_cur_r - (A_L cur + A_R sib)_r) == 0`
    MerkleRow {
        path: usize,
        level: usize,
        row: usize,
    },
}

/// Compiled `SuperNeo` spend CCS descriptor (compact, `no_std`, zero 25 MiB term blowup).
pub struct SpendCcs {
    pub num_explicit: usize,
    constraints: Vec<ExplicitConstraint>,
}

impl SpendCcs {
    pub fn build(
        params: &CircuitParams,
        pub_inputs: &PublicInputs,
        digests: &SpendPublicDigests,
    ) -> Self {
        let mut constraints = Vec::with_capacity(1400);

        // 1. Input note commitments: A_note * in_note_j - in_cm_j == 0 (2 * 14 = 28)
        for (note_off, cm_off) in [
            (layout::OFF_IN_NOTE0, layout::OFF_IN_CM0),
            (layout::OFF_IN_NOTE1, layout::OFF_IN_CM1),
        ] {
            for r in 0..HASH_FP_ELEMS {
                let mut terms = Vec::with_capacity(NOTE_TOTAL_BITS + 64);
                let row = &params.a_note[r * NOTE_TOTAL_BITS..(r + 1) * NOTE_TOTAL_BITS];
                for (c, &coeff) in row.iter().enumerate() {
                    if coeff != Fp64::ZERO {
                        terms.push(LinearTerm {
                            var: note_off + c,
                            coeff,
                        });
                    }
                }
                add_bits_to_fp_terms(&mut terms, cm_off + r * 64, Fp64::ONE.neg());
                constraints.push(ExplicitConstraint::Linear {
                    terms,
                    constant: Fp64::ZERO,
                });
            }
        }

        // 2. Output note commitments: A_note * out_note_j - out_cm_j_ajtai == 0 (28)
        for (note_off, out_dig) in [
            (layout::OFF_OUT_NOTE0, &digests.out_cm0_ajtai),
            (layout::OFF_OUT_NOTE1, &digests.out_cm1_ajtai),
        ] {
            for r in 0..HASH_FP_ELEMS {
                let mut terms = Vec::with_capacity(NOTE_TOTAL_BITS);
                let row = &params.a_note[r * NOTE_TOTAL_BITS..(r + 1) * NOTE_TOTAL_BITS];
                for (c, &coeff) in row.iter().enumerate() {
                    if coeff != Fp64::ZERO {
                        terms.push(LinearTerm {
                            var: note_off + c,
                            coeff,
                        });
                    }
                }
                constraints.push(ExplicitConstraint::Linear {
                    terms,
                    constant: out_dig[r].neg(),
                });
            }
        }

        // 3. Lattice-PRF nullifiers: A_prf * [nk_j || rho_j] - nf_j_ajtai == 0 (28)
        for (nk_off, rho_off, nf_dig) in [
            (layout::OFF_NK0, layout::OFF_IN_NOTE0 + 384, &digests.nf0_ajtai),
            (layout::OFF_NK1, layout::OFF_IN_NOTE1 + 384, &digests.nf1_ajtai),
        ] {
            for r in 0..HASH_FP_ELEMS {
                let mut terms = Vec::with_capacity(PRF_INPUT_BITS);
                let row = &params.a_prf[r * PRF_INPUT_BITS..(r + 1) * PRF_INPUT_BITS];
                for c in 0..NK_BITS {
                    if row[c] != Fp64::ZERO {
                        terms.push(LinearTerm {
                            var: nk_off + c,
                            coeff: row[c],
                        });
                    }
                }
                for c in 0..NOTE_RHO_BITS {
                    if row[NK_BITS + c] != Fp64::ZERO {
                        terms.push(LinearTerm {
                            var: rho_off + c,
                            coeff: row[NK_BITS + c],
                        });
                    }
                }
                constraints.push(ExplicitConstraint::Linear {
                    terms,
                    constant: nf_dig[r].neg(),
                });
            }
        }

        // 4. Two depth-32 Ajtai Merkle paths (2 * 32 * 14 = 896)
        for path in 0..2 {
            for level in 0..MERKLE_DEPTH {
                for row in 0..HASH_FP_ELEMS {
                    constraints.push(ExplicitConstraint::MerkleRow { path, level, row });
                }
            }
        }

        // 5. Merkle root bit-packing equality to merkle_root_ajtai (14)
        for r in 0..HASH_FP_ELEMS {
            let mut terms = Vec::with_capacity(64);
            add_bits_to_fp_terms(&mut terms, layout::OFF_ROOT + r * 64, Fp64::ONE);
            constraints.push(ExplicitConstraint::Linear {
                terms,
                constant: digests.merkle_root_ajtai[r].neg(),
            });
        }

        // 6. Public fee bit constraints (64)
        for b in 0..64 {
            let bit_val = Fp64::from_u64((pub_inputs.fee >> b) & 1);
            constraints.push(ExplicitConstraint::Linear {
                terms: vec![LinearTerm {
                    var: layout::OFF_FEE + b,
                    coeff: Fp64::ONE,
                }],
                constant: bit_val.neg(),
            });
        }

        // 7. 64-bit balance conservation via 16 4-bit limbs (32 linear + 15 carry exclusion)
        let sixteen = Fp64::from_u64(16);
        for k in 0..16 {
            // LHS: in0_limb[k] + in1_limb[k] + c_in[k] - sum_limb[k] - 16*c_in[k+1] == 0
            let mut lhs = Vec::with_capacity(14);
            add_4bit_limb_terms(&mut lhs, layout::OFF_IN_NOTE0 + k * 4, Fp64::ONE);
            add_4bit_limb_terms(&mut lhs, layout::OFF_IN_NOTE1 + k * 4, Fp64::ONE);
            add_4bit_limb_terms(&mut lhs, layout::OFF_SUM_LIMB + k * 4, Fp64::ONE.neg());
            if k > 0 {
                lhs.push(LinearTerm {
                    var: layout::OFF_CARRY_IN + (k - 1),
                    coeff: Fp64::ONE,
                });
            }
            if k < 15 {
                lhs.push(LinearTerm {
                    var: layout::OFF_CARRY_IN + k,
                    coeff: sixteen.neg(),
                });
            }
            constraints.push(ExplicitConstraint::Linear {
                terms: lhs,
                constant: Fp64::ZERO,
            });

            // RHS: out0_limb[k] + out1_limb[k] + fee_limb[k] + c_out[k] - sum_limb[k] - 16*c_out[k+1] == 0
            let mut rhs = Vec::with_capacity(20);
            add_4bit_limb_terms(&mut rhs, layout::OFF_OUT_NOTE0 + k * 4, Fp64::ONE);
            add_4bit_limb_terms(&mut rhs, layout::OFF_OUT_NOTE1 + k * 4, Fp64::ONE);
            add_4bit_limb_terms(&mut rhs, layout::OFF_FEE + k * 4, Fp64::ONE);
            add_4bit_limb_terms(&mut rhs, layout::OFF_SUM_LIMB + k * 4, Fp64::ONE.neg());
            if k > 0 {
                rhs.push(LinearTerm {
                    var: layout::OFF_CARRY_OUT + 2 * (k - 1),
                    coeff: Fp64::ONE,
                });
                rhs.push(LinearTerm {
                    var: layout::OFF_CARRY_OUT + 2 * (k - 1) + 1,
                    coeff: Fp64::TWO,
                });
            }
            if k < 15 {
                rhs.push(LinearTerm {
                    var: layout::OFF_CARRY_OUT + 2 * k,
                    coeff: sixteen.neg(),
                });
                rhs.push(LinearTerm {
                    var: layout::OFF_CARRY_OUT + 2 * k + 1,
                    coeff: Fp64::from_u64(32).neg(),
                });
                constraints.push(ExplicitConstraint::ProductZero {
                    a: layout::OFF_CARRY_OUT + 2 * k,
                    b: layout::OFF_CARRY_OUT + 2 * k + 1,
                });
            }
            constraints.push(ExplicitConstraint::Linear {
                terms: rhs,
                constant: Fp64::ZERO,
            });
        }

        // 8. Asset-id equality: in0.asset == in1.asset == out0.asset == out1.asset (192)
        for other_off in [
            layout::OFF_IN_NOTE1 + 64,
            layout::OFF_OUT_NOTE0 + 64,
            layout::OFF_OUT_NOTE1 + 64,
        ] {
            for b in 0..64 {
                constraints.push(ExplicitConstraint::Linear {
                    terms: vec![
                        LinearTerm {
                            var: layout::OFF_IN_NOTE0 + 64 + b,
                            coeff: Fp64::ONE,
                        },
                        LinearTerm {
                            var: other_off + b,
                            coeff: Fp64::ONE.neg(),
                        },
                    ],
                    constant: Fp64::ZERO,
                });
            }
        }

        let num_explicit = constraints.len();
        debug_assert!(layout::NUM_BINARY_VARS + num_explicit <= CCS_NUM_CONS);
        Self {
            num_explicit,
            constraints,
        }
    }

    /// Evaluates `(M_A w + b_A, M_B w + b_B, M_C w + b_C)` across all `CCS_NUM_CONS = 2^17` rows
    /// and verifies every constraint equals zero.
    pub fn eval_and_check_witness(
        &self,
        params: &CircuitParams,
        w: &[u8],
    ) -> Result<(Vec<Fp64Ext2>, Vec<Fp64Ext2>, Vec<Fp64Ext2>), CircuitError> {
        if w.len() != CCS_NUM_VARS {
            return Err(CircuitError::InvalidWitnessLength);
        }
        let mut a = vec![Fp64Ext2::ZERO; CCS_NUM_CONS];
        let mut b = vec![Fp64Ext2::ZERO; CCS_NUM_CONS];
        let mut c = vec![Fp64Ext2::ZERO; CCS_NUM_CONS];

        // Region 1: bit constraints w_i * (w_i - 1) == 0
        for i in 0..layout::NUM_BINARY_VARS {
            let wi = w[i];
            if wi > 1 {
                return Err(CircuitError::ConstraintUnsatisfied(i));
            }
            let fp = Fp64::from_canonical_u64(wi as u64);
            a[i] = Fp64Ext2::from_base(fp);
            b[i] = Fp64Ext2::from_base(fp.sub(Fp64::ONE));
        }

        // Region 2: explicit sparse & Merkle constraints
        for (idx, con) in self.constraints.iter().enumerate() {
            let row_idx = layout::NUM_BINARY_VARS + idx;
            match con {
                ExplicitConstraint::Linear { terms, constant } => {
                    let mut acc = *constant;
                    for t in terms {
                        if w[t.var] != 0 {
                            acc = acc.add(t.coeff);
                        }
                    }
                    if acc != Fp64::ZERO {
                        return Err(CircuitError::ConstraintUnsatisfied(row_idx));
                    }
                    c[row_idx] = Fp64Ext2::from_base(acc);
                }
                ExplicitConstraint::ProductZero { a: va, b: vb } => {
                    let fa = Fp64::from_canonical_u64(w[*va] as u64);
                    let fb = Fp64::from_canonical_u64(w[*vb] as u64);
                    if fa.mul(fb) != Fp64::ZERO {
                        return Err(CircuitError::ConstraintUnsatisfied(row_idx));
                    }
                    a[row_idx] = Fp64Ext2::from_base(fa);
                    b[row_idx] = Fp64Ext2::from_base(fb);
                }
                ExplicitConstraint::MerkleRow { path, level, row } => {
                    let cur_off = layout::merkle_cur_offset(*path, *level);
                    let next_off = layout::merkle_next_cur_offset(*path, *level);
                    let sib_off = layout::merkle_sib_offset(*path, *level);
                    let dir_off = layout::merkle_dir_offset(*path, *level);

                    let d = Fp64::from_canonical_u64(w[dir_off] as u64);
                    let mat_row = &params.a_merkle[*row * MERKLE_INPUT_BITS..(*row + 1) * MERKLE_INPUT_BITS];
                    let (a_l, a_r) = mat_row.split_at(HASH_BITS);

                    let mut y0 = Fp64::ZERO;
                    let mut delta = Fp64::ZERO;
                    for k in 0..HASH_BITS {
                        let wk_cur = w[cur_off + k];
                        let wk_sib = w[sib_off + k];
                        if wk_cur != 0 {
                            y0 = y0.add(a_l[k]);
                            delta = delta.sub(a_l[k]).add(a_r[k]);
                        }
                        if wk_sib != 0 {
                            y0 = y0.add(a_r[k]);
                            delta = delta.add(a_l[k]).sub(a_r[k]);
                        }
                    }
                    let mut next_val = Fp64::ZERO;
                    let mut pow2 = Fp64::ONE;
                    for bit in 0..64 {
                        if w[next_off + *row * 64 + bit] != 0 {
                            next_val = next_val.add(pow2);
                        }
                        pow2 = pow2.double();
                    }
                    let rhs = next_val.sub(y0);
                    if d.mul(delta) != rhs {
                        return Err(CircuitError::ConstraintUnsatisfied(row_idx));
                    }
                    a[row_idx] = Fp64Ext2::from_base(d);
                    b[row_idx] = Fp64Ext2::from_base(delta);
                    c[row_idx] = Fp64Ext2::from_base(rhs);
                }
            }
        }

        Ok((a, b, c))
    }

    /// Computes `(q_1, const_eval)` for `r_1 in (F_{p^2})^{17}` and batching challenge `eta`:
    /// `q_1 = (M_A^T + eta * M_B^T + eta^2 * M_C^T) eq(r_1)`
    /// `const_eval = <eq(r_1), b_A + eta * b_B + eta^2 * b_C>`
    /// Used identically by both prover and verifier!
    pub fn fold_eval_query(
        &self,
        params: &CircuitParams,
        eq_r1: &[Fp64Ext2],
        eta: Fp64Ext2,
    ) -> (Vec<Fp64Ext2>, Fp64Ext2) {
        debug_assert_eq!(eq_r1.len(), CCS_NUM_CONS);
        let eta2 = eta * eta;
        let mut q1 = vec![Fp64Ext2::ZERO; CCS_NUM_VARS];
        let mut const_eval = Fp64Ext2::ZERO;

        // Region 1: bit constraints A_i = w_i, B_i = w_i - 1, C_i = 0
        let one_plus_eta = Fp64Ext2::ONE + eta;
        for i in 0..layout::NUM_BINARY_VARS {
            let eq_i = eq_r1[i];
            q1[i] += eq_i * one_plus_eta;
            // b_B[i] = -1 -> const_eval -= eta * eq_i
            const_eval -= eq_i * eta;
        }

        // Region 2: explicit sparse & Merkle constraints
        for (idx, con) in self.constraints.iter().enumerate() {
            let eq_i = eq_r1[layout::NUM_BINARY_VARS + idx];
            match con {
                ExplicitConstraint::Linear { terms, constant } => {
                    let scaled = eq_i * eta2;
                    for t in terms {
                        q1[t.var] += scaled.mul_base(t.coeff);
                    }
                    const_eval += scaled.mul_base(*constant);
                }
                ExplicitConstraint::ProductZero { a, b } => {
                    q1[*a] += eq_i;
                    q1[*b] += eq_i * eta;
                }
                ExplicitConstraint::MerkleRow { path, level, row } => {
                    let cur_off = layout::merkle_cur_offset(*path, *level);
                    let next_off = layout::merkle_next_cur_offset(*path, *level);
                    let sib_off = layout::merkle_sib_offset(*path, *level);
                    let dir_off = layout::merkle_dir_offset(*path, *level);

                    // A term: d
                    q1[dir_off] += eq_i;

                    // B term: sum_k (a_l[k] - a_r[k]) * (sib_k - cur_k)
                    let eq_b = eq_i * eta;
                    // C term: next_cur - sum (a_l cur + a_r sib)
                    let eq_c = eq_i * eta2;

                    let mat_row = &params.a_merkle[*row * MERKLE_INPUT_BITS..(*row + 1) * MERKLE_INPUT_BITS];
                    let (a_l, a_r) = mat_row.split_at(HASH_BITS);

                    for k in 0..HASH_BITS {
                        let diff = a_l[k].sub(a_r[k]);
                        // cur contribution: -eq_b * diff - eq_c * a_l[k]
                        q1[cur_off + k] -= eq_b.mul_base(diff) + eq_c.mul_base(a_l[k]);
                        // sib contribution: +eq_b * diff - eq_c * a_r[k]
                        q1[sib_off + k] += eq_b.mul_base(diff) - eq_c.mul_base(a_r[k]);
                    }
                    let mut pow2 = Fp64::ONE;
                    for bit in 0..64 {
                        q1[next_off + *row * 64 + bit] += eq_c.mul_base(pow2);
                        pow2 = pow2.double();
                    }
                }
            }
        }

        (q1, const_eval)
    }
}

fn add_bits_to_fp_terms(terms: &mut Vec<LinearTerm>, bit_off: usize, scale: Fp64) {
    let mut pow2 = scale;
    for b in 0..64 {
        terms.push(LinearTerm {
            var: bit_off + b,
            coeff: pow2,
        });
        pow2 = pow2.double();
    }
}

fn add_4bit_limb_terms(terms: &mut Vec<LinearTerm>, bit_off: usize, scale: Fp64) {
    let mut pow2 = scale;
    for b in 0..4 {
        terms.push(LinearTerm {
            var: bit_off + b,
            coeff: pow2,
        });
        pow2 = pow2.double();
    }
}

/// Builds the binary witness vector `w: Vec<u8>` (length `CCS_NUM_VARS = 131,072`)
/// and `SpendPublicDigests` from a `SpendWitness`.
pub fn build_ccs_witness(
    witness: &SpendWitness,
    params: &CircuitParams,
    pub_inputs: &PublicInputs,
    blinding_seed_32b: &[u8; 32],
) -> Result<(Vec<u8>, SpendPublicDigests), CircuitError> {
    if witness.in_notes[0].asset_id != witness.in_notes[1].asset_id
        || witness.in_notes[0].asset_id != witness.out_notes[0].asset_id
        || witness.in_notes[0].asset_id != witness.out_notes[1].asset_id
    {
        return Err(CircuitError::AssetMismatch);
    }
    if witness.fee != pub_inputs.fee {
        return Err(CircuitError::PublicInputMismatch);
    }
    let lhs_total = (witness.in_notes[0].value as u128) + (witness.in_notes[1].value as u128);
    let rhs_total = (witness.out_notes[0].value as u128)
        + (witness.out_notes[1].value as u128)
        + (witness.fee as u128);
    if lhs_total != rhs_total {
        return Err(CircuitError::BalanceMismatch);
    }

    let in_cm0 = params.ajtai_note_commit(&witness.in_notes[0]);
    let in_cm1 = params.ajtai_note_commit(&witness.in_notes[1]);
    let out_cm0 = params.ajtai_note_commit(&witness.out_notes[0]);
    let out_cm1 = params.ajtai_note_commit(&witness.out_notes[1]);
    let nf0 = params.ajtai_prf_nullifier(&witness.nk[0], &witness.in_notes[0].rho);
    let nf1 = params.ajtai_prf_nullifier(&witness.nk[1], &witness.in_notes[1].rho);

    let root0 = witness.merkle_paths[0].compute_root(params, &in_cm0)?;
    let root1 = witness.merkle_paths[1].compute_root(params, &in_cm1)?;
    if root0 != root1 {
        return Err(CircuitError::InvalidMerklePath);
    }

    let digests = SpendPublicDigests {
        merkle_root_ajtai: root0,
        nf0_ajtai: nf0,
        nf1_ajtai: nf1,
        out_cm0_ajtai: out_cm0,
        out_cm1_ajtai: out_cm1,
    };
    digests.verify_against_public_inputs(pub_inputs)?;

    let mut w = vec![0u8; CCS_NUM_VARS];

    w[layout::OFF_IN_NOTE0..layout::OFF_IN_NOTE0 + NOTE_TOTAL_BITS]
        .copy_from_slice(&witness.in_notes[0].to_bits());
    w[layout::OFF_IN_NOTE1..layout::OFF_IN_NOTE1 + NOTE_TOTAL_BITS]
        .copy_from_slice(&witness.in_notes[1].to_bits());
    w[layout::OFF_OUT_NOTE0..layout::OFF_OUT_NOTE0 + NOTE_TOTAL_BITS]
        .copy_from_slice(&witness.out_notes[0].to_bits());
    w[layout::OFF_OUT_NOTE1..layout::OFF_OUT_NOTE1 + NOTE_TOTAL_BITS]
        .copy_from_slice(&witness.out_notes[1].to_bits());
    unpack_bytes_bits(&witness.nk[0], &mut w[layout::OFF_NK0..layout::OFF_NK0 + NK_BITS]);
    unpack_bytes_bits(&witness.nk[1], &mut w[layout::OFF_NK1..layout::OFF_NK1 + NK_BITS]);
    unpack_u64_bits(witness.fee, &mut w[layout::OFF_FEE..layout::OFF_FEE + 64]);

    // 4-bit limb balance conservation witness
    let mut c_in = 0u64;
    let mut c_out = 0u64;
    for k in 0..16 {
        let in0_k = (witness.in_notes[0].value >> (4 * k)) & 0xF;
        let in1_k = (witness.in_notes[1].value >> (4 * k)) & 0xF;
        let out0_k = (witness.out_notes[0].value >> (4 * k)) & 0xF;
        let out1_k = (witness.out_notes[1].value >> (4 * k)) & 0xF;
        let fee_k = (witness.fee >> (4 * k)) & 0xF;

        let s_in = in0_k + in1_k + c_in;
        let sum_limb = s_in & 0xF;
        c_in = s_in >> 4;

        let s_out = out0_k + out1_k + fee_k + c_out;
        let out_limb = s_out & 0xF;
        debug_assert_eq!(sum_limb, out_limb);
        c_out = s_out >> 4;

        for b in 0..4 {
            w[layout::OFF_SUM_LIMB + 4 * k + b] = ((sum_limb >> b) & 1) as u8;
        }
        if k < 15 {
            w[layout::OFF_CARRY_IN + k] = (c_in & 1) as u8;
            w[layout::OFF_CARRY_OUT + 2 * k] = (c_out & 1) as u8;
            w[layout::OFF_CARRY_OUT + 2 * k + 1] = ((c_out >> 1) & 1) as u8;
        } else {
            debug_assert_eq!(c_in, 0);
            debug_assert_eq!(c_out, 0);
        }
    }

    unpack_fp_slice_bits(&in_cm0, &mut w[layout::OFF_IN_CM0..layout::OFF_IN_CM0 + HASH_BITS]);
    unpack_fp_slice_bits(&in_cm1, &mut w[layout::OFF_IN_CM1..layout::OFF_IN_CM1 + HASH_BITS]);
    unpack_fp_slice_bits(&root0, &mut w[layout::OFF_ROOT..layout::OFF_ROOT + HASH_BITS]);

    for path in 0..2 {
        let mut cur = if path == 0 { in_cm0 } else { in_cm1 };
        for level in 0..MERKLE_DEPTH {
            let d = witness.merkle_paths[path].dir_bits[level];
            let sib = &witness.merkle_paths[path].siblings[level];
            w[layout::merkle_dir_offset(path, level)] = d;
            let sib_off = layout::merkle_sib_offset(path, level);
            unpack_fp_slice_bits(sib, &mut w[sib_off..sib_off + HASH_BITS]);

            cur = if d == 0 {
                params.ajtai_merkle_compress(&cur, sib)
            } else {
                params.ajtai_merkle_compress(sib, &cur)
            };
            let next_off = layout::merkle_next_cur_offset(path, level);
            unpack_fp_slice_bits(&cur, &mut w[next_off..next_off + HASH_BITS]);
        }
    }

    // Fill binary blinding slots (119,917..122,797) deterministically from blinding_seed_32b
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"LNPS-SPEND-BLIND");
    hasher.update(blinding_seed_32b);
    let mut xof = hasher.finalize_xof();
    let num_blind_bytes = layout::NUM_BLINDING_BITS.div_ceil(8);
    let mut blind_bytes = vec![0u8; num_blind_bytes];
    xof.fill(&mut blind_bytes);
    for idx in 0..layout::NUM_BLINDING_BITS {
        w[layout::END_CIRCUIT_VARS + idx] = (blind_bytes[idx / 8] >> (idx % 8)) & 1;
    }

    Ok((w, digests))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha20Rng;

    pub fn sample_valid_spend(params: &CircuitParams, seed: u64) -> (SpendWitness, PublicInputs) {
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let asset_id = 7u64;
        let v_in0 = 1_000_000_000_000u64;
        let v_in1 = 2_500_000_000_000u64;
        let fee = 123_456u64;
        let v_out0 = 2_000_000_000_000u64;
        let v_out1 = v_in0 + v_in1 - v_out0 - fee;

        let mut in0 = NoteWitness {
            value: v_in0,
            asset_id,
            ..Default::default()
        };
        let mut in1 = NoteWitness {
            value: v_in1,
            asset_id,
            ..Default::default()
        };
        let mut out0 = NoteWitness {
            value: v_out0,
            asset_id,
            ..Default::default()
        };
        let mut out1 = NoteWitness {
            value: v_out1,
            asset_id,
            ..Default::default()
        };
        rng.fill(&mut in0.owner_pk);
        rng.fill(&mut in0.rho);
        rng.fill(&mut in0.r_cm);
        rng.fill(&mut in1.owner_pk);
        rng.fill(&mut in1.rho);
        rng.fill(&mut in1.r_cm);
        rng.fill(&mut out0.owner_pk);
        rng.fill(&mut out0.rho);
        rng.fill(&mut out0.r_cm);
        rng.fill(&mut out1.owner_pk);
        rng.fill(&mut out1.rho);
        rng.fill(&mut out1.r_cm);

        let mut nk = [[0u8; 32]; 2];
        rng.fill(&mut nk[0]);
        rng.fill(&mut nk[1]);

        let cm0 = params.ajtai_note_commit(&in0);
        let cm1 = params.ajtai_note_commit(&in1);

        // Build two valid depth-32 Merkle paths converging at a shared root
        // (e.g. sharing top levels or merging at level 31 left/right!)
        let mut path0 = MerklePath::default();
        let mut path1 = MerklePath::default();
        let mut cur0 = cm0;
        let mut cur1 = cm1;
        for lvl in 0..MERKLE_DEPTH - 1 {
            path0.dir_bits[lvl] = rng.gen_range(0..=1);
            path1.dir_bits[lvl] = rng.gen_range(0..=1);
            for r in 0..HASH_FP_ELEMS {
                path0.siblings[lvl][r] = Fp64::from_u64(rng.r#gen());
                path1.siblings[lvl][r] = Fp64::from_u64(rng.r#gen());
            }
            cur0 = if path0.dir_bits[lvl] == 0 {
                params.ajtai_merkle_compress(&cur0, &path0.siblings[lvl])
            } else {
                params.ajtai_merkle_compress(&path0.siblings[lvl], &cur0)
            };
            cur1 = if path1.dir_bits[lvl] == 0 {
                params.ajtai_merkle_compress(&cur1, &path1.siblings[lvl])
            } else {
                params.ajtai_merkle_compress(&path1.siblings[lvl], &cur1)
            };
        }
        // Merge at level 31: path0 is left (dir=0, sib=cur1), path1 is right (dir=1, sib=cur0)
        path0.dir_bits[MERKLE_DEPTH - 1] = 0;
        path0.siblings[MERKLE_DEPTH - 1] = cur1;
        path1.dir_bits[MERKLE_DEPTH - 1] = 1;
        path1.siblings[MERKLE_DEPTH - 1] = cur0;

        let witness = SpendWitness {
            in_notes: [in0, in1],
            out_notes: [out0, out1],
            nk,
            merkle_paths: [path0, path1],
            fee,
        };
        let (pub_inputs, _) = witness.compute_public_inputs(params).unwrap();
        (witness, pub_inputs)
    }

    #[test]
    fn spend_ccs_satisfies_valid_and_dummy_and_rejects_forged() {
        let params = CircuitParams::from_seed([0x42u8; 32]);
        let (witness, pub_inputs) = sample_valid_spend(&params, 0x1234_5678);
        let (mut w, digests) =
            build_ccs_witness(&witness, &params, &pub_inputs, &[0x11u8; 32]).unwrap();
        let ccs = SpendCcs::build(&params, &pub_inputs, &digests);
        let (a, b, c) = ccs.eval_and_check_witness(&params, &w).unwrap();
        assert_eq!(a.len(), CCS_NUM_CONS);

        // Verify fold_eval_query agrees with <eq(r1), A w + b_A> + eta <eq(r1), B w + b_B> + eta^2 <eq(r1), C w + b_C>
        let mut rng = ChaCha20Rng::seed_from_u64(0x9999);
        let mut r1 = [Fp64Ext2::ZERO; CCS_LOG_VARS];
        for r in &mut r1 {
            *r = Fp64Ext2::new(Fp64::from_u64(rng.r#gen()), Fp64::from_u64(rng.r#gen()));
        }
        let eta = Fp64Ext2::new(Fp64::from_u64(rng.r#gen()), Fp64::from_u64(rng.r#gen()));
        let mut eq_r1 = vec![Fp64Ext2::ONE; CCS_NUM_CONS];
        for (bit, &r) in r1.iter().enumerate() {
            let one_minus_r = Fp64Ext2::ONE - r;
            let stride = 1usize << bit;
            for base in (0..CCS_NUM_CONS).step_by(stride * 2) {
                for j in 0..stride {
                    let v = eq_r1[base + j];
                    eq_r1[base + j] = v * one_minus_r;
                    eq_r1[base + j + stride] = v * r;
                }
            }
        }
        let (q1, const_eval) = ccs.fold_eval_query(&params, &eq_r1, eta);
        let mut lhs = const_eval;
        for i in 0..CCS_NUM_VARS {
            if w[i] != 0 {
                lhs += q1[i];
            }
        }
        let eta2 = eta * eta;
        let mut rhs = Fp64Ext2::ZERO;
        for i in 0..CCS_NUM_CONS {
            rhs += eq_r1[i] * (a[i] + eta * b[i] + eta2 * c[i]);
        }
        assert_eq!(lhs, rhs, "fold_eval_query mismatch!");

        // Flip 1 bit of witness -> must fail constraint check
        w[layout::OFF_IN_NOTE0 + 5] ^= 1;
        assert!(ccs.eval_and_check_witness(&params, &w).is_err());

        // Balance overflow / mismatch must fail witness builder
        let mut bad_wit = witness.clone();
        bad_wit.out_notes[0].value += 1;
        assert!(matches!(
            build_ccs_witness(&bad_wit, &params, &pub_inputs, &[0x11u8; 32]),
            Err(CircuitError::BalanceMismatch)
        ));

        // DUMMY_NOOP_PUB must succeed cleanly
        let dummy = SpendWitness::dummy_noop();
        let (w_d, dig_d) =
            build_ccs_witness(&dummy, &params, &DUMMY_NOOP_PUB, &[0x22u8; 32]).unwrap();
        let ccs_d = SpendCcs::build(&params, &DUMMY_NOOP_PUB, &dig_d);
        ccs_d.eval_and_check_witness(&params, &w_d).unwrap();
    }
}
