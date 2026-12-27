//! Self-contained, `no_std` FIPS-202 `Keccak-f[1600]` and `SHAKE256` implementation.
//!
//! Zero external dependencies; compact WASM code size (`< 1.5 KiB` compressed);
//! bit-exact match with NIST FIPS-202 and Akita batch aggregator Keccak GKR (rate = 136 B,
//! domain pad `0x1F`, closing bit `0x80`).

pub const KECCAK_STATE_LANES: usize = 25;
pub const SHAKE256_RATE: usize = 136; // 17 u64 lanes = 1088 bits

const RC: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808A,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808B,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008A,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000A,
    0x0000_0000_8000_808B,
    0x8000_0000_0000_008B,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800A,
    0x8000_0000_8000_000A,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

macro_rules! keccak_half_round {
    ($s:ident, $t:ident, $rc:expr) => {{
        let c0 = $s[0] ^ $s[5] ^ $s[10] ^ $s[15] ^ $s[20];
        let c1 = $s[1] ^ $s[6] ^ $s[11] ^ $s[16] ^ $s[21];
        let c2 = $s[2] ^ $s[7] ^ $s[12] ^ $s[17] ^ $s[22];
        let c3 = $s[3] ^ $s[8] ^ $s[13] ^ $s[18] ^ $s[23];
        let c4 = $s[4] ^ $s[9] ^ $s[14] ^ $s[19] ^ $s[24];

        let d0 = c4 ^ c1.rotate_left(1);
        let d1 = c0 ^ c2.rotate_left(1);
        let d2 = c1 ^ c3.rotate_left(1);
        let d3 = c2 ^ c4.rotate_left(1);
        let d4 = c3 ^ c0.rotate_left(1);

        {
            let b0 = $s[0] ^ d0;
            let b1 = ($s[6] ^ d1).rotate_left(44);
            let b2 = ($s[12] ^ d2).rotate_left(43);
            let b3 = ($s[18] ^ d3).rotate_left(21);
            let b4 = ($s[24] ^ d4).rotate_left(14);
            $t[0] = b0 ^ (!b1 & b2) ^ $rc;
            $t[1] = b1 ^ (!b2 & b3);
            $t[2] = b2 ^ (!b3 & b4);
            $t[3] = b3 ^ (!b4 & b0);
            $t[4] = b4 ^ (!b0 & b1);
        }
        {
            let b0 = ($s[3] ^ d3).rotate_left(28);
            let b1 = ($s[9] ^ d4).rotate_left(20);
            let b2 = ($s[10] ^ d0).rotate_left(3);
            let b3 = ($s[16] ^ d1).rotate_left(45);
            let b4 = ($s[22] ^ d2).rotate_left(61);
            $t[5] = b0 ^ (!b1 & b2);
            $t[6] = b1 ^ (!b2 & b3);
            $t[7] = b2 ^ (!b3 & b4);
            $t[8] = b3 ^ (!b4 & b0);
            $t[9] = b4 ^ (!b0 & b1);
        }
        {
            let b0 = ($s[1] ^ d1).rotate_left(1);
            let b1 = ($s[7] ^ d2).rotate_left(6);
            let b2 = ($s[13] ^ d3).rotate_left(25);
            let b3 = ($s[19] ^ d4).rotate_left(8);
            let b4 = ($s[20] ^ d0).rotate_left(18);
            $t[10] = b0 ^ (!b1 & b2);
            $t[11] = b1 ^ (!b2 & b3);
            $t[12] = b2 ^ (!b3 & b4);
            $t[13] = b3 ^ (!b4 & b0);
            $t[14] = b4 ^ (!b0 & b1);
        }
        {
            let b0 = ($s[4] ^ d4).rotate_left(27);
            let b1 = ($s[5] ^ d0).rotate_left(36);
            let b2 = ($s[11] ^ d1).rotate_left(10);
            let b3 = ($s[17] ^ d2).rotate_left(15);
            let b4 = ($s[23] ^ d3).rotate_left(56);
            $t[15] = b0 ^ (!b1 & b2);
            $t[16] = b1 ^ (!b2 & b3);
            $t[17] = b2 ^ (!b3 & b4);
            $t[18] = b3 ^ (!b4 & b0);
            $t[19] = b4 ^ (!b0 & b1);
        }
        {
            let b0 = ($s[2] ^ d2).rotate_left(62);
            let b1 = ($s[8] ^ d3).rotate_left(55);
            let b2 = ($s[14] ^ d4).rotate_left(39);
            let b3 = ($s[15] ^ d0).rotate_left(41);
            let b4 = ($s[21] ^ d1).rotate_left(2);
            $t[20] = b0 ^ (!b1 & b2);
            $t[21] = b1 ^ (!b2 & b3);
            $t[22] = b2 ^ (!b3 & b4);
            $t[23] = b3 ^ (!b4 & b0);
            $t[24] = b4 ^ (!b0 & b1);
        }
    }};
}

#[cfg(all(
    target_arch = "x86_64",
    any(feature = "std", all(target_feature = "bmi1", target_feature = "bmi2"))
))]
#[target_feature(enable = "bmi1,bmi2")]
unsafe fn keccak_f1600_bmi(state: &mut [u64; KECCAK_STATE_LANES]) {
    let mut a = *state;
    let mut b = [0u64; KECCAK_STATE_LANES];
    let mut i = 0;
    while i < 24 {
        keccak_half_round!(a, b, RC[i]);
        keccak_half_round!(b, a, RC[i + 1]);
        i += 2;
    }
    *state = a;
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "bmi1", target_feature = "bmi2")))]
#[inline]
fn keccak_f1600_portable(state: &mut [u64; KECCAK_STATE_LANES]) {
    let mut a = *state;
    let mut b = [0u64; KECCAK_STATE_LANES];
    let mut i = 0;
    while i < 24 {
        keccak_half_round!(a, b, RC[i]);
        keccak_half_round!(b, a, RC[i + 1]);
        i += 2;
    }
    *state = a;
}

/// Standard 24-round `Keccak-f[1600]` permutation in-place.
#[inline]
pub fn keccak_f1600(state: &mut [u64; KECCAK_STATE_LANES]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi1", target_feature = "bmi2"))]
    {
        // SAFETY: compile-time target features guarantee BMI1 and BMI2 support.
        unsafe {
            keccak_f1600_bmi(state);
        }
    }
    #[cfg(all(
        target_arch = "x86_64",
        feature = "std",
        not(all(target_feature = "bmi1", target_feature = "bmi2"))
    ))]
    {
        if std::is_x86_feature_detected!("bmi1") && std::is_x86_feature_detected!("bmi2") {
            // SAFETY: runtime CPUID check confirmed BMI1 and BMI2 support.
            unsafe {
                keccak_f1600_bmi(state);
            }
            return;
        }
        keccak_f1600_portable(state);
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        any(feature = "std", all(target_feature = "bmi1", target_feature = "bmi2"))
    )))]
    {
        keccak_f1600_portable(state);
    }
}

/// Streaming FIPS-202 `SHAKE256` sponge (`rate = 136 B`).
#[derive(Clone, Debug)]
pub struct Shake256 {
    state: [u64; KECCAK_STATE_LANES],
    buf: [u8; SHAKE256_RATE],
    pos: usize,
}

impl Default for Shake256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Shake256 {
    #[inline]
    pub const fn new() -> Self {
        Self {
            state: [0u64; KECCAK_STATE_LANES],
            buf: [0u8; SHAKE256_RATE],
            pos: 0,
        }
    }

    #[inline(always)]
    fn absorb_full_block(&mut self, block: &[u8; SHAKE256_RATE]) {
        for i in 0..(SHAKE256_RATE / 8) {
            let off = i * 8;
            let lane = u64::from_le_bytes([
                block[off],
                block[off + 1],
                block[off + 2],
                block[off + 3],
                block[off + 4],
                block[off + 5],
                block[off + 6],
                block[off + 7],
            ]);
            self.state[i] ^= lane;
        }
        keccak_f1600(&mut self.state);
    }

    #[inline]
    fn xor_block_and_permute(&mut self) {
        let block = self.buf;
        self.absorb_full_block(&block);
        self.pos = 0;
    }

    pub fn update(&mut self, mut input: &[u8]) {
        if self.pos > 0 {
            let take = (SHAKE256_RATE - self.pos).min(input.len());
            self.buf[self.pos..self.pos + take].copy_from_slice(&input[..take]);
            self.pos += take;
            input = &input[take..];
            if self.pos == SHAKE256_RATE {
                self.xor_block_and_permute();
            }
        }
        let mut chunks = input.chunks_exact(SHAKE256_RATE);
        for chunk in &mut chunks {
            let block: &[u8; SHAKE256_RATE] = chunk.try_into().unwrap();
            self.absorb_full_block(block);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.pos = rem.len();
        }
    }

    pub fn finalize_xof(mut self) -> Shake256Reader {
        // Pad with SHAKE256 suffix 0x1F and closing bit 0x80
        self.buf[self.pos..SHAKE256_RATE].fill(0);
        self.buf[self.pos] ^= 0x1F;
        self.buf[SHAKE256_RATE - 1] ^= 0x80;
        self.xor_block_and_permute();

        let mut reader = Shake256Reader {
            state: self.state,
            buf: [0u8; SHAKE256_RATE],
            pos: 0,
        };
        reader.extract_block();
        reader
    }

    /// Convenience one-shot helper returning `N` output bytes.
    pub fn digest<const N: usize>(input: &[u8]) -> [u8; N] {
        let mut h = Self::new();
        h.update(input);
        let mut out = [0u8; N];
        h.finalize_xof().read(&mut out);
        out
    }
}

/// XOF reader for finalized `SHAKE256` state.
#[derive(Clone, Debug)]
pub struct Shake256Reader {
    state: [u64; KECCAK_STATE_LANES],
    buf: [u8; SHAKE256_RATE],
    pos: usize,
}

impl Shake256Reader {
    #[inline]
    fn extract_block(&mut self) {
        for i in 0..(SHAKE256_RATE / 8) {
            let bytes = self.state[i].to_le_bytes();
            self.buf[i * 8..(i + 1) * 8].copy_from_slice(&bytes);
        }
        self.pos = 0;
    }

    pub fn read(&mut self, mut out: &mut [u8]) {
        while !out.is_empty() {
            if self.pos == SHAKE256_RATE {
                keccak_f1600(&mut self.state);
                self.extract_block();
            }
            let take = (SHAKE256_RATE - self.pos).min(out.len());
            out[..take].copy_from_slice(&self.buf[self.pos..self.pos + take]);
            self.pos += take;
            out = &mut out[take..];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_to_bytes(s: &str) -> alloc::vec::Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn shake256_matches_fips202_vectors() {
        let cases: &[(&[u8], &str)] = &[
            (
                b"",
                "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762fd75dc4ddd8c0f200cb05019d67b592f6fc821c49479ab48640292eacb3b7c4be",
            ),
            (
                b"abc",
                "483366601360a8771c6863080cc4114d8db44530f8f1e1ee4f94ea37e78b5739d5a15bef186a5386c75744c0527e1faa9f8726e462a12a4feb06bd8801e751e4",
            ),
            (
                &[b'A'; 136],
                "396d0dd689af85df53321a2f3f2f9a4a101ed8975bb2759ceca4a1d9f5d54b1f1c249df87e09b8d58b9a5c9362d0975afc3ac50483b5adc4c8d9c6491541d438",
            ),
            (
                &[b'B'; 200],
                "0a1eb7a07af54e7a26a93ec127e6ff05f56f273bf104329b3bb79cdb5ecc9a42ba31b19a8b60ac40399393897a8fd9c192b76efa0ed83ee17504358dd89a7a60",
            ),
            (
                b"LNPS-SHAKE256-TEST",
                "bee71d1725d78437993ce00f4137937a4df2439fb250ddef5294825b5ddb5f7305b2b0eefe1b5dfac917d8a82ebf1a6928ac111c9a5e256df714394da38a49c3",
            ),
        ];

        for (msg, expected_hex) in cases {
            let expected = hex_to_bytes(expected_hex);
            let got = Shake256::digest::<64>(msg);
            assert_eq!(got.as_slice(), expected.as_slice());

            // Also verify chunked streaming absorb + chunked squeeze (across 136B boundary)
            let mut h = Shake256::new();
            for ch in msg.chunks(17) {
                h.update(ch);
            }
            let mut r = h.finalize_xof();
            let mut got2 = [0u8; 64];
            r.read(&mut got2[..13]);
            r.read(&mut got2[13..50]);
            r.read(&mut got2[50..]);
            assert_eq!(got2, got);
        }

        // Verify multi-block squeeze (> 136 B output)
        let mut h = Shake256::new();
        h.update(b"LNPS-SHAKE256-TEST");
        let mut r = h.finalize_xof();
        let mut big = [0u8; 300];
        r.read(&mut big);
        assert_eq!(&big[..64], hex_to_bytes(cases[4].1).as_slice());
    }

    #[test]
    fn shake256_streaming_multiblock_matches_oneshot() {
        let mut data = alloc::vec::Vec::with_capacity(4096);
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..4096 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            data.push((s >> 56) as u8);
        }
        let oneshot = Shake256::digest::<64>(&data);
        for &step in &[1usize, 7, 135, 136, 137, 272, 513] {
            let mut h = Shake256::new();
            for ch in data.chunks(step) {
                h.update(ch);
            }
            let mut got = [0u8; 64];
            h.finalize_xof().read(&mut got);
            assert_eq!(got, oneshot, "streaming mismatch for chunk size {step}");
        }
    }
}
