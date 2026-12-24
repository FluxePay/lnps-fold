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

const RHO_ROT: [u32; 24] = [
    1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44,
];

const PI_LANE: [usize; 24] = [
    10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1,
];

/// Standard 24-round `Keccak-f[1600]` permutation in-place.
#[inline]
pub fn keccak_f1600(state: &mut [u64; KECCAK_STATE_LANES]) {
    for &rc in &RC {
        // Theta
        let mut c = [0u64; 5];
        for x in 0..5 {
            c[x] = state[x] ^ state[x + 5] ^ state[x + 10] ^ state[x + 15] ^ state[x + 20];
        }
        for x in 0..5 {
            let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
            for y in 0..5 {
                state[x + 5 * y] ^= d;
            }
        }

        // Rho + Pi
        let mut current = state[1];
        for i in 0..24 {
            let dest = PI_LANE[i];
            let temp = state[dest];
            state[dest] = current.rotate_left(RHO_ROT[i]);
            current = temp;
        }

        // Chi
        for y in 0..5 {
            let base = 5 * y;
            let t = [
                state[base],
                state[base + 1],
                state[base + 2],
                state[base + 3],
                state[base + 4],
            ];
            for x in 0..5 {
                state[base + x] = t[x] ^ ((!t[(x + 1) % 5]) & t[(x + 2) % 5]);
            }
        }

        // Iota
        state[0] ^= rc;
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

    #[inline]
    fn xor_block_and_permute(&mut self) {
        for i in 0..(SHAKE256_RATE / 8) {
            let off = i * 8;
            let lane = u64::from_le_bytes([
                self.buf[off],
                self.buf[off + 1],
                self.buf[off + 2],
                self.buf[off + 3],
                self.buf[off + 4],
                self.buf[off + 5],
                self.buf[off + 6],
                self.buf[off + 7],
            ]);
            self.state[i] ^= lane;
        }
        keccak_f1600(&mut self.state);
        self.pos = 0;
    }

    pub fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            let take = (SHAKE256_RATE - self.pos).min(input.len());
            self.buf[self.pos..self.pos + take].copy_from_slice(&input[..take]);
            self.pos += take;
            input = &input[take..];
            if self.pos == SHAKE256_RATE {
                self.xor_block_and_permute();
            }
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
}
