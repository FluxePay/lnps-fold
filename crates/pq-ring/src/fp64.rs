//! Constant-time pseudo-Mersenne field $\mathbb{F}_p$ with $p = 2^{64} - 59$.
//!
//! All arithmetic operations execute without secret-dependent branches or
//! secret-dependent memory lookups.

use core::fmt;
use core::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use serde::{Deserialize, Serialize};

/// Pseudo-Mersenne prime $p = 2^{64} - 59 = \texttt{0xFFFF\_FFFF\_FFFF\_FFC5}$.
pub const MODULUS: u64 = 0xFFFF_FFFF_FFFF_FFC5;

/// Offset $c = 59$ such that $p = 2^{64} - c$ and $2^{64} \equiv 59 \pmod p$.
pub const OFFSET: u64 = 59;

/// Primitive 4th root of unity $i \in \mathbb{F}_p$ satisfying $i^2 \equiv -1 \pmod p$.
/// Notice $i^{(p-1)/2} \equiv -1 \pmod p$, so $i$ is a quadratic non-residue.
pub const I_ROOT: u64 = 2_296_021_864_060_584_341;

/// Element of $\mathbb{F}_p$ ($p = 2^{64} - 59$) stored in canonical form $[0, p)$.
#[derive(Copy, Clone, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct Fp64(u64);

impl fmt::Debug for Fp64 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Fp64({})", self.0)
    }
}

impl Fp64 {
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1);
    pub const TWO: Self = Self(2);
    pub const MODULUS: u64 = MODULUS;

    /// Reduces an arbitrary `u64` into canonical $[0, p)$ in constant time.
    #[inline(always)]
    pub const fn from_u64(x: u64) -> Self {
        let (s, carry) = x.overflowing_add(OFFSET);
        let mask = 0u64.wrapping_sub(carry as u64);
        Self((s & mask) | (x & !mask))
    }

    /// Constructs from a `u64` already known to be `< MODULUS`.
    /// Debug-asserts canonicity; in release mode still reduces if needed? No,
    /// `from_u64` is only 3 instructions, so we check in debug and mask in const.
    #[inline(always)]
    pub const fn from_canonical_u64(x: u64) -> Self {
        debug_assert!(x < MODULUS);
        Self(x)
    }

    /// Returns the canonical `u64` representative in $[0, p)$.
    #[inline(always)]
    pub const fn to_u64(self) -> u64 {
        self.0
    }

    /// Reduces an arbitrary `u128` modulo $p = 2^{64} - 59$ in constant time.
    #[inline(always)]
    pub const fn from_u128(x: u128) -> Self {
        let lo = x as u64;
        let hi = (x >> 64) as u64;
        // hi * 59 + lo <= (2^64 - 1)*59 + (2^64 - 1) = 60*2^64 - 60 < 2^70
        let mid = (hi as u128) * (OFFSET as u128) + (lo as u128);
        let t_lo = mid as u64;
        let t_hi = (mid >> 64) as u64; // <= 59
        // t_lo + 59 * t_hi <= (2^64 - 1) + 3481
        let (s1, c1) = t_lo.overflowing_add(t_hi * OFFSET);
        // If c1, s1 <= 3480, so s1 + 59 <= 3539 < p.
        // If !c1 and s1 >= p, s1 + 59 wraps around (c2 = true) to s1 - p.
        let (s2, c2) = s1.overflowing_add(OFFSET);
        let use_s2 = (c1 as u64) | (c2 as u64);
        let mask = 0u64.wrapping_sub(use_s2);
        Self((s2 & mask) | (s1 & !mask))
    }

    /// Reduces an arbitrary signed `i128` modulo $p = 2^{64} - 59$ in constant time.
    #[inline(always)]
    pub const fn from_i128(x: i128) -> Self {
        let is_neg = ((x >> 127) & 1) as u8;
        let abs = x.unsigned_abs();
        let r = Self::from_u128(abs);
        Self::ct_select(r.neg(), r, is_neg)
    }

    /// Constant-time selection: returns `a` if `(choice & 1) == 1`, else `b`.
    #[inline(always)]
    pub const fn ct_select(a: Self, b: Self, choice: u8) -> Self {
        let mask = 0u64.wrapping_sub((choice & 1) as u64);
        Self((a.0 & mask) | (b.0 & !mask))
    }

    /// Constant-time equality: returns `1` if `self == rhs`, else `0`.
    #[inline(always)]
    pub const fn ct_eq(self, rhs: Self) -> u8 {
        let diff = self.0 ^ rhs.0;
        let nz = (diff | diff.wrapping_neg()) >> 63;
        (nz ^ 1) as u8
    }

    /// Constant-time zero test: returns `1` if `self == 0`, else `0`.
    #[inline(always)]
    pub const fn is_zero_ct(self) -> u8 {
        let nz = (self.0 | self.0.wrapping_neg()) >> 63;
        (nz ^ 1) as u8
    }

    /// Constant-time addition modulo $p$.
    #[inline(always)]
    pub const fn add(self, rhs: Self) -> Self {
        let (s1, c1) = self.0.overflowing_add(rhs.0);
        let (s2, c2) = s1.overflowing_add(OFFSET);
        let use_s2 = (c1 as u64) | (c2 as u64);
        let mask = 0u64.wrapping_sub(use_s2);
        Self((s2 & mask) | (s1 & !mask))
    }

    /// Constant-time subtraction modulo $p$.
    #[inline(always)]
    pub const fn sub(self, rhs: Self) -> Self {
        let (diff, borrow) = self.0.overflowing_sub(rhs.0);
        let mask = 0u64.wrapping_sub(borrow as u64);
        Self(diff.wrapping_sub(OFFSET & mask))
    }

    /// Constant-time negation modulo $p$.
    #[inline(always)]
    pub const fn neg(self) -> Self {
        let nz = (self.0 | self.0.wrapping_neg()) >> 63;
        let mask = 0u64.wrapping_sub(nz);
        Self(MODULUS.wrapping_sub(self.0) & mask)
    }

    /// Constant-time doubling modulo $p$.
    #[inline(always)]
    pub const fn double(self) -> Self {
        self.add(self)
    }

    /// Constant-time multiplication modulo $p$.
    #[inline(always)]
    pub const fn mul(self, rhs: Self) -> Self {
        Self::from_u128((self.0 as u128) * (rhs.0 as u128))
    }

    /// Constant-time squaring modulo $p$.
    #[inline(always)]
    pub const fn sq(self) -> Self {
        self.mul(self)
    }

    /// Constant-time exponentiation `self^exp mod p` scanning all 64 bits of `exp`.
    #[inline]
    pub const fn pow(self, exp: u64) -> Self {
        let mut base = self;
        let mut acc = Self::ONE;
        let mut i = 0;
        while i < 64 {
            let bit = ((exp >> i) & 1) as u8;
            let prod = acc.mul(base);
            acc = Self::ct_select(prod, acc, bit);
            base = base.sq();
            i += 1;
        }
        acc
    }

    /// Constant-time multiplicative inverse returning `ZERO` if `self == ZERO`.
    #[inline]
    pub const fn inv_ct(self) -> Self {
        self.pow(MODULUS - 2)
    }

    /// Multiplicative inverse returning `None` if `self == ZERO`.
    #[inline]
    pub fn inv(self) -> Option<Self> {
        if self.0 == 0 {
            None
        } else {
            Some(self.inv_ct())
        }
    }

    /// Converts canonical $[0, p)$ into centered signed `i64` in $[-(p-1)/2, (p-1)/2]$.
    #[inline(always)]
    pub const fn to_centered_i64(self) -> i64 {
        let half = (MODULUS - 1) / 2; // 9223372036854775778 < 2^63
        let over = (self.0 > half) as u64;
        let mask = 0u64.wrapping_sub(over);
        (self.0.wrapping_sub(MODULUS & mask)) as i64
    }

    /// Converts a centered signed `i64` into canonical `Fp64`.
    #[inline(always)]
    pub const fn from_i64(x: i64) -> Self {
        Self::from_i128(x as i128)
    }
}

impl Add for Fp64 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self::add(self, rhs)
    }
}

impl AddAssign for Fp64 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self = Self::add(*self, rhs);
    }
}

impl Sub for Fp64 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self::sub(self, rhs)
    }
}

impl SubAssign for Fp64 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self = Self::sub(*self, rhs);
    }
}

impl Neg for Fp64 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self::neg(self)
    }
}

impl Mul for Fp64 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self::mul(self, rhs)
    }
}

impl MulAssign for Fp64 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = Self::mul(*self, rhs);
    }
}

impl From<u64> for Fp64 {
    #[inline(always)]
    fn from(x: u64) -> Self {
        Self::from_u64(x)
    }
}

impl From<u32> for Fp64 {
    #[inline(always)]
    fn from(x: u32) -> Self {
        Self(x as u64)
    }
}
