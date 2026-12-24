//! Quadratic extension field $\mathbb{F}_{p^2} = \mathbb{F}_p[V] / (V^2 - 2)$
//! over $p = 2^{64} - 59$.
//!
//! Note $p \equiv 5 \pmod 8$, so $2^{(p-1)/2} \equiv -1 \pmod p$ and $V^2 - 2$
//! is irreducible over $\mathbb{F}_p$. Matches `jolt_field::Ext2<Prime64Offset59>`
//! (`FpExt2<Prime64Offset59, TwoNr>`).

use core::fmt;
use core::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use serde::{Deserialize, Serialize};

use crate::fp64::Fp64;

/// Element $c_0 + c_1 V \in \mathbb{F}_{p^2} = \mathbb{F}_p[V]/(V^2 - 2)$.
#[derive(Copy, Clone, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[repr(C)]
pub struct Fp64Ext2 {
    pub c0: Fp64,
    pub c1: Fp64,
}

impl fmt::Debug for Fp64Ext2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Fp64Ext2({}, {})", self.c0.to_u64(), self.c1.to_u64())
    }
}

impl Fp64Ext2 {
    pub const ZERO: Self = Self {
        c0: Fp64::ZERO,
        c1: Fp64::ZERO,
    };
    pub const ONE: Self = Self {
        c0: Fp64::ONE,
        c1: Fp64::ZERO,
    };
    pub const V: Self = Self {
        c0: Fp64::ZERO,
        c1: Fp64::ONE,
    };

    #[inline(always)]
    pub const fn new(c0: Fp64, c1: Fp64) -> Self {
        Self { c0, c1 }
    }

    #[inline(always)]
    pub const fn from_base(c0: Fp64) -> Self {
        Self {
            c0,
            c1: Fp64::ZERO,
        }
    }

    #[inline(always)]
    pub const fn ct_select(a: Self, b: Self, choice: u8) -> Self {
        Self {
            c0: Fp64::ct_select(a.c0, b.c0, choice),
            c1: Fp64::ct_select(a.c1, b.c1, choice),
        }
    }

    #[inline(always)]
    pub const fn ct_eq(self, rhs: Self) -> u8 {
        self.c0.ct_eq(rhs.c0) & self.c1.ct_eq(rhs.c1)
    }

    #[inline(always)]
    pub const fn add(self, rhs: Self) -> Self {
        Self {
            c0: self.c0.add(rhs.c0),
            c1: self.c1.add(rhs.c1),
        }
    }

    #[inline(always)]
    pub const fn sub(self, rhs: Self) -> Self {
        Self {
            c0: self.c0.sub(rhs.c0),
            c1: self.c1.sub(rhs.c1),
        }
    }

    #[inline(always)]
    pub const fn neg(self) -> Self {
        Self {
            c0: self.c0.neg(),
            c1: self.c1.neg(),
        }
    }

    #[inline(always)]
    pub const fn mul_base(self, rhs: Fp64) -> Self {
        Self {
            c0: self.c0.mul(rhs),
            c1: self.c1.mul(rhs),
        }
    }

    /// Karatsuba multiplication in $\mathbb{F}_p[V]/(V^2 - 2)$:
    /// $(a_0 + a_1 V)(b_0 + b_1 V) = (a_0 b_0 + 2 a_1 b_1) + (a_0 b_1 + a_1 b_0) V$.
    #[inline(always)]
    pub const fn mul(self, rhs: Self) -> Self {
        let t0 = self.c0.mul(rhs.c0);
        let t1 = self.c1.mul(rhs.c1);
        let c0 = t0.add(t1.double());
        let sum_a = self.c0.add(self.c1);
        let sum_b = rhs.c0.add(rhs.c1);
        let c1 = sum_a.mul(sum_b).sub(t0).sub(t1);
        Self { c0, c1 }
    }

    /// Squaring in $\mathbb{F}_p[V]/(V^2 - 2)$:
    /// $(a_0 + a_1 V)^2 = (a_0^2 + 2 a_1^2) + 2 a_0 a_1 V$.
    #[inline(always)]
    pub const fn sq(self) -> Self {
        let a0_sq = self.c0.sq();
        let a1_sq = self.c1.sq();
        let c0 = a0_sq.add(a1_sq.double());
        let c1 = self.c0.mul(self.c1).double();
        Self { c0, c1 }
    }

    /// Frobenius automorphism $\sigma(c_0 + c_1 V) = c_0 - c_1 V$ (since $V^p = -V$).
    #[inline(always)]
    pub const fn frobenius(self) -> Self {
        Self {
            c0: self.c0,
            c1: self.c1.neg(),
        }
    }

    /// Field norm $N_{\mathbb{F}_{p^2}/\mathbb{F}_p}(c_0 + c_1 V) = c_0^2 - 2 c_1^2$.
    #[inline(always)]
    pub const fn norm(self) -> Fp64 {
        self.c0.sq().sub(self.c1.sq().double())
    }

    /// Constant-time multiplicative inverse; returns `ZERO` if `self == ZERO`.
    #[inline]
    pub const fn inv_ct(self) -> Self {
        let norm_inv = self.norm().inv_ct();
        Self {
            c0: self.c0.mul(norm_inv),
            c1: self.c1.neg().mul(norm_inv),
        }
    }

    /// Multiplicative inverse returning `None` if `self == ZERO`.
    #[inline]
    pub fn inv(self) -> Option<Self> {
        let n = self.norm();
        if n.to_u64() == 0 {
            None
        } else {
            let norm_inv = n.inv_ct();
            Some(Self {
                c0: self.c0.mul(norm_inv),
                c1: self.c1.neg().mul(norm_inv),
            })
        }
    }

    #[inline]
    pub const fn pow(self, exp: u128) -> Self {
        let mut base = self;
        let mut acc = Self::ONE;
        let mut i = 0;
        while i < 128 {
            let bit = ((exp >> i) & 1) as u8;
            let prod = acc.mul(base);
            acc = Self::ct_select(prod, acc, bit);
            base = base.sq();
            i += 1;
        }
        acc
    }
}

impl Add for Fp64Ext2 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self::add(self, rhs)
    }
}

impl AddAssign for Fp64Ext2 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self = Self::add(*self, rhs);
    }
}

impl Sub for Fp64Ext2 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self::sub(self, rhs)
    }
}

impl SubAssign for Fp64Ext2 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self = Self::sub(*self, rhs);
    }
}

impl Neg for Fp64Ext2 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self::neg(self)
    }
}

impl Mul for Fp64Ext2 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self::mul(self, rhs)
    }
}

impl MulAssign for Fp64Ext2 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = Self::mul(*self, rhs);
    }
}
