//! One number, or the same number in two channels solved side by side.
use crate::sparse::{Outcome, Sparse};
use std::ops::{Add, AddAssign, Mul, Sub, SubAssign};

pub trait Num:
    Copy
    + Default
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Mul<f64, Output = Self>
    + AddAssign
    + SubAssign
{
    /// The bits of `within` for every lane.
    const EVERY: u8;
    fn all(x: f64) -> Self;
    /// Value number `k` of a list that holds the lanes of each side by side.
    fn load(list: &[f64], k: usize) -> Self;
    fn inverse(self) -> Self;
    fn abs(self) -> Self;
    /// Which lanes are at most that of `limit`, one bit each. NaN never is.
    fn within(self, limit: Self) -> u8;
    /// `Sparse::eliminate` with fused multiply-add.
    ///
    /// # Safety
    /// The CPU must have AVX2 and FMA.
    #[cfg(target_arch = "x86_64")]
    unsafe fn eliminate(sparse: &Sparse, a: &mut [Self], x: &mut [Self]) -> Outcome;
}

impl Num for f64 {
    const EVERY: u8 = 1;
    #[inline(always)]
    fn all(x: f64) -> Self {
        x
    }
    #[inline(always)]
    fn load(list: &[f64], k: usize) -> Self {
        list[k]
    }
    #[inline(always)]
    fn inverse(self) -> Self {
        1. / self
    }
    #[inline(always)]
    fn abs(self) -> Self {
        self.abs()
    }
    #[inline(always)]
    fn within(self, limit: Self) -> u8 {
        u8::from(self <= limit)
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn eliminate(sparse: &Sparse, a: &mut [Self], x: &mut [Self]) -> Outcome {
        #[target_feature(enable = "avx2,fma")]
        fn run(sparse: &Sparse, a: &mut [f64], x: &mut [f64]) -> Outcome {
            sparse.eliminate(a, x, |s, f, y| f.mul_add(-y, s))
        }
        // SAFETY: promised by the caller.
        unsafe { run(sparse, a, x) }
    }
}

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Left and right. SSE2 is part of every x86-64 CPU.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Two(__m128d);

#[cfg(target_arch = "x86_64")]
mod two {
    use super::*;

    impl Two {
        #[inline(always)]
        pub fn new(x: [f64; 2]) -> Self {
            // SAFETY: SSE2 is always there, here and below.
            Self(unsafe { _mm_set_pd(x[1], x[0]) })
        }
        #[inline(always)]
        pub fn lanes(self) -> [f64; 2] {
            // SAFETY: both are sixteen plain bytes.
            unsafe { std::mem::transmute(self.0) }
        }
    }
    impl Add for Two {
        type Output = Self;
        #[inline(always)]
        fn add(self, o: Self) -> Self {
            Self(unsafe { _mm_add_pd(self.0, o.0) })
        }
    }
    impl Sub for Two {
        type Output = Self;
        #[inline(always)]
        fn sub(self, o: Self) -> Self {
            Self(unsafe { _mm_sub_pd(self.0, o.0) })
        }
    }
    impl Mul for Two {
        type Output = Self;
        #[inline(always)]
        fn mul(self, o: Self) -> Self {
            Self(unsafe { _mm_mul_pd(self.0, o.0) })
        }
    }
    impl Num for Two {
        const EVERY: u8 = 3;
        #[inline(always)]
        fn all(x: f64) -> Self {
            Self(unsafe { _mm_set1_pd(x) })
        }
        #[inline(always)]
        fn load(list: &[f64], k: usize) -> Self {
            let pair: &[f64; 2] = list[2 * k..2 * k + 2].try_into().unwrap();
            // SAFETY: `pair` is the sixteen bytes read.
            Self(unsafe { _mm_loadu_pd(pair.as_ptr()) })
        }
        #[inline(always)]
        fn inverse(self) -> Self {
            Self(unsafe { _mm_div_pd(_mm_set1_pd(1.), self.0) })
        }
        #[inline(always)]
        fn abs(self) -> Self {
            Self(unsafe { _mm_andnot_pd(_mm_set1_pd(-0.), self.0) })
        }
        #[inline(always)]
        fn within(self, limit: Self) -> u8 {
            unsafe { _mm_movemask_pd(_mm_cmple_pd(self.0, limit.0)) as u8 }
        }
        #[inline(always)]
        unsafe fn eliminate(sparse: &Sparse, a: &mut [Self], x: &mut [Self]) -> Outcome {
            #[target_feature(enable = "avx2,fma")]
            fn run(sparse: &Sparse, a: &mut [Two], x: &mut [Two]) -> Outcome {
                sparse.eliminate(a, x, |s, f, y| Two(_mm_fnmadd_pd(f.0, y.0, s.0)))
            }
            // SAFETY: promised by the caller.
            unsafe { run(sparse, a, x) }
        }
    }
}

/// Left and right.
#[cfg(not(target_arch = "x86_64"))]
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Two([f64; 2]);

#[cfg(not(target_arch = "x86_64"))]
mod two {
    use super::*;

    impl Two {
        #[inline(always)]
        pub fn new(x: [f64; 2]) -> Self {
            Self(x)
        }
        #[inline(always)]
        pub fn lanes(self) -> [f64; 2] {
            self.0
        }
    }
    impl Add for Two {
        type Output = Self;
        #[inline(always)]
        fn add(self, o: Self) -> Self {
            Self([self.0[0] + o.0[0], self.0[1] + o.0[1]])
        }
    }
    impl Sub for Two {
        type Output = Self;
        #[inline(always)]
        fn sub(self, o: Self) -> Self {
            Self([self.0[0] - o.0[0], self.0[1] - o.0[1]])
        }
    }
    impl Mul for Two {
        type Output = Self;
        #[inline(always)]
        fn mul(self, o: Self) -> Self {
            Self([self.0[0] * o.0[0], self.0[1] * o.0[1]])
        }
    }
    impl Num for Two {
        const EVERY: u8 = 3;
        #[inline(always)]
        fn all(x: f64) -> Self {
            Self([x; 2])
        }
        #[inline(always)]
        fn load(list: &[f64], k: usize) -> Self {
            Self([list[2 * k], list[2 * k + 1]])
        }
        #[inline(always)]
        fn inverse(self) -> Self {
            Self(self.0.map(|x| 1. / x))
        }
        #[inline(always)]
        fn abs(self) -> Self {
            Self(self.0.map(f64::abs))
        }
        #[inline(always)]
        fn within(self, limit: Self) -> u8 {
            u8::from(self.0[0] <= limit.0[0]) | u8::from(self.0[1] <= limit.0[1]) << 1
        }
    }
}

impl Default for Two {
    fn default() -> Self {
        Self::all(0.)
    }
}
impl Mul<f64> for Two {
    type Output = Self;
    #[inline(always)]
    fn mul(self, o: f64) -> Self {
        self * Self::all(o)
    }
}
impl AddAssign for Two {
    #[inline(always)]
    fn add_assign(&mut self, o: Self) {
        *self = *self + o;
    }
}
impl SubAssign for Two {
    #[inline(always)]
    fn sub_assign(&mut self, o: Self) {
        *self = *self - o;
    }
}

/// The lanes one after the other.
#[inline(always)]
pub fn flat(x: &[Two]) -> &[f64] {
    // SAFETY: `Two` is two f64 with no padding, and more aligned.
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), 2 * x.len()) }
}
#[inline(always)]
pub fn flat_mut(x: &mut [Two]) -> &mut [f64] {
    // SAFETY: as above, and any f64 is valid in either lane.
    unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr().cast(), 2 * x.len()) }
}
