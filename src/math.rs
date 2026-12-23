//! Branch-free `exp` and `ln` that the compiler can vectorize in loops.
//! Relative error is a few 1e-16, over the ranges stated.
use std::f64::consts::{LN_2, LOG2_E, SQRT_2};

/// Adding this rounds to an integer, left in the low bits.
const ROUND: f64 = 6_755_399_441_055_744.;

/// e^x for x up to 700. Smaller results than e^-700 are returned as that.
#[inline(always)]
pub fn exp(x: f64) -> f64 {
    const HIGH: f64 = 6.931_471_803_691_238e-1;
    const LOW: f64 = 1.908_214_929_270_587_7e-10;
    let x = x.max(-700.);
    let shifted = x * LOG2_E + ROUND;
    let n = shifted - ROUND;
    let r = (x - n * HIGH) - n * LOW;
    let mut p = 1. / 6_227_020_800.;
    for c in [
        1. / 479_001_600.,
        1. / 39_916_800.,
        1. / 3_628_800.,
        1. / 362_880.,
        1. / 40_320.,
        1. / 5_040.,
        1. / 720.,
        1. / 120.,
        1. / 24.,
        1. / 6.,
        0.5,
        1.,
        1.,
    ] {
        p = p * r + c;
    }
    p * f64::from_bits(shifted.to_bits().wrapping_add(1023) << 52)
}

/// Natural logarithm of a positive, normal number.
#[inline(always)]
pub fn ln(x: f64) -> f64 {
    const TWO52: u64 = 0x4330_0000_0000_0000;
    let bits = x.to_bits();
    let exponent = f64::from_bits((bits >> 52) | TWO52) - (4_503_599_627_370_496. + 1023.);
    let m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    let big = m > SQRT_2;
    let m = if big { m * 0.5 } else { m };
    let e = if big { exponent + 1. } else { exponent };
    let f = (m - 1.) / (m + 1.);
    let z = f * f;
    let mut p = 1. / 21.;
    for c in [
        1. / 19.,
        1. / 17.,
        1. / 15.,
        1. / 13.,
        1. / 11.,
        1. / 9.,
        1. / 7.,
        1. / 5.,
        1. / 3.,
        1.,
    ] {
        p = p * z + c;
    }
    2. * f * p + e * LN_2
}

#[cfg(test)]
mod tests {
    #[test]
    fn matches_the_standard_library() {
        for k in -70_000..=70_000 {
            let x = f64::from(k) * 0.00999;
            let (a, b) = (super::exp(x), x.exp());
            assert!((a / b - 1.).abs() < 2e-15 || x < -699., "exp {x}: {a} {b}");
        }
        for k in 1..=200_000 {
            let x = f64::from(k) * 0.00731;
            let (a, b) = (super::ln(x), x.ln());
            assert!((a - b).abs() <= 1e-15 * b.abs().max(1.), "ln {x}: {a} {b}");
        }
    }
}
