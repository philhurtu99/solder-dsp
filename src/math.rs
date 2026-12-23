//! `exp` and `ln` without branches or tables, for one value or for four at
//! once on CPUs with AVX2 and FMA. Relative error is a few 1e-16, over the
//! ranges stated.
use std::f64::consts::{LN_2, LOG2_E, SQRT_2};

/// Adding this rounds to an integer, left in the low bits.
const ROUND: f64 = 6_755_399_441_055_744.;
/// ln 2 in two parts, so that a multiple of it subtracts exactly.
const LN2_HIGH: f64 = 6.931_471_803_691_238e-1;
const LN2_LOW: f64 = 1.908_214_929_270_587_7e-10;
/// 1/k! from the 13th term down.
const EXP: [f64; 14] = [
    1. / 6_227_020_800.,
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
];
/// Odd reciprocals from 1/21 down, for the series of atanh.
const ATANH: [f64; 11] = [
    1. / 21.,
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
];
/// 2^52, whose low bits then hold an integer added to it.
const TWO52: f64 = 4_503_599_627_370_496.;
const MANTISSA: u64 = 0x000F_FFFF_FFFF_FFFF;
const ONE: u64 = 0x3FF0_0000_0000_0000;

/// e^x for x up to 700. Smaller results than e^-700 are returned as that.
#[inline(always)]
pub fn exp(x: f64) -> f64 {
    let x = x.max(-700.);
    let shifted = x * LOG2_E + ROUND;
    let n = shifted - ROUND;
    let r = (x - n * LN2_HIGH) - n * LN2_LOW;
    let p = EXP[1..].iter().fold(EXP[0], |p, c| p * r + c);
    p * f64::from_bits(shifted.to_bits().wrapping_add(1023) << 52)
}

/// Natural logarithm of a positive, normal number.
#[inline(always)]
pub fn ln(x: f64) -> f64 {
    let bits = x.to_bits();
    let exponent = f64::from_bits((bits >> 52) | TWO52.to_bits()) - (TWO52 + 1023.);
    let m = f64::from_bits((bits & MANTISSA) | ONE);
    let big = m > SQRT_2;
    let m = if big { m * 0.5 } else { m };
    let e = if big { exponent + 1. } else { exponent };
    let f = (m - 1.) / (m + 1.);
    let z = f * f;
    let p = ATANH[1..].iter().fold(ATANH[0], |p, c| p * z + c);
    2. * f * p + e * LN_2
}

/// Whether the CPU has AVX2 and fused multiply-add.
pub fn fused() -> bool {
    #[cfg(target_arch = "x86_64")]
    return wide::available();
    #[cfg(not(target_arch = "x86_64"))]
    false
}

#[cfg(target_arch = "x86_64")]
pub mod wide {
    use super::*;
    use std::arch::x86_64::*;

    pub fn available() -> bool {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub fn exp(x: __m256d) -> __m256d {
        let set = _mm256_set1_pd;
        let x = _mm256_max_pd(x, set(-700.));
        let shifted = _mm256_fmadd_pd(x, set(LOG2_E), set(ROUND));
        let n = _mm256_sub_pd(shifted, set(ROUND));
        let r = _mm256_fnmadd_pd(n, set(LN2_HIGH), x);
        let r = _mm256_fnmadd_pd(n, set(LN2_LOW), r);
        let mut p = set(EXP[0]);
        for c in &EXP[1..] {
            p = _mm256_fmadd_pd(p, r, set(*c));
        }
        let bits = _mm256_add_epi64(_mm256_castpd_si256(shifted), _mm256_set1_epi64x(1023));
        _mm256_mul_pd(p, _mm256_castsi256_pd(_mm256_slli_epi64::<52>(bits)))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub fn ln(x: __m256d) -> __m256d {
        let set = _mm256_set1_pd;
        let bits = _mm256_castpd_si256(x);
        let two52 = _mm256_castpd_si256(set(TWO52));
        let exponent = _mm256_castsi256_pd(_mm256_or_si256(_mm256_srli_epi64::<52>(bits), two52));
        let exponent = _mm256_sub_pd(exponent, set(TWO52 + 1023.));
        let mantissa = _mm256_and_si256(bits, _mm256_set1_epi64x(MANTISSA as i64));
        let m = _mm256_castsi256_pd(_mm256_or_si256(mantissa, _mm256_set1_epi64x(ONE as i64)));
        let big = _mm256_cmp_pd::<_CMP_GT_OQ>(m, set(SQRT_2));
        let m = _mm256_blendv_pd(m, _mm256_mul_pd(m, set(0.5)), big);
        let e = _mm256_add_pd(exponent, _mm256_and_pd(big, set(1.)));
        let f = _mm256_div_pd(_mm256_sub_pd(m, set(1.)), _mm256_add_pd(m, set(1.)));
        let z = _mm256_mul_pd(f, f);
        let mut p = set(ATANH[0]);
        for c in &ATANH[1..] {
            p = _mm256_fmadd_pd(p, z, set(*c));
        }
        let twice = _mm256_mul_pd(_mm256_add_pd(f, f), p);
        _mm256_fmadd_pd(e, set(LN_2), twice)
    }
}

#[cfg(test)]
mod tests {
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn four_at_once_matches_one() {
        use std::arch::x86_64::*;
        #[target_feature(enable = "avx2,fma")]
        fn both(x: f64) -> [f64; 2] {
            [
                _mm256_cvtsd_f64(super::wide::exp(_mm256_set1_pd(x))),
                _mm256_cvtsd_f64(super::wide::ln(_mm256_set1_pd(x.abs() + 1e-3))),
            ]
        }
        if !super::wide::available() {
            return;
        }
        for k in -70_000..=70_000 {
            let x = f64::from(k) * 0.00999;
            // SAFETY: the features were just detected.
            let [e, l] = unsafe { both(x) };
            assert!((e / super::exp(x) - 1.).abs() < 2e-15, "exp {x}");
            let want = (x.abs() + 1e-3).ln();
            assert!((l - want).abs() <= 1e-15 * want.abs().max(1.), "ln {x}");
        }
    }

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
