//! Linear-phase half-band resampling by 2, 4 or 8.
//!
//! Every other tap of a half-band filter is zero except the center, so each
//! stage is one short convolution plus a delay.
use crate::linalg::dot;

pub const MAX_FACTOR: usize = 8;

/// Stage lengths as `m`, for 4m + 3 taps. The first keeps 20 kHz at 44.1 kHz.
/// The others only have to remove images far above the audio band.
const STAGES: [usize; 3] = [35, 6, 4];
/// Kaiser window for about 100 dB of rejection.
const BETA: f64 = 10.06;

fn bessel(x: f64) -> f64 {
    let (mut sum, mut term) = (1., 1.);
    for k in 1..60 {
        term *= (x / (2. * f64::from(k))).powi(2);
        sum += term;
    }
    sum
}

/// The nonzero taps on either side of the center, normalized to sum to 1/2.
fn taps(m: usize) -> Vec<f64> {
    let center = (2 * m + 1) as f64;
    let mut h: Vec<f64> = (0..2 * m + 2)
        .map(|k| {
            let t = (2 * k) as f64 - center;
            let x = std::f64::consts::PI * t / 2.;
            let window = bessel(BETA * (1. - (t / (center + 1.)).powi(2)).sqrt());
            0.5 * x.sin() / x * window
        })
        .collect();
    let sum: f64 = h.iter().sum();
    h.iter_mut().for_each(|h| *h *= 0.5 / sum);
    h
}

/// The latest values, contiguous and oldest first, without moving them.
struct History {
    data: Vec<f64>,
    len: usize,
    at: usize,
}

impl History {
    fn new(len: usize) -> Self {
        Self {
            data: vec![0.; 2 * len],
            len,
            at: 0,
        }
    }

    #[inline(always)]
    fn push(&mut self, x: f64) -> &[f64] {
        self.data[self.at] = x;
        self.data[self.at + self.len] = x;
        self.at = (self.at + 1) % self.len;
        &self.data[self.at..self.at + self.len]
    }
}

struct Stage {
    taps: Vec<f64>,
    m: usize,
    /// Input side for upsampling, or the even samples for downsampling.
    main: History,
    /// Odd samples, for downsampling only.
    odd: History,
}

impl Stage {
    fn new(m: usize) -> Self {
        Self {
            taps: taps(m),
            m,
            main: History::new(2 * m + 2),
            odd: History::new(m + 2),
        }
    }

    #[inline(always)]
    fn up(&mut self, x: f64) -> [f64; 2] {
        let past = self.main.push(x);
        // The taps are symmetric, so the order of `past` does not matter.
        [2. * dot(&self.taps, past), past[past.len() - 1 - self.m]]
    }

    #[inline(always)]
    fn down(&mut self, [even, odd]: [f64; 2]) -> f64 {
        let past = self.odd.push(odd);
        let center = 0.5 * past[0];
        center + dot(&self.taps, self.main.push(even))
    }
}

/// One channel in one direction.
pub struct Resampler {
    stages: Vec<Stage>,
    /// Makes the round trip a whole number of input samples.
    pad: History,
}

/// Round-trip delay in samples at the outer rate.
pub fn latency(factor: usize) -> usize {
    (1..=stages(factor))
        .map(|k| (2 * STAGES[k - 1] + 1) * (factor >> (k - 1)))
        .sum::<usize>()
        .div_ceil(factor)
}

fn stages(factor: usize) -> usize {
    factor.trailing_zeros() as usize
}

impl Resampler {
    pub fn new(factor: usize) -> Self {
        let total: usize = (1..=stages(factor))
            .map(|k| (2 * STAGES[k - 1] + 1) * (factor >> (k - 1)))
            .sum();
        Self {
            stages: STAGES[..stages(factor)]
                .iter()
                .map(|&m| Stage::new(m))
                .collect(),
            pad: History::new(latency(factor) * factor - total + 1),
        }
    }

    pub fn reset(&mut self) {
        self.pad.data.fill(0.);
        for s in &mut self.stages {
            s.main.data.fill(0.);
            s.odd.data.fill(0.);
        }
    }

    /// Expand one sample into the first `factor` entries.
    #[inline(always)]
    pub fn up(&mut self, x: f64) -> [f64; MAX_FACTOR] {
        let mut out = [0.; MAX_FACTOR];
        out[0] = x;
        let mut n = 1;
        for s in &mut self.stages {
            let mut next = [0.; MAX_FACTOR];
            for k in 0..n {
                [next[2 * k], next[2 * k + 1]] = s.up(out[k]);
            }
            out = next;
            n *= 2;
        }
        out
    }

    #[inline(always)]
    pub fn down(&mut self, mut x: [f64; MAX_FACTOR]) -> f64 {
        let mut n = 1 << self.stages.len();
        for x in &mut x[..n] {
            *x = self.pad.push(*x)[0];
        }
        for s in self.stages.iter_mut().rev() {
            n /= 2;
            for k in 0..n {
                x[k] = s.down([x[2 * k], x[2 * k + 1]]);
            }
        }
        x[0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn round_trip_is_a_pure_delay_in_the_audio_band() {
        for factor in [1, 2, 4, 8] {
            for hz in [20., 1000., 10_000., 19_000., 20_000.] {
                let (mut up, mut down) = (Resampler::new(factor), Resampler::new(factor));
                let w = TAU * hz / 44_100.;
                let delay = latency(factor);
                for k in 0..4000 {
                    let y = down.down(up.up((w * k as f64).sin()));
                    if k > 1000 {
                        let want = (w * (k - delay) as f64).sin();
                        assert!((y - want).abs() < 1e-4, "{factor}x {hz} Hz: {y} {want}");
                    }
                }
            }
        }
    }

    /// Tones the circuit might create above the outer rate must not fold back.
    #[test]
    fn rejects_everything_that_would_alias() {
        for factor in [2, 4, 8] {
            let rate = 44_100. * factor as f64;
            for k in 0..200 {
                let hz = 24_100. + (rate / 2. - 24_100.) * f64::from(k) / 200.;
                let mut down = Resampler::new(factor);
                let mut peak = 0f64;
                for n in 0..600 {
                    let mut x = [0.; MAX_FACTOR];
                    for (j, x) in x[..factor].iter_mut().enumerate() {
                        *x = (TAU * hz * (n * factor + j) as f64 / rate).sin();
                    }
                    let y = down.down(x);
                    if n > 300 {
                        peak = peak.max(y.abs());
                    }
                }
                assert!(peak < 3e-5, "{factor}x {hz:.0} Hz: {peak:e}");
            }
        }
    }
}
