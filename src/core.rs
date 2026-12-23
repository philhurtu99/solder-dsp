//! A winding on a magnetic core, written as a current that depends on the flux
//! linkage, the integral of the winding voltage.
//!
//! The flux in a step is `h + v dt / 2`, so the core is one more
//! voltage-controlled port, and its history `h` follows the same rule as
//! junction charge. The current is
//!
//! ```text
//! flux / L  +  (ramp(flux - FLUX) - ramp(-flux - FLUX)) / LSAT  +  IH lag
//! ```
//!
//! where `ramp` bends from 0 to a slope of 1 over KNEE, and `lag` relaxes
//! towards the direction in which the flux moves, over a change of FH. Loops
//! therefore open gradually, and always lose energy.
use crate::math::{exp, ln};
use crate::netlist::CoreModel;

#[derive(Clone, Copy, Debug)]
pub struct Core {
    m: CoreModel,
    /// 1/LSAT - 1/L, which leaves LSAT as the slope past saturation.
    extra: f64,
    /// At the last accepted solution.
    flux: f64,
    lag: f64,
}

/// ln(1 + e^x) and its slope.
#[inline(always)]
fn ramp(x: f64) -> [f64; 2] {
    // Past these limits the curve and its asymptotes are the same in f64.
    let e = exp(x.clamp(-700., 40.));
    [ln(1. + e) + (x - 40.).max(0.), e / (1. + e)]
}

impl Core {
    pub fn new(m: CoreModel) -> Self {
        Self {
            extra: 1. / m.lsat - 1. / m.l,
            m,
            flux: 0.,
            lag: 0.,
        }
    }

    /// Current without the lag, and its slope.
    #[inline(always)]
    fn curve(&self, flux: f64) -> [f64; 2] {
        let m = &self.m;
        let [up, up_slope] = ramp((flux - m.flux) / m.knee);
        let [down, down_slope] = ramp((-flux - m.flux) / m.knee);
        [
            flux / m.l + self.extra * m.knee * (up - down),
            1. / m.l + self.extra * (up_slope + down_slope),
        ]
    }

    /// Lag at `flux`, coming from the last accepted solution, and its slope.
    #[inline(always)]
    fn lag(&self, flux: f64) -> [f64; 2] {
        let change = flux - self.flux;
        let way = if change < 0. { -1. } else { 1. };
        let left = (way - self.lag) * exp(-change.abs() / self.m.fh);
        [way - left, way * left / self.m.fh]
    }

    /// Current and its derivative with respect to flux.
    #[inline(always)]
    pub fn respond(&self, flux: f64) -> [f64; 2] {
        let ([i, g], [lag, slope]) = (self.curve(flux), self.lag(flux));
        [i + self.m.ih * lag, g + self.m.ih * slope]
    }

    /// Move to an accepted solution.
    #[inline(always)]
    pub fn accept(&mut self, flux: f64) {
        self.lag = self.lag(flux)[0].clamp(-1., 1.);
        self.flux = flux;
    }

    /// Come to rest with a constant current `i`, without remanence. Returns
    /// the flux.
    pub fn rest(&mut self, i: f64) -> f64 {
        // The curve never gives less than flux / L.
        let (mut low, mut high) = (-i.abs() * self.m.l, i.abs() * self.m.l);
        for _ in 0..100 {
            let middle = 0.5 * (low + high);
            if self.curve(middle)[0] < i {
                low = middle;
            } else {
                high = middle;
            }
        }
        (self.flux, self.lag) = (0.5 * (low + high), 0.);
        self.flux
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn core(ih: f64) -> Core {
        Core::new(CoreModel {
            l: 2.,
            flux: 0.1,
            knee: 0.01,
            lsat: 0.01,
            ih,
            fh: 0.02,
        })
    }

    #[test]
    fn slopes_and_limits() {
        let mut c = core(1e-3);
        c.accept(0.03);
        c.accept(0.02);
        for k in -400..400 {
            let x = k as f64 * 1e-3 + 3e-4;
            let d = 1e-7;
            let slope = (c.respond(x + d)[0] - c.respond(x - d)[0]) / (2. * d);
            assert!((slope / c.respond(x)[1] - 1.).abs() < 1e-5, "{x}");
        }
        let c = core(0.);
        assert!((c.respond(1e-3)[1] * 2. - 1.).abs() < 0.02);
        assert!((c.respond(0.3)[1] * 0.01 - 1.).abs() < 1e-6);
        assert!(c.respond(1e6)[0].is_finite() && c.respond(-1e6)[0].is_finite());
    }

    #[test]
    fn rests_at_the_given_current() {
        for i in [0., 1e-3, -0.04, 5.] {
            let mut c = core(1e-3);
            let flux = c.rest(i);
            assert!((c.respond(flux)[0] - i).abs() < 1e-12 * (1. + i.abs()));
        }
    }

    /// Whatever the path, the core must not return more energy than it got.
    #[test]
    fn loops_lose_energy() {
        for (ih, peak) in [(1e-3, 0.01), (1e-3, 0.05), (1e-3, 0.15), (0., 0.15)] {
            let mut c = core(ih);
            let mut energy = [0.; 8];
            for (n, energy) in energy.iter_mut().enumerate() {
                let mut last = c.respond(c.flux)[0];
                for k in 1..=20_000 {
                    let t = std::f64::consts::TAU * k as f64 / 20_000.;
                    // A minor loop inside the major one.
                    let flux = peak * (t.sin() + 0.4 * (5. * t).sin());
                    let i = c.respond(flux)[0];
                    *energy += 0.5 * (i + last) * (flux - c.flux);
                    c.accept(flux);
                    last = i;
                }
                if ih == 0. {
                    assert!(energy.abs() < 1e-9, "{energy:e}");
                } else {
                    assert!(*energy > 0., "cycle {n}: {energy:e}");
                }
            }
            // Small loops take a few cycles to settle, then repeat.
            assert!((energy[7] - energy[6]).abs() <= 1e-3 * energy[6].abs() + 1e-9);
        }
    }
}
