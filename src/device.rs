//! Junction devices, written as currents through voltage-controlled ports.
use crate::netlist::{BjtModel, DiodeModel};

/// Thermal voltage at 27 °C, the usual SPICE default.
pub const VT: f64 = 1.380649e-23 * 300.15 / 1.602176634e-19;

#[derive(Clone, Copy, Debug)]
pub enum Device {
    /// One port: anode to cathode.
    Diode(DiodeModel),
    /// Two ports: base-emitter then base-collector. A PNP uses the same
    /// equations with both ports reversed.
    Bjt(BjtModel),
}

/// exp(x) and its derivative, continued linearly so a wild iterate stays finite.
fn exp(x: f64) -> (f64, f64) {
    const MAX: f64 = 80.;
    if x > MAX {
        let e = MAX.exp();
        (e * (1. + x - MAX), e)
    } else {
        let e = x.exp();
        (e, e)
    }
}

/// SPICE junction limiting: follow the exponential in log space.
fn limit(new: f64, old: f64, vt: f64, is: f64) -> f64 {
    let critical = vt * (vt / (std::f64::consts::SQRT_2 * is)).ln();
    if new <= critical || (new - old).abs() <= 2. * vt {
        return new;
    }
    if old > 0. {
        let a = 1. + (new - old) / vt;
        if a > 0. { old + vt * a.ln() } else { critical }
    } else {
        vt * (new / vt).ln()
    }
}

impl Device {
    pub fn ports(&self) -> usize {
        match self {
            Device::Diode(_) => 1,
            Device::Bjt(_) => 2,
        }
    }

    /// Port currents and the 2×2 row-major conductance block.
    pub fn eval(&self, v: &[f64]) -> ([f64; 2], [f64; 4]) {
        match self {
            Device::Diode(m) => {
                let vt = m.n * VT;
                let (e, d) = exp(v[0] / vt);
                ([m.is * (e - 1.), 0.], [m.is * d / vt, 0., 0., 0.])
            }
            Device::Bjt(m) => {
                let (ef, df) = exp(v[0] / VT);
                let (er, dr) = exp(v[1] / VT);
                let (gf, gr) = (m.is * df / VT, m.is * dr / VT);
                // Transport current, scaled by the forward Early effect.
                let k = if m.vaf.is_finite() { 1. / m.vaf } else { 0. };
                let early = 1. - v[1] * k;
                let icc = m.is * (ef - er);
                let it = icc * early;
                let (it_f, it_r) = (gf * early, -gr * early - icc * k);
                let ibe = m.is / m.bf * (ef - 1.);
                let ibc = m.is / m.br * (er - 1.);
                (
                    [it + ibe, ibc - it],
                    [it_f + gf / m.bf, it_r, -it_f, gr / m.br - it_r],
                )
            }
        }
    }

    /// Limit a Newton update in place. Returns true if anything moved.
    pub fn limit(&self, new: &mut [f64], old: &[f64]) -> bool {
        let (vt, is) = match self {
            Device::Diode(m) => (m.n * VT, m.is),
            Device::Bjt(m) => (VT, m.is),
        };
        let mut moved = false;
        for (n, o) in new.iter_mut().zip(old) {
            let l = limit(*n, *o, vt, is);
            moved |= l != *n;
            *n = l;
        }
        moved
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derivatives_match_finite_differences() {
        let q = Device::Bjt(BjtModel {
            is: 1e-14,
            bf: 200.,
            br: 3.,
            vaf: 80.,
            pnp: false,
        });
        for v in [[0.62, -4.], [0.65, 0.55], [-1., 0.6]] {
            let (_, g) = q.eval(&v);
            for c in 0..2 {
                let h = 1e-6;
                let (mut a, mut b) = (v, v);
                a[c] += h;
                b[c] -= h;
                let (ia, ib) = (q.eval(&a).0, q.eval(&b).0);
                for r in 0..2 {
                    let d = (ia[r] - ib[r]) / (2. * h);
                    assert!(
                        (d - g[r * 2 + c]).abs() < 1e-6 * d.abs() + 1e-10,
                        "{v:?} {r}{c}"
                    );
                }
            }
        }
    }
}
