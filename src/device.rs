//! Junction devices, written as currents through voltage-controlled ports.
use crate::netlist::{BjtModel, Depletion, DiodeModel};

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

/// Response of a device at given port voltages. Matrices are 2×2 row-major.
#[derive(Clone, Copy, Debug, Default)]
pub struct Response {
    pub i: [f64; 2],
    pub g: [f64; 4],
    pub q: [f64; 2],
    pub c: [f64; 4],
}

/// Depletion charge and capacitance. Past half the built-in potential the
/// capacitance continues linearly, as in SPICE with FC = 0.5.
fn depletion(j: &Depletion, v: f64) -> (f64, f64) {
    const FC: f64 = 0.5;
    if j.c == 0. {
        return (0., 0.);
    }
    let below = |v: f64| {
        let s = 1. - v / j.vj;
        let c = j.c * s.powf(-j.m);
        ((j.c * j.vj - c * s * j.vj) / (1. - j.m), c)
    };
    let knee = FC * j.vj;
    if v < knee {
        return below(v);
    }
    let (q, c) = below(knee);
    let slope = c * j.m / (j.vj * (1. - FC));
    let d = v - knee;
    (q + d * (c + 0.5 * slope * d), c + slope * d)
}

impl Device {
    pub fn ports(&self) -> usize {
        match self {
            Device::Diode(_) => 1,
            Device::Bjt(_) => 2,
        }
    }

    pub fn eval(&self, v: &[f64]) -> Response {
        match self {
            Device::Diode(m) => {
                let vt = m.n * VT;
                let (e, d) = exp(v[0] / vt);
                let (i, g) = (m.is * (e - 1.), m.is * d / vt);
                let (q, c) = depletion(&m.depletion, v[0]);
                Response {
                    i: [i, 0.],
                    g: [g, 0., 0., 0.],
                    q: [q + m.tt * i, 0.],
                    c: [c + m.tt * g, 0., 0., 0.],
                }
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
                // Stored charge: depletion, plus transit time × current.
                let (qe, ce) = depletion(&m.be, v[0]);
                let (qc, cc) = depletion(&m.bc, v[1]);
                let forward = m.is * (ef - 1.);
                Response {
                    i: [it + ibe, ibc - it],
                    g: [it_f + gf / m.bf, it_r, -it_f, gr / m.br - it_r],
                    q: [qe + m.tf * forward * early, qc + m.tr * m.is * (er - 1.)],
                    c: [
                        ce + m.tf * gf * early,
                        -m.tf * forward * k,
                        0.,
                        cc + m.tr * gr,
                    ],
                }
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
        let j = |c| Depletion {
            c,
            vj: 0.75,
            m: 0.33,
        };
        let bjt = Device::Bjt(BjtModel {
            is: 1e-14,
            bf: 200.,
            br: 3.,
            vaf: 80.,
            be: j(20e-12),
            bc: j(5e-12),
            tf: 4e-10,
            tr: 5e-8,
            pnp: false,
        });
        let diode = Device::Diode(DiodeModel {
            is: 1e-9,
            n: 1.8,
            depletion: j(4e-12),
            tt: 1e-8,
        });
        for (d, v) in [
            (bjt, [0.62, -4.]),
            (bjt, [0.65, 0.55]),
            (bjt, [-1., 0.6]),
            (diode, [0.6, 0.]),
            (diode, [-5., 0.]),
        ] {
            let at = d.eval(&v);
            for col in 0..d.ports() {
                let h = 1e-6;
                let (mut a, mut b) = (v, v);
                a[col] += h;
                b[col] -= h;
                let (a, b) = (d.eval(&a), d.eval(&b));
                for r in 0..d.ports() {
                    let di = (a.i[r] - b.i[r]) / (2. * h);
                    let dq = (a.q[r] - b.q[r]) / (2. * h);
                    let (g, c) = (at.g[r * 2 + col], at.c[r * 2 + col]);
                    assert!((di - g).abs() < 1e-6 * di.abs() + 1e-10, "{v:?} g{r}{col}");
                    assert!((dq - c).abs() < 1e-6 * dq.abs() + 1e-18, "{v:?} c{r}{col}");
                }
            }
        }
    }

    #[test]
    fn depletion_is_continuous_at_the_knee() {
        let j = Depletion {
            c: 1e-11,
            vj: 0.8,
            m: 0.4,
        };
        let (a, b) = (depletion(&j, 0.4 - 1e-9), depletion(&j, 0.4 + 1e-9));
        assert!((a.0 - b.0).abs() < 1e-19 && (a.1 - b.1).abs() < 1e-18);
        assert!(depletion(&j, 0.).0.abs() < 1e-25);
    }
}
