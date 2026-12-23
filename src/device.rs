//! Junction devices, written as currents through voltage-controlled ports.
use crate::math::{exp, ln};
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

/// Response of a device at given port voltages. Matrices are 2×2 row-major.
#[derive(Clone, Copy, Debug, Default)]
pub struct Response {
    pub i: [f64; 2],
    pub g: [f64; 4],
    pub q: [f64; 2],
    pub c: [f64; 4],
}

/// The part every junction shares, one entry per port so that it vectorizes:
/// the exponential law and the depletion charge.
#[derive(Default)]
pub struct Junctions {
    ports: Vec<Port>,
    charged: bool,
    /// exp(v/vt) and its derivative with respect to v/vt.
    pub e: Vec<[f64; 2]>,
    /// Depletion charge and capacitance.
    pub depletion: Vec<[f64; 2]>,
}

#[derive(Clone, Copy)]
struct Port {
    vt: f64,
    per_vt: f64,
    /// Voltage above which Newton steps are limited.
    critical: f64,
    c: f64,
    per_vj: f64,
    m: f64,
    /// vj / (1 - m)
    scale: f64,
    /// Past the knee the capacitance goes on linearly, as in SPICE with
    /// FC = 0.5.
    knee: f64,
    c_knee: f64,
    slope: f64,
}

impl Junctions {
    pub fn new(devices: impl Iterator<Item = Device>) -> Self {
        let mut ports = Vec::new();
        for d in devices {
            let mut add = |is: f64, vt: f64, j: &Depletion| {
                let c_knee = j.c * 0.5f64.powf(-j.m);
                ports.push(Port {
                    vt,
                    per_vt: 1. / vt,
                    critical: vt * (vt / (std::f64::consts::SQRT_2 * is)).ln(),
                    c: j.c,
                    per_vj: 1. / j.vj,
                    m: j.m,
                    scale: j.vj / (1. - j.m),
                    knee: 0.5 * j.vj,
                    c_knee,
                    slope: c_knee * j.m / (0.5 * j.vj),
                });
            };
            match d {
                Device::Diode(m) => add(m.is, m.n * VT, &m.depletion),
                Device::Bjt(m) => {
                    add(m.is, VT, &m.be);
                    add(m.is, VT, &m.bc);
                }
            }
        }
        Self {
            charged: ports.iter().any(|p| p.c > 0.),
            e: vec![[0.; 2]; ports.len()],
            depletion: vec![[0.; 2]; ports.len()],
            ports,
        }
    }

    #[inline(always)]
    pub fn eval(&mut self, v: &[f64]) {
        // Continue linearly past e^80 so a wild iterate stays finite.
        const MAX: f64 = 80.;
        for ((e, p), v) in self.e.iter_mut().zip(&self.ports).zip(v) {
            let x = v * p.per_vt;
            let d = exp(x.min(MAX));
            *e = [d + d * (x - MAX).max(0.), d];
        }
        if !self.charged {
            return;
        }
        for ((out, p), v) in self.depletion.iter_mut().zip(&self.ports).zip(v) {
            let s = 1. - v.min(p.knee) * p.per_vj;
            let c = p.c * exp(-p.m * ln(s));
            let d = (v - p.knee).max(0.);
            *out = [
                (p.c - c * s) * p.scale + d * (p.c_knee + 0.5 * p.slope * d),
                c + p.slope * d,
            ];
        }
    }

    /// SPICE junction limiting: follow the exponential in log space. Updates
    /// `new` in place and returns true if anything moved.
    #[inline(always)]
    pub fn limit(&self, new: &mut [f64], old: &[f64]) -> bool {
        let mut moved = false;
        for ((new, &old), p) in new.iter_mut().zip(old).zip(&self.ports) {
            if *new > p.critical && (*new - old).abs() > 2. * p.vt {
                *new = if old > 0. {
                    let a = 1. + (*new - old) / p.vt;
                    if a > 0. {
                        old + p.vt * a.ln()
                    } else {
                        p.critical
                    }
                } else {
                    p.vt * (*new / p.vt).ln()
                };
                moved = true;
            }
        }
        moved
    }
}

impl Device {
    #[inline(always)]
    pub fn ports(&self) -> usize {
        match self {
            Device::Diode(_) => 1,
            Device::Bjt(_) => 2,
        }
    }

    /// Combine the shared junction terms, given for this device's ports.
    #[inline(always)]
    pub fn respond(&self, v: &[f64], e: &[[f64; 2]], depletion: &[[f64; 2]]) -> Response {
        match self {
            Device::Diode(m) => {
                let vt = m.n * VT;
                let (i, g) = (m.is * (e[0][0] - 1.), m.is * e[0][1] / vt);
                let [q, c] = depletion[0];
                Response {
                    i: [i, 0.],
                    g: [g, 0., 0., 0.],
                    q: [q + m.tt * i, 0.],
                    c: [c + m.tt * g, 0., 0., 0.],
                }
            }
            Device::Bjt(m) => {
                let ([ef, df], [er, dr]) = (e[0], e[1]);
                let (gf, gr) = (m.is * df * (1. / VT), m.is * dr * (1. / VT));
                // Transport current, scaled by the forward Early effect.
                // An infinite Early voltage gives k = 0.
                let k = 1. / m.vaf;
                let early = 1. - v[1] * k;
                let icc = m.is * (ef - er);
                let it = icc * early;
                let (it_f, it_r) = (gf * early, -gr * early - icc * k);
                let (forward, reverse) = (m.is * (ef - 1.), m.is * (er - 1.));
                let (ibe, ibc) = (forward / m.bf, reverse / m.br);
                // Stored charge: depletion, plus transit time × current.
                let ([qe, ce], [qc, cc]) = (depletion[0], depletion[1]);
                Response {
                    i: [it + ibe, ibc - it],
                    g: [it_f + gf / m.bf, it_r, -it_f, gr / m.br - it_r],
                    q: [qe + m.tf * forward * early, qc + m.tr * reverse],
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
            let mut j = Junctions::new(std::iter::once(d));
            let mut eval = |v: [f64; 2]| {
                j.eval(&v);
                d.respond(&v, &j.e, &j.depletion)
            };
            let at = eval(v);
            for col in 0..d.ports() {
                let h = 1e-6;
                let (mut a, mut b) = (v, v);
                a[col] += h;
                b[col] -= h;
                let (a, b) = (eval(a), eval(b));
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
        let depletion = Depletion {
            c: 1e-11,
            vj: 0.8,
            m: 0.4,
        };
        let d = Device::Diode(DiodeModel {
            is: 1e-14,
            n: 1.,
            depletion,
            tt: 0.,
        });
        let mut j = Junctions::new(std::iter::once(d));
        let mut at = |v: f64| {
            j.eval(&[v]);
            j.depletion[0]
        };
        let (a, b) = (at(0.4 - 1e-9), at(0.4 + 1e-9));
        assert!((a[0] - b[0]).abs() < 1e-19 && (a[1] - b[1]).abs() < 1e-18);
        assert!(at(0.)[0].abs() < 1e-25);
    }
}
