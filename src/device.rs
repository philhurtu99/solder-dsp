//! Junction devices, written as currents through voltage-controlled ports.
use crate::lane::Num;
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
pub struct Response<T> {
    pub i: [T; 2],
    pub g: [T; 4],
    pub q: [T; 2],
    pub c: [T; 4],
}

/// The part every junction shares, the exponential law and the depletion
/// charge, laid out to be evaluated four ports at a time.
#[derive(Clone, Default)]
pub struct Junctions {
    channels: usize,
    ports: Vec<Port>,
    lanes: Vec<Lanes>,
    charged: bool,
    #[cfg(target_arch = "x86_64")]
    wide: bool,
    /// exp(v/vt) and its derivative with respect to v/vt.
    pub e: [Vec<f64>; 2],
    /// Depletion charge and capacitance.
    pub depletion: [Vec<f64>; 2],
}

/// What limiting needs.
#[derive(Clone, Copy)]
struct Port {
    vt: f64,
    /// Voltage above which Newton steps are limited.
    critical: f64,
}

/// The exponential goes on linearly past this many thermal voltages, so that
/// a wild iterate stays finite.
const MAX: f64 = 80.;
/// Below this the junction is off. Going further only makes denormals, which
/// are very slow to compute with.
const MIN: f64 = -100.;
const WIDTH: usize = 4;
type Lane = [f64; WIDTH];

#[derive(Clone, Copy, Default)]
struct Lanes {
    per_vt: Lane,
    c: Lane,
    per_vj: Lane,
    m: Lane,
    /// vj / (1 - m)
    scale: Lane,
    /// Past the knee the capacitance goes on linearly, as in SPICE with
    /// FC = 0.5.
    knee: Lane,
    c_knee: Lane,
    slope: Lane,
}

impl Junctions {
    /// Each port takes `channels` places in a row.
    pub fn new(devices: impl Iterator<Item = Device>, channels: usize) -> Self {
        let mut ports = Vec::new();
        let mut lanes: Vec<Lanes> = Vec::new();
        let mut charged = false;
        for d in devices {
            let mut add = |is: f64, vt: f64, j: &Depletion| {
                for _ in 0..channels {
                    let k = ports.len() % WIDTH;
                    if k == 0 {
                        lanes.push(Lanes::default());
                    }
                    let l = lanes.last_mut().unwrap();
                    let c_knee = j.c * 0.5f64.powf(-j.m);
                    l.per_vt[k] = 1. / vt;
                    l.c[k] = j.c;
                    l.per_vj[k] = 1. / j.vj;
                    l.m[k] = j.m;
                    l.scale[k] = j.vj / (1. - j.m);
                    l.knee[k] = 0.5 * j.vj;
                    l.c_knee[k] = c_knee;
                    l.slope[k] = c_knee * j.m / (0.5 * j.vj);
                    charged |= j.c > 0.;
                    ports.push(Port {
                        vt,
                        critical: vt * (vt / (std::f64::consts::SQRT_2 * is)).ln(),
                    });
                }
            };
            match d {
                Device::Diode(m) => add(m.is, m.n * VT, &m.depletion),
                Device::Bjt(m) => {
                    add(m.is, VT, &m.be);
                    add(m.is, VT, &m.bc);
                }
            }
        }
        let padded = lanes.len() * WIDTH;
        Self {
            charged,
            #[cfg(target_arch = "x86_64")]
            wide: crate::math::wide::available(),
            channels,
            e: [vec![0.; padded], vec![0.; padded]],
            depletion: [vec![0.; padded], vec![0.; padded]],
            lanes,
            ports,
        }
    }

    /// Fill `e` and `depletion` for the port voltages `v`.
    #[inline(always)]
    pub fn eval(&mut self, v: &[f64]) {
        #[cfg(target_arch = "x86_64")]
        if self.wide {
            // SAFETY: `wide` is only set when the CPU has AVX2 and FMA.
            return unsafe { self.eval_wide(v) };
        }
        self.eval_each(v);
    }

    fn eval_each(&mut self, v: &[f64]) {
        for (n, &v) in v.iter().enumerate() {
            let (l, k) = (&self.lanes[n / WIDTH], n % WIDTH);
            let x = v * l.per_vt[k];
            let d = exp(x.clamp(MIN, MAX));
            self.e[0][n] = d + d * (x - MAX).max(0.);
            self.e[1][n] = d;
            if self.charged {
                let s = 1. - v.min(l.knee[k]) * l.per_vj[k];
                let c = l.c[k] * exp(-l.m[k] * ln(s));
                let d = (v - l.knee[k]).max(0.);
                let q = (l.c[k] - c * s) * l.scale[k];
                self.depletion[0][n] = q + d * (l.c_knee[k] + 0.5 * l.slope[k] * d);
                self.depletion[1][n] = c + l.slope[k] * d;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn eval_wide(&mut self, v: &[f64]) {
        use crate::math::wide;
        use std::arch::x86_64::*;
        let set = _mm256_set1_pd;
        // SAFETY: a `Lane` is exactly the 32 bytes read or written.
        let load = |x: &Lane| unsafe { _mm256_loadu_pd(x.as_ptr()) };
        // SAFETY: as above.
        let store = |out: &mut Lane, x: __m256d| unsafe { _mm256_storeu_pd(out.as_mut_ptr(), x) };
        let zero = _mm256_setzero_pd();
        let [e, de] = self.e.each_mut().map(|x| x.as_chunks_mut::<WIDTH>().0);
        let [charge, capacitance] = self
            .depletion
            .each_mut()
            .map(|x| x.as_chunks_mut::<WIDTH>().0);
        let groups = self.lanes.iter().zip(v.chunks(WIDTH)).zip(e).zip(de);
        for ((((l, v), e), de), (charge, capacitance)) in
            groups.zip(charge.iter_mut().zip(capacitance))
        {
            let mut padded = [0.; WIDTH];
            for (p, v) in padded.iter_mut().zip(v) {
                *p = *v;
            }
            let v = load(&padded);
            let x = _mm256_mul_pd(v, load(&l.per_vt));
            let d = wide::exp(_mm256_max_pd(_mm256_min_pd(x, set(MAX)), set(MIN)));
            let over = _mm256_max_pd(_mm256_sub_pd(x, set(MAX)), zero);
            store(e, _mm256_fmadd_pd(d, over, d));
            store(de, d);
            if !self.charged {
                continue;
            }
            let (knee, slope) = (load(&l.knee), load(&l.slope));
            let s = _mm256_fnmadd_pd(_mm256_min_pd(v, knee), load(&l.per_vj), set(1.));
            let power = _mm256_mul_pd(load(&l.m), wide::ln(s));
            let c = _mm256_mul_pd(load(&l.c), wide::exp(_mm256_sub_pd(zero, power)));
            let d = _mm256_max_pd(_mm256_sub_pd(v, knee), zero);
            let q = _mm256_mul_pd(_mm256_fnmadd_pd(c, s, load(&l.c)), load(&l.scale));
            let rise = _mm256_fmadd_pd(_mm256_mul_pd(set(0.5), slope), d, load(&l.c_knee));
            store(charge, _mm256_fmadd_pd(d, rise, q));
            store(capacitance, _mm256_fmadd_pd(slope, d, c));
        }
    }

    /// SPICE junction limiting: follow the exponential in log space. Updates
    /// `new` in place and returns which channels moved, one bit each.
    #[inline(always)]
    pub fn limit(&self, new: &mut [f64], old: &[f64]) -> u8 {
        let mut moved = 0;
        for (n, ((new, &old), p)) in new.iter_mut().zip(old).zip(&self.ports).enumerate() {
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
                moved |= 1 << (n % self.channels);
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

    pub fn law(&self) -> Law {
        match self {
            Device::Diode(m) => Law {
                is: m.is,
                per_vt: 1. / (m.n * VT),
                tf: m.tt,
                ..Law::default()
            },
            Device::Bjt(m) => Law {
                is: m.is,
                per_vt: 1. / VT,
                per_bf: 1. / m.bf,
                per_br: 1. / m.br,
                // Zero for an infinite Early voltage.
                per_vaf: 1. / m.vaf,
                tf: m.tf,
                tr: m.tr,
            },
        }
    }
}

/// Model parameters in the form the equations use them.
#[derive(Clone, Copy, Debug, Default)]
pub struct Law {
    is: f64,
    per_vt: f64,
    per_bf: f64,
    per_br: f64,
    per_vaf: f64,
    tf: f64,
    tr: f64,
}

impl Law {
    /// A diode, from its shared junction terms.
    #[inline(always)]
    pub fn diode<T: Num>(&self, e: [T; 2], [q, c]: [T; 2]) -> Response<T> {
        let (i, g) = (
            (e[0] - T::all(1.)) * self.is,
            e[1] * (self.is * self.per_vt),
        );
        let no = T::default();
        Response {
            i: [i, no],
            g: [g, no, no, no],
            q: [q + i * self.tf, no],
            c: [c + g * self.tf, no, no, no],
        }
    }

    /// A transistor, from the shared terms of both junctions and the
    /// base-collector voltage.
    #[inline(always)]
    pub fn bjt<T: Num>(&self, vbc: T, e: [[T; 2]; 2], depletion: [[T; 2]; 2]) -> Response<T> {
        let [[ef, df], [er, dr]] = e;
        let g = self.is * self.per_vt;
        let (gf, gr) = (df * g, dr * g);
        let (no, one) = (T::default(), T::all(1.));
        // Transport current, scaled by the forward Early effect.
        let early = one - vbc * self.per_vaf;
        let icc = (ef - er) * self.is;
        let it = icc * early;
        let (it_f, it_r) = (gf * early, no - gr * early - icc * self.per_vaf);
        let (forward, reverse) = ((ef - one) * self.is, (er - one) * self.is);
        // Stored charge: depletion, plus transit time × current.
        let [[qe, ce], [qc, cc]] = depletion;
        Response {
            i: [it + forward * self.per_bf, reverse * self.per_br - it],
            g: [
                it_f + gf * self.per_bf,
                it_r,
                no - it_f,
                gr * self.per_br - it_r,
            ],
            q: [qe + forward * early * self.tf, qc + reverse * self.tr],
            c: [
                ce + it_f * self.tf,
                no - forward * (self.tf * self.per_vaf),
                no,
                cc + gr * self.tr,
            ],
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
            let mut j = Junctions::new(std::iter::once(d), 1);
            let mut eval = |v: [f64; 2]| {
                j.eval(&v);
                let port = |x: &[Vec<f64>; 2], p: usize| [x[0][p], x[1][p]];
                match d {
                    Device::Diode(_) => d.law().diode(port(&j.e, 0), port(&j.depletion, 0)),
                    Device::Bjt(_) => {
                        let e = [port(&j.e, 0), port(&j.e, 1)];
                        let depletion = [port(&j.depletion, 0), port(&j.depletion, 1)];
                        d.law().bjt(v[1], e, depletion)
                    }
                }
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

    /// The path for CPUs without AVX2 is otherwise never run on one that has it.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn both_kernels_agree() {
        let model = |c, m| DiodeModel {
            is: 1e-12,
            n: 1.5,
            depletion: Depletion { c, vj: 0.7, m },
            tt: 0.,
        };
        // Five ports, so that the last group is incomplete.
        let devices = [0., 1e-12, 5e-12, 2e-11, 1e-10].map(|c| Device::Diode(model(c, 0.4)));
        let mut j = Junctions::new(devices.into_iter(), 1);
        if !j.wide {
            return;
        }
        for k in -3000..500 {
            let v: Vec<f64> = (0..5).map(|p| f64::from(k + p) * 0.01).collect();
            j.eval_each(&v);
            let (e, depletion) = (j.e.clone(), j.depletion.clone());
            // SAFETY: `wide` says the features are there.
            unsafe { j.eval_wide(&v) };
            for p in 0..5 {
                for n in 0..2 {
                    let near = |a: f64, b: f64, floor: f64| {
                        assert!((a - b).abs() <= 1e-13 * a.abs() + floor, "{v:?}: {a} {b}");
                    };
                    near(e[n][p], j.e[n][p], 0.);
                    near(depletion[n][p], j.depletion[n][p], 1e-26);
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
        let mut j = Junctions::new(std::iter::once(d), 1);
        let mut at = |v: f64| {
            j.eval(&[v]);
            [j.depletion[0][0], j.depletion[1][0]]
        };
        let (a, b) = (at(0.4 - 1e-9), at(0.4 + 1e-9));
        assert!((a[0] - b[0]).abs() < 1e-19 && (a[1] - b[1]).abs() < 1e-18);
        assert!(at(0.)[0].abs() < 1e-25);
    }
}
