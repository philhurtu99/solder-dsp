//! Nodal discretization reduced to the nonlinear ports.
//!
//! Reactive parts use trapezoidal companion models: a conductance in the
//! linear system plus one history current `s`. With `S` the inverse of that
//! system, every quantity we need is a linear function of the histories `s`,
//! the inputs `u` and the junction currents `i`:
//!
//! ```text
//! [ junction voltages v ]       [ s ]
//! [ reactive voltages   ] = T · [ u ]
//! [ probes              ]       [ i ]
//! ```
//!
//! Junction charge `q(v)` uses the same rule. Its current `2q/dt - h` depends
//! only on the junction voltages, so it is part of `i` and adds no unknowns.
//!
//! Each sample solves `v = p + K i(v)` by Newton, where `K` is the block of
//! `T` coupling junctions together, then updates `s` and the probes. `T` is
//! rebuilt only when a pot moves.
use crate::device::{Device, Response};
use crate::linalg::{dot, solve};
use crate::netlist::{Kind, Netlist};
use std::fmt;

/// Shunts every junction, as SPICE does.
const GMIN: f64 = 1e-12;
/// Conductance moved from every junction into the linear system. Nodes that
/// touch only junctions would otherwise hang on GMIN, and `K` near 1e12 Ω
/// turns rounding into volts. `evaluate` subtracts it again, so the circuit is
/// unchanged. The value only affects conditioning.
const SPLIT: f64 = 1e-4;
const TOLERANCE: f64 = 1e-8;
const ITERATIONS: usize = 40;
/// Fraction of a pot's track left at each end, to keep it from shorting.
const POT_END: f64 = 1e-4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Converged,
    /// The sample was dropped: outputs and state hold their last valid values.
    Held,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub samples: u64,
    pub iterations: u64,
    /// Samples that needed smaller steps toward the new input.
    pub continued: u64,
    pub held: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum BuildError {
    SampleRate,
    /// No unique solution: a floating node or a loop of ideal sources.
    Singular,
    OperatingPoint,
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::SampleRate => "sample rate must be positive",
            Self::Singular => "no unique solution: check for floating nodes or source loops",
            Self::OperatingPoint => "no DC operating point found",
        })
    }
}
impl std::error::Error for BuildError {}

/// Conductance between two unknowns; `None` is ground.
type Pair = [Option<usize>; 2];

struct Reactive {
    pair: Pair,
    value: f64,
    inductor: bool,
}

struct Pot {
    top: Pair,
    bottom: Pair,
    value: f64,
    param: usize,
}

struct Matrices {
    /// Fixed stamps, then the full system, its inverse and T.
    base: Vec<f64>,
    a: Vec<f64>,
    inverse: Vec<f64>,
    t: Vec<f64>,
}

pub struct Engine {
    unknowns: usize,
    dt: f64,
    reactive: Vec<Reactive>,
    pots: Vec<Pot>,
    ports: Vec<Pair>,
    devices: Vec<(usize, Device)>,
    /// Columns of source injections: constant first, then the audio inputs.
    sources: Vec<Vec<(usize, f64)>>,
    probes: Vec<Option<usize>>,
    params: Vec<f64>,
    dirty: bool,
    m: Matrices,

    s: Vec<f64>,
    v: Vec<f64>,
    /// Charge history of each junction.
    h: Vec<f64>,
    /// 2/dt, or zero while finding the operating point.
    rate: f64,
    held: Vec<f64>,
    // Per-sample workspace. `x` is [s | u | i], the columns of T.
    x: Vec<f64>,
    p: Vec<f64>,
    target: Vec<f64>,
    trial: Vec<f64>,
    /// Last solution found along the way to the target.
    reached: Vec<f64>,
    next: Vec<f64>,
    i: Vec<f64>,
    g: Vec<f64>,
    q: Vec<f64>,
    jacobian: Vec<f64>,
    stats: Stats,
}

fn stamp(a: &mut [f64], n: usize, [p, q]: Pair, g: f64) {
    if let Some(p) = p {
        a[p * n + p] += g;
    }
    if let Some(q) = q {
        a[q * n + q] += g;
    }
    if let (Some(p), Some(q)) = (p, q) {
        a[p * n + q] -= g;
        a[q * n + p] -= g;
    }
}

impl Engine {
    /// Compile a netlist and settle it at its DC operating point, with silent
    /// inputs and pots at half travel.
    pub fn new(net: &Netlist, sample_rate: f64) -> Result<Self, BuildError> {
        if !(sample_rate.is_finite() && sample_rate > 0.) {
            return Err(BuildError::SampleRate);
        }
        let nodes = net.nodes.len() - 1;
        let branches = net
            .elements
            .iter()
            .filter(|e| {
                matches!(
                    e.kind,
                    Kind::VoltageDc(_) | Kind::VoltageInput(_) | Kind::Vcvs(_)
                )
            })
            .count();
        let n = nodes + branches;
        let at = |node: usize| node.checked_sub(1);

        let mut base = vec![0.; n * n];
        let mut sources = vec![Vec::new(); 1 + net.inputs.len()];
        let (mut reactive, mut pots) = (Vec::new(), Vec::new());
        let (mut ports, mut devices): (Vec<Pair>, _) = (Vec::new(), Vec::new());
        let mut branch = nodes;
        for e in &net.elements {
            let k: Vec<_> = e.nodes.iter().map(|&x| at(x)).collect();
            let pair = [k[0], k[1]];
            match e.kind {
                Kind::Resistor(r) => stamp(&mut base, n, pair, 1. / r),
                Kind::Capacitor(value) => reactive.push(Reactive {
                    pair,
                    value,
                    inductor: false,
                }),
                Kind::Inductor(value) => reactive.push(Reactive {
                    pair,
                    value,
                    inductor: true,
                }),
                Kind::CurrentDc(_) | Kind::CurrentInput(_) => {
                    let (column, value) = match e.kind {
                        Kind::CurrentInput(i) => (1 + i, 1.),
                        Kind::CurrentDc(value) => (0, value),
                        _ => unreachable!(),
                    };
                    // SPICE direction: from plus, through the source, to minus.
                    for (node, sign) in pair.into_iter().zip([-1., 1.]) {
                        if let Some(node) = node {
                            sources[column].push((node, sign * value));
                        }
                    }
                }
                Kind::VoltageDc(_) | Kind::VoltageInput(_) | Kind::Vcvs(_) => {
                    for (node, sign) in pair.into_iter().zip([1., -1.]) {
                        if let Some(node) = node {
                            base[node * n + branch] += sign;
                            base[branch * n + node] += sign;
                        }
                    }
                    match e.kind {
                        Kind::VoltageDc(v) => sources[0].push((branch, v)),
                        Kind::VoltageInput(i) => sources[1 + i].push((branch, 1.)),
                        Kind::Vcvs(gain) => {
                            for (node, sign) in [k[2], k[3]].into_iter().zip([-1., 1.]) {
                                if let Some(node) = node {
                                    base[branch * n + node] += sign * gain;
                                }
                            }
                        }
                        _ => unreachable!(),
                    }
                    branch += 1;
                }
                Kind::Pot(value, param) => pots.push(Pot {
                    top: pair,
                    bottom: [k[1], k[2]],
                    value,
                    param,
                }),
                Kind::Diode(m) => {
                    devices.push((ports.len(), Device::Diode(m)));
                    ports.push(pair);
                }
                Kind::Bjt(m) => {
                    let (c, b, e) = (k[0], k[1], k[2]);
                    devices.push((ports.len(), Device::Bjt(m)));
                    if m.pnp {
                        ports.extend([[e, b], [c, b]]);
                    } else {
                        ports.extend([[b, e], [b, c]]);
                    }
                }
            }
        }
        for &p in &ports {
            stamp(&mut base, n, p, SPLIT);
        }

        let (np, ns, nu) = (ports.len(), reactive.len(), sources.len());
        let probes: Vec<_> = net.probes.iter().map(|&x| at(x)).collect();
        let columns = ns + nu + np;
        let mut engine = Self {
            unknowns: n,
            dt: 1. / sample_rate,
            m: Matrices {
                a: vec![0.; n * n],
                inverse: vec![0.; n * n],
                t: vec![0.; (np + ns + probes.len()) * columns],
                base,
            },
            s: vec![0.; ns],
            v: vec![0.; np],
            h: vec![0.; np],
            q: vec![0.; np],
            rate: 0.,
            held: vec![0.; probes.len()],
            x: vec![0.; columns],
            p: vec![0.; np],
            target: vec![0.; np],
            trial: vec![0.; np],
            reached: vec![0.; np],
            next: vec![0.; np],
            i: vec![0.; np],
            g: vec![0.; devices.len() * 4],
            jacobian: vec![0.; np * np],
            params: vec![0.5; net.params.len()],
            dirty: false,
            stats: Stats::default(),
            reactive,
            pots,
            ports,
            devices,
            sources,
            probes,
        };
        engine.reset()?;
        Ok(engine)
    }

    /// Return to the DC operating point for the current pot positions.
    pub fn reset(&mut self) -> Result<(), BuildError> {
        if !self.build(true) {
            return Err(BuildError::Singular);
        }
        self.s.fill(0.);
        self.v.fill(0.);
        self.h.fill(0.);
        self.rate = 0.;
        self.x.fill(0.);
        let ns = self.s.len();
        self.x[ns] = 1.;
        // All sources off is an exact solution, so walk up from there.
        self.targets();
        if !self.newton() && !self.walk() {
            return Err(BuildError::OperatingPoint);
        }
        self.currents();
        let np = self.v.len();
        for k in 0..ns {
            let v = dot(self.row(np + k), &self.x);
            self.s[k] = if self.reactive[k].inductor {
                -v * Self::DC_INDUCTOR
            } else {
                2. * self.reactive[k].value / self.dt * v
            };
        }
        for k in 0..self.held.len() {
            self.held[k] = dot(self.row(np + ns + k), &self.x);
        }
        if !self.build(false) {
            return Err(BuildError::Singular);
        }
        // No charge moves at rest, which leaves h = 2q/dt.
        self.rate = 2. / self.dt;
        for (h, q) in self.h.iter_mut().zip(&self.q) {
            *h = self.rate * q;
        }
        self.dirty = false;
        self.stats = Stats::default();
        Ok(())
    }

    /// An inductor is a 1 µΩ short at DC.
    const DC_INDUCTOR: f64 = 1e6;

    fn conductance(&self, r: &Reactive, dc: bool) -> f64 {
        match (r.inductor, dc) {
            (false, false) => 2. * r.value / self.dt,
            (false, true) => GMIN,
            (true, false) => self.dt / (2. * r.value),
            (true, true) => Self::DC_INDUCTOR,
        }
    }

    /// Rebuild T. Leaves the previous T untouched on failure.
    fn build(&mut self, dc: bool) -> bool {
        let n = self.unknowns;
        let mut a = std::mem::take(&mut self.m.a);
        a.copy_from_slice(&self.m.base);
        for r in &self.reactive {
            stamp(&mut a, n, r.pair, self.conductance(r, dc));
        }
        for p in &self.pots {
            let x = self.params[p.param].clamp(POT_END, 1. - POT_END);
            stamp(&mut a, n, p.top, 1. / (p.value * (1. - x)));
            stamp(&mut a, n, p.bottom, 1. / (p.value * x));
        }
        let inverse = &mut self.m.inverse;
        inverse.fill(0.);
        for k in 0..n {
            inverse[k * n + k] = 1.;
        }
        let ok = solve(&mut a, inverse, n, n) && inverse.iter().all(|x| x.is_finite());
        self.m.a = a;
        if !ok {
            return false;
        }

        let inverse = &self.m.inverse;
        let (np, ns, nu) = (self.ports.len(), self.reactive.len(), self.sources.len());
        let columns = ns + nu + np;
        let rows = self
            .ports
            .iter()
            .copied()
            .chain(self.reactive.iter().map(|r| r.pair))
            .chain(self.probes.iter().map(|&p| [p, None]));
        for (r, [p, q]) in rows.enumerate() {
            let pick = |c: usize| {
                p.map_or(0., |p| inverse[p * n + c]) - q.map_or(0., |q| inverse[q * n + c])
            };
            let across = |[p, q]: Pair| p.map_or(0., &pick) - q.map_or(0., &pick);
            let row = &mut self.m.t[r * columns..(r + 1) * columns];
            for (c, x) in self.reactive.iter().enumerate() {
                row[c] = across(x.pair);
            }
            for (c, x) in self.sources.iter().enumerate() {
                row[ns + c] = x.iter().map(|&(k, v)| pick(k) * v).sum();
            }
            for (c, &x) in self.ports.iter().enumerate() {
                row[ns + nu + c] = -across(x);
            }
        }
        true
    }

    fn row(&self, r: usize) -> &[f64] {
        let c = self.x.len();
        &self.m.t[r * c..(r + 1) * c]
    }

    /// Linear part of the junction voltages for the current `x`.
    fn targets(&mut self) {
        let linear = self.x.len() - self.v.len();
        for r in 0..self.v.len() {
            self.target[r] = dot(&self.row(r)[..linear], &self.x[..linear]);
        }
        self.p.copy_from_slice(&self.target);
        self.trial.copy_from_slice(&self.v);
    }

    /// Junction currents and conductances at `trial`, less the linear SPLIT.
    fn evaluate(&mut self) {
        for (k, &(at, d)) in self.devices.iter().enumerate() {
            let Response { mut i, mut g, q, c } = d.eval(&self.trial[at..at + d.ports()]);
            for (g, c) in g.iter_mut().zip(c) {
                *g += self.rate * c;
            }
            for p in 0..d.ports() {
                i[p] += (GMIN - SPLIT) * self.trial[at + p] + self.rate * q[p] - self.h[at + p];
                g[p * 3] += GMIN - SPLIT;
            }
            self.q[at..at + d.ports()].copy_from_slice(&q[..d.ports()]);
            self.i[at..at + d.ports()].copy_from_slice(&i[..d.ports()]);
            self.g[k * 4..k * 4 + 4].copy_from_slice(&g);
        }
    }

    /// Solve v = p + K i(v) from `trial`, leaving the root there.
    fn newton(&mut self) -> bool {
        let np = self.v.len();
        let columns = self.x.len();
        let first = columns - np;
        if np == 0 {
            return true;
        }
        for _ in 0..ITERATIONS {
            self.stats.iterations += 1;
            self.evaluate();
            // (I - K G) next = p + K (i - G trial)
            self.next.copy_from_slice(&self.p);
            for r in 0..np {
                let k = &self.m.t[r * columns + first..(r + 1) * columns];
                let j = &mut self.jacobian[r * np..(r + 1) * np];
                for (d, &(at, device)) in self.devices.iter().enumerate() {
                    let size = device.ports();
                    let g = &self.g[d * 4..d * 4 + 4];
                    for c in 0..size {
                        let kg: f64 = (0..size).map(|q| k[at + q] * g[q * 2 + c]).sum();
                        j[at + c] = -kg;
                        self.next[r] += k[at + c] * self.i[at + c] - kg * self.trial[at + c];
                    }
                }
                j[r] += 1.;
            }
            if !solve(&mut self.jacobian, &mut self.next, np, 1)
                || !self.next.iter().all(|v| v.is_finite())
            {
                return false;
            }
            let mut done = true;
            for &(at, d) in &self.devices {
                let span = at..at + d.ports();
                done &= !d.limit(&mut self.next[span.clone()], &self.trial[span]);
            }
            for (a, b) in self.next.iter().zip(&self.trial) {
                done &= (a - b).abs() <= TOLERANCE * (1. + a.abs());
            }
            self.trial.copy_from_slice(&self.next);
            if done {
                return true;
            }
        }
        false
    }

    /// Fallback: approach the target gradually from the last solution, then
    /// from all junctions at zero. The path from one start can fold back
    /// before it gets there, which no step size can cross.
    fn walk(&mut self) -> bool {
        self.trial.copy_from_slice(&self.v);
        if self.approach() {
            return true;
        }
        self.trial.fill(0.);
        self.approach()
    }

    /// Move from `trial` to the target in steps that shrink when Newton fails.
    /// The number of attempts bounds the cost.
    fn approach(&mut self) -> bool {
        const ATTEMPTS: usize = 24;
        let np = self.v.len();
        let columns = self.x.len();
        self.reached.copy_from_slice(&self.trial);
        self.evaluate();
        // The target for which this start is exact, even after a pot move.
        for r in 0..np {
            let k = &self.m.t[(r + 1) * columns - np..(r + 1) * columns];
            self.x[columns - np + r] = self.trial[r] - dot(k, &self.i);
        }
        let (mut at, mut step) = (0f64, 0.125f64);
        for _ in 0..ATTEMPTS {
            let to = (at + step).min(1.);
            for r in 0..np {
                let start = self.x[columns - np + r];
                self.p[r] = start + to * (self.target[r] - start);
            }
            if self.newton() {
                if to == 1. {
                    return true;
                }
                at = to;
                step *= 2.;
                self.reached.copy_from_slice(&self.trial);
            } else {
                step *= 0.25;
                self.trial.copy_from_slice(&self.reached);
            }
        }
        false
    }

    /// Accept `trial` as the new junction solution.
    fn currents(&mut self) {
        self.evaluate();
        self.v.copy_from_slice(&self.trial);
        let first = self.x.len() - self.v.len();
        self.x[first..].copy_from_slice(&self.i);
    }

    pub fn inputs(&self) -> usize {
        self.sources.len() - 1
    }
    pub fn outputs(&self) -> usize {
        self.held.len()
    }
    pub fn junctions(&self) -> usize {
        self.v.len()
    }
    pub fn stats(&self) -> Stats {
        self.stats
    }

    /// Move a pot, 0 to 1. Takes effect on the next sample. Non-finite values
    /// and unknown indices are ignored. Smooth it upstream to avoid zipper noise.
    pub fn set_param(&mut self, index: usize, value: f64) {
        if let Some(p) = self.params.get_mut(index)
            && value.is_finite()
            && *p != value
        {
            *p = value.clamp(0., 1.);
            self.dirty = true;
        }
    }

    /// Advance one sample. Missing or non-finite inputs count as zero.
    pub fn process(&mut self, input: &[f64], output: &mut [f64]) -> Status {
        if self.dirty {
            // Every pot keeps a finite resistance, so failure means keeping
            // the last working matrices.
            self.build(false);
            self.dirty = false;
        }
        let (np, ns, nu) = (self.v.len(), self.s.len(), self.sources.len());
        self.stats.samples += 1;
        self.x[..ns].copy_from_slice(&self.s);
        self.x[ns] = 1.;
        for k in 0..nu - 1 {
            self.x[ns + 1 + k] = input
                .get(k)
                .copied()
                .filter(|v| v.is_finite())
                .unwrap_or(0.);
        }
        self.targets();
        let mut ok = self.newton();
        if !ok {
            self.stats.continued += 1;
            ok = self.walk();
        }
        if ok {
            self.evaluate();
            ok = self.i.iter().all(|i| i.is_finite());
        }
        if ok {
            self.v.copy_from_slice(&self.trial);
            let first = ns + nu;
            self.x[first..].copy_from_slice(&self.i);
            for (h, q) in self.h.iter_mut().zip(&self.q) {
                *h = 2. * self.rate * q - *h;
            }
            for k in 0..ns {
                let v = dot(self.row(np + k), &self.x);
                let r = &self.reactive[k];
                let kick = 2. * self.conductance(r, false) * v;
                self.s[k] = if r.inductor {
                    self.s[k] - kick
                } else {
                    kick - self.s[k]
                };
            }
            for k in 0..self.held.len() {
                self.held[k] = dot(self.row(np + ns + k), &self.x);
            }
        } else {
            self.stats.held += 1;
        }
        for (o, h) in output.iter_mut().zip(&self.held) {
            *o = *h;
        }
        if ok { Status::Converged } else { Status::Held }
    }
}
