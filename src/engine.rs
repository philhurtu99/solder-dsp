//! Nodal discretization reduced to the nodes that touch a junction.
//!
//! Reactive parts use trapezoidal companion models: a conductance in the
//! linear system plus one history current `s`. Junction charge `q(v)` follows
//! the same rule and is simply part of the junction current `i`.
//!
//! The trapezoidal rule never damps a mode much faster than the step: after an
//! abrupt change such nodes flip sign every sample. When that pattern shows,
//! one step is replaced by two backward Euler steps of half the length, which
//! remove it. They have the same conductances, so the matrices still hold.
//!
//! Windings on magnetic cores are ports too, placed after the junctions: their
//! current depends on the flux, which the same rule derives from the voltage.
//!
//! Everything linear is eliminated in advance. With `n` the voltages of the
//! junction nodes and `M` mapping them to junction voltages, each sample solves
//!
//! ```text
//! Y n + Mᵀ i(M n) = L · [s u]
//! ```
//!
//! by Newton, where `u` holds the sources. Junction nodes held by an ideal
//! source are not unknowns: they are `fixed`, a linear function of `[s u]`.
//! Reactive voltages and probes then follow linearly from `s`, `u` and the
//! currents injected into the nodes. The matrices are rebuilt only when a pot
//! moves.
use crate::core::Core;
use crate::device::{Device, Junctions, Law, Response};
use crate::lane::Num;
use crate::linalg::{Blocks, dot, solve};
use crate::netlist::{Kind, Netlist};
use crate::sparse::{self, Sparse};
use std::fmt;

mod stereo;
pub use stereo::Stereo;

/// Shunts every junction, as SPICE does.
const GMIN: f64 = 1e-12;
/// Conductance moved from every junction into the linear system, and taken
/// back in `evaluate`. Nodes that touch only junctions would otherwise hang on
/// GMIN, where rounding turns into volts. It only affects conditioning.
const SPLIT: f64 = 1e-4;
/// Least size of ringing worth removing, in volts, and the samples needed to
/// recognize it.
const RINGING: usize = 5;
const RINGING_SIZE: f64 = 1e-4;
/// Largest ratio between successive swings of steady ringing.
const STEADY: f64 = 1.25;
/// Newton solutions allowed along one fallback path.
const ATTEMPTS: usize = 24;
/// Largest last Newton step, in volts. Convergence is quadratic and the
/// accepted currents are the linearized ones, so the error left is about
/// step² / 2Vt. In a two-stage amplifier this stays some 125 dB below the
/// signal.
const TOLERANCE: f64 = 3e-4;
/// The same for the operating point, which would otherwise drift at first.
const REST_TOLERANCE: f64 = 1e-7;
/// Current error always accepted, in amperes. The usual SPICE default.
const NO_CURRENT: f64 = 1e-12;
const ITERATIONS: usize = 40;
/// Series resistance given to voltage sources when ideal ones would tie
/// junction nodes together.
const SOURCE_RESISTANCE: f64 = 1e-3;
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
    /// Steps replaced to remove numerical ringing.
    pub damped: u64,
    pub held: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum BuildError {
    SampleRate,
    /// The factor is not 1, 2, 4 or 8.
    Oversampling,
    /// No unique solution: a floating node or a loop of ideal sources.
    Singular,
    OperatingPoint,
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::SampleRate => "sample rate must be positive",
            Self::Oversampling => "oversampling must be 1, 2, 4 or 8",
            Self::Singular => "no unique solution: check for floating nodes or source loops",
            Self::OperatingPoint => "no DC operating point found",
        })
    }
}
impl std::error::Error for BuildError {}

/// Conductance between two unknowns; `None` is ground.
type Pair = [Option<usize>; 2];

#[derive(Clone)]
struct Reactive {
    pair: Pair,
    value: f64,
    inductor: bool,
}

#[derive(Clone)]
struct Pot {
    top: Pair,
    bottom: Pair,
    value: f64,
    param: usize,
}

#[derive(Clone, Default)]
struct Matrices {
    /// Fixed stamps, the full system and its inverse.
    base: Vec<f64>,
    a: Vec<f64>,
    inverse: Vec<f64>,
    /// Y, with rows of `width`.
    y: Vec<f64>,
    /// The entries of Y in use, as `sparse` stores them.
    packed: Vec<f64>,
    /// Rows for the nodes (L) then the fixed nodes, over `[s u]`.
    linear: Vec<f64>,
    /// Rows for reactive parts then probes, over `[s u injections]`.
    output: Vec<f64>,
    /// The last two, laid out for speed.
    linear_blocks: Blocks,
    output_blocks: Blocks,
    /// Workspace for inverting the junction block.
    block: Vec<f64>,
}

#[derive(Clone, Copy)]
struct Placed {
    /// 1 for a diode or a core, 2 for a transistor.
    ports: usize,
    law: Law,
    /// First port.
    at: usize,
    /// Indices into `volts` for the two ends of each port.
    ends: [[usize; 2]; 2],
    /// Where each conductance goes in the jacobian: rows are the ends of a
    /// port, columns the ends of the other.
    slots: [[u16; 4]; 4],
}

#[derive(Clone)]
pub struct Engine {
    unknowns: usize,
    dt: f64,
    reactive: Vec<Reactive>,
    pots: Vec<Pot>,
    ports: Vec<Pair>,
    /// Junction devices, then one entry per core.
    devices: Vec<Placed>,
    /// Ports before this one are junctions, the rest are cores.
    first_core: usize,
    cores: Vec<Core>,
    junctions: Junctions,
    /// Columns of source injections: constant first, then the audio inputs.
    sources: Vec<Vec<(usize, f64)>>,
    probes: Vec<Option<usize>>,
    /// Unknowns solved by Newton, and junction nodes held by a source.
    nodes: Vec<usize>,
    fixed: Vec<usize>,
    params: Vec<f64>,
    dirty: bool,
    m: Matrices,

    /// Reactive histories, for a trapezoidal and for a half Euler step.
    s: Vec<f64>,
    s_euler: Vec<f64>,
    /// Sources at the last sample.
    u: Vec<f64>,
    /// Junction voltages at the last five samples, latest first.
    v: Vec<f64>,
    before: [Vec<f64>; 4],
    /// Charge history of each junction, flux history of each core.
    h: Vec<f64>,
    h_euler: Vec<f64>,
    /// Samples before ringing is looked for again.
    rest: usize,
    /// 2/dt, or zero while finding the operating point.
    rate: f64,
    /// Share of the junction charge current in effect. Below 1 only inside
    /// the last fallback.
    share: f64,
    #[cfg(target_arch = "x86_64")]
    wide: bool,
    tolerance: f64,
    /// The CPU has fused multiply-add too.
    fused: bool,
    held: Vec<f64>,
    /// Reactive voltages then probes at the last solution.
    outputs: Vec<f64>,
    // Per-sample workspace.
    /// `[s u injections]`, the columns of `output`.
    x: Vec<f64>,
    /// Node equations' right side then fixed voltages: aimed at now, final,
    /// and matching the start of a walk.
    aim: Vec<f64>,
    target: Vec<f64>,
    start: Vec<f64>,
    /// Nodes, fixed nodes, ground.
    volts: Vec<f64>,
    /// `volts` at the last accepted solution.
    settled: Vec<f64>,
    trial: Vec<f64>,
    next: Vec<f64>,
    /// Last solution found along the way to the target.
    reached: Vec<f64>,
    /// Linearization of each device at `trial`.
    points: Vec<Response<f64>>,
    jacobian: Vec<f64>,
    /// Space for inverting the junction block.
    scratch: Vec<f64>,
    sparse: Sparse,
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

/// Linearize junction devices at `trial`, less the SPLIT already in Y, from
/// the terms already in `junctions`.
#[inline(always)]
fn linearize<T: Num>(
    devices: &[Placed],
    junctions: &Junctions,
    trial: &[T],
    h: &[T],
    rate: f64,
    share: f64,
    points: &mut [Response<T>],
) {
    let port = |x: &[Vec<f64>; 2], p: usize| [T::load(&x[0], p), T::load(&x[1], p)];
    let Junctions { e, depletion, .. } = junctions;
    for (d, point) in devices.iter().zip(points) {
        let at = d.at;
        let mut p = if d.ports == 1 {
            d.law.diode(port(e, at), port(depletion, at))
        } else {
            let charge = [port(depletion, at), port(depletion, at + 1)];
            let e = [port(e, at), port(e, at + 1)];
            d.law.bjt(trial[at + 1], e, charge)
        };
        for (g, c) in p.g.iter_mut().zip(p.c) {
            *g += c * rate;
        }
        for k in 0..d.ports {
            p.i[k] += trial[at + k] * (GMIN - SPLIT) + p.q[k] * rate - h[at + k] * share;
            p.g[k * 3] += T::all(GMIN - SPLIT);
        }
        *point = p;
    }
}

/// A core as a device. The charge fields hold its flux.
#[inline(always)]
fn winding<T: Num>(v: T, flux: T, per_volt: f64, i: T, g: T) -> Response<T> {
    let no = T::default();
    Response {
        i: [i - v * SPLIT, no],
        g: [g - T::all(SPLIT), no, no, no],
        q: [flux, no],
        c: [T::all(per_volt), no, no, no],
    }
}

/// Add the devices to the jacobian and to the right side.
#[inline(always)]
fn assemble<T: Num>(
    devices: &[Placed],
    points: &[Response<T>],
    trial: &[T],
    j: &mut [T],
    rhs: &mut [T],
) {
    for (d, p) in devices.iter().zip(points) {
        for r in 0..d.ports {
            let [a, b] = d.ends[r];
            let mut i = p.i[r];
            for c in 0..d.ports {
                let g = p.g[r * 2 + c];
                i -= g * trial[d.at + c];
                let [ae, bf, af, be] = d.slots[r * 2 + c].map(usize::from);
                j[ae] += g;
                j[bf] += g;
                j[af] -= g;
                j[be] -= g;
            }
            rhs[a] -= i;
            rhs[b] += i;
        }
    }
}

#[inline(always)]
fn across_ports<T: Num>(devices: &[Placed], volts: &[T], out: &mut [T]) {
    for d in devices {
        for p in 0..d.ports {
            let [a, b] = d.ends[p];
            out[d.at + p] = volts[a] - volts[b];
        }
    }
}

/// Which lanes have converged: those whose last step is small at every port, or
/// carries too little current to matter. Parts of a circuit behind junctions
/// that are off have no definite voltage.
#[inline(always)]
fn at_rest<T: Num>(
    devices: &[Placed],
    points: &[Response<T>],
    next: &[T],
    trial: &[T],
    tolerance: f64,
) -> u8 {
    let small = |a: T, b: T| (a - b).abs().within((T::all(1.) + a.abs()) * tolerance);
    let mut done = T::EVERY;
    for (&a, &b) in next.iter().zip(trial) {
        done &= small(a, b);
    }
    if done == T::EVERY {
        return done;
    }
    let mut done = T::EVERY;
    for (d, p) in devices.iter().zip(points) {
        for c in 0..d.ports {
            let (a, b) = (next[d.at + c], trial[d.at + c]);
            // Undo the part of the conductance that Y holds.
            let own = (p.g[c * 3] + T::all(SPLIT)).abs();
            let other = p.g[if d.ports == 2 { 2 - c } else { 1 }].abs();
            done &= small(a, b) | ((a - b).abs() * (own + other)).within(T::all(NO_CURRENT));
        }
        if done == 0 {
            break;
        }
    }
    done
}

/// Follow each linearization from `trial` to `next`, so that currents and
/// charges balance exactly, and collect the currents into the nodes.
#[inline(always)]
fn extend<T: Num>(
    devices: &[Placed],
    points: &mut [Response<T>],
    next: &[T],
    trial: &[T],
    nodes: &mut [T],
) {
    for (d, p) in devices.iter().zip(points) {
        for r in 0..d.ports {
            for c in 0..d.ports {
                let dv = next[d.at + c] - trial[d.at + c];
                p.i[r] += p.g[r * 2 + c] * dv;
                p.q[r] += p.c[r * 2 + c] * dv;
            }
            let [a, b] = d.ends[r];
            nodes[a] -= p.i[r];
            nodes[b] += p.i[r];
        }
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
        let (mut windings, mut cores) = (Vec::new(), Vec::new());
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
                Kind::Core(m) => {
                    windings.push(pair);
                    cores.push(Core::new(m));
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
        let first_core = ports.len();
        ports.extend(windings);
        for &p in &ports {
            stamp(&mut base, n, p, SPLIT);
        }

        let (np, ns, nu) = (ports.len(), reactive.len(), sources.len());
        let probes: Vec<_> = net.probes.iter().map(|&x| at(x)).collect();
        let mut engine = Self {
            unknowns: n,
            dt: 1. / sample_rate,
            m: Matrices {
                a: vec![0.; n * n],
                inverse: vec![0.; n * n],
                base,
                ..Default::default()
            },
            s: vec![0.; ns],
            v: vec![0.; np],
            before: std::array::from_fn(|_| vec![0.; np]),
            s_euler: vec![0.; ns],
            u: vec![0.; nu],
            h_euler: vec![0.; np],
            rest: 0,
            h: vec![0.; np],
            rate: 0.,
            share: 1.,
            #[cfg(target_arch = "x86_64")]
            wide: crate::math::wide::available(),
            tolerance: TOLERANCE,
            fused: crate::math::fused(),
            held: vec![0.; probes.len()],
            outputs: vec![0.; ns + probes.len()],
            x: vec![],
            aim: vec![],
            target: vec![],
            start: vec![],
            volts: vec![],
            settled: vec![],
            trial: vec![0.; np],
            next: vec![0.; np],
            reached: vec![0.; np],
            points: vec![Response::default(); devices.len() + cores.len()],
            jacobian: vec![],
            scratch: vec![],
            sparse: Sparse::default(),
            params: vec![0.5; net.params.len()],
            nodes: vec![],
            fixed: vec![],
            dirty: false,
            stats: Stats::default(),
            reactive,
            pots,
            ports,
            devices: vec![],
            first_core,
            cores,
            junctions: Junctions::new(devices.iter().map(|&(_, d)| d), 1),
            sources,
            probes,
        };
        if !engine.invert(false) {
            return Err(BuildError::Singular);
        }
        engine.classify();
        engine.allocate(nu);
        if !engine.build(false) {
            // Ideal sources tie some junction nodes together.
            for k in nodes..n {
                engine.m.base[k * n + k] -= SOURCE_RESISTANCE;
            }
            if !engine.invert(false) {
                return Err(BuildError::Singular);
            }
            engine.classify();
            engine.allocate(nu);
        }
        engine.order();
        let place = |x: Option<usize>| match x {
            None => engine.nodes.len() + engine.fixed.len(),
            Some(x) => match engine.nodes.iter().position(|&k| k == x) {
                Some(k) => k,
                None => engine.nodes.len() + engine.fixed.iter().position(|&k| k == x).unwrap(),
            },
        };
        engine.devices = devices
            .into_iter()
            .map(|(at, device): (usize, Device)| {
                let ends = |p: usize| engine.ports[p].map(place);
                let second = if device.ports() == 2 {
                    ends(at + 1)
                } else {
                    [0; 2]
                };
                Placed {
                    ports: device.ports(),
                    law: device.law(),
                    at,
                    ends: [ends(at), second],
                    slots: [[0; 4]; 4],
                }
            })
            .chain((first_core..np).map(|at| Placed {
                ports: 1,
                law: Law::default(),
                at,
                ends: [engine.ports[at].map(place), [0; 2]],
                slots: [[0; 4]; 4],
            }))
            .collect();
        if !engine.pack() {
            return Err(BuildError::Singular);
        }
        engine.reset()?;
        Ok(engine)
    }

    /// List which entries of the jacobian the devices and Y touch, at DC or
    /// not. Y keeps its zeros when a pot moves, since every pot conducts at any
    /// position.
    fn pack(&mut self) -> bool {
        let (k, width) = (self.nodes.len(), self.volts.len());
        let mut used = vec![false; k * width];
        // Some connections only show at one end of a pot.
        let now = self.params.clone();
        let mut settings = vec![now.clone(), vec![0.; now.len()], vec![1.; now.len()]];
        for k in 0..now.len() {
            for end in [0., 1.] {
                settings.push(now.clone());
                settings.last_mut().unwrap()[k] = end;
            }
        }
        for (n, params) in settings.into_iter().enumerate() {
            self.params = params;
            for dc in [true, false] {
                if !self.build(dc) {
                    if n == 0 {
                        return false;
                    }
                    continue;
                }
                let rows = self.m.y.chunks_exact(width);
                for (used, row) in used.chunks_exact_mut(width).zip(rows) {
                    let noise = sparse::noise(row);
                    for (u, y) in used.iter_mut().zip(row) {
                        *u |= y.abs() > noise;
                    }
                }
            }
        }
        self.params = now;
        for d in &self.devices {
            let ends = || d.ends[..d.ports].iter().flatten();
            for &r in ends().filter(|&&r| r < k) {
                for &c in ends() {
                    used[r * width + c] = true;
                }
            }
        }
        self.sparse = Sparse::new(k, width, |r, c| used[r * width + c]).expect("a small circuit");
        self.jacobian = vec![0.; self.sparse.storage()];
        self.m.packed = vec![0.; self.sparse.storage()];
        for d in &mut self.devices {
            for r in 0..d.ports {
                for c in 0..d.ports {
                    let ([a, b], [e, f]) = (d.ends[r], d.ends[c]);
                    d.slots[r * 2 + c] = [(a, e), (b, f), (a, f), (b, e)]
                        .map(|(r, c)| self.sparse.slot(r, c) as u16);
                }
            }
        }
        true
    }

    /// Split the junction nodes into unknowns and those a source holds, whose
    /// voltage neither responds to injected current nor passes it on.
    fn classify(&mut self) {
        let mut all: Vec<usize> = self.ports.iter().flatten().flatten().copied().collect();
        all.sort_unstable();
        all.dedup();
        let n = self.unknowns;
        let seen: Vec<usize> = all
            .iter()
            .copied()
            .chain(self.reactive.iter().flat_map(|r| r.pair).flatten())
            .chain(self.probes.iter().copied().flatten())
            .collect();
        let s = &self.m.inverse;
        (self.fixed, self.nodes) = all.iter().partition(|&&k| {
            all.iter().all(|&c| s[k * n + c].abs() < 1e-9)
                && seen.iter().all(|&r| s[r * n + k].abs() < 1e-9)
        });
    }

    /// Eliminate the least connected nodes first, which keeps most of the
    /// jacobian's zeros.
    fn order(&mut self) {
        let mut links: Vec<Vec<usize>> = self
            .nodes
            .iter()
            .map(|&k| {
                let shared = self.ports.iter().filter(|p| p.contains(&Some(k)));
                shared.flatten().flatten().copied().collect()
            })
            .collect();
        // Nodes also couple through the linear parts.
        let k = self.nodes.len();
        let width = self.volts.len();
        for (r, links) in links.iter_mut().enumerate() {
            links.extend(
                (0..k)
                    .filter(|c| self.m.y[r * width + c] != 0.)
                    .map(|c| self.nodes[c]),
            );
            links.sort_unstable();
            links.dedup();
        }
        let mut left = self.nodes.clone();
        let mut graph: std::collections::HashMap<usize, Vec<usize>> =
            left.iter().copied().zip(links).collect();
        let mut order = Vec::with_capacity(k);
        while !left.is_empty() {
            let degree = |x: &usize| graph[x].iter().filter(|y| left.contains(y)).count();
            let best = *left.iter().min_by_key(|x| (degree(x), **x)).unwrap();
            left.retain(|&x| x != best);
            let near: Vec<_> = graph[&best]
                .iter()
                .copied()
                .filter(|x| left.contains(x))
                .collect();
            for x in &near {
                let links = graph.get_mut(x).unwrap();
                links.extend(&near);
                links.sort_unstable();
                links.dedup();
            }
            order.push(best);
        }
        self.nodes = order;
    }

    fn allocate(&mut self, nu: usize) {
        let (k, f) = (self.nodes.len(), self.fixed.len());
        let linear = self.reactive.len() + nu;
        // Whole vectors, so that elimination has no odd ends.
        let width = (k + f + 1).next_multiple_of(4);
        self.m.y = vec![0.; width * width];
        self.m.linear = vec![0.; (k + f) * linear];
        self.m.output = vec![0.; (self.reactive.len() + self.probes.len()) * (linear + k)];
        self.m.block = vec![0.; k * k];
        self.scratch = vec![0.; k * k];
        self.x = vec![0.; linear + k];
        self.volts = vec![0.; width];
        self.settled = vec![0.; width];
        for v in [&mut self.aim, &mut self.target, &mut self.start] {
            *v = vec![0.; width];
        }
    }

    /// Return to the DC operating point for the current pot positions.
    pub fn reset(&mut self) -> Result<(), BuildError> {
        if !self.build(true) {
            return Err(BuildError::Singular);
        }
        for state in [
            &mut self.s,
            &mut self.v,
            &mut self.h,
            &mut self.x,
            &mut self.settled,
        ] {
            state.fill(0.);
        }
        self.rate = 0.;
        let ns = self.s.len();
        self.x[ns] = 1.;
        // All sources off is an exact solution, so walk up from there.
        self.targets();
        self.trial.fill(0.);
        if !self.newton() && !self.walk() {
            return Err(BuildError::OperatingPoint);
        }
        self.reached.copy_from_slice(&self.next);
        self.trial.copy_from_slice(&self.reached);
        self.tolerance = REST_TOLERANCE;
        let refined = self.newton();
        self.tolerance = TOLERANCE;
        if !refined {
            // Rounding can be coarser than that where ideal sources meet.
            self.trial.copy_from_slice(&self.reached);
            if !self.newton() {
                return Err(BuildError::OperatingPoint);
            }
        }
        self.accept();
        self.v.copy_from_slice(&self.next);
        for k in 0..ns {
            let v = dot(self.output_row(k), &self.x);
            self.s[k] = if self.reactive[k].inductor {
                -v * Self::DC_INDUCTOR
            } else {
                2. * self.reactive[k].value / self.dt * v
            };
        }
        for k in 0..self.held.len() {
            self.held[k] = dot(self.output_row(ns + k), &self.x);
        }
        if !self.build(false) {
            return Err(BuildError::Singular);
        }
        // No charge moves at rest, which leaves h = 2q/dt.
        self.rate = 2. / self.dt;
        for (d, p) in self.devices.iter().zip(&self.points) {
            for (k, h) in self.h[d.at..d.at + d.ports].iter_mut().enumerate() {
                *h = self.rate * p.q[k];
            }
        }
        let junctions = self.devices.len() - self.cores.len();
        for (k, core) in self.cores.iter_mut().enumerate() {
            let at = self.first_core + k;
            self.h[at] = core.rest(self.points[junctions + k].i[0]) - self.v[at] / self.rate;
        }
        for b in &mut self.before {
            b.copy_from_slice(&self.v);
        }
        self.s_euler.copy_from_slice(&self.s);
        self.h_euler.copy_from_slice(&self.h);
        self.u.fill(0.);
        self.u[0] = 1.;
        self.rest = RINGING;
        self.dirty = false;
        self.stats = Stats::default();
        Ok(())
    }

    /// Take over the signal state of an engine for the same circuit, whose pots
    /// were set alike.
    fn follow(&mut self, from: &Self) {
        for (to, from) in [
            (&mut self.s, &from.s),
            (&mut self.s_euler, &from.s_euler),
            (&mut self.u, &from.u),
            (&mut self.v, &from.v),
            (&mut self.h, &from.h),
            (&mut self.h_euler, &from.h_euler),
            (&mut self.held, &from.held),
            (&mut self.settled, &from.settled),
        ] {
            to.copy_from_slice(from);
        }
        for (to, from) in self.before.iter_mut().zip(&from.before) {
            to.copy_from_slice(from);
        }
        self.cores.copy_from_slice(&from.cores);
        self.rest = from.rest;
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

    /// Assemble the full linear system and invert it.
    fn invert(&mut self, dc: bool) -> bool {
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
        ok
    }

    /// Rebuild the reduced matrices. Leaves them untouched on failure.
    fn build(&mut self, dc: bool) -> bool {
        if !self.invert(dc) {
            return false;
        }
        let n = self.unknowns;
        let (k, ns, nu) = (self.nodes.len(), self.reactive.len(), self.sources.len());
        let width = self.volts.len();
        let Matrices {
            inverse,
            y,
            packed,
            linear,
            output,
            linear_blocks,
            output_blocks,
            block,
            ..
        } = &mut self.m;

        // Y is the inverse of the junction block of the inverse.
        for (r, &p) in self.nodes.iter().enumerate() {
            for (c, &q) in self.nodes.iter().enumerate() {
                block[r * k + c] = inverse[p * n + q];
            }
        }
        let scratch = &mut self.scratch[..];
        scratch.fill(0.);
        for d in 0..k {
            scratch[d * k + d] = 1.;
        }
        if !solve(block, scratch, k, k) || scratch.iter().any(|x| x.is_nan() || x.abs() > 1e9) {
            return false;
        }
        for r in 0..k {
            for (y, x) in y[r * width..].iter_mut().zip(&scratch[r * k..(r + 1) * k]) {
                // Rounding residue where nothing connects two nodes.
                *y = if x.abs() < 1e-16 { 0. } else { *x };
            }
        }

        // Not there yet while the engine is being put together.
        if !packed.is_empty() && !self.sparse.gather(y, packed) {
            return false;
        }

        let across = |c: usize, [p, q]: Pair| {
            p.map_or(0., |p| inverse[p * n + c]) - q.map_or(0., |q| inverse[q * n + c])
        };
        // Response of a voltage to each history and source.
        let respond = |row: &mut [f64], pair: Pair| {
            for (x, r) in row.iter_mut().zip(&self.reactive) {
                *x = r.pair[0].map_or(0., |c| across(c, pair))
                    - r.pair[1].map_or(0., |c| across(c, pair));
            }
            for (x, source) in row[ns..].iter_mut().zip(&self.sources) {
                *x = source.iter().map(|&(c, v)| across(c, pair) * v).sum();
            }
        };
        let w = ns + nu;
        linear.fill(0.);
        // `x` is rewritten before every solve, so it can hold a row.
        let row = &mut self.x[..w];
        for (c, &node) in self.nodes.iter().enumerate() {
            respond(row, [Some(node), None]);
            for r in 0..k {
                let f = y[r * width + c];
                for (l, x) in linear[r * w..(r + 1) * w].iter_mut().zip(&*row) {
                    *l += f * x;
                }
            }
        }
        for (r, &node) in self.fixed.iter().enumerate() {
            respond(
                &mut linear[(k + r) * w..(k + r + 1) * w],
                [Some(node), None],
            );
        }
        let pairs = self
            .reactive
            .iter()
            .map(|r| r.pair)
            .chain(self.probes.iter().map(|&p| [p, None]));
        for (row, pair) in output.chunks_exact_mut(w + k).zip(pairs) {
            respond(&mut row[..w], pair);
            for (x, &c) in row[w..].iter_mut().zip(&self.nodes) {
                *x = across(c, pair);
            }
        }
        linear_blocks.set(linear, w);
        output_blocks.set(output, w + k);
        true
    }

    #[inline(always)]
    fn output_row(&self, r: usize) -> &[f64] {
        let c = self.x.len();
        &self.m.output[r * c..(r + 1) * c]
    }

    /// Right side of the node equations for the current histories and sources.
    #[inline(always)]
    fn targets(&mut self) {
        let w = self.s.len() + self.sources.len();
        self.m
            .linear_blocks
            .apply(&self.x[..w], &mut self.target[..]);
        self.aim.copy_from_slice(&self.target);
    }

    /// Linearize every junction at `trial`, less the SPLIT already in Y.
    #[inline(always)]
    fn evaluate(&mut self) {
        let (junctions, windings) = self.trial.split_at(self.first_core);
        self.junctions.eval(junctions);
        let (rate, share) = (self.share * self.rate, self.share);
        let count = self.devices.len() - self.cores.len();
        let (points, wound) = self.points.split_at_mut(count);
        let devices = &self.devices[..count];
        linearize(
            devices,
            &self.junctions,
            &self.trial,
            &self.h,
            rate,
            share,
            points,
        );
        let histories = &self.h[self.first_core..];
        for (((core, v), h), point) in self.cores.iter().zip(windings).zip(histories).zip(wound) {
            let per_volt = 0.5 * self.dt;
            let flux = h + v * per_volt;
            let [i, g] = if self.rate == 0. {
                [v * Self::DC_INDUCTOR, Self::DC_INDUCTOR]
            } else {
                let [i, g] = core.respond(flux);
                [i, g * per_volt]
            };
            *point = winding(*v, flux, per_volt, i, g);
        }
    }

    /// Solve for `aim`, starting from the junction voltages in `trial`. Leaves
    /// the solution in `next` and `volts`, and its linearization point in
    /// `trial` and `points`.
    #[inline(always)]
    fn newton(&mut self) -> bool {
        let k = self.nodes.len();
        self.volts[k..].copy_from_slice(&self.aim[k..]);
        for _ in 0..ITERATIONS {
            self.stats.iterations += 1;
            self.evaluate();
            self.jacobian.copy_from_slice(&self.m.packed);
            // Fixed entries of `rhs` are spare room for unconditional stamps.
            let rhs = &mut self.volts;
            rhs[..k].copy_from_slice(&self.aim[..k]);
            let j = &mut self.jacobian[..];
            assemble(&self.devices, &self.points, &self.trial, j, rhs);
            rhs[k..].copy_from_slice(&self.aim[k..]);
            if !self.sparse.solve(j, rhs, self.fused) || !rhs.iter().all(|v| v.is_finite()) {
                return false;
            }
            across_ports(&self.devices, &self.volts, &mut self.next);
            let moved = self.junctions.limit(&mut self.next, &self.trial);
            let done = moved == 0
                && at_rest(
                    &self.devices,
                    &self.points,
                    &self.next,
                    &self.trial,
                    self.tolerance,
                ) == 1;
            if done {
                return true;
            }
            self.trial.copy_from_slice(&self.next);
        }
        false
    }

    /// Fallback: approach the target gradually from the last solution, then
    /// from all junctions at zero. The path from one start can fold back
    /// before it gets there, which no step size can cross. As a last resort,
    /// solve without junction charge and bring it back gradually.
    fn walk(&mut self) -> bool {
        self.volts.copy_from_slice(&self.settled);
        if self.approach() {
            return true;
        }
        self.volts.fill(0.);
        if self.approach() {
            return true;
        }
        self.share = 0.;
        self.volts.fill(0.);
        let ok = self.approach() && self.recharge();
        self.share = 1.;
        ok
    }

    /// Raise `share` from 0 to 1, starting from the solution in `next`.
    fn recharge(&mut self) -> bool {
        self.reached.copy_from_slice(&self.next);
        let (mut at, mut step) = (0f64, 0.125f64);
        for _ in 0..ATTEMPTS {
            self.share = (at + step).min(1.);
            self.trial.copy_from_slice(&self.reached);
            if self.newton() {
                if self.share == 1. {
                    return true;
                }
                at = self.share;
                step *= 2.;
                self.reached.copy_from_slice(&self.next);
            } else {
                step *= 0.25;
            }
        }
        false
    }

    /// Move from `volts` to the target in steps that shrink when Newton fails.
    /// The number of attempts bounds the cost.
    fn approach(&mut self) -> bool {
        self.origin();
        let (mut at, mut step) = (0f64, 0.125f64);
        for _ in 0..ATTEMPTS {
            let to = (at + step).min(1.);
            for ((aim, a), b) in self.aim.iter_mut().zip(&self.start).zip(&self.target) {
                *aim = a + to * (b - a);
            }
            if self.newton() {
                if to == 1. {
                    return true;
                }
                at = to;
                step *= 2.;
                self.reached.copy_from_slice(&self.next);
            } else {
                step *= 0.25;
            }
            self.trial.copy_from_slice(&self.reached);
        }
        false
    }

    /// Fill `start` with the right side for which `volts` is exact, and
    /// `trial` with the junction voltages there.
    fn origin(&mut self) {
        let k = self.nodes.len();
        let width = self.volts.len();
        for d in &self.devices {
            for p in 0..d.ports {
                let [a, b] = d.ends[p];
                self.trial[d.at + p] = self.volts[a] - self.volts[b];
            }
        }
        self.reached.copy_from_slice(&self.trial);
        self.evaluate();
        self.start.copy_from_slice(&self.volts);
        for r in 0..k {
            self.start[r] = dot(&self.m.y[r * width..(r + 1) * width], &self.volts);
        }
        for (d, p) in self.devices.iter().zip(&self.points) {
            for r in 0..d.ports {
                let [a, b] = d.ends[r];
                // Fixed entries hold voltages, not balances.
                if a < k {
                    self.start[a] += p.i[r];
                }
                if b < k {
                    self.start[b] -= p.i[r];
                }
            }
        }
    }

    /// Keep the solution in `next`, with currents and charges linearized
    /// around the last evaluation so that they balance exactly.
    #[inline(always)]
    fn accept(&mut self) {
        let k = self.nodes.len();
        let first = self.x.len() - k;
        self.settled.copy_from_slice(&self.volts);
        self.volts.fill(0.);
        let (next, trial) = (&self.next, &self.trial);
        extend(
            &self.devices,
            &mut self.points,
            next,
            trial,
            &mut self.volts,
        );
        self.x[first..].copy_from_slice(&self.volts[..k]);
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
        #[cfg(target_arch = "x86_64")]
        if self.wide {
            // SAFETY: `wide` is only set when the CPU has AVX2.
            return unsafe { self.step_wide(input, output) };
        }
        self.step(input, output)
    }

    /// The same code compiled with wider vectors.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn step_wide(&mut self, input: &[f64], output: &mut [f64]) -> Status {
        self.step(input, output)
    }

    #[inline(always)]
    fn step(&mut self, input: &[f64], output: &mut [f64]) -> Status {
        self.begin(input);
        let ringing = self.ringing();
        let ok = self.solve(ringing);
        self.end(ok, output)
    }

    /// Take the inputs of a sample.
    #[inline(always)]
    fn begin(&mut self, input: &[f64]) {
        if self.dirty {
            // Every pot keeps a finite resistance, so failure means keeping
            // the last working matrices.
            self.build(false);
            self.dirty = false;
        }
        let (ns, nu) = (self.s.len(), self.sources.len());
        self.stats.samples += 1;
        self.x[ns] = 1.;
        for k in 0..nu - 1 {
            let x = input.get(k).copied().filter(|v| v.is_finite());
            self.x[ns + 1 + k] = x.unwrap_or(0.);
        }
    }

    /// Find the solution at the new sample.
    #[inline(always)]
    fn solve(&mut self, ringing: bool) -> bool {
        if ringing {
            self.stats.damped += 1;
            return self.halves();
        }
        self.predict();
        // Shorter steps are easier when a whole one has no solution in reach.
        self.advance() || self.halves()
    }

    /// Start where the parabola through the last three samples points.
    #[inline(always)]
    fn predict(&mut self) {
        self.rest = self.rest.saturating_sub(1);
        let [b, c, ..] = &self.before;
        for (((t, v), b), c) in self.trial.iter_mut().zip(&self.v).zip(b).zip(c) {
            *t = 3. * (v - b) + c;
        }
        self.junctions.limit(&mut self.trial, &self.v);
    }

    /// Keep the sample if it was solved, and fill the outputs.
    #[inline(always)]
    fn end(&mut self, ok: bool, output: &mut [f64]) -> Status {
        let (ns, nu) = (self.s.len(), self.sources.len());
        self.u.copy_from_slice(&self.x[ns..ns + nu]);
        if ok {
            self.before.rotate_right(1);
            std::mem::swap(&mut self.before[0], &mut self.v);
            self.v.copy_from_slice(&self.next);
            for k in 0..self.held.len() {
                self.held[k] = self.outputs[ns + k];
            }
        } else {
            self.stats.held += 1;
        }
        for (o, h) in output.iter_mut().zip(&self.held) {
            *o = *h;
        }
        if ok { Status::Converged } else { Status::Held }
    }

    /// Whether some junction flips sign at every sample without fading. A real
    /// edge also alternates briefly, but not at a steady size.
    #[inline(always)]
    fn ringing(&self) -> bool {
        if self.rest > 0 {
            return false;
        }
        let steady =
            |a: f64, b: f64| a * b < 0. && a.abs() < STEADY * b.abs() && b.abs() < STEADY * a.abs();
        let [b, c, d, e] = &self.before;
        (0..self.v.len()).any(|k| {
            let x = self.v[k] - 2. * b[k] + c[k];
            let y = b[k] - 2. * c[k] + d[k];
            let z = c[k] - 2. * d[k] + e[k];
            x.abs() > RINGING_SIZE && steady(x, y) && steady(y, z)
        })
    }

    /// The whole sample as two halves, with the sources halfway in between.
    fn halves(&mut self) -> bool {
        self.rest = RINGING;
        let first = self.s.len();
        for (x, u) in self.x[first..].iter_mut().zip(&mut self.u) {
            let end = *x;
            *x = 0.5 * (end + *u);
            *u = end;
        }
        let half = self.euler();
        let sources = first..first + self.u.len();
        self.x[sources].copy_from_slice(&self.u);
        half && self.euler()
    }

    /// Half a sample by backward Euler, from the last solution.
    fn euler(&mut self) -> bool {
        self.s.copy_from_slice(&self.s_euler);
        self.h.copy_from_slice(&self.h_euler);
        for d in &self.devices {
            for p in 0..d.ports {
                let [a, b] = d.ends[p];
                self.trial[d.at + p] = self.settled[a] - self.settled[b];
            }
        }
        self.advance()
    }

    /// Solve for the histories and the sources in `x`, starting from `trial`,
    /// and update the histories. Changes nothing on failure.
    #[inline(always)]
    fn advance(&mut self) -> bool {
        self.load();
        self.finish()
    }

    /// Solve from the junction voltages in `trial` and keep the result.
    #[inline(always)]
    fn finish(&mut self) -> bool {
        if !self.newton() {
            self.stats.continued += 1;
            if !self.walk() {
                return false;
            }
        }
        self.accept();
        self.record();
        true
    }

    /// Bring the histories into the equations.
    #[inline(always)]
    fn load(&mut self) {
        let ns = self.s.len();
        self.x[..ns].copy_from_slice(&self.s);
        self.targets();
    }

    /// Update the histories from the accepted charges and `x`.
    #[inline(always)]
    fn record(&mut self) {
        let ns = self.s.len();
        let junctions = self.devices.len() - self.cores.len();
        for (n, (d, p)) in self.devices.iter().zip(&self.points).enumerate() {
            let rate = if n < junctions { self.rate } else { 1. };
            for k in 0..d.ports {
                let (now, h) = (rate * p.q[k], &mut self.h[d.at + k]);
                *h = 2. * now - *h;
                self.h_euler[d.at + k] = now;
            }
        }
        for (core, p) in self.cores.iter_mut().zip(&self.points[junctions..]) {
            core.accept(p.q[0]);
        }
        self.m.output_blocks.apply(&self.x, &mut self.outputs);
        for k in 0..ns {
            let r = &self.reactive[k];
            let now = self.conductance(r, false) * self.outputs[k];
            (self.s_euler[k], self.s[k]) = if r.inductor {
                (self.s[k] - now, self.s[k] - 2. * now)
            } else {
                (now, 2. * now - self.s[k])
            };
        }
    }
}
