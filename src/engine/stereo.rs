//! Two channels of one circuit solved side by side. Each keeps its own state in
//! an `Engine`; only the Newton iterations are shared, on pairs of values. A
//! channel stops when it has converged and the other goes on alone, so neither
//! has any influence on the other.
use super::*;
use crate::lane::{Two, flat, flat_mut};
use crate::sparse::Outcome;

#[derive(Clone)]
pub struct Stereo {
    channels: [Engine; 2],
    junctions: Junctions,
    aim: Vec<Two>,
    volts: Vec<Two>,
    trial: Vec<Two>,
    next: Vec<Two>,
    h: Vec<Two>,
    points: Vec<Response<Two>>,
    jacobian: Vec<Two>,
    packed: Vec<Two>,
    /// A pot moved since `packed` was filled.
    moved: bool,
}

/// Pair up two lists.
#[inline(always)]
fn join(out: &mut [Two], a: &[f64], b: &[f64]) {
    for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
        *o = Two::new([*a, *b]);
    }
}

#[inline(always)]
fn split(from: &[Two], a: &mut [f64], b: &mut [f64]) {
    for ((x, a), b) in from.iter().zip(a).zip(b) {
        [*a, *b] = x.lanes();
    }
}

impl Stereo {
    /// As `Engine::new`, for two channels.
    pub fn new(net: &Netlist, sample_rate: f64) -> Result<Self, BuildError> {
        let models = net.elements.iter().filter_map(|e| match e.kind {
            Kind::Diode(m) => Some(Device::Diode(m)),
            Kind::Bjt(m) => Some(Device::Bjt(m)),
            _ => None,
        });
        let channels = [
            Engine::new(net, sample_rate)?,
            Engine::new(net, sample_rate)?,
        ];
        let e = &channels[0];
        let list = |n: usize| vec![Two::default(); n];
        let mut new = Self {
            junctions: Junctions::new(models, 2),
            aim: list(e.aim.len()),
            volts: list(e.volts.len()),
            trial: list(e.trial.len()),
            next: list(e.next.len()),
            h: list(e.h.len()),
            points: vec![Response::default(); e.points.len()],
            jacobian: list(e.jacobian.len()),
            packed: list(e.jacobian.len()),
            channels,
            moved: false,
        };
        new.pack();
        Ok(new)
    }

    fn pack(&mut self) {
        self.moved = false;
        for (p, y) in self.packed.iter_mut().zip(&self.channels[0].m.packed) {
            *p = Two::all(*y);
        }
    }

    /// Bring both channels back to rest.
    pub fn reset(&mut self) -> Result<(), BuildError> {
        for e in &mut self.channels {
            e.reset()?;
        }
        self.pack();
        Ok(())
    }

    /// Move a pot in both channels.
    pub fn set_param(&mut self, index: usize, value: f64) {
        for e in &mut self.channels {
            e.set_param(index, value);
        }
        self.moved |= self.channels[0].dirty;
    }

    pub fn stats(&self) -> [Stats; 2] {
        [self.channels[0].stats, self.channels[1].stats]
    }

    /// Make the second channel continue as the first one is, without allocating.
    pub fn split(&mut self) {
        let [first, second] = &mut self.channels;
        second.follow(first);
    }

    /// Advance one channel and leave the other where it is.
    pub fn process_one(&mut self, channel: usize, input: &[f64], output: &mut [f64]) -> Status {
        self.channels[channel].process(input, output)
    }

    /// Advance one sample. Takes the inputs of each channel and fills its
    /// outputs, as `Engine::process` does.
    pub fn process(&mut self, inputs: [&[f64]; 2], outputs: [&mut [f64]; 2]) -> [Status; 2] {
        #[cfg(target_arch = "x86_64")]
        if self.channels[0].wide {
            // SAFETY: `wide` is only set when the CPU has AVX2.
            return unsafe { self.step_wide(inputs, outputs) };
        }
        self.step(inputs, outputs)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn step_wide(&mut self, inputs: [&[f64]; 2], outputs: [&mut [f64]; 2]) -> [Status; 2] {
        self.step(inputs, outputs)
    }

    #[inline(always)]
    fn step(&mut self, inputs: [&[f64]; 2], outputs: [&mut [f64]; 2]) -> [Status; 2] {
        for (e, input) in self.channels.iter_mut().zip(inputs) {
            e.begin(input);
        }
        if self.moved {
            self.pack();
        }
        let ringing = self.channels.each_ref().map(|e| e.ringing());
        let mut ok = [false; 2];
        if ringing == [false; 2] {
            for e in &mut self.channels {
                e.predict();
                e.load();
            }
            ok = self.advance();
            for (e, ok) in self.channels.iter_mut().zip(&mut ok) {
                *ok = *ok || e.halves();
            }
        } else {
            for ((e, ok), ringing) in self.channels.iter_mut().zip(&mut ok).zip(ringing) {
                *ok = e.solve(ringing);
            }
        }
        let [a, b] = &mut self.channels;
        let [x, y] = outputs;
        [a.end(ok[0], x), b.end(ok[1], y)]
    }

    /// `Engine::finish` for both channels, once both are loaded.
    #[inline(always)]
    fn advance(&mut self) -> [bool; 2] {
        let [a, b] = &mut self.channels;
        let k = a.nodes.len();
        join(&mut self.aim, &a.aim, &b.aim);
        join(&mut self.trial, &a.trial, &b.trial);
        join(&mut self.h, &a.h, &b.h);
        let (rate, count) = (a.rate, a.devices.len() - a.cores.len());
        let first = a.first_core;
        for _ in 0..ITERATIONS {
            a.stats.iterations += 1;
            b.stats.iterations += 1;
            self.junctions.eval(&flat(&self.trial)[..2 * first]);
            let (points, wound) = self.points.split_at_mut(count);
            let devices = &a.devices[..count];
            linearize(
                devices,
                &self.junctions,
                &self.trial,
                &self.h,
                rate,
                1.,
                points,
            );
            for (n, point) in wound.iter_mut().enumerate() {
                let per_volt = 0.5 * a.dt;
                let v = self.trial[first + n];
                let flux = self.h[first + n] + v * per_volt;
                let [x, y] = flux.lanes();
                let ([i, g], [j, l]) = (a.cores[n].respond(x), b.cores[n].respond(y));
                let (i, g) = (Two::new([i, j]), Two::new([g, l]));
                *point = winding(v, flux, per_volt, i, g * per_volt);
            }
            self.jacobian.copy_from_slice(&self.packed);
            self.volts[..k].copy_from_slice(&self.aim[..k]);
            let (jacobian, volts) = (&mut self.jacobian, &mut self.volts);
            assemble(&a.devices, &self.points, &self.trial, jacobian, volts);
            volts[k..].copy_from_slice(&self.aim[k..]);
            if !matches!(a.sparse.run(jacobian, volts, a.fused), Outcome::Solved)
                || !flat(volts).iter().all(|v| v.is_finite())
            {
                break;
            }
            across_ports(&a.devices, &self.volts, &mut self.next);
            let (next, trial) = (&mut self.next, &mut self.trial);
            let moved = self.junctions.limit(flat_mut(next), flat(trial));
            let done = !moved & at_rest(&a.devices, &self.points, next, trial, TOLERANCE);
            if done == 3 {
                self.hand_over();
                return [true; 2];
            }
            if done != 0 {
                let first = usize::from(done == 2);
                self.hand_one(first);
                let other = &mut self.channels[1 - first];
                for (t, x) in other.trial.iter_mut().zip(&self.next) {
                    *t = x.lanes()[1 - first];
                }
                let mut ok = [true; 2];
                ok[1 - first] = other.finish();
                return ok;
            }
            trial.copy_from_slice(next);
        }
        // Each from where they are, with row exchanges if it takes that.
        let [a, b] = &mut self.channels;
        split(&self.trial, &mut a.trial, &mut b.trial);
        [a.finish(), b.finish()]
    }

    /// Give one channel its solution.
    fn hand_one(&mut self, c: usize) {
        let e = &mut self.channels[c];
        for (to, from) in [
            (&mut e.next, &self.next),
            (&mut e.trial, &self.trial),
            (&mut e.volts, &self.volts),
        ] {
            for (to, from) in to.iter_mut().zip(from) {
                *to = from.lanes()[c];
            }
        }
        for (to, from) in e.points.iter_mut().zip(&self.points) {
            *to = Response {
                i: from.i.map(|x| x.lanes()[c]),
                g: from.g.map(|x| x.lanes()[c]),
                q: from.q.map(|x| x.lanes()[c]),
                c: from.c.map(|x| x.lanes()[c]),
            };
        }
        e.accept();
        e.record();
    }

    /// Give each channel its part of the solution.
    #[inline(always)]
    fn hand_over(&mut self) {
        let [a, b] = &mut self.channels;
        let k = a.nodes.len();
        split(&self.next, &mut a.next, &mut b.next);
        split(&self.volts, &mut a.settled, &mut b.settled);
        self.volts.fill(Two::default());
        let (next, trial) = (&self.next, &self.trial);
        extend(&a.devices, &mut self.points, next, trial, &mut self.volts);
        let first = a.x.len() - k;
        split(&self.volts[..k], &mut a.x[first..], &mut b.x[first..]);
        for ((p, a), b) in self.points.iter().zip(&mut a.points).zip(&mut b.points) {
            for ((q, a), b) in p.q.iter().zip(&mut a.q).zip(&mut b.q) {
                [*a, *b] = q.lanes();
            }
        }
        a.record();
        b.record();
    }
}
