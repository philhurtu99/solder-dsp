//! What a plugin needs around the engine: blocks of `f32`, oversampling and
//! smooth pots.
use crate::engine::{BuildError, Engine, Stats};
use crate::netlist::Netlist;
use crate::oversample::{MAX_FACTOR, Resampler, latency};

/// Time a pot takes to reach a new position, in seconds.
const RAMP: f64 = 0.02;
/// Samples between pot updates, each of which rebuilds the matrices.
const CONTROL: usize = 8;

#[derive(Clone, Copy)]
struct Smooth {
    now: f64,
    target: f64,
    step: f64,
}

pub struct Processor {
    engine: Engine,
    factor: usize,
    inputs: Vec<Resampler>,
    outputs: Vec<Resampler>,
    params: Vec<Smooth>,
    /// Pot updates in a full ramp.
    ramp: f64,
    clock: usize,
    frames_in: Vec<[f64; MAX_FACTOR]>,
    frames_out: Vec<[f64; MAX_FACTOR]>,
    x: Vec<f64>,
    y: Vec<f64>,
}

impl Processor {
    /// `factor` is 1, 2, 4 or 8. Pots start at half travel.
    pub fn new(net: &Netlist, sample_rate: f64, factor: usize) -> Result<Self, BuildError> {
        if !matches!(factor, 1 | 2 | 4 | 8) {
            return Err(BuildError::Oversampling);
        }
        let engine = Engine::new(net, sample_rate * factor as f64)?;
        let (i, o) = (engine.inputs(), engine.outputs());
        Ok(Self {
            factor,
            inputs: (0..i).map(|_| Resampler::new(factor)).collect(),
            outputs: (0..o).map(|_| Resampler::new(factor)).collect(),
            params: vec![
                Smooth {
                    now: 0.5,
                    target: 0.5,
                    step: 0.
                };
                net.params.len()
            ],
            ramp: (RAMP * sample_rate / CONTROL as f64).max(1.),
            clock: 0,
            frames_in: vec![[0.; MAX_FACTOR]; i],
            frames_out: vec![[0.; MAX_FACTOR]; o],
            x: vec![0.; i],
            y: vec![0.; o],
            engine,
        })
    }

    /// Delay added by oversampling, in samples, to report to the host.
    pub fn latency(&self) -> usize {
        latency(self.factor)
    }

    pub fn stats(&self) -> Stats {
        self.engine.stats()
    }

    /// Glide a pot to `value`, 0 to 1. Unknown indices and non-finite values
    /// are ignored.
    pub fn set_param(&mut self, index: usize, value: f64) {
        if let Some(p) = self.params.get_mut(index)
            && value.is_finite()
        {
            p.target = value.clamp(0., 1.);
            p.step = (p.target - p.now) / self.ramp;
        }
    }

    /// Clear all history and settle at rest with every pot at its target.
    /// Not for the audio thread's normal path: it solves the operating point.
    pub fn reset(&mut self) -> Result<(), BuildError> {
        for (k, p) in self.params.iter_mut().enumerate() {
            p.now = p.target;
            self.engine.set_param(k, p.now);
        }
        for r in self.inputs.iter_mut().chain(&mut self.outputs) {
            r.reset();
        }
        self.clock = 0;
        self.engine.reset()
    }

    /// Process planar channels in netlist order: inputs as `EXT` sources,
    /// outputs as `.probe` nodes, both in volts. Missing input channels are
    /// silent. Runs for the length of the shortest slice given.
    pub fn process(&mut self, inputs: &[&[f32]], outputs: &mut [&mut [f32]]) {
        let frames = inputs
            .iter()
            .map(|x| x.len())
            .chain(outputs.iter().map(|x| x.len()))
            .min()
            .unwrap_or(0);
        for n in 0..frames {
            if self.clock == 0 {
                self.glide();
            }
            self.clock = (self.clock + 1) % CONTROL;
            for (k, (frame, r)) in self.frames_in.iter_mut().zip(&mut self.inputs).enumerate() {
                // A NaN would stay in the filters.
                let x = inputs.get(k).map_or(0., |x| f64::from(x[n]));
                *frame = r.up(if x.is_finite() { x } else { 0. });
            }
            for j in 0..self.factor {
                for (x, frame) in self.x.iter_mut().zip(&self.frames_in) {
                    *x = frame[j];
                }
                self.engine.process(&self.x, &mut self.y);
                for (y, frame) in self.y.iter().zip(&mut self.frames_out) {
                    frame[j] = *y;
                }
            }
            for (k, (frame, r)) in self.frames_out.iter().zip(&mut self.outputs).enumerate() {
                let y = r.down(*frame);
                if let Some(out) = outputs.get_mut(k) {
                    out[n] = y as f32;
                }
            }
        }
    }

    fn glide(&mut self) {
        for (k, p) in self.params.iter_mut().enumerate() {
            if p.now == p.target {
                continue;
            }
            p.now += p.step;
            if (p.target - p.now) * p.step <= 0. {
                p.now = p.target;
            }
            self.engine.set_param(k, p.now);
        }
    }
}
