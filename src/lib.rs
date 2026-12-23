//! Real-time analog circuit engine for audio.
//!
//! A SPICE-like netlist is parsed once, then compiled into a small set of
//! matrices. Only the nonlinear junctions are iterated for each sample, and
//! processing never allocates.
mod core;
mod device;
mod engine;
mod lane;
mod linalg;
mod math;
mod netlist;
mod oversample;
mod processor;
mod sparse;

pub use engine::{BuildError, Engine, Stats, Status, Stereo};
pub use netlist::{BjtModel, CoreModel, Depletion, DiodeModel, Element, Kind, Netlist, ParseError};
pub use processor::Processor;
