//! Cost of one mono instance on one core, driven by a loud 1 kHz sine.
use solder_dsp::{Engine, Netlist};
use std::{hint::black_box, time::Instant};

fn main() {
    println!(
        "{:24} {:>10} {:>11} {:>12} {:>12}",
        "circuit", "ns/sample", "iterations", "48k load", "8x load"
    );
    for (name, text, peak) in [
        ("rc", include_str!("../models/rc.net"), 1.),
        (
            "diode-clipper",
            include_str!("../models/diode-clipper.net"),
            5.,
        ),
        (
            "common-emitter",
            include_str!("../models/common-emitter.net"),
            0.5,
        ),
        ("diff-pair", include_str!("../models/diff-pair.net"), 1.),
        (
            "diff-pair-mirror",
            include_str!("../models/diff-pair-mirror.net"),
            1.,
        ),
        (
            "diff-pair-mirror-charge",
            include_str!("../models/diff-pair-mirror-charge.net"),
            1.,
        ),
        ("op-amp", include_str!("../models/op-amp.net"), 10.),
    ] {
        const N: usize = 400_000;
        let rate = 384_000.;
        let mut e = Engine::new(&Netlist::parse(text).unwrap(), rate).unwrap();
        let x: Vec<f64> = (0..384)
            .map(|k| peak * (std::f64::consts::TAU * k as f64 / 384.).sin())
            .collect();
        let mut out = [0.];
        let start = Instant::now();
        for k in 0..N {
            e.process(&[x[k % 384]], &mut out);
            black_box(out);
        }
        let ns = start.elapsed().as_nanos() as f64 / N as f64;
        println!(
            "{name:24} {ns:10.1} {:11.2} {:11.3}% {:11.3}%",
            e.stats().iterations as f64 / N as f64,
            ns * 48e3 / 1e7,
            ns * 384e3 / 1e7
        );
    }
}
