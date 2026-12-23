//! Load of one mono instance on one core at 48 kHz, filters included, in
//! blocks of 64. The worst block is the 99.9th percentile, which leaves out
//! interruptions by the system.
use solder_dsp::{Netlist, Processor};
use std::{hint::black_box, time::Instant};

const RATE: f64 = 48_000.;
const BLOCK: usize = 64;

fn main() {
    println!(
        "{:32} {:>8} {:>8} {:>8} {:>8} {:>12}",
        "average / worst block, % of core", "4x", "worst", "8x", "worst", "iterations"
    );
    for (name, text, peak, moving) in [
        ("rc", include_str!("../models/rc.net"), 1., false),
        (
            "diode-clipper",
            include_str!("../models/diode-clipper.net"),
            5.,
            false,
        ),
        (
            "common-emitter-charge",
            include_str!("../models/common-emitter-charge.net"),
            0.5,
            false,
        ),
        (
            "diff-pair-mirror-charge",
            include_str!("../models/diff-pair-mirror-charge.net"),
            1.,
            false,
        ),
        (
            "op-amp, clean",
            include_str!("../models/op-amp.net"),
            10.,
            false,
        ),
        (
            "op-amp, clipping",
            include_str!("../models/op-amp.net"),
            20.,
            false,
        ),
        (
            "overdrive",
            include_str!("../models/overdrive.net"),
            0.3,
            false,
        ),
        (
            "overdrive, pot moving",
            include_str!("../models/overdrive.net"),
            0.3,
            true,
        ),
    ] {
        let net = Netlist::parse(text).unwrap();
        let x: Vec<f32> = (0..48_000)
            .map(|k| (peak * (std::f64::consts::TAU * 997. * f64::from(k) / RATE).sin()) as f32)
            .collect();
        print!("{name:32}");
        let mut iterations = 0.;
        for factor in [4, 8] {
            let mut p = Processor::new(&net, RATE, factor).unwrap();
            let mut y = [0f32; BLOCK];
            let mut times: Vec<f64> = x
                .as_chunks::<BLOCK>()
                .0
                .iter()
                .enumerate()
                .map(|(k, x)| {
                    if moving {
                        p.set_param(0, (k / 10 % 2) as f64);
                    }
                    let start = Instant::now();
                    p.process(&[x], &mut [&mut y]);
                    black_box(y);
                    start.elapsed().as_secs_f64() * RATE / BLOCK as f64 * 100.
                })
                .collect();
            times.sort_by(f64::total_cmp);
            let average = times.iter().sum::<f64>() / times.len() as f64;
            print!(" {average:7.2}% {:7.2}%", times[times.len() * 999 / 1000]);
            iterations = p.stats().iterations as f64 / p.stats().samples as f64;
        }
        println!(" {iterations:12.2}");
    }
}
