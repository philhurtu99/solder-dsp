use solder_dsp::{BuildError, Netlist, Processor};
use std::f64::consts::TAU;

const RATE: f64 = 48_000.;
const CLIPPER: &str = include_str!("../models/diode-clipper.net");

fn sine(hz: f64, peak: f64, n: usize) -> Vec<f32> {
    (0..n)
        .map(|k| (peak * (TAU * hz * k as f64 / RATE).sin()) as f32)
        .collect()
}

fn run(p: &mut Processor, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0.; x.len()];
    for (x, y) in x.chunks(64).zip(y.chunks_mut(64)) {
        p.process(&[x], &mut [y]);
    }
    y
}

/// Amplitude at `hz` over a whole number of periods.
fn level(y: &[f32], hz: f64) -> f64 {
    let (mut a, mut b) = (0., 0.);
    for (k, y) in y.iter().enumerate() {
        let p = TAU * hz * k as f64 / RATE;
        a += f64::from(*y) * p.sin();
        b += f64::from(*y) * p.cos();
    }
    2. * a.hypot(b) / y.len() as f64
}

#[test]
fn linear_circuit_only_adds_the_reported_latency() {
    let net = Netlist::parse("half\nVin a 0 EXT x\nR1 a out 1k\nR2 out 0 1k\n.probe out").unwrap();
    let x = sine(997., 1., 4000);
    for factor in [1, 2, 4, 8] {
        let mut p = Processor::new(&net, RATE, factor).unwrap();
        let (y, d) = (run(&mut p, &x), p.latency());
        for k in 1000..4000 {
            assert!((y[k] - 0.5 * x[k - d]).abs() < 1e-5, "{factor}x at {k}");
        }
    }
    assert_eq!(
        Processor::new(&net, RATE, 3).err(),
        Some(BuildError::Oversampling)
    );
}

/// Clip a 7 kHz tone hard. Below 24 kHz only its first three harmonics are
/// real, so whatever else is there has folded back.
#[test]
fn oversampling_removes_aliases() {
    let net = Netlist::parse(CLIPPER).unwrap();
    let x = sine(7000., 5., 48_000 + 4800);
    let alias: Vec<f64> = [1, 2, 4, 8]
        .map(|factor| {
            let y = run(&mut Processor::new(&net, RATE, factor).unwrap(), &x);
            let y = &y[4800..];
            let mean = y.iter().map(|y| f64::from(*y)).sum::<f64>() / y.len() as f64;
            let power = |y: &[f32]| y.iter().map(|y| f64::from(*y).powi(2)).sum::<f64>();
            let real: f64 = [7000., 14_000., 21_000.]
                .map(|hz| level(y, hz).powi(2) / 2.)
                .iter()
                .sum();
            let rest = power(y) / y.len() as f64 - mean * mean - real;
            10. * (rest.max(1e-30) / real).log10()
        })
        .into();
    println!("folded energy at 1x 2x 4x 8x: {alias:.1?} dB");
    assert!(alias.windows(2).all(|w| w[1] < w[0] - 6.), "{alias:?}");
    assert!(alias[3] < -70., "{alias:?}");
}

/// Swing a volume pot under a steady tone. Everything far from the tone is
/// noise made by the movement.
#[test]
fn pots_move_without_clicks() {
    let net = Netlist::parse(
        "volume\nVin a 0 EXT x\nP1 a w 0 10k volume\nR1 w out 1k\nC1 out 0 1n\n.probe out",
    )
    .unwrap();
    let x = sine(100., 1., 9600);
    // Third differences pass clicks and hold back the tone and the ramp.
    let rough = |y: &[f32]| {
        y.windows(4)
            .map(|w| f64::from(w[3] - 3. * w[2] + 3. * w[1] - w[0]).abs())
            .fold(0., f64::max)
    };
    let mut p = Processor::new(&net, RATE, 2).unwrap();
    p.set_param(0, 0.9);
    p.reset().unwrap();
    let mut y = run(&mut p, &x[..4920]);
    p.set_param(0, 0.1);
    y.extend(run(&mut p, &x[4920..]));
    let (moved, jump) = (rough(&y[1000..]), {
        let mut y: Vec<f32> = x.iter().map(|x| x * 0.9).collect();
        y[4920..].iter_mut().for_each(|y| *y /= 9.);
        rough(&y)
    });
    println!("roughness {moved:.1e}, an unsmoothed jump gives {jump:.1e}");
    assert!(moved < jump / 100.);
    assert!((level(&y[7200..], 100.) - 0.1).abs() < 0.002);
}

#[test]
fn survives_bad_buffers() {
    let net = Netlist::parse(CLIPPER).unwrap();
    let mut p = Processor::new(&net, RATE, 4).unwrap();
    let mut y = [0f32; 64];
    p.process(&[&[f32::NAN; 64]], &mut [&mut y]);
    p.process(&[&[f32::INFINITY; 64]], &mut [&mut y]);
    p.process(&[], &mut [&mut y]);
    p.process(&[&[1.; 3]], &mut [&mut y]);
    p.process(&[&[1.; 64]], &mut []);
    assert!(y.iter().all(|y| y.is_finite()));
}
