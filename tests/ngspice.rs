//! Compare against ngspice waveforms stored by tools/reference.py.
use solder_dsp::{Engine, Netlist, Status};

/// Peak error relative to the reference peak, running at 48 kHz × oversample.
fn error(model: &str, peak: f64, hertz: f64, oversample: usize) -> f64 {
    let root = env!("CARGO_MANIFEST_DIR");
    let text = std::fs::read_to_string(format!("{root}/models/{model}.net")).unwrap();
    let peak_name = if peak.fract() == 0. {
        format!("{peak:.1}")
    } else {
        peak.to_string()
    };
    let path = format!("{root}/tests/fixtures/{model}_{peak_name}_{hertz}.txt");
    let reference: Vec<f64> = std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|l| l.parse().unwrap())
        .collect();
    let rate = 48000. * oversample as f64;
    let mut e = Engine::new(&Netlist::parse(&text).unwrap(), rate).unwrap();
    let (mut worst, mut top) = (0f64, 0f64);
    let mut out = [0.];
    // Reference sample 0 is the operating point, which the engine starts from.
    for (k, want) in reference.iter().enumerate().skip(1) {
        for j in 1..=oversample {
            let t = ((k - 1) * oversample + j) as f64 / rate;
            let x = peak * (std::f64::consts::TAU * hertz * t).sin();
            assert_eq!(e.process(&[x], &mut out), Status::Converged);
        }
        worst = worst.max((out[0] - want).abs());
        top = top.max(want.abs());
    }
    worst / top
}

#[test]
fn matches_ngspice() {
    let mut failed = false;
    // The last field is the oversampling at which the 0.1% limit applies. The
    // clipped circuits have edges of a few µs or less and need finer steps.
    for (model, peak, hertz, fine) in [
        ("rc", 1., 1000., 16),
        ("rlc", 1., 2000., 16),
        ("diode-clipper", 5., 1000., 16),
        ("common-emitter", 0.01, 1000., 16),
        ("common-emitter", 0.5, 1000., 16),
        ("common-emitter-pnp", 0.5, 1000., 16),
        ("diff-pair", 0.01, 1000., 16),
        ("diff-pair", 1., 1000., 16),
        ("diff-pair-mirror", 0.001, 1000., 16),
        ("diff-pair-mirror", 1., 1000., 64),
        ("diode-storage", 5., 5000., 64),
        ("common-emitter-charge", 0.01, 20000., 64),
        ("common-emitter-charge", 0.5, 5000., 64),
        ("diff-pair-mirror-charge", 0.001, 20000., 64),
        ("diff-pair-mirror-charge", 1., 5000., 64),
        ("op-amp", 1., 1000., 64),
        ("op-amp", 10., 1000., 64),
        ("op-amp", 14.5, 10000., 256),
        ("transformer", 5., 200., 16),
        ("transformer", 20., 50., 16),
    ] {
        let e: Vec<f64> = [1, 4, fine].map(|o| error(model, peak, hertz, o)).into();
        println!(
            "{model:24} {peak:5} V  peak error 1x {:.2e}  4x {:.2e}  {fine}x {:.2e}",
            e[0], e[1], e[2]
        );
        failed |= e[2] > 1e-3;
    }
    assert!(!failed, "a circuit is more than 0.1% away from ngspice");
}
