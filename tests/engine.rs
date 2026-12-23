use solder_dsp::{BuildError, Engine, Netlist, Processor, Status, Stereo};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct Counting;
thread_local!(static COUNT: Cell<usize> = const { Cell::new(0) });
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        COUNT.with(|c| c.set(c.get() + 1));
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        COUNT.with(|c| c.set(c.get() + 1));
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn engine(text: &str, rate: f64) -> Engine {
    Engine::new(&Netlist::parse(text).unwrap(), rate).unwrap()
}

const DRIVE: &str = "drive
Vin in 0 EXT audio
P1 in w 0 100k drive
R1 w out 1k
C1 out 0 10n
D1 out 0 D
D2 0 out D
.model D D(IS=2.5n N=1.75)
.probe out
.probe w";

#[test]
fn processing_and_pot_moves_never_allocate() {
    let mut e = engine(DRIVE, 48000.);
    let mut out = [0.; 2];
    let before = COUNT.with(Cell::get);
    for k in 0..2000 {
        e.set_param(0, k as f64 / 2000.);
        e.process(&[(k as f64 * 0.1).sin() * 5.], &mut out);
    }
    assert_eq!(COUNT.with(Cell::get), before);
    assert_eq!(e.stats().held, 0);
}

#[test]
fn blocks_and_gliding_pots_never_allocate() {
    let net = Netlist::parse(include_str!("../models/overdrive.net")).unwrap();
    let mut p = Processor::new(&net, 48000., 8).unwrap();
    let x: Vec<f32> = (0..64).map(|k| (k as f32 * 0.1).sin()).collect();
    let mut y = [0f32; 64];
    let before = COUNT.with(Cell::get);
    for k in 0..100 {
        p.set_param(k % 2, (k % 7) as f64 / 6.);
        p.process(&[&x], &mut [&mut y]);
    }
    assert_eq!(COUNT.with(Cell::get), before);
    assert_eq!(p.stats().held, 0);
}

#[test]
fn pot_divides() {
    let mut e = engine("pot\nV1 a 0 10\nP1 a w 0 10k p\n.probe w", 48000.);
    let mut out = [0.];
    for (x, want) in [(0.5, 5.), (0.25, 2.5), (1., 9.999)] {
        e.set_param(0, x);
        e.process(&[], &mut out);
        assert!((out[0] - want).abs() < 1e-9, "{x}: {}", out[0]);
    }
}

#[test]
fn bias_point_is_stationary() {
    let text =
        include_str!("../models/common-emitter-charge.net").replace(".probe out", ".probe c");
    let mut e = engine(&text, 48000.);
    let mut out = [0.];
    e.process(&[0.], &mut out);
    let first = out[0];
    assert!((1. ..8.).contains(&first), "{first}");
    for _ in 0..48000 {
        e.process(&[0.], &mut out);
    }
    assert!(
        (out[0] - first).abs() < 1e-6,
        "{first} drifted to {}",
        out[0]
    );
}

fn abuse(name: &str, text: &str, rate: f64, mut seed: u32) {
    let mut e = engine(text, rate);
    let mut out = [0.];
    for k in 0..25_000 {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        let noise = f64::from(seed) / f64::from(u32::MAX) * 2. - 1.;
        let x = match k % 1000 {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => 1000.,
            3 => -1000.,
            _ => noise * 100.,
        };
        e.process(&[x], &mut out);
        assert!(out[0].is_finite());
    }
    let s = e.stats();
    println!("{name:14} {rate:6} Hz seed {seed:10}: {s:?}");
    assert_eq!(s.held, 0, "{name} at {rate}");
    // And it returns to work afterwards.
    for _ in 0..5000 {
        assert_eq!(e.process(&[0.], &mut out), Status::Converged);
    }
}

/// A core with hysteresis, alone and behind an amplifier with an offset.
const LAGGING: &str = "core
Vin in 0 EXT audio
R1 in out 20
L1 out 0 IRON
.model IRON CORE(L=2 FLUX=50m KNEE=6m LSAT=10m IH=1m FH=10m)
.probe out";
const DRIVEN: &str = "stage
Vcc vcc 0 12
Vin in 0 EXT audio
C1 in b 1u
R1 vcc b 47k
R2 b 0 10k
Q1 c b e QN
R3 e 0 470
C2 c 0 100p
L1 vcc c IRON
R4 vcc c 5k
.model QN NPN(IS=10f BF=200 VAF=80 CJE=10p CJC=4p TF=400p)
.model IRON CORE(L=10 FLUX=0.2 IH=0.1m)
.probe c";

#[test]
fn a_core_rests_with_the_bias_through_it() {
    let mut e = engine(DRIVEN, 48000.);
    let mut out = [0.];
    for _ in 0..48000 {
        e.process(&[0.], &mut out);
        assert!((out[0] - 12.).abs() < 1e-3, "{}", out[0]);
    }
    let mut e = engine(LAGGING, 48000.);
    let before = COUNT.with(Cell::get);
    for k in 0..4800 {
        e.process(&[20. * (k as f64 * 0.01).sin()], &mut out);
    }
    e.reset().unwrap();
    e.process(&[0.], &mut out);
    assert_eq!(COUNT.with(Cell::get), before);
    assert_eq!(out[0], 0.);
}

#[test]
fn survives_abuse() {
    std::thread::scope(|scope| {
        for (name, text) in [
            ("diode", include_str!("../models/diode-clipper.net")),
            ("npn", include_str!("../models/common-emitter.net")),
            ("pnp", include_str!("../models/common-emitter-pnp.net")),
            ("pair", include_str!("../models/diff-pair.net")),
            ("mirror", include_str!("../models/diff-pair-mirror.net")),
            ("op-amp", include_str!("../models/op-amp.net")),
            ("overdrive", include_str!("../models/overdrive.net")),
            ("storage", include_str!("../models/diode-storage.net")),
            ("transformer", include_str!("../models/transformer.net")),
            ("lagging core", LAGGING),
            ("driven core", DRIVEN),
            (
                "npn charge",
                include_str!("../models/common-emitter-charge.net"),
            ),
            (
                "mirror charge",
                include_str!("../models/diff-pair-mirror-charge.net"),
            ),
        ] {
            scope.spawn(move || {
                for rate in [48_000., 384_000.] {
                    for seed in [1, 7, 12345, 987654321] {
                        abuse(name, text, rate, seed);
                    }
                }
            });
        }
    });
}

#[test]
fn rejects_circuits_without_a_solution() {
    let build = |t: &str| Engine::new(&Netlist::parse(t).unwrap(), 48000.).err();
    assert_eq!(
        build("loop\nV1 a 0 1\nV2 a 0 2"),
        Some(BuildError::Singular)
    );
    assert_eq!(
        build("float\nR1 a b 1k\n.probe a"),
        Some(BuildError::Singular)
    );
    let ok = Netlist::parse("ok\nR1 a 0 1k").unwrap();
    assert_eq!(Engine::new(&ok, 0.).err(), Some(BuildError::SampleRate));
}

/// An ideal source may sit directly on a junction, drive it through a
/// controlled source, or float between two junctions.
#[test]
fn ideal_sources_on_junctions() {
    let run = |text: &str, x: f64| {
        let mut e = engine(text, 48000.);
        let mut out = [0.];
        for _ in 0..8 {
            assert_eq!(e.process(&[x], &mut out), Status::Converged);
        }
        out[0]
    };
    let model = ".model D D(IS=1n N=1.8)\n.probe out";
    let direct = run(
        &format!("t\nVin a 0 EXT x\nD1 a out D\nR1 out 0 1k\n{model}"),
        5.,
    );
    // The same circuit with the source isolated from the junction by 1 µΩ.
    let isolated = run(
        &format!("t\nVin s 0 EXT x\nRs s a 1u\nD1 a out D\nR1 out 0 1k\n{model}"),
        5.,
    );
    assert!((direct - isolated).abs() < 1e-6, "{direct} {isolated}");
    let driven = run(
        &format!("t\nVin s 0 EXT x\nRs s 0 1k\nE1 a 0 s 0 2\nD1 a out D\nR1 out 0 1k\n{model}"),
        2.5,
    );
    assert!((direct - driven).abs() < 1e-4, "{direct} {driven}");
    let floating = run(
        &format!(
            "t\nVin s 0 EXT x\nRs s a 1k\nD1 a b D\nV1 b c 1\nD2 c out D\nR1 out 0 1k\n{model}"
        ),
        5.,
    );
    let current = floating / 1000.;
    let drop = 1.8 * 0.025865 * (current / 1e-9f64).ln_1p();
    let want = 5. - 1. - 2. * drop - 1000. * current;
    assert!((floating - want).abs() < 1e-3, "{floating} {want}");
}

/// After clipping, stiff internal nodes must settle instead of flipping sign
/// at every sample.
#[test]
fn clipping_leaves_no_ringing() {
    let text = include_str!("../models/op-amp.net").replace(".probe out", ".probe b");
    let mut e = engine(&text, 384_000.);
    let mut out = [0.];
    let mut past = [0.; 3];
    let mut worst = 0f64;
    for k in 0..38_400 {
        let phase = k as f64 * 1000. / 384_000.;
        e.process(&[20. * (std::f64::consts::TAU * phase).sin()], &mut out);
        // On the plateaus, well after the edges.
        if (0.2..0.3).contains(&phase.fract()) && k > 384 {
            worst = worst.max((out[0] - 3. * past[0] + 3. * past[1] - past[2]).abs());
        }
        past = [out[0], past[0], past[1]];
    }
    assert!(e.stats().damped > 0);
    assert!(worst < 1e-5, "{worst:e}");
}

/// Solving two channels side by side must be the same as solving each alone,
/// whatever the other one does.
#[test]
fn stereo_channels_are_independent() {
    for (name, text) in [
        ("op-amp", include_str!("../models/op-amp.net")),
        ("drive", DRIVE),
        ("driven", DRIVEN),
        ("lagging", LAGGING),
    ] {
        let net = Netlist::parse(text).unwrap();
        let rate = 192_000.;
        let mut stereo = Stereo::new(&net, rate).unwrap();
        let mut alone = [0, 1].map(|_| Engine::new(&net, rate).unwrap());
        let (mut seed, mut worst) = (7u32, 0f64);
        for k in 0..60_000 {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let noise = f64::from(seed) / f64::from(u32::MAX) - 0.5;
            let t = std::f64::consts::TAU * k as f64 / rate;
            // The right channel is silent, then quiet, then violent.
            let right = [0., 1e-3 * noise, 40. * noise][k / 20_000];
            let x = [(t * 700.).sin() * 4., right];
            if name == "drive" && k % 5000 == 0 {
                let p = (k / 5000) as f64 / 12.;
                stereo.set_param(0, p);
                alone.iter_mut().for_each(|e| e.set_param(0, p));
            }
            let (mut a, mut b) = ([[0.; 2]; 2], [[0.; 2]; 2]);
            for c in 0..2 {
                alone[c].process(&x[c..=c], &mut a[c]);
            }
            let [l, r] = &mut b;
            let before = COUNT.with(Cell::get);
            if k % 7000 < 50 {
                stereo.process_one(0, &x[..1], l);
                stereo.process_one(1, &x[1..], r);
            } else {
                stereo.process([&x[..1], &x[1..]], [l, r]);
            }
            assert_eq!(COUNT.with(Cell::get), before);
            for c in 0..2 {
                worst = worst.max((a[c][0] - b[c][0]).abs());
            }
        }
        println!("{name}: largest difference {worst:.1e} V");
        assert!(worst < 2e-3, "{name}: {worst}");
        for (s, e) in stereo.stats().iter().zip(&alone) {
            assert!(s.held <= e.stats().held, "{name}");
        }
    }
}

/// A mono signal needs only one channel until the two differ.
#[test]
fn a_second_channel_can_take_over_from_the_first() {
    let net = Netlist::parse(LAGGING).unwrap();
    let mut late = Stereo::new(&net, 96_000.).unwrap();
    let mut both = late.clone();
    for k in 0..4000 {
        let x = [(k as f64 * 0.05).sin() * 3.];
        let y = [if k < 2000 { x[0] } else { -0.5 * x[0] }];
        let (mut a, mut b) = ([[0.; 2]; 2], [[0.; 2]; 2]);
        let [l, r] = &mut a;
        both.process([&x, &y], [l, r]);
        if k == 2000 {
            late.split();
        }
        let [l, r] = &mut b;
        if k < 2000 {
            late.process_one(0, &x, l);
            *r = *l;
        } else {
            late.process([&x, &y], [l, r]);
        }
        assert_eq!(a, b, "{k}");
    }
}

/// Every position of every pot must take effect, whatever the entries of the
/// system that vanish at the position the engine was built at.
#[test]
fn pots_reach_their_whole_range_from_any_start() {
    let text = "far
Vin in 0 EXT x
R1 in a 1k
D1 a 0 D
P1 a b b 1G one
P2 b c c 1G two
D2 c 0 D
R2 c out 1k
C1 out 0 1n
.model D D(IS=1n N=1.8)
.probe out";
    let net = Netlist::parse(text).unwrap();
    let settle = |e: &mut Engine| {
        let mut out = [0.];
        for _ in 0..20_000 {
            e.process(&[0.4], &mut out);
        }
        out[0]
    };
    for (one, two) in [(0., 0.), (1., 0.), (0., 1.), (1., 1.), (0.9999, 0.9999)] {
        let mut moved = Engine::new(&net, 48_000.).unwrap();
        moved.set_param(0, one);
        moved.set_param(1, two);
        let mut ready = Engine::new(&net, 48_000.).unwrap();
        ready.set_param(0, one);
        ready.set_param(1, two);
        ready.reset().unwrap();
        let (a, b) = (settle(&mut moved), settle(&mut ready));
        assert!((a - b).abs() < 1e-6, "{one} {two}: {a} {b}");
        if (one, two) == (1., 1.) {
            assert!(a > 0.2, "{a}");
        }
    }
}
