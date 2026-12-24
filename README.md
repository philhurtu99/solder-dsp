# solder-dsp

Real-time analog circuit engine for audio plugins, in Rust with no runtime
dependencies. It reads a SPICE-like netlist, reduces it to its nonlinear
junctions and solves those by Newton for each sample, in `f64`, without
allocating.

Supported: R, L, C, pots, DC and audio sources, voltage-controlled voltage
sources, diodes, NPN and PNP transistors with the forward Early effect,
junction capacitance and transit time, and windings on magnetic cores with
saturation and hysteresis. Not modelled yet: series resistances, high
injection, op-amps with saturation, JFETs, tubes, and coupling between
windings. A 1:1 transformer works with its secondary seen from the primary, as
in `models/transformer.net`.

## Use

The crate is not on crates.io yet. Add it from GitHub, and let `Cargo.lock`
pin the commit:

```toml
[dependencies]
solder-dsp = { git = "https://github.com/philhurtu99/solder-dsp", branch = "main" }
```

`cargo update --package solder-dsp` moves to the latest commit.

```rust
let net = Netlist::parse(include_str!("../models/overdrive.net"))?;
let mut fx = Processor::new(&net, 48_000., 4)?; // 4x oversampling
fx.set_param(0, 0.8); // glides over 20 ms
fx.process(&[input], &mut [output]); // volts, blocks of any length
let samples = fx.latency(); // report to the host
```

`Processor` adds oversampling and pot smoothing to `Engine`, which runs one
sample at a time. See `src/netlist.rs` for the syntax and `src/engine.rs` for
the method.

```sh
cargo test --release -- --nocapture
cargo run --release --example load
```

## Validation

`tests/ngspice.rs` compares waveforms with ngspice 47 and requires a peak error
below 0.1% at 768 kHz. Circuits with junction charge or hard clipping run at
3 MHz, and the clipped op-amp at 12 MHz. This checks that the equations are
solved correctly. It says nothing about how closely a netlist matches real
hardware. At audio rates the error is larger, mostly on fast clipping edges:
the test prints it for 48 and 192 kHz.

Hysteresis has no counterpart there. Unit tests check that its loops close and
always lose energy.

`tools/reference.py [path/to/ngspice]` regenerates the stored waveforms. The
tests do not need ngspice.

## Limits

- Load depends on the circuit and on how hard it is driven. On one core of a
  Core Ultra 7 265KF at 48 kHz with 8x oversampling, the two-transistor
  overdrive takes about 10% and the eleven-transistor op-amp 20%, or 25% when
  clipping. `examples/load.rs` measures it. `Stereo` solves two
  channels side by side, with the same result as two engines for about 30%
  less when both carry similar signals.
- If a sample has no solution within reach, the engine holds its last output
  and counts it in `Stats::held`. The stress test, ±100 V noise with ±1000 V
  spikes, has none. A longer run found 5 in 1.8 million samples, all in the
  op-amp without oversampling.
- Sources tied straight to each other through junctions get 1 mΩ in series.
- A `.model` line with a parameter the engine does not use is rejected, so
  vendor models need trimming to the parameters listed in `src/netlist.rs`.

## Roadmap

- Measurements: small-signal frequency response, DC transfer curves, harmonic
  distortion against level and frequency, and comparison of a circuit with a
  simplified model of it.
- Windings with real turns ratios coupled on one core, and subcircuits.
- Gain-control elements for compressors: JFETs, a VCA cell and an optical cell.
- Vendor `.model` lines accepted as they are, with unused parameters reported.
- Series resistances, op-amps with saturation and tubes.

## Provenance

The engine is an original implementation of textbook nodal analysis with a
reduced nonlinear system. Circuits in `models/` are standard textbook stages
with generic round device values. ngspice is only used to check results. It is
neither included nor linked.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in this crate by you, as defined in the Apache-2.0 license, shall
be dual licensed as above, without any additional terms or conditions.
