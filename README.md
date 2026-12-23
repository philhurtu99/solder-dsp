# solder-dsp

Real-time analog circuit engine for audio plugins, in Rust with no runtime
dependencies. It reads a SPICE-like netlist, reduces it to its nonlinear
junctions and solves those by Newton for each sample, in `f64`, without
allocating.

Supported: R, L, C, pots, DC and audio sources, voltage-controlled voltage
sources, diodes, NPN and PNP transistors with the forward Early effect,
junction capacitance and transit time.
See `src/netlist.rs` for the syntax and `src/engine.rs` for the method.

Not modelled yet: series resistances, high
injection, op-amp saturation, JFETs, tubes, transformers. No oversampling is
built in, so run the engine at the rate you need.

```sh
cargo test --release -- --nocapture
cargo run --release --example load
```

## Validation

`tests/ngspice.rs` compares waveforms with ngspice 47 and requires a peak error
below 0.1% at 768 kHz, or 3 MHz for the clipped
mirror-loaded pair and the circuits with junction charge. This checks that the equations are solved correctly. It
says nothing about how closely a netlist matches real hardware.

`tools/reference.py [path/to/ngspice]` regenerates the stored waveforms. The
tests do not need ngspice.

## Provenance

- ngspice is a development tool only. None of its code or binaries is included,
  linked or distributed. Its license is Modified BSD, with some files under
  other licenses.
- Device parameters in `models/` are generic round values, not taken from a
  manufacturer's library. Check the terms before adding vendor SPICE models.
