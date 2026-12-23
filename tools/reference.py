#!/usr/bin/env python3
"""Regenerate tests/fixtures from ngspice. Usage: tools/reference.py [ngspice]

The same netlist file feeds both simulators. Only the EXT source is replaced
by the sine that tests/ngspice.rs generates, and .probe lines are dropped.
"""
import concurrent.futures
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
CASES = [  # model, peak volts, hertz
    ("rc", 1.0, 1000),
    ("rlc", 1.0, 2000),
    ("diode-clipper", 5.0, 1000),
    ("common-emitter", 0.01, 1000),
    ("common-emitter", 0.5, 1000),
    ("common-emitter-pnp", 0.5, 1000),
    ("diff-pair", 0.01, 1000),
    ("diff-pair", 1.0, 1000),
    ("diff-pair-mirror", 0.001, 1000),
    ("diff-pair-mirror", 1.0, 1000),
    ("diode-storage", 5.0, 5000),
    ("common-emitter-charge", 0.01, 20000),
    ("common-emitter-charge", 0.5, 5000),
    ("diff-pair-mirror-charge", 0.001, 20000),
    ("diff-pair-mirror-charge", 1.0, 5000),
    ("op-amp", 1.0, 1000),
    ("op-amp", 10.0, 1000),
    ("op-amp", 14.5, 10000),
]
RATE, SAMPLES = 48000, 480

ngspice = sys.argv[1] if len(sys.argv) > 1 else "ngspice"

def reference(case):
    model, peak, hertz = case
    lines = []
    for line in (ROOT / "models" / f"{model}.net").read_text().splitlines():
        words = line.split()
        if words and words[0] == ".probe":
            continue
        if "EXT" in words:
            line = f"{' '.join(words[:3])} DC 0 SIN(0 {peak} {hertz})"
        lines.append(line)
    with tempfile.TemporaryDirectory() as d:
        end = (SAMPLES + 1) / RATE
        lines += [
            ".options reltol=1e-6 abstol=1e-14 vntol=1e-9 method=trap",
            ".control",
            f"tran {1 / RATE:.15g} {end:.15g} 0 {1 / RATE / (64 if hertz <= 2000 else 256):.15g}",
            "linearize v(out)",
            "set wr_singlescale",
            "set numdgt=12",
            f"wrdata {d}/out.txt v(out)",
            "quit",
            ".endc",
            ".end",
        ]
        deck = pathlib.Path(d, "deck.cir")
        deck.write_text("\n".join(lines) + "\n")
        run = subprocess.run([ngspice, "-b", str(deck)], capture_output=True, text=True, cwd=d)
        try:
            rows = [r.split() for r in pathlib.Path(d, "out.txt").read_text().splitlines()]
        except FileNotFoundError:
            raise RuntimeError(f"{model}: ngspice failed\n{run.stdout}{run.stderr}") from None
    values = [float(r[1]) for r in rows[:SAMPLES]]
    for k, r in enumerate(rows[:SAMPLES]):
        assert abs(float(r[0]) * RATE - k) < 1e-3, (model, k, r)
    assert len(values) == SAMPLES, (model, len(values))
    out = ROOT / "tests" / "fixtures" / f"{model}_{peak}_{hertz}.txt"
    out.write_text("".join(f"{v:.12e}\n" for v in values))
    return f"{out.name} peak {max(map(abs, values)):.4f} V"


with concurrent.futures.ThreadPoolExecutor(6) as pool:
    for line in pool.map(reference, CASES):
        print(line)
