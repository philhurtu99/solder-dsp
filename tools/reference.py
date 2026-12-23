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
    ("transformer", 5.0, 200),
    ("transformer", 20.0, 50),
]
RATE, SAMPLES = 48000, 480

def core(lines):
    """Spell out magnetic cores, which ngspice lacks, as a current that depends
    on the flux in a 1 F capacitor. Hysteresis is not translated."""
    models, out = {}, []
    for line in lines:
        w = line.replace("(", " ").replace(")", " ").split()
        if len(w) > 2 and w[0] == ".model" and w[2] == "CORE":
            models[w[1]] = dict(p.split("=") for p in w[3:])
            assert "IH" not in models[w[1]]
        else:
            out.append(line)
    for k, line in enumerate(out):
        w = line.split()
        if w and w[0][0] == "L" and w[-1] in models:
            m = models[w[-1]]
            f, (name, a, b) = f"flux{k}", w[:3]
            ramp = lambda x: f"ln(1+exp(({x}-{m['FLUX']})/{m['KNEE']}))"
            out[k] = (
                f"B{name}f 0 {f} I=V({a},{b})\nC{name}f {f} 0 1\nR{name}f {f} 0 1e12\n"
                f"B{name} {a} {b} I=V({f})/{m['L']}+(1/{m['LSAT']}-1/{m['L']})*{m['KNEE']}"
                f"*({ramp(f'V({f})')}-{ramp(f'-V({f})')})"
            )
    return out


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
    lines = core(lines)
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
