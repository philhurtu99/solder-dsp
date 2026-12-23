// residual against a strict run saved in a file
use solder_dsp::*;
use std::io::*;
fn main() {
    let path = std::env::args().nth(1).unwrap();
    let save = std::env::args().nth(2).is_some();
    let n = Netlist::parse(include_str!(
        "../../oxide-sum/crates/summing/src/discrete.net"
    ))
    .unwrap();
    let mut all: Vec<f64> = vec![];
    for (pk, f) in [
        (0.01, 0.0655),
        (0.5, 0.0655),
        (0.5, 1.309),
        (1., 0.0655),
        (2., 0.0655),
    ] {
        let mut e = Engine::new(&n, 96000.).unwrap();
        e.set_param(0, 1. - 1e4 / 7. / 1e6);
        e.reset().unwrap();
        let mut o = [0.];
        for k in 0..30000 {
            e.process(&[pk * 13.79 * (k as f64 * f).sin()], &mut o);
            all.push(o[0] / 13.79);
        }
    }
    if save {
        let mut f = std::fs::File::create(path).unwrap();
        for x in all {
            f.write_all(&x.to_le_bytes()).unwrap();
        }
    } else {
        let mut b = vec![];
        std::fs::File::open(path)
            .unwrap()
            .read_to_end(&mut b)
            .unwrap();
        let r: Vec<f64> = b
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect();
        for (a, b) in all.chunks(30000).zip(r.chunks(30000)) {
            let d: f64 = a
                .iter()
                .zip(b)
                .skip(1000)
                .map(|(x, y)| (x - y).powi(2))
                .sum();
            let p: f64 = b.iter().skip(1000).map(|x| x * x).sum();
            print!("{:.0} dB  ", 10. * (d / p).log10());
        }
        println!();
    }
}
