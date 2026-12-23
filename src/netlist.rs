//! SPICE-like netlist. The first line is the title, `*` starts a comment line,
//! `;` a trailing comment and `+` continues the previous line.
//!
//! ```text
//! R C L   name a b value
//! L       name a b model           (winding on a magnetic core)
//! V I     name plus minus DC value   (or just the value)
//! V I     name plus minus EXT input  (audio input, in volts or amperes)
//! E       name out+ out- in+ in- gain
//! P       name top wiper bottom value param
//! D       name anode cathode model
//! Q       name collector base emitter model
//! .model  name D (IS= N= CJO= VJ= M= TT=)
//! .model  name NPN|PNP (IS= BF= BR= VAF= CJE= VJE= MJE= CJC= VJC= MJC= TF= TR=)
//! .model  name CORE (L= FLUX= KNEE= LSAT= IH= FH=)
//! .probe  node
//! ```
use std::collections::HashMap;
use std::fmt;

/// Depletion capacitance: zero-bias value, built-in potential and grading.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Depletion {
    pub c: f64,
    pub vj: f64,
    pub m: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiodeModel {
    pub is: f64,
    pub n: f64,
    pub depletion: Depletion,
    /// Transit time, in seconds.
    pub tt: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BjtModel {
    pub is: f64,
    pub bf: f64,
    pub br: f64,
    /// Forward Early voltage, infinite when absent.
    pub vaf: f64,
    pub be: Depletion,
    pub bc: Depletion,
    /// Forward and reverse transit times, in seconds.
    pub tf: f64,
    pub tr: f64,
    pub pnp: bool,
}

/// A winding on a magnetic core. Flux linkages are in volt-seconds, seen from
/// this winding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoreModel {
    /// Inductance well below saturation, in henries.
    pub l: f64,
    /// Flux linkage around which the core saturates, and the width of the knee.
    pub flux: f64,
    pub knee: f64,
    /// Inductance left past saturation.
    pub lsat: f64,
    /// Hysteresis: current that lags the flux, and the flux change over which
    /// it follows a reversal.
    pub ih: f64,
    pub fh: f64,
}

/// Node 0 is ground.
#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    Resistor(f64),
    Capacitor(f64),
    Inductor(f64),
    VoltageDc(f64),
    CurrentDc(f64),
    /// Index into `Netlist::inputs`.
    VoltageInput(usize),
    CurrentInput(usize),
    Vcvs(f64),
    /// Total resistance and index into `Netlist::params`.
    Pot(f64, usize),
    Diode(DiodeModel),
    Bjt(BjtModel),
    Core(CoreModel),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Element {
    pub name: String,
    pub nodes: Vec<usize>,
    pub kind: Kind,
}

#[derive(Clone, Debug, Default)]
pub struct Netlist {
    pub title: String,
    pub nodes: Vec<String>,
    pub elements: Vec<Element>,
    pub inputs: Vec<String>,
    pub params: Vec<String>,
    /// Probed nodes, in declaration order.
    pub probes: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ParseError {
    pub line: usize,
    pub message: String,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}: {}", self.line, self.message)
    }
}
impl std::error::Error for ParseError {}

/// `4.7k`, `22n`, `1meg`, `10uF`. Letters after the scale are ignored.
fn number(s: &str) -> Result<f64, String> {
    let l = s.to_ascii_lowercase();
    // Longest numeric prefix, so an exponent wins over a suffix.
    let end = (1..=l.len())
        .rev()
        .find(|&i| {
            l.is_char_boundary(i)
                && l[..i].ends_with(|c: char| c.is_ascii_digit() || c == '.')
                && l[..i].parse::<f64>().is_ok()
        })
        .ok_or_else(|| format!("'{s}' is not a number"))?;
    let unit = &l[end..];
    if !unit.chars().all(|c| c.is_ascii_alphabetic()) {
        return Err(format!("'{s}' is not a number"));
    }
    let scale = if unit.starts_with("meg") {
        1e6
    } else {
        match unit.chars().next() {
            Some('f') => 1e-15,
            Some('p') => 1e-12,
            Some('n') => 1e-9,
            Some('u') => 1e-6,
            Some('m') => 1e-3,
            Some('k') => 1e3,
            Some('g') => 1e9,
            Some('t') => 1e12,
            _ => 1.,
        }
    };
    let v = l[..end].parse::<f64>().unwrap() * scale;
    if v.is_finite() {
        Ok(v)
    } else {
        Err(format!("'{s}' is out of range"))
    }
}

fn positive(s: &str) -> Result<f64, String> {
    match number(s)? {
        v if v > 0. => Ok(v),
        _ => Err(format!("'{s}' must be greater than zero")),
    }
}

fn index(list: &mut Vec<String>, name: &str) -> usize {
    list.iter().position(|n| n == name).unwrap_or_else(|| {
        list.push(name.to_string());
        list.len() - 1
    })
}

fn model(tokens: &[&str]) -> Result<Kind, String> {
    let mut p = HashMap::new();
    for t in &tokens[1..] {
        let (k, v) = t
            .split_once('=')
            .ok_or(format!("expected KEY=value, found '{t}'"))?;
        p.insert(k.to_ascii_uppercase(), positive(v)?);
    }
    let mut take = |k: &str, default: f64| p.remove(k).unwrap_or(default);
    let kind = match tokens[0].to_ascii_uppercase().as_str() {
        "D" => Kind::Diode(DiodeModel {
            is: take("IS", 1e-14),
            n: take("N", 1.),
            depletion: Depletion {
                c: take("CJO", 0.),
                vj: take("VJ", 1.),
                m: take("M", 0.5),
            },
            tt: take("TT", 0.),
        }),
        t @ ("NPN" | "PNP") => Kind::Bjt(BjtModel {
            is: take("IS", 1e-16),
            bf: take("BF", 100.),
            br: take("BR", 1.),
            vaf: take("VAF", f64::INFINITY),
            be: Depletion {
                c: take("CJE", 0.),
                vj: take("VJE", 0.75),
                m: take("MJE", 0.33),
            },
            bc: Depletion {
                c: take("CJC", 0.),
                vj: take("VJC", 0.75),
                m: take("MJC", 0.33),
            },
            tf: take("TF", 0.),
            tr: take("TR", 0.),
            pnp: t == "PNP",
        }),
        "CORE" => {
            let mut need = |k: &str| match take(k, 0.) {
                0. => Err(format!("a core needs {k}=")),
                v => Ok(v),
            };
            let (l, flux) = (need("L")?, need("FLUX")?);
            let core = CoreModel {
                l,
                flux,
                knee: take("KNEE", 0.1 * flux),
                lsat: take("LSAT", 1e-3 * l),
                ih: take("IH", 0.),
                fh: take("FH", 0.1 * flux),
            };
            if core.lsat >= l {
                return Err("LSAT must be below L".into());
            }
            Kind::Core(core)
        }
        t => return Err(format!("unknown model type '{t}'")),
    };
    let gradings = match &kind {
        Kind::Diode(m) => [m.depletion.m, 0.],
        Kind::Bjt(m) => [m.be.m, m.bc.m],
        _ => [0.; 2],
    };
    if gradings.iter().any(|&m| m >= 1.) {
        return Err("junction grading must be below 1".into());
    }
    // Refuse silently dropping a parameter that would change the sound.
    match p.keys().min() {
        Some(k) => Err(format!("model parameter '{k}' is not supported")),
        None => Ok(kind),
    }
}

impl Netlist {
    pub fn parse(text: &str) -> Result<Self, ParseError> {
        let mut lines = text.lines().enumerate();
        let mut net = Netlist {
            title: lines.next().map_or("", |l| l.1).trim().to_string(),
            nodes: vec!["0".into()],
            ..Default::default()
        };
        let mut statements: Vec<(usize, String)> = Vec::new();
        for (i, raw) in lines {
            let l = raw.split(';').next().unwrap().trim();
            if l.is_empty() || l.starts_with('*') {
                continue;
            }
            if let Some(rest) = l.strip_prefix('+') {
                let Some(last) = statements.last_mut() else {
                    return Err(ParseError {
                        line: i + 1,
                        message: "nothing to continue".into(),
                    });
                };
                last.1.push(' ');
                last.1.push_str(rest);
            } else {
                statements.push((i + 1, l.to_string()));
            }
        }

        let mut models = HashMap::new();
        for pass in 0..2 {
            for (line, s) in &statements {
                let s = s.replace(['(', ')', ','], " ");
                let t: Vec<&str> = s.split_whitespace().collect();
                let is_model = t.first().is_some_and(|w| w.eq_ignore_ascii_case(".model"));
                let r = match (pass, is_model) {
                    (0, true) if t.len() < 3 => Err("expected .model name type".to_string()),
                    (0, true) => model(&t[2..]).map(|m| {
                        models.insert(t[1].to_ascii_uppercase(), m);
                    }),
                    (1, false) => net.statement(&t, &models),
                    _ => Ok(()),
                };
                r.map_err(|message| ParseError {
                    line: *line,
                    message,
                })?;
            }
        }
        Ok(net)
    }

    fn statement(&mut self, t: &[&str], models: &HashMap<String, Kind>) -> Result<(), String> {
        let Some(&name) = t.first() else {
            return Ok(());
        };
        if name.starts_with('.') {
            return match (name.to_ascii_lowercase().as_str(), t.len()) {
                (".end", 1) => Ok(()),
                (".probe", 2) => {
                    let node = self.nodes.iter().position(|n| n == t[1]);
                    // Probes may come before the elements using the node.
                    let node = node.unwrap_or_else(|| index(&mut self.nodes, t[1]));
                    self.probes.push(node);
                    Ok(())
                }
                _ => Err(format!("unsupported statement '{}'", t.join(" "))),
            };
        }
        if self
            .elements
            .iter()
            .any(|e| e.name.eq_ignore_ascii_case(name))
        {
            return Err(format!("duplicate element '{name}'"));
        }
        let letter = name.chars().next().unwrap().to_ascii_uppercase();
        let (pins, args) = match letter {
            'R' | 'C' | 'L' | 'D' => (2, 1..=1),
            'V' | 'I' => (2, 1..=2),
            'P' => (3, 2..=2),
            'Q' => (3, 1..=1),
            'E' => (4, 1..=1),
            _ => return Err(format!("unknown element '{name}'")),
        };
        if t.len() <= pins || !args.contains(&(t.len() - 1 - pins)) {
            return Err(format!("'{name}' has the wrong number of fields"));
        }
        let a = &t[1 + pins..];
        let kind = match letter {
            'R' => Kind::Resistor(positive(a[0])?),
            'C' => Kind::Capacitor(positive(a[0])?),
            'L' if number(a[0]).is_ok() => Kind::Inductor(positive(a[0])?),
            'E' => Kind::Vcvs(number(a[0])?),
            'P' => Kind::Pot(positive(a[0])?, index(&mut self.params, a[1])),
            'V' | 'I' if a[0].eq_ignore_ascii_case("ext") && a.len() == 2 => {
                let i = index(&mut self.inputs, a[1]);
                if letter == 'V' {
                    Kind::VoltageInput(i)
                } else {
                    Kind::CurrentInput(i)
                }
            }
            'V' | 'I' => {
                if a.len() == 2 && !a[0].eq_ignore_ascii_case("dc") {
                    return Err(format!("unknown source type '{}'", a[0]));
                }
                let v = number(a[a.len() - 1])?;
                if letter == 'V' {
                    Kind::VoltageDc(v)
                } else {
                    Kind::CurrentDc(v)
                }
            }
            _ => {
                let m = models
                    .get(&a[0].to_ascii_uppercase())
                    .ok_or_else(|| format!("unknown model '{}'", a[0]))?;
                let fits = match m {
                    Kind::Diode(_) => 'D',
                    Kind::Core(_) => 'L',
                    _ => 'Q',
                };
                if fits != letter {
                    return Err(format!("model '{}' does not fit '{name}'", a[0]));
                }
                m.clone()
            }
        };
        let nodes = t[1..=pins]
            .iter()
            .map(|n| index(&mut self.nodes, n))
            .collect();
        self.elements.push(Element {
            name: name.into(),
            nodes,
            kind,
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers() {
        for (s, v) in [
            ("4.7k", 4700.),
            ("1meg", 1e6),
            ("10uF", 1e-5),
            ("1e3", 1e3),
            ("-2m", -2e-3),
        ] {
            assert!((number(s).unwrap() / v - 1.).abs() < 1e-12, "{s}");
        }
        for s in ["", "k", "1k2", "nan", "inf"] {
            assert!(number(s).is_err(), "{s}");
        }
    }

    #[test]
    fn errors_name_the_line() {
        for (body, line, text) in [
            ("R1 a 0 1k\nR2 a 0 zero", 3, "not a number"),
            ("D1 a 0 nope", 2, "unknown model"),
            ("R1 a 0 1k\nr1 a 0 1k", 3, "duplicate"),
            ("R1 a 1k", 2, "wrong number"),
            (".model D D(IS=1n RS=4)", 2, "RS"),
            (".model D D(M=1)", 2, "grading"),
            ("+ 1k", 2, "continue"),
            (".model C CORE(L=1)", 2, "FLUX"),
            ("D1 a 0 C\n.model C CORE(L=1 FLUX=1)", 2, "fit"),
            ("L1 a 0 nope", 2, "unknown model"),
        ] {
            let e = Netlist::parse(&format!("title\n{body}")).unwrap_err();
            assert_eq!(e.line, line, "{e}");
            assert!(e.message.contains(text), "{e}");
        }
    }
}
