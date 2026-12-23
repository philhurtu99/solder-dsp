//! Elimination for a matrix whose zeros are known in advance. Only the entries
//! that can be nonzero are stored, and the operations are listed once.
use crate::lane::Num;
use crate::linalg::solve_vector;

/// Size below which an entry of a row is only rounding.
pub fn noise(row: &[f64]) -> f64 {
    1e-12 * row.iter().fold(0., |m: f64, x| m.max(x.abs()))
}

/// Largest multiplier accepted before giving up on the prepared order.
const GROWTH: f64 = 1e4;
const NONE: u16 = u16::MAX;

/// Eliminate one entry: `row -= entry / pivot * pivot_row`.
#[derive(Clone, Copy)]
struct Entry {
    at: u16,
    row: u16,
    /// Updates that belong to it.
    updates: u16,
}

pub enum Outcome {
    Solved,
    /// The pivot of this column is too small to go on in the prepared order.
    Stuck(usize),
}

#[derive(Clone, Default)]
pub struct Sparse {
    n: usize,
    width: usize,
    /// Position of each entry of the full matrix, row by row.
    slots: Vec<u16>,
    /// Entries stored, plus one that collects whatever needs no place.
    len: usize,
    /// Diagonal position and number of entries below it, by column.
    pivots: Vec<(u16, u16)>,
    entries: Vec<Entry>,
    /// Target and source of each update.
    updates: Vec<[u16; 2]>,
    /// Entries right of the diagonal, by row from the last: position, column.
    upper: Vec<[u16; 2]>,
    upper_len: Vec<u16>,
    /// Entries in the columns past `n`: position, row, column.
    known: Vec<[u16; 3]>,
    dense: Vec<f64>,
}

impl Sparse {
    /// `used` tells which entries of the `n` rows by `width` columns can be
    /// nonzero. Columns past `n` belong to known values. None if too large.
    pub fn new(n: usize, width: usize, used: impl Fn(usize, usize) -> bool) -> Option<Self> {
        if n * width >= usize::from(NONE) {
            return None;
        }
        let mut full: Vec<bool> = (0..n * width).map(|k| used(k / width, k % width)).collect();
        for c in 0..n {
            full[c * width + c] = true;
            for r in c + 1..n {
                if full[r * width + c] {
                    for x in c + 1..n {
                        full[r * width + x] |= full[c * width + x];
                    }
                }
            }
        }
        let mut len = 0;
        let slots: Vec<u16> = full
            .iter()
            .map(|&x| {
                len += usize::from(x);
                if x { len as u16 - 1 } else { NONE }
            })
            .collect();
        let slot = |r: usize, c: usize| Some(slots[r * width + c]).filter(|&s| s != NONE);
        let mut new = Self {
            n,
            width,
            len,
            dense: vec![0.; n * width],
            ..Default::default()
        };
        for c in 0..n {
            let first = new.entries.len();
            for r in c + 1..n {
                let Some(at) = slot(r, c) else { continue };
                let before = new.updates.len();
                for x in c + 1..n {
                    if let (Some(target), Some(source)) = (slot(r, x), slot(c, x)) {
                        new.updates.push([target, source]);
                    }
                }
                new.entries.push(Entry {
                    at,
                    row: r as u16,
                    updates: (new.updates.len() - before) as u16,
                });
            }
            let below = (new.entries.len() - first) as u16;
            new.pivots.push((slot(c, c).unwrap(), below));
        }
        for r in (0..n).rev() {
            let row = (r + 1..n).filter_map(|c| Some([slot(r, c)?, c as u16]));
            let before = new.upper.len();
            new.upper.extend(row);
            new.upper_len.push((new.upper.len() - before) as u16);
        }
        for r in 0..n {
            let row = (n..width).filter_map(|c| Some([slot(r, c)?, r as u16, c as u16]));
            new.known.extend(row);
        }
        new.slots = slots;
        Some(new)
    }

    /// Length of the storage, whose last entry is spare.
    pub fn storage(&self) -> usize {
        self.len + 1
    }

    /// Where entry (r, c) is stored. The spare entry for rows past `n`, and for
    /// entries that are not used.
    pub fn slot(&self, r: usize, c: usize) -> usize {
        match self.slots.get(r * self.width + c) {
            Some(&s) if s != NONE => usize::from(s),
            _ => self.len,
        }
    }

    /// Copy the entries in use from a full matrix, and clear the others there.
    /// False if one of them was more than rounding.
    pub fn gather(&self, full: &mut [f64], out: &mut [f64]) -> bool {
        let mut fits = true;
        let rows = full.chunks_exact_mut(self.width);
        for (row, slots) in rows.zip(self.slots.chunks_exact(self.width)) {
            let noise = noise(row);
            for (x, &s) in row.iter_mut().zip(slots) {
                if s == NONE {
                    fits &= x.abs() <= noise;
                    *x = 0.;
                } else {
                    out[usize::from(s)] = *x;
                }
            }
        }
        out[self.len] = 0.;
        fits
    }

    /// Solve in place for the first `n` values of `x`, given the others. `a`
    /// is overwritten.
    #[inline(always)]
    pub fn solve(&mut self, a: &mut [f64], x: &mut [f64], fused: bool) -> bool {
        match self.run(a, x, fused) {
            Outcome::Solved => true,
            Outcome::Stuck(c) => self.finish(a, &mut x[..self.n], c),
        }
    }

    /// The same without row exchanges, for one channel or two.
    #[inline(always)]
    pub fn run<T: Num>(&self, a: &mut [T], x: &mut [T], fused: bool) -> Outcome {
        #[cfg(target_arch = "x86_64")]
        if fused {
            // SAFETY: the caller checked for FMA.
            return unsafe { T::eliminate(self, a, x) };
        }
        let _ = fused;
        self.eliminate(a, x, |s, f, y| s - f * y)
    }

    /// `less(s, f, y)` is `s - f y`.
    #[inline(always)]
    pub fn eliminate<T: Num>(
        &self,
        a: &mut [T],
        x: &mut [T],
        less: impl Fn(T, T, T) -> T,
    ) -> Outcome {
        for &[at, r, c] in &self.known {
            x[usize::from(r)] -= a[usize::from(at)] * x[usize::from(c)];
        }
        let x = &mut x[..self.n];
        let (mut entries, mut updates) = (&self.entries[..], &self.updates[..]);
        for (c, &(diagonal, below)) in self.pivots.iter().enumerate() {
            let inverse = a[usize::from(diagonal)].inverse();
            let (now, rest) = entries.split_at(usize::from(below));
            entries = rest;
            // Checked before anything changes in this column, so that the full
            // elimination can take over from here.
            let mut fine = inverse.abs().within(T::all(f64::MAX));
            for e in now {
                fine &= (a[usize::from(e.at)] * inverse)
                    .abs()
                    .within(T::all(GROWTH));
            }
            if fine != T::EVERY {
                return Outcome::Stuck(c);
            }
            for e in now {
                let f = a[usize::from(e.at)] * inverse;
                let (now, rest) = updates.split_at(usize::from(e.updates));
                updates = rest;
                for &[target, source] in now {
                    a[usize::from(target)] =
                        less(a[usize::from(target)], f, a[usize::from(source)]);
                }
                x[usize::from(e.row)] = less(x[usize::from(e.row)], f, x[c]);
            }
            // Kept for the way back.
            a[usize::from(diagonal)] = inverse;
        }
        let mut upper = &self.upper[..];
        for (k, &count) in self.upper_len.iter().enumerate() {
            let r = self.n - 1 - k;
            let (now, rest) = upper.split_at(usize::from(count));
            upper = rest;
            let mut s = x[r];
            for &[at, c] in now {
                s = less(s, a[usize::from(at)], x[usize::from(c)]);
            }
            x[r] = s * a[usize::from(self.pivots[r].0)];
        }
        Outcome::Solved
    }

    /// Go on from column `from` with row exchanges, which the prepared list
    /// cannot do.
    #[cold]
    fn finish(&mut self, a: &[f64], x: &mut [f64], from: usize) -> bool {
        let (n, width) = (self.n, self.width);
        let rest = n - from;
        for r in from..n {
            for c in from..n {
                let s = self.slots[r * width + c];
                self.dense[(r - from) * rest + c - from] =
                    if s == NONE { 0. } else { a[usize::from(s)] };
            }
        }
        let (done, left) = x.split_at_mut(from);
        if !solve_vector(&mut self.dense[..rest * rest], rest, left) {
            return false;
        }
        for r in (0..from).rev() {
            let mut s = done[r];
            for c in r + 1..n {
                let at = self.slots[r * width + c];
                if at != NONE {
                    let v = if c < from { done[c] } else { left[c - from] };
                    s -= a[usize::from(at)] * v;
                }
            }
            done[r] = s * a[usize::from(self.pivots[r].0)];
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Random sparse systems, some with tiny pivots, against the full solver.
    #[test]
    fn agrees_with_the_full_elimination() {
        let mut seed = 1u64;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as f64 / u64::MAX as f64 * 2. - 1.
        };
        let mut finished = 0;
        for round in 0..400 {
            let (n, width) = (12, 16);
            let mut full = vec![0.; n * width];
            for r in 0..n {
                for c in 0..width {
                    if r == c || random() > 0.5 {
                        full[r * width + c] = random();
                    }
                }
                if round % 2 == 1 && r % 5 == 0 {
                    full[r * width + r] = 1e-14;
                    full[(r + 1) * width + r] = 1.;
                    full[r * width + r + 1] = 1.;
                }
            }
            let mut sparse = Sparse::new(n, width, |r, c| full[r * width + c] != 0.).unwrap();
            let mut a = vec![0.; sparse.storage()];
            assert!(sparse.gather(&mut full, &mut a));
            let mut x: Vec<f64> = (0..width).map(|_| random()).collect();
            let right = x.clone();
            sparse.dense.fill(f64::NAN);
            if !sparse.solve(&mut a, &mut x, round % 4 < 2 && crate::math::fused()) {
                continue;
            }
            finished += usize::from(!sparse.dense[0].is_nan());
            let size = x[..n].iter().fold(1., |m: f64, x| m.max(x.abs()));
            for r in 0..n {
                let sum: f64 = (0..width).map(|c| full[r * width + c] * x[c]).sum();
                assert!((sum - right[r]).abs() < 1e-9 * size, "round {round}");
            }
        }
        assert!(finished > 50, "{finished}");
    }
}
