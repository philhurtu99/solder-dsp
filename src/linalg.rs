//! Dense row-major helpers. No allocation, partial pivoting.

/// Reduce `a` (n×n) and apply the same operations to `b` (n×m), leaving the
/// solution of `a x = b` in `b`. Returns false when `a` is singular.
pub fn solve(a: &mut [f64], b: &mut [f64], n: usize, m: usize) -> bool {
    debug_assert!(a.len() == n * n && b.len() == n * m);
    for c in 0..n {
        let mut p = c;
        for r in c + 1..n {
            if a[r * n + c].abs() > a[p * n + c].abs() {
                p = r;
            }
        }
        let pivot = a[p * n + c];
        if !pivot.is_finite() || pivot.abs() < 1e-30 {
            return false;
        }
        if p != c {
            for k in c..n {
                a.swap(p * n + k, c * n + k);
            }
            for k in 0..m {
                b.swap(p * m + k, c * m + k);
            }
        }
        for r in c + 1..n {
            let f = a[r * n + c] / pivot;
            if f == 0. {
                continue;
            }
            // Slices let the compiler drop bounds checks and vectorize.
            let (top, low) = a.split_at_mut(r * n);
            for (x, y) in low[c + 1..n]
                .iter_mut()
                .zip(&top[c * n + c + 1..(c + 1) * n])
            {
                *x -= f * y;
            }
            let (top, low) = b.split_at_mut(r * m);
            for (x, y) in low[..m].iter_mut().zip(&top[c * m..(c + 1) * m]) {
                *x -= f * y;
            }
        }
    }
    for r in (0..n).rev() {
        for k in 0..m {
            let mut s = b[r * m + k];
            for c in r + 1..n {
                s -= a[r * n + c] * b[c * m + k];
            }
            b[r * m + k] = s / a[r * n + r];
        }
    }
    true
}

/// `solve` for one right side, with rows of `a` spaced `width` apart.
#[inline(always)]
pub fn solve_vector(a: &mut [f64], width: usize, b: &mut [f64]) -> bool {
    let n = b.len();
    debug_assert!(width >= n && a.len() >= n * width);
    for c in 0..n {
        let mut p = c;
        for r in c + 1..n {
            if a[r * width + c].abs() > a[p * width + c].abs() {
                p = r;
            }
        }
        // Keep the chosen order unless the diagonal is much too small.
        if a[c * width + c].abs() < 1e-3 * a[p * width + c].abs() {
            let (top, low) = a.split_at_mut(p * width);
            top[c * width + c..c * width + n].swap_with_slice(&mut low[c..n]);
            b.swap(p, c);
        }
        let (top, low) = a.split_at_mut((c + 1) * width);
        // Whole rows of vectors. What lands left of the diagonal or past the
        // last column is never read.
        let start = c & !3;
        let pivot = &top[c * width + start..];
        let diagonal = pivot[c - start];
        if !diagonal.is_finite() || diagonal.abs() < 1e-30 {
            return false;
        }
        let inverse = 1. / diagonal;
        for (r, row) in low.chunks_exact_mut(width).take(n - c - 1).enumerate() {
            if row[c] == 0. {
                continue;
            }
            let f = row[c] * inverse;
            for (x, y) in row[start..].iter_mut().zip(pivot) {
                *x -= f * y;
            }
            b[c + 1 + r] -= f * b[c];
        }
    }
    for r in (0..n).rev() {
        let row = &a[r * width..r * width + n];
        let s = b[r] - dot(&row[r + 1..], &b[r + 1..]);
        b[r] = s / row[r];
    }
    true
}

#[inline(always)]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// A matrix laid out to multiply a vector four rows at a time.
#[derive(Clone, Default)]
pub struct Blocks {
    columns: usize,
    /// For each group of four rows, its columns one after the other.
    data: Vec<[f64; 4]>,
}

impl Blocks {
    /// Copy a row-major matrix. Allocates only when the size changes.
    pub fn set(&mut self, rows: &[f64], columns: usize) {
        self.columns = columns;
        let count = rows.len() / columns;
        self.data.resize(count.div_ceil(4) * columns, [0.; 4]);
        for (r, row) in rows.chunks_exact(columns).enumerate() {
            let group = &mut self.data[r / 4 * columns..][..columns];
            for (group, x) in group.iter_mut().zip(row) {
                group[r % 4] = *x;
            }
        }
    }

    /// Multiply `x`. Rows past the end of `out` are dropped.
    #[inline(always)]
    pub fn apply(&self, x: &[f64], out: &mut [f64]) {
        let x = &x[..self.columns];
        for (group, out) in self.data.chunks_exact(self.columns).zip(out.chunks_mut(4)) {
            let mut sums = [0.; 4];
            for (column, x) in group.iter().zip(x) {
                for (s, c) in sums.iter_mut().zip(column) {
                    *s += c * x;
                }
            }
            for (o, s) in out.iter_mut().zip(sums) {
                *o = s;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn blocks_multiply_like_rows() {
        let rows: Vec<f64> = (0..21).map(|k| f64::from(k * k % 13)).collect();
        let x = [2., -1., 3.];
        let mut blocks = super::Blocks::default();
        blocks.set(&rows, 3);
        let mut out = [0.; 7];
        blocks.apply(&x, &mut out);
        for (row, out) in rows.chunks(3).zip(out) {
            assert_eq!(super::dot(row, &x), out);
        }
    }

    #[test]
    fn solves_with_pivoting_and_rejects_singular() {
        let mut a = [0., 2., 1., 1.];
        let mut b = [4., 3.];
        assert!(super::solve(&mut a, &mut b, 2, 1));
        assert_eq!(b, [1., 2.]);
        let mut a = [0., 2., 9., 1., 1., 9.];
        let mut b = [4., 3.];
        assert!(super::solve_vector(&mut a, 3, &mut b));
        assert_eq!(b, [1., 2.]);
        assert!(!super::solve(&mut [1., 2., 2., 4.], &mut [1., 1.], 2, 1));
    }
}
