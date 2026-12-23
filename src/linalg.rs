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

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    #[test]
    fn solves_with_pivoting_and_rejects_singular() {
        let mut a = [0., 2., 1., 1.];
        let mut b = [4., 3.];
        assert!(super::solve(&mut a, &mut b, 2, 1));
        assert_eq!(b, [1., 2.]);
        assert!(!super::solve(&mut [1., 2., 2., 4.], &mut [1., 1.], 2, 1));
    }
}
