//! The set that encloses the augmented state at a step point, and its update.
//!
//! `{c + C r0 + y}`: the dynamic dimensions come first, then the boxed parameters, which have a
//! zero derivative. `r0` carries the initial and parameter uncertainty linearly. The local errors
//! `y` exist in the dynamic dimensions only and are kept twice, as a box `e` and as `B r` in a moving
//! frame `B` (Lohner). The frame is the image of the previous one under the flow while that stays
//! well conditioned, which carries any linear flow without wrapping, and the orthogonal factor of
//! that image otherwise.

use super::interval::*;
use crate::adjoint::IntervalF64 as Iv;

/// An approximate inverse is verified only while `||R B - I||` stays below this.
const DEFECT_LIMIT: f64 = 0.5;
/// The error frame follows the flow while its condition estimate, per dimension, stays below this;
/// beyond it the frame is orthogonalised.
const CONDITION_LIMIT: f64 = 32.0;

type Matrix = Vec<Vec<f64>>;

fn identity(n: usize) -> Matrix {
    (0..n).map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect()).collect()
}

fn dot(row: impl Iterator<Item = Iv>, column: &[Iv]) -> Iv {
    row.zip(column).fold(ZERO, |sum, (a, b)| add(sum, mul(a, *b)))
}

fn point_dot(row: &[f64], column: &[Iv]) -> Iv { dot(row.iter().map(|v| Iv::point(*v)), column) }

pub(super) struct Projection {
    pub(super) carried: Vec<Iv>,
    pub(super) rotated: Vec<Iv>,
    pub(super) boxed: Vec<Iv>,
}

pub(super) struct StateSet {
    pub(super) c: Vec<f64>,
    linear: Matrix,
    r0: Vec<Iv>,
    dynamic: usize,
    basis: Matrix,
    r: Vec<Iv>,
    e: Vec<Iv>,
}

impl StateSet {
    pub(super) fn new(initial: &[Iv], dynamic: usize) -> Self {
        let c: Vec<f64> = initial.iter().map(|v| mid(*v)).collect();
        let r0 = initial.iter().zip(&c).map(|(v, c)| sub(*v, Iv::point(*c))).collect();
        StateSet { linear: identity(initial.len()), c, r0, dynamic, basis: identity(dynamic),
                   r: vec![ZERO; dynamic], e: vec![ZERO; dynamic] }
    }

    /// Number of dimensions, parameters included.
    pub(super) fn size(&self) -> usize { self.c.len() }

    pub(super) fn dynamic(&self) -> usize { self.dynamic }

    /// The accumulated error box.
    fn error(&self) -> Vec<Iv> {
        (0..self.dynamic).map(|i| meet(point_dot(&self.basis[i], &self.r), self.e[i])).collect()
    }

    pub(super) fn bounds(&self) -> Vec<Iv> {
        let error = self.error();
        (0..self.size()).map(|i| {
            let carried = add(Iv::point(self.c[i]), point_dot(&self.linear[i], &self.r0));
            if i < self.dynamic { add(carried, error[i]) } else { carried }
        }).collect()
    }

    /// A linear functional `gradient . (z - c)` expressed in the coordinates `r0`, `r` and `e`.
    pub(super) fn project(&self, gradient: &[Iv]) -> Projection {
        let through = |matrix: &Matrix, rows: usize, columns: usize| -> Vec<Iv> {
            (0..columns).map(|j| (0..rows).fold(ZERO, |s, i| add(s, mul(gradient[i], Iv::point(matrix[i][j])))))
                .collect()
        };
        Projection {
            carried: through(&self.linear, self.size(), self.size()),
            rotated: through(&self.basis, self.dynamic, self.dynamic),
            boxed: gradient[..self.dynamic].to_vec(),
        }
    }

    /// Range of a projected functional over the set, keeping the linear correlation.
    pub(super) fn range(&self, functional: &Projection) -> Iv {
        let carried = dot(functional.carried.iter().copied(), &self.r0);
        let rotated = dot(functional.rotated.iter().copied(), &self.r);
        let boxed = dot(functional.boxed.iter().copied(), &self.e);
        add(carried, meet(rotated, boxed))
    }

    /// Enclosure of `gradient . (z - c)` over the set.
    pub(super) fn deviation(&self, gradient: &[Iv]) -> Iv { self.range(&self.project(gradient)) }

    /// Mean value update. `image` encloses the Taylor polynomial at the centre plus the remainder,
    /// `jacobian` the derivative of that polynomial over the hull of the set and its centre.
    pub(super) fn advance(&self, image: &[Iv], jacobian: &[Vec<Iv>]) -> StateSet {
        let (n, d) = (self.size(), self.dynamic);
        let mut c = self.c.clone();
        // Parameter rows are carried unchanged: their derivative is zero exactly.
        let mut linear = self.linear.clone();
        let mut local = vec![ZERO; d];
        for i in 0..d {
            let centre = mid(image[i]);
            let mut error = sub(image[i], Iv::point(centre));
            for j in 0..n {
                let product = (0..n).fold(ZERO, |s, l| add(s, mul(jacobian[i][l], Iv::point(self.linear[l][j]))));
                linear[i][j] = mid(product);
                error = add(error, mul(sub(product, Iv::point(linear[i][j])), self.r0[j]));
            }
            // Move the midpoint of the error into the centre without losing the rounding.
            let shift = mid(error);
            let (sum, lost) = two_sum(centre, shift);
            c[i] = sum;
            local[i] = add(sub(error, Iv::point(shift)), Iv::point(lost));
        }

        let old = self.error();
        let carried: Vec<Vec<Iv>> = (0..d).map(|i| (0..d).map(|j| {
            (0..d).fold(ZERO, |s, l| add(s, mul(jacobian[i][l], Iv::point(self.basis[l][j]))))
        }).collect()).collect();
        let e: Vec<Iv> = (0..d).map(|i| {
            let boxed = add(dot(jacobian[i][..d].iter().copied(), &old), local[i]);
            let rotated = add(dot(carried[i].iter().copied(), &self.r), local[i]);
            meet(boxed, rotated)
        }).collect();

        let middle: Matrix = (0..d).map(|i| (0..d).map(|j| mid(carried[i][j])).collect()).collect();
        let frame = following_frame(&middle).or_else(|| {
            // Columns in the order of their contribution to the width, then Householder.
            let weight: Vec<f64> = (0..d).map(|j| {
                (0..d).map(|i| middle[i][j].powi(2)).sum::<f64>().sqrt() * width(self.r[j])
            }).collect();
            let mut columns: Vec<usize> = (0..d).collect();
            columns.sort_by(|a, b| weight[*b].total_cmp(&weight[*a]));
            let q = orthogonal_factor((0..d).map(|i| columns.iter().map(|j| middle[i][*j]).collect()).collect());
            let inverted = verified_inverse(&q, &transpose(&q))?;
            Some((q, inverted))
        });
        let (basis, r) = match frame {
            Some((basis, inverted)) => {
                let r = (0..d).map(|i| {
                    let transfer: Vec<Iv> = (0..d).map(|j| (0..d).fold(ZERO, |s, l| add(s, mul(inverted[i][l], carried[l][j]))))
                        .collect();
                    let through = add(dot(transfer.into_iter(), &self.r), dot(inverted[i].iter().copied(), &local));
                    meet(through, dot(inverted[i].iter().copied(), &e))
                }).collect();
                (basis, r)
            }
            None => (identity(d), e.clone()),
        };
        StateSet { c, linear, r0: self.r0.clone(), dynamic: d, basis, r, e }
    }
}

/// The orthogonal factor of a Householder QR decomposition. Any matrix is admissible here, since
/// soundness rests on the verified inverse below.
fn orthogonal_factor(mut a: Matrix) -> Matrix {
    let n = a.len();
    let mut q = identity(n);
    for k in 0..n {
        let norm = (k..n).map(|i| a[i][k] * a[i][k]).sum::<f64>().sqrt();
        if !(norm > 0.0 && norm.is_finite()) { continue; }
        let mut v: Vec<f64> = (0..n).map(|i| if i < k { 0.0 } else { a[i][k] }).collect();
        v[k] += if v[k] >= 0.0 { norm } else { -norm };
        let square: f64 = v.iter().map(|x| x * x).sum();
        if !(square > 0.0 && square.is_finite()) { continue; }
        for j in k..n {
            let factor = 2.0 * (k..n).map(|i| v[i] * a[i][j]).sum::<f64>() / square;
            for i in k..n { a[i][j] -= factor * v[i]; }
        }
        for row in q.iter_mut() {
            let factor = 2.0 * (k..n).map(|i| row[i] * v[i]).sum::<f64>() / square;
            for i in k..n { row[i] -= factor * v[i]; }
        }
    }
    q
}

fn transpose(a: &Matrix) -> Matrix {
    (0..a.len()).map(|i| a.iter().map(|row| row[i]).collect()).collect()
}

/// The image of the previous frame with unit columns, if it is well conditioned.
fn following_frame(image: &Matrix) -> Option<(Matrix, Vec<Vec<Iv>>)> {
    let n = image.len();
    let mut basis = image.clone();
    for j in 0..n {
        let norm = basis.iter().map(|row| row[j] * row[j]).sum::<f64>().sqrt();
        if !(norm > 0.0 && norm.is_finite()) { return None; }
        for row in basis.iter_mut() { row[j] /= norm; }
    }
    let approximate = approximate_inverse(basis.clone())?;
    let norm = |m: &Matrix| m.iter().map(|row| row.iter().map(|v| v.abs()).sum::<f64>()).fold(0.0, f64::max);
    if !(norm(&basis) * norm(&approximate) <= CONDITION_LIMIT * n as f64) { return None; }
    let inverted = verified_inverse(&basis, &approximate)?;
    Some((basis, inverted))
}

/// Gauss-Jordan elimination with partial pivoting, in binary64.
fn approximate_inverse(mut a: Matrix) -> Option<Matrix> {
    let n = a.len();
    let mut out = identity(n);
    for k in 0..n {
        let pivot = (k..n).max_by(|x, y| a[*x][k].abs().total_cmp(&a[*y][k].abs()))?;
        if !(a[pivot][k].abs() > 0.0) { return None; }
        a.swap(k, pivot);
        out.swap(k, pivot);
        let scale = a[k][k];
        for j in 0..n { a[k][j] /= scale; out[k][j] /= scale; }
        for i in 0..n {
            let factor = a[i][k];
            if i == k || factor == 0.0 { continue; }
            for j in 0..n { a[i][j] -= factor * a[k][j]; out[i][j] -= factor * out[k][j]; }
        }
    }
    Some(out)
}

/// Rigorous inverse of `b` from an approximate inverse `R`. With `E = R b - I` and `||E|| < 1` in
/// the maximum row sum norm, `b^-1 = (I + F) R` where `||F|| <= ||E|| / (1 - ||E||)`.
fn verified_inverse(b: &Matrix, approximate: &Matrix) -> Option<Vec<Vec<Iv>>> {
    let n = b.len();
    let mut norm = 0.0_f64;
    for i in 0..n {
        let mut row = ZERO;
        for j in 0..n {
            let product = (0..n).fold(ZERO, |s, k| add(s, mul(Iv::point(approximate[i][k]), Iv::point(b[k][j]))));
            let deviation = if i == j { sub(product, Iv::point(1.0)) } else { product };
            row = add(row, Iv::point(magnitude(deviation)));
        }
        // A NaN would be lost by `max`.
        if !(row.hi < DEFECT_LIMIT) { return None; }
        norm = norm.max(row.hi);
    }
    let delta = if norm == 0.0 { 0.0 } else { Iv::point(norm).div(sub(Iv::point(1.0), Iv::point(norm))).hi };
    let largest: Vec<f64> = (0..n).map(|j| approximate.iter().fold(0.0_f64, |m, row| m.max(row[j].abs()))).collect();
    Some((0..n).map(|i| (0..n).map(|j| {
        let radius = if delta == 0.0 { 0.0 } else { mul(Iv::point(delta), Iv::point(largest[j])).hi };
        add(Iv::point(approximate[i][j]), Iv { lo: -radius, hi: radius })
    }).collect()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_inverts(b: &Matrix, inverted: &[Vec<Iv>], limit: f64) {
        for i in 0..b.len() {
            for j in 0..b.len() {
                let product = (0..b.len()).fold(ZERO, |s, k| add(s, mul(inverted[i][k], Iv::point(b[k][j]))));
                let exact = if i == j { 1.0 } else { 0.0 };
                assert!(product.lo <= exact && exact <= product.hi && width(product) < limit);
            }
        }
    }

    #[test]
    fn verified_inverses_contain_the_inverse_and_refuse_singular_frames() {
        let image = vec![vec![3.0, 1.0, 0.5], vec![-1.0, 2.0, 7.0], vec![0.25, -4.0, 1.0]];
        let q = orthogonal_factor(image.clone());
        assert_inverts(&q, &verified_inverse(&q, &transpose(&q)).expect("orthogonal"), 1e-13);
        let (basis, inverted) = following_frame(&image).expect("well conditioned");
        assert_inverts(&basis, &inverted, 1e-12);
        let singular = vec![vec![1.0, 1.0], vec![1.0, 1.0]];
        assert!(following_frame(&singular).is_none());
        assert!(following_frame(&vec![vec![1.0, 1.0], vec![0.0, 1e-9]]).is_none());
        assert!(verified_inverse(&singular, &identity(2)).is_none());
        assert!(verified_inverse(&vec![vec![f64::NAN, 0.0], vec![0.0, 1.0]], &identity(2)).is_none());
    }
}
