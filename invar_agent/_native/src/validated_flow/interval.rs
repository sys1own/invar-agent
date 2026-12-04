use std::cmp::Ordering;
use std::f64::consts::FRAC_PI_2;

use crate::adjoint::{next_down_compat, next_up_compat, IntervalF64 as Iv};

const LIBM_ULPS: u32 = 16;
/// The reduction below stays rigorous for any integer multiple; its width grows with the multiple.
const TRIG_ARGUMENT_LIMIT: f64 = 1_048_576.0;

// ---------------------------------------------------------------------------
// Interval primitives. Exact zeros stay exact, which keeps structural sparsity
// and avoids subnormal arithmetic.
// ---------------------------------------------------------------------------

pub(super) const ZERO: Iv = Iv { lo: 0.0, hi: 0.0 };
pub(super) const EVERYTHING: Iv = Iv { lo: f64::NEG_INFINITY, hi: f64::INFINITY };
pub(super) const UNIT_RANGE: Iv = Iv { lo: -1.0, hi: 1.0 };

pub(super) fn is_zero(a: Iv) -> bool { a.lo == 0.0 && a.hi == 0.0 }

pub(super) fn rounded(lo: f64, hi: f64, ulps: u32) -> Iv {
    if lo.is_nan() || hi.is_nan() { return EVERYTHING; }
    let (mut lo, mut hi) = (lo, hi);
    for _ in 0..ulps { lo = next_down_compat(lo); hi = next_up_compat(hi); }
    Iv { lo, hi }
}

pub(super) fn add(a: Iv, b: Iv) -> Iv { if is_zero(a) { b } else if is_zero(b) { a } else { a.add(b) } }
pub(super) fn neg(a: Iv) -> Iv { Iv { lo: -a.hi, hi: -a.lo } }
pub(super) fn sub(a: Iv, b: Iv) -> Iv { if is_zero(b) { a } else if is_zero(a) { neg(b) } else { a.sub(b) } }
pub(super) fn mul(a: Iv, b: Iv) -> Iv { if is_zero(a) || is_zero(b) { ZERO } else { a.mul(b) } }
/// The caller proves that `b` excludes zero.
pub(super) fn div(a: Iv, b: Iv) -> Iv { if is_zero(a) { ZERO } else { a.div(b) } }
pub(super) fn times(a: Iv, k: usize) -> Iv { if k == 1 { a } else { mul(a, Iv::point(k as f64)) } }
pub(super) fn over(a: Iv, k: usize) -> Iv {
    if k == 1 || is_zero(a) { a } else { rounded(a.lo / k as f64, a.hi / k as f64, 1) }
}
pub(super) fn square(a: Iv) -> Iv {
    if is_zero(a) { return ZERO; }
    let (l, h) = (a.lo.abs(), a.hi.abs());
    let small = if a.lo <= 0.0 && a.hi >= 0.0 { 0.0 } else { l.min(h) };
    let lower = if small == 0.0 { 0.0 } else { next_down_compat(small * small).max(0.0) };
    Iv { lo: lower, hi: next_up_compat(l.max(h) * l.max(h)) }
}
pub(super) fn hull(a: Iv, b: Iv) -> Iv { Iv { lo: a.lo.min(b.lo), hi: a.hi.max(b.hi) } }
pub(super) fn mid(a: Iv) -> f64 { 0.5 * a.lo + 0.5 * a.hi }
pub(super) fn width(a: Iv) -> f64 { a.hi - a.lo }
pub(super) fn magnitude(a: Iv) -> f64 { a.lo.abs().max(a.hi.abs()) }
pub(super) fn finite(a: Iv) -> bool { a.lo.is_finite() && a.hi.is_finite() }
pub(super) fn excludes_zero(a: Iv) -> bool { a.lo > 0.0 || a.hi < 0.0 }

/// Error-free transformation: `a + b = sum + error` exactly (absent overflow).
pub(super) fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let virtual_b = sum - a;
    (sum, (a - (sum - virtual_b)) + (b - virtual_b))
}

/// Enclosure of the real number `later - earlier`.
pub(super) fn difference(later: f64, earlier: f64) -> Iv {
    let (sum, error) = two_sum(later, -earlier);
    if error == 0.0 { Iv::point(sum) } else { rounded(sum, sum, 1) }
}

/// A binary64 literal that stands for a decimal: widened unless it is a small integer.
pub(super) fn literal(value: f64) -> Iv {
    if value.fract() == 0.0 && value.abs() < 9.0e15 { Iv::point(value) } else { rounded(value, value, 1) }
}

pub(super) fn decimal(raw: &str) -> Result<Iv, String> {
    let text = raw.trim();
    let value: f64 = text.parse().map_err(|_| format!("not a decimal number: {raw}"))?;
    if !value.is_finite() { return Err(format!("non-finite number: {raw}")); }
    let digits = text.strip_prefix(['+', '-']).unwrap_or(text);
    let integer = !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit());
    Ok(if integer && value.abs() < 9.0e15 { Iv::point(value) } else { rounded(value, value, 1) })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Stop {
    Domain(&'static str),
    Overflow,
}

pub(super) fn exp_iv(a: Iv) -> Result<Iv, Stop> {
    if !(a.hi <= 709.0) { return Err(Stop::Overflow); }
    let out = rounded(a.lo.exp(), a.hi.exp(), LIBM_ULPS);
    Ok(Iv { lo: out.lo.max(0.0), hi: out.hi })
}

pub(super) fn log_iv(a: Iv) -> Result<Iv, Stop> {
    if !(a.lo > 0.0) { return Err(Stop::Domain("logarithm argument is not proven positive")); }
    Ok(rounded(a.lo.ln(), a.hi.ln(), LIBM_ULPS))
}

pub(super) fn sqrt_iv(a: Iv) -> Result<Iv, Stop> {
    // The derivative is unbounded at zero, so the argument must be strictly positive.
    if !(a.lo > 0.0) { return Err(Stop::Domain("square root argument is not proven positive")); }
    Ok(rounded(a.lo.sqrt(), a.hi.sqrt(), 1))
}

pub(super) fn hyperbolic(a: Iv) -> Result<(Iv, Iv), Stop> {
    if !(magnitude(a) <= 709.0) { return Err(Stop::Overflow); }
    let sinh = rounded(a.lo.sinh(), a.hi.sinh(), LIBM_ULPS);
    let (at_lo, at_hi) = (a.lo.cosh(), a.hi.cosh());
    let low = if a.lo <= 0.0 && a.hi >= 0.0 { 1.0 } else { at_lo.min(at_hi) };
    let cosh = rounded(low, at_lo.max(at_hi), LIBM_ULPS);
    Ok((sinh, Iv { lo: cosh.lo.max(1.0), hi: cosh.hi }))
}

pub(super) fn tanh_iv(a: Iv) -> Iv {
    let out = rounded(a.lo.tanh(), a.hi.tanh(), LIBM_ULPS);
    Iv { lo: out.lo.max(-1.0), hi: out.hi.min(1.0) }
}

/// `pi/2` lies strictly between these two neighbouring doubles.
pub(super) fn half_pi() -> Iv { Iv { lo: FRAC_PI_2, hi: next_up_compat(FRAC_PI_2) } }

/// Sine and cosine at a point: reduction by multiples of `pi/2`, then Taylor with remainder.
pub(super) fn sin_cos_point(v: f64) -> (Iv, Iv) {
    let k = (v / FRAC_PI_2).round();
    let r = sub(Iv::point(v), mul(Iv::point(k), half_pi()));
    let r2 = square(r);
    let mut factorials = [1.0_f64; 19];
    for n in 1..19 { factorials[n] = factorials[n - 1] * n as f64; } // exact up to 18!
    let series = |first: usize| {
        let mut sum = ZERO;
        let mut n = if first == 0 { 18 } else { 17 };
        loop {
            let sign = if (n / 2) % 2 == 0 { 1.0 } else { -1.0 };
            sum = add(mul(sum, r2), Iv::point(sign).div(Iv::point(factorials[n])));
            if n < 2 { break; }
            n -= 2;
        }
        sum
    };
    // |r| < 0.7854, so both truncation errors are below 1e-19.
    let tail = Iv { lo: -1e-19, hi: 1e-19 };
    let sine = add(mul(series(1), r), tail);
    let cosine = add(series(0), tail);
    match (k as i64).rem_euclid(4) {
        0 => (sine, cosine),
        1 => (cosine, neg(sine)),
        2 => (neg(sine), neg(cosine)),
        _ => (neg(cosine), sine),
    }
}

pub(super) fn sin_cos_iv(a: Iv) -> (Iv, Iv) {
    if !(magnitude(a) <= TRIG_ARGUMENT_LIMIT) || !(width(a) < 6.0) { return (UNIT_RANGE, UNIT_RANGE); }
    let (mut sine, mut cosine) = sin_cos_point(a.lo);
    if a.lo != a.hi {
        let (s, c) = sin_cos_point(a.hi);
        sine = hull(sine, s);
        cosine = hull(cosine, c);
        // Include every extremum that may lie inside the interval.
        let quarters = a.div(half_pi());
        let mut n = quarters.lo.ceil() as i64;
        while n as f64 <= quarters.hi {
            match n.rem_euclid(4) {
                0 => cosine = hull(cosine, Iv::point(1.0)),
                1 => sine = hull(sine, Iv::point(1.0)),
                2 => cosine = hull(cosine, Iv::point(-1.0)),
                _ => sine = hull(sine, Iv::point(-1.0)),
            }
            n += 1;
        }
    }
    let clip = |x: Iv| Iv { lo: x.lo.max(-1.0), hi: x.hi.min(1.0) };
    (clip(sine), clip(cosine))
}

pub(super) fn horner(coefficients: &[Iv], h: Iv) -> Iv {
    coefficients.iter().rev().fold(ZERO, |sum, c| add(*c, mul(h, sum)))
}

/// Intersection of two enclosures of one quantity. Disjoint arguments cannot both be enclosures,
/// so the hull is kept in that case.
pub(super) fn meet(a: Iv, b: Iv) -> Iv {
    let (lo, hi) = (a.lo.max(b.lo), a.hi.min(b.hi));
    if lo <= hi { Iv { lo, hi } } else { hull(a, b) }
}

/// Enclosure of `later - earlier` for two enclosed instants.
pub(super) fn span_between(later: Iv, earlier: Iv) -> Iv {
    if later.lo == later.hi && earlier.lo == earlier.hi { difference(later.lo, earlier.lo) } else { sub(later, earlier) }
}

/// Enclosure of `base + offset`.
pub(super) fn shifted(base: Iv, offset: f64) -> Iv {
    if base.lo != base.hi { return add(base, Iv::point(offset)); }
    let (sum, error) = two_sum(base.lo, offset);
    if error == 0.0 { Iv::point(sum) } else { rounded(sum, sum, 1) }
}

/// A rational number as written, so that distinct instants are ordered without rounding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Exact { num: i128, den: i128 }

impl Exact {
    /// Reads an integer, a decimal with an optional exponent, or a quotient `p/q` of integers.
    pub(super) fn parse(raw: &str) -> Result<Exact, String> {
        let bad = || format!("not an exact number within 128 bits: {raw}");
        let text = raw.trim();
        if let Some((top, bottom)) = text.split_once('/') {
            let top: i128 = top.trim().parse().map_err(|_| bad())?;
            let bottom: i128 = bottom.trim().parse().map_err(|_| bad())?;
            return Exact::new(top, bottom).ok_or_else(bad);
        }
        let (mantissa, exponent) = match text.split_once(['e', 'E']) {
            Some((m, e)) => (m, e.parse::<i32>().map_err(|_| bad())?),
            None => (text, 0),
        };
        let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
        let unsigned = whole.strip_prefix(['+', '-']).unwrap_or(whole);
        if unsigned.len() + fraction.len() == 0
            || !unsigned.bytes().chain(fraction.bytes()).all(|b| b.is_ascii_digit()) { return Err(bad()); }
        let mut value: i128 = 0;
        for digit in unsigned.bytes().chain(fraction.bytes()) {
            value = value.checked_mul(10).and_then(|v| v.checked_add((digit - b'0') as i128)).ok_or_else(bad)?;
        }
        if whole.starts_with('-') { value = -value; }
        let power = exponent.checked_sub(fraction.len() as i32).ok_or_else(bad)?;
        let scale = 10_i128.checked_pow(power.unsigned_abs()).ok_or_else(bad)?;
        if power >= 0 {
            Exact::new(value.checked_mul(scale).ok_or_else(bad)?, 1).ok_or_else(bad)
        } else {
            Exact::new(value, scale).ok_or_else(bad)
        }
    }

    fn new(num: i128, den: i128) -> Option<Exact> {
        if den == 0 || num == i128::MIN || den == i128::MIN { return None; }
        let (mut a, mut b) = (num.abs(), den.abs());
        while b != 0 { (a, b) = (b, a % b); }
        let sign = if den < 0 { -1 } else { 1 };
        Some(Exact { num: sign * (num / a.max(1)), den: sign * (den / a.max(1)) })
    }

    /// A point when binary64 holds the value exactly, otherwise an outward enclosure.
    pub(super) fn interval(self) -> Iv {
        const EXACT: i128 = 1 << 53;
        let small = self.num.abs() <= EXACT;
        if small && (self.den & (self.den - 1)) == 0 { return Iv::point(self.num as f64 / self.den as f64); }
        if small && self.den <= EXACT { return Iv::point(self.num as f64).div(Iv::point(self.den as f64)); }
        // Both conversions and the quotient round once each.
        let value = self.num as f64 / self.den as f64;
        rounded(value, value, 4)
    }

    pub(super) fn compare(self, other: Exact) -> Result<Ordering, String> {
        let overflow = || "instants cannot be ordered within 128 bits".to_string();
        let left = self.num.checked_mul(other.den).ok_or_else(overflow)?;
        let right = other.num.checked_mul(self.den).ok_or_else(overflow)?;
        Ok(left.cmp(&right))
    }
}

/// A model value: a decimal, widened unless it is a small integer, or a quotient of integers.
pub(super) fn number(raw: &str) -> Result<Iv, String> {
    if raw.contains('/') { Exact::parse(raw).map(Exact::interval) } else { decimal(raw) }
}
