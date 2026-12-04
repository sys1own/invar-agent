//! Rigorous enclosure of explicit first-order ODE flows by an interval Taylor method.
//!
//! One step from `t` to `t + h`, with Taylor coefficients `x^[k]` obtained by automatic
//! differentiation on a compiled tape:
//!
//! 1. A priori box. Find `W` with
//!    `Z + sum_{k<m} [0,h^k] x^[k](Z) + [0,h^m] x^[m](W)` strictly inside `W`. The solution
//!    from every point of `Z` then exists on the whole step and stays in `W`.
//! 2. Tight step in mean value form:
//!    `x(t+h) in sum_{k<m} h^k x^[k](c) + h^m x^[m](W) + J (z - c)` with
//!    `J = sum_{k<m} h^k D x^[k](Z)`.
//!
//! The set at a step point is `{c + C r0 + e}`: `r0` carries the initial uncertainty linearly,
//! `e` collects the local errors and is wrapped by the interval Jacobian at every step.
//!
//! Soundness rests on the outward-rounded `IntervalF64` plus a 16 ulp libm allowance. A domain,
//! step or budget failure is a typed status without bounds; nothing is clamped into a domain.

use std::collections::{BTreeMap, HashMap};
use std::f64::consts::{FRAC_PI_2, LN_10};
use std::time::{Duration, Instant};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};

use crate::adjoint::{next_down_compat, next_up_compat, IntervalF64 as Iv};
use crate::holographic_hin::CselExpr;

pub const ENCLOSED: &str = "ENCLOSED";
pub const UNSUPPORTED_OPERATOR: &str = "ENCLOSURE_UNSUPPORTED_OPERATOR";
pub const DOMAIN_UNPROVEN: &str = "ENCLOSURE_DOMAIN_UNPROVEN";
pub const STEP_UNDERFLOW: &str = "ENCLOSURE_STEP_UNDERFLOW";
pub const BUDGET_EXHAUSTED: &str = "ENCLOSURE_BUDGET_EXHAUSTED";

const MAX_STATES: usize = 32;
const MAX_NODES: usize = 4096;
const MAX_INTEGER_POWER: f64 = 64.0;
const LIBM_ULPS: u32 = 16;
/// The reduction below stays rigorous for any integer multiple; its width grows with the multiple.
const TRIG_ARGUMENT_LIMIT: f64 = 1_048_576.0;

// ---------------------------------------------------------------------------
// Interval primitives. Exact zeros stay exact, which keeps structural sparsity
// and avoids subnormal arithmetic.
// ---------------------------------------------------------------------------

const ZERO: Iv = Iv { lo: 0.0, hi: 0.0 };
const EVERYTHING: Iv = Iv { lo: f64::NEG_INFINITY, hi: f64::INFINITY };
const UNIT_RANGE: Iv = Iv { lo: -1.0, hi: 1.0 };

fn is_zero(a: Iv) -> bool { a.lo == 0.0 && a.hi == 0.0 }

fn rounded(lo: f64, hi: f64, ulps: u32) -> Iv {
    if lo.is_nan() || hi.is_nan() { return EVERYTHING; }
    let (mut lo, mut hi) = (lo, hi);
    for _ in 0..ulps { lo = next_down_compat(lo); hi = next_up_compat(hi); }
    Iv { lo, hi }
}

fn add(a: Iv, b: Iv) -> Iv { if is_zero(a) { b } else if is_zero(b) { a } else { a.add(b) } }
fn neg(a: Iv) -> Iv { Iv { lo: -a.hi, hi: -a.lo } }
fn sub(a: Iv, b: Iv) -> Iv { if is_zero(b) { a } else if is_zero(a) { neg(b) } else { a.sub(b) } }
fn mul(a: Iv, b: Iv) -> Iv { if is_zero(a) || is_zero(b) { ZERO } else { a.mul(b) } }
/// The caller proves that `b` excludes zero.
fn div(a: Iv, b: Iv) -> Iv { if is_zero(a) { ZERO } else { a.div(b) } }
fn times(a: Iv, k: usize) -> Iv { if k == 1 { a } else { mul(a, Iv::point(k as f64)) } }
fn over(a: Iv, k: usize) -> Iv {
    if k == 1 || is_zero(a) { a } else { rounded(a.lo / k as f64, a.hi / k as f64, 1) }
}
fn square(a: Iv) -> Iv {
    if is_zero(a) { return ZERO; }
    let (l, h) = (a.lo.abs(), a.hi.abs());
    let small = if a.lo <= 0.0 && a.hi >= 0.0 { 0.0 } else { l.min(h) };
    let lower = if small == 0.0 { 0.0 } else { next_down_compat(small * small).max(0.0) };
    Iv { lo: lower, hi: next_up_compat(l.max(h) * l.max(h)) }
}
fn hull(a: Iv, b: Iv) -> Iv { Iv { lo: a.lo.min(b.lo), hi: a.hi.max(b.hi) } }
fn mid(a: Iv) -> f64 { 0.5 * a.lo + 0.5 * a.hi }
fn width(a: Iv) -> f64 { a.hi - a.lo }
fn magnitude(a: Iv) -> f64 { a.lo.abs().max(a.hi.abs()) }
fn finite(a: Iv) -> bool { a.lo.is_finite() && a.hi.is_finite() }
fn excludes_zero(a: Iv) -> bool { a.lo > 0.0 || a.hi < 0.0 }

/// Error-free transformation: `a + b = sum + error` exactly (absent overflow).
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let virtual_b = sum - a;
    (sum, (a - (sum - virtual_b)) + (b - virtual_b))
}

/// Enclosure of the real number `later - earlier`.
fn difference(later: f64, earlier: f64) -> Iv {
    let (sum, error) = two_sum(later, -earlier);
    if error == 0.0 { Iv::point(sum) } else { rounded(sum, sum, 1) }
}

/// A binary64 literal that stands for a decimal: widened unless it is a small integer.
fn literal(value: f64) -> Iv {
    if value.fract() == 0.0 && value.abs() < 9.0e15 { Iv::point(value) } else { rounded(value, value, 1) }
}

fn decimal(raw: &str) -> Result<Iv, String> {
    let text = raw.trim();
    let value: f64 = text.parse().map_err(|_| format!("not a decimal number: {raw}"))?;
    if !value.is_finite() { return Err(format!("non-finite number: {raw}")); }
    let digits = text.strip_prefix(['+', '-']).unwrap_or(text);
    let integer = !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit());
    Ok(if integer && value.abs() < 9.0e15 { Iv::point(value) } else { rounded(value, value, 1) })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Stop {
    Domain(&'static str),
    Overflow,
}

fn exp_iv(a: Iv) -> Result<Iv, Stop> {
    if !(a.hi <= 709.0) { return Err(Stop::Overflow); }
    let out = rounded(a.lo.exp(), a.hi.exp(), LIBM_ULPS);
    Ok(Iv { lo: out.lo.max(0.0), hi: out.hi })
}

fn log_iv(a: Iv) -> Result<Iv, Stop> {
    if !(a.lo > 0.0) { return Err(Stop::Domain("logarithm argument is not proven positive")); }
    Ok(rounded(a.lo.ln(), a.hi.ln(), LIBM_ULPS))
}

fn sqrt_iv(a: Iv) -> Result<Iv, Stop> {
    // The derivative is unbounded at zero, so the argument must be strictly positive.
    if !(a.lo > 0.0) { return Err(Stop::Domain("square root argument is not proven positive")); }
    Ok(rounded(a.lo.sqrt(), a.hi.sqrt(), 1))
}

fn hyperbolic(a: Iv) -> Result<(Iv, Iv), Stop> {
    if !(magnitude(a) <= 709.0) { return Err(Stop::Overflow); }
    let sinh = rounded(a.lo.sinh(), a.hi.sinh(), LIBM_ULPS);
    let (at_lo, at_hi) = (a.lo.cosh(), a.hi.cosh());
    let low = if a.lo <= 0.0 && a.hi >= 0.0 { 1.0 } else { at_lo.min(at_hi) };
    let cosh = rounded(low, at_lo.max(at_hi), LIBM_ULPS);
    Ok((sinh, Iv { lo: cosh.lo.max(1.0), hi: cosh.hi }))
}

fn tanh_iv(a: Iv) -> Iv {
    let out = rounded(a.lo.tanh(), a.hi.tanh(), LIBM_ULPS);
    Iv { lo: out.lo.max(-1.0), hi: out.hi.min(1.0) }
}

/// `pi/2` lies strictly between these two neighbouring doubles.
fn half_pi() -> Iv { Iv { lo: FRAC_PI_2, hi: next_up_compat(FRAC_PI_2) } }

/// Sine and cosine at a point: reduction by multiples of `pi/2`, then Taylor with remainder.
fn sin_cos_point(v: f64) -> (Iv, Iv) {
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

fn sin_cos_iv(a: Iv) -> (Iv, Iv) {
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

// ---------------------------------------------------------------------------
// Taylor coefficients over intervals, optionally with one directional derivative
// ---------------------------------------------------------------------------

trait Scalar: Copy {
    fn lift(value: Iv) -> Self;
    fn value(self) -> Iv;
    fn plus(self, other: Self) -> Self;
    fn minus(self, other: Self) -> Self;
    fn negated(self) -> Self;
    fn product(self, other: Self) -> Self;
    fn squared(self) -> Self;
    /// The caller proves that `other.value()` excludes zero.
    fn quotient(self, other: Self) -> Self;
    fn times(self, k: usize) -> Self;
    fn over(self, k: usize) -> Self;
    /// Chain rule for an elementary function with the given value and slope.
    fn chain(self, value: Iv, slope: Iv) -> Self;
}

impl Scalar for Iv {
    fn lift(value: Iv) -> Self { value }
    fn value(self) -> Iv { self }
    fn plus(self, other: Self) -> Self { add(self, other) }
    fn minus(self, other: Self) -> Self { sub(self, other) }
    fn negated(self) -> Self { neg(self) }
    fn product(self, other: Self) -> Self { mul(self, other) }
    fn squared(self) -> Self { square(self) }
    fn quotient(self, other: Self) -> Self { div(self, other) }
    fn times(self, k: usize) -> Self { times(self, k) }
    fn over(self, k: usize) -> Self { over(self, k) }
    fn chain(self, value: Iv, _slope: Iv) -> Self { value }
}

#[derive(Clone, Copy)]
struct Dual { v: Iv, d: Iv }

impl Scalar for Dual {
    fn lift(value: Iv) -> Self { Dual { v: value, d: ZERO } }
    fn value(self) -> Iv { self.v }
    fn plus(self, o: Self) -> Self { Dual { v: add(self.v, o.v), d: add(self.d, o.d) } }
    fn minus(self, o: Self) -> Self { Dual { v: sub(self.v, o.v), d: sub(self.d, o.d) } }
    fn negated(self) -> Self { Dual { v: neg(self.v), d: neg(self.d) } }
    fn product(self, o: Self) -> Self {
        Dual { v: mul(self.v, o.v), d: add(mul(self.d, o.v), mul(self.v, o.d)) }
    }
    fn squared(self) -> Self { Dual { v: square(self.v), d: times(mul(self.v, self.d), 2) } }
    fn quotient(self, o: Self) -> Self {
        let v = div(self.v, o.v);
        Dual { v, d: div(sub(self.d, mul(v, o.d)), o.v) }
    }
    fn times(self, k: usize) -> Self { Dual { v: times(self.v, k), d: times(self.d, k) } }
    fn over(self, k: usize) -> Self { Dual { v: over(self.v, k), d: over(self.d, k) } }
    fn chain(self, value: Iv, slope: Iv) -> Self { Dual { v: value, d: mul(slope, self.d) } }
}

/// Tape node. Operands are earlier nodes; the coupled partners of the trigonometric and
/// hyperbolic recurrences are only read at lower orders.
#[derive(Clone, Copy, Debug)]
enum Node {
    Constant(Iv),
    State(usize),
    Time,
    Neg(usize),
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Square(usize),
    Div(usize, usize),
    Exp(usize),
    Log(usize),
    Sqrt(usize),
    Sin { arg: usize, cos: usize },
    Cos { arg: usize, sin: usize },
    Sinh { arg: usize, cosh: usize },
    Cosh { arg: usize, sinh: usize },
    Tanh { arg: usize, complement: usize },
}

#[derive(Debug)]
pub struct Tape { nodes: Vec<Node>, outputs: Vec<usize> }

pub enum BuildError {
    Unsupported(String),
    Invalid(String),
}

struct Builder<'a> {
    nodes: Vec<Node>,
    states: &'a [String],
    constants: &'a HashMap<String, Iv>,
    time: Option<&'a str>,
}

impl Builder<'_> {
    fn push(&mut self, node: Node) -> Result<usize, BuildError> {
        if self.nodes.len() >= MAX_NODES { return Err(BuildError::Invalid("expression tape too large".into())); }
        self.nodes.push(node);
        Ok(self.nodes.len() - 1)
    }

    /// Value of a subexpression that involves neither a state nor time.
    fn fixed(&self, index: usize) -> Option<Iv> {
        match self.nodes[index] {
            Node::Constant(v) => Some(v),
            Node::Neg(a) => self.fixed(a).map(neg),
            Node::Add(a, b) => Some(add(self.fixed(a)?, self.fixed(b)?)),
            Node::Sub(a, b) => Some(sub(self.fixed(a)?, self.fixed(b)?)),
            Node::Mul(a, b) => Some(mul(self.fixed(a)?, self.fixed(b)?)),
            _ => None,
        }
    }

    fn pair(&mut self, arg: usize, trigonometric: bool) -> Result<usize, BuildError> {
        let first = self.nodes.len();
        if trigonometric {
            self.push(Node::Sin { arg, cos: first + 1 })?;
            self.push(Node::Cos { arg, sin: first })?;
        } else {
            self.push(Node::Sinh { arg, cosh: first + 1 })?;
            self.push(Node::Cosh { arg, sinh: first })?;
        }
        Ok(first)
    }

    fn integer_power(&mut self, base: usize, exponent: u32) -> Result<usize, BuildError> {
        if exponent == 1 { return Ok(base); }
        let half = self.integer_power(base, exponent / 2)?;
        let squared = self.push(Node::Square(half))?;
        if exponent % 2 == 0 { Ok(squared) } else { self.push(Node::Mul(squared, base)) }
    }

    fn power(&mut self, base: usize, exponent: usize) -> Result<usize, BuildError> {
        if let Some(e) = self.fixed(exponent) {
            if e.lo == e.hi && e.lo.fract() == 0.0 && e.lo.abs() <= MAX_INTEGER_POWER {
                if e.lo == 0.0 { return self.push(Node::Constant(Iv::point(1.0))); }
                let positive = self.integer_power(base, e.lo.abs() as u32)?;
                if e.lo > 0.0 { return Ok(positive); }
                let one = self.push(Node::Constant(Iv::point(1.0)))?;
                return self.push(Node::Div(one, positive));
            }
        }
        // Any other exponent is defined here only for a base proven positive.
        let log = self.push(Node::Log(base))?;
        let scaled = self.push(Node::Mul(exponent, log))?;
        self.push(Node::Exp(scaled))
    }

    fn compile(&mut self, expr: &CselExpr) -> Result<usize, BuildError> {
        match expr {
            CselExpr::Literal { value } => {
                if !value.is_finite() { return Err(BuildError::Invalid("non-finite literal".into())); }
                self.push(Node::Constant(literal(*value)))
            }
            CselExpr::Symbol { name } => {
                if let Some(i) = self.states.iter().position(|s| s == name) { self.push(Node::State(i)) }
                else if self.time == Some(name.as_str()) { self.push(Node::Time) }
                else if let Some(v) = self.constants.get(name) { let v = *v; self.push(Node::Constant(v)) }
                else { Err(BuildError::Invalid(format!("unbound symbol: {name}"))) }
            }
            CselExpr::Unary { op, arg } => {
                let a = self.compile(arg)?;
                match op.as_str() {
                    "-" | "neg" => self.push(Node::Neg(a)),
                    "+" => Ok(a),
                    other => Err(BuildError::Unsupported(format!("unary operator {other}"))),
                }
            }
            CselExpr::Binary { op, left, right } => {
                let a = self.compile(left)?;
                let b = self.compile(right)?;
                match op.as_str() {
                    "+" => self.push(Node::Add(a, b)),
                    "-" => self.push(Node::Sub(a, b)),
                    "*" => self.push(Node::Mul(a, b)),
                    "/" => self.push(Node::Div(a, b)),
                    "^" | "**" => self.power(a, b),
                    other => Err(BuildError::Unsupported(format!("binary operator {other}"))),
                }
            }
            CselExpr::Call { func, args } => {
                let operands = args.iter().map(|a| self.compile(a)).collect::<Result<Vec<_>, _>>()?;
                match (func.as_str(), operands.as_slice()) {
                    ("exp", &[a]) => self.push(Node::Exp(a)),
                    ("log", &[a]) => self.push(Node::Log(a)),
                    ("log10", &[a]) => {
                        let log = self.push(Node::Log(a))?;
                        let base = self.push(Node::Constant(rounded(LN_10, LN_10, 1)))?;
                        self.push(Node::Div(log, base))
                    }
                    ("sqrt", &[a]) => self.push(Node::Sqrt(a)),
                    ("sin", &[a]) => self.pair(a, true),
                    ("cos", &[a]) => Ok(self.pair(a, true)? + 1),
                    ("tan", &[a]) => {
                        let sin = self.pair(a, true)?;
                        self.push(Node::Div(sin, sin + 1))
                    }
                    ("sinh", &[a]) => self.pair(a, false),
                    ("cosh", &[a]) => Ok(self.pair(a, false)? + 1),
                    ("tanh", &[a]) => {
                        let one = self.push(Node::Constant(Iv::point(1.0)))?;
                        let tanh = self.nodes.len();
                        self.push(Node::Tanh { arg: a, complement: tanh + 2 })?;
                        self.push(Node::Square(tanh))?;
                        self.push(Node::Sub(one, tanh + 1))?;
                        Ok(tanh)
                    }
                    ("pow", &[a, b]) => self.power(a, b),
                    (other, list) => Err(BuildError::Unsupported(format!("function {other} with {} arguments", list.len()))),
                }
            }
        }
    }
}

impl Tape {
    pub fn build(rhs: &[CselExpr], states: &[String], constants: &HashMap<String, Iv>,
                 time: Option<&str>) -> Result<Tape, BuildError> {
        let mut builder = Builder { nodes: Vec::new(), states, constants, time };
        let outputs = rhs.iter().map(|e| builder.compile(e)).collect::<Result<_, _>>()?;
        Ok(Tape { nodes: builder.nodes, outputs })
    }

    /// Taylor coefficients `x[i][0..=order]` of the solution through `initial` at time `time`.
    fn expand<S: Scalar>(&self, initial: &[S], time: Iv, order: usize) -> Result<Vec<Vec<S>>, Stop> {
        let zero = S::lift(ZERO);
        let stride = order;
        let mut c = vec![zero; self.nodes.len() * stride];
        let mut x: Vec<Vec<S>> = initial.iter().map(|v| {
            let mut row = Vec::with_capacity(order + 1);
            row.push(*v);
            row
        }).collect();
        for k in 0..order {
            for (index, node) in self.nodes.iter().enumerate() {
                let at = |n: usize, j: usize| c[n * stride + j];
                let value = match *node {
                    Node::Constant(v) => if k == 0 { S::lift(v) } else { zero },
                    Node::State(i) => x[i][k],
                    Node::Time => match k { 0 => S::lift(time), 1 => S::lift(Iv::point(1.0)), _ => zero },
                    Node::Neg(a) => at(a, k).negated(),
                    Node::Add(a, b) => at(a, k).plus(at(b, k)),
                    Node::Sub(a, b) => at(a, k).minus(at(b, k)),
                    Node::Mul(a, b) => (0..=k).fold(zero, |s, j| s.plus(at(a, j).product(at(b, k - j)))),
                    Node::Square(a) => {
                        let pairs = (0..(k + 1) / 2).fold(zero, |s, j| s.plus(at(a, j).product(at(a, k - j))));
                        let doubled = pairs.times(2);
                        if k % 2 == 0 { doubled.plus(at(a, k / 2).squared()) } else { doubled }
                    }
                    Node::Div(a, b) => {
                        if !excludes_zero(at(b, 0).value()) { return Err(Stop::Domain("divisor is not proven nonzero")); }
                        let known = (1..=k).fold(zero, |s, j| s.plus(at(b, j).product(at(index, k - j))));
                        at(a, k).minus(known).quotient(at(b, 0))
                    }
                    Node::Exp(a) => if k == 0 {
                        let v = exp_iv(at(a, 0).value())?;
                        at(a, 0).chain(v, v)
                    } else {
                        (1..=k).fold(zero, |s, j| s.plus(at(a, j).times(j).product(at(index, k - j)))).over(k)
                    },
                    Node::Log(a) => if k == 0 {
                        let v = at(a, 0).value();
                        let log = log_iv(v)?;
                        at(a, 0).chain(log, div(Iv::point(1.0), v))
                    } else {
                        let known = (1..k).fold(zero, |s, j| s.plus(at(index, j).times(j).product(at(a, k - j))));
                        at(a, k).minus(known.over(k)).quotient(at(a, 0))
                    },
                    Node::Sqrt(a) => if k == 0 {
                        let root = sqrt_iv(at(a, 0).value())?;
                        at(a, 0).chain(root, div(Iv::point(0.5), root))
                    } else {
                        let known = (1..k).fold(zero, |s, j| s.plus(at(index, j).product(at(index, k - j))));
                        at(a, k).minus(known).quotient(at(index, 0).times(2))
                    },
                    Node::Sin { arg, cos } => if k == 0 {
                        let (s, co) = sin_cos_iv(at(arg, 0).value());
                        at(arg, 0).chain(s, co)
                    } else {
                        (1..=k).fold(zero, |s, j| s.plus(at(arg, j).times(j).product(at(cos, k - j)))).over(k)
                    },
                    Node::Cos { arg, sin } => if k == 0 {
                        let (s, co) = sin_cos_iv(at(arg, 0).value());
                        at(arg, 0).chain(co, neg(s))
                    } else {
                        (1..=k).fold(zero, |s, j| s.plus(at(arg, j).times(j).product(at(sin, k - j)))).over(k).negated()
                    },
                    Node::Sinh { arg, cosh } => if k == 0 {
                        let (s, co) = hyperbolic(at(arg, 0).value())?;
                        at(arg, 0).chain(s, co)
                    } else {
                        (1..=k).fold(zero, |s, j| s.plus(at(arg, j).times(j).product(at(cosh, k - j)))).over(k)
                    },
                    Node::Cosh { arg, sinh } => if k == 0 {
                        let (s, co) = hyperbolic(at(arg, 0).value())?;
                        at(arg, 0).chain(co, s)
                    } else {
                        (1..=k).fold(zero, |s, j| s.plus(at(arg, j).times(j).product(at(sinh, k - j)))).over(k)
                    },
                    Node::Tanh { arg, complement } => if k == 0 {
                        let t = tanh_iv(at(arg, 0).value());
                        at(arg, 0).chain(t, sub(Iv::point(1.0), square(t)))
                    } else {
                        (1..=k).fold(zero, |s, j| s.plus(at(arg, j).times(j).product(at(complement, k - j)))).over(k)
                    },
                };
                c[index * stride + k] = value;
            }
            for (i, &output) in self.outputs.iter().enumerate() {
                let next = c[output * stride + k].over(k + 1);
                if !finite(next.value()) { return Err(Stop::Overflow); }
                x[i].push(next);
            }
        }
        Ok(x)
    }
}

// ---------------------------------------------------------------------------
// Integration
// ---------------------------------------------------------------------------

/// The set `{c + C r0 + e}` at a step point.
struct StateSet { c: Vec<f64>, linear: Vec<Vec<f64>>, r0: Vec<Iv>, e: Vec<Iv> }

impl StateSet {
    fn new(initial: &[Iv]) -> Self {
        let n = initial.len();
        let c: Vec<f64> = initial.iter().map(|v| mid(*v)).collect();
        let r0 = initial.iter().zip(&c).map(|(v, c)| sub(*v, Iv::point(*c))).collect();
        let linear = (0..n).map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect()).collect();
        StateSet { c, linear, r0, e: vec![ZERO; n] }
    }

    fn bounds(&self) -> Vec<Iv> {
        (0..self.c.len()).map(|i| {
            let linear = (0..self.c.len()).fold(ZERO, |s, j| add(s, mul(Iv::point(self.linear[i][j]), self.r0[j])));
            add(Iv::point(self.c[i]), add(linear, self.e[i]))
        }).collect()
    }

    /// Mean value update: `image` encloses the flow of the centre plus the remainder.
    fn advance(&self, image: &[Iv], jacobian: &[Vec<Iv>]) -> StateSet {
        let n = self.c.len();
        let mut next = StateSet { c: vec![0.0; n], linear: vec![vec![0.0; n]; n], r0: self.r0.clone(), e: vec![ZERO; n] };
        for i in 0..n {
            let centre = mid(image[i]);
            let mut error = sub(image[i], Iv::point(centre));
            for j in 0..n { error = add(error, mul(jacobian[i][j], self.e[j])); }
            for j in 0..n {
                let product = (0..n).fold(ZERO, |s, l| add(s, mul(jacobian[i][l], Iv::point(self.linear[l][j]))));
                next.linear[i][j] = mid(product);
                error = add(error, mul(sub(product, Iv::point(next.linear[i][j])), self.r0[j]));
            }
            // Move the midpoint of the error into the centre without losing the rounding.
            let shift = mid(error);
            let (sum, lost) = two_sum(centre, shift);
            next.c[i] = sum;
            next.e[i] = add(sub(error, Iv::point(shift)), Iv::point(lost));
        }
        next
    }
}

fn horner(coefficients: &[Iv], h: Iv) -> Iv {
    coefficients.iter().rev().fold(ZERO, |sum, c| add(*c, mul(h, sum)))
}

fn power_up(base: f64, exponent: usize) -> f64 {
    (0..exponent).fold(1.0, |p, _| next_up_compat(p * base))
}

/// Returns `x^[order](W)` for a box `W` that satisfies the strict high-order inclusion.
fn a_priori(tape: &Tape, z: &[Iv], over_z: &[Vec<Iv>], time: Iv, h: f64, order: usize)
            -> Result<Option<Vec<Iv>>, Stop> {
    let n = z.len();
    let powers: Vec<Iv> = (0..=order).map(|k| Iv { lo: 0.0, hi: power_up(h, k) }).collect();
    let lower: Vec<Iv> = (0..n).map(|i| (1..order).fold(z[i], |s, k| add(s, mul(powers[k], over_z[i][k])))).collect();
    // For the box `w`: `x^[order](w)`, the term `[0,h^order] x^[order](w)` and the image.
    let evaluate = |w: &[Iv]| -> Result<(Vec<Iv>, Vec<Iv>, Vec<Iv>), Stop> {
        let x = tape.expand::<Iv>(w, time, order)?;
        let top: Vec<Iv> = x.iter().map(|row| row[order]).collect();
        let term: Vec<Iv> = top.iter().map(|v| mul(powers[order], *v)).collect();
        let image = (0..n).map(|i| add(lower[i], term[i])).collect();
        Ok((top, term, image))
    };
    let inflate = |y: Iv, term: Iv| {
        let pad = 0.5 * magnitude(term) + 0.05 * width(y) + 1e-15 * magnitude(y) + 1e-300;
        rounded(y.lo - pad, y.hi + pad, 1)
    };
    let (_, term, image) = evaluate(&lower)?;
    let mut w: Vec<Iv> = (0..n).map(|i| inflate(image[i], term[i])).collect();
    for _ in 0..4 {
        if w.iter().any(|v| !finite(*v)) { return Err(Stop::Overflow); }
        let (top, term, image) = evaluate(&w)?;
        let inside: Vec<bool> = (0..n).map(|i| image[i].lo > w[i].lo && image[i].hi < w[i].hi).collect();
        if inside.iter().all(|ok| *ok) { return Ok(Some(top)); }
        // Widen only what failed: widening the rest can keep a sensitive remainder ahead of the box.
        w = (0..n).map(|i| if inside[i] { w[i] } else { inflate(hull(image[i], w[i]), term[i]) }).collect();
    }
    Ok(None)
}

pub struct Options {
    pub order: usize,
    pub tolerance: f64,
    pub max_steps: usize,
    pub budget: Duration,
}

pub struct Outcome {
    pub status: &'static str,
    pub detail: String,
    pub bounds: Option<Vec<Iv>>,
    pub time_reached: f64,
    pub steps: usize,
    pub rejected: usize,
}

/// Enclose the state at every time in `horizon` for every initial point in `initial`.
pub fn enclose_final(tape: &Tape, initial: &[Iv], t0: f64, horizon: Iv, options: &Options) -> Outcome {
    let n = initial.len();
    let order = options.order;
    let started = Instant::now();
    let floor = ((horizon.hi - t0) * 1e-12).max(8.0 * (next_up_compat(horizon.hi.abs()) - horizon.hi.abs()));
    let mut set = StateSet::new(initial);
    let (mut t, mut steps, mut rejected) = (t0, 0usize, 0usize);
    let mut previous: Option<f64> = None;
    macro_rules! stop {
        ($status:expr, $detail:expr) => {
            return Outcome { status: $status, detail: $detail.to_string(), bounds: None, time_reached: t, steps, rejected }
        };
    }
    let describe = |cause: Stop| match cause {
        Stop::Domain(reason) => (DOMAIN_UNPROVEN, reason),
        Stop::Overflow => (STEP_UNDERFLOW, "enclosure exceeds the binary64 range"),
    };
    loop {
        if steps >= options.max_steps { stop!(BUDGET_EXHAUSTED, "step budget exhausted"); }
        if started.elapsed() >= options.budget { stop!(BUDGET_EXHAUSTED, "time budget exhausted"); }
        let z = set.bounds();
        if z.iter().any(|v| !finite(*v)) { stop!(STEP_UNDERFLOW, "state enclosure is unbounded"); }
        let centre: Vec<Iv> = set.c.iter().map(|c| Iv::point(*c)).collect();
        let around: Vec<Iv> = (0..n).map(|i| hull(z[i], centre[i])).collect();
        let now = Iv::point(t);
        // None of these depends on the step length, so a failure here cannot be stepped around.
        let prepared = (|| -> Result<_, Stop> {
            let over_z = tape.expand::<Iv>(&z, now, order)?;
            let at_centre = tape.expand::<Iv>(&centre, now, order)?;
            let mut columns = Vec::with_capacity(n);
            for j in 0..n {
                let seeded: Vec<Dual> = (0..n)
                    .map(|i| Dual { v: around[i], d: if i == j { Iv::point(1.0) } else { ZERO } })
                    .collect();
                columns.push(tape.expand::<Dual>(&seeded, now, order - 1)?);
            }
            Ok((over_z, at_centre, columns))
        })();
        let (over_z, at_centre, columns) = match prepared {
            Ok(v) => v,
            Err(cause) => { let (status, detail) = describe(cause); stop!(status, detail) }
        };

        let remaining = horizon.lo - t;
        let mut h = remaining;
        for (i, row) in at_centre.iter().enumerate() {
            let scale = options.tolerance * (1.0 + set.c[i].abs());
            for p in [order - 1, order] {
                let size = magnitude(row[p]);
                if size > 0.0 { h = h.min(0.9 * (scale / size).powf(1.0 / p as f64)); }
            }
        }
        if let Some(last) = previous { h = h.min(2.0 * last); }
        // The minimum length is always attempted, so that its failure names the cause.
        h = h.max(floor.min(remaining));

        let mut cause: Option<Stop> = None;
        loop {
            if started.elapsed() >= options.budget { stop!(BUDGET_EXHAUSTED, "time budget exhausted"); }
            let last = h >= 0.99 * remaining;
            if !last && !(h >= floor) {
                match cause {
                    Some(c) => { let (status, detail) = describe(c); stop!(status, detail) }
                    None => stop!(STEP_UNDERFLOW, "no admissible step above the minimum length"),
                }
            }
            let next_t = if last { horizon.lo } else { t + h };
            let step = if last {
                Iv { lo: difference(horizon.lo, t).lo.max(0.0), hi: difference(horizon.hi, t).hi }
            } else {
                difference(next_t, t)
            };
            let span = Iv { lo: t, hi: if last { horizon.hi } else { next_t } };
            let top = match a_priori(tape, &z, &over_z, span, step.hi, order) {
                Ok(Some(top)) => top,
                Ok(None) => { rejected += 1; cause = None; if h < floor { stop!(STEP_UNDERFLOW, "no a priori box at the minimum length"); } h = 0.5 * step.hi; continue; }
                Err(c) => { rejected += 1; cause = Some(c); if h < floor { let (s, d) = describe(c); stop!(s, d) } h = 0.5 * step.hi; continue; }
            };
            let step_power = (0..order).fold(Iv::point(1.0), |p, _| mul(p, step));
            let remainder: Vec<Iv> = top.iter().map(|v| mul(step_power, *v)).collect();
            // Keep the truncation error small against the requested tolerance and the set width.
            let excess = (0..n).map(|i| {
                let allowed = (10.0 * options.tolerance * (1.0 + set.c[i].abs())).max(1e-2 * width(z[i]));
                width(remainder[i]) / allowed
            }).fold(0.0_f64, f64::max);
            if excess > 1.0 && 0.5 * step.hi >= floor {
                rejected += 1;
                cause = None;
                h = step.hi * (0.9 * excess.powf(-1.0 / order as f64)).clamp(0.1, 0.9);
                continue;
            }
            let image: Vec<Iv> = (0..n).map(|i| add(horner(&at_centre[i][..order], step), remainder[i])).collect();
            let jacobian: Vec<Vec<Iv>> = (0..n).map(|i| (0..n).map(|j| {
                let derivative: Vec<Iv> = columns[j][i].iter().map(|v| v.d).collect();
                horner(&derivative, step)
            }).collect()).collect();
            let next = set.advance(&image, &jacobian);
            if next.bounds().iter().any(|v| !finite(*v)) {
                rejected += 1;
                cause = Some(Stop::Overflow);
                if h < floor { stop!(STEP_UNDERFLOW, "enclosure exceeds the binary64 range"); }
                h = 0.5 * step.hi;
                continue;
            }
            set = next;
            t = next_t;
            steps += 1;
            previous = Some(step.hi);
            if last {
                return Outcome { status: ENCLOSED, detail: String::new(), bounds: Some(set.bounds()),
                                 time_reached: t, steps, rejected };
            }
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// Python boundary
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    states: Vec<String>,
    rhs: Vec<CselExpr>,
    initial: Vec<String>,
    #[serde(default)]
    parameters: BTreeMap<String, String>,
    #[serde(default)]
    time_symbol: Option<String>,
    #[serde(default)]
    t0: f64,
    horizon: String,
    #[serde(default = "default_order")]
    order: usize,
    #[serde(default = "default_tolerance")]
    tolerance: f64,
    #[serde(default = "default_max_steps")]
    max_steps: usize,
    #[serde(default = "default_budget_ms")]
    time_budget_ms: u64,
}

fn default_order() -> usize { 10 }
fn default_tolerance() -> f64 { 1e-14 }
fn default_max_steps() -> usize { 100_000 }
fn default_budget_ms() -> u64 { 30_000 }

#[derive(Debug, Serialize)]
struct Report {
    status: &'static str,
    detail: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    r#final: Option<BTreeMap<String, (f64, f64)>>,
    time_reached: f64,
    steps: usize,
    rejected: usize,
    order: usize,
}

pub fn enclose_flow_json(request_json: &str) -> Result<String, String> {
    let request: Request = serde_json::from_str(request_json).map_err(|e| e.to_string())?;
    let n = request.states.len();
    if n == 0 || n > MAX_STATES || request.rhs.len() != n || request.initial.len() != n {
        return Err("states, rhs and initial must have the same length between 1 and 32".into());
    }
    if !(2..=30).contains(&request.order) { return Err("order must lie in 2..=30".into()); }
    if !(request.tolerance > 0.0 && request.tolerance < 1.0) { return Err("tolerance must lie in (0, 1)".into()); }
    let mut names = std::collections::HashSet::new();
    for name in request.states.iter().chain(request.parameters.keys()).chain(request.time_symbol.iter()) {
        if !names.insert(name.as_str()) { return Err(format!("symbol bound twice: {name}")); }
    }
    let initial = request.initial.iter().map(|v| decimal(v)).collect::<Result<Vec<_>, _>>()?;
    let mut constants = HashMap::new();
    for (name, value) in &request.parameters { constants.insert(name.clone(), decimal(value)?); }
    let horizon = decimal(&request.horizon)?;
    if !request.t0.is_finite() || !(horizon.lo > request.t0) { return Err("horizon must lie after t0".into()); }
    let mut report = Report { status: ENCLOSED, detail: String::new(), r#final: None,
                              time_reached: request.t0, steps: 0, rejected: 0, order: request.order };
    match Tape::build(&request.rhs, &request.states, &constants, request.time_symbol.as_deref()) {
        Err(BuildError::Invalid(message)) => return Err(message),
        Err(BuildError::Unsupported(message)) => {
            report.status = UNSUPPORTED_OPERATOR;
            report.detail = message;
        }
        Ok(tape) => {
            let options = Options { order: request.order, tolerance: request.tolerance,
                                    max_steps: request.max_steps,
                                    budget: Duration::from_millis(request.time_budget_ms) };
            let outcome = enclose_final(&tape, &initial, request.t0, horizon, &options);
            report.status = outcome.status;
            report.detail = outcome.detail;
            report.time_reached = outcome.time_reached;
            report.steps = outcome.steps;
            report.rejected = outcome.rejected;
            report.r#final = outcome.bounds.map(|b| {
                request.states.iter().cloned().zip(b.iter().map(|v| (v.lo, v.hi))).collect()
            });
        }
    }
    serde_json::to_string(&report).map_err(|e| e.to_string())
}

/// Rigorous enclosure of the final state of an explicit first-order ODE system.
#[pyfunction]
pub fn py_enclose_flow(py: Python<'_>, request_json: &str) -> PyResult<String> {
    py.allow_threads(|| enclose_flow_json(request_json)).map_err(PyValueError::new_err)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symbol(name: &str) -> CselExpr { CselExpr::Symbol { name: name.into() } }
    fn number(value: f64) -> CselExpr { CselExpr::Literal { value } }
    fn binary(op: &str, a: CselExpr, b: CselExpr) -> CselExpr {
        CselExpr::Binary { op: op.into(), left: Box::new(a), right: Box::new(b) }
    }
    fn call(func: &str, a: CselExpr) -> CselExpr { CselExpr::Call { func: func.into(), args: vec![a] } }

    fn run(states: &[&str], rhs: Vec<CselExpr>, initial: &[f64], horizon: f64) -> Outcome {
        let names: Vec<String> = states.iter().map(|s| s.to_string()).collect();
        let tape = match Tape::build(&rhs, &names, &HashMap::new(), Some("t")) {
            Ok(tape) => tape,
            Err(_) => panic!("tape"),
        };
        let initial: Vec<Iv> = initial.iter().map(|v| Iv::point(*v)).collect();
        let options = Options { order: 10, tolerance: 1e-14, max_steps: 100_000, budget: Duration::from_secs(60) };
        enclose_final(&tape, &initial, 0.0, Iv::point(horizon), &options)
    }

    fn assert_contains(outcome: &Outcome, exact: &[f64], limit: f64) {
        assert_eq!(outcome.status, ENCLOSED, "{}", outcome.detail);
        for (bound, value) in outcome.bounds.as_ref().unwrap().iter().zip(exact) {
            assert!(bound.lo <= *value && *value <= bound.hi, "{value} outside [{}, {}]", bound.lo, bound.hi);
            assert!(width(*bound) <= limit, "width {} above {limit}", width(*bound));
        }
    }

    #[test]
    fn trigonometry_contains_the_library_values() {
        for i in -800..=800 {
            let v = i as f64 * 0.01;
            let (s, c) = sin_cos_point(v);
            assert!(s.lo <= v.sin() && v.sin() <= s.hi && width(s) < 1e-14, "sin {v}");
            assert!(c.lo <= v.cos() && v.cos() <= c.hi && width(c) < 1e-14, "cos {v}");
        }
        let (s, c) = sin_cos_iv(Iv { lo: 1.0, hi: 4.0 });
        assert!(s.hi == 1.0 && s.lo <= 4.0_f64.sin() && c.lo == -1.0 && c.hi >= 1.0_f64.cos());
        for v in [9.0_f64, -250.5, 1000.25, 65537.75, 1_048_000.5] {
            let (s, c) = sin_cos_iv(Iv::point(v));
            assert!(s.lo <= v.sin() && v.sin() <= s.hi && width(s) < 1e-9, "sin {v}");
            assert!(c.lo <= v.cos() && v.cos() <= c.hi && width(c) < 1e-9, "cos {v}");
        }
        assert_eq!(sin_cos_iv(Iv::point(2.0e6)).0.lo, -1.0);
    }

    #[test]
    fn linear_decay_and_harmonic_oscillator() {
        let decay = run(&["x"], vec![CselExpr::Unary { op: "-".into(), arg: Box::new(symbol("x")) }], &[1.0], 3.0);
        assert_contains(&decay, &[(-3.0_f64).exp()], 1e-11);
        let oscillator = run(&["x", "v"],
            vec![symbol("v"), CselExpr::Unary { op: "-".into(), arg: Box::new(symbol("x")) }], &[1.0, 0.0], 6.0);
        assert_contains(&oscillator, &[6.0_f64.cos(), -(6.0_f64.sin())], 1e-9);
    }

    #[test]
    fn time_dependent_and_non_polynomial_right_hand_sides() {
        let forced = run(&["x"], vec![binary("-", call("sin", symbol("t")), symbol("x"))], &[0.0], 5.0);
        let exact = 0.5 * (5.0_f64.sin() - 5.0_f64.cos()) + 0.5 * (-5.0_f64).exp();
        assert_contains(&forced, &[exact], 1e-10);
        let root = run(&["x"], vec![call("sqrt", symbol("x"))], &[4.0], 2.0);
        assert_contains(&root, &[9.0], 1e-10);
        let inverse = run(&["x"], vec![binary("/", number(1.0), symbol("x"))], &[3.0], 8.0);
        assert_contains(&inverse, &[5.0], 1e-10);
    }

    #[test]
    fn failures_are_typed_and_carry_no_bounds() {
        let blow_up = run(&["x"], vec![binary("^", symbol("x"), number(2.0))], &[1.0], 2.0);
        assert!(blow_up.status == STEP_UNDERFLOW || blow_up.status == BUDGET_EXHAUSTED, "{}", blow_up.status);
        assert!(blow_up.bounds.is_none() && blow_up.time_reached < 1.0);
        let leaves_domain = run(&["x", "y"], vec![number(-1.0), call("log", symbol("x"))], &[1.0, 0.0], 2.0);
        assert_eq!(leaves_domain.status, DOMAIN_UNPROVEN, "{}", leaves_domain.detail);
        assert!(leaves_domain.bounds.is_none() && leaves_domain.time_reached < 1.0);
        let request = r#"{"states":["x"],"rhs":[{"kind":"call","func":"abs","args":[{"kind":"symbol","name":"x"}]}],"initial":["1"],"horizon":"1"}"#;
        let report = enclose_flow_json(request).unwrap();
        assert!(report.contains(UNSUPPORTED_OPERATOR) && !report.contains("\"final\""));
    }
}
