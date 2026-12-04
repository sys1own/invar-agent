use std::collections::HashMap;
use std::f64::consts::LN_10;

use super::interval::*;
use crate::adjoint::IntervalF64 as Iv;
use crate::holographic_hin::CselExpr;

const MAX_NODES: usize = 8192;
const MAX_INTEGER_POWER: f64 = 64.0;

// ---------------------------------------------------------------------------
// Taylor coefficients over intervals, optionally with one directional derivative
// ---------------------------------------------------------------------------

pub(super) trait Scalar: Copy {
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
pub(super) struct Dual { pub(super) v: Iv, pub(super) d: Iv }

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
pub(super) struct Tape { nodes: Vec<Node>, outputs: Vec<usize> }

pub(super) enum BuildError {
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
    pub(super) fn build(rhs: &[CselExpr], states: &[String], constants: &HashMap<String, Iv>,
                 time: Option<&str>) -> Result<Tape, BuildError> {
        let mut builder = Builder { nodes: Vec::new(), states, constants, time };
        let outputs = rhs.iter().map(|e| builder.compile(e)).collect::<Result<_, _>>()?;
        Ok(Tape { nodes: builder.nodes, outputs })
    }

    /// Coefficient `k` of every node, given the lower ones and the state series up to `k`.
    fn row<S: Scalar>(&self, k: usize, c: &mut [S], stride: usize, states: &[Vec<S>], time: Iv)
                      -> Result<(), Stop> {
        let zero = S::lift(ZERO);
        for (index, node) in self.nodes.iter().enumerate() {
            let at = |n: usize, j: usize| c[n * stride + j];
            let value = match *node {
                Node::Constant(v) => if k == 0 { S::lift(v) } else { zero },
                Node::State(i) => states[i][k],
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
        Ok(())
    }

    /// Taylor coefficients `x[i][0..=order]` of the solution through `initial` at time `time`.
    /// The tape outputs are the right-hand sides of the states.
    pub(super) fn expand<S: Scalar>(&self, initial: &[S], time: Iv, order: usize)
                                    -> Result<Vec<Vec<S>>, Stop> {
        let mut c = vec![S::lift(ZERO); self.nodes.len() * order];
        let mut x: Vec<Vec<S>> = initial.iter().map(|v| {
            let mut row = Vec::with_capacity(order + 1);
            row.push(*v);
            row
        }).collect();
        for k in 0..order {
            self.row(k, &mut c, order, &x, time)?;
            for (i, &output) in self.outputs.iter().enumerate() {
                let next = c[output * order + k].over(k + 1);
                if !finite(next.value()) { return Err(Stop::Overflow); }
                x[i].push(next);
            }
        }
        Ok(x)
    }

    /// Coefficients `0..order` of every output along a known state series of at least that length.
    pub(super) fn along<S: Scalar>(&self, states: &[Vec<S>], time: Iv, order: usize)
                                   -> Result<Vec<Vec<S>>, Stop> {
        let mut c = vec![S::lift(ZERO); self.nodes.len() * order];
        for k in 0..order { self.row(k, &mut c, order, states, time)?; }
        self.outputs.iter().map(|&output| {
            let row = c[output * order..(output + 1) * order].to_vec();
            if row.iter().all(|v| finite(v.value())) { Ok(row) } else { Err(Stop::Overflow) }
        }).collect()
    }
}
