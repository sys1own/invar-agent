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
//! 3. The set at a step point is `{c + C r0 + y}` with the errors `y` in a rotated frame (`set`).
//! 4. Over the whole step, `reduce` evaluates scalar reductions from the same Taylor form.
//!
//! A ranged parameter is a dimension of the set with a zero derivative, so one run holds for every
//! value in its box. Soundness rests on the outward-rounded `IntervalF64` plus a 16 ulp libm
//! allowance. A domain, step or budget failure is a typed status without bounds; nothing is
//! clamped into a domain.

mod interval;
mod reduce;
mod request;
mod set;
mod tape;

use std::time::{Duration, Instant};

use crate::adjoint::{next_up_compat, IntervalF64 as Iv};
use interval::*;
use set::StateSet;
use tape::{Dual, Tape};

pub use request::py_enclose_flow;

pub const ENCLOSED: &str = "ENCLOSED";
pub const UNSUPPORTED_OPERATOR: &str = "ENCLOSURE_UNSUPPORTED_OPERATOR";
pub const DOMAIN_UNPROVEN: &str = "ENCLOSURE_DOMAIN_UNPROVEN";
pub const STEP_UNDERFLOW: &str = "ENCLOSURE_STEP_UNDERFLOW";
pub const BUDGET_EXHAUSTED: &str = "ENCLOSURE_BUDGET_EXHAUSTED";
pub const EVENT_PROVEN_ABSENT: &str = "EVENT_PROVEN_ABSENT";
pub const EVENT_UNDECIDED: &str = "EVENT_UNDECIDED";
pub const CROSSINGS_UNRESOLVED: &str = "ENCLOSURE_CROSSINGS_UNRESOLVED";

const LONGEST_CHANGE: f64 = 0.25;

struct Options {
    order: usize,
    tolerance: f64,
    max_steps: usize,
    budget: Duration,
    /// Shortest step, apart from the one that ends a segment.
    floor: f64,
}

/// Counters shared by the segments of one run.
struct Progress {
    started: Instant,
    steps: usize,
    rejected: usize,
    time: f64,
    /// Share of the coefficient-based step estimate that has recently been accepted.
    trust: f64,
}

impl Progress {
    fn new(started: Instant, time: f64) -> Self { Progress { started, steps: 0, rejected: 0, time, trust: 1.0 } }
}

#[derive(Debug)]
struct Failure {
    status: &'static str,
    detail: String,
}

impl Failure {
    fn new(status: &'static str, detail: &str) -> Self { Failure { status, detail: detail.to_string() } }

    fn from(cause: Stop) -> Self {
        match cause {
            Stop::Domain(reason) => Failure::new(DOMAIN_UNPROVEN, reason),
            Stop::Overflow => Failure::new(STEP_UNDERFLOW, "enclosure exceeds the binary64 range"),
        }
    }
}

/// Everything known about one accepted step.
struct StepView<'a> {
    order: usize,
    /// The set at the start of the step.
    set: &'a StateSet,
    /// The instant at which the step starts, and the times it covers.
    now: Iv,
    span: Iv,
    step: Iv,
    /// State series at the centre, its derivative with respect to each dimension over the hull of
    /// set and centre, and the series over the a priori box.
    centre: &'a [Vec<Iv>],
    columns: &'a [Vec<Vec<Dual>>],
    enclosure: &'a [Vec<Iv>],
}

fn power_up(base: f64, exponent: usize) -> f64 {
    (0..exponent).fold(1.0, |p, _| next_up_compat(p * base))
}

/// Returns the state series over a box `W` that satisfies the strict high-order inclusion. The
/// dimensions from `dynamic` on are parameters: they are constant and need no room to move.
fn a_priori(tape: &Tape, z: &[Iv], dynamic: usize, over_z: &[Vec<Iv>], time: Iv, h: f64, order: usize)
            -> Result<Option<Vec<Vec<Iv>>>, Stop> {
    let powers: Vec<Iv> = (0..=order).map(|k| Iv { lo: 0.0, hi: power_up(h, k) }).collect();
    let lower: Vec<Iv> = (0..z.len()).map(|i| (1..order).fold(z[i], |s, k| add(s, mul(powers[k], over_z[i][k])))).collect();
    // For the box `w`: the series on `w`, the term `[0,h^order] x^[order](w)` and the image.
    let evaluate = |w: &[Iv]| -> Result<(Vec<Vec<Iv>>, Vec<Iv>, Vec<Iv>), Stop> {
        let x = tape.expand::<Iv>(w, time, order)?;
        let term: Vec<Iv> = x.iter().map(|row| mul(powers[order], row[order])).collect();
        let image = (0..z.len()).map(|i| add(lower[i], term[i])).collect();
        Ok((x, term, image))
    };
    let inflate = |y: Iv, term: Iv| {
        let pad = 0.5 * magnitude(term) + 0.05 * width(y) + 1e-15 * magnitude(y) + 1e-300;
        rounded(y.lo - pad, y.hi + pad, 1)
    };
    let start: Vec<Iv> = (0..z.len()).map(|i| if i < dynamic { lower[i] } else { z[i] }).collect();
    let (_, term, image) = evaluate(&start)?;
    let mut w: Vec<Iv> = (0..z.len()).map(|i| if i < dynamic { inflate(image[i], term[i]) } else { z[i] }).collect();
    for _ in 0..4 {
        if w.iter().any(|v| !finite(*v)) { return Err(Stop::Overflow); }
        let (x, term, image) = evaluate(&w)?;
        let inside: Vec<bool> = (0..z.len())
            .map(|i| i >= dynamic || (image[i].lo > w[i].lo && image[i].hi < w[i].hi)).collect();
        if inside.iter().all(|ok| *ok) { return Ok(Some(x)); }
        // Widen only what failed: widening the rest can keep a sensitive remainder ahead of the box.
        w = (0..z.len()).map(|i| if inside[i] { w[i] } else { inflate(hull(image[i], w[i]), term[i]) }).collect();
    }
    Ok(None)
}

/// Over a wide set the powers of the step are applied to interval derivatives independently, which
/// overestimates quickly on long steps. Such a step is limited to a moderate change of the Jacobian,
/// measured by a quantity that does not depend on the scales of the states.
fn overlong(jacobian: &[Vec<Iv>], z: &[Iv], centre: &[f64], tolerance: f64) -> bool {
    let n = z.len();
    let spread = (0..n).any(|i| {
        let excess: f64 = (0..n).map(|j| width(jacobian[i][j]) * width(z[j])).sum();
        excess > 1e4 * tolerance * (1.0 + centre[i].abs())
    });
    if !spread { return false; }
    let change = |i: usize, j: usize| (mid(jacobian[i][j]) - if i == j { 1.0 } else { 0.0 }).abs();
    (0..n).any(|i| (0..n).any(|j| (change(i, j) * change(j, i)).sqrt() > LONGEST_CHANGE))
}

/// Advance the set from the instant `start` through a segment of the given length, on which the
/// right-hand side is the tape. `observe` sees every accepted step.
fn integrate(set: &mut StateSet, tape: &Tape, start: Iv, length: Iv, options: &Options,
             progress: &mut Progress, observe: &mut dyn FnMut(&StepView)) -> Result<(), Failure> {
    let (n, dynamic, order) = (set.size(), set.dynamic(), options.order);
    let mut offset = 0.0_f64;
    let mut previous: Option<f64> = None;
    loop {
        if progress.steps >= options.max_steps { return Err(Failure::new(BUDGET_EXHAUSTED, "step budget exhausted")); }
        let spent = |progress: &Progress| progress.started.elapsed() >= options.budget;
        if spent(progress) { return Err(Failure::new(BUDGET_EXHAUSTED, "time budget exhausted")); }
        let z = set.bounds();
        if z.iter().any(|v| !finite(*v)) { return Err(Failure::new(STEP_UNDERFLOW, "state enclosure is unbounded")); }
        let centre: Vec<Iv> = set.c.iter().map(|c| Iv::point(*c)).collect();
        let around: Vec<Iv> = (0..n).map(|i| hull(z[i], centre[i])).collect();
        let now = shifted(start, offset);
        // None of these depends on the step length, so a failure here cannot be stepped around.
        let over_z = tape.expand::<Iv>(&z, now, order).map_err(Failure::from)?;
        let at_centre = tape.expand::<Iv>(&centre, now, order).map_err(Failure::from)?;
        let mut columns = Vec::with_capacity(n);
        for j in 0..n {
            let seeded: Vec<Dual> = (0..n)
                .map(|i| Dual { v: around[i], d: if i == j { Iv::point(1.0) } else { ZERO } })
                .collect();
            columns.push(tape.expand::<Dual>(&seeded, now, order - 1).map_err(Failure::from)?);
        }

        let remaining = length.lo - offset;
        let mut estimate = f64::INFINITY;
        for (i, row) in at_centre.iter().enumerate().take(dynamic) {
            let scale = options.tolerance * (1.0 + set.c[i].abs());
            for p in [order - 1, order] {
                let size = magnitude(row[p]);
                if size > 0.0 { estimate = estimate.min(0.9 * (scale / size).powf(1.0 / p as f64)); }
            }
        }
        let mut h = remaining.min(estimate * progress.trust);
        if let Some(last) = previous { h = h.min(2.0 * last); }
        // The minimum length is always attempted, so that its failure names the cause.
        h = h.max(options.floor.min(remaining));

        let mut cause: Option<Stop> = None;
        let mut retried = false;
        loop {
            if spent(progress) { return Err(Failure::new(BUDGET_EXHAUSTED, "time budget exhausted")); }
            let last = h >= 0.99 * remaining;
            if !last && !(h >= options.floor) {
                return Err(cause.map(Failure::from)
                    .unwrap_or_else(|| Failure::new(STEP_UNDERFLOW, "no admissible step above the minimum length")));
            }
            let next_offset = if last { length.lo } else { offset + h };
            let step = if last {
                Iv { lo: difference(length.lo, offset).lo.max(0.0), hi: difference(length.hi, offset).hi }
            } else {
                difference(next_offset, offset)
            };
            let span = hull(now, add(now, step));
            let enclosure = match a_priori(tape, &z, dynamic, &over_z, span, step.hi, order) {
                Ok(Some(x)) => x,
                outcome => {
                    progress.rejected += 1;
                    cause = outcome.err();
                    if h < options.floor {
                        return Err(cause.map(Failure::from)
                            .unwrap_or_else(|| Failure::new(STEP_UNDERFLOW, "no a priori box at the minimum length")));
                    }
                    (h, retried) = (0.5 * step.hi, true);
                    continue;
                }
            };
            let step_power = (0..order).fold(Iv::point(1.0), |p, _| mul(p, step));
            let remainder: Vec<Iv> = enclosure.iter().map(|row| mul(step_power, row[order])).collect();
            // Keep the truncation error small against the requested tolerance and the set width.
            let excess = (0..dynamic).map(|i| {
                let allowed = (10.0 * options.tolerance * (1.0 + set.c[i].abs())).max(1e-2 * width(z[i]));
                width(remainder[i]) / allowed
            }).fold(0.0_f64, f64::max);
            if excess > 1.0 && 0.5 * step.hi >= options.floor {
                progress.rejected += 1;
                cause = None;
                (h, retried) = (step.hi * (0.9 * excess.powf(-1.0 / order as f64)).clamp(0.1, 0.9), true);
                continue;
            }
            let image: Vec<Iv> = (0..n).map(|i| add(horner(&at_centre[i][..order], step), remainder[i])).collect();
            let jacobian: Vec<Vec<Iv>> = (0..n).map(|i| (0..n).map(|j| {
                let derivative: Vec<Iv> = columns[j][i].iter().map(|v| v.d).collect();
                horner(&derivative, step)
            }).collect()).collect();
            if overlong(&jacobian, &z, &set.c, options.tolerance) && 0.5 * step.hi >= options.floor {
                progress.rejected += 1;
                cause = None;
                (h, retried) = (0.5 * step.hi, true);
                continue;
            }
            let next = set.advance(&image, &jacobian);
            if next.bounds().iter().any(|v| !finite(*v)) {
                progress.rejected += 1;
                cause = Some(Stop::Overflow);
                if h < options.floor { return Err(Failure::from(Stop::Overflow)); }
                (h, retried) = (0.5 * step.hi, true);
                continue;
            }
            progress.trust = if retried && estimate.is_finite() {
                (step.hi / estimate).clamp(0.05, 1.0)
            } else {
                (progress.trust * 1.25).min(1.0)
            };
            observe(&StepView { order, set, now, span, step, centre: &at_centre, columns: &columns,
                                enclosure: &enclosure });
            *set = next;
            offset = next_offset;
            progress.steps += 1;
            progress.time = shifted(start, offset).lo;
            previous = Some(step.hi);
            if last { return Ok(()); }
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::request::enclose_flow_json;
    use crate::holographic_hin::CselExpr;
    use std::collections::HashMap;

    fn symbol(name: &str) -> CselExpr { CselExpr::Symbol { name: name.into() } }
    fn number(value: f64) -> CselExpr { CselExpr::Literal { value } }
    fn binary(op: &str, a: CselExpr, b: CselExpr) -> CselExpr {
        CselExpr::Binary { op: op.into(), left: Box::new(a), right: Box::new(b) }
    }
    fn call(func: &str, a: CselExpr) -> CselExpr { CselExpr::Call { func: func.into(), args: vec![a] } }

    struct Outcome {
        status: &'static str,
        detail: String,
        bounds: Option<Vec<Iv>>,
        time_reached: f64,
    }

    fn run(states: &[&str], rhs: Vec<CselExpr>, initial: &[f64], horizon: f64) -> Outcome {
        let names: Vec<String> = states.iter().map(|s| s.to_string()).collect();
        let tape = match Tape::build(&rhs, &names, &HashMap::new(), Some("t")) {
            Ok(tape) => tape,
            Err(_) => panic!("tape"),
        };
        let initial: Vec<Iv> = initial.iter().map(|v| Iv::point(*v)).collect();
        let options = Options { order: 10, tolerance: 1e-14, max_steps: 100_000, budget: Duration::from_secs(60),
                                floor: horizon * 1e-12 };
        let mut progress = Progress::new(Instant::now(), 0.0);
        let mut set = StateSet::new(&initial, initial.len());
        match integrate(&mut set, &tape, Iv::point(0.0), Iv::point(horizon), &options, &mut progress, &mut |_| {}) {
            Ok(()) => Outcome { status: ENCLOSED, detail: String::new(), bounds: Some(set.bounds()),
                                time_reached: progress.time },
            Err(f) => Outcome { status: f.status, detail: f.detail, bounds: None, time_reached: progress.time },
        }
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

    fn crossings(level: f64, horizon: f64) -> serde_json::Value {
        let request = format!(r#"{{"states":["x","v"],"rhs":[{{"kind":"symbol","name":"v"}},{{"kind":"unary","op":"-","arg":{{"kind":"symbol","name":"x"}}}}],
            "initial":["1","0"],"horizon":"{horizon}","queries":[{{"id":"c","op":"crossings","body":{{"kind":"binary","op":"-",
            "left":{{"kind":"symbol","name":"x"}},"right":{{"kind":"literal","value":{level}}}}}}}]}}"#);
        serde_json::from_str(&request::enclose_flow_json(&request).unwrap()).unwrap()
    }

    #[test]
    fn crossings_of_an_oscillation_are_isolated_in_order() {
        let report = crossings(0.3, 20.0);
        let answer = &report["queries"]["c"];
        assert_eq!(answer["status"], ENCLOSED, "{answer}");
        let events: Vec<(f64, f64, f64)> = serde_json::from_value(answer["events"].clone()).unwrap();
        let base = 0.3_f64.acos();
        let mut exact = Vec::new();
        for k in 0..4 {
            let turn = 2.0 * std::f64::consts::PI * k as f64;
            exact.push((-1.0, turn + base)); // x falls through the level
            exact.push((1.0, turn + 2.0 * std::f64::consts::PI - base));
        }
        exact.retain(|(_, t)| *t < 20.0);
        assert_eq!(events.len(), exact.len(), "{events:?}");
        for ((direction, lo, hi), (want, at)) in events.iter().zip(&exact) {
            assert!(direction == want && *lo <= *at && *at <= *hi && hi - lo < 1e-7, "{direction} [{lo}, {hi}] vs {at}");
        }
    }

    #[test]
    fn a_graze_or_a_start_on_the_level_leaves_the_crossings_unresolved() {
        for level in [1.0, -1.0] {
            let answer = &crossings(level, 7.0)["queries"]["c"];
            assert_eq!(answer["status"], CROSSINGS_UNRESOLVED, "level {level}: {answer}");
            assert!(answer.get("events").is_none());
        }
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
