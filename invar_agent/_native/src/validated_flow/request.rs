//! The JSON boundary: reads a flow problem, cuts the horizon at every breakpoint and query
//! instant, integrates segment by segment and reports the reductions.
//!
//! Instants are read as exact rationals. An instant that binary64 cannot hold is carried as an
//! enclosure, and the state at the end of a segment covers every time inside it.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::{Duration, Instant};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};

use super::interval::*;
use super::reduce::{observe, Along, Crossings, Event, EventOutcome, Peak};
use super::set::StateSet;
use super::tape::{BuildError, Tape};
use super::{integrate, Failure, Options, Progress, StepView, BUDGET_EXHAUSTED, CROSSINGS_UNRESOLVED, DOMAIN_UNPROVEN, ENCLOSED,
            EVENT_PROVEN_ABSENT, EVENT_UNDECIDED, STEP_UNDERFLOW, UNSUPPORTED_OPERATOR};
use crate::adjoint::{next_up_compat, IntervalF64 as Iv};
use crate::holographic_hin::CselExpr;

const MAX_STATES: usize = 32;
const MAX_BOXED_PARAMETERS: usize = 8;
const MAX_INTEGRALS: usize = 8;
const MAX_QUERIES: usize = 16;
const MAX_INSTANTS: usize = 256;

/// A value, or the two ends of a box of values.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Quantity {
    Value(String),
    Box([String; 2]),
}

impl Quantity {
    fn enclosure(&self) -> Result<Iv, String> {
        match self {
            Quantity::Value(v) => number(v),
            Quantity::Box([low, high]) => {
                let (a, b) = (number(low)?, number(high)?);
                if !(a.lo <= b.hi) { return Err(format!("empty box: [{low}, {high}]")); }
                Ok(hull(a, b))
            }
        }
    }

    /// Whether the quantity ranges over a box, which then becomes a dimension of the set.
    fn ranged(&self) -> bool { matches!(self, Quantity::Box([low, high]) if low.trim() != high.trim()) }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Segment {
    t_start: String,
    t_end: String,
    values: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Op { Max, Min, PeakAbs, Final, Point, Integral, FirstTime, Crossings, Period }

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    id: String,
    op: Op,
    /// The reduced expression; for `first_time` the margin whose first positive instant is sought, for
    /// `crossings` the margin whose every change of sign is sought.
    body: CselExpr,
    #[serde(default)]
    t_start: Option<String>,
    #[serde(default)]
    t_end: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    states: Vec<String>,
    rhs: Vec<CselExpr>,
    initial: Vec<Quantity>,
    #[serde(default)]
    parameters: BTreeMap<String, Quantity>,
    #[serde(default)]
    time_symbol: Option<String>,
    #[serde(default = "default_t0")]
    t0: String,
    horizon: String,
    /// Piecewise-constant inputs; the segments cover `[t0, horizon]` without gaps.
    #[serde(default)]
    forcing: Vec<Segment>,
    #[serde(default)]
    queries: Vec<Query>,
    #[serde(default = "default_order")]
    order: usize,
    #[serde(default = "default_tolerance")]
    tolerance: f64,
    #[serde(default = "default_max_steps")]
    max_steps: usize,
    #[serde(default = "default_budget_ms")]
    time_budget_ms: u64,
}

fn default_t0() -> String { "0".into() }
fn default_order() -> usize { 20 }
fn default_tolerance() -> f64 { 1e-14 }
fn default_max_steps() -> usize { 100_000 }
fn default_budget_ms() -> u64 { 30_000 }

#[derive(Debug, Clone, Serialize)]
struct Answer {
    status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    value: Option<(f64, f64)>,
    /// For an undecided event: the margin is proven negative before this instant.
    #[serde(skip_serializing_if = "Option::is_none")]
    lower: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    detail: Option<String>,
    /// For `crossings`: direction, earliest and latest instant of each change of sign.
    #[serde(skip_serializing_if = "Option::is_none")]
    events: Option<Vec<(f64, f64, f64)>>,
}

impl Answer {
    fn value(v: Iv) -> Answer {
        if !finite(v) { return Answer::refused(STEP_UNDERFLOW, "enclosure exceeds the binary64 range"); }
        Answer { status: ENCLOSED, value: Some((v.lo, v.hi)), lower: None, detail: None, events: None }
    }

    fn refused(status: &'static str, detail: &str) -> Answer {
        Answer { status, value: None, lower: None, detail: Some(detail.to_string()), events: None }
    }

    fn event(outcome: EventOutcome) -> Answer {
        match outcome {
            EventOutcome::Between(lo, hi) => Answer::value(Iv { lo, hi }),
            EventOutcome::Absent => Answer { status: EVENT_PROVEN_ABSENT, value: None, lower: None, detail: None, events: None },
            EventOutcome::Undecided(lower) => Answer { status: EVENT_UNDECIDED, value: None, lower: Some(lower), detail: None, events: None },
        }
    }

    fn crossings(found: &Crossings) -> Answer {
        match found.unresolved {
            Some(reason) => Answer::refused(CROSSINGS_UNRESOLVED, reason),
            None => Answer { status: ENCLOSED, value: None, lower: None, detail: None, events: Some(found.found.clone()) },
        }
    }

    fn stopped(cause: Stop) -> Answer {
        match cause {
            Stop::Domain(reason) => Answer::refused(DOMAIN_UNPROVEN, reason),
            Stop::Overflow => Answer::refused(STEP_UNDERFLOW, "enclosure exceeds the binary64 range"),
        }
    }
}

#[derive(Debug, Serialize)]
struct Report {
    status: &'static str,
    detail: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    r#final: Option<BTreeMap<String, (f64, f64)>>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    queries: BTreeMap<String, Answer>,
    time_reached: f64,
    steps: usize,
    rejected: usize,
    order: usize,
}

enum Reduction {
    /// Evaluation of the body at one instant.
    Instant,
    Peak(Peak),
    Event(Event),
    Crossings(Crossings),
    /// The accumulator with this index among the integrals.
    Integral(usize),
}

/// A query between the instants with indices `from` and `to`.
struct Task {
    op: Op,
    from: usize,
    to: usize,
    reduction: Reduction,
    body: Option<Tape>,
    answer: Option<Answer>,
}

impl Task {
    fn peak_answer(op: Op, v: Iv) -> Answer {
        Answer::value(if op == Op::Min { neg(v) } else { v })
    }

    /// Called when the set stands at instant `index`.
    fn arrive(&mut self, index: usize, time: Iv, set: &StateSet, states: usize) {
        if self.answer.is_some() || self.to != index { return; }
        let op = self.op;
        self.answer = Some(match &mut self.reduction {
            Reduction::Integral(slot) => {
                Answer::value(if self.from == self.to { ZERO } else { set.bounds()[states + *slot] })
            }
            Reduction::Instant => match observe(self.body.as_ref().expect("body"), set, time) {
                Ok(v) => Answer::value(v),
                Err(cause) => Answer::stopped(cause),
            },
            Reduction::Peak(peak) => {
                if self.from < self.to {
                    Task::peak_answer(op, peak.result())
                } else {
                    match observe(self.body.as_ref().expect("body"), set, time) {
                        Ok(v) => { peak.instant(v); Task::peak_answer(op, peak.result()) }
                        Err(cause) => Answer::stopped(cause),
                    }
                }
            }
            Reduction::Crossings(found) => match self.from < self.to {
                true => { found.finish(); Answer::crossings(found) }
                false => Answer::refused(CROSSINGS_UNRESOLVED, "a window of one instant has no crossings"),
            },
            Reduction::Event(event) => {
                if self.from < self.to {
                    Answer::event(event.outcome())
                } else {
                    match observe(self.body.as_ref().expect("body"), set, time) {
                        Ok(v) => { event.instant(v, time); Answer::event(event.outcome()) }
                        Err(cause) => Answer::stopped(cause),
                    }
                }
            }
        });
    }

    /// Called for every accepted step of the segment that starts at instant `segment`.
    fn follow(&mut self, segment: usize, view: &StepView) {
        if self.answer.is_some() || segment < self.from || segment >= self.to { return; }
        let wanted = match &self.reduction {
            Reduction::Peak(_) => true,
            Reduction::Event(event) => !event.found(),
            Reduction::Crossings(found) => found.unresolved.is_none(),
            _ => false,
        };
        if !wanted { return; }
        match Along::new(self.body.as_ref().expect("body"), view) {
            Err(cause) => self.answer = Some(Answer::stopped(cause)),
            Ok(g) => match &mut self.reduction {
                Reduction::Peak(peak) => peak.step(&g, view.step),
                Reduction::Event(event) => event.step(&g, view.now, view.step),
                Reduction::Crossings(found) => found.step(&g, view.now, view.step),
                _ => {}
            },
        }
    }

    /// The answer of a query the integration did not reach to its end.
    fn abandon(&mut self, failure: &Failure) {
        if self.answer.is_some() { return; }
        self.answer = Some(match &self.reduction {
            // An instant already proven stays proven, whatever happens later.
            Reduction::Event(event) if event.found() => Answer::event(event.outcome()),
            _ => Answer::refused(failure.status, &failure.detail),
        });
    }
}

fn reads<'a>(expr: &CselExpr, names: &'a HashSet<String>) -> Option<&'a String> {
    let mut counts = HashMap::new();
    expr.collect_symbols(&mut counts);
    names.iter().find(|n| counts.contains_key(n.as_str()))
}

fn instant(raw: &str) -> Result<Exact, String> { Exact::parse(raw) }

/// Sorted distinct instants whose enclosures do not touch.
fn timeline(mut instants: Vec<Exact>) -> Result<Vec<Exact>, String> {
    let mut failure = None;
    instants.sort_by(|a, b| a.compare(*b).unwrap_or_else(|e| { failure = Some(e); Ordering::Equal }));
    if let Some(e) = failure { return Err(e); }
    instants.dedup();
    if instants.len() > MAX_INSTANTS { return Err("too many breakpoints and query instants".into()); }
    if instants.windows(2).any(|w| !(w[0].interval().hi < w[1].interval().lo)) {
        return Err("distinct instants are closer than binary64 resolves".into());
    }
    Ok(instants)
}

pub(super) fn enclose_flow_json(request_json: &str) -> Result<String, String> {
    let started = Instant::now();
    let request: Request = serde_json::from_str(request_json).map_err(|e| e.to_string())?;
    let n = request.states.len();
    if n == 0 || n > MAX_STATES || request.rhs.len() != n || request.initial.len() != n {
        return Err("states, rhs and initial must have the same length between 1 and 32".into());
    }
    if !(2..=30).contains(&request.order) { return Err("order must lie in 2..=30".into()); }
    if !(request.tolerance > 0.0 && request.tolerance < 1.0) { return Err("tolerance must lie in (0, 1)".into()); }
    if request.queries.len() > MAX_QUERIES { return Err("too many queries".into()); }

    // Instants.
    let t0 = instant(&request.t0)?;
    let horizon = instant(&request.horizon)?;
    if horizon.compare(t0)? != Ordering::Greater { return Err("horizon must lie after t0".into()); }
    let mut instants = vec![t0, horizon];
    let mut forced: HashSet<String> = HashSet::new();
    let mut segments: Vec<(Exact, Exact, &Segment)> = Vec::new();
    for segment in &request.forcing {
        let (start, end) = (instant(&segment.t_start)?, instant(&segment.t_end)?);
        let expected = segments.last().map(|s| s.1).unwrap_or(t0);
        if start.compare(expected)? != Ordering::Equal || end.compare(start)? != Ordering::Greater {
            return Err("forcing segments must be contiguous from t0".into());
        }
        let names: HashSet<String> = segment.values.keys().cloned().collect();
        if names.is_empty() || (!segments.is_empty() && names != forced) {
            return Err("every forcing segment must bind the same symbols".into());
        }
        forced = names;
        instants.extend([start, end]);
        segments.push((start, end, segment));
    }
    if let Some(last) = segments.last() {
        if last.1.compare(horizon)? != Ordering::Equal { return Err("forcing segments must end at the horizon".into()); }
    }
    let mut windows = Vec::new();
    let mut ids = HashSet::new();
    for query in &request.queries {
        if !ids.insert(query.id.as_str()) { return Err(format!("query id used twice: {}", query.id)); }
        let start = query.t_start.as_deref().map(instant).transpose()?;
        let end = query.t_end.as_deref().map(instant).transpose()?;
        let (from, to) = match query.op {
            Op::Point => {
                let at = start.ok_or("a point query needs t_start")?;
                (at, at)
            }
            Op::Final => { let at = end.unwrap_or(horizon); (at, at) }
            _ => (start.unwrap_or(t0), end.unwrap_or(horizon)),
        };
        if from.compare(t0)? == Ordering::Less || to.compare(horizon)? == Ordering::Greater
            || to.compare(from)? == Ordering::Less {
            return Err(format!("query window outside the horizon: {}", query.id));
        }
        instants.extend([from, to]);
        windows.push((from, to));
    }
    let instants = timeline(instants)?;
    let position = |x: Exact| instants.iter().position(|y| *y == x).expect("listed instant");

    // Symbols.
    let mut names = HashSet::new();
    for name in request.states.iter().chain(request.parameters.keys()).chain(forced.iter())
        .chain(request.time_symbol.iter()) {
        if name.is_empty() || name.starts_with('\u{0}') || !names.insert(name.as_str()) {
            return Err(format!("symbol bound twice or reserved: {name}"));
        }
    }
    let integrals = request.queries.iter().filter(|q| q.op == Op::Integral).count();
    let boxed: Vec<&String> = request.parameters.iter().filter(|(_, v)| v.ranged()).map(|(k, _)| k).collect();
    if integrals > MAX_INTEGRALS { return Err("too many integral queries".into()); }
    if boxed.len() > MAX_BOXED_PARAMETERS { return Err("too many ranged parameters".into()); }
    let mut variables = request.states.clone();
    variables.extend((0..integrals).map(|i| format!("\u{0}integral{i}")));
    variables.extend(boxed.iter().map(|s| s.to_string()));
    let dynamic = n + integrals;
    let mut constants = HashMap::new();
    for (name, value) in &request.parameters {
        if !value.ranged() { constants.insert(name.clone(), value.enclosure()?); }
    }
    let mut initial = request.initial.iter().map(Quantity::enclosure).collect::<Result<Vec<_>, _>>()?;
    initial.extend(std::iter::repeat(ZERO).take(integrals));
    for name in &boxed { initial.push(request.parameters[name.as_str()].enclosure()?); }

    let with_inputs = |index: usize| -> Result<HashMap<String, Iv>, String> {
        let mut all = constants.clone();
        let found = segments.iter().find(|s| {
            s.0.compare(instants[index]) != Ok(Ordering::Greater) && s.1.compare(instants[index]) == Ok(Ordering::Greater)
        });
        if let Some((_, _, segment)) = found {
            for (name, value) in &segment.values { all.insert(name.clone(), number(value)?); }
        }
        Ok(all)
    };
    let time = request.time_symbol.as_deref();
    let mut report = Report { status: ENCLOSED, detail: String::new(), r#final: None, queries: BTreeMap::new(),
                              time_reached: t0.interval().lo, steps: 0, rejected: 0, order: request.order };

    // Queries.
    let mut tasks = Vec::new();
    let mut integrands: Vec<Option<(&CselExpr, usize, usize)>> = Vec::new();
    for (query, (from, to)) in request.queries.iter().zip(&windows) {
        let (from, to) = (position(*from), position(*to));
        let mut task = Task { op: query.op, from, to, reduction: Reduction::Instant, body: None, answer: None };
        task.reduction = match query.op {
            Op::Max => Reduction::Peak(Peak::new(&[1.0])),
            Op::Min => Reduction::Peak(Peak::new(&[-1.0])),
            Op::PeakAbs => Reduction::Peak(Peak::new(&[1.0, -1.0])),
            Op::FirstTime => Reduction::Event(Event::new(instants[from].interval())),
            Op::Integral => Reduction::Integral(integrands.len()),
            Op::Crossings => Reduction::Crossings(Crossings::new()),
            Op::Final | Op::Point | Op::Period => Reduction::Instant,
        };
        let refusal = if query.op == Op::Period {
            Some("a period is assembled from the crossings and the extrema of several runs".to_string())
        } else if query.op == Op::Integral {
            match Tape::build(std::slice::from_ref(&query.body), &variables, &with_inputs(0)?, time) {
                Ok(_) => None,
                Err(BuildError::Invalid(message)) => return Err(message),
                Err(BuildError::Unsupported(message)) => Some(message),
            }
        } else if let Some(name) = reads(&query.body, &forced) {
            // The value at a breakpoint would depend on the side it is read from.
            Some(format!("the scheduled input {name} may only appear in an integrand"))
        } else {
            match Tape::build(std::slice::from_ref(&query.body), &variables, &constants, time) {
                Ok(tape) => { task.body = Some(tape); None }
                Err(BuildError::Invalid(message)) => return Err(message),
                Err(BuildError::Unsupported(message)) => Some(message),
            }
        };
        if query.op == Op::Integral {
            integrands.push(if refusal.is_none() { Some((&query.body, from, to)) } else { None });
        }
        task.answer = refusal.map(|detail| Answer::refused(UNSUPPORTED_OPERATOR, &detail));
        tasks.push(task);
    }

    // Integration.
    let span = instants[instants.len() - 1].interval().hi - instants[0].interval().lo;
    let end = instants[instants.len() - 1].interval().hi.abs();
    let options = Options {
        order: request.order,
        tolerance: request.tolerance,
        max_steps: request.max_steps,
        budget: Duration::from_millis(request.time_budget_ms),
        floor: (span * 1e-12).max(8.0 * (next_up_compat(end) - end)),
    };
    let mut progress = Progress::new(started, t0.interval().lo);
    let mut set = StateSet::new(&initial, dynamic);
    let mut failure = None;
    for index in 0..instants.len() {
        let now = instants[index].interval();
        for task in &mut tasks { task.arrive(index, now, &set, n); }
        if index + 1 == instants.len() { break; }
        let inputs = with_inputs(index)?;
        let mut rhs = request.rhs.clone();
        for integrand in &integrands {
            rhs.push(match integrand {
                Some((body, from, to)) if *from <= index && index < *to => (*body).clone(),
                _ => CselExpr::Literal { value: 0.0 },
            });
        }
        rhs.extend(boxed.iter().map(|_| CselExpr::Literal { value: 0.0 }));
        let tape = match Tape::build(&rhs, &variables, &inputs, time) {
            Ok(tape) => tape,
            Err(BuildError::Invalid(message)) => return Err(message),
            Err(BuildError::Unsupported(message)) => {
                failure = Some(Failure { status: UNSUPPORTED_OPERATOR, detail: message });
                break;
            }
        };
        let length = span_between(instants[index + 1].interval(), now);
        let result = integrate(&mut set, &tape, now, length, &options, &mut progress,
                               &mut |view| for task in &mut tasks { task.follow(index, view) });
        if let Err(f) = result { failure = Some(f); break; }
        progress.time = instants[index + 1].interval().lo;
    }

    report.time_reached = progress.time;
    report.steps = progress.steps;
    report.rejected = progress.rejected;
    match &failure {
        Some(f) => {
            report.status = f.status;
            report.detail = f.detail.clone();
            for task in &mut tasks { task.abandon(f); }
        }
        None => {
            let bounds = set.bounds();
            if bounds.iter().all(|v| finite(*v)) {
                report.r#final = Some(request.states.iter().cloned().zip(bounds.iter().map(|v| (v.lo, v.hi))).collect());
            } else {
                report.status = STEP_UNDERFLOW;
                report.detail = "state enclosure is unbounded".into();
            }
        }
    }
    for (query, task) in request.queries.iter().zip(tasks) {
        let answer = task.answer.unwrap_or_else(|| Answer::refused(BUDGET_EXHAUSTED, "query was not reached"));
        report.queries.insert(query.id.clone(), answer);
    }
    serde_json::to_string(&report).map_err(|e| e.to_string())
}

/// Rigorous enclosure of the flow of an explicit first-order ODE system and of reductions over it.
#[pyfunction]
pub fn py_enclose_flow(py: Python<'_>, request_json: &str) -> PyResult<String> {
    py.allow_threads(|| enclose_flow_json(request_json)).map_err(PyValueError::new_err)
}
