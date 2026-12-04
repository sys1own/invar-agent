//! Reductions of a scalar `g(t, x, p)` over an enclosed flow.
//!
//! On one step every trajectory satisfies `g(t + tau) = sum_{k<m} g^[k](x(t)) tau^k + R tau^m` with
//! `R` inside `g^[m]` over the a priori box. The coefficients are taken in mean value form at the
//! set, and the powers of `tau` are summed before the deviation from the centre is applied, which
//! keeps the dependence on the initial state and the parameters correlated over the whole step. The
//! same expression, differentiated term by term, encloses the derivative along the trajectory. Every
//! result holds for each trajectory of the set separately, hence for every parameter value.

use super::interval::*;
use super::set::{Projection, StateSet};
use super::tape::{Dual, Tape};
use super::StepView;
use crate::adjoint::IntervalF64 as Iv;

/// Sub-intervals examined per step before the remaining ones are accepted as they are.
const PIECES: usize = 4096;
/// A sub-interval shorter than this fraction of the step is not split again.
const FINEST: f64 = 9.0e-13;
/// Same, when the sign is open at both ends.
const OPEN_ENDS: f64 = 2.5e-4;

/// Polynomials in `tau`: the value at the centre and the deviation from it in set coordinates.
struct Expansion {
    centre: Vec<Iv>,
    carried: Vec<Vec<Iv>>,
    rotated: Vec<Vec<Iv>>,
    boxed: Vec<Vec<Iv>>,
}

impl Expansion {
    fn evaluate(&self, set: &StateSet, tau: Iv) -> Iv {
        let at = |polynomials: &[Vec<Iv>]| polynomials.iter().map(|p| horner(p, tau)).collect::<Vec<_>>();
        let deviation = set.range(&Projection { carried: at(&self.carried), rotated: at(&self.rotated),
                                                boxed: at(&self.boxed) });
        add(horner(&self.centre, tau), deviation)
    }

    fn derivative(&self) -> Expansion {
        let one = |p: &Vec<Iv>| p.iter().enumerate().skip(1).map(|(k, c)| times(*c, k)).collect::<Vec<_>>();
        let all = |polynomials: &[Vec<Iv>]| polynomials.iter().map(one).collect();
        Expansion { centre: one(&self.centre), carried: all(&self.carried), rotated: all(&self.rotated),
                    boxed: all(&self.boxed) }
    }
}

/// `sign * g` along one step.
pub(super) struct Along<'a> {
    set: &'a StateSet,
    value: Expansion,
    slope: Expansion,
}

impl<'a> Along<'a> {
    pub(super) fn new(body: &Tape, view: &StepView<'a>) -> Result<Along<'a>, Stop> {
        let order = view.order;
        let mut centre = body.along(view.centre, view.now, order)?.swap_remove(0);
        let mut gradients = vec![vec![ZERO; view.set.size()]; order];
        for (j, column) in view.columns.iter().enumerate() {
            let derived = body.along::<Dual>(column, view.now, order)?;
            for (k, gradient) in gradients.iter_mut().enumerate() { gradient[j] = derived[0][k].d; }
        }
        centre.push(body.along(view.enclosure, view.span, order + 1)?[0][order]);
        let projected: Vec<Projection> = gradients.iter().map(|g| view.set.project(g)).collect();
        let gather = |part: fn(&Projection) -> &Vec<Iv>| -> Vec<Vec<Iv>> {
            (0..part(&projected[0]).len()).map(|j| projected.iter().map(|p| part(p)[j]).collect()).collect()
        };
        let value = Expansion { centre, carried: gather(|p| &p.carried), rotated: gather(|p| &p.rotated),
                                boxed: gather(|p| &p.boxed) };
        let slope = value.derivative();
        Ok(Along { set: view.set, value, slope })
    }

    fn value(&self, tau: Iv) -> Iv { self.value.evaluate(self.set, tau) }

    fn at(&self, tau: f64) -> Iv { self.value(Iv::point(tau)) }

    fn slope(&self, tau: Iv) -> Iv { self.slope.evaluate(self.set, tau) }

    /// Range of `g` over `[a, b]`: the end values where the slope has one sign, otherwise the
    /// mean value form around the midpoint.
    fn range(&self, a: f64, b: f64) -> (Iv, bool) {
        let tau = Iv { lo: a, hi: b };
        let slope = self.slope(tau);
        if slope.lo >= 0.0 || slope.hi <= 0.0 { return (hull(self.at(a), self.at(b)), true); }
        let middle = 0.5 * a + 0.5 * b;
        let around = add(self.at(middle), mul(slope, sub(tau, Iv::point(middle))));
        (meet(self.value(tau), around), false)
    }
}

/// Value of `g` on the set at an instant.
pub(super) fn observe(body: &Tape, set: &StateSet, time: Iv) -> Result<Iv, Stop> {
    let bounds = set.bounds();
    let centre: Vec<Vec<Iv>> = set.c.iter().map(|c| vec![Iv::point(*c)]).collect();
    let at_centre = body.along(&centre, time, 1)?[0][0];
    let mut gradient = vec![ZERO; set.size()];
    for (j, slot) in gradient.iter_mut().enumerate() {
        let seeded: Vec<Vec<Dual>> = (0..set.size()).map(|i| {
            let around = hull(bounds[i], Iv::point(set.c[i]));
            vec![Dual { v: around, d: if i == j { Iv::point(1.0) } else { ZERO } }]
        }).collect();
        *slot = body.along(&seeded, time, 1)?[0][0].d;
    }
    let boxed: Vec<Vec<Iv>> = bounds.iter().map(|v| vec![*v]).collect();
    Ok(meet(add(at_centre, set.deviation(&gradient)), body.along(&boxed, time, 1)?[0][0]))
}

/// Enclosure of the largest value of `sign * g` over the instants seen so far, for the signs given:
/// `[+1]` for a maximum, `[-1]` for a negated minimum, both for the largest absolute value.
pub(super) struct Peak { signs: &'static [f64], lo: f64, hi: f64 }

impl Peak {
    pub(super) fn new(signs: &'static [f64]) -> Self { Peak { signs, lo: f64::NEG_INFINITY, hi: f64::NEG_INFINITY } }

    /// A value at an instant that belongs to the window.
    pub(super) fn instant(&mut self, value: Iv) {
        for sign in self.signs {
            let signed = if *sign < 0.0 { neg(value) } else { value };
            self.lo = self.lo.max(signed.lo);
            self.hi = self.hi.max(signed.hi);
        }
    }

    /// One step of length `step`. Instants up to `step.lo` are certainly inside the window; the
    /// upper bound covers everything up to `step.hi`.
    pub(super) fn step(&mut self, g: &Along, step: Iv) {
        for sign in self.signs {
            let signed = |v: Iv| if *sign < 0.0 { neg(v) } else { v };
            self.lo = self.lo.max(signed(g.at(0.0)).lo).max(signed(g.value(step)).lo);
            let mut pending = vec![(0.0, step.hi)];
            let mut examined = 0;
            while let Some((a, b)) = pending.pop() {
                examined += 1;
                let (range, monotone) = g.range(a, b);
                let range = signed(range);
                let middle = 0.5 * a + 0.5 * b;
                let sample = signed(g.at(middle));
                if middle <= step.lo { self.lo = self.lo.max(sample.lo); }
                if range.hi <= self.hi { continue; }
                let tolerance = 4e-15 * (1.0 + self.lo.abs());
                let settled = monotone
                    || range.hi <= self.lo + tolerance
                    || range.hi - sample.hi <= tolerance.max(0.05 * width(sample))
                    || b - a <= FINEST * step.hi
                    || examined >= PIECES;
                if settled {
                    self.hi = self.hi.max(range.hi);
                } else {
                    pending.push((a, middle));
                    pending.push((middle, b));
                }
            }
        }
    }

    pub(super) fn result(&self) -> Iv { Iv { lo: self.lo, hi: self.hi } }
}

/// First instant of a window at which the margin `g` is positive.
pub(super) struct Event {
    /// The margin is proven negative on every earlier instant of the window.
    negative_until: f64,
    /// Whether that prefix can still grow.
    open: bool,
    /// An instant at which the margin is proven positive.
    positive_at: Option<f64>,
}

pub(super) enum EventOutcome {
    Between(f64, f64),
    Absent,
    Undecided(f64),
}

impl Event {
    pub(super) fn new(start: Iv) -> Self { Event { negative_until: start.lo, open: true, positive_at: None } }

    pub(super) fn found(&self) -> bool { self.positive_at.is_some() }

    /// A window that consists of one instant.
    pub(super) fn instant(&mut self, value: Iv, time: Iv) {
        if value.lo > 0.0 { self.positive_at = Some(time.hi); }
        else if !(value.hi < 0.0) { self.open = false; }
    }

    /// One step that starts at the instant `now`, searched from the left.
    pub(super) fn step(&mut self, g: &Along, now: Iv, step: Iv) {
        if self.found() { return; }
        let mut pending = vec![(0.0, step.hi)];
        let mut examined = 0;
        while let Some((a, b)) = pending.pop() {
            examined += 1;
            let (range, _) = g.range(a, b);
            if range.hi < 0.0 {
                // Instants after `step.lo` may lie behind a breakpoint, so the prefix stops there.
                if self.open { self.negative_until = self.negative_until.max(shifted(now, b.min(step.lo)).lo); }
                continue;
            }
            let first = g.at(a);
            if a <= step.lo && first.lo > 0.0 {
                self.positive_at = Some(shifted(now, a).hi);
                return;
            }
            let end = b.min(step.lo);
            let last = g.at(end);
            let open = |v: Iv| v.lo <= 0.0 && v.hi >= 0.0;
            let limit = if open(first) && open(last) { OPEN_ENDS } else { FINEST };
            if b - a > limit * step.hi && examined < PIECES {
                let middle = 0.5 * a + 0.5 * b;
                pending.push((middle, b));
                pending.push((a, middle));
                continue;
            }
            self.open = false;
            if a <= end && last.lo > 0.0 {
                self.positive_at = Some(shifted(now, end).hi);
                return;
            }
        }
    }

    pub(super) fn outcome(&self) -> EventOutcome {
        match self.positive_at {
            Some(at) => EventOutcome::Between(self.negative_until.min(at), at),
            None if self.open => EventOutcome::Absent,
            None => EventOutcome::Undecided(self.negative_until),
        }
    }
}
