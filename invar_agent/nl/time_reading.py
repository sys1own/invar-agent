"""Line 2: the quantity along a trajectory that a claim reads must be the one its cited sentence asks for.

The sentence is read by its grammar only (time phrases, extremum nouns, persistence and event verbs). The
model's operator, window and `time_scope` are compared with that reading; nothing here rewrites them.
"""
from __future__ import annotations

import ast
from collections import namedtuple
import re
import unicodedata

from invar_agent.ir.provenance import _CLAIM, _CLAUSE_BREAK, _NUMBER, _QUANT_PHRASE_RE
from invar_agent.ir.query import resolve_rational_token
from invar_agent.ir.units import parse_unit
from invar_agent.nl.contracts import DiagnosticItem, IntentBlueprint, IntentClaim, IntentFunctional

_WORDS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")
_NUM = rf"(?:\d+(?:\.\d+)?|\.\d+|an?\b|(?:{'|'.join(_WORDS)})\b)"
_UNIT = r"(?:milliseconds?|ms|seconds?|secs?|s|minutes?|mins?|hours?|hrs?|h|days?|d|weeks?|months?|years?|yr|time\s+units?|steps?)\b"


def _time(i: int = 0) -> str:
    """A time: `t = 3`, `day 10`, `6 hours`, `the full 6 h`. Valid only with a marker (k) or a unit (u)."""
    return (rf"(?:the\s+(?:full\s+|whole\s+|entire\s+)?|exactly\s+)?(?P<k{i}>(?:t|time)\s*=\s*|(?:time|day|hour|minute|second|week|month|year|step)\s+)?"
            rf"(?<![\w.])(?P<v{i}>{_NUM})(?:[\s-]*(?P<u{i}>{_UNIT}))?")


# Read in this order; each phrase is consumed so that a later pattern cannot read it again.
_PHRASES: tuple[tuple[str, str], ...] = (
    ("range", rf"(?:\bt\s+in\s*|\b(?:over|on|during|throughout)\s+)\[\s*(?P<v1>{_NUM})\s*,\s*(?P<v2>{_NUM})\s*\](?:\s*{_UNIT})?"),
    ("range", rf"(?<![\w.])(?P<v1>{_NUM})(?:\s*{_UNIT})?\s*(?:<=|<|≤)\s*t\s*(?:<=|<|≤)\s*(?P<v2>{_NUM})(?:\s*{_UNIT})?"),
    ("between", rf"\b(?:between|from)\s+{_time(1)}\s+(?:and|to|until)\s+{_time(2)}"),
    ("onward", rf"\b(?:from|since|after)\s+{_time()}\s+(?:onwards?\b|on\b)"),
    ("first", rf"\b(?:within|during|in|over|throughout|for)\s+the\s+first\s+(?:(?P<v0>{_NUM})[\s-]*)?(?P<u0>{_UNIT})"),
    ("inside", rf"\b(?:within|during|throughout)\s+{_time()}"),
    ("span", rf"\b(?:over|for)\s+{_time()}"),
    ("until", rf"\b(?:until|up\s+to|through)\s+{_time()}"),
    ("by", rf"\bby\s+{_time()}"),
    ("byend", r"\bby\s+the\s+(?:very\s+)?end\b"),
    ("end", r"\b(?:at|after)\s+the\s+(?:very\s+)?(?:end|close)\b|\bat\s+(?:the\s+)?(?:final|last|terminal)\s+(?:time|instant|moment|step)\b"
            r"|\bfinal\b(?!\s+(?:claim|check|question|requirement))|\bterminal\b|\bend[- ]?(?:value|point|state)s?\b"
            r"|\bends?\s+(?:up|at|below|above|under|over|with)\b|\bsteady[- ]state\b|\blong[- ]run\b|\bat\s+equilibrium\b"),
    ("at", rf"\b(?P<w>after|beyond|at|on)\s+{_time()}"),
    ("at", rf"{_time()}[\s-]+(?:later|mark|value|level|reading|after)\b"),
    ("at", rf"{_time()}[\s-]+in\b(?!\s+(?:the|a|an|each|every)\b)"),  # "two seconds in"
    ("mid", r"\b(?:midway|half-?way|mid-?(?:run|simulation|course)|(?:at\s+)?the\s+(?:midpoint|middle)\s+of\s+the\s+(?:run|simulation|horizon)|at\s+the\s+midpoint)\b"),
)
_EVERY_TIME = r"(?:for|at)\s+(?:all|every|each)\s+(?:t|times?|instants?|moments?)"
_STRONG = re.compile(rf"\b(?:throughout|during|ever|eventually|sometimes?|at\s+least\s+once|all\s+along|{_EVERY_TIME}"
                     r"|at\s+(?:all|any|every|some|no)\s+(?:time|point|instant|moment|step)s?"
                     r"|(?:whole|entire)\s+(?:run|window|horizon|interval|trajectory|simulation|time))\b", re.I)
_PERSIST = (r"always|never|stays?|keeps?|remains?(?=\s+(?:strictly\s+)?(?:below|above|under|over|at\b|within|between"
            r"|less|greater|more|positive|negative|non|bounded|[<>≤≥]))")
_WEAK = re.compile(rf"\b(?:{_PERSIST})(?!\w)", re.I)
_ANY_TIME = re.compile(r"\bat\s+any\s+(?:time|point|instant|moment)\b", re.I)  # universal only under a negation
_UNIVERSAL = re.compile(rf"\b(?:{_PERSIST}|throughout|{_EVERY_TIME}|for\s+(?:all|every)\s+[\d.]+\s*(?:<=|<|≤)\s*t|at\s+(?:all|no)\s+(?:time|point|instant|moment)s?)(?!\w)", re.I)
_EXISTENTIAL = re.compile(r"\b(?:eventually|ever|sometimes?|at\s+least\s+once|at\s+some\s+(?:time|point|instant|moment))\b", re.I)
_NEGATION = re.compile(r"\b(?:not|no|never|nothing|none)\b|n't\b", re.I)
_EVENT = re.compile(r"\b(?:exceed\w*|reach\w*|cross\w*|drops?|falls?|rises?|climbs?|hits?|surpass\w*|goes|dips?)\b", re.I)
_PEAK = r"\b(?:peaks?|maximum|maxima|maximal|max|highest|largest|greatest|overshoot)\b"
_TROUGH = r"\b(?:minimum|minima|minimal|lowest|smallest|trough|nadir|min(?=\s+(?:value\s+)?of\b)(?<!\d\smin))\b"  # `3 min` is a time
_LIMIT_NOUN = r"\s+(?:\w+\s+)?(?:allowed|permitted|permissible|acceptable|required|tolerated|safe\b|limit|threshold|specification)|\s+of\s+[-+]?\.?\d"
_ABSOLUTE = re.compile(r"\b(?:amplitude|magnitude|absolute)\b|\|\s*\w+\s*\|", re.I)
_INTEGRAL = re.compile(r"\bintegral\s+of\b|\barea\s+under\b|\btime[- ]integral\b|\bintegrated\s+(?:over|from|between|along)\b", re.I)
_PERIOD = re.compile(r"\b(?:oscillation|cycle)\s+period\b|\bperiod\s+of\s+(?!\d)|\b(?:the|its)\s+period\b", re.I)
_FIRST = re.compile(r"\b(?:first\s+time|time\s+(?:at|by)\s+which|at\s+what\s+time|how\s+long|time\s+(?:it\s+takes\s+)?to|when"
                    r"|(?:event|hitting|arrival|crossing)[- ]time|time\b[^.;,]{0,40}?\b(?:reach|cross|fall|drop|rise|exceed)\w*)\b", re.I)
_SPLIT = re.compile(r";|,?\s+(?:and|but|while|whereas)\s+")
_REQUEST_VERB = re.compile(r"\s*(?:also\s+|then\s+)?(?:report|compute|calculate|give|find|tabulate|verify|check|confirm)\b", re.I)

_Reading = namedtuple("_Reading", "points deadlines windows ranged")  # points are (time, stated with "after")
# op is "value" (at the time lo == hi) or the functional operator; upper: the claim bounds it from above
_Quantity = namedtuple("_Quantity", "name op lo hi upper")


def _number(text: str | None, constants: dict[str, str] | None = None) -> float | None:
    word = (text or "").strip().lower()
    if word in ("a", "an", *_WORDS):
        return float(_WORDS.index(word) + 1) if word in _WORDS else 1.0
    try:
        return float(resolve_rational_token(word, constants))
    except (ValueError, ZeroDivisionError):
        return None


def _same(a: float | None, b: float | None) -> bool:
    return a is None or b is None or abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


class _Model:
    """What the declared model says about time: horizon, clock unit, and which names move along it."""

    def __init__(self, bp: IntentBlueprint) -> None:
        constants = {s.name: s.value_expr for s in bp.symbols if s.value_expr.strip()}
        self.lo, self.hi = _number(bp.horizon_low or "0", constants), _number(bp.horizon_high, constants)
        self.independent = bp.independent_var
        self.clock = next((s.unit.strip() for s in bp.symbols if s.name == bp.independent_var), "")
        self.parameters = [s.name for s in bp.symbols if s.role in ("parameter", "constant")]
        dynamic = {re.sub(r"\s+", "", e.lhs): e.rhs for e in bp.equations if e.form in ("ode", "discrete_recurrence")}
        moving = {re.sub(r"^d\((\w+)\)/dt$|\[.*$", r"\1", lhs) for lhs in dynamic} | {f.state_name for f in bp.families}
        self.accumulators = {m for m in moving if not re.search(rf"\b{m}\b", dynamic.get(f"d({m})/dt", m))}
        if moving:
            moving |= {bp.independent_var} | {s.name for s in bp.symbols if s.role in ("state", "input_signal")}
            while grown := {e.lhs.strip() for e in bp.equations if e.lhs.strip() not in moving
                            and moving & set(re.findall(r"\w+", f"{e.rhs} {e.regime_condition}"))}:
                moving |= grown
        self.moving = moving - {""}

    def time(self, match: re.Match[str], i: int) -> float | None:
        """The time in the model's clock unit; None when it cannot be converted."""
        value = _number(match.groupdict().get(f"v{i}") or "one")
        unit = (match.groupdict().get(f"u{i}") or "").lower()
        if value is None or not unit or self.clock in ("", "1"):
            return value
        try:
            stated, clock = parse_unit({"secs": "s", "mins": "min", "hrs": "h"}.get(unit, unit)), parse_unit(self.clock)
        except ValueError:
            return value if unit.rstrip("s") == self.clock.rstrip("s") else None
        return value * float(stated.scale) / float(clock.scale) if stated.dim == clock.dim else value


def _read(text: str, model: _Model) -> _Reading:
    out = _Reading([], [], [], [])
    if model.independent:
        text = re.sub(rf"\b{re.escape(model.independent)}\b(?=\s*(?:=|<|≤|in\s*\[))", "t", text)
    calls = "|".join(map(re.escape, sorted(model.moving))) or r"(?!)"
    for kind, pattern in (*_PHRASES, ("at", rf"\b(?:{calls})\(\s*(?P<v0>{_NUM})(?:\s*(?P<u0>{_UNIT}))?\s*\)(?!\s*=[^=])")):
        def consume(m: re.Match[str], kind: str = kind) -> str:
            groups = m.groupdict()
            bare = "k0" in groups and not (groups["k0"] or groups["u0"])  # a number alone is not a time
            if bare or ("k1" in groups and not any(groups[g] for g in ("k1", "u1", "k2", "u2"))):
                return m[0]
            if kind in ("range", "between"):
                out.windows.append((model.time(m, 1), model.time(m, 2)))
                out.ranged.extend([kind] if kind == "range" else [])
            elif kind in ("onward", "first", "inside", "span", "until"):
                t = model.time(m, 0)
                out.windows.append((t, model.hi) if kind == "onward" else (model.lo, t))
                out.ranged.extend([kind] if kind in ("first", "inside") else [])
            elif kind in ("by", "byend"):
                out.deadlines.append(model.hi if kind == "byend" else model.time(m, 0))
            elif kind == "end":
                out.points.append((model.hi, False))
            elif kind == "mid":
                if model.lo is not None and model.hi is not None:
                    out.points.append(((model.lo + model.hi) / 2.0, False))
            elif (value := model.time(m, 0)) != model.lo:  # a value at the start is a definition
                out.points.append((value, (groups.get("w") or "").lower() in ("after", "beyond")))
            return " " * len(m[0])
        text = re.sub(pattern, consume, text, flags=re.I)
    return out


def _extremum_noun(pattern: str, text: str, model: _Model) -> bool:
    """An extremum noun that names the quantity, not a limit ("the maximum allowed") or a parameter choice."""
    named = "|".join(map(re.escape, model.parameters)) or r"(?!)"
    chosen = rf"\s+(?:value\s+of\s+|choice\s+of\s+)?(?:(?:\w+\s+){{0,2}}?(?:rate|constant|coefficient|parameter|gain|dose)\s+)?(?:{named})\b"
    return any(not (re.match(_LIMIT_NOUN, text[m.end():], re.I) or re.match(chosen, text[m.end():])
                    or re.search(r"\bat\s+a\s+$", text[:m.start()], re.I))
               for m in re.finditer(pattern, text.replace("peak-to-peak", ""), re.I))


def cited_clause(prompt: str, item: IntentClaim) -> str:
    """The clause(s) of the prompt that the claim cites: a shortened quote cannot hide its time phrase."""
    prompt = unicodedata.normalize("NFC", prompt)
    quote = unicodedata.normalize("NFC", item.source_quote or "")
    start = prompt.find(quote) if quote else -1
    if start < 0:
        return quote
    breaks = list(_CLAUSE_BREAK.finditer(prompt))
    left = max((m.end() for m in breaks if m.end() <= start), default=0)
    right = min((m.start() for m in breaks if m.start() >= start + len(quote.rstrip(".;!? \n"))), default=len(prompt))
    sentence, begin = prompt[left:right], start - left
    cuts = [0]
    for m in _SPLIT.finditer(sentence):
        head, tail = sentence[cuts[-1]:m.start()], sentence[m.end():]
        if _REQUEST_VERB.match(tail) or all(_QUANT_PHRASE_RE.search(x) or re.search(r"\bequal", x) for x in (head, tail)):
            cuts.append(m.end())
    parts = [(a, sentence[a:b]) for a, b in zip(cuts, [*cuts[1:], len(sentence)])]
    cited = [p for a, p in parts if a < begin + len(quote) and a + len(p) > begin] or [sentence]
    numbers = set(_NUMBER.findall(item.predicate_expr))
    cited = [p for p in cited if numbers & set(_NUMBER.findall(p))] or cited
    lead = sentence.split(",", 1)[0] + "," if "," in sentence else ""  # "After 3 h, x < 1 and y < 2"
    if lead and not _CLAIM.search(lead) and not any(lead in p for p in cited):
        cited.insert(0, lead)
    return " ".join(cited)


def _wanted(text: str, item: IntentClaim, model: _Model):
    """(admitted times of a single value or None, whether a reduction over time is admitted, its windows, deadlines)."""
    r = _read(text, model)
    times = [t for t, _ in r.points]
    weak = bool(_WEAK.search(text))
    spanning = bool(r.ranged or _STRONG.search(text) or _ABSOLUTE.search(text)
                    or _extremum_noun(_PEAK, text, model) or _extremum_noun(_TROUGH, text, model)
                    or any(not (_same(a, model.lo) and _same(b, model.hi)) for a, b in r.windows))
    later = [(t, model.hi) for t, after in r.points if after and t is not None and model.hi is not None and t < model.hi]
    windows = r.windows + [(model.lo, t) for t in r.deadlines]
    if times:
        if weak and later and not spanning:  # "stays below after 3 s": from then on
            return None, True, windows + later, r.deadlines
        return times, spanning, windows + (later if spanning else []), r.deadlines
    if spanning or weak:
        return None, True, windows, r.deadlines
    if r.deadlines:
        return list(r.deadlines), True, windows, r.deadlines
    if item.time_scope in ("always", "eventually", "window"):  # the sentence names no time: the declaration decides
        return None, True, windows, r.deadlines
    declared_end = item.time_scope == "at_end" or item.quantifier in ("at_final_time", "at_steady_state")
    return [model.hi], not declared_end and bool(_EVENT.search(text)), windows, r.deadlines


def states_one_instant(prompt: str, item: IntentClaim, bp: IntentBlueprint) -> bool:
    """The cited sentence asks for a value at one time, so no extremum may be derived from it."""
    return not _wanted(cited_clause(prompt, item), item, _Model(bp))[1]


def _quantities(item: IntentClaim, model: _Model, functionals: dict[str, IntentFunctional], bound: dict[str, str]):
    """Every time-dependent quantity the predicate reads."""
    try:
        tree = ast.parse(item.predicate_expr.replace("^", "**").strip(), mode="eval")
    except SyntaxError:
        return  # the predicate grammar reports it
    sides: list[tuple[ast.AST, bool | None]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            for left, op, right in zip([node.left, *node.comparators], node.ops, node.comparators):
                upper = True if isinstance(op, (ast.Lt, ast.LtE)) else False if isinstance(op, (ast.Gt, ast.GtE)) else None
                sides += [(left, upper), (right, None if upper is None else not upper)]
    for side, upper in sides or [(tree.body, None)]:
        for name in sorted({n.id for n in ast.walk(side) if isinstance(n, ast.Name)}):
            fn = functionals.get(bound.get(name, name))
            direction = upper if isinstance(side, ast.Name) else None
            if fn is None:
                if name in model.moving - {model.independent}:
                    yield _Quantity(name, "value", model.hi, model.hi, direction)
            elif "@" in fn.target or model.moving & set(re.findall(r"\w+", fn.target)):
                lo = _number(fn.window_low) if fn.window_low.strip() else model.lo
                hi = _number(fn.window_high) if fn.window_high.strip() else model.hi
                if fn.op in ("final", "point"):
                    lo = hi = lo if fn.op == "point" else hi
                yield _Quantity(fn.id, "value" if fn.op in ("final", "point") else fn.op, lo, hi, direction)


_WINDOW_START = re.compile(
    r"\b(?:from|after|since|beyond|following)\s+(?:(?:minute|day|hour|second|week|month|year|t|time)s?\s*=?\s*)?(\d+(?:\.\d+)?)"
    rf"(?:\s*{_UNIT}|\s+onwards?\b|\s+on\b)", re.I)


def _starts_a_window(text: str, model: _Model) -> bool:
    """Whether the sentence names a start time inside the run ("from minute 2 onward") that the quantity does not honour."""
    return any(not _same(float(m.group(1)), model.lo) and not _same(float(m.group(1)), model.hi)
               for m in _WINDOW_START.finditer(text))


def _window_fits(q: _Quantity, windows: list, text: str, model: _Model) -> bool:
    def full(a: float | None, b: float | None) -> bool:
        return _same(a, model.lo) and _same(b, model.hi)
    if windows:
        return any(full(a, b) if full(q.lo, q.hi) else _same(q.lo, a) and _same(q.hi, b) for a, b in windows)
    if full(q.lo, q.hi) and _starts_a_window(text, model):
        return False  # the sentence limits the claim to a part of the run that the model's full-run quantity does not
    written = {_number(x) for x in _NUMBER.findall(text)}
    return all(v in written for v, edge in ((q.lo, model.lo), (q.hi, model.hi)) if not _same(v, edge))


def _claim_conflict(q: _Quantity, item: IntentClaim, text: str, model: _Model, accumulated: bool) -> str:
    """Why the claimed quantity is not the one asked for, or ''."""
    if q.op == "value" and item.time_scope in ("always", "eventually"):
        return "that time_scope declares a statement over time, not one value"
    if q.op != "value" and (item.time_scope == "at_end" or item.quantifier in ("at_final_time", "at_steady_state")):
        return "its quantifier or time_scope declares an end value, not a reduction over time"
    times, spanning, windows, deadlines = _wanted(text, item, model)
    if _INTEGRAL.search(text):
        ok = accumulated or (q.op == "integral" and _window_fits(q, windows, text, model))
        return "" if ok else "the sentence asks for a time integral"
    if q.op in ("integral", "period", "first_time"):
        asked = {"period": _PERIOD, "first_time": _FIRST}.get(q.op)
        return "" if asked and asked.search(text) else f"the sentence asks for no {q.op}"
    if q.op == "value":
        if times is None:
            return "the sentence asks about the trajectory over time, not one value"
        if any(_same(q.lo, t) for t in times):
            return ""
        return f"the sentence asks for the value at time {', '.join(f'{t:g}' for t in times if t is not None)}"
    if not spanning:
        return "the sentence asks for a value at one time, not a reduction over time"
    if not _window_fits(q, windows, text, model):
        return f"the time window [{q.lo}, {q.hi}] differs from the one the sentence states"
    peak, trough, absolute = _extremum_noun(_PEAK, text, model), _extremum_noun(_TROUGH, text, model), bool(_ABSOLUTE.search(text))
    if peak or trough or absolute:
        admitted = ({"max"} if peak or absolute else set()) | ({"min"} if trough else set())
    else:
        negated, anywhere = bool(_NEGATION.search(text)), bool(_ANY_TIME.search(text))
        every = bool(_UNIVERSAL.search(text)) or (anywhere and negated)
        some = (bool(_EXISTENTIAL.search(text)) or anywhere) and not negated
        if not (every or some):
            every, some = item.time_scope == "always", item.time_scope == "eventually"
        if not (every or some or deadlines):  # "exceeds during" asks for one instant, "is below during" for all
            some = bool(_EVENT.search(text)) and not negated
            every = not some
        admitted = {"max" if q.upper == every else "min"} if q.upper is not None and every != some else {"max", "min"}
    admitted |= {"peak_abs"} if absolute else set()
    return "" if q.op in admitted else f"the sentence asks for {' or '.join(sorted(admitted))}, not {q.op}"


def _request_conflict(q: _Quantity, item: IntentClaim, text: str, model: _Model, accumulated: bool) -> str:
    """A requested number is refused only when its quote plainly names a different one."""
    r = _read(text, model)
    if any(p.search(text) for p in (_INTEGRAL, _PERIOD, _FIRST, _STRONG, _WEAK)) or r.ranged or r.windows or r.deadlines:
        return ""
    peak, trough = _extremum_noun(_PEAK, text, model), _extremum_noun(_TROUGH, text, model)
    if r.points and not (peak or trough):
        return "" if q.op == "value" and any(_same(q.lo, t) for t, _ in r.points) else "the quote asks for a value at one time"
    if peak != trough and not r.points and q.op not in (("max", "peak_abs") if peak else ("min",)):
        return f"the quote asks for the {'maximum' if peak else 'minimum'}"
    return ""


def check_time_readings(sealed: IntentBlueprint, bindings: dict[str, tuple[str, str]], prompt: str) -> list[DiagnosticItem]:
    """Compare every quantity a claim or request reads over time with the sentence it cites.

    `sealed` is the blueprint that will be lowered; `bindings` are normalisation's derived functionals.
    """
    model = _Model(sealed)
    if not model.moving:
        return []
    functionals = {f.id: f for f in sealed.functionals}
    out: list[DiagnosticItem] = []
    for item in sealed.intent_items:
        claim = item.role == "HYPOTHESIS_CLAIM"
        if not claim and item.role != "REQUESTED_QUANTITY":
            continue
        text = cited_clause(prompt, item) if claim else unicodedata.normalize("NFC", item.source_quote or "")
        for q in _quantities(item, model, functionals, dict([bindings[item.id]] if item.id in bindings else [])):
            target = functionals[q.name].target if q.name in functionals else q.name
            judge = _claim_conflict if claim else _request_conflict
            if why := judge(q, item, text, model, q.op == "value" and target in model.accumulators):
                read = f"the value of {target!r} at time {q.lo}" if q.op == "value" else f"{q.op} of {target!r} over [{q.lo}, {q.hi}]"
                out.append(DiagnosticItem(
                    error_code="E_TEMPORAL_SCOPE_UNBOUND", offending_collection="intent_items", offending_id=item.id,
                    math_explanation=(f"{item.id!r} reads {read} (time_scope {item.time_scope!r}) but {why}; "
                                      f"horizon [{model.lo}, {model.hi}]; cited: {text.strip()!r}."),
                    valid_options=["functionals op=final (value at the horizon end)", "functionals op=point window_low=<time>",
                                   "functionals op=max|min with the stated window", "time_scope matching the operator"],
                ))
                break
    return out
