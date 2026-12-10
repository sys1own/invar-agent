"""Line 2: Prompt-to-model fidelity checks and cryptographic Claim Lock (Sections 7.2–7.3)."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import json
import re
import unicodedata

from invar_agent.ir.ihcg_bridge import domain_commit_raw, jcs_canonicalize
from invar_agent.ir.provenance import (
    _CLAIM,
    _NUMBER,
    bind_obligation_provenance,
    mask_reference_prepositions,
    scan_quantitative_clauses,
)
from invar_agent.nl.contracts import DiagnosticItem, IntentBlueprint, IntentClaim

DOMAIN_CLAIM_LOCK = 0x07

_EXPLICIT_PROMPT_RE = re.compile(
    r"(?:<=|>=|<|>|==|≤|≥|=|"
    r"\b\d+(?:\.\d+)?(?:[eE][+\-]?\d+)?\s*(?:mM|mol|mV|V|kJ|J|Hz|kHz|MHz|Pa|kPa|MPa|degC|°C|K|s|ms|min|hr|h|m|cm|mm|kg|g|W|A|C|L|uF)\b|"
    r"\bfor\s+\d|\bover\s+[A-Za-z]\s+in\s*\[)",
    re.IGNORECASE,
)

# Attached numbers in prompt: number next to comparator, '=', unit, interval bracket, or time word
_UNIT_CONVERSION_RE = re.compile(
    r"\s*(?:(?!(?:and|or|with|at|for|if|then|where|over|to)\b)[A-Za-z][A-Za-z]*\s+){1,3}?=\s*"
    r"([+\-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+\-]?\d+)?)"
)
_ATTACHED_NUM_RE = re.compile(
    r"(?:(?:<=|>=|<|>|==|≤|≥|=|\[|\bfor\b|\bover\b|\bto\b|\bat\b|\bof\b)\s*([+\-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+\-]?\d+)?))"
    r"|(?:([+\-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+\-]?\d+)?)\s*(?:mM/s|mM|mol|mV|V|kJ/mol|kJ|J/mol|J|Hz|kHz|Pa|degC|°C|K|s\b|ms\b|min\b|steps\b|bits\b|m\^-2|m/s|kg/m\^3))"
)

# Interval phrases like `10 <= t < 30`, `for t < 10`, `for t >= 30`
_CHAINED_INTERVAL_RE = re.compile(
    r"([+\-]?(?:\d+(?:\.\d+)?))\s*(<=|<)\s*([A-Za-z][A-Za-z0-9_]*)\s*(<=|<)\s*([+\-]?(?:\d+(?:\.\d+)?))"
)
_ONE_SIDED_INTERVAL_RE = re.compile(
    r"\bfor\s+([A-Za-z][A-Za-z0-9_]*)\s*(<=|<|>=|>)\s*([+\-]?(?:\d+(?:\.\d+)?))"
)

_DURATION_RE = re.compile(r"(?:^|(?<=[.;:,] ))over\s+(?:the\s+(?:first\s+)?)?(\d+(?:\.\d+)?)\s*"
                          r"(?:time\s+units?|seconds?|minutes?|hours?|days?|weeks?|months?|years?|min|s|h)\b", re.I)
_IDENT_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_]*)\b")
_CMP_IN_PRED_RE = re.compile(r"(<=|>=|==|!=|<|>)")

_GE_PHRASES = re.compile(r">=|≥|\b(?:at\s+least|no\s+less\s+than|remains?\s+>=|stays?\s+>=)\b", re.I)
_LE_PHRASES = re.compile(r"<=|≤|\b(?:at\s+most|no\s+more\s+than|never\s+exceeds?|does\s+not\s+exceed)\b", re.I)
_GT_PHRASES = re.compile(r"(?<![<>!=])>(?!=)|\b(?:strictly\s+greater\s+than|exceeds?|above|more\s+than)\b", re.I)
_LT_PHRASES = re.compile(r"(?<![<>!=])<(?!=)|\b(?:strictly\s+less\s+than|below|under|less\s+than)\b", re.I)


@dataclass(frozen=True)
class FidelityResult:
    ok: bool
    blueprint: IntentBlueprint
    diagnostics: tuple[DiagnosticItem, ...]
    advisories: tuple[str, ...]
    claim_lock: str


def _to_fraction(s: str) -> Fraction | None:
    try:
        d = Decimal(s.strip().replace("−", "-"))
        return Fraction(d)
    except (InvalidOperation, ValueError):
        return None


def _collect_blueprint_numbers(bp: IntentBlueprint) -> set[Fraction]:
    nums: set[Fraction] = set()

    def _scan(text: str) -> None:
        for m in _NUMBER.finditer(text or ""):
            f = _to_fraction(m.group(0))
            if f is not None:
                nums.add(f)
                nums.add(abs(f))

    _scan(bp.horizon_low)
    _scan(bp.horizon_high)
    for s in bp.symbols:
        _scan(s.value_expr)
        _scan(s.domain_low)
        _scan(s.domain_high)
        for dv in s.discrete_values:
            _scan(dv)
    for eq in bp.equations:
        _scan(eq.rhs)
        _scan(eq.regime_condition)
    for fam in bp.families:
        _scan(fam.rhs_expr)
        for ax in fam.axes:
            nums.add(Fraction(ax.grid_points))
            _scan(ax.bc_low_value)
            _scan(ax.bc_high_value)
    for p in bp.conservation_pools:
        _scan(p.total_expr)
        for c in p.coefficients:
            _scan(c)
    for fn in bp.functionals:
        _scan(fn.target)
        _scan(fn.window_low)
        _scan(fn.window_high)
    for it in bp.intent_items:
        _scan(it.predicate_expr)
    return nums


def _check_comparator_polarity(item: IntentClaim) -> bool:
    """Check that the comparator in predicate_expr does not contradict source_quote."""
    m = _CMP_IN_PRED_RE.search(item.predicate_expr)
    if not m:
        return True
    op = m.group(1)
    q = item.source_quote or ""
    # Explicit symbol in quote takes precedence
    if ">=" in q or "≥" in q:
        return op in (">=", ">")
    if "<=" in q or "≤" in q:
        return op in ("<=", "<")
    q = mask_reference_prepositions(q)  # "height above the floor" compares nothing
    if _GE_PHRASES.search(q):
        return op in (">=", ">")
    if _LE_PHRASES.search(q):
        return op in ("<=", "<")
    if _GT_PHRASES.search(q) and not _LT_PHRASES.search(q):
        return op in (">", ">=")
    if _LT_PHRASES.search(q) and not _GT_PHRASES.search(q):
        return op in ("<", "<=")
    return True


_FOLLOWING_UNIT_RE = re.compile(r"\s*([A-Za-z°µμΩ][A-Za-z°µμΩ0-9_]*(?:\^-?\d+|\*\*-?\d+)?(?:\s*/\s*[A-Za-z°µμΩ][A-Za-z°µμΩ0-9_]*(?:\^-?\d+)?)*)")


def _value_in_coherent_unit_present(prompt: str, end: int, value: Fraction, numbers: set[Fraction]) -> bool:
    """Whether `value` times the scale of the unit written right after it appears among the blueprint's numbers."""
    from invar_agent.ir.units import UnitError, parse_unit

    m = _FOLLOWING_UNIT_RE.match(prompt, end)
    if m is None:
        return False
    token = m.group(1)
    for candidate in (token, token.split("/")[0].strip()):
        try:
            scale = Fraction(str(parse_unit(candidate).scale))
        except (UnitError, ValueError, ZeroDivisionError):
            continue
        scaled = value * scale
        if any(abs(float(n) - float(scaled)) <= 1e-9 * max(abs(float(scaled)), 1e-300) for n in numbers):
            return True
    return False


def _covered_spans(prompt: str, bp: IntentBlueprint) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    # Spans of non-hypothesis item quotes
    for it in bp.intent_items:
        if it.role in (
            "SIMULATION_CONFIG",
            "OPERATING_DOMAIN",
            "DEFINITIONAL_IDENTITY",
            "BUILDER_SOFTWARE_REQUIREMENT",
        ) and it.source_quote:
            q = unicodedata.normalize("NFC", it.source_quote)
            idx = prompt.find(q)
            if idx >= 0:
                spans.append((idx, idx + len(q)))
    # Spans of explicit regime interval phrases and time-horizon phrases in prompt
    for pat in (_CHAINED_INTERVAL_RE, _ONE_SIDED_INTERVAL_RE):
        for m in pat.finditer(prompt):
            spans.append((m.start(), m.end()))
    for m in re.finditer(r"\bover\s+[A-Za-z]\s+in\s*\[[^\]]+\]", prompt):
        spans.append((m.start(), m.end()))
    # A clause opening that restates the declared horizon is a duration, not a testable bound.
    horizon = _to_fraction(bp.horizon_high.strip()) if bp.horizon_high.strip() else None
    for m in _DURATION_RE.finditer(prompt):
        if horizon is not None and _to_fraction(m.group(1)) == horizon:
            spans.append(m.span())
    # Spans of definitional equation assignments like `u(t) = 0.5 mM/s`, `T_C = 37`, `A(0) = 8.0`
    for m in re.finditer(r"[A-Za-z][A-Za-z0-9_]*(?:\([^)]*\))?\s*=\s*[^,.;\n]+", prompt):
        spans.append((m.start(), m.end()))
    return spans


def _span_overlaps_any(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(not (end <= s or start >= e) for s, e in spans)


_REQUEST_RE = re.compile(
    r"\b(?:report|compute|calculate|give|evaluate|tabulate|find|estimate|determine|when|first time|time (?:at|by) which|how long|at what time"
    r"|what\s+(?:is|are|was|were|will|would|fraction|share|percentage|proportion)|what's|how\s+(?:much|many|likely|large|big|high|low|far|fast))\b", re.I)
_ASSERTION_RE = re.compile(r"\b(?:claims?|hypothesis|whether|prove|disprove|falsify|verify|check|confirm|show that|ensure|never|always)\b", re.I)


def _requested_quantity_covers(prompt: str, bp: IntentBlueprint, clause, numbers: set) -> bool:
    """A requested quantity owns the clause whose number its definition uses; an assertion never does."""
    sentence = next((m.group(0) for m in re.finditer(r".+?(?:[.!?;](?=\s)|$)", prompt, re.S) if m.end() > clause.start), prompt)
    if not _REQUEST_RE.search(sentence) or _ASSERTION_RE.search(sentence):
        return False
    values = {s.name: s.value_expr for s in bp.symbols}
    targets = {f.id: f.target for f in bp.functionals}
    for item in bp.intent_items:
        quote = unicodedata.normalize("NFC", item.source_quote or "")
        start = prompt.find(quote) if quote else -1
        if item.role != "REQUESTED_QUANTITY" or start < 0 or not _span_overlaps_any(clause.start, clause.end, [(start, start + len(quote))]):
            continue
        # The estimand may be its own predicate (`prob(S < 95)`) or a functional the item names.
        if numbers & {_to_fraction(m.group(0)) for m in _NUMBER.finditer(item.predicate_expr)}:
            return True
        for fid in set(_IDENT_RE.findall(item.predicate_expr)) & set(targets):
            text = " ".join([targets[fid], *(values.get(n, "") for n in _IDENT_RE.findall(targets[fid]))])
            if numbers & {_to_fraction(m.group(0)) for m in _NUMBER.finditer(text)}:
                return True
    return False


def _equilibrium_domain_covers(prompt: str, bp: IntentBlueprint, clause) -> bool:
    """`Find every equilibrium with x, y >= 0`: the bound restricts which equilibria are asked for, it asserts nothing.

    It counts as the request's own only when an equilibrium-type analysis over exactly the bounded states exists and a
    requested quantity quotes the sentence that carries the bound.
    """
    states = {st for a in bp.analyses if a.kind in ("equilibrium", "stability", "eigenvalues", "jacobian") for st in a.states}
    if not states:
        return False
    named = {n for n in _IDENT_RE.findall(clause.quote) if any(s.name == n for s in bp.symbols)}
    if not named or not named <= states:
        return False
    for item in bp.intent_items:
        quote = unicodedata.normalize("NFC", item.source_quote or "")
        start = prompt.find(quote) if quote else -1
        if item.role == "REQUESTED_QUANTITY" and start >= 0 and _span_overlaps_any(clause.start, clause.end, [(start, start + len(quote))]):
            return True
    return False


def compute_claim_lock(blueprint: IntentBlueprint) -> str:
    """Compute domain-separated BLAKE3 claim lock `0x07 || JCS([...])` (Section 7.3)."""
    sym_units = {s.name: s.unit for s in blueprint.symbols}
    func_targets = {f.id: f.target for f in blueprint.functionals}
    records = []
    for it in sorted(
        (c for c in blueprint.intent_items if c.role == "HYPOTHESIS_CLAIM"),
        key=lambda c: c.id,
    ):
        referenced_units = {}
        for name in sorted(set(_IDENT_RE.findall(it.predicate_expr))):
            if name in sym_units:
                referenced_units[name] = sym_units[name]
            elif name in func_targets and func_targets[name] in sym_units:
                referenced_units[name] = sym_units[func_targets[name]]
        records.append({
            "id": it.id,
            "predicate_expr": it.predicate_expr,
            "quantifier": it.quantifier,
            "time_scope": it.time_scope,
            "unit": it.unit,
            "source_quote": it.source_quote,
            "symbol_units": referenced_units,
        })
    canon = jcs_canonicalize(json.dumps(records, ensure_ascii=False))
    return domain_commit_raw(DOMAIN_CLAIM_LOCK, canon.encode("utf-8"))


_UNIVERSAL_CUE = re.compile(r"\bfor\s+(?:every|all|each|any)\b|\bwhatever\b|\bregardless\b|\bno\s+matter\b", re.I)
_EXISTENTIAL_CUE = re.compile(r"\bfor\s+some\b|\bthere\s+(?:exists?|is|are)\b|\bat\s+least\s+one\b|\bis\s+there\b|\bdoes\s+there\b", re.I)


def _quantifier_conflict(prompt: str, quote: str, quantifier: str) -> str:
    """The sentence of a claim says "for every" or "for some" and the model's quantifier says the opposite, or ''."""
    start = prompt.find(quote)
    if start < 0 or quantifier not in ("forall_domain", "exists_domain"):
        return ""
    left = max((m.end() for m in re.finditer(r"(?<!\d)[.;?!\n]|[.;?!](?!\d)", prompt[:start])), default=0)
    right = re.search(r"(?<!\d)[.;?!\n]|[.;?!](?!\d)", prompt[start + len(quote):])
    sentence = prompt[left:start + len(quote) + (right.start() if right else len(prompt))]
    universal, existential = bool(_UNIVERSAL_CUE.search(sentence)), bool(_EXISTENTIAL_CUE.search(sentence))
    if universal and not existential and quantifier == "exists_domain":
        return f"The sentence {sentence.strip()!r} claims the result for every value, but quantifier is exists_domain (a single witness)."
    if existential and not universal and quantifier == "forall_domain":
        return f"The sentence {sentence.strip()!r} claims the result for some value, but quantifier is forall_domain (every value)."
    return ""


def check_fidelity(
    blueprint: IntentBlueprint,
    *,
    user_prompt: str,
    mode: str = "research",
) -> FidelityResult:
    """Run Line 2 prompt-to-model fidelity checks (1–5) and compute Claim Lock."""
    prompt = unicodedata.normalize("NFC", user_prompt or "")
    diags: list[DiagnosticItem] = []
    advisories: list[str] = []

    is_explicit = bool(_EXPLICIT_PROMPT_RE.search(prompt))
    excluded_spans = _covered_spans(prompt, blueprint)
    raw_clauses = scan_quantitative_clauses(prompt)

    # Identify testable clauses not owned by config, domain, identity, or regime guards
    testable_clauses = [
        cl for cl in raw_clauses
        if not _span_overlaps_any(cl.start, cl.end, excluded_spans)
        and _CLAIM.search(cl.quote) is not None
    ]

    # The same test without trusting the model's item labels: used before discarding one of its claims.
    own_spans = _covered_spans(prompt, blueprint.model_copy(update={"intent_items": []}))
    prompt_asks = any(
        _CLAIM.search(cl.quote) and not _span_overlaps_any(cl.start, cl.end, own_spans) for cl in raw_clauses
    )

    updated_items: list[IntentClaim] = []
    bound_hypothesis_spans: list[tuple[int, int]] = []

    # Check 1 & Check 4 on every intent item
    for item in blueprint.intent_items:
        quote = unicodedata.normalize("NFC", item.source_quote or "")
        quote_in_prompt = bool(quote) and (quote in prompt)

        if item.role == "HYPOTHESIS_CLAIM":
            if not quote_in_prompt and mode == "builder":
                # Builder specs assert nothing the user did not write: an invented verification
                # claim is discarded rather than spent on a repair round.
                advisories.append(f"dropped_unverifiable_builder_claim:{item.id}: source_quote is not a verbatim prompt substring")
                continue
            if not quote_in_prompt and not prompt_asks:
                # The prompt asks no testable quantitative question, so this claim is the model's own.
                advisories.append(f"dropped_model_invented_claim:{item.id}: source_quote is not a verbatim prompt substring")
                continue
            if not quote_in_prompt:
                diags.append(
                    DiagnosticItem(
                        error_code="E_PREDICATE_DRIFT",
                        offending_collection="intent_items",
                        offending_id=item.id,
                        math_explanation=f"Hypothesis claim {item.id!r} source_quote is not a verbatim substring of the user prompt.",
                        valid_options=[],
                    )
                )
                updated_items.append(item)
                continue

            conflict = _quantifier_conflict(prompt, quote, item.quantifier)
            if conflict:
                diags.append(
                    DiagnosticItem(
                        error_code="E_PREDICATE_DRIFT",
                        offending_collection="intent_items",
                        offending_id=item.id,
                        math_explanation=conflict,
                        valid_options=["forall_domain", "exists_domain"],
                    )
                )
                updated_items.append(item)
                continue

            bound = bind_obligation_provenance(
                prompt,
                {
                    "id": item.id,
                    "expression": item.predicate_expr,
                    "provenance": {
                        "origin": "USER_PROMPT",
                        "quote": quote,
                        "thresholds": [],
                    },
                },
                question_kind=blueprint.question_kind,
            )
            if bound["obligation_class"] != "HYPOTHESIS_TARGET":
                # Section 7.2.1: if an uncovered testable clause exists, emit E_UNGROUNDED_CLAIM;
                # otherwise demote to REQUESTED_QUANTITY with advisory.
                if testable_clauses:
                    diags.append(
                        DiagnosticItem(
                            error_code="E_UNGROUNDED_CLAIM",
                            offending_collection="intent_items",
                            offending_id=item.id,
                            math_explanation=f"Hypothesis claim {item.id!r} cannot be bound to its quote (missing claim wording or threshold number in quote).",
                            valid_options=[],
                        )
                    )
                    updated_items.append(item)
                else:
                    advisories.append(
                        f"Claim {item.id!r} demoted to REQUESTED_QUANTITY: interpreted question, not a user claim."
                    )
                    updated_items.append(item.model_copy(update={"role": "REQUESTED_QUANTITY"}))
                continue

            # Check 4: Comparator & sign polarity
            if not _check_comparator_polarity(item):
                diags.append(
                    DiagnosticItem(
                        error_code="E_PREDICATE_DRIFT",
                        offending_collection="intent_items",
                        offending_id=item.id,
                        math_explanation=f"Predicate comparator in {item.predicate_expr!r} contradicts source quote {quote!r}.",
                        valid_options=[],
                    )
                )
            else:
                sp = bound.get("prompt_span")
                if sp:
                    bound_hypothesis_spans.append((int(sp[0]), int(sp[1])))
            updated_items.append(item)
        else:
            if quote and not quote_in_prompt:
                advisories.append(
                    f"dropped_unverifiable_nonclaim_item:{item.id}: source_quote is not a verbatim prompt substring"
                )
                continue
            updated_items.append(item)

    # Check 2 (explicit prompts only): numeric literal preservation
    if is_explicit and mode in ("research", "builder"):
        bp_nums = _collect_blueprint_numbers(blueprint)
        # Skip approximate order-of-magnitude prose like `~10^122` or `~ 6e-10`
        approx_spans = [
            (m.start(), m.end())
            for m in re.finditer(r"~\s*[+\-]?(?:\d+(?:\.\d+)?(?:[eE][+\-]?\d+|\^\d+)?)", prompt)
        ]
        for m in _ATTACHED_NUM_RE.finditer(prompt):
            if _span_overlaps_any(m.start(), m.end(), approx_spans):
                continue
            raw_num = m.group(1) or m.group(2)
            if not raw_num:
                continue
            frac = _to_fraction(raw_num)
            # A leading sign belongs to the expression (`-4*x` is `-(omega_sq*x)` with omega_sq = 4).
            if frac is None or frac in bp_nums or abs(frac) in bp_nums:
                continue
            # `M = 1.0 solar mass = 1.98847e30 kg`: the multiplier of a named unit is realised by its SI value.
            conv = _UNIT_CONVERSION_RE.match(prompt, m.end())
            if conv is not None and (_to_fraction(conv.group(1)) in bp_nums):
                continue
            # `60 kJ/mol` or `2 hours` is realised by its value in the unit's coherent form (60000, 7200).
            if _value_in_coherent_unit_present(prompt, m.end(), frac, bp_nums):
                continue
            # Also ignore standalone index `0` in `A(0)` or `2-pool`
            if raw_num in ("0", "1", "2") and "(" in prompt[max(0, m.start() - 3):m.end() + 2]:
                continue
            diags.append(
                DiagnosticItem(
                    error_code="E_NUMERIC_LITERAL_LOST",
                    offending_collection="root",
                    offending_id=raw_num,
                    math_explanation=f"Numeric literal {raw_num!r} from the user prompt does not appear in the blueprint.",
                    valid_options=[],
                )
            )

    # Check 3 (explicit prompts only): interval phrases match regime breakpoints
    guard_nums = {
        _to_fraction(m.group(0))
        for e in blueprint.equations
        if e.regime_condition
        for m in _NUMBER.finditer(e.regime_condition)
    } - {None}
    if is_explicit and blueprint.equations:
        per_eq_guard_nums = [
            {_to_fraction(m.group(0)) for m in _NUMBER.finditer(e.regime_condition)}
            for e in blueprint.equations
            if e.regime_condition
        ]
        all_guard_nums = set().union(*per_eq_guard_nums) if per_eq_guard_nums else set()
        ranges = {s.name: (_to_fraction(s.domain_low), _to_fraction(s.domain_high)) for s in blueprint.symbols}
        split = {n for e in blueprint.equations for n in _IDENT_RE.findall(e.regime_condition)}
        for m in _CHAINED_INTERVAL_RE.finditer(prompt):
            lo_f = _to_fraction(m.group(1))
            hi_f = _to_fraction(m.group(5))
            if m.group(3) not in split and ranges.get(m.group(3)) == (lo_f, hi_f):
                continue  # the declared range of a variable, not a branch of a piecewise law
            if not any(lo_f in gn and hi_f in gn for gn in per_eq_guard_nums):
                diags.append(
                    DiagnosticItem(
                        error_code="E_DROPPED_REGIME_BRANCH",
                        offending_collection="equations",
                        offending_id=blueprint.equations[0].id,
                        math_explanation=f"Prompt regime interval {m.group(0)!r} is missing from equation regime_condition guards.",
                        valid_options=[],
                    )
                )
        for m in _ONE_SIDED_INTERVAL_RE.finditer(prompt):
            val_f = _to_fraction(m.group(3))
            if val_f not in all_guard_nums:
                diags.append(
                    DiagnosticItem(
                        error_code="E_DROPPED_REGIME_BRANCH",
                        offending_collection="equations",
                        offending_id=blueprint.equations[0].id,
                        math_explanation=f"Prompt regime branch {m.group(0)!r} is missing from equation regime_condition guards.",
                        valid_options=[],
                    )
                )

    # Check 5: Anti-gaming — uncovered testable clauses in Research mode
    if mode == "research":
        ls_outs = {a.output for a in blueprint.analyses if a.kind in ("min_satisfying", "max_satisfying")}
        # A level may be written through a named constant (`h_final >= h_target`, h_target = 3.5): its value counts.
        constant_values = {s.name: s.value_expr for s in blueprint.symbols if s.role == "constant" and s.value_expr.strip()}
        ls_thresholds = {
            _to_fraction(nm.group(0))
            for it in blueprint.intent_items
            if it.quantifier == "boundary_threshold" and it.role in ("HYPOTHESIS_CLAIM", "REQUESTED_QUANTITY")
            and any(re.search(rf"\b{re.escape(out)}\b", it.predicate_expr) for out in ls_outs)
            for nm in _NUMBER.finditer(" ".join([it.predicate_expr, *(constant_values.get(n, "") for n in _IDENT_RE.findall(it.predicate_expr))]))
        } - {None}
        for cl in testable_clauses:
            cl_nums = {_to_fraction(nm.group(0)) for nm in _NUMBER.finditer(cl.quote)} - {None}
            covered_ls = bool(ls_thresholds and (cl_nums & ls_thresholds))
            covered_regime = bool(cl_nums and guard_nums and cl_nums <= guard_nums)
            covered_event = _requested_quantity_covers(prompt, blueprint, cl, cl_nums)
            covered_set = _equilibrium_domain_covers(prompt, blueprint, cl)
            if not (_span_overlaps_any(cl.start, cl.end, bound_hypothesis_spans) or covered_ls or covered_regime or covered_event or covered_set):
                diags.append(
                    DiagnosticItem(
                        error_code="E_GAMED_CLAIM_DEMOTION",
                        offending_collection="intent_items",
                        offending_id="root",
                        math_explanation=f"Testable quantitative clause {cl.quote!r} in user prompt is not covered by any bound HYPOTHESIS_CLAIM.",
                        valid_options=[],
                    )
                )

    updated_bp = blueprint.model_copy(update={"intent_items": updated_items})
    lock = compute_claim_lock(updated_bp)
    return FidelityResult(
        ok=(len(diags) == 0),
        blueprint=updated_bp,
        diagnostics=tuple(diags),
        advisories=tuple(advisories),
        claim_lock=lock,
    )
