"""Verbatim prompt provenance for formalized research obligations."""
from __future__ import annotations

import ast
import copy
from decimal import Decimal
import re
import unicodedata

from pydantic import ValidationError

from ..ir.schema import ObligationProvenance

from . import meaningfulness as m
from .expr_frontend import normalize_expression as _fe_normalize

_NUMBER = re.compile(r"(?<![\w.])[+\-−]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+\-−]?\d+)?(?!\d|\.\d|[eE][+\-−]?\d)")
_CLAIM = re.compile(
    r"[<>≤≥≠=]|\b(?:claim|hypothesis|whether|prove|disprove|falsify|verify|at least|at most|"
    r"more than|less than|greater than|no (?:more|less) than|exceed\w*|below|above|"
    r"equal\w*|reach\w*|between|within|remain\w*|always|never)\b",
    re.I,
)


def bind_obligation_provenance(prompt: str, obligation: dict, *, question_kind: str) -> dict:
    """Bind a verbatim model quote to its first valid occurrence in the prompt."""
    try:
        provenance = ObligationProvenance.model_validate(obligation.get("provenance"))
    except ValidationError:
        provenance = ObligationProvenance(origin="MODEL_DEFAULT", span=None)
    prompt = unicodedata.normalize("NFC", prompt)
    quote = unicodedata.normalize("NFC", provenance.quote)
    quote_matches = tuple(_NUMBER.finditer(quote))
    quote_numbers = {match[0] for match in quote_matches}
    expression = str(obligation.get("expression") or "")
    expression_numbers = {
        Decimal(value.replace("−", "-")) for value in _NUMBER.findall(expression)
    }
    span = None
    if (
        question_kind != "COMPUTE"
        and provenance.origin == "USER_PROMPT"
        and _CLAIM.search(quote) is not None
        and set(provenance.thresholds) <= quote_numbers
        and expression_numbers <= {Decimal(value.replace("−", "-")) for value in quote_numbers}
    ):
        prompt_number_spans = {match.span() for match in _NUMBER.finditer(prompt)}
        start = prompt.find(quote)
        while start >= 0:
            if all((start + m.start(), start + m.end()) in prompt_number_spans for m in quote_matches):
                span = (start, start + len(quote))
                break
            start = prompt.find(quote, start + 1)
    grounded = span is not None
    provenance = provenance.model_copy(update={"quote": quote, "span": span})
    return {
        **obligation,
        "provenance": provenance.model_dump(mode="json"),
        "obligation_class": "HYPOTHESIS_TARGET" if grounded else "AUXILIARY",
        "prompt_quote": quote if grounded else "",
        "prompt_span": list(span) if grounded else None,
    }


def classify_evidence_provenance(prompt: str, pack: dict, *, question_kind: str) -> dict:
    pack = copy.deepcopy(pack)
    for part in [pack, *pack.get("extensions", ())]:
        classify_obligation_evidence(prompt, part["evidence"], question_kind=question_kind)
    return pack


def reconcile_boundary_obligations(prompt: str, obligations: list[dict]) -> bool:
    from .claim_ledger import boundary_target_span

    target = boundary_target_span(unicodedata.normalize("NFC", prompt))
    if target is None:
        return False
    for ob in obligations:
        span = ob.get("prompt_span")
        if ob.get("obligation_class") == "HYPOTHESIS_TARGET" and span and span[0] <= target[0] < target[1] <= span[1]:
            return True
    return False


def classify_obligation_evidence(prompt: str, evidence: dict, *, question_kind: str) -> None:
    obligations = evidence.get("obligations", ())
    if not isinstance(obligations, (tuple, list)):
        return
    kind = "COMPUTE" if evidence.get("claimless") is True else question_kind
    classified = []
    for obligation in obligations:
        if not isinstance(obligation, dict):
            classified.append(obligation)
            continue
        bound = bind_obligation_provenance(prompt, obligation, question_kind=kind)
        role = obligation.get("obligation_class")
        if role in ("CONSERVATION_GUARD", "STAGE_COUPLING") and bound["obligation_class"] == "HYPOTHESIS_TARGET":
            bound["obligation_class"] = role
        classified.append(bound)
    evidence["obligations"] = classified
    if not any(isinstance(ob, dict) and ob["obligation_class"] == "HYPOTHESIS_TARGET" for ob in classified):
        evidence["claimless"] = True


def _quote_tokens(text):
    if not isinstance(text, str):
        return []
    operators = {"≥": ">=", "≤": "<=", "≠": "!=", "−": "-"}
    return [(operators.get(match[0], match[0]), match.start(), match.end()) for match in re.finditer(
        r"(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?|[^\W\d]\w*|>=|<=|==|!=|\*\*|\S", text)]


def attach_formal_evidence(blueprint, *, question_kind="MIXED"):
    """Bind existing evidence or extract new, literal claims from the research prompt.

    Existing obligations are never re-anchored or granted missing provenance.
    When ``ihcg_evidence`` is absent, attempts optional literal extraction only if unambiguous
    formal lines (Claim:/Model:/x in [a,b]) exist, and silently returns the blueprint unchanged
    for natural-language prose.
    """
    prompt = unicodedata.normalize("NFC", blueprint.research_prompt or "")
    if blueprint.ihcg_evidence is not None:
        pack = classify_evidence_provenance(prompt, blueprint.ihcg_evidence, question_kind=question_kind)
        return blueprint.model_copy(update={"ihcg_evidence": pack})
    if question_kind == "COMPUTE":
        return blueprint
    bounds = {match[1]: (float(match[2]), float(match[3])) for match in re.finditer(
        r"\b([A-Za-z_]\w*)\s+in\s*\[\s*([-+\d.eE]+)\s*,\s*([-+\d.eE]+)\s*\]", prompt)}
    claims, assumptions, equations = [], [], {}
    for match in re.finditer(r"(?im)^\s*(claim|hypothesis|assume|model|evolution)\s*:\s*([^\n]+)", prompt):
        label, formula = match[1].lower(), match[2].strip().rstrip(".")
        if label in {"claim", "hypothesis"}:
            start = match.start(2) + len(match[2]) - len(match[2].lstrip())
            fe = _fe_normalize(formula, declared_symbols=bounds.keys(), domain=bounds)
            expr_out = fe.canonical if fe.ok and fe.canonical is not None else formula
            claims.append(_literal_claim(f"h{len(claims)}", expr_out, formula, start))
        elif label == "assume":
            fe = _fe_normalize(formula, declared_symbols=bounds.keys(), domain=bounds)
            assumptions.append(fe.canonical if fe.ok and fe.canonical is not None else formula)
        else:
            item = re.fullmatch(r"(?:d([A-Za-z_]\w*)/dt|([A-Za-z_]\w*))\s*=\s*([^=].*)", formula)
            if item is None:
                return blueprint
            state, name, rhs = item.groups()
            fe = _fe_normalize(rhs, declared_symbols=bounds.keys(), domain=bounds)
            rhs_out = fe.canonical if fe.ok and fe.canonical is not None else rhs
            key = f"d_{state}_dt" if state else name
            equations[key] = dict(expression=rhs_out, si_dim=[0] * 7, **(dict(kind="ODE_RHS", state_symbol=state) if state else {}))
    if not claims:
        formula = blueprint.falsifiable_hypothesis.strip()
        start = prompt.find(formula)
        if start >= 0:
            fe = _fe_normalize(formula, declared_symbols=bounds.keys(), domain=bounds)
            cand = fe.canonical if fe.ok and fe.canonical is not None else formula
            try:
                node = m._parse(cand)
            except (ValueError, SyntaxError):
                node = None
            if isinstance(node, (ast.Compare, ast.BoolOp)):
                claims.append(_literal_claim("h0", cand, formula, start))
    if not claims or not bounds:
        return blueprint
    for match in re.finditer(r"(?m)^\s*([A-Za-z_]\w*)\s*=(?!=)\s*([^\n]+)$", prompt):
        name, rhs = match[1], match[2].strip()
        if name not in equations:
            fe = _fe_normalize(rhs, declared_symbols=bounds.keys(), domain=bounds)
            rhs_out = fe.canonical if fe.ok and fe.canonical is not None else rhs
            try:
                m._parse(rhs_out)
            except (ValueError, SyntaxError):
                return blueprint
            equations[name] = dict(expression=rhs_out, si_dim=[0] * 7)
    if not claims or not equations or not bounds:
        return blueprint
    dimensions = {name: [int(v) for v in match[2].split(",")] for match in re.finditer(
        r"\b([A-Za-z_]\w*)\s*:\s*SI\s*\[([\d,\s+-]+)\]", prompt) for name in [match[1]]}
    dimensionless = re.search(r"\b(?:all variables|all quantities) are dimensionless\b", prompt, re.I)
    if not dimensionless and set(dimensions) != set(bounds):
        return blueprint
    for name in bounds:
        dimensions.setdefault(name, [0] * 7)
    if any(len(v) != 7 for v in dimensions.values()):
        return blueprint
    if not set(bounds) <= blueprint.variable_map.keys():
        return blueprint
    slots = []
    states = {e["state_symbol"] for e in equations.values() if e.get("kind") == "ODE_RHS"}
    for name in bounds:
        role = "DYNAMIC_STATE" if name in states else "DERIVED_OBSERVABLE" if name in equations else "CONTROL_PARAM"
        slots.append(dict(slot_idx=blueprint.variable_map[name], symbol=name, si_dim=dimensions[name], role=role))
    for name, equation in equations.items():
        if equation.get("kind") == "ODE_RHS":
            dims = list(dimensions[equation["state_symbol"]])
            dims[2] -= 1
            equation["si_dim"] = dims
        else:
            equation["si_dim"] = dimensions.get(name, [0] * 7)
    mechanism = re.search(r"(?im)^\s*mechanism\s*:\s*([A-Za-z_][\w, ]*)$", prompt)
    quantifier = re.search(r"(?im)^\s*quantifier\s*:\s*(FORALL|EXISTS|BOUNDARY)\s*$", prompt)
    archetype = re.search(r"(?im)^\s*archetype\s*:\s*(ODE_PDE|PARAM_SWEEP|MONTE_CARLO|FIXED_POINT)\s*$", prompt)
    pack = dict(evidence=dict(slots=slots, equations=equations, environmental_assumptions=assumptions, obligations=claims,
        mechanism_parameters=[s.strip() for s in mechanism[1].split(",")] if mechanism else [],
        quantifier_mode=quantifier[1].upper() if quantifier else "FORALL"), domain=bounds, archetype=archetype[1].upper() if archetype else "ODE_PDE")
    pack = classify_evidence_provenance(prompt, pack, question_kind=question_kind)
    try:
        m.IhcgCompiler().compile_from_prompt(prompt, **pack)
    except (ValueError, TypeError, SyntaxError):
        return blueprint
    return blueprint.model_copy(update={"ihcg_evidence": pack})


def _literal_claim(id, expression, quote, start):
    return dict(id=id, expression=expression, provenance=dict(
        origin="USER_PROMPT", quote=quote, span=[start, start + len(quote)], thresholds=_NUMBER.findall(quote),
    ))
