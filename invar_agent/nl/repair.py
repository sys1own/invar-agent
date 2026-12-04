"""Line 3: Surgical 1-hop def-use slicer, allow-listed patch applier, and fingerprint breaker (Section 7.4)."""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
import json
import re
from typing import Any, Literal

import blake3
from pydantic import ValidationError

from invar_agent.nl.contracts import (
    BlueprintPatch,
    CompilerDiagnosticSlice,
    DiagnosticItem,
    IntentBlueprint,
)
from invar_agent.nl.fidelity import compute_claim_lock

MAX_REPAIRS = 2
_MAX_CONTEXT_CHARS = 1600  # ~400 tokens
_IDENT_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_]*)\b")

_COLLECTION_ID_KEY: dict[str, str] = {
    "symbols": "name",
    "equations": "id",
    "families": "id",
    "conservation_pools": "id",
    "functionals": "id",
    "intent_items": "id",
    "analyses": "id",
    "assumptions_ledger": "id",
    "leaf_extensions": "id",
}


def compute_diagnostic_fingerprint(diagnostics: list[DiagnosticItem] | tuple[DiagnosticItem, ...]) -> str:
    """BLAKE3 of `(error_code, sorted offending ids, normalized message)` over the diagnostic set."""
    rows = sorted(
        (
            d.error_code,
            d.offending_collection,
            d.offending_id,
            re.sub(r"\s+", " ", d.math_explanation.strip().lower()),
        )
        for d in diagnostics
    )
    raw = json.dumps(rows, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return blake3.blake3(raw).hexdigest()


@dataclass
class FingerprintBreaker:
    max_repairs: int = MAX_REPAIRS
    seen_fingerprints: set[str] = field(default_factory=set)
    attempts: int = 0

    def should_stop(self, fingerprint: str) -> tuple[bool, str]:
        if self.attempts >= self.max_repairs:
            return True, "MAX_REPAIRS_REACHED"
        if fingerprint in self.seen_fingerprints:
            return True, "REPEATED_DIAGNOSTIC_FINGERPRINT"
        self.seen_fingerprints.add(fingerprint)
        return False, ""

    def record_attempt(self) -> None:
        self.attempts += 1


def build_diagnostic_slice(
    blueprint: IntentBlueprint,
    diagnostics: list[DiagnosticItem] | tuple[DiagnosticItem, ...],
    *,
    attempt_number: int,
    locked_equation_ids: frozenset[str] = frozenset(),
) -> CompilerDiagnosticSlice:
    """Construct a bounded (<= 400 tokens) 1-hop def-use diagnostic slice with strict allow list."""
    fp = compute_diagnostic_fingerprint(diagnostics)
    sym_by_name = {s.name: s for s in blueprint.symbols}
    eq_by_id = {e.id: e for e in blueprint.equations}
    claim_by_id = {c.id: c for c in blueprint.intent_items}

    # 1-hop def-use closure
    ctx_syms: set[str] = set()
    ctx_eqs: set[str] = set()
    ctx_claims: set[str] = set()
    allowed: set[str] = set()

    for d in diagnostics:
        col, oid = d.offending_collection, d.offending_id
        if d.error_code == "E_TEMPORAL_SCOPE_UNBOUND":  # operator, window or scope; never the quote
            ctx_claims.add(oid)
            allowed.update(_time_targets(blueprint, oid))
        elif col == "symbols":
            ctx_syms.add(oid)
            allowed.add(f"symbols:{oid}")
            allowed.add(f"symbols:{oid}.unit")
            allowed.add(f"symbols:{oid}.value_expr")
            allowed.add(f"symbols:{oid}.domain_low")
            allowed.add(f"symbols:{oid}.domain_high")
            sym_obj = sym_by_name.get(oid)
            if d.error_code == "E_UNDERDETERMINED_SYSTEM" and sym_obj is not None and _unbound(sym_obj):
                allowed.add(f"assumptions_ledger:{oid}")  # a missing number may be filled as a ledgered default
            if (
                d.error_code == "E_UNDERDETERMINED_SYSTEM"
                and sym_obj is not None
                and sym_obj.role not in ("state", "parameter", "independent")
                and not (
                    sym_obj.role == "constant"
                    and sym_obj.provenance == "user_explicit"
                    and sym_obj.value_expr.strip()
                )
            ):
                # The only semantically valid repair for an undefined derived/input
                # quantity is often a NEW defining equation.  `+` marks addition;
                # provenance is forced to `derived` by the deterministic applier.
                base_eq_id = f"eq_{oid}"
                allowed.add(f"equations:+{base_eq_id}")
                allowed.add(f"equations:+{base_eq_id}_regime")
                for item in blueprint.intent_items:
                    if oid in _IDENT_RE.findall(f"{item.predicate_expr} {item.source_quote}"):
                        ctx_claims.add(item.id)
            if d.error_code == "E_UNDEFINED_SYMBOL" and d.offending_collection == "equations":
                m_target = re.search(r"target symbol '([^']+)' is not declared", d.math_explanation)
                if m_target:
                    missing_target = m_target.group(1)
                    allowed.add(f"symbols:+{missing_target}")
            # 1-hop: equations referencing this symbol
            for e in blueprint.equations:
                if oid in _IDENT_RE.findall(f"{e.lhs} {e.rhs} {e.regime_condition}"):
                    ctx_eqs.add(e.id)
        elif col == "equations":
            ctx_eqs.add(oid)
            if oid not in locked_equation_ids:
                allowed.add(f"equations:{oid}")
                allowed.add(f"equations:{oid}.rhs")
                allowed.add(f"equations:{oid}.lhs")
                allowed.add(f"equations:{oid}.regime_condition")
            if d.error_code == "E_UNDEFINED_SYMBOL":
                m_undef = re.search(
                    r"(?:Undefined symbol|target symbol)\s+'([A-Za-z][A-Za-z0-9_]*)'",
                    d.math_explanation,
                )
                if m_undef:
                    allowed.add(f"symbols:{m_undef.group(1)}")
            eq = eq_by_id.get(oid)
            if d.error_code == "E_UNSUPPORTED_ARCHETYPE" and eq is not None and eq.solve_for.strip():
                unknown = eq.solve_for.strip()  # its replacement is a reduction or an analysis, not an equation
                allowed.update({f"symbols:{unknown}", f"functionals:+{unknown}", "analyses:+an_equilibrium"})
            if d.error_code in ("E_REGIME_OVERLAP", "E_OVERDETERMINED_SYSTEM") and eq is not None:
                for other_eq in blueprint.equations:
                    if other_eq.lhs == eq.lhs:
                        ctx_eqs.add(other_eq.id)
                        if other_eq.id not in locked_equation_ids:
                            allowed.add(f"equations:{other_eq.id}")
                            allowed.add(f"equations:{other_eq.id}.regime_condition")
                            allowed.add(f"equations:{other_eq.id}.rhs")
            if eq is not None:
                for tok in _IDENT_RE.findall(f"{eq.lhs} {eq.rhs} {eq.regime_condition}"):
                    if tok in sym_by_name:
                        ctx_syms.add(tok)
                        if d.error_code in ("E_DIMENSIONAL_MISMATCH", "E_UNIT_UNKNOWN", "E_AFFINE_UNIT_CALCULUS"):
                            allowed.add(f"symbols:{tok}.unit")
        elif col == "intent_items":
            ctx_claims.add(oid)
            c = claim_by_id.get(oid)
            # Section 7.3: HYPOTHESIS_CLAIM allowed ONLY under E_PREDICATE_DRIFT or E_UNGROUNDED_CLAIM
            if c is not None and c.role == "HYPOTHESIS_CLAIM":
                if d.error_code == "E_PREDICATE_DRIFT":
                    allowed.add(f"intent_items:{oid}.predicate_expr")
                    allowed.add(f"intent_items:{oid}.source_quote")
                elif d.error_code == "E_UNGROUNDED_CLAIM":
                    allowed.add(f"intent_items:{oid}.source_quote")
            elif oid != "root":
                allowed.add(f"intent_items:{oid}")
        elif col in (
            "assumptions_ledger",
            "conservation_pools",
            "functionals",
            "families",
            "analyses",
            "builder_overlay",
            "dataset_bindings",
            "leaf_extensions",
            "leaf_outputs",
        ):
            allowed.add(f"{col}:{oid}")
        elif col == "root":
            allowed.add(f"root:{oid}")

    for name in list(ctx_syms):
        ctx_eqs.update(e.id for e in blueprint.equations if e.solve_for == name or e.lhs.strip() == name)
    for eid in ctx_eqs:
        if eid in eq_by_id:
            e = eq_by_id[eid]
            ctx_syms.update(t for t in _IDENT_RE.findall(f"{e.lhs} {e.rhs} {e.regime_condition}") if t in sym_by_name)
    named = ctx_syms | ctx_eqs | ctx_claims

    context_obj: dict[str, Any] = {
        "symbols": [sym_by_name[n].model_dump(mode="json") for n in sorted(ctx_syms) if n in sym_by_name],
        "equations": [eq_by_id[i].model_dump(mode="json") for i in sorted(ctx_eqs) if i in eq_by_id],
        "intent_items": [claim_by_id[i].model_dump(mode="json") for i in sorted(ctx_claims) if i in claim_by_id],
        "assumptions_ledger": [a.model_dump(mode="json") for a in blueprint.assumptions_ledger
                               if a.symbol_or_eq_ref in named],
    }
    for key, items in (("functionals", blueprint.functionals), ("analyses", blueprint.analyses)):
        if failing := [x.model_dump(mode="json") for x in items if {f"{key}:{x.id}", f"{key}:{x.id}.op"} & allowed]:
            context_obj[key] = failing
    ctx_json = json.dumps(context_obj, separators=(",", ":"), ensure_ascii=True)
    if len(ctx_json) > _MAX_CONTEXT_CHARS:
        # Trim descriptions first to stay within the 400-token budget
        for s in context_obj["symbols"]:
            s["description"] = ""
        ctx_json = json.dumps(context_obj, separators=(",", ":"), ensure_ascii=True)[:_MAX_CONTEXT_CHARS]

    return CompilerDiagnosticSlice(
        diagnostic_fingerprint=fp,
        attempt_number=attempt_number,
        diagnostics=list(diagnostics),
        def_use_context_json=ctx_json,
        allowed_patch_targets=sorted(allowed),
    )


def _time_targets(blueprint: IntentBlueprint, claim_id: str) -> set[str]:
    item = next((c for c in blueprint.intent_items if c.id == claim_id), None)
    if item is None:
        return set()
    names = set(_IDENT_RE.findall(item.predicate_expr))
    read = {f.id for f in blueprint.functionals if f.id in names or f.target in names}
    return ({f"functionals:{fid}.{field}" for fid in read for field in ("op", "window_low", "window_high")}
            | {f"intent_items:{claim_id}.time_scope", f"intent_items:{claim_id}.predicate_expr",
               f"functionals:+{claim_id}_quantity"})


def _reduced_quantity(blueprint: IntentBlueprint, claim_id: str) -> str:
    """The predicate with every reduction removed: what is bounded, by which comparator and number."""
    targets = {f.id: f"({f.target})" for f in blueprint.functionals}
    text = next((c.predicate_expr for c in blueprint.intent_items if c.id == claim_id), "")
    text = _IDENT_RE.sub(lambda m: targets.get(m[0], m[0]), text).replace("^", "**")
    try:
        return ast.dump(ast.parse(text.strip(), mode="eval"))  # grouping counts, redundant brackets do not
    except SyntaxError:
        return text


def _unbound(symbol: Any) -> bool:
    return not (symbol.value_expr.strip() or symbol.discrete_values
                or (symbol.domain_low.strip() and symbol.domain_high.strip()))


def _record_filled_defaults(data: dict[str, Any], before: IntentBlueprint) -> None:
    """A number supplied by repair for a symbol that had none is an assumption, and is recorded as one."""
    was_unbound = {s.name for s in before.symbols if _unbound(s)}
    refs = {a["symbol_or_eq_ref"] for a in data["assumptions_ledger"]}
    for symbol in data["symbols"]:
        name = symbol.get("name")
        filled = symbol.get("value_expr") or (symbol.get("domain_low") and symbol.get("domain_high"))
        if name in was_unbound and filled:
            symbol["provenance"] = "assumed_default"
            if name not in refs:
                data["assumptions_ledger"].append({
                    "id": f"asm_filled_{name}", "symbol_or_eq_ref": name,
                    "assumption_text": f"value or range of {name} chosen during repair",
                    "justification": "the prompt gives no number for it",
                })


@dataclass(frozen=True)
class PatchApplyResult:
    ok: bool
    blueprint: IntentBlueprint
    error: str = ""
    claim_drift_log: tuple[dict[str, str], ...] = ()


def _algebraically_equivalent_expr_text(a: str, b: str) -> bool:
    """Conservative SymPy rational equivalence check for equation repair exceptions."""
    try:
        import sympy as sp
        from invar_agent.ir.expr_ast import parse_expr
        from invar_agent.nl.structure import ast_to_sympy

        ea = ast_to_sympy(parse_expr(a))
        eb = ast_to_sympy(parse_expr(b))
        diff = sp.expand(sp.together(ea - eb))
        return diff == 0
    except Exception:
        return False


def apply_blueprint_patch(
    blueprint: IntentBlueprint,
    patch: BlueprintPatch,
    *,
    allowed_targets: list[str] | set[str],
    mode: Literal["research", "builder"],
    claim_lock_before: str | None = None,
    drift_allowed_claim_ids: frozenset[str] = frozenset(),
    locked_equation_ids: frozenset[str] = frozenset(),
    user_prompt: str | None = None,
) -> PatchApplyResult:
    """Apply a `BlueprintPatch` enforcing allow list, claim lock, and vault/upload equation lock."""
    allow_set = set(allowed_targets)
    data = blueprint.model_dump(mode="json")
    claim_before_map = {
        c.id: c.model_dump(mode="json")
        for c in blueprint.intent_items
        if c.role == "HYPOTHESIS_CLAIM"
    }
    drift_log: list[dict[str, str]] = []
    # A `user_explicit` label is the user's trust boundary only when the user really wrote that text.
    written = None if user_prompt is None else re.sub(r"\s+", "", user_prompt)
    user_explicit_equation_ids = {
        e.id for e in blueprint.equations
        if e.provenance == "user_explicit" and (written is None or re.sub(r"\s+", "", e.rhs) in written)
    }
    immutable_equation_ids = set(locked_equation_ids) | user_explicit_equation_ids

    for op in patch.operations:
        col = op.collection
        tid = op.target_id
        fld = op.field.strip()
        target_key = f"{col}:{tid}.{fld}" if fld else f"{col}:{tid}"
        is_equation_add = col == "equations" and op.op == "add" and tid.startswith("+")

        # Parse value_json strictly first so `add` on assumptions_ledger can be scoped by symbol_or_eq_ref
        parsed_val: Any = None
        if op.op != "remove":
            try:
                parsed_val = json.loads(op.value_json)
            except json.JSONDecodeError as exc:
                return PatchApplyResult(
                    ok=False,
                    blueprint=blueprint,
                    error=f"INVALID_VALUE_JSON: {exc}",
                )

        # Enforce allow list (exact field, whole-item target, or assumptions_ledger add referencing an allowed symbol/eq)
        ref_allowed = (
            col == "assumptions_ledger"
            and op.op == "add"
            and isinstance(parsed_val, dict)
            and f"assumptions_ledger:{parsed_val.get('symbol_or_eq_ref', '')}" in allow_set
        )
        if target_key not in allow_set and f"{col}:{tid}" not in allow_set and not ref_allowed:
            return PatchApplyResult(
                ok=False,
                blueprint=blueprint,
                error=f"PATCH_TARGET_FORBIDDEN: {target_key!r} is not in allowed_patch_targets",
            )

        # Enforce equation immutability: vault/upload equations and every prompt-derived
        # `user_explicit` equation are part of the user trust boundary.  An LLM repair may
        # add derived equations, but may never rewrite, remove, or whole-item replace them.
        if col == "equations" and not is_equation_add:
            locked_tid = tid[1:] if tid.startswith("+") else tid
            if locked_tid in immutable_equation_ids:
                equivalent_exception = False
                if op.op == "replace" and fld == "rhs":
                    prior = next((e for e in blueprint.equations if e.id == locked_tid), None)
                    if prior is not None and isinstance(parsed_val, str):
                        equivalent_exception = _algebraically_equivalent_expr_text(prior.rhs, parsed_val)
                if not equivalent_exception:
                    return PatchApplyResult(
                        ok=False,
                        blueprint=blueprint,
                        error=f"LOCKED_EQUATION_FORBIDDEN: cannot modify user/vault equation {locked_tid!r}",
                    )

        # Enforce Claim Lock: never add or remove HYPOTHESIS_CLAIM; only modify under drift exception
        if col == "intent_items":
            if op.op in ("add", "remove"):
                return PatchApplyResult(
                    ok=False,
                    blueprint=blueprint,
                    error="CLAIM_LOCK_VIOLATION: patches may never add or remove intent_items",
                )
            if tid in claim_before_map and tid not in drift_allowed_claim_ids:
                return PatchApplyResult(
                    ok=False,
                    blueprint=blueprint,
                    error=f"CLAIM_LOCK_VIOLATION: HYPOTHESIS_CLAIM {tid!r} is locked",
                )

        if col == "root":
            if op.op != "replace" or tid not in data:
                return PatchApplyResult(ok=False, blueprint=blueprint, error=f"Invalid root field {tid!r}")
            data[tid] = parsed_val
            continue

        if col == "builder_overlay":
            if op.op != "replace" or tid not in data["builder_overlay"]:
                return PatchApplyResult(ok=False, blueprint=blueprint, error=f"Invalid builder_overlay field {tid!r}")
            data["builder_overlay"][tid] = parsed_val
            continue

        if col in ("leaf_extensions", "leaf_outputs", "dataset_bindings"):
            container = data["builder_overlay"][col]
        else:
            container = data[col]

        id_key = _COLLECTION_ID_KEY.get(col, "id")
        def _coerce_str_fields(obj: Any) -> Any:
            _STR_FIELDS = {
                "value_expr", "domain_low", "domain_high", "unit", "description",
                "lhs", "rhs", "solve_for", "regime_condition", "total_expr",
                "window_low", "window_high", "predicate_expr", "source_quote",
                "assumption_text", "justification", "symbol_or_eq_ref",
            }
            if isinstance(obj, dict):
                return {
                    k: (str(v) if k in _STR_FIELDS and isinstance(v, (int, float)) and not isinstance(v, bool) else v)
                    for k, v in obj.items()
                }
            return obj

        if op.op == "add":
            if not isinstance(parsed_val, dict):
                return PatchApplyResult(ok=False, blueprint=blueprint, error="add requires a JSON object")
            add_obj = _coerce_str_fields(dict(parsed_val))
            if col == "equations":
                expected_id = tid[1:] if tid.startswith("+") else tid
                if add_obj.get("id") != expected_id:
                    return PatchApplyResult(
                        ok=False,
                        blueprint=blueprint,
                        error=f"EQUATION_ADD_ID_MISMATCH: object id must be {expected_id!r}",
                    )
                # Force repair-added equations into the derived trust class even if
                # the model attempts to counterfeit user provenance.
                add_obj["provenance"] = "derived"
                if add_obj.get("form") not in ("algebraic_explicit", "ode"):
                    return PatchApplyResult(
                        ok=False,
                        blueprint=blueprint,
                        error="EQUATION_ADD_FORM_FORBIDDEN: repair may add only algebraic_explicit or ode equations",
                    )
            container.append(add_obj)
        elif op.op == "remove":
            new_c = [item for item in container if item.get(id_key) != tid]
            if len(new_c) == len(container):
                return PatchApplyResult(ok=False, blueprint=blueprint, error=f"Item {tid!r} not found in {col}")
            container[:] = new_c
        elif op.op == "replace":
            matched = [item for item in container if item.get(id_key) == tid]
            if not matched:
                if col == "assumptions_ledger" and isinstance(parsed_val, dict):
                    container.append(_coerce_str_fields(parsed_val))
                    continue
                return PatchApplyResult(ok=False, blueprint=blueprint, error=f"Item {tid!r} not found in {col}")
            item = matched[0]
            if fld:
                if fld not in item:
                    return PatchApplyResult(ok=False, blueprint=blueprint, error=f"Unknown field {fld!r} on {col}:{tid}")
                before_val = item[fld]
                if isinstance(before_val, str) and isinstance(parsed_val, (int, float)) and not isinstance(parsed_val, bool):
                    parsed_val = str(parsed_val)
                item[fld] = parsed_val
                if col == "intent_items" and tid in claim_before_map:
                    drift_log.append({
                        "claim_id": tid,
                        "field": fld,
                        "before": str(before_val),
                        "after": str(parsed_val),
                    })
            else:
                if not isinstance(parsed_val, dict):
                    return PatchApplyResult(ok=False, blueprint=blueprint, error="Whole-item replace requires a JSON object")
                idx = container.index(item)
                container[idx] = _coerce_str_fields(parsed_val)

    _record_filled_defaults(data, blueprint)
    try:
        from invar_agent.nl.contracts import blueprint_from_wire

        new_bp = blueprint_from_wire(data, mode=mode)
    except (ValidationError, ValueError) as exc:
        return PatchApplyResult(ok=False, blueprint=blueprint, error=f"PATCH_SCHEMA_INVALID: {exc}")

    # A time-reading repair may change how a quantity is reduced over time, never what is claimed about it.
    for cid in claim_before_map:
        if (f"intent_items:{cid}.time_scope" in allow_set and f"intent_items:{cid}.source_quote" not in allow_set
                and _reduced_quantity(blueprint, cid) != _reduced_quantity(new_bp, cid)):
            return PatchApplyResult(ok=False, blueprint=blueprint,
                                    error=f"CLAIM_LOCK_VIOLATION: claim {cid!r} may only change its operator, window or time_scope")

    # Verify Claim Lock preserved when no drift exception was exercised
    if claim_lock_before is not None and not drift_allowed_claim_ids:
        if compute_claim_lock(new_bp) != claim_lock_before:
            return PatchApplyResult(
                ok=False,
                blueprint=blueprint,
                error="CLAIM_LOCK_VIOLATION: claim_lock digest changed after patch",
            )

    return PatchApplyResult(ok=True, blueprint=new_bp, claim_drift_log=tuple(drift_log))
