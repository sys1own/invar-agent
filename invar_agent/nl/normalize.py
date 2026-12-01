"""Line 1: Deterministic normalization (zero tokens, never alters user claim text/numbers)."""
from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata

from invar_agent.ir.constants import NL_AUTOBIND_CONSTANTS
from invar_agent.ir.provenance import (
    OUTPUT_SYMBOL_ROLES,
    _TEMPORAL_SCOPE,
    bind_obligation_provenance,
)
from invar_agent.nl.contracts import (
    IntentAssumption,
    IntentBlueprint,
    IntentClaim,
    IntentFunctional,
    IntentSymbol,
)

_IDENT_SCAN_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_]*)\b")
_CONFIG_SYMS = frozenset({
    "n_steps", "steps", "min_steps", "max_step_size", "dt", "rtol", "rel_tol",
    "atol", "abs_tol", "mc_samples", "replicates", "seed", "grid_points",
    "confidence_alpha", "max_iterations", "max_iter",
})
_SIMPLE_CMP_RE = re.compile(
    r"^\s*([A-Za-z][A-Za-z0-9_]*)\s*(<=|>=|<|>|==)\s*(.+?)\s*$"
)
_REVERSE_CMP_RE = re.compile(
    r"^\s*([+\-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+\-]?\d+)?)\s*(<=|>=|<|>|==)\s*([A-Za-z][A-Za-z0-9_]*)\s*$"
)
_FLIP_OP = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "==": "=="}


@dataclass(frozen=True)
class NormalizationResult:
    blueprint: IntentBlueprint
    advisories: tuple[str, ...]
    # Maps claim_id -> (original_state, synthesized_functional_id) for lowering without mutating claim text
    temporal_functional_bindings: dict[str, tuple[str, str]]
    ledger_notes: tuple[str, ...]


def _strip_stray_dollars(s: str) -> str:
    return unicodedata.normalize("NFC", s).replace("$", "").strip()


def normalize_blueprint(
    blueprint: IntentBlueprint,
    *,
    user_prompt: str,
) -> NormalizationResult:
    """Apply deterministic Line 1 normalizations without mutating any user claim literal."""
    prompt_nfc = unicodedata.normalize("NFC", user_prompt or "")
    advisories: list[str] = []
    ledger_notes: list[str] = []
    temporal_bindings: dict[str, tuple[str, str]] = {}

    # 1. NFC & strip stray `$` from units and non-claim expressions
    symbols = [
        s.model_copy(
            update={
                "unit": _strip_stray_dollars(s.unit) or "1",
                "value_expr": _strip_stray_dollars(s.value_expr),
                "domain_low": _strip_stray_dollars(s.domain_low),
                "domain_high": _strip_stray_dollars(s.domain_high),
            }
        )
        for s in blueprint.symbols
    ]
    equations = [
        e.model_copy(
            update={
                "lhs": _strip_stray_dollars(e.lhs),
                "rhs": _strip_stray_dollars(e.rhs),
                "regime_condition": _strip_stray_dollars(e.regime_condition),
            }
        )
        for e in blueprint.equations
    ]
    assumptions = list(blueprint.assumptions_ledger)
    existing_asm_ids = {a.id for a in assumptions}

    # 2. Constant auto-binding (Section 5.1: ONLY unambiguous NL_AUTOBIND_CONSTANTS)
    declared_names = {s.name for s in symbols}
    referenced_names: set[str] = set()
    for eq in equations:
        referenced_names.update(_IDENT_SCAN_RE.findall(eq.rhs))
        if eq.regime_condition:
            referenced_names.update(_IDENT_SCAN_RE.findall(eq.regime_condition))
    for fam in blueprint.families:
        referenced_names.update(_IDENT_SCAN_RE.findall(fam.rhs_expr))

    for cname in sorted(referenced_names & set(NL_AUTOBIND_CONSTANTS)):
        if cname not in declared_names:
            val, unit_lbl, _ = NL_AUTOBIND_CONSTANTS[cname]
            symbols.append(
                IntentSymbol(
                    name=cname,
                    role="constant",
                    unit=unit_lbl,
                    value_expr=repr(val),
                    domain_low="",
                    domain_high="",
                    positivity="positive" if val > 0 else "unspecified",
                    discrete_values=[],
                    provenance="literature_standard",
                    description=f"Auto-bound CODATA 2018 SI constant {cname}",
                )
            )
            declared_names.add(cname)
            asm_id = f"asm_auto_{cname}"
            if asm_id not in existing_asm_ids:
                assumptions.append(
                    IntentAssumption(
                        id=asm_id,
                        symbol_or_eq_ref=cname,
                        assumption_text=f"Auto-bound standard CODATA 2018 constant {cname} = {val} {unit_lbl}",
                        justification="COMPILER_NL",
                    )
                )
                existing_asm_ids.add(asm_id)
            ledger_notes.append(f"auto_bound_constant:{cname}")

    sym_roles = {s.name: s.role for s in symbols}
    state_names = {s.name for s in symbols if s.role == "state"}
    func_ids = {f.id for f in blueprint.functionals}
    functionals = list(blueprint.functionals)

    # Collect definitional equation text for syntactic identity check
    def_eq_pairs: set[tuple[str, str]] = set()
    for eq in equations:
        if eq.form == "algebraic_explicit" and not eq.regime_condition:
            lhs_c = re.sub(r"\s+", "", eq.lhs)
            rhs_c = re.sub(r"\s+", "", eq.rhs)
            def_eq_pairs.add((lhs_c, rhs_c))

    # 3 & 4. Role guard & syntactic re-routing
    new_items: list[IntentClaim] = []
    for item in blueprint.intent_items:
        pred_ids = set(_IDENT_SCAN_RE.findall(item.predicate_expr))
        has_cmp = any(op in item.predicate_expr for op in ("<=", ">=", "<", ">", "=="))

        # Rule 3: Output symbol comparison cannot be OPERATING_DOMAIN or SIMULATION_CONFIG
        if item.role in ("OPERATING_DOMAIN", "SIMULATION_CONFIG") and has_cmp:
            touches_output = any(sym_roles.get(n) in OUTPUT_SYMBOL_ROLES or n in func_ids for n in pred_ids)
            if touches_output:
                probe = bind_obligation_provenance(
                    prompt_nfc,
                    {
                        "id": item.id,
                        "expression": item.predicate_expr,
                        "provenance": {
                            "origin": "USER_PROMPT",
                            "quote": item.source_quote,
                            "thresholds": [],
                        },
                    },
                    question_kind=blueprint.question_kind,
                )
                if probe["obligation_class"] == "HYPOTHESIS_TARGET":
                    item = item.model_copy(update={"role": "HYPOTHESIS_CLAIM"})
                    ledger_notes.append(f"role_escalated_hypothesis:{item.id}")
                else:
                    item = item.model_copy(update={"role": "REQUESTED_QUANTITY"})
                    advisories.append(f"Output comparison {item.id} lacked verbatim claim quote; routed to REQUESTED_QUANTITY.")
                    ledger_notes.append(f"role_escalated_requested:{item.id}")

        # Rule 4: Re-route out of HYPOTHESIS_CLAIM only when syntactically pure config or definitional identity
        if item.role == "HYPOTHESIS_CLAIM":
            if pred_ids and all(n.lower() in _CONFIG_SYMS for n in pred_ids):
                cfg_key = item.config_key if item.config_key != "none" else "min_steps"
                item = item.model_copy(update={"role": "SIMULATION_CONFIG", "config_key": cfg_key})
                ledger_notes.append(f"rerouted_config:{item.id}")
            elif "==" in item.predicate_expr:
                parts = item.predicate_expr.split("==", 1)
                lhs_c = re.sub(r"\s+", "", parts[0])
                rhs_c = re.sub(r"\s+", "", parts[1])
                if (lhs_c, rhs_c) in def_eq_pairs or (rhs_c, lhs_c) in def_eq_pairs:
                    item = item.model_copy(update={"role": "DEFINITIONAL_IDENTITY"})
                    ledger_notes.append(f"rerouted_identity:{item.id}")

        # Rule 5: Temporal binding for HYPOTHESIS_CLAIM on a bare state
        if item.role == "HYPOTHESIS_CLAIM":
            is_temporal = (
                item.time_scope in ("always", "eventually")
                or _TEMPORAL_SCOPE.search(item.source_quote or "") is not None
            )
            if is_temporal and not (pred_ids & func_ids):
                m_fwd = _SIMPLE_CMP_RE.match(item.predicate_expr)
                m_rev = _REVERSE_CMP_RE.match(item.predicate_expr)
                target_state: str | None = None
                cmp_op: str | None = None
                if m_fwd and m_fwd.group(1) in state_names:
                    target_state, cmp_op = m_fwd.group(1), m_fwd.group(2)
                elif m_rev and m_rev.group(3) in state_names:
                    target_state, cmp_op = m_rev.group(3), _FLIP_OP[m_rev.group(2)]
                if target_state and cmp_op in (">=", ">", "<=", "<"):
                    # always + >=/> => min; always + <=/< => max; eventually => opposite
                    want_min = cmp_op in (">=", ">")
                    if item.time_scope == "eventually":
                        want_min = not want_min
                    op_name = "min" if want_min else "max"
                    # Reuse existing matching functional or synthesize a new one
                    existing_fn = next(
                        (f for f in functionals if f.target == target_state and f.op == op_name and not f.window_low and not f.window_high),
                        None,
                    )
                    if existing_fn is not None:
                        fn_id = existing_fn.id
                    else:
                        base_id = f"{target_state}_{op_name}"
                        fn_id = base_id
                        suffix = 1
                        while fn_id in declared_names or fn_id in func_ids:
                            fn_id = f"{base_id}_{suffix}"
                            suffix += 1
                        functionals.append(
                            IntentFunctional(
                                id=fn_id,
                                op=op_name,
                                target=target_state,
                                window_low="",
                                window_high="",
                            )
                        )
                        func_ids.add(fn_id)
                        ledger_notes.append(f"synthesized_temporal_functional:{fn_id}")
                    temporal_bindings[item.id] = (target_state, fn_id)

        new_items.append(item)

    updated = blueprint.model_copy(
        update={
            "symbols": symbols,
            "equations": equations,
            "functionals": functionals,
            "intent_items": new_items,
            "assumptions_ledger": assumptions,
        }
    )
    return NormalizationResult(
        blueprint=updated,
        advisories=tuple(advisories),
        temporal_functional_bindings=temporal_bindings,
        ledger_notes=tuple(ledger_notes),
    )
