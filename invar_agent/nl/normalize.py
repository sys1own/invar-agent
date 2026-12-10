"""Line 1: Deterministic normalization (zero tokens, never alters user claim text/numbers)."""
from __future__ import annotations

from dataclasses import dataclass
import copy
import difflib
import re
from typing import Any
import unicodedata

from invar_agent.ir.constants import NL_AUTOBIND_CONSTANTS
from invar_agent.ir.function_registry import FUNCTION_REGISTRY
from invar_agent.ir.provenance import (
    OUTPUT_SYMBOL_ROLES,
    _TEMPORAL_SCOPE,
    bind_obligation_provenance,
)
from invar_agent.nl.model_shape import (
    complete_builder_targets,
    fold_steady_state,
    infer_kinematic_units,
    promote_swept_quantities,
    rewrite_expression_lhs,
)
from invar_agent.nl.identifiers import is_builtin_redeclaration, remap_identifiers
from invar_agent.nl.time_reading import states_one_instant
from invar_agent.nl.contracts import (
    IntentAnalysis,
    IntentAssumption,
    IntentBlueprint,
    IntentClaim,
    IntentEquation,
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


def _float_or_none(text: str) -> float | None:
    try:
        return float(text.strip())
    except (ValueError, TypeError):
        return None


def _normalize_hygiene(blueprint: IntentBlueprint) -> tuple[IntentBlueprint, tuple[str, ...]]:
    """Deterministically repair semantics-free Stage 2 hygiene defects.

    This pass is deliberately conservative and idempotent: it never edits claim
    predicates/quotes, never invents scientific content, and records every dropped
    or re-pointed item as an advisory.  It handles defects that would otherwise
    consume the bounded LLM repair budget without carrying semantic information.
    """
    advisories: list[str] = []

    # Half-open and value-contradicting domains.  Positivity is the canonical
    # representation of one-sided non-negative/positive constraints; when a symbol
    # already has an exact value, an incomplete interval carries no extra meaning.
    symbols: list[IntentSymbol] = []
    for s in blueprint.symbols:
        lo = s.domain_low.strip()
        hi = s.domain_high.strip()
        pos = s.positivity
        if bool(lo) != bool(hi):
            lone = lo or hi
            lone_val = _float_or_none(lone)
            if lo and not hi and lone_val == 0.0 and pos == "unspecified":
                pos = "nonnegative"
            elif pos == "unspecified" and not s.value_expr.strip():
                advisories.append(
                    f"hygiene_domain_half_open_cleared:{s.name}: incomplete domain bound had no positivity or exact-value constraint"
                )
            lo = ""
            hi = ""
        elif lo and hi:
            val = _float_or_none(s.value_expr)
            lo_v = _float_or_none(lo)
            hi_v = _float_or_none(hi)
            if val is not None and lo_v is not None and hi_v is not None and not (lo_v <= val <= hi_v):
                advisories.append(
                    f"hygiene_domain_contradicts_value:{s.name}: cleared [{lo}, {hi}] contradicting value_expr"
                )
                lo = ""
                hi = ""
        symbols.append(
            s.model_copy(update={"domain_low": lo, "domain_high": hi, "positivity": pos})
            if (lo, hi, pos) != (s.domain_low, s.domain_high, s.positivity)
            else s
        )

    # Ledger references frequently carry a leading collection word ("equations eq_x")
    # or only the collection itself.  Resolve a unique contained identifier; otherwise
    # attach the note to root rather than spending an LLM repair.
    valid_refs = (
        {s.name for s in symbols}
        | {e.id for e in blueprint.equations}
        | {f.id for f in blueprint.functionals}
        | {f.id for f in blueprint.families}
        | {p.id for p in blueprint.conservation_pools}
        | {i.id for i in blueprint.intent_items}
        | {a.id for a in blueprint.analyses}
        | {"root"}
    )
    assumptions: list[IntentAssumption] = []
    for a in blueprint.assumptions_ledger:
        ref = a.symbol_or_eq_ref.strip()
        if ref in valid_refs:
            assumptions.append(a)
            continue
        tokens = _IDENT_SCAN_RE.findall(ref)
        candidates = sorted({tok for tok in tokens if tok in valid_refs and tok != "root"})
        if len(candidates) == 1:
            new_ref = candidates[0]
        elif candidates:
            assumptions.append(a)
            continue
        else:
            close = difflib.get_close_matches(ref, sorted(valid_refs - {"root"}), n=2, cutoff=0.75)
            if len(close) == 1:
                new_ref = close[0]
            elif not ref or any(tok in {"equation", "equations", "symbol", "symbols", "functional", "family", "pool"} for tok in tokens):
                new_ref = "root"
            else:
                # Non-referential assumption labels are provenance prose rather than
                # compile-blocking references; retain them at the blueprint root.
                new_ref = "root"
        assumptions.append(a.model_copy(update={"symbol_or_eq_ref": new_ref}))
        advisories.append(f"hygiene_ledger_ref_resolved:{a.id}:{ref}->{new_ref}")

    return (
        blueprint.model_copy(update={"symbols": symbols, "assumptions_ledger": assumptions}),
        tuple(advisories),
    )


_RANGE_WORDS = re.compile(
    r"\b(between|range[sd]?|ranging|vary|varies|varying|any|all|every|each|across|sweeps?|scan|from\s+\S+\s+to|"
    r"at\s+least|at\s+most|up\s+to|no\s+more|no\s+less|positive|non-?negative|uncertain\w*|toleranc\w*|within|"
    r"bounds?|bounded|interval|worst|best|optimi[sz]e)\b", re.IGNORECASE)


def _written_numbers(text: str) -> set[float]:
    """The numbers a passage states as values: an index such as `P(0)` is a label, and a number is also its fraction only as a percentage."""
    text = re.sub(r"[A-Za-z_]\w*\(\s*[-+]?\d+\s*\)", " ", text)
    number = r"(?<![A-Za-z_\d.])[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
    found = {float(m.group(1)) for m in re.finditer(rf"({number})", text)}
    found |= {float(m.group(1)) / 100.0 for m in re.finditer(rf"({number})\s*(?:%|percent)", text)}
    return found | {abs(n) for n in found}  # `dP/dt = -0.2 P` states the rate 0.2


def _number_in(text: str, numbers: set[float]) -> bool:
    """Whether a bound the model wrote is a number the request gave (or its percent form)."""
    try:
        value = float(text)
    except ValueError:
        return bool(text.strip())  # a symbolic bound is not an invented number
    return any(abs(value - n) <= 1e-9 * max(1.0, abs(n)) for n in numbers) if text.strip() else False


def normalize_blueprint(
    blueprint: IntentBlueprint,
    *,
    user_prompt: str,
) -> NormalizationResult:
    """Apply deterministic Line 1 normalizations without mutating any user claim literal."""
    prompt_nfc = unicodedata.normalize("NFC", user_prompt or "")
    blueprint, hygiene_advisories = _normalize_hygiene(blueprint)
    blueprint, shape_notes = rewrite_expression_lhs(blueprint)
    blueprint, unit_notes = infer_kinematic_units(blueprint)
    blueprint, sweep_notes = promote_swept_quantities(blueprint)
    blueprint, builder_notes = complete_builder_targets(blueprint)
    blueprint, steady_notes = fold_steady_state(blueprint)
    ledger_notes: list[str] = shape_notes + unit_notes + sweep_notes + builder_notes + steady_notes
    advisories: list[str] = list(hygiene_advisories) + ledger_notes
    temporal_bindings: dict[str, tuple[str, str]] = {}

    # 1. NFC & strip stray `$` from units and non-claim expressions
    def _normalize_sym(s: IntentSymbol) -> IntentSymbol:
        d_lo = _strip_stray_dollars(s.domain_low)
        d_hi = _strip_stray_dollars(s.domain_high)
        pos = s.positivity
        # Derived output_metric symbols are computed by equations, never independent input domains;
        # LLM-guessed output ranges in domain_low/domain_high would falsely make claims tautological.
        solved = any(e.solve_for == s.name for e in blueprint.equations)
        if s.role == "output_metric" and not solved:  # the box of a solved unknown is part of the problem
            d_lo = ""
            d_hi = ""
        # Real LLMs frequently express non-negativity as domain_low="0", domain_high="".
        # Normalize that into positivity="nonnegative"/"positive" on non-parameters in Research
        # and on all symbols (including input-port parameters) in Builder mode.
        is_builder = bool(blueprint.builder_overlay and blueprint.builder_overlay.enabled)
        if (s.role != "parameter" or is_builder) and d_lo and not d_hi:
            try:
                v_lo = float(d_lo)
                if v_lo == 0.0:
                    if pos == "unspecified":
                        pos = "nonnegative"
                    d_lo = ""
                elif v_lo > 0.0:
                    if pos == "unspecified":
                        pos = "positive"
                    d_lo = ""
            except ValueError:
                pass
        return s.model_copy(
            update={
                "unit": _fix_leading_slash_unit(_strip_stray_dollars(s.unit)) or "1",
                "value_expr": _strip_stray_dollars(s.value_expr),
                "domain_low": d_lo,
                "domain_high": d_hi,
                "positivity": pos,
            }
        )

    symbols = [_normalize_sym(s) for s in blueprint.symbols]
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

    # An initial value written as a name of its own (`P0`, `P_0`, `P_init`) in an expression is the state's starting value:
    # declare it with that value rather than leave a symbol no equation defines.
    declared_early = {s.name for s in symbols}
    scanned = [e.rhs for e in equations] + [f.target for f in blueprint.functionals] + [i.predicate_expr for i in blueprint.intent_items]
    used_names = {n for text in scanned for n in _IDENT_SCAN_RE.findall(text)}
    for state in [s for s in symbols if s.role == "state" and s.value_expr.strip()]:
        for alias in sorted(used_names - declared_early):
            if re.fullmatch(rf"{re.escape(state.name)}_?(?:0|init|initial|start)", alias):
                symbols.append(IntentSymbol(
                    name=alias, role="constant", unit=state.unit, value_expr=state.value_expr, domain_low="", domain_high="",
                    positivity=state.positivity, discrete_values=[], provenance=state.provenance,
                    description=f"Initial value of {state.name}"))
                declared_early.add(alias)
                ledger_notes.append(f"declared_initial_value:{alias}")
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

    # 2b. Ensure declared CODATA constants with literature_standard provenance have a ledger entry
    existing_ledger_refs = {a.symbol_or_eq_ref for a in assumptions}
    for s in symbols:
        if (
            s.name in NL_AUTOBIND_CONSTANTS
            and s.provenance == "literature_standard"
            and s.name not in existing_ledger_refs
        ):
            val, unit_lbl, _ = NL_AUTOBIND_CONSTANTS[s.name]
            asm_id = f"asm_codata_{s.name}"
            suffix = 2
            while asm_id in existing_asm_ids:
                asm_id = f"asm_codata_{s.name}_{suffix}"
                suffix += 1
            assumptions.append(
                IntentAssumption(
                    id=asm_id,
                    symbol_or_eq_ref=s.name,
                    assumption_text=f"Standard CODATA 2018 constant {s.name} = {val} {unit_lbl}",
                    justification="COMPILER_NL",
                )
            )
            existing_asm_ids.add(asm_id)
            existing_ledger_refs.add(s.name)
            ledger_notes.append(f"codata_ledger_entry:{s.name}")
        elif (
            s.provenance in ("literature_standard", "assumed_default")
            and s.name not in existing_ledger_refs
            and len(s.description.strip()) > len(s.name) + 8
        ):
            asm_id = f"asm_doc_{s.name}"
            suffix = 2
            while asm_id in existing_asm_ids:
                asm_id = f"asm_doc_{s.name}_{suffix}"
                suffix += 1
            assumptions.append(
                IntentAssumption(
                    id=asm_id,
                    symbol_or_eq_ref=s.name,
                    assumption_text=s.description.strip(),
                    justification=f"{s.provenance} (documented on symbol)",
                )
            )
            existing_asm_ids.add(asm_id)
            existing_ledger_refs.add(s.name)
            ledger_notes.append(f"promoted_symbol_doc_ledger:{s.name}")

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

        # Initial conditions belong in the state symbol's value_expr, not in an
        # OPERATING_DOMAIN predicate.  Stage 2 often writes `A(0) = 8.0` even
        # though function-call syntax is not part of the predicate grammar.
        if item.role in ("OPERATING_DOMAIN", "SIMULATION_CONFIG", "DEFINITIONAL_IDENTITY", "REQUESTED_QUANTITY"):
            m_init = re.fullmatch(
                r"\s*([A-Za-z][A-Za-z0-9_]*)\s*\(\s*([+\-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+\-]?\d+)?)\s*\)\s*(?:==|=)\s*(.+?)\s*",
                item.predicate_expr,
            )
            if m_init and m_init.group(1) in state_names:
                target_init = m_init.group(1)
                try:
                    point_v = float(m_init.group(2))
                    horizon_v = float(blueprint.horizon_low or "0")
                except ValueError:
                    point_v = None
                    horizon_v = None
                if point_v is not None and horizon_v is not None and point_v == horizon_v:
                    rhs_init = m_init.group(3).strip()
                    idx_sym = next((i for i, x in enumerate(symbols) if x.name == target_init), None)
                    if idx_sym is not None:
                        current_init = symbols[idx_sym].value_expr.strip()
                        try:
                            numeric_init = str(float(rhs_init))
                            current_numeric = str(float(current_init)) if current_init else ""
                        except (ValueError, TypeError):
                            numeric_init = ""
                            current_numeric = ""
                        if not current_init and numeric_init:
                            symbols[idx_sym] = symbols[idx_sym].model_copy(update={"value_expr": rhs_init})
                            advisories.append(f"initial_condition_bound:{item.id}:{target_init}")
                            continue
                        if current_init == rhs_init or (numeric_init and current_numeric == numeric_init):
                            advisories.append(f"initial_condition_redundant_dropped:{item.id}:{target_init}")
                            continue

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
            if is_temporal and not (pred_ids & func_ids) and not states_one_instant(prompt_nfc, item, blueprint):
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

    # Drop trajectory-reduction functionals on purely algebraic models (no ODEs, no PDE families)
    # and rewrite any claim/predicate references from fn.id (e.g. eta_min) to fn.target (eta).
    # A recurrence read through an ensemble statistic is a sampled path, which keeps its functionals.
    ensemble_read = any(re.match(r"\s*(?:mean|variance|std|prob)\s*\(", f.target) for f in functionals)
    has_dynamic_states = any(e.form == "ode" or (e.form == "discrete_recurrence" and ensemble_read) for e in equations) or bool(blueprint.families)
    if not has_dynamic_states and functionals:
        fn_remap: dict[str, str] = {}
        kept_funcs: list[IntentFunctional] = []
        for fn in functionals:
            if fn.op in ("min", "max", "final", "peak_abs"):
                fn_remap[fn.id] = fn.target
            else:
                kept_funcs.append(fn)
        if fn_remap:
            functionals = kept_funcs
            remapped_items: list[IntentClaim] = []
            for item in new_items:
                expr = item.predicate_expr
                for old_id, tgt in fn_remap.items():
                    expr = re.sub(rf"\b{re.escape(old_id)}\b", tgt, expr)
                remapped_items.append(
                    item if expr == item.predicate_expr else item.model_copy(update={"predicate_expr": expr})
                )
            new_items = remapped_items
            assumptions = [a for a in assumptions if a.symbol_or_eq_ref not in fn_remap]
            ledger_notes.append(f"elided_algebraic_trajectory_functionals:{','.join(sorted(fn_remap))}")

    # Normalize full-horizon functional windows (e.g. window_low="0", window_high="5" matching horizon [0, 5])
    def _num_eq(a: str, b: str) -> bool:
        try:
            return bool(a.strip()) and bool(b.strip()) and float(a) == float(b)
        except ValueError:
            return False

    h_lo_s = blueprint.horizon_low.strip()
    h_hi_s = blueprint.horizon_high.strip()
    norm_functionals: list[IntentFunctional] = []
    for fn in functionals:
        full_horizon = (
            fn.op in ("min", "max", "final", "initial")
            and _num_eq(fn.window_low, h_lo_s)
            and _num_eq(fn.window_high, h_hi_s)
        )
        terminal_point = (
            fn.op == "final"
            and _num_eq(fn.window_low, h_hi_s)
            and _num_eq(fn.window_high, h_hi_s)
        )
        if full_horizon or terminal_point:
            norm_functionals.append(fn.model_copy(update={"window_low": "", "window_high": ""}))
        else:
            norm_functionals.append(fn)
    functionals = norm_functionals

    # Family indexing syntax is a target-selector convenience, not a new wire field:
    # `V[0]`, `V[first]`, `V[last]`, and `V.node(i)` deterministically denote the
    # expanded scalar node `V__i` (row-major indices for multi-axis families).
    family_by_state = {fam.state_name: fam for fam in blueprint.families}
    mapped_functionals: list[IntentFunctional] = []
    fam_target_re = re.compile(r"^([A-Za-z][A-Za-z0-9_]*)(?:\[([^\]]+)\]|\.node\(([^)]+)\))$")
    for fn in functionals:
        m_fam = fam_target_re.match(fn.target.strip())
        if not m_fam or m_fam.group(1) not in family_by_state:
            mapped_functionals.append(fn)
            continue
        fam = family_by_state[m_fam.group(1)]
        raw_idx = (m_fam.group(2) or m_fam.group(3) or "").strip().lower()
        axis0_n = fam.axes[0].grid_points if fam.axes else 0
        if raw_idx == "first":
            idx_parts = [0] * len(fam.axes)
        elif raw_idx == "last":
            idx_parts = [ax.grid_points - 1 for ax in fam.axes]
        else:
            try:
                idx_parts = [int(x.strip()) for x in raw_idx.split(",")]
            except ValueError:
                idx_parts = []
        if len(idx_parts) == 1 and len(fam.axes) == 1 and 0 <= idx_parts[0] < axis0_n:
            target = f"{fam.state_name}__{idx_parts[0]}"
        elif len(idx_parts) == len(fam.axes) and all(
            0 <= ix < ax.grid_points for ix, ax in zip(idx_parts, fam.axes)
        ):
            target = f"{fam.state_name}__{'_'.join(str(ix) for ix in idx_parts)}"
        else:
            mapped_functionals.append(fn)
            continue
        mapped_functionals.append(fn.model_copy(update={"target": target}))
        ledger_notes.append(f"mapped_family_functional:{fn.id}->{target}")
    functionals = mapped_functionals

    # "Until X reaches c" is the first time X has crossed c from where it starts; an equality is never true on a grid.
    start_values = {s.name: _float_or_none(s.value_expr) for s in symbols}
    for index, fn in enumerate(functionals):
        m_eq = re.fullmatch(r"\s*([A-Za-z_]\w*)\s*==\s*([A-Za-z_]\w*|[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)\s*", fn.target) if fn.op == "first_time" else None
        if m_eq is None or not any(s.name == m_eq.group(1) and s.role == "state" for s in symbols):
            continue
        begin, level = start_values.get(m_eq.group(1)), _float_or_none(m_eq.group(2)) if _float_or_none(m_eq.group(2)) is not None else start_values.get(m_eq.group(2))
        if begin is None or level is None or begin == level:
            continue
        functionals[index] = fn.model_copy(update={"target": f"{m_eq.group(1)} {'<=' if begin > level else '>='} {m_eq.group(2)}"})
        ledger_notes.append(f"event_equality_is_crossing:{fn.id}")

    # With an equilibrium-type analysis the equilibrium condition is the analysis' own work: a residual that only restates
    # the right-hand side of an ODE ("0 = f(x)") would give the model a trajectory and a root problem at once.
    if any(a.kind in ("equilibrium", "stability", "eigenvalues", "jacobian") for a in blueprint.analyses):
        squash = lambda text: re.sub(r"\s+", "", text)  # noqa: E731
        ode_rhs = {squash(e.rhs) for e in equations if e.form == "ode"}
        restating = [e for e in equations if e.form == "implicit_residual" and squash(e.lhs) == "0" and squash(e.rhs) in ode_rhs]
        if restating:
            equations = [e for e in equations if e not in restating]
            ledger_notes.extend(f"equilibrium_residual_restates_ode:{e.id}" for e in restating)

    # Expand comma-separated assumptions_ledger refs (e.g. "T_env, k") losslessly
    expanded_assumptions: list[IntentAssumption] = []
    seen_asm_ids: set[str] = set()
    for a in assumptions:
        parts = [p.strip() for p in a.symbol_or_eq_ref.split(",") if p.strip()]
        if len(parts) <= 1:
            aid = a.id
            suffix = 2
            while aid in seen_asm_ids:
                aid = f"{a.id}_{suffix}"
                suffix += 1
            seen_asm_ids.add(aid)
            expanded_assumptions.append(a if aid == a.id else a.model_copy(update={"id": aid}))
        else:
            for idx, part in enumerate(parts, 1):
                aid = f"{a.id}_{idx}"
                suffix = 2
                while aid in seen_asm_ids:
                    aid = f"{a.id}_{idx}_{suffix}"
                    suffix += 1
                seen_asm_ids.add(aid)
                expanded_assumptions.append(a.model_copy(update={"id": aid, "symbol_or_eq_ref": part}))
            ledger_notes.append(f"expanded_multi_ref_assumption:{a.id}")
    assumptions = expanded_assumptions

    # Drop redundant unconditional algebraic_explicit equation when an unconditional
    # ode or discrete_recurrence already defines the same state symbol
    uncond_dyn_lhs: set[str] = set()
    for e in equations:
        if e.regime_condition.strip():
            continue
        if e.form == "ode":
            m_ode = re.match(r"^d\(([A-Za-z][A-Za-z0-9_]*)\)/d[A-Za-z][A-Za-z0-9_]*$", e.lhs.strip())
            if m_ode:
                uncond_dyn_lhs.add(m_ode.group(1))
        elif e.form == "discrete_recurrence":
            m_rec = re.match(r"^([A-Za-z][A-Za-z0-9_]*)\[", e.lhs.strip())
            if m_rec:
                uncond_dyn_lhs.add(m_rec.group(1))
    if uncond_dyn_lhs:
        filtered_eqs: list[IntentEquation] = []
        dropped_eq_ids: set[str] = set()
        for e in equations:
            if (
                e.form == "algebraic_explicit"
                and not e.regime_condition.strip()
                and e.lhs.strip() in uncond_dyn_lhs
            ):
                dropped_eq_ids.add(e.id)
                ledger_notes.append(f"dropped_redundant_analytic_duplicate:{e.id}")
                continue
            filtered_eqs.append(e)
        equations = filtered_eqs
        if dropped_eq_ids:
            assumptions = [a for a in assumptions if a.symbol_or_eq_ref not in dropped_eq_ids]

    # Deduplicate identical unconditional algebraic_explicit equations (same lhs & whitespace-normalized rhs)
    seen_alg_pairs: set[tuple[str, str]] = set()
    dedup_eqs: list[IntentEquation] = []
    dropped_dup_ids: set[str] = set()
    for e in equations:
        if e.form == "algebraic_explicit" and not e.regime_condition.strip():
            key = (e.lhs.strip(), re.sub(r"\s+", "", e.rhs))
            if key in seen_alg_pairs:
                dropped_dup_ids.add(e.id)
                ledger_notes.append(f"deduplicated_identical_equation:{e.id}")
                continue
            seen_alg_pairs.add(key)
        dedup_eqs.append(e)
    equations = dedup_eqs
    if dropped_dup_ids:
        assumptions = [a for a in assumptions if a.symbol_or_eq_ref not in dropped_dup_ids]


    # Euler-Maruyama SDE desugaring: exact surface grammar
    # `dX = drift*dt + diffusion*dW` is compiler input, not executable noise notation.
    # Replace reserved pseudo-symbols with an internal positive time-step constant and
    # deterministic seeded normal streams.  Explicit seed/counter argument mistakes in
    # rand_* calls are canonicalized to unique nonnegative stream ids.
    uses_sde_step = False
    rand_stream_next = 1
    rand_call_re = re.compile(r"\b(rand_uniform01|rand_normal01|rand_exponential1)\s*\(([^()]*)\)")

    def _canonicalize_rand_streams(text: str) -> str:
        nonlocal rand_stream_next

        def _one(m: re.Match[str]) -> str:
            nonlocal rand_stream_next
            arg = m.group(2).strip()
            explicit = -1
            if re.fullmatch(r"\d+", arg):
                explicit = int(arg)
            if explicit > 0:
                rand_stream_next = max(rand_stream_next, explicit + 1)
                return f"{m.group(1)}({explicit})"
            stream = rand_stream_next
            rand_stream_next += 1
            return f"{m.group(1)}({stream})"

        return rand_call_re.sub(_one, text)

    sde_eqs: list[IntentEquation] = []
    recurrence_index = blueprint.independent_var.strip() or "n"
    for e in equations:
        lhs = e.lhs
        rhs = _canonicalize_rand_streams(e.rhs)
        if e.form == "discrete_recurrence":
            if re.fullmatch(r"\s*[A-Za-z][A-Za-z0-9_]*\s*", lhs):
                lhs = f"{lhs.strip()}[{recurrence_index}]"
            # Stage 1 naturally writes Euler-Maruyama as X[n+1] = X[n] + ...;
            # the wire recurrence represents the current update as X[idx] with X[idx-k] lags.
            m_next = re.fullmatch(r"\s*([A-Za-z][A-Za-z0-9_]*)\s*\[\s*n\s*\+\s*1\s*\]\s*", lhs)
            if m_next:
                lhs = f"{m_next.group(1)}[{recurrence_index}]"
                rhs = re.sub(r"\[\s*n\s*\]", f"[{recurrence_index}]", rhs)
        if re.search(r"\b(?:dW|dB)\b", rhs):
            stream = rand_stream_next
            rand_stream_next += 1
            rhs = re.sub(r"\b(?:dW|dB)\b", f"sqrt(dt_step) * rand_normal01({stream})", rhs)
            uses_sde_step = True
        if re.search(r"\bdt\b", rhs):
            rhs = re.sub(r"\bdt\b", "dt_step", rhs)
            uses_sde_step = True
        if rhs != e.rhs or lhs != e.lhs:
            sde_eqs.append(e.model_copy(update={"lhs": lhs, "rhs": rhs}))
        else:
            sde_eqs.append(e)
    if uses_sde_step or sde_eqs != equations:
        equations = sde_eqs
        if "dt_step" not in {s.name for s in symbols}:
            indep_unit = next(
                (s.unit for s in symbols if s.name == blueprint.independent_var.strip()),
                "1",
            )
            symbols.append(
                IntentSymbol(
                    name="dt_step",
                    role="constant",
                    unit=indep_unit or "1",
                    value_expr="",
                    domain_low="",
                    domain_high="",
                    positivity="positive",
                    discrete_values=[],
                    provenance="derived",
                    description="Compiler-owned Euler-Maruyama integration step in the independent-variable unit",
                )
            )
            ledger_notes.append("desugared_sde_euler_maruyama:dt_step")

    # Builder LLM leaf capabilities are software proposals, not mathematical equations.
    # External oracle calls such as llm_classify(...) have no executable semantics in the
    # verified kernel and are represented by leaf_extensions/leaf_outputs instead.
    if blueprint.builder_overlay.enabled and blueprint.builder_overlay.leaf_extensions:
        kept_eqs: list[IntentEquation] = []
        dropped_leaf_eqs: list[str] = []
        for e in equations:
            if e.provenance != "user_explicit" and re.search(r"\bllm_[A-Za-z0-9_]*\s*\(", e.rhs):
                dropped_leaf_eqs.append(e.id)
            else:
                kept_eqs.append(e)
        if dropped_leaf_eqs:
            equations = kept_eqs
            ledger_notes.append(f"rerouted_llm_leaf_equations:{','.join(dropped_leaf_eqs)}")

    # Normalize accidental implicit multiplication introduced by prose-style projection.
    # Only identifier-followed-by-parenthesis forms whose identifier is a declared symbol
    # are rewritten; recognized mathematical function calls remain untouched.
    declared_symbol_names = {x.name for x in symbols}
    implicit_eqs: list[IntentEquation] = []
    for e in equations:
        def _mul_repl(match: re.Match[str]) -> str:
            token = match.group(1)
            return f"{token}*(" if token in declared_symbol_names else match.group(0)
        rhs_norm = re.sub(r"\b([A-Za-z][A-Za-z0-9_]*)\s*\(", _mul_repl, e.rhs)
        rhs_norm = re.sub(r"\b(\d+(?:\.\d+)?)\s*\(", r"\1*(", rhs_norm)
        rhs_norm = re.sub(r"\)\s*\(", ")*(", rhs_norm)
        implicit_eqs.append(e if rhs_norm == e.rhs else e.model_copy(update={"rhs": rhs_norm}))
    equations = implicit_eqs

    # Provenance-bearing compiler projections must remain reviewable even when Stage 2
    # omits their ledger rows.  Synthesizing the row preserves the provenance contract
    # without spending a probabilistic repair call on a purely mechanical omission.
    existing_refs = {a.symbol_or_eq_ref for a in assumptions}
    auto_rows: list[IntentAssumption] = []
    auto_index = 0
    for obj_id, prov in [(x.name, x.provenance) for x in symbols] + [(e.id, e.provenance) for e in equations]:
        if prov in ("literature_standard", "assumed_default") and obj_id not in existing_refs:
            auto_index += 1
            auto_rows.append(
                IntentAssumption(
                    id=f"asm_auto_{auto_index}",
                    symbol_or_eq_ref=obj_id,
                    assumption_text=f"{obj_id} is used with declared {prov} provenance.",
                    justification="Compiler-preserved provenance; requires scientific review before reliance.",
                )
            )
            existing_refs.add(obj_id)
    if auto_rows:
        assumptions.extend(auto_rows)
        ledger_notes.append(f"synthesized_provenance_ledger:{len(auto_rows)}")

    # Definition promotion: LLMs often write piecewise input/auxiliary definitions as
    # Definition promotion: LLMs often write piecewise input/auxiliary definitions as
    # Definition promotion: LLMs often write piecewise input/auxiliary definitions as
    # SIMULATION_CONFIG / OPERATING_DOMAIN prose (`R_in(t) = 30 for t < 6`) instead of
    # equation objects.  Promote only syntactically valid assignments into derived
    # algebraic equations; malformed text remains untouched for diagnostics/clarification.
    def _defined_target(lhs_text: str) -> str:
        lhs_s = lhs_text.strip()
        m_ode = re.match(r"^d\(([A-Za-z][A-Za-z0-9_]*)\)/d[A-Za-z][A-Za-z0-9_]*$", lhs_s)
        if m_ode:
            return m_ode.group(1)
        m_rec = re.match(r"^([A-Za-z][A-Za-z0-9_]*)\[", lhs_s)
        if m_rec:
            return m_rec.group(1)
        return lhs_s

    defined_targets = {_defined_target(e.lhs) for e in equations if e.lhs.strip()}
    defined_targets.update(e.solve_for.strip() for e in equations if e.solve_for.strip())
    assign_re = re.compile(
        r"^\s*([A-Za-z][A-Za-z0-9_]*)(?:\(([A-Za-z][A-Za-z0-9_]*)\))?\s*(?<![<>=!])=(?!=)\s*(.+?)(?:\s+for\s+(.+))?\s*$"
    )
    existing_eq_ids = {e.id for e in equations}
    promoted_item_ids: set[str] = set()
    try:
        from invar_agent.nl.expressions import parse_and_validate_expr, parse_predicate

        sym_names_now = {s.name for s in symbols}
        for item in list(new_items):
            if item.role not in ("SIMULATION_CONFIG", "OPERATING_DOMAIN"):
                continue
            m_assign = assign_re.match(item.predicate_expr.strip())
            if not m_assign:
                continue
            sym_name, fn_indep, rhs_text, guard_text = m_assign.groups()
            sym_obj = next((s for s in symbols if s.name == sym_name), None)
            if sym_obj is None or sym_obj.role not in ("input_signal", "auxiliary", "output_metric"):
                continue
            if sym_name in defined_targets:
                continue
            if fn_indep and blueprint.independent_var.strip() and fn_indep != blueprint.independent_var.strip():
                continue
            rhs_val, rhs_diags = parse_and_validate_expr(
                rhs_text,
                declared_symbols=sym_names_now,
                independent_var=blueprint.independent_var,
                collection="intent_items",
                item_id=item.id,
            )
            if rhs_val is None or rhs_diags:
                continue
            guard_text = (guard_text or "").strip()
            if guard_text:
                guard_val, _guard_syms, guard_diags = parse_predicate(
                    guard_text,
                    declared_symbols=sym_names_now,
                    collection="intent_items",
                    item_id=item.id,
                )
                if guard_val is None or guard_diags:
                    continue
            base_eq_id = f"eq_{sym_name}"
            eq_id = base_eq_id
            suffix = 2
            while eq_id in existing_eq_ids:
                eq_id = f"{base_eq_id}_{suffix}"
                suffix += 1
            equations.append(
                IntentEquation(
                    id=eq_id,
                    form="algebraic_explicit",
                    lhs=sym_name,
                    rhs=rhs_text.strip(),
                    solve_for="",
                    regime_condition=guard_text,
                    provenance="derived",
                )
            )
            existing_eq_ids.add(eq_id)
            defined_targets.add(sym_name)
            promoted_item_ids.add(item.id)
            ledger_notes.append(f"promoted_intent_definition:{item.id}->{eq_id}")
    except Exception:
        # Promotion is an optimization/normalization only; never invalidate a blueprint
        # because this zero-token best-effort pass itself encountered unsupported syntax.
        pass
    if promoted_item_ids:
        new_items = [item for item in new_items if item.id not in promoted_item_ids]

    # Eigenvalue/sensitivity-style lambda declarations are analyses, not algebraic symbols.
    analyses_out = list(blueprint.analyses)
    existing_analysis_outputs = {a.output for a in analyses_out if a.output}
    state_names_for_analysis = [s.name for s in symbols if s.role == "state"]
    lambda_symbols = [
        s for s in symbols
        if re.fullmatch(r"(?:lambda|eig|eigenvalue)[A-Za-z0-9_]*", s.name, re.IGNORECASE)
        and s.name not in defined_targets
        and s.role in ("auxiliary", "output_metric")
    ]
    if lambda_symbols and state_names_for_analysis:
        lambda_names = {s.name for s in lambda_symbols}
        symbols = [s for s in symbols if s.name not in lambda_names]
        for s in lambda_symbols:
            if s.name in existing_analysis_outputs:
                continue
            an_id = f"an_{s.name}"
            existing_an_ids = {a.id for a in analyses_out}
            suffix = 2
            while an_id in existing_an_ids:
                an_id = f"an_{s.name}_{suffix}"
                suffix += 1
            analyses_out.append(
                IntentAnalysis(
                    id=an_id,
                    kind="eigenvalues",
                    states=state_names_for_analysis,
                    parameter="",
                    output=s.name,
                )
            )
            ledger_notes.append(f"rerouted_eigenvalue_analysis:{s.name}")

    # `x = 1.5` with x measured in a unit is a constant of that unit, not an equation in a bare number.
    defining = [e.lhs.strip() for e in equations]
    literals = {e.lhs.strip(): e.rhs.strip() for e in equations
                if e.form == "algebraic_explicit" and _covers_horizon(e.regime_condition, blueprint) and defining.count(e.lhs.strip()) == 1
                and re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", e.rhs.strip())}
    mentioned = " ".join([*(f"{e.lhs} {e.solve_for}" for e in equations), *(f.state_name for f in blueprint.families)])
    for index, s in enumerate(symbols):
        value = literals.get(s.name, "")
        if (not value and s.role in ("input_signal", "auxiliary") and not blueprint.builder_overlay.enabled  # else a port
                and re.fullmatch(r"[-+]?\d+(?:\.\d+)?", s.value_expr.strip()) and not re.search(rf"\b{re.escape(s.name)}\b", mentioned)):
            value = s.value_expr.strip()  # a signal given only as a number
        if s.role in ("input_signal", "auxiliary", "parameter", "constant") and value and s.value_expr.strip() in ("", value):
            symbols[index] = s.model_copy(update={"role": "constant", "value_expr": value})
            equations = [e for e in equations if e.lhs.strip() != s.name]
            ledger_notes.append(f"literal_definition_is_constant:{s.name}")

    # `X_end = f  [t == horizon end]` defines nothing at other times: it is the final value of f, and
    # `X_6h = f  [t == 6]` is its value at that instant.
    for e in [e for e in equations if _instant_of(e.regime_condition, blueprint) is not None]:
        name = e.lhs.strip()
        used = " ".join(f"{o.rhs} {o.regime_condition}" for o in equations if o is not e)
        if (e.form != "algebraic_explicit" or [o.lhs.strip() for o in equations].count(name) != 1
                or not any(s.name == name and s.role in ("auxiliary", "output_metric") for s in symbols)
                or re.search(rf"\b{re.escape(name)}\b", used)):
            continue
        equations = [o for o in equations if o is not e]
        symbols = [s for s in symbols if s.name != name]
        if name not in {f.id for f in functionals}:
            op, at = _instant_of(e.regime_condition, blueprint)  # type: ignore[misc]
            functionals.append(IntentFunctional(id=name, op=op, target=e.rhs.strip(), window_low=at, window_high=at))
        ledger_notes.append(f"horizon_instant_definition_is_functional:{name}")

    # `AUC = integral(C, t, 0, 24)` written as an equation is the time integral of C: a functional, not a definition
    # the model can evaluate pointwise.
    for e in list(equations):
        name = e.lhs.strip()
        parts = _integral_call_parts(e.rhs, blueprint.independent_var.strip())
        used = " ".join(f"{o.rhs} {o.regime_condition}" for o in equations if o is not e)
        if (parts is None or e.form != "algebraic_explicit" or e.regime_condition.strip()
                or [o.lhs.strip() for o in equations].count(name) != 1
                or not any(s.name == name and s.role in ("auxiliary", "output_metric") for s in symbols)
                or re.search(rf"\b{re.escape(name)}\b", used)):
            continue
        body, low, high = parts
        equations = [o for o in equations if o is not e]
        symbols = [s for s in symbols if s.name != name]
        if name not in {f.id for f in functionals}:
            functionals.append(IntentFunctional(id=name, op="integral", target=body, window_low=low, window_high=high))
        ledger_notes.append(f"integral_definition_is_functional:{name}")

    # A closed form the model added for a quantity nothing asks for or uses (an analytic cross-check beside the ODEs)
    # computes nothing the request needs, and when it is wrong it blocks the whole compile.
    for e in [] if blueprint.builder_overlay.enabled else list(equations):  # a Builder's derived outputs are its product
        name = e.lhs.strip()
        if (e.provenance == "user_explicit" or e.form != "algebraic_explicit" or e.regime_condition.strip()
                or [o.lhs.strip() for o in equations].count(name) != 1
                or not any(s.name == name and s.role in ("auxiliary", "output_metric") for s in symbols)):
            continue
        elsewhere = " ".join(
            [f"{o.lhs} {o.rhs} {o.regime_condition} {o.solve_for}" for o in equations if o is not e]
            + [i.predicate_expr for i in new_items]
            + [f"{f.id} {f.target}" for f in functionals]
            + [a.model_dump_json() for a in analyses_out]
            + [x.model_dump_json() for x in (*blueprint.families, *blueprint.conservation_pools)]
        )
        if re.search(rf"\b{re.escape(name)}\b", elsewhere):
            continue
        equations = [o for o in equations if o is not e]
        symbols = [s for s in symbols if s.name != name]
        assumptions = [a for a in assumptions if a.symbol_or_eq_ref not in (name, e.id)]
        ledger_notes.append(f"dropped_unused_derived_definition:{name}")

    # A smallest/largest-value search whose output names the sought value itself runs on the condition
    # quoted inside that request, else on the only condition of the whole request.
    for index, an in enumerate(analyses_out):
        declared = {s.name for s in symbols} | {f.id for f in functionals}
        placeholder = {s.name for s in symbols if s.name == an.output and s.role in ("auxiliary", "output_metric")
                       and not s.value_expr.strip() and an.output not in {e.lhs.strip() for e in equations}}
        if an.kind not in ("min_satisfying", "max_satisfying") or an.output in declared - placeholder:
            continue
        declared -= placeholder
        # The sought value is asked either by the output's own name or as the swept parameter itself.
        asks = [i for i in new_items if i.role == "REQUESTED_QUANTITY" and i.predicate_expr.strip() in (an.output, an.parameter)]
        levels = [(i, m.group(1)) for i in new_items if i.role in ("HYPOTHESIS_CLAIM", "REQUESTED_QUANTITY") and i.source_quote
                  and (m := re.match(r"\s*([A-Za-z]\w*)\s*(?:<=|>=|<|>)", i.predicate_expr)) and m.group(1) in declared]
        quoted = [pair for pair in levels if any(pair[0].source_quote in a.source_quote for a in asks)]
        marked = [p for p in levels if (p[0].role, p[0].quantifier) == ("REQUESTED_QUANTITY", "boundary_threshold")]
        # Several conditions need a quote or a marking to tell which one bounds the search; the only condition of
        # the whole request is the one that does.
        levels = quoted or levels if asks else marked or levels
        if len(levels) != 1:
            continue
        level, target = levels[0]
        analyses_out[index] = an.model_copy(update={"output": target})
        symbols = [s for s in symbols if s.name not in placeholder]
        new_items = [i.model_copy(update={"role": "REQUESTED_QUANTITY", "quantifier": "boundary_threshold"}) if i is level else i
                     for i in new_items if i not in asks]
        ledger_notes.append(f"search_level_bound:{an.id}->{target}")

    # Drop genuinely unreferenced, equation-less derived symbols.  A symbol mentioned by
    # any equation, claim, functional, analysis, or Builder port is never pruned.
    ref_text_parts: list[str] = []
    for e in equations:
        ref_text_parts.extend((e.lhs, e.rhs, e.regime_condition))
    for item in new_items:
        ref_text_parts.append(item.predicate_expr)
    for fn in functionals:
        ref_text_parts.append(fn.target)
    for an in analyses_out:
        ref_text_parts.extend(an.states)
        ref_text_parts.extend((an.parameter, an.output))
    overlay0 = blueprint.builder_overlay
    if overlay0 and overlay0.enabled:
        ref_text_parts.extend(overlay0.input_ports + overlay0.output_ports + overlay0.sweep_parameters + overlay0.calibration_targets)
    referenced_names = set().union(*(_IDENT_SCAN_RE.findall(x) for x in ref_text_parts)) if ref_text_parts else set()
    pruned_symbol_names = {
        s.name
        for s in symbols
        if s.role in ("auxiliary", "output_metric")
        and s.name not in defined_targets
        and s.name not in referenced_names
        and not s.value_expr.strip()
        and not s.domain_low.strip()
        and not s.domain_high.strip()
    }
    if pruned_symbol_names:
        symbols = [s for s in symbols if s.name not in pruned_symbol_names]
        assumptions = [a for a in assumptions if a.symbol_or_eq_ref not in pruned_symbol_names]
        ledger_notes.append(f"pruned_unreferenced_derived_symbols:{','.join(sorted(pruned_symbol_names))}")

    # Conservation-pool completion: if N-1 members of a pool have unconditional ODEs and 1 member
    # has no defining equation, derive its exact conservation-implied ODE (or algebraic closure).
    defined_lhs: set[str] = set()
    ode_rhs_by_state: dict[str, str] = {}
    for e in equations:
        lhs_s = e.lhs.strip()
        if e.form == "ode":
            m_ode = re.match(r"^d\(([A-Za-z][A-Za-z0-9_]*)\)/d([A-Za-z][A-Za-z0-9_]*)$", lhs_s)
            if m_ode:
                defined_lhs.add(m_ode.group(1))
                if not e.regime_condition.strip():
                    ode_rhs_by_state[m_ode.group(1)] = e.rhs
        elif e.form == "discrete_recurrence":
            m_rec = re.match(r"^([A-Za-z][A-Za-z0-9_]*)\[", lhs_s)
            if m_rec:
                defined_lhs.add(m_rec.group(1))
        elif e.form in ("implicit_residual", "fixed_point_map") and e.solve_for.strip():
            defined_lhs.add(e.solve_for.strip())
        elif lhs_s:
            defined_lhs.add(lhs_s)
    for fam in blueprint.families:
        defined_lhs.add(fam.state_name)

    indep_name = blueprint.independent_var.strip() or "t"
    existing_eq_ids = {e.id for e in equations}
    sym_role_map = {s.name: s.role for s in symbols}
    for pool in blueprint.conservation_pools:
        if len(pool.members) != len(pool.coefficients) or len(pool.members) < 2:
            continue
        missing = [m for m in pool.members if m not in defined_lhs]
        if len(missing) != 1:
            continue
        m_name = missing[0]
        others = [(m, c) for m, c in zip(pool.members, pool.coefficients) if m != m_name]
        c_m = dict(zip(pool.members, pool.coefficients))[m_name]
        if sym_role_map.get(m_name) == "state" and all(m in ode_rhs_by_state for m, _ in others):
            terms = [f"({c}) * ({ode_rhs_by_state[m]})" for m, c in others]
            rhs_expr = f"-({' + '.join(terms)}) / ({c_m})" if c_m.strip() not in ("1", "1.0") else f"-({' + '.join(terms)})"
            eq_id = f"eq_d{m_name}_conserved"
            suffix = 2
            while eq_id in existing_eq_ids:
                eq_id = f"eq_d{m_name}_conserved_{suffix}"
                suffix += 1
            equations.append(
                IntentEquation(
                    id=eq_id,
                    form="ode",
                    lhs=f"d({m_name})/d{indep_name}",
                    rhs=rhs_expr,
                    solve_for="",
                    regime_condition="",
                    provenance="derived",
                )
            )
            existing_eq_ids.add(eq_id)
            defined_lhs.add(m_name)
            ledger_notes.append(f"derived_conserved_ode:{m_name}")
        elif sym_role_map.get(m_name) in ("auxiliary", "output_metric"):
            terms = [f"({c}) * {m}" for m, c in others]
            rhs_expr = f"(({pool.total_expr}) - ({' + '.join(terms)})) / ({c_m})" if c_m.strip() not in ("1", "1.0") else f"({pool.total_expr}) - ({' + '.join(terms)})"
            eq_id = f"eq_{m_name}_conserved"
            suffix = 2
            while eq_id in existing_eq_ids:
                eq_id = f"eq_{m_name}_conserved_{suffix}"
                suffix += 1
            equations.append(
                IntentEquation(
                    id=eq_id,
                    form="algebraic_explicit",
                    lhs=m_name,
                    rhs=rhs_expr,
                    solve_for="",
                    regime_condition="",
                    provenance="derived",
                )
            )
            existing_eq_ids.add(eq_id)
            defined_lhs.add(m_name)
            ledger_notes.append(f"derived_conserved_alg:{m_name}")

    # Promote value-bearing auxiliary/output_metric symbols with no defining equation to parameter/constant
    promoted_syms: list[IntentSymbol] = []
    for s in symbols:
        if (
            s.role in ("auxiliary", "output_metric")
            and s.name not in defined_lhs
            and (s.value_expr.strip() or (s.domain_low.strip() and s.domain_high.strip()))
        ):
            new_role = "parameter" if (s.domain_low.strip() and s.domain_high.strip()) else "constant"
            promoted_syms.append(s.model_copy(update={"role": new_role}))
            ledger_notes.append(f"promoted_valued_symbol:{s.name}->{new_role}")
        else:
            promoted_syms.append(s)
    symbols = promoted_syms

    # Builder overlay hygiene: keep only declared symbols in port lists & valid leaf_ids in leaf_outputs
    overlay = blueprint.builder_overlay
    if overlay and overlay.enabled:
        decl_set = {s.name for s in symbols}
        leaf_ids = {lf.id for lf in overlay.leaf_extensions}
        leaf_out_names = {lo.name for lo in overlay.leaf_outputs}

        cleaned_leaf_outputs = [lo for lo in overlay.leaf_outputs if lo.leaf_id in leaf_ids]
        if len(cleaned_leaf_outputs) != len(overlay.leaf_outputs):
            advisories.append("Dropped leaf_outputs entries referencing undeclared physics-kernel leaf_ids.")

        cleaned_leaves = []
        for lf in overlay.leaf_extensions:
            valid_ins = [x for x in lf.input_symbols if x in decl_set]
            cleaned_leaves.append(lf if len(valid_ins) == len(lf.input_symbols) else lf.model_copy(update={"input_symbols": valid_ins}))

        cleaned_in = [p for p in overlay.input_ports if p in decl_set]
        if not cleaned_in:
            cleaned_in = [s.name for s in symbols if s.role in ("parameter", "input_signal")]

        cleaned_out = [p for p in overlay.output_ports if p in decl_set and p not in leaf_out_names]
        if not cleaned_out:
            cleaned_out = [s.name for s in symbols if s.role in ("output_metric", "state")]

        cleaned_sweep = [p for p in overlay.sweep_parameters if p in decl_set]
        cleaned_cal = [p for p in overlay.calibration_targets if p in decl_set]
        valid_db_syms = decl_set | ({blueprint.independent_var.strip()} if blueprint.independent_var.strip() else set())
        cleaned_dbs = [db for db in overlay.dataset_bindings if db.symbol in valid_db_syms]

        overlay = overlay.model_copy(
            update={
                "input_ports": cleaned_in,
                "output_ports": cleaned_out,
                "sweep_parameters": cleaned_sweep,
                "calibration_targets": cleaned_cal,
                "dataset_bindings": cleaned_dbs,
                "leaf_extensions": cleaned_leaves,
                "leaf_outputs": cleaned_leaf_outputs,
            }
        )

    # In purely algebraic models (no ODE, no PDE families, no discrete recurrence), a bounded
    # symbol tagged role="independent" (e.g. swept current I in [0.5, 5.0]) is a swept parameter.
    has_time_or_step = (
        any(e.form in ("ode", "discrete_recurrence") for e in equations)
        or bool(blueprint.families)
    )
    indep_var_out = blueprint.independent_var
    if not has_time_or_step:
        alg_syms: list[IntentSymbol] = []
        referenced_text = " ".join(
            [f"{e.lhs} {e.rhs} {e.regime_condition} {e.solve_for}" for e in equations]
            + [f"{f.state_name} {f.rhs_expr}" for f in blueprint.families]
            + [f"{f.target}" for f in functionals]
            + [i.predicate_expr for i in new_items]
            + [f"{a.parameter} {' '.join(a.states)}" for a in analyses_out]
        )
        for s in symbols:
            if s.role == "independent" and not re.search(rf"(?<![A-Za-z0-9_]){re.escape(s.name)}(?![A-Za-z0-9_])", referenced_text):
                # A time axis nothing refers to carries no mathematical content in an algebraic model;
                # keeping it as a parameter would only invite case-only name collisions (t vs T).
                if indep_var_out == s.name:
                    indep_var_out = ""
                assumptions = [a.model_copy(update={"symbol_or_eq_ref": "root"}) if a.symbol_or_eq_ref == s.name else a
                               for a in assumptions]
                ledger_notes.append(f"dropped_unreferenced_algebraic_independent:{s.name}")
                continue
            if s.role == "independent" and s.domain_low.strip() and s.domain_high.strip():
                alg_syms.append(s.model_copy(update={"role": "parameter"}))
                if indep_var_out == s.name:
                    indep_var_out = ""
                ledger_notes.append(f"promoted_algebraic_independent_to_parameter:{s.name}")
            else:
                alg_syms.append(s)
        symbols = alg_syms

    # `solve_for` names the unknown. A value the model wrote on it that the request never states is a placeholder, and left
    # there it would be the answer: the equation would not be solved and the placeholder would be reported as the result.
    stated = {m for m in re.findall(r"\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", user_prompt or "")}
    unknown_names = {e.solve_for.strip() for e in equations if e.form == "implicit_residual" and e.solve_for.strip()}
    for index, s in enumerate(symbols):
        if (s.name in unknown_names and s.role in ("independent", "parameter", "constant", "input_signal")
                and s.value_expr.strip() and s.value_expr.strip().lstrip("+-") not in stated):
            symbols[index] = s.model_copy(update={"role": "auxiliary", "value_expr": ""})
            if indep_var_out == s.name:
                indep_var_out = ""
            ledger_notes.append(f"solved_for_symbol_is_unknown:{s.name}")

    # Rounded literature/default reference values are provenance evidence, while a
    # governing equation for the same symbol is the authoritative mathematical object.
    # Keep user-explicit values locked; exact-consistency pruning handles those.
    target_names_norm = {
        re.sub(r"\s+", "", e.lhs).split("[", 1)[0]
        for e in equations
        if e.form in ("algebraic_explicit", "monte_carlo_estimand") and not e.regime_condition
    }
    # A binding written twice identically (`S = (10/33)^2` as value and as equation) loses nothing
    # when the equation keeps it, so it is demoted even when the user stated it.
    restated = {
        (re.sub(r"\s+", "", e.lhs), re.sub(r"\s+", "", e.rhs))
        for e in equations
        if e.form == "algebraic_explicit" and not e.regime_condition
    }
    symbols = [
        s.model_copy(update={"value_expr": "", "role": "auxiliary", "provenance": "derived"})
        if (
            s.role in ("constant", "parameter")
            and s.value_expr.strip()
            and re.sub(r"\s+", "", s.name) in target_names_norm
            and (
                s.provenance != "user_explicit"
                or (re.sub(r"\s+", "", s.name), re.sub(r"\s+", "", s.value_expr)) in restated
            )
        )
        else s
        for s in symbols
    ]

    equation_targets = {
        re.sub(r"\s+", "", e.lhs)
        for e in equations
        if e.form in ("algebraic_explicit", "monte_carlo_estimand")
    }
    equation_targets.update(e.solve_for.strip() for e in equations if e.solve_for.strip())
    kept_equations = []
    for e in equations:
        target_norm = re.sub(r"\s+", "", e.lhs).split("[", 1)[0]
        comparator_rhs = re.search(r"(?<![<>=!])>=|<=|(?<![<>=!])>|<|==|!=", e.rhs)
        referenced_elsewhere = any(
            other is not e and re.search(rf"\b{re.escape(target_norm)}\b", other.rhs)
            for other in equations
        )
        call_names = set(re.findall(r"\b([A-Za-z][A-Za-z0-9_]*)\s*\(", e.rhs))
        declared_names = {re.sub(r"\s+", "", sym.name) for sym in symbols}
        known_calls = set(FUNCTION_REGISTRY) | {"ln", "log", "sqrt", "exp", "sin", "cos", "tan", "abs", "min", "max", "rand_normal01"}
        unknown_call = bool((call_names - {"d"}) - declared_names - known_calls)
        if (comparator_rhs or unknown_call) and not referenced_elsewhere and e.form == "algebraic_explicit":
            ledger_notes.append(f"dropped_uninterpreted_derived_equation:{e.id}")
            continue
        kept_equations.append(e)
    equations = kept_equations
    symbols = [
        s.model_copy(update={"role": "constant"})
        if (
            s.role == "auxiliary"
            and s.value_expr.strip()
            and re.sub(r"\s+", "", s.name) not in equation_targets
        )
        else s
        for s in symbols
    ]

    question_kind_out = blueprint.question_kind
    if question_kind_out == "COMPUTE" and any(i.role == "HYPOTHESIS_CLAIM" for i in new_items):
        question_kind_out = "UNIVERSAL"
        ledger_notes.append("promoted_compute_to_universal:hypothesis_claim")

    # A ledger note about an object that no longer exists (dropped, renamed or never written) documents nothing the
    # compiler uses; keeping it only fails the structure check, so it is removed and reported.
    ref_targets = (
        {s.name for s in symbols}
        | {e.id for e in equations}
        | {f.id for f in functionals}
        | {i.id for i in new_items}
        | {a.id for a in analyses_out}
        | {f.id for f in blueprint.families}
        | {p.id for p in blueprint.conservation_pools}
        | {x.id for x in overlay.leaf_extensions}
        | {x.name for x in overlay.leaf_outputs}
        | {"root"}
    )
    live_assumptions = [a for a in assumptions if a.symbol_or_eq_ref in ref_targets]
    for a in assumptions:
        if a.symbol_or_eq_ref not in ref_targets:
            ledger_notes.append(f"dropped_dangling_assumption:{a.id}")
    assumptions = live_assumptions

    # A value the request pins (`k == 0.08`) is the whole domain of that parameter: a range the model wrote beside it
    # would let a claim over the domain be refuted at values nobody asked about.
    pinned: dict[str, float] = {}
    for item in new_items:
        found = re.fullmatch(r"\s*([A-Za-z_]\w*)\s*==?\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*", item.predicate_expr)
        if item.role == "OPERATING_DOMAIN" and item.provenance == "user_explicit" and found:
            pinned[found.group(1)] = float(found.group(2))
    # A request that gives a value and says nothing of ranges or sweeps has no domain for it: bounds the model adds that
    # appear nowhere in the request are its own, and a claim over them is refuted where nobody asked.
    sentences = [x for x in re.split(r"(?<!\d)[.;?!"+chr(10)+r"]|[.;?!](?!\d)", user_prompt or "") if x.strip()]
    named = {name for item in new_items if item.role in ("OPERATING_DOMAIN", "SIMULATION_CONFIG")
             for name in re.findall(r"[A-Za-z_]\w*", item.predicate_expr)}
    for index, s in enumerate(symbols):
        try:
            value = float(s.value_expr)
        except ValueError:
            continue
        if s.role not in ("parameter", "constant") or not (s.domain_low.strip() or s.domain_high.strip()):
            continue
        # Only what the request says about this symbol counts: a range word or a number elsewhere in the request
        # (`P(0)`, `100%`, "each dose") says nothing about the bounds the model chose for it.
        about = [x for x in sentences if re.search(rf"(?<![A-Za-z_\d]){re.escape(s.name)}(?![A-Za-z_\d])", x)] or sentences
        sweeps = any(_RANGE_WORDS.search(x) for x in about)
        prompt_numbers = _written_numbers(" ".join(about))
        invented = (not sweeps and s.provenance == "user_explicit" and s.name not in named and _number_in(s.value_expr, prompt_numbers)
                    and not any(_number_in(b, prompt_numbers) for b in (s.domain_low, s.domain_high)))
        if pinned.get(s.name) == value or invented:
            symbols[index] = s.model_copy(update={"domain_low": "", "domain_high": ""})
            ledger_notes.append(f"domain_pinned_by_request:{s.name}")

    updated = blueprint.model_copy(
        update={
            "question_kind": question_kind_out,
            "independent_var": indep_var_out,
            "symbols": symbols,
            "equations": equations,
            "functionals": functionals,
            "intent_items": new_items,
            "analyses": analyses_out,
            "assumptions_ledger": assumptions,
            "builder_overlay": overlay,
        }
    )
    return NormalizationResult(
        blueprint=updated,
        advisories=tuple(advisories),
        temporal_functional_bindings=temporal_bindings,
        ledger_notes=tuple(ledger_notes),
    )


def _integral_call_parts(rhs: str, independent_var: str) -> tuple[str, str, str] | None:
    """`integral(body, t, low, high)` as (body, low, high) when it is the whole right-hand side, else None."""
    text = rhs.strip()
    m = re.fullmatch(r"integral\s*\((.*)\)", text, flags=re.S)
    if m is None:
        return None
    args, depth, start = [], 0, 0
    inner = m.group(1)
    for i, ch in enumerate(inner):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == "," and depth == 0:
            args.append(inner[start:i].strip())
            start = i + 1
    args.append(inner[start:].strip())
    if len(args) != 4 or args[1] != independent_var or depth != 0:
        return None
    # `C(t)` has usually been rewritten as `C*(t)` by the implicit-product step above
    body = re.sub(rf"\b([A-Za-z_]\w*)\s*(?:\*\s*)?\(\s*{re.escape(independent_var)}\s*\)", r"\1", args[0])
    return body, args[2], args[3]


def _fix_leading_slash_unit(unit: str) -> str:
    """`/kWh` -> `1/kWh`: a bare reciprocal unit is not valid grammar but its meaning is unambiguous."""
    u = unit.strip()
    return "1" + u if u.startswith("/") else unit


def _covers_horizon(guard: str, blueprint: IntentBlueprint) -> bool:
    """An empty guard, or a conjunction of non-strict time bounds that the whole horizon satisfies."""
    time = blueprint.independent_var.strip()
    for part in filter(None, (p.replace(" ", "") for p in re.split(r"\band\b", guard))):
        m = re.fullmatch(r"(.+?)(<=|>=)(.+)", part)
        if m is None or time not in (m.group(1), m.group(3)):
            return False
        bound = m.group(3) if m.group(1) == time else m.group(1)
        lower = (m.group(2) == ">=") == (m.group(1) == time)
        try:
            gap = float(blueprint.horizon_low if lower else blueprint.horizon_high) - float(bound)
        except ValueError:
            return False
        if gap < 0 if lower else gap > 0:
            return False
    return True


def _instant_of(guard: str, blueprint: IntentBlueprint) -> tuple[str, str] | None:
    """`t == c` inside the horizon as ("final", "") at its end or ("point", c) elsewhere; None for any other guard."""
    m = re.fullmatch(r"(\w+)\s*==\s*(\d+(?:\.\d+)?)", guard.strip())
    try:
        if m is None or m.group(1) != blueprint.independent_var.strip():
            return None
        at = float(m.group(2))
        if at == float(blueprint.horizon_high):
            return "final", ""
        return ("point", m.group(2)) if float(blueprint.horizon_low) <= at < float(blueprint.horizon_high) else None
    except ValueError:
        return None


def pre_normalize_raw_blueprint(raw: dict[str, Any]) -> dict[str, Any]:
    """Deterministic lossless pre-validation cleanup on raw Stage 2 JSON before Pydantic validation.

    - Coerces numeric JSON scalars (`int`/`float`) to `str` on string-typed schema fields
      (e.g. `value_expr`, `domain_low`, `domain_high`, `horizon_low`, `horizon_high`, `total_expr`).
    - Drops redundant `role == "constant"` declarations of built-in math constants (`pi`, `e`)
      and any `assumptions_ledger` entries referencing them.
    - Disambiguates duplicate `id` values in `equations` and `assumptions_ledger` (`_2`, `_3`, ...).
    """
    if not isinstance(raw, dict):
        return raw
    out = copy.deepcopy(raw)
    remap_identifiers(out)

    def _to_str(v: Any) -> Any:
        if v is None:
            return ""
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return str(v)
        return v

    for rk in ("horizon_low", "horizon_high", "independent_var", "problem_summary"):
        if rk in out:
            out[rk] = _to_str(out[rk])

    # A `families` entry owns the dynamics of its field: a duplicate `d(F)/dt = ...ddx(...)` ode
    # equation (spatial operators are legal only inside families.rhs_expr) is redundant, so drop it.
    fam_states = {
        str(f.get("state_name", "")).strip()
        for f in (out.get("families") or [])
        if isinstance(f, dict) and f.get("state_name")
    }
    if fam_states and isinstance(out.get("equations"), list):
        out["equations"] = [
            e for e in out["equations"]
            if not (
                isinstance(e, dict)
                and e.get("form") == "ode"
                and re.fullmatch(r"d\(\s*([A-Za-z_]\w*)\s*\)\s*/\s*d[A-Za-z_]\w*", str(e.get("lhs", "")).strip())
                and re.fullmatch(r"d\(\s*([A-Za-z_]\w*)\s*\)\s*/\s*d[A-Za-z_]\w*", str(e.get("lhs", "")).strip()).group(1) in fam_states
            )
        ]

    # 1. Coerce numeric scalars on symbols + drop built-in constant re-declarations ("pi", "e")
    dropped_builtins: set[str] = set()
    syms = out.get("symbols")
    if isinstance(syms, list):
        kept_syms = []
        for s in syms:
            if not isinstance(s, dict):
                kept_syms.append(s)
                continue
            if is_builtin_redeclaration(s):
                dropped_builtins.add(str(s.get("name")))
                continue
            sc = dict(s)
            for sk in ("value_expr", "domain_low", "domain_high", "unit", "description"):
                if sk in sc:
                    sc[sk] = _to_str(sc[sk])
            if isinstance(sc.get("unit"), str):
                sc["unit"] = _fix_leading_slash_unit(sc["unit"])
            if isinstance(sc.get("discrete_values"), list):
                sc["discrete_values"] = [_to_str(x) for x in sc["discrete_values"]]
            kept_syms.append(sc)
        out["symbols"] = kept_syms

    # 1b. If a functional id collides with a declared symbol that has no defining equation,
    # drop the redundant symbol declaration (IntentFunctional already defines that output symbol).
    funcs_raw = out.get("functionals")
    eqs_raw = out.get("equations")
    if isinstance(funcs_raw, list) and isinstance(out.get("symbols"), list):
        func_ids_raw = {str(f.get("id", "")) for f in funcs_raw if isinstance(f, dict) and f.get("id")}
        if func_ids_raw:
            eq_lhs_raw = {
                str(e.get("lhs", "")).strip()
                for e in (eqs_raw if isinstance(eqs_raw, list) else [])
                if isinstance(e, dict)
            }
            out["symbols"] = [
                s for s in out["symbols"]
                if not (
                    isinstance(s, dict)
                    and str(s.get("name", "")) in func_ids_raw
                    and str(s.get("name", "")) not in eq_lhs_raw
                )
            ]

    # 2. Coerce numeric scalars on pools/functionals/intent_items and normalize
    # near-miss enum literals before Pydantic validation.  Unknown literals otherwise
    # trigger a whole-blueprint re-ask, which is non-deterministic and can re-roll roles.
    valid_config_keys = {
        "none", "min_steps", "max_step_size", "rel_tol", "abs_tol", "mc_samples",
        "seed", "grid_points", "confidence_alpha", "max_iterations",
    }
    config_aliases = {"max_steps": "max_step_size", "steps": "min_steps", "dt": "max_step_size"}
    valid_slot_kinds = {
        "bespoke_data_adapter", "domain_visualization", "workflow_glue", "narrative_documentation",
    }
    slot_aliases = {"scientific_compute": "workflow_glue", "compute": "workflow_glue", "visualization": "domain_visualization"}

    for col, fields in (
        ("conservation_pools", ("total_expr",)),
        ("functionals", ("window_low", "window_high")),
        ("intent_items", ("predicate_expr", "unit", "source_quote")),
    ):
        items = out.get(col)
        if isinstance(items, list):
            fixed = []
            for item in items:
                if isinstance(item, dict):
                    ic = dict(item)
                    for fk in fields:
                        if fk in ic:
                            ic[fk] = _to_str(ic[fk])
                    if col == "intent_items" and isinstance(ic.get("config_key"), str):
                        ck = ic["config_key"].strip()
                        if ck and ck not in valid_config_keys:
                            ic["config_key"] = config_aliases.get(
                                ck,
                                (difflib.get_close_matches(ck, sorted(valid_config_keys), n=1, cutoff=0.72) or ["none"])[0],
                            )
                    if col == "intent_items" and ic.get("provenance") not in ("user_explicit", "derived_from_user"):
                        ic["provenance"] = "derived_from_user"  # claims are user-derived by construction
                    if isinstance(ic.get("unit"), str):
                        ic["unit"] = _fix_leading_slash_unit(ic["unit"])
                    if col == "conservation_pools" and isinstance(ic.get("coefficients"), list):
                        ic["coefficients"] = [_to_str(c) for c in ic["coefficients"]]
                    fixed.append(ic)
                else:
                    fixed.append(item)
            out[col] = fixed

    overlay = out.get("builder_overlay")
    if isinstance(overlay, dict):
        ov = dict(overlay)
        leaves = ov.get("leaf_extensions")
        if isinstance(leaves, list):
            fixed_leaves = []
            for leaf in leaves:
                if isinstance(leaf, dict):
                    lc = dict(leaf)
                    sk = lc.get("slot_kind")
                    if isinstance(sk, str) and sk.strip() and sk.strip() not in valid_slot_kinds:
                        sk_s = sk.strip()
                        lc["slot_kind"] = slot_aliases.get(
                            sk_s,
                            (difflib.get_close_matches(sk_s, sorted(valid_slot_kinds), n=1, cutoff=0.55) or ["workflow_glue"])[0],
                        )
                    fixed_leaves.append(lc)
                else:
                    fixed_leaves.append(leaf)
            ov["leaf_extensions"] = fixed_leaves
        out["builder_overlay"] = ov

    # 3. Disambiguate duplicate ids in equations and assumptions_ledger + coerce str fields
    for col in ("equations", "assumptions_ledger"):
        items = out.get(col)
        if not isinstance(items, list):
            continue
        seen: set[str] = set()
        new_items = []
        for item in items:
            if not isinstance(item, dict):
                new_items.append(item)
                continue
            if col == "assumptions_ledger" and dropped_builtins and item.get("symbol_or_eq_ref") in dropped_builtins:
                continue
            ic = dict(item)
            for fk in ("lhs", "rhs", "solve_for", "regime_condition", "assumption_text", "justification", "symbol_or_eq_ref"):
                if fk in ic:
                    ic[fk] = _to_str(ic[fk])
            iid = str(ic.get("id", ""))
            if iid and iid in seen:
                suffix = 2
                cand = f"{iid}_{suffix}"
                while cand in seen:
                    suffix += 1
                    cand = f"{iid}_{suffix}"
                ic["id"] = cand
                iid = cand
            if iid:
                seen.add(iid)
            new_items.append(ic)
        out[col] = new_items

    return out
