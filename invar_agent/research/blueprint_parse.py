"""Relocated blueprint parsing/normalization closure (subject to Sprint 1 fixed-point collapse)."""

from __future__ import annotations

import copy
import json
import math
import re
from typing import Any, Dict, List, Optional, Tuple

from ..schemas.research import ResearchBlueprint
from .slot_schema import observable_name

_BLUEPRINT_FIELDS = {
    "blueprint_id", "title", "falsifiable_hypothesis", "search_queries",
    "contracts", "code_template", "max_feedback_rounds", "verified_layers",
    "target_research_stages", "stage_objectives", "current_stage",
    "evolution_history", "unified_module_code", "feasibility", "variable_map",
    "slot_roles", "typed_slots", "structured_evidence", "extracted_constants",
    "ihcg_evidence", "research_prompt", "constants", "derived_expressions",
    "assumptions_ledger", "formal_spec",
}
_CONTRACT_FIELDS = {
    "contract_id", "target_backend", "timeout_seconds", "invariants",
    "max_memory_mb", "initial_values", "initial_state", "dt", "steps",
}
_INVARIANT_FIELDS = {"variable_name", "assertion", "tolerance"}
_BACKENDS = {"rust_hin", "cpp", "cuda", "multi_variant"}


def _as_float_list(value: Any) -> Optional[List[float]]:
    """Coerce a numeric list (int/float/str entries) to floats; None if not a list."""
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        return None
    out: List[float] = []
    for item in value:
        if isinstance(item, bool):
            return None
        try:
            out.append(float(item))
        except (TypeError, ValueError):
            return None
    return out


def _sanitize_invariant_assertion(expr: str) -> Optional[str]:
    """Deterministically normalize an LLM-emitted invariant assertion into valid Python eval syntax."""
    import ast as _ast

    s = str(expr or "").strip()
    if not s:
        return None
    s = s.replace("&&", " and ").replace("||", " or ").replace("^", "**")
    s = s.rstrip(".;, ")
    # Strip trailing parenthetical label like `state[4] <= 1e-14 (trace_error_max)`
    s = re.sub(r"\s+\([A-Za-z_][A-Za-z0-9_ ]*\)$", "", s).strip()
    try:
        _ast.parse(s, mode="eval")
        return s
    except SyntaxError:
        # Try extracting a clean comparison over state/initial/trace_min/trace_max/telemetry
        m = re.search(
            r"((?:abs\s*\([^)]+\)|(?:state|initial|trace_min|trace_max|telemetry)\[[^\]]+\])\s*(?:<=|>=|<|>|==|!=)\s*[A-Za-z0-9_.\[\]'\"+\-*/() ]+)",
            s,
        )
        if m:
            cand = m.group(1).strip().rstrip(".;, ")
            try:
                _ast.parse(cand, mode="eval")
                return cand
            except SyntaxError:
                pass
    return None


def _coerce_contract(raw: Any, index: int) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    contract: Dict[str, Any] = {k: raw[k] for k in _CONTRACT_FIELDS if k in raw}
    contract["contract_id"] = str(contract.get("contract_id") or f"contract_{index + 1}")[:120]
    backend = str(contract.get("target_backend") or "cpp").strip().lower()
    contract["target_backend"] = backend if backend in _BACKENDS else "cpp"
    try:
        contract["timeout_seconds"] = max(1.0, min(300.0, float(contract.get("timeout_seconds", 30.0))))
        raw_dt = float(contract.get("dt", 0.01))
        contract["dt"] = max(1e-12, min(1e8, raw_dt if raw_dt > 0.0 else 0.01))
        contract["steps"] = max(1, min(100000, int(contract.get("steps", 1000))))
        contract["max_memory_mb"] = max(64, min(8192, int(contract.get("max_memory_mb", 1024))))
    except (TypeError, ValueError):
        return None
    raw_iv = contract.get("initial_values")
    if isinstance(raw_iv, dict):
        iv_clean: Dict[str, float] = {}
        for k, v in raw_iv.items():
            if len(iv_clean) >= 4096:
                break
            ks = str(k).strip()[:120]
            if not ks:
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if fv == fv and abs(fv) != float("inf"):
                iv_clean[ks] = fv
        if iv_clean:
            contract["initial_values"] = iv_clean
        else:
            contract.pop("initial_values", None)
    else:
        contract.pop("initial_values", None)
    initial = _as_float_list(contract.get("initial_state"))
    if initial is not None:
        contract["initial_state"] = initial[:4096]
    else:
        contract.pop("initial_state", None)
    invariants = []
    for inv in contract.get("invariants") or []:
        if not isinstance(inv, dict):
            continue
        cleaned = {k: inv[k] for k in _INVARIANT_FIELDS if k in inv}
        cleaned["variable_name"] = str(cleaned.get("variable_name") or "value")[:120]
        raw_assert = str(cleaned.get("assertion") or "")[:2000]
        sanitized = _sanitize_invariant_assertion(raw_assert)
        cleaned["assertion"] = sanitized if sanitized else "telemetry['finite'] == 1.0"
        try:
            cleaned["tolerance"] = float(cleaned.get("tolerance", 1e-6))
        except (TypeError, ValueError):
            cleaned["tolerance"] = 1e-6
        if cleaned["assertion"]:
            invariants.append(cleaned)
    if not invariants:
        return None
    contract["invariants"] = invariants
    return contract


def _sanitize_raw_blueprint_dict(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Pre-validation normalisation of a raw LLM blueprint dict.

    Handles missing optional fields, trims excessive strings and coerces
    integer/float lists so pydantic validation never crashes on long titles,
    unsafe identifiers or minor type drift.
    """
    if not isinstance(raw, dict):
        return {}
    out = dict(raw)
    # Identifiers: slugify instead of failing on spaces/special characters.
    for key, fallback in (("blueprint_id", "blueprint_unnamed"),):
        if key in out:
            from invar_agent.schemas.research import _slugify
            out[key] = _slugify(out.get(key), fallback=fallback)
    # Title: collapse whitespace and truncate before the schema validator runs.
    if "title" in out and out.get("title") is not None:
        title = " ".join(str(out["title"]).strip().split())
        if len(title) > 120:
            title = title[:117] + "..."
        out["title"] = title or "Untitled Research Blueprint"
    # Numeric list fields: coerce int/float/string entries to floats.
    if "initial_state" in out:
        coerced = _as_float_list(out.get("initial_state"))
        if coerced is not None:
            out["initial_state"] = coerced[:4096]
        else:
            out.pop("initial_state", None)
    return out



_CANON_SLOT_RE = re.compile(r"(?<![A-Za-z0-9_])(?:state|buf\.data|data)\[(\d+)\]")
_CANON_REWRITE_RE = re.compile(
    r"(?P<prefix>\b(?:state|initial|trace_min|trace_max|buf\.data|data))\[(?P<slot>\d+)\]")
_CANON_OBSERVABLE_TOKENS = (
    "error", "err", "drift", "purity", "entropy", "energy", "eigen", "roundtrip",
    "trace", "max", "min", "observable", "metric", "loss", "fidelity",
    "infidelity", "distance", "residual", "violation", "bound",
)
_CANON_STAGE_RE = re.compile(r"^(?:c|stage)(\d+)(?:[a-z](?=[_-])|[_-])", re.IGNORECASE)


def _canon_stage_index(contract_id: str) -> int:
    m = _CANON_STAGE_RE.match(contract_id or "")
    return int(m.group(1)) if m else 1


def _canon_observable_name(name: str, variable_map: Optional[Dict[str, int]] = None) -> bool:
    low = str(name or "").lower().strip()
    if not low or low in {"value", "state", "buf", "data", "finite", "finiteness", "finite_all"}:
        return False
    return True


def _canon_slots_in_text(text: str) -> List[int]:
    return [int(m.group(1)) for m in _CANON_SLOT_RE.finditer(text or "")]


def _canon_rewrite_slots(text: str, old: int, new: int) -> str:
    def repl(m: "re.Match[str]") -> str:
        if int(m.group("slot")) == int(old):
            return f"{m.group('prefix')}[{int(new)}]"
        return m.group(0)
    return _CANON_REWRITE_RE.sub(repl, text or "")


def _canon_alloc_slot(assigned: set, reserved: set) -> int:
    for cand in range(16, 4096):
        if cand not in assigned and cand not in reserved:
            return cand
    return max(assigned | reserved | {15}) + 1


_CANON_SEMANTIC_SUFFIXES = (
    "_finite", "_positivity", "_nonnegative", "_window",
    "_trace_rho2", "_bound", "_limit", "_max", "_min", "_current", "_val",
    "_check", "_error", "_err", "_drift",
)
# Concept buckets: every single-slot inequality constrained to machine
# precision (|tol| <= 1e-6) is classified by domain root tokens so the SAME
# physical quantity measured under different stage-specific names
# (``energy_drift_max`` vs ``unified_energy_drift``) shares one canonical slot.
_CONCEPT_BUCKETS: Tuple[Tuple[str, Tuple[str, ...], str, Tuple[str, ...]], ...] = (
    ("ENERGY_DRIFT", ("energy", "hamiltonian", "h_energy"), "le",
     ("drift", "err", "error", "residual", "bound", "violation")),
    ("ENTROPY_MONOTONE_LOWER", ("entropy", "s_entropy", "lyapunov"), "ge",
     ("monotone", "step", "min", "prod")),
    ("ENTROPY_DRIFT_UPPER", ("entropy", "s_entropy", "lyapunov", "spohn"), "le",
     ("drift", "monotone", "increase", "err", "error", "residual", "max")),
    ("TRACE_DRIFT", ("trace",), "le",
     ("drift", "err", "error", "max", "residual", "hold", "conservation")),
    ("ROUNDTRIP_ERROR", ("roundtrip", "revers", "chiasmus"), "le",
     ("roundtrip", "revers", "chiasmus", "err", "error", "drift")),
    ("UNIT_UPPER_BOUND", ("purity", "closed_energy", "norm"), "le",
     ("purity", "closed_energy", "norm", "bound", "upper", "max", "hold")),
    ("POSITIVITY_MIN_EIG", ("positivity", "eigenvalue", "lambda_min"), "ge",
     ("positivity", "eigenvalue", "lambda_min", "min")),
)


def concept_bucket_key(name: str, assertion: str
                       ) -> Optional[Tuple[str, str, str, int]]:
    """Canonical physical-concept key ``(bucket, direction, stem, slot)``.

    Only single-slot machine-precision inequalities qualify (``state[k] <= tol``
    or ``state[k] >= -tol`` with ``abs(tol) <= 1e-6``). Returns ``None`` for
    everything else so ordinary observables keep the legacy semantic key.
    """
    low = str(name or "").lower().strip()
    if not low:
        return None
    slots = _canon_slots_in_text(assertion or "")
    distinct_slots = sorted(set(slots))
    if len(distinct_slots) != 1 or len(slots) != 1:
        return None
    slot = distinct_slots[0]
    if slot in (0, 1, 2, 3):
        return None
    bound = re.search(r"(?:state|buf\.data|data)\[\d+\]\s*(?:<=|>=|<|>)\s*([0-9.eE+-]+)",
                      assertion or "")
    if bound is None:
        return None
    try:
        val = float(bound.group(1))
        is_zero_tol = abs(val) <= 1e-6
        is_unit_tol = abs(val - 1.0) <= 1e-6
        if not (is_zero_tol or is_unit_tol):
            return None
    except ValueError:
        return None
    direction = _canon_bound_direction(assertion)
    if direction not in {"le", "ge"}:
        return None
    stem = _canon_semantic_stem(low)
    for bucket, roots, bucket_dir, tokens in _CONCEPT_BUCKETS:
        if bucket_dir != direction:
            continue
        if bucket == "UNIT_UPPER_BOUND" and not is_unit_tol:
            continue
        if bucket != "UNIT_UPPER_BOUND" and not is_zero_tol:
            continue
        if bucket == "POSITIVITY_MIN_EIG" and any(
                bad in low for bad in ("violation", "rk4", "euler")):
            continue
        if not any(tok in low or tok in stem for tok in roots):
            continue
        if not any(tok in low for tok in tokens):
            continue
        return bucket, direction, stem, slot
    return None


_CONCEPT_REMAP_RE = re.compile(
    r"(?<![A-Za-z_])(?P<prefix>state|buf\.data|buf|data)\[(?P<slot>\d+)\]")


def concept_bucket_slot_map(contracts: List[Dict[str, Any]]
                            ) -> Tuple[Dict[int, int], List[str]]:
    """Map later-stage concept slots onto the first stage's slot per bucket.

    Contracts are visited in stage order; the first slot claimed for a
    concept bucket stays canonical and every later slot in the same bucket is
    remapped to it. Returns ``(remap, notes)`` where ``remap`` maps an old slot
    index to its canonical slot index (only entries that actually change).
    """
    ordered = sorted(
        enumerate(contracts or []),
        key=lambda kv: (_canon_stage_index(str(kv[1].get("contract_id") or "")), kv[0]))
    bucket_slot: Dict[Tuple[str, str], int] = {}
    remap: Dict[int, int] = {}
    notes: List[str] = []
    for _idx, contract in ordered:
        if not isinstance(contract, dict):
            continue
        for inv in contract.get("invariants") or []:
            if not isinstance(inv, dict):
                continue
            key = concept_bucket_key(str(inv.get("variable_name") or ""),
                                     str(inv.get("assertion") or ""))
            if key is None:
                continue
            bucket, direction, _stem, slot = key
            if slot in (0, 1, 2, 3):
                continue
            claim = (bucket, direction, _stem) if bucket == "POSITIVITY_MIN_EIG" else (bucket, direction)
            canonical = bucket_slot.setdefault(claim, slot)
            if canonical in (0, 1, 2, 3):
                continue
            if slot != canonical:
                remap[slot] = canonical
                notes.append(
                    f"concept slot unified: {inv.get('variable_name')} "
                    f"state[{slot}] -> state[{canonical}] ({bucket})")
    return remap, notes


def apply_concept_bucket_remap(contracts: List[Dict[str, Any]],
                               remap: Dict[int, int]) -> List[Dict[str, Any]]:
    """Rewrite every ``state[k]``/``buf.data[k]`` reference per ``remap``."""
    if not remap:
        return contracts

    def rewrite(text: str) -> str:
        slots = set(_canon_slots_in_text(text))
        if len({remap.get(slot, slot) for slot in slots}) < len(slots):
            raise ValueError(f'SLOT_SCHEMA_ERROR: remap would merge distinct operands: {text}')
        def repl(m: "re.Match[str]") -> str:
            slot = int(m.group("slot"))
            return f"{m.group('prefix')}[{remap.get(slot, slot)}]"
        return _CONCEPT_REMAP_RE.sub(repl, text or "")

    updates = []
    for contract in contracts or []:
        if not isinstance(contract, dict):
            continue
        for inv in contract.get("invariants") or []:
            if isinstance(inv, dict) and "assertion" in inv:
                updates.append((inv, rewrite(str(inv.get("assertion") or ""))))
    for inv, assertion in updates:
        inv['assertion'] = assertion
    return contracts
_CANON_INITIAL_STATE_RE = re.compile(r"\binitial_state\[(\d+)\]")


def _canon_semantic_stem(name: str) -> str:
    low = str(name or "").lower().strip()
    if not low:
        return ""
    changed = True
    while changed:
        changed = False
        for prefix in ("max_", "min_"):
            if low.startswith(prefix) and len(low) > len(prefix):
                low = low[len(prefix):]
                changed = True
        for suffix in _CANON_SEMANTIC_SUFFIXES:
            if low.endswith(suffix) and len(low) > len(suffix):
                low = low[:-len(suffix)]
                changed = True
    return low


def _canon_bound_direction(assertion: str) -> str:
    m = re.search(r"(?:state|buf\.data|data)\[\d+\]\s*(<=|>=|<|>)", assertion or "")
    if not m:
        return ""
    return "le" if m.group(1) in ("<=", "<") else "ge"


def _canon_semantic_key(name: str, assertion: str) -> tuple[str, str]:
    if name.lower().startswith(('peak_', 'min_', 'max_')):
        return (observable_name(name), "extremum")
    return (_canon_semantic_stem(name) or str(name or "").lower(),
            _canon_bound_direction(assertion))


def _materialize_initial_state_bounds(contracts: List[Dict[str, Any]]) -> None:
    """Replace ``initial_state[k]`` in assertions with its numeric literal."""
    for contract in contracts or []:
        if not isinstance(contract, dict):
            continue
        initial = contract.get("initial_state") or []
        for inv in contract.get("invariants") or []:
            if not isinstance(inv, dict):
                continue
            assertion = str(inv.get("assertion") or "")
            if "initial_state[" not in assertion:
                continue

            def repl(match: "re.Match[str]") -> str:
                idx = int(match.group(1))
                if 0 <= idx < len(initial):
                    try:
                        return format(float(initial[idx]), ".12g")
                    except (TypeError, ValueError):
                        pass
                return match.group(0)

            inv["assertion"] = _CANON_INITIAL_STATE_RE.sub(repl, assertion)


def canonicalize_contract_dicts(
        contracts: List[Dict[str, Any]],
        variable_map: Optional[Dict[str, int]] = None,
        prior_contracts: Optional[List[Dict[str, Any]]] = None,
        *,
        preserve_mapped_slots: bool = False,
        ) -> tuple[List[Dict[str, Any]], Dict[str, int], List[str]]:
    """Deterministically give every named observable one unique state slot.

    Works on planner/accretion contract dicts before pydantic validation.
    Earlier stages win slot ownership; later duplicate names are rewritten to
    the canonical slot and conflicting names receive the next free high slot.
    """
    notes: List[str] = []
    contracts = copy.deepcopy(contracts or [])
    vm = {str(k): int(v) for k, v in (variable_map or {}).items() if str(k).strip()}
    if vm:
        from .slot_schema import observable_name
        _qual_re_c = re.compile(
            r"_(?:plausible|target|envelope|ceiling|floor|bounds?|window|final|baseline|initial|check|limit|corridor|steady|range|valid|ok|horizon|s|v|mv|mm|um|mol|m3|k|m|hz|db|s_m2|mmhg|units|frac|j_m2)$",
            re.I,
        )
        def _strip_qual_c(s_name: str) -> str:
            base = observable_name(s_name)
            prev = None
            while base and base != prev:
                prev = base
                base = _qual_re_c.sub("", base)
            return base or observable_name(s_name)

        _slot_to_vnames_c: Dict[int, List[str]] = {}
        _sem_to_vslot_c: Dict[str, int] = {}
        for _vn, _vs in vm.items():
            _slot_to_vnames_c.setdefault(int(_vs), []).append(str(_vn))
            _sem_to_vslot_c.setdefault(observable_name(str(_vn)), int(_vs))
            _sem_to_vslot_c.setdefault(_strip_qual_c(str(_vn)), int(_vs))
        for _c_item in contracts:
            if not isinstance(_c_item, dict):
                continue
            for _inv_item in (_c_item.get("invariants") or []):
                if not isinstance(_inv_item, dict):
                    continue
                _inm = str(_inv_item.get("variable_name") or "").strip()
                _ias = str(_inv_item.get("assertion") or "")
                _islots = sorted(set(_canon_slots_in_text(_ias)))
                if len(_islots) >= 2:
                    # Multi-slot additive conservation alignment: if an invariant asserts
                    # abs(state[i] + state[j] (+ ...) - target) <= tol and references any
                    # unmapped slot (not in variable_map) or slots whose initial_state sum
                    # disagrees with `target`, rebind to the matching contiguous mapped
                    # slot tuple in `variable_map` whose initial_state values sum to `target`.
                    _sum_m = re.search(
                        r"abs\(\s*\(?\s*((?:state|buf\.data|data)\[\d+\](?:\s*\+\s*(?:state|buf\.data|data)\[\d+\])+)\s*\)?\s*-\s*\(?\s*([0-9.eE+\-\s*/()]+?)\s*\)?\s*\)\s*<=?",
                        _ias,
                    )
                    if _sum_m:
                        try:
                            _sum_target = float(eval(_sum_m.group(2), {"__builtins__": {}}, {}))
                        except Exception:
                            _sum_target = None
                        _c_init_l = _c_item.get("initial_state") if isinstance(_c_item.get("initial_state"), list) else []
                        if _sum_target is not None and _sum_target > 0.0 and _c_init_l:
                            _k = len(_islots)
                            _has_unmapped = any(s not in _slot_to_vnames_c for s in _islots)
                            _cur_sum = sum(float(_c_init_l[s]) for s in _islots if s < len(_c_init_l))
                            _cur_ok = (not _has_unmapped) and abs(_cur_sum - _sum_target) <= 1e-3 * max(1.0, abs(_sum_target))
                            if not _cur_ok:
                                _mapped_sorted = sorted(s for s in _slot_to_vnames_c if s < len(_c_init_l))
                                _best_tuple = None
                                for _start_i in range(len(_mapped_sorted) - _k + 1):
                                    _cand = _mapped_sorted[_start_i:_start_i + _k]
                                    if _cand == _islots:
                                        continue
                                    _cand_sum = sum(float(_c_init_l[s]) for s in _cand)
                                    if abs(_cand_sum - _sum_target) <= 1e-3 * max(1.0, abs(_sum_target)):
                                        _best_tuple = _cand
                                        break
                                if _best_tuple is not None:
                                    _new_ias = _ias
                                    for _pos, (_old_s, _new_s) in enumerate(zip(_islots, _best_tuple)):
                                        _new_ias = re.sub(
                                            rf"\b(state|buf\.data|data)\[{_old_s}\]",
                                            rf"\1[__POOL_TMP_{_pos}__]",
                                            _new_ias,
                                        )
                                    for _pos, _new_s in enumerate(_best_tuple):
                                        _new_ias = _new_ias.replace(f"[__POOL_TMP_{_pos}__]", f"[{_new_s}]")
                                    _inv_item["assertion"] = _new_ias
                                    notes.append(f"rebound multi-slot conservation {_inm}: {_islots} -> {_best_tuple}")
                    continue
                if len(_islots) != 1:
                    continue
                _s_cur = _islots[0]
                _target_vs = vm.get(_inm)
                if _target_vs is None:
                    _target_vs = _sem_to_vslot_c.get(observable_name(_inm))
                if _target_vs is None:
                    _target_vs = _sem_to_vslot_c.get(_strip_qual_c(_inm))
                if _target_vs is None:
                    continue
                _target_vsi = int(_target_vs)
                if _target_vsi != _s_cur:
                    _cur_owners = _slot_to_vnames_c.get(_s_cur, [])
                    if _inm in vm or not _cur_owners or all(_strip_qual_c(o) != _strip_qual_c(_inm) for o in _cur_owners):
                        _inv_item["assertion"] = _canon_rewrite_slots(_ias, _s_cur, _target_vsi)
                        notes.append(f"rebound {_inm}: state[{_s_cur}] -> state[{_target_vsi}]")
    prior = copy.deepcopy(prior_contracts or [])
    all_contracts = prior + contracts
    _materialize_initial_state_bounds(all_contracts)
    order = sorted(range(len(all_contracts)),
                   key=lambda i: (_canon_stage_index(str(all_contracts[i].get("contract_id") or "")), i))

    reserved: set = set()
    for c in all_contracts:
        for inv in (c.get("invariants") or []):
            if isinstance(inv, dict):
                reserved.update(_canon_slots_in_text(str(inv.get("assertion") or "")))
    reserved.update(int(v) for v in vm.values())

    name_slot: Dict[str, int] = {}
    name_semantic: Dict[str, Tuple[str, str]] = {}
    semantic_slot: Dict[Tuple[str, str], int] = {}
    slot_owner: Dict[int, str] = {}
    slot_owner_contract: Dict[int, str] = {}
    slot_eq_target: Dict[int, float] = {}
    slot_sum_target: Dict[int, float] = {}
    slot_lower: Dict[int, float] = {}
    slot_upper: Dict[int, float] = {}
    slot_init_val: Dict[int, float] = {}
    init_reserved_owner: Dict[int, str] = {}
    init_reserved_val: Dict[int, float] = {}
    name_order: List[str] = []
    remaps: List[tuple[Dict[str, Any], Dict[str, Any], int, int]] = []

    def _extract_eq_target(expr: str) -> Optional[float]:
        m = re.search(
            r"abs\(\s*(?:state|buf\.data|data)\[\d+\]\s*-\s*\(?\s*([0-9.eE+\-\s*/()]+?)\s*\)?\s*\)\s*"
            r"(?:/\s*\(?\s*[0-9.eE+\-\s*/()]+?\s*\)?\s*)?<=?",
            expr or "",
        )
        if not m:
            return None
        try:
            val = eval(m.group(1), {"__builtins__": {}}, {})
            return float(val)
        except Exception:
            return None

    def _extract_sum_target(expr: str) -> Optional[float]:
        m = re.search(
            r"abs\(\s*\(?\s*(?:state|buf\.data|data)\[\d+\](?:\s*\+\s*(?:state|buf\.data|data)\[\d+\])+\s*\)?\s*-\s*\(?\s*([0-9.eE+\-\s*/()]+?)\s*\)?\s*\)\s*<=?",
            expr or "",
        )
        if not m:
            return None
        try:
            val = eval(m.group(1), {"__builtins__": {}}, {})
            return float(val)
        except Exception:
            return None

    def _extract_interval(expr: str, slot_idx: int) -> Tuple[Optional[float], Optional[float]]:
        lo: Optional[float] = None
        hi: Optional[float] = None
        pat_slot = rf"(?:state|buf\.data|data|trace_min|trace_max)\[{slot_idx}\]"
        for m in re.finditer(pat_slot + r"\s*(>=?|<=?)\s*\(?\s*([0-9.eE+\-\s*/()]+?)\s*\)?(?:\s*(?:$|&&|\|\||and\b|or\b|[<>]))", expr or ""):
            op, rhs = m.group(1), m.group(2)
            try:
                v = float(eval(rhs, {"__builtins__": {}}, {}))
            except Exception:
                continue
            if op in (">", ">="):
                lo = v if lo is None else max(lo, v)
            else:
                hi = v if hi is None else min(hi, v)
        return lo, hi

    def _has_cross_contract_clash(
        slot_idx: int,
        c_id: str,
        name: str,
        assertion: str,
        init_v: Optional[float],
    ) -> bool:
        prev_cid = slot_owner_contract.get(slot_idx)
        prev_owner = slot_owner.get(slot_idx)
        if prev_cid is None:
            init_cid = init_reserved_owner.get(slot_idx)
            init_rval = init_reserved_val.get(slot_idx)
            if init_cid is None or init_cid == c_id or init_rval is None:
                return False
            # Earlier contract initialized slot_idx to a non-zero value without
            # claiming it in an invariant; detect incompatible initial_state.
            # Final-time bounds on an evolving variable (e.g. initialized at 0.165,
            # relaxing into [0.115, 0.155]) do not clash when initial_state agrees
            # or when the slot is explicitly mapped in variable_map.
            if slot_idx in {int(v) for v in vm.values()} and (name not in vm or vm[name] == slot_idx):
                return False
            diff_init = (
                init_v is None
                or abs(float(init_v) - init_rval) > 1e-6 * max(1.0, abs(init_rval), abs(float(init_v)))
            )
            return bool(diff_init)
        if prev_cid == c_id or prev_owner == name:
            return False
        prev_iv = slot_init_val.get(slot_idx)
        same_init = (
            init_v is None
            or prev_iv is None
            or abs(float(init_v) - float(prev_iv)) <= 1e-6 * max(1.0, abs(float(prev_iv)), abs(float(init_v)))
        )
        explicit_vm_slots = {int(v) for v in vm.values()}
        if (
            slot_idx in explicit_vm_slots
            and (name not in vm or vm[name] == slot_idx)
            and (prev_owner not in vm or vm[prev_owner] == slot_idx)
        ):
            eq_t_cur = _extract_eq_target(assertion)
            prev_t_cur = slot_eq_target.get(slot_idx)
            sum_t_cur = _extract_sum_target(assertion)
            prev_sum_cur = slot_sum_target.get(slot_idx)
            eq_clash = (
                eq_t_cur is not None
                and prev_t_cur is not None
                and abs(prev_t_cur - eq_t_cur) > 1e-3 * max(1.0, abs(prev_t_cur), abs(eq_t_cur))
            )
            sum_clash = (
                sum_t_cur is not None
                and prev_sum_cur is not None
                and abs(prev_sum_cur - sum_t_cur) > 1e-3 * max(1.0, abs(prev_sum_cur), abs(sum_t_cur))
            )
            lo_cur, hi_cur = _extract_interval(assertion, slot_idx)
            prev_lo_cur = slot_lower.get(slot_idx)
            prev_hi_cur = slot_upper.get(slot_idx)
            target_bound_clash = (
                (eq_t_cur is not None and prev_hi_cur is not None and eq_t_cur > prev_hi_cur + 1e-6)
                or (eq_t_cur is not None and prev_lo_cur is not None and eq_t_cur < prev_lo_cur - 1e-6)
                or (prev_t_cur is not None and hi_cur is not None and prev_t_cur > hi_cur + 1e-6)
                or (prev_t_cur is not None and lo_cur is not None and prev_t_cur < lo_cur - 1e-6)
            )
            if not eq_clash and not sum_clash and not target_bound_clash:
                # Both contracts inspect the exact same model slot declared in `variable_map`
                # under compatible equality/sum targets (even if testing different initial states
                # or sub-intervals). Never clone it to an uncomputed phantom slot outside `variable_map`.
                return False
        if preserve_mapped_slots and slot_idx in set(vm.values()):
            return False
        prev_t = slot_eq_target.get(slot_idx)
        prev_sum = slot_sum_target.get(slot_idx)
        prev_lo = slot_lower.get(slot_idx)
        prev_hi = slot_upper.get(slot_idx)
        eq_target = _extract_eq_target(assertion)
        sum_target = _extract_sum_target(assertion)
        lo_new, hi_new = _extract_interval(assertion, slot_idx)
        if slot_idx not in (0, 1, 2, 3):
            # If the invariant references asingle slot (and neither is part of a multi-slot sum
            # conservation law), distinct observable names in different contracts must not share a slot
            # unless they map to the same explicit variable_map slot or share the same semantic stem.
            inv_slots = set(_canon_slots_in_text(assertion))
            is_multi_slot_inv = len(inv_slots) > 1
            same_vm_slot = (vm.get(name) == slot_idx and vm.get(prev_owner or "") == slot_idx)
            same_stem = (
                bool(_canon_semantic_stem(name))
                and _canon_semantic_stem(name) == _canon_semantic_stem(prev_owner or "")
            )
            if not is_multi_slot_inv and prev_sum is None and sum_target is None and not same_vm_slot and not same_stem:
                return True
            # Allow multi-contract checks on the SAME slot when initial values,
            # sum targets, equality targets, and intervals are mutually compatible.
            init_clash_hi = (init_v is not None and prev_iv is not None and abs(init_v - prev_iv) > 1e-6 * max(1.0, abs(init_v), abs(prev_iv)))
            target_clash_hi = (
                (eq_target is not None and prev_t is not None and abs(prev_t - eq_target) > 1e-3 * max(1.0, abs(prev_t), abs(eq_target)))
                or (eq_target is not None and prev_hi is not None and eq_target > prev_hi + 1e-6)
                or (eq_target is not None and prev_lo is not None and eq_target < prev_lo - 1e-6)
                or (prev_t is not None and hi_new is not None and prev_t > hi_new + 1e-6)
                or (prev_t is not None and lo_new is not None and prev_t < lo_new - 1e-6)
            )
            sum_clash_hi = (
                sum_target is not None and prev_sum is not None and abs(sum_target - prev_sum) > 1e-3 * max(1.0, abs(sum_target), abs(prev_sum))
            )
            interval_clash_hi = (
                (lo_new is not None and prev_hi is not None and lo_new > prev_hi + 1e-9)
                or (hi_new is not None and prev_lo is not None and hi_new < prev_lo - 1e-9)
                or (prev_hi is not None and hi_new is not None and (prev_hi <= 1e-6) != (hi_new <= 1e-6))
            )
            return bool(init_clash_hi or target_clash_hi or sum_clash_hi or interval_clash_hi)
        init_clash = (init_v is not None and prev_iv is not None and abs(init_v - prev_iv) > 1e-6)
        target_clash = (
            (eq_target is not None and (prev_t is None or abs(prev_t - eq_target) > 1e-3))
            or (prev_t is not None and eq_target is None and (
                (hi_new is not None and hi_new < prev_t - 1e-6)
                or (lo_new is not None and lo_new > prev_t + 1e-6)
                or True
            ))
        )
        partition_clash = (prev_sum is not None and sum_target is None) or (
            sum_target is not None and prev_sum is not None and abs(sum_target - prev_sum) > 1e-3
        ) or (sum_target is not None and prev_sum is None)
        interval_clash = (
            (lo_new is not None and prev_hi is not None and lo_new > prev_hi + 1e-9)
            or (hi_new is not None and prev_lo is not None and hi_new < prev_lo - 1e-9)
            or (prev_hi is not None and hi_new is not None and (prev_hi <= 1e-6) != (hi_new <= 1e-6))
        )
        return bool(init_clash or target_clash or partition_clash or interval_clash)

    def _record_slot_claim(slot_idx: int, c_id: str, name: str, assertion: str, init_v: Optional[float]) -> None:
        slot_owner.setdefault(slot_idx, name)
        slot_owner_contract.setdefault(slot_idx, c_id)
        eq_t = _extract_eq_target(assertion)
        sum_t = _extract_sum_target(assertion)
        lo, hi = _extract_interval(assertion, slot_idx)
        if eq_t is not None:
            slot_eq_target.setdefault(slot_idx, eq_t)
        if sum_t is not None:
            slot_sum_target.setdefault(slot_idx, sum_t)
        if lo is not None:
            slot_lower[slot_idx] = max(slot_lower.get(slot_idx, lo), lo)
        if hi is not None:
            slot_upper[slot_idx] = min(slot_upper.get(slot_idx, hi), hi)
        if init_v is not None:
            slot_init_val.setdefault(slot_idx, init_v)

    def assign_for_inv(c: Dict[str, Any], inv: Dict[str, Any], record: bool) -> None:
        c_id = str(c.get("contract_id") or "")
        name = str(inv.get("variable_name") or "").strip()
        if not _canon_observable_name(name, vm):
            return
        assertion = str(inv.get("assertion") or "")
        slots = _canon_slots_in_text(assertion)
        distinct_slots = sorted(set(slots))
        c_init = c.get("initial_state") if isinstance(c.get("initial_state"), list) else []
        if slots and len(distinct_slots) != 1:
            for s in distinct_slots:
                init_s = float(c_init[s]) if s < len(c_init) else None
                if _has_cross_contract_clash(s, c_id, name, assertion, init_s):
                    alloc_used = set(name_slot.values()) | set(semantic_slot.values()) | set(slot_owner)
                    new_s = _canon_alloc_slot(alloc_used, reserved)
                    reserved.add(new_s)
                    if record:
                        remaps.append((c, inv, s, new_s))
                    _record_slot_claim(new_s, c_id, name, _canon_rewrite_slots(assertion, s, new_s), init_s)
                    notes.append(f"canonical multi-slot conflict: {name} state[{s}] -> state[{new_s}]")
                else:
                    _record_slot_claim(s, c_id, name, assertion, init_s)
            return
        desired = distinct_slots[0] if distinct_slots else vm.get(name)
        if desired is None:
            return
        desired = int(desired)
        init_v = float(c_init[desired]) if desired < len(c_init) else None
        if desired in (0, 1, 2, 3):
            if _has_cross_contract_clash(desired, c_id, name, assertion, init_v):
                pass  # Clashing cross-contract usage on 0..3 -> remap below
            else:
                _record_slot_claim(desired, c_id, name, assertion, init_v)
                return
        key = _canon_semantic_key(name, assertion)
        name_semantic.setdefault(name, key)
        canonical = semantic_slot.get(key)
        if canonical is not None and _has_cross_contract_clash(int(canonical), c_id, name, assertion, init_v):
            canonical = None
        if canonical is None:
            if _has_cross_contract_clash(desired, c_id, name, assertion, init_v):
                alloc_used = set(name_slot.values()) | set(semantic_slot.values()) | set(slot_owner)
                canonical = _canon_alloc_slot(alloc_used, reserved)
                reserved.add(int(canonical))
                notes.append(f"canonical slot conflict: {name} state[{desired}] -> state[{canonical}]")
            else:
                canonical = desired
            semantic_slot[key] = canonical
            _record_slot_claim(int(canonical), c_id, name, assertion, init_v)
            if name not in name_order:
                name_order.append(name)
        name_slot[name] = int(canonical)
        if desired != canonical and record:
            remaps.append((c, inv, desired, canonical))

    for idx in order:
        c = all_contracts[idx]
        is_prior = idx < len(prior)
        for inv in (c.get("invariants") or []):
            if isinstance(inv, dict):
                assign_for_inv(c, inv, record=not is_prior)
        c_id_done = str(c.get("contract_id") or "")
        for s_i, val in enumerate(c.get("initial_state") or []):
            try:
                fval = float(val)
            except (TypeError, ValueError):
                continue
            if fval != 0.0:
                init_reserved_owner.setdefault(s_i, c_id_done)
                init_reserved_val.setdefault(s_i, fval)
                slot_init_val.setdefault(s_i, fval)
                reserved.add(s_i)

    for c, inv, old, new in remaps:
        if new in (0, 1, 2, 3):
            continue
        inv["assertion"] = _canon_rewrite_slots(str(inv.get("assertion") or ""), old, new)
        c_init = c.get("initial_state")
        if isinstance(c_init, list):
            was_missing = new >= len(c_init)
            while len(c_init) <= new:
                c_init.append(0.0)
            if old < len(c_init) and (was_missing or c_init[new] == 0.0) and c_init[old] != 0.0:
                c_init[new] = c_init[old]
        notes.append(f"canonicalized {inv.get('variable_name')}: state[{old}] -> state[{new}]")
    # Restore earlier stage's non-zero value at remapped-away `old` slots so Stage k
    # regression against c1..c_{k-1} still sees Stage 1's initial parameter/state.
    for c, _inv, old, new in remaps:
        if new in (0, 1, 2, 3):
            continue
        c_init = c.get("initial_state")
        if isinstance(c_init, list) and old < len(c_init) and old in init_reserved_val:
            c_init[old] = init_reserved_val[old]

    # Build a unified initial_state layout across c1..cN so every contract carries
    # valid initial values for both Stage 1's slots and Stage k's de-collided slots.
    ordered_contracts = [all_contracts[idx] for idx in order if isinstance(all_contracts[idx], dict)]
    orig_lens = {id(c_ord): len(c_ord.get("initial_state") or []) for c_ord in ordered_contracts}
    if any(isinstance(c.get("initial_state"), list) for c in ordered_contracts):
        unified_len = max((len(c.get("initial_state") or []) for c in ordered_contracts), default=0)
        if unified_len > 0:
            merged_init: List[float] = [0.0] * unified_len
            for s_i in range(unified_len):
                # Earliest contract defining a non-zero initial_state[s_i] sets canonical value.
                for c_ord in ordered_contracts:
                    ci = c_ord.get("initial_state")
                    if isinstance(ci, list) and s_i < len(ci):
                        try:
                            fv = float(ci[s_i])
                        except (TypeError, ValueError):
                            fv = 0.0
                        if fv != 0.0:
                            merged_init[s_i] = fv
                            break
            from .slot_schema import ROLE_CONTROL_PARAM, ROLE_TIME_STEP, classify_slot_roles
            slot_roles = classify_slot_roles(vm) if vm else {}
            for c_ord in ordered_contracts:
                ci = c_ord.get("initial_state")
                if not isinstance(ci, list):
                    continue
                orig_l = orig_lens.get(id(c_ord), 0)
                has_iv = isinstance(c_ord.get("initial_values"), dict) and bool(c_ord.get("initial_values"))
                while len(ci) < unified_len:
                    ci.append(0.0)
                start_idx = orig_l if (has_iv or bool(vm)) else 0
                for s_i in range(start_idx, unified_len):
                    if ci[s_i] == 0.0 and merged_init[s_i] != 0.0:
                        if slot_roles.get(s_i) in (ROLE_CONTROL_PARAM, ROLE_TIME_STEP):
                            continue
                        ci[s_i] = merged_init[s_i]

    # Canonicalize explicit variable_map entries against contract-owned names.
    assigned_names = set(name_slot)
    assigned_slots = set(name_slot.values()) | set(semantic_slot.values())
    new_vm: Dict[str, int] = {}
    for name, idx in vm.items():
        if int(idx) in (0, 1, 2, 3) and name not in name_slot:
            new_vm[name] = int(idx)
            continue
        canonical = name_slot.get(name)
        if canonical is None:
            key = name_semantic.get(name)
            if key is not None:
                canonical = semantic_slot.get(key)
        if canonical is None:
            canonical = int(idx)
            slot_owner.setdefault(int(canonical), name)
            assigned_names.add(name)
        canonical = int(canonical)
        name_slot.setdefault(name, canonical)
        new_vm[name] = canonical
        assigned_slots.add(canonical)
    vm = new_vm

    # Cross-stage physical-concept slot unification runs LAST so the same
    # conserved/monotone quantity measured under different stage names shares
    # the first stage's slot (e.g. ``unified_energy_drift`` state[16] -> the
    # ``energy_drift_max`` slot of the earlier stage) without the conflict
    # resolver above re-allocating it to a fresh slot.
    concept_remap, concept_notes = concept_bucket_slot_map(all_contracts)
    if concept_remap:
        apply_concept_bucket_remap(all_contracts, concept_remap)
        vm = {k: concept_remap.get(v, v) for k, v in vm.items()}
        notes.extend(concept_notes)

    if not vm:
        for name in name_order:
            if _canon_observable_name(name, {}):
                vm[name] = int(name_slot[name])
                if len(vm) >= 64:
                    break
    if not vm:
        # Last-resort deterministic map so reports never see an empty map.
        first: Dict[str, int] = {}
        for c in contracts:
            for inv in (c.get("invariants") or []):
                if not isinstance(inv, dict):
                    continue
                nm = str(inv.get("variable_name") or "").strip()
                distinct_slots = sorted(set(_canon_slots_in_text(str(inv.get("assertion") or ""))))
                if nm and len(distinct_slots) == 1 and nm not in first:
                    first[nm] = distinct_slots[0]
        vm = dict(list(first.items())[:64]) or {f"state_{i}": i for i in range(4)}

    # Compile initial_state deterministically from named initial_values when present,
    # and repair single-slot extrema invariants accidentally bound to instantaneous slots.
    try:
        from .slot_schema import compile_initial_state_from_values, observable_name
        stem_to_slot: Dict[str, int] = {}
        extrema_stem_to_slot: Dict[str, int] = {}
        for vname, vslot in vm.items():
            sem = observable_name(vname)
            stem_to_slot.setdefault(sem, int(vslot))
            if sem.startswith(("peak_", "max_", "min_")):
                extrema_stem_to_slot.setdefault(sem, int(vslot))
        for c in contracts:
            if not isinstance(c, dict):
                continue
            iv = c.get("initial_values")
            if isinstance(iv, dict) and iv and vm:
                c["initial_state"] = compile_initial_state_from_values(
                    vm, iv, c.get("initial_state")
                )
            for inv in (c.get("invariants") or []):
                if not isinstance(inv, dict):
                    continue
                iname = observable_name(str(inv.get("variable_name") or ""))
                if not iname.startswith(("peak_", "max_", "min_")):
                    continue
                base_stem = iname.split("_", 1)[1]
                # Find matching extrema slot in variable_map (exact stem or prefix match)
                target_ext_slot = extrema_stem_to_slot.get(iname)
                if target_ext_slot is None:
                    prefix = iname.split("_", 1)[0] + "_"
                    base_tok = base_stem.split("_")[0]
                    for esem, eslot in extrema_stem_to_slot.items():
                        if esem.startswith(prefix) and (
                            esem.split("_", 1)[1] == base_stem
                            or esem.split("_", 1)[1].startswith(base_tok)
                        ):
                            target_ext_slot = eslot
                            break
                if target_ext_slot is None:
                    continue
                slots_in_assert = sorted(set(_canon_slots_in_text(str(inv.get("assertion") or ""))))
                if len(slots_in_assert) == 1 and slots_in_assert[0] != target_ext_slot:
                    bad_slot = slots_in_assert[0]
                    inv["assertion"] = re.sub(
                        rf"\bstate\s*\[\s*{bad_slot}\s*\]",
                        f"state[{target_ext_slot}]",
                        str(inv.get("assertion") or ""),
                    )
                    notes.append(
                        f"rebound extrema invariant '{inv.get('variable_name')}' "
                        f"from state[{bad_slot}] to extrema slot state[{target_ext_slot}]"
                    )
    except Exception:  # noqa: BLE001
        pass
    return contracts, vm, notes


def canonical_slot_map_text(contracts: List[Dict[str, Any]],
                            variable_map: Optional[Dict[str, int]] = None) -> str:
    """Human-readable Canonical Global State Slot Table for synthesis prompts."""
    canon_contracts, vm, _ = canonicalize_contract_dicts(contracts, variable_map)
    slot_info: Dict[int, Dict[str, Any]] = {}
    for name, idx in sorted(vm.items()):
        slot_info.setdefault(int(idx), {"names": [], "init": None, "bounds": []})
        if name not in slot_info[int(idx)]["names"]:
            slot_info[int(idx)]["names"].append(name)
    for c in canon_contracts:
        init = c.get("initial_state") if isinstance(c.get("initial_state"), list) else []
        for inv in (c.get("invariants") or []):
            if not isinstance(inv, dict):
                continue
            nm = str(inv.get("variable_name") or "").strip()
            expr = str(inv.get("assertion") or "").strip()
            for s in sorted(set(_canon_slots_in_text(expr))):
                entry = slot_info.setdefault(s, {"names": [], "init": None, "bounds": []})
                if nm and nm not in entry["names"]:
                    entry["names"].append(nm)
                if entry["init"] is None and s < len(init):
                    entry["init"] = init[s]
                if expr and expr not in entry["bounds"]:
                    entry["bounds"].append(expr)
    if not slot_info:
        return "(no named observables)"
    lines = []
    for idx in sorted(slot_info):
        info = slot_info[idx]
        nm = "/".join(info["names"][:2]) or f"slot_{idx}"
        iv = info["init"] if info["init"] is not None else 0.0
        bnds = "; ".join(info["bounds"][:2]) or "unconstrained"
        lines.append(f"- `state[{idx}]`: `{nm}` (initial={iv}, invariants: {bnds})")
    return "\n".join(lines)


def normalize_blueprint_payload(data: Dict[str, Any]) -> Dict[str, Any]:
    """Coerce minor LLM schema drift instead of discarding the whole response.

    Drops unknown keys (the pydantic models forbid extras), coerces int/float
    and str/list mismatches on optional fields, and repairs contract shapes.
    Required fields (blueprint_id, title, hypothesis, code_template, ...) are
    left for pydantic validation to reject with a precise error.
    """
    data = _sanitize_raw_blueprint_dict(data)
    if not isinstance(data, dict):
        return {}
    out: Dict[str, Any] = {k: data[k] for k in _BLUEPRINT_FIELDS if k in data}
    for key in ("blueprint_id", "title", "falsifiable_hypothesis", "code_template"):
        if key in out and out[key] is not None:
            out[key] = str(out[key])
    if "code_template" in out and out["code_template"] is None:
        out["code_template"] = "def simulation_step(buf, dt):\n    pass\n"
    for key in ("search_queries", "stage_objectives"):
        if key in out:
            val = out[key]
            if isinstance(val, str):
                val = [val]
            if isinstance(val, list):
                out[key] = [str(x)[:300] for x in val if str(x).strip()][:12]
            else:
                out.pop(key, None)
    for key, lo, hi in (("target_research_stages", 1, 10), ("max_feedback_rounds", 1, 10)):
        if key in out:
            try:
                out[key] = max(lo, min(hi, int(out[key])))
            except (TypeError, ValueError):
                out.pop(key, None)
    if "current_stage" in out:
        try:
            out["current_stage"] = max(1, min(10, int(out["current_stage"])))
        except (TypeError, ValueError):
            out.pop("current_stage", None)
    contracts = out.get("contracts")
    if contracts is None:
        for alt_k in ("verification_contracts", "stage_contracts"):
            if alt_k in data and data[alt_k] is not None:
                contracts = data[alt_k]
                break
    if isinstance(contracts, dict):
        contracts = [contracts]
    if isinstance(contracts, list):
        cleaned = [c for c in (_coerce_contract(raw, i)
                               for i, raw in enumerate(contracts)) if c]
        if cleaned:
            out["contracts"] = cleaned[:8]
        else:
            out.pop("contracts", None)
    variable_map = out.get("variable_map")
    if isinstance(variable_map, dict):
        vm: Dict[str, int] = {}
        for name, idx in list(variable_map.items())[:4096]:
            try:
                i = int(idx)
            except (TypeError, ValueError):
                continue
            if i >= 0 and str(name).strip():
                vm[str(name).strip()[:120]] = i
        out["variable_map"] = vm
    elif variable_map is not None:
        out.pop("variable_map", None)
    raw_roles = out.get("slot_roles")
    if isinstance(raw_roles, dict):
        from .slot_schema import _CONTROL_PARAM_NAME_RE, from_blueprint_role, to_blueprint_role

        _rate_diag_re = re.compile(
            r"(?:_(?:rate|flux|load|slope|current)(?:_[a-z0-9]+)*$|^d[A-Z0-9_]+_slope)",
            re.I,
        )
        vm_slots = out.get("variable_map") or {}
        contracts_list = out.get("contracts") or []
        roles_clean: Dict[str, str] = {}
        for k, v in list(raw_roles.items())[:4096]:
            ks = str(k).strip()[:120]
            if not ks:
                continue
            b_role = to_blueprint_role(from_blueprint_role(str(v).strip()))
            if (
                b_role == "read_only_parameter"
                and _rate_diag_re.search(ks)
                and not _CONTROL_PARAM_NAME_RE.match(ks)
            ):
                # Check if initial values for this slot are zero/unset across contracts
                slot_idx = vm_slots.get(ks)
                inits: List[float] = []
                for c in contracts_list:
                    if not isinstance(c, dict):
                        continue
                    iv = c.get("initial_values") or {}
                    if isinstance(iv, dict) and ks in iv:
                        try:
                            inits.append(float(iv[ks]))
                            continue
                        except (TypeError, ValueError):
                            pass
                    init_list = c.get("initial_state") or []
                    if slot_idx is not None and 0 <= int(slot_idx) < len(init_list):
                        try:
                            inits.append(float(init_list[int(slot_idx)]))
                        except (TypeError, ValueError):
                            pass
                if not inits or all(abs(val) <= 1e-15 for val in inits):
                    b_role = "diagnostic"
            roles_clean[ks] = b_role
        out["slot_roles"] = roles_clean
    elif raw_roles is not None:
        out.pop("slot_roles", None)
    if isinstance(out.get("contracts"), list):
        if isinstance(out.get("code_template"), str) and out["code_template"].strip():
            _vm_pre = out.get("variable_map") if isinstance(out.get("variable_map"), dict) else {}
            if _vm_pre:
                from .slot_schema import _analyze_code_slot_flow, observable_name
                _qual_re = re.compile(
                    r"_(?:plausible|target|envelope|ceiling|floor|bounds?|window|final|baseline|initial|check|limit|corridor|steady|range|valid|ok|horizon|s|v|mv|mm|um|mol|m3|k|m|hz|db|s_m2|mmhg|units|frac|j_m2)$",
                    re.I,
                )
                def _strip_qual(s_name: str) -> str:
                    base = observable_name(s_name)
                    prev = None
                    while base and base != prev:
                        prev = base
                        base = _qual_re.sub("", base)
                    return base or observable_name(s_name)

                _flow_pre = _analyze_code_slot_flow(out["code_template"])
                _written_pre = _flow_pre.get("all_writes", _flow_pre["writes"])
                _slot_to_vnames: Dict[int, List[str]] = {}
                _sem_to_vslot: Dict[str, int] = {}
                for _vn, _vs in _vm_pre.items():
                    try:
                        _vsi = int(_vs)
                    except (TypeError, ValueError):
                        continue
                    _slot_to_vnames.setdefault(_vsi, []).append(str(_vn))
                    _sem_to_vslot.setdefault(observable_name(str(_vn)), _vsi)
                    _sem_to_vslot.setdefault(_strip_qual(str(_vn)), _vsi)
                for _c_pre in out["contracts"]:
                    if not isinstance(_c_pre, dict):
                        continue
                    for _inv_pre in (_c_pre.get("invariants") or []):
                        if not isinstance(_inv_pre, dict):
                            continue
                        _inm = str(_inv_pre.get("variable_name") or "").strip()
                        _ias = str(_inv_pre.get("assertion") or "")
                        _islots = sorted(set(_canon_slots_in_text(_ias)))
                        if len(_islots) != 1:
                            continue
                        _s_cur = _islots[0]
                        _target_vs = _vm_pre.get(_inm)
                        if _target_vs is None:
                            _target_vs = _sem_to_vslot.get(observable_name(_inm))
                        if _target_vs is None:
                            _target_vs = _sem_to_vslot.get(_strip_qual(_inm))
                        if _target_vs is None:
                            continue
                        _target_vsi = int(_target_vs)
                        if _target_vsi != _s_cur and _target_vsi in _written_pre:
                            _cur_owners = _slot_to_vnames.get(_s_cur, [])
                            if (_cur_owners and all(_strip_qual(o) != _strip_qual(_inm) for o in _cur_owners)) or _s_cur not in _written_pre:
                                _inv_pre["assertion"] = _canon_rewrite_slots(_ias, _s_cur, _target_vsi)
        out["contracts"], out["variable_map"], _ = canonicalize_contract_dicts(
            out["contracts"], out.get("variable_map"), preserve_mapped_slots=bool(out.get("typed_slots")))
        # If the LLM emitted >= 3 contracts all tagged stage 1 (e.g. stage1_...
        # or c1_...) while requesting multi-stage verification, partition them
        # across c1_, c2_, c3_ so each research stage has dedicated contracts.
        c_stages = {
            _canon_stage_index(str(c.get("contract_id") or ""))
            for c in out["contracts"] if isinstance(c, dict)
        }
        dict_contracts = [c for c in out["contracts"] if isinstance(c, dict)]
        if (
            len(dict_contracts) >= 3
            and c_stages == {1}
            and int(out.get("target_research_stages") or 1) >= 2
        ):
            closed_re = re.compile(r"(closed|revers|chiasmus|gamma_?0)", re.IGNORECASE)
            stage3_idxs = [
                idx for idx, c in enumerate(dict_contracts)
                if closed_re.search(str(c.get("contract_id") or ""))
            ]
            if not stage3_idxs or len(stage3_idxs) == len(dict_contracts):
                stage3_idxs = [len(dict_contracts) - 1]
            rem_idxs = [idx for idx in range(len(dict_contracts)) if idx not in stage3_idxs]
            split = max(1, len(rem_idxs) // 2)
            stage1_idxs = set(rem_idxs[:split])
            stage2_idxs = set(rem_idxs[split:])
            for idx, c in enumerate(dict_contracts):
                cid = str(c.get("contract_id") or f"contract_{idx + 1}")
                stem = _CANON_STAGE_RE.sub("", cid) or cid
                s_num = 1 if idx in stage1_idxs else (2 if idx in stage2_idxs else 3)
                c["contract_id"] = f"c{s_num}_{stem}"
            c_stages = {1, 2, 3}
        # If contracts carry explicit c3_/stage3_ prefixes while the LLM left
        # target_research_stages at 2, align target_research_stages to 3 so
        # Stage 3 contracts are executed rather than orphaned.
        if max(c_stages, default=1) >= 3 and int(out.get("target_research_stages") or 1) == 2:
            if {1, 2}.issubset(c_stages):
                out["target_research_stages"] = 3
                objs = list(out.get("stage_objectives") or [])
                while len(objs) < 3:
                    s_idx = len(objs) + 1
                    c_ids = [
                        str(c.get("contract_id")) for c in out["contracts"]
                        if isinstance(c, dict) and _canon_stage_index(str(c.get("contract_id") or "")) >= s_idx
                    ]
                    objs.append(f"Stage {s_idx}: Verify contracts {', '.join(c_ids)}")
                out["stage_objectives"] = objs
    if isinstance(out.get("typed_slots"), list):
        _slot_allowed = {
            "symbol", "slot_idx", "si_dim", "role", "semantic_tag", "unit_scale",
            "is_falsification_target", "stochastic_role", "value", "prompt_symbol",
            "si_unit", "initial_value", "bounds",
        }
        cleaned_slots = []
        for s in out["typed_slots"]:
            if isinstance(s, dict):
                s_clean = {k: v for k, v in s.items() if k in _slot_allowed}
                if "si_unit" not in s_clean and isinstance(s.get("unit"), str):
                    s_clean["si_unit"] = s["unit"]
                cleaned_slots.append(s_clean)
            else:
                cleaned_slots.append(s)
        out["typed_slots"] = cleaned_slots
    if "assumptions_ledger" in out:
        from ..schemas.research import coerce_assumption_entry
        raw_ledger = out["assumptions_ledger"]
        if isinstance(raw_ledger, list):
            out["assumptions_ledger"] = [
                c for c in (coerce_assumption_entry(item) for item in raw_ledger) if c is not None
            ]
        elif isinstance(raw_ledger, dict):
            coerced = coerce_assumption_entry(raw_ledger)
            out["assumptions_ledger"] = [coerced] if coerced else []
        else:
            out.pop("assumptions_ledger", None)
    return out


TEMPORAL_KINDS = frozenset({
    "ODE_RHS",
    "TRAJECTORY_MAX",
    "TRAJECTORY_MIN",
    "TRAJECTORY_FINAL",
    "TRAJECTORY_PEAK_ABS",
    "TRAJECTORY_PERIOD",
})


def _kernel_reads_dt(code: str) -> bool:
    """Return True if `simulation_step` reads its second parameter (`dt`). Empty/unparseable code => True."""
    import ast as _ast
    if not code or not code.strip():
        return True
    try:
        tree = _ast.parse(code)
    except SyntaxError:
        return True
    for node in _ast.walk(tree):
        if isinstance(node, _ast.FunctionDef) and node.name == "simulation_step":
            args = [a.arg for a in node.args.args]
            if len(args) < 2:
                return False
            dt_name = args[1]
            for child in _ast.walk(node):
                if isinstance(child, _ast.Name) and child.id == dt_name and isinstance(child.ctx, _ast.Load):
                    return True
            return False
    return False


def program_has_temporal_equations(bp: Dict[str, Any]) -> bool:
    """True iff the blueprint models a temporal evolution (ODE/PDE or trajectory functional)."""
    pack = bp.get("ihcg_evidence") or {}
    if isinstance(pack, dict):
        equations = (pack.get("evidence") or {}).get("equations") or {}
        if isinstance(equations, dict) and equations:
            return (
                any((e or {}).get("kind") in TEMPORAL_KINDS for e in equations.values() if isinstance(e, dict))
                or pack.get("archetype") == "ODE_PDE"
            )
    return _kernel_reads_dt(str(bp.get("unified_module_code") or bp.get("code_template") or ""))


_HORIZON_FACTORS = {
    "s": 1.0, "sec": 1.0, "secs": 1.0, "second": 1.0, "seconds": 1.0,
    "min": 60.0, "mins": 60.0, "minute": 60.0, "minutes": 60.0,
    "h": 3600.0, "hr": 3600.0, "hrs": 3600.0, "hour": 3600.0, "hours": 3600.0,
    "d": 86400.0, "day": 86400.0, "days": 86400.0,
    "wk": 604800.0, "week": 604800.0, "weeks": 604800.0,
    "mo": 2629746.0, "month": 2629746.0, "months": 2629746.0,
    "quarter": 7889238.0, "quarters": 7889238.0,
    "yr": 3.15576e7, "yrs": 3.15576e7, "year": 3.15576e7, "years": 3.15576e7,
}
_HORIZON_RE = re.compile(
    r"(?:over|for|across|during|until|horizon(?:\s+of)?|duration(?:\s+of)?|simulate)\s+"
    r"(?:a\s+|the\s+)?(\d+(?:\.\d+)?)[\s-]*"
    r"(s|secs?|seconds?|minutes?|mins?|hours?|hrs?|days?|weeks?|months?|mo|quarters?|years?|yrs?)\b",
    re.I,
)
_UNIT_DIVISOR_HINTS = {
    60.0: ("60.0", "/ 60", "/60"),
    3600.0: ("3600",),
    86400.0: ("86400",),
    604800.0: ("604800",),
    2629746.0: ("2629746", "86400"),
    7889238.0: ("7889238", "86400"),
    3.15576e7: ("3.15576e7", "31557600", "31536000", "3.1536e7", "86400"),
}


def _reconcile_time_horizon(
    bp_dict: Dict[str, Any],
    question: str,
    evidence: Any = None,
) -> Dict[str, Any]:
    """Ensure ``dt * steps`` uses the same time unit as the kernel's rate constants."""
    if not isinstance(bp_dict, dict) or not question:
        return bp_dict
    if not program_has_temporal_equations(bp_dict):
        return bp_dict
    matches = _HORIZON_RE.findall(question)
    if not matches:
        return bp_dict
    horizons: List[Tuple[float, float]] = []
    for val_s, unit_s in matches:
        try:
            raw_v = float(val_s)
        except ValueError:
            continue
        fac = _HORIZON_FACTORS.get(unit_s.lower())
        if fac and raw_v > 0.0:
            horizons.append((raw_v, fac))
    if not horizons:
        return bp_dict
    # Use the longest physical horizon specified in the prompt.
    raw_val, unit_factor = max(horizons, key=lambda pair: pair[0] * pair[1])
    code = str(bp_dict.get("code_template") or "")
    has_si_rate_conv = any(tok in code for tok in _UNIT_DIVISOR_HINTS.get(unit_factor, ()))
    if not has_si_rate_conv and evidence is not None:
        for p in (getattr(evidence, "parameters", None) or {}).values():
            if getattr(p, "si_unit", "") in ("1/s", "mol/(m^3*s)", "kg/s") and getattr(p, "raw_unit", "") != getattr(p, "si_unit", ""):
                has_si_rate_conv = True
                break
    out = copy.deepcopy(bp_dict)
    for c in out.get("contracts") or []:
        if not isinstance(c, dict):
            continue
        try:
            dt = float(c.get("dt", 0.0))
            steps = int(c.get("steps", 0))
        except (TypeError, ValueError):
            continue
        if dt <= 0.0 or steps <= 0:
            continue
        sim_t = dt * steps
        schedule = (((bp_dict.get("ihcg_evidence") or {}).get("evidence") or {}).get("forcing_schedule"))
        if schedule:
            if not math.isclose(sim_t, raw_val * unit_factor, rel_tol=1e-12):
                raise ValueError("SEGMENT_GRID_UNALIGNED: compiler forcing horizon does not match the requested duration")
            continue
        # Only rescale when dt * steps matches the raw (unconverted) prompt horizon
        # while the kernel itself uses SI 1/s rates (off by ~unit_factor).
        if 0.5 * raw_val <= sim_t <= 2.0 * raw_val and unit_factor >= 60.0:
            c["dt"] = min(1e8, dt * unit_factor)
        target = raw_val * unit_factor
        dt = float(c['dt'])
        steps = max(1, int(math.ceil(target / dt)))
        if steps > 100000:
            raise ValueError('SCIENTIFIC_INTEGRITY: requested horizon exceeds the step budget at the chosen dt')
        c['steps'] = steps
        c['dt'] = target / steps
    return out


def parse_blueprint(payload: Dict[str, Any], *, question_kind: str = "MIXED") -> ResearchBlueprint:
    from . import meaningfulness as m
    from .formal_evidence import attach_formal_evidence
    blueprint = ResearchBlueprint.model_validate(normalize_blueprint_payload(payload))
    if blueprint.typed_slots:
        for idx, raw_slot in enumerate(blueprint.typed_slots):
            slot_dict = raw_slot.model_dump(exclude_none=True) if hasattr(raw_slot, "model_dump") else dict(raw_slot)
            check = {k: v for k, v in slot_dict.items() if k not in {"value", "prompt_symbol", "si_unit", "initial_value", "bounds"}}
            if check.get("role") == "TIME_STEP":
                check["role"] = "DYNAMIC_STATE"
            if check.get("slot_idx") is None:
                sym = check.get("symbol")
                resolved_idx = blueprint.variable_map.get(sym)
                if resolved_idx is None:
                    raise ValueError(
                        f"typed_slots[{idx}] symbol {sym!r} has no slot_idx and is missing from "
                        f"variable_map (keys={sorted(blueprint.variable_map)})"
                    )
                check["slot_idx"] = resolved_idx
            spec_obj = m.SlotSpec.model_validate_json(json.dumps(check, allow_nan=False))
            if spec_obj.stochastic_role and spec_obj.role != "CONTROL_PARAM":
                raise ValueError(
                    f"typed_slots[{idx}] ({spec_obj.symbol!r}): stochastic_role={spec_obj.stochastic_role!r} "
                    f"requires role='CONTROL_PARAM' (got role={spec_obj.role!r})"
                )
        mapped_indices = {v for v in blueprint.variable_map.values() if isinstance(v, int)}
        if mapped_indices:
            for contract in blueprint.contracts:
                for inv in contract.invariants:
                    for idx_str in re.findall(r"(?:state|buf\.data|data)\[(\d+)\]", str(inv.assertion or "")):
                        if int(idx_str) not in mapped_indices:
                            raise ValueError(
                                f"contract {contract.contract_id} invariant references state[{idx_str}] "
                                f"which is not in variable_map (mapped_indices={sorted(mapped_indices)})"
                            )
    return attach_formal_evidence(blueprint, question_kind=question_kind)


def _parse_planned_blueprint(payload, question, *, require_evidence=False, question_kind=None):
    from . import meaningfulness as m
    blueprint = parse_blueprint({**payload, "research_prompt": question}, question_kind=question_kind or "MIXED")
    pack = blueprint.ihcg_evidence
    if pack is None:
        if require_evidence:
            raise ValueError("FORMAL_EVIDENCE_MISSING: planned blueprint requires compiled ihcg_evidence")
    else:
        if pack["evidence"].get("claimless"):
            blueprint = blueprint.model_copy(update={"falsifiable_hypothesis": question})
        graph = m.IhcgCompiler().compile_from_prompt(question, **{k: v for k, v in pack.items() if k not in {"extensions", "execution", "notes"}})
        for extension in pack.get("extensions", ()):
            graph = m.IhcgCompiler().extend_stage(graph, question, extension["evidence"], extension["domain"], extension["archetype"])
        from .epistemic import compile_blueprint_ihcg
        compile_blueprint_ihcg(blueprint)
    return blueprint

parse_planned_blueprint = _parse_planned_blueprint
