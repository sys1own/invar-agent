"""Deterministic identifier repair on raw Stage 2 JSON, applied before schema validation.

Two kinds of name cannot pass the wire contract: ids that are not identifiers (`REQ-001`) and symbol
names that collide with reserved math names (a physical `e`). Both are renamed once, and every
symbol-bearing field is rewritten with the same mapping. Prose, quotes and units are never touched.
"""
from __future__ import annotations

import math
import re
from typing import Any

from invar_agent.nl.contracts import RESERVED_NAMES

_REPAIRABLE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_ .\-]*")
_VALID = re.compile(r"[A-Za-z][A-Za-z0-9_]*")

# Expression fields hold formulas; name fields hold exactly one symbol (or a list of them).
EXPRESSION_FIELDS: dict[str, tuple[str, ...]] = {
    "": ("horizon_low", "horizon_high"),
    "symbols": ("value_expr", "domain_low", "domain_high", "discrete_values"),
    "equations": ("lhs", "rhs", "regime_condition"),
    "families": ("rhs_expr",),
    "axes": ("bc_low_value", "bc_high_value"),
    "conservation_pools": ("total_expr", "coefficients"),
    "functionals": ("target", "window_low", "window_high"),
    "intent_items": ("predicate_expr",),
    "leaf_extensions": ("postconditions",),
    "leaf_outputs": ("range_low", "range_high"),
}
NAME_FIELDS: dict[str, tuple[str, ...]] = {
    "": ("independent_var",),
    "symbols": ("name",),
    "equations": ("solve_for",),
    "families": ("state_name",),
    "axes": ("length_symbol", "coordinate_symbol"),
    "conservation_pools": ("members",),
    "analyses": ("states", "parameter", "output"),
    "builder_overlay": ("input_ports", "output_ports", "sweep_parameters", "calibration_targets"),
    "dataset_bindings": ("symbol",),
    "leaf_extensions": ("input_symbols", "output_names"),
    "leaf_outputs": ("name",),
}
_ID_COLLECTIONS = ("equations", "families", "conservation_pools", "intent_items", "analyses",
                   "assumptions_ledger", "leaf_extensions")


def _dicts(value: Any) -> list[dict[str, Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _collections(out: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    found: list[tuple[str, dict[str, Any]]] = [("", out)]
    for name in ("symbols", "equations", "families", "conservation_pools", "functionals",
                 "intent_items", "analyses", "assumptions_ledger"):
        found.extend((name, item) for item in _dicts(out.get(name)))
    for family in _dicts(out.get("families")):
        found.extend(("axes", axis) for axis in _dicts(family.get("axes")))
    overlay = out.get("builder_overlay")
    if isinstance(overlay, dict):
        found.append(("builder_overlay", overlay))
        for name in ("dataset_bindings", "leaf_extensions", "leaf_outputs"):
            found.extend((name, item) for item in _dicts(overlay.get(name)))
    return found


def _is_builtin_value(sym: dict[str, Any]) -> bool:
    """True when a `pi`/`e` declaration is the mathematical constant (empty or equal to its value)."""
    raw = str(sym.get("value_expr", "") or "").strip()
    if not raw:
        return True
    try:
        value = float(raw)
    except ValueError:
        return raw in ("pi", "e")
    target = math.pi if sym.get("name") == "pi" else math.e
    return abs(value - target) <= 1e-5 * target


def is_builtin_redeclaration(sym: dict[str, Any]) -> bool:
    return sym.get("name") in ("pi", "e") and sym.get("role") == "constant" and _is_builtin_value(sym)


def _identifier(name: str, prefix: str) -> str:
    text = re.sub(r"[ .\-]+", "_", name.strip())
    return text if _VALID.fullmatch(text) else f"{prefix}_{text.lstrip('_')}"


def _claim(name: str, alias: str, taken: set[str]) -> str:
    if alias in taken:
        raise ValueError(f"E_ALIAS_COLLISION: {name!r} and an existing identifier both become {alias!r}")
    taken.add(alias)
    return alias


def _symbol_mapping(out: dict[str, Any]) -> dict[str, str]:
    declared = [("symbols", "name", s) for s in _dicts(out.get("symbols")) if not is_builtin_redeclaration(s)]
    declared += [("functionals", "id", f) for f in _dicts(out.get("functionals"))]
    taken = {str(item.get(key, "")) for _, key, item in declared}
    mapping: dict[str, str] = {}
    for collection, key, item in declared:
        name = str(item.get(key, ""))
        if name in mapping:
            alias = mapping[name]
        elif name and not _VALID.fullmatch(name) and _REPAIRABLE.fullmatch(name):
            alias = mapping[name] = _claim(name, _identifier(name, "s"), taken)
        elif collection == "symbols" and name in RESERVED_NAMES and "__" not in name:
            alias = f"{name}_sym"
            while alias in taken:
                alias += "_"
            taken.add(alias)
            mapping[name] = alias
        else:
            continue
        item[key] = alias
    return mapping


def _item_id_mapping(out: dict[str, Any]) -> dict[str, str]:
    items = [(name, item) for name, item in _collections(out) if name in _ID_COLLECTIONS]
    taken = {str(item.get("id", "")) for _, item in items}
    mapping: dict[str, str] = {}
    for collection, item in items:
        name = str(item.get("id", ""))
        if not name or _VALID.fullmatch(name) or not _REPAIRABLE.fullmatch(name):
            continue
        if name not in mapping:
            prefix = "slot" if collection == "leaf_extensions" else "id"
            alias = _identifier(name, prefix)
            mapping[name] = _claim(name, alias.lower() if prefix == "slot" else alias, taken)
        item["id"] = mapping[name]
    return mapping


def remap_identifiers(out: dict[str, Any]) -> dict[str, str]:
    """Rename in place; returns the symbol mapping. Raises `ValueError` on an alias collision."""
    symbols = _symbol_mapping(out)
    item_ids = _item_id_mapping(out)
    pattern = None
    if symbols:
        names = "|".join(re.escape(n) for n in sorted(symbols, key=len, reverse=True))
        # A name used as a call head (`d(x)/dt`, `max(a, b)`) is the math function, not the symbol.
        pattern = re.compile(rf"(?<![A-Za-z0-9_.])({names})(?![A-Za-z0-9_])(?!\s*\()")
    for collection, item in _collections(out):
        for fields, rewrite in (
            (NAME_FIELDS, lambda text: symbols.get(text, text)),
            (EXPRESSION_FIELDS, lambda text: pattern.sub(lambda m: symbols[m.group(1)], text) if pattern else text),
        ):
            for key in fields.get(collection, ()):
                value = item.get(key)
                if isinstance(value, str):
                    item[key] = rewrite(value)
                elif isinstance(value, list):
                    item[key] = [rewrite(v) if isinstance(v, str) else v for v in value]
        for key in ("symbol_or_eq_ref", "leaf_id"):
            if isinstance(item.get(key), str):
                item[key] = item_ids.get(item[key], symbols.get(item[key], item[key]))
    return symbols
