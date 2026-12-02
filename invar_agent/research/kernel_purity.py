"""Runtime-owned kernel purity instrumentation, observable seal checks, and trusted intrinsic definitions."""

from __future__ import annotations

import ast
import copy
import math
import re
from typing import Any, Collection, Iterable, List, Optional, Sequence, Set

DIAG_STAB_HITS = 4
DIAG_MAX_PROJ_DRIFT = 5
DIAG_STEP_PROJ_DRIFT = 6
DIAG_STEP_STAB_HITS = 7
DIAG_SIZE = 8

SAFE_DIV_SRC = (
    "def _invar_sdiv(a, b):\n"
    "    if not math.isfinite(a):\n"
    "        a = math.copysign(1e100, a) if math.isinf(a) else 0.0\n"
    "    if not math.isfinite(b):\n"
    "        return 0.0\n"
    "    if b >= 0.0 and b < 1e-30:\n"
    "        return a / 1e-30\n"
    "    if b < 0.0 and b > -1e-30:\n"
    "        return a / (-1e-30)\n"
    "    return a / b\n"
)


def _call_name(func: ast.expr) -> Optional[str]:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        return f"{func.value.id}.{func.attr}"
    return None


def assert_sealed_observables(before: str, after: str, slots: Collection[int]) -> None:
    def writes(source: str) -> List[str]:
        tree = ast.parse(source)
        aliases = {"buf.data", "state", "data"}
        changed = True
        while changed:
            changed = False
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign) and ast.unparse(node.value) in aliases:
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id not in aliases:
                            aliases.add(target.id)
                            changed = True
        result: List[str] = []
        dependencies: Set[str] = set()
        for node in ast.walk(tree):
            targets = (
                node.targets
                if isinstance(node, ast.Assign)
                else [node.target]
                if isinstance(node, (ast.AugAssign, ast.AnnAssign))
                else []
            )
            for target in targets:
                if isinstance(target, ast.Subscript) and ast.unparse(target.value) in aliases:
                    if not isinstance(target.slice, ast.Constant) or target.slice.value in slots:
                        result.append(ast.dump(node, include_attributes=False))
                        dependencies.update(
                            n.id
                            for n in ast.walk(node)
                            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                        )
        captured: Set[str] = set()
        while dependencies - captured:
            name = (dependencies - captured).pop()
            captured.add(name)
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name == name:
                    result.append(ast.dump(node, include_attributes=False))
                    dependencies.update(
                        n.id
                        for n in ast.walk(node)
                        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                    )
                elif isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == name for t in node.targets
                ):
                    result.append(ast.dump(node, include_attributes=False))
                    dependencies.update(
                        n.id for n in ast.walk(node.value) if isinstance(n, ast.Name)
                    )
        return sorted(result)

    if slots and writes(before) != writes(after):
        raise ValueError(
            "T-FORBID-RECALIBRATION: sealed observable or parameter write changed"
        )


def instrument_purity(code: str) -> str:
    tree = ast.parse(code)
    marker = "_invar_purity_mark"
    tree.body = [
        node
        for node in tree.body
        if not isinstance(node, ast.FunctionDef)
        or node.name not in {marker, "_invar_purity_value"}
    ]
    if any(
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "buf"
        and node.attr == "diag"
        for node in ast.walk(tree)
    ):
        raise ValueError("purity diagnostics are runtime-owned")
    if not any(isinstance(n, ast.FunctionDef) and n.name == marker for n in tree.body):
        helper = '''
def _invar_purity_mark(buf, before, after, stabilizer):
    drift = abs(after-before)
    if not math.isfinite(before) or not math.isfinite(after):
        drift = 1e300
    if stabilizer and before != after:
        buf.diag[4] = buf.diag[4]+1.0
        buf.diag[7] = 1.0
    if not stabilizer:
        buf.diag[6] = max(buf.diag[6], drift)
'''
        tree.body[0:0] = ast.parse(helper).body
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef) or fn.name.startswith("_invar_purity_"):
            continue
        if not fn.args.args or fn.args.args[0].arg != "buf":
            continue
        stabilizer = fn.name.startswith("_invar_stabilize")
        projection = fn.name.startswith(("_invar_project", "_invar_enforce"))

        class Instrument(ast.NodeTransformer):
            def visit_FunctionDef(self, node):
                return node

            def visit_AugAssign(self, node):
                old = copy.deepcopy(node.target)
                old.ctx = ast.Load()
                return self.visit_Assign(
                    ast.copy_location(
                        ast.Assign(
                            targets=[node.target],
                            value=ast.BinOp(left=old, op=node.op, right=node.value),
                        ),
                        node,
                    )
                )

            def visit_Assign(self, node):
                if len(node.targets) != 1:
                    return node
                target = node.targets[0]
                if not isinstance(target, ast.Subscript) or ast.unparse(target.value) not in {
                    "buf.data",
                    "state",
                }:
                    return node
                if (
                    isinstance(node.value, ast.Call)
                    and _call_name(node.value.func) == "_invar_purity_value"
                ):
                    return node
                if stabilizer or projection:
                    old = copy.deepcopy(target)
                    old.ctx = ast.Load()
                    value = ast.Call(
                        func=ast.Name(id="_invar_purity_value", ctx=ast.Load()),
                        args=[
                            ast.Name(id="buf", ctx=ast.Load()),
                            old,
                            node.value,
                            ast.Constant(float(stabilizer)),
                        ],
                        keywords=[],
                    )
                    return ast.copy_location(
                        ast.Assign(targets=node.targets, value=value), node
                    )
                target_src = ast.unparse(target)
                clamps = [
                    c
                    for c in ast.walk(node.value)
                    if isinstance(c, ast.Call)
                    and _call_name(c.func) in {"min", "max", "clamp", "clip"}
                ]
                if not clamps:
                    return node
                if any(target_src in ast.unparse(c) for c in clamps):
                    old = copy.deepcopy(target)
                    old.ctx = ast.Load()
                    value = ast.Call(
                        func=ast.Name(id="_invar_purity_value", ctx=ast.Load()),
                        args=[
                            ast.Name(id="buf", ctx=ast.Load()),
                            old,
                            node.value,
                            ast.Constant(0.0),
                        ],
                        keywords=[],
                    )
                    return ast.copy_location(
                        ast.Assign(targets=node.targets, value=value), node
                    )

                class _InstrumentClamp(ast.NodeTransformer):
                    def visit_Call(self, cnode):
                        if _call_name(cnode.func) == "_invar_purity_value":
                            return cnode
                        self.generic_visit(cnode)
                        if (
                            _call_name(cnode.func) in {"min", "max", "clamp", "clip"}
                            and len(cnode.args) >= 2
                        ):
                            non_const = [
                                a for a in cnode.args if not isinstance(a, ast.Constant)
                            ]
                            if len(non_const) == 1:
                                raw_arg = copy.deepcopy(non_const[0])
                                return ast.copy_location(
                                    ast.Call(
                                        func=ast.Name(
                                            id="_invar_purity_value", ctx=ast.Load()
                                        ),
                                        args=[
                                            ast.Name(id="buf", ctx=ast.Load()),
                                            raw_arg,
                                            cnode,
                                            ast.Constant(0.0),
                                        ],
                                        keywords=[],
                                    ),
                                    cnode,
                                )
                        return cnode

                new_val = _InstrumentClamp().visit(copy.deepcopy(node.value))
                return ast.copy_location(
                    ast.Assign(targets=node.targets, value=new_val), node
                )

        transform = Instrument()
        fn.body = [transform.visit(statement) for statement in fn.body]
    if not any(
        isinstance(n, ast.FunctionDef) and n.name == "_invar_purity_value"
        for n in tree.body
    ):
        tree.body[0:0] = ast.parse(
            """
def _invar_purity_value(buf, before, after, stabilizer):
    _invar_purity_mark(buf, before, after, stabilizer)
    return after
"""
        ).body
    if not any(
        isinstance(n, ast.Import)
        and any(a.name == "math" and a.asname in {None, "math"} for a in n.names)
        for n in tree.body
    ):
        tree.body.insert(0, ast.Import(names=[ast.alias(name="math")]))
    helpers = [
        next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == name
        )
        for name in (marker, "_invar_purity_value")
    ]
    tree.body = [n for n in tree.body if n not in helpers]
    position = next(
        (i for i, n in enumerate(tree.body) if isinstance(n, ast.FunctionDef)),
        len(tree.body),
    )
    tree.body[position:position] = helpers
    return ast.unparse(ast.fix_missing_locations(tree))


def purity_audit_from_diag(
    diag, *, domain_tag, static_purity_passed, violations=()
):
    from .meaningfulness import PurityAudit

    if len(diag) != DIAG_SIZE or any(not math.isfinite(v) or v < 0 for v in diag):
        raise ValueError("invalid per-step purity diagnostics")
    counts = [int(v) for v in diag[:5]]
    if any(a != b for a, b in zip(counts, diag[:5])):
        raise ValueError("purity counters must be integral")
    total, preserved, projected, stabilized, hits = counts
    return PurityAudit(
        static_purity_passed=static_purity_passed,
        violations=tuple(violations),
        runtime_stabilizer_hits=hits,
        runtime_max_proj_residual=diag[DIAG_MAX_PROJ_DRIFT],
        total_steps=total,
        preserved_steps=preserved,
        projected_steps=projected,
        stabilized_steps=stabilized,
        enforcement_ratio=(projected + stabilized) / max(1, total),
        domain_tag=domain_tag,
    )


def intrinsic_defs(used: Iterable[str]) -> List[ast.FunctionDef]:
    """Trusted AST definitions for stochastic PRNG intrinsics."""
    src = {
        "invar_splitmix64_stateless": (
            "def invar_splitmix64_stateless(seed, step, channel):\n"
            "    m = 18446744073709551615\n"
            "    s = int(seed) & m\n"
            "    st = int(step) & m\n"
            "    ch = int(channel) & m\n"
            "    z = (s + ((st * 11400714819323198485) & m) + ((ch * 13787848793156543929) & m)) & m\n"
            "    z = ((z ^ (z >> 30)) * 13787848793156543929) & m\n"
            "    z = ((z ^ (z >> 27)) * 10723151780598845931) & m\n"
            "    return (z ^ (z >> 31)) & m\n"
        ),
        "invar_rand_u01": (
            "def invar_rand_u01(seed, step, channel):\n"
            "    val = invar_splitmix64_stateless(seed, step, channel)\n"
            "    u = (val >> 11) * (1.0 / 9007199254740992.0)\n"
            "    return 1e-15 if u <= 1e-15 else (1.0 - 1e-15 if u >= 1.0 - 1e-15 else u)\n"
        ),
    }
    ordered = list(dict.fromkeys(used))
    out: List[ast.FunctionDef] = []
    for name in ordered:
        code = src.get(name)
        if code:
            fn = ast.parse(code).body[0]
            if isinstance(fn, ast.FunctionDef):
                out.append(fn)
    return out


_SLOT_SUM_RE = re.compile(
    r"state\[(\d+)\](?:\s*\+\s*state\[(\d+)\])+"
)


def verified_projection_slots(tree: ast.Module, contracts: Sequence[Any]) -> Set[int]:
    """Identify physical state slots participating in declared conservation sums."""
    slots: Set[int] = set()
    for contract in contracts or ():
        invs = (
            contract.get("invariants", [])
            if isinstance(contract, dict)
            else getattr(contract, "invariants", []) or []
        )
        for inv in invs:
            assertion = str(
                inv.get("assertion", "")
                if isinstance(inv, dict)
                else getattr(inv, "assertion", "") or ""
            )
            for match in _SLOT_SUM_RE.finditer(assertion):
                for idx_str in re.findall(r"state\[(\d+)\]", match.group(0)):
                    slots.add(int(idx_str))
    return slots
