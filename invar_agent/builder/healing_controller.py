"""Zero-token repairs and strictly leaf-scoped, budgeted source proposals."""
from __future__ import annotations

from functools import lru_cache
import ast
import copy
import json
import math
import os
import re
from dataclasses import dataclass
from uuid import uuid4

from invar_agent.llm.errors import complete_for_builder, redact_secrets

from .circuit_breaker import BuildBreakerBudget
from .error_taxonomy import BuildFault
from .his_cache import interface_digest, port_signature
from .leaf_policy import LEAF_SYSTEM_PROMPT
from .uast_models import builder_backend, canonical_json


def _defined_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.add((alias.asname or alias.name).split(".")[0])
    return names


def _ensure_nonempty_stmt_list(stmts: list[ast.stmt], *, allow_empty: bool = False) -> list[ast.stmt]:
    out: list[ast.stmt] = []
    for stmt in stmts:
        if isinstance(stmt, ast.If):
            stmt.body = _ensure_nonempty_stmt_list(stmt.body, allow_empty=True)
            stmt.orelse = _ensure_nonempty_stmt_list(stmt.orelse, allow_empty=True)
            if not stmt.body:
                stmt.body = [ast.Pass()]
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            stmt.body = _ensure_nonempty_stmt_list(stmt.body, allow_empty=False)
            stmt.orelse = _ensure_nonempty_stmt_list(stmt.orelse, allow_empty=True)
        elif isinstance(stmt, (ast.With, ast.AsyncWith, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            stmt.body = _ensure_nonempty_stmt_list(stmt.body, allow_empty=False)
        elif isinstance(stmt, ast.Try):
            stmt.body = _ensure_nonempty_stmt_list(stmt.body, allow_empty=False)
            stmt.orelse = _ensure_nonempty_stmt_list(stmt.orelse, allow_empty=True)
            stmt.finalbody = _ensure_nonempty_stmt_list(stmt.finalbody, allow_empty=True)
            for handler in stmt.handlers:
                handler.body = _ensure_nonempty_stmt_list(handler.body, allow_empty=False)
        out.append(stmt)
    if not out and not allow_empty:
        out.append(ast.Pass())
    return out


def _ensure_nonempty_blocks(tree: ast.AST) -> ast.AST:
    if isinstance(tree, ast.Module):
        tree.body = _ensure_nonempty_stmt_list(tree.body, allow_empty=True)
    elif isinstance(tree, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        tree.body = _ensure_nonempty_stmt_list(tree.body, allow_empty=False)
    ast.fix_missing_locations(tree)
    return tree


_RESERVED_HELPERS = frozenset({"_invar_sdiv", "safe_sqrt", "safe_log", "safe_exp", "smooth_clamp"})


def _is_reserved_helper_name(name: str) -> bool:
    return name in _RESERVED_HELPERS or name.startswith("_invar_original_")


def _is_tier1_wrapper_pair(tree: ast.Module, original_name: str) -> bool:
    port_name = original_name[len("_invar_original_"):]
    if not port_name:
        return False
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == port_name and node.body:
            first = node.body[0]
            if (isinstance(first, ast.Assign) and len(first.targets) == 1
                    and isinstance(first.targets[0], ast.Name) and first.targets[0].id == "result"
                    and isinstance(first.value, ast.Call) and isinstance(first.value.func, ast.Name)
                    and first.value.func.id == original_name):
                return True
    return False


@lru_cache(maxsize=1)
def _canonical_kernel_runtime_dumps() -> dict[str, set[str]]:
    from .emitters.hybrid_compute import KERNEL_RUNTIME
    from ..research.kernel_purity import SAFE_DIV_SRC

    out: dict[str, set[str]] = {}
    for src in (KERNEL_RUNTIME, SAFE_DIV_SRC):
        for node in ast.parse(src).body:
            if isinstance(node, ast.FunctionDef) and node.name in _RESERVED_HELPERS:
                out.setdefault(node.name, set()).add(ast.dump(node, annotate_fields=False, include_attributes=False))
    return out


def _sdiv_call(left: ast.expr, right: ast.expr) -> ast.Call:
    return ast.Call(func=ast.Name(id="_invar_sdiv", ctx=ast.Load()), args=[left, right], keywords=[])


def _sanitize_builder_module(code: str) -> str:
    """Totalize scalar arithmetic in Builder leaf modules (fail-closed DOMAIN_ERROR)."""
    helpers = {
        "_invar_sdiv": (
            "def _invar_sdiv(a, b):\n"
            "    if isinstance(a, numbers.Complex) and isinstance(b, numbers.Complex):\n"
            "        if b == 0 or not (cmath.isfinite(a) and cmath.isfinite(b)):\n"
            "            raise ValueError(f'DOMAIN_ERROR: division by zero or non-finite operand ({a}, {b})')\n"
            "        q = a / b\n"
            "        if not cmath.isfinite(q):\n"
            "            raise ValueError(f'DOMAIN_ERROR: non-finite division result ({a}, {b})')\n"
            "        return q\n"
            "    q = a / b\n"
            "    if hasattr(q, '__array__') and not bool(((q - q) == 0).all()):\n"
            "        raise ValueError('DOMAIN_ERROR: non-finite array division result')\n"
            "    return q\n"
        ),
        "safe_sqrt": "def safe_sqrt(x):\n    if not math.isfinite(x) or x < 0.0:\n        raise ValueError(f'DOMAIN_ERROR: sqrt of negative or non-finite value ({x})')\n    return math.sqrt(x)\n",
        "safe_log": "def safe_log(x):\n    if not math.isfinite(x) or x <= 0.0:\n        raise ValueError(f'DOMAIN_ERROR: log of non-positive or non-finite value ({x})')\n    return math.log(x)\n",
        "safe_exp": "def safe_exp(x):\n    if not math.isfinite(x) or x > 709.0:\n        raise ValueError(f'DOMAIN_ERROR: exp overflow or non-finite value ({x})')\n    return math.exp(x)\n",
    }
    canonical_dumps: dict[str, set[str]] = {
        name: {ast.dump(ast.parse(src).body[0], annotate_fields=False, include_attributes=False)}
        for name, src in helpers.items()
    }
    for name, dumps in _canonical_kernel_runtime_dumps().items():
        canonical_dumps.setdefault(name, set()).update(dumps)
    needed: set[str] = set()

    try:
        tree = ast.parse(code)
        top_body = set(tree.body)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and _is_reserved_helper_name(node.name):
                if node in top_body and node.name in canonical_dumps and ast.dump(node, annotate_fields=False, include_attributes=False) in canonical_dumps[node.name]:
                    continue
                if node in top_body and node.name.startswith("_invar_original_") and _is_tier1_wrapper_pair(tree, node.name):
                    continue
                raise BuildFault("PY_DOMAIN_ARITHMETIC_GUARD", f"reserved helper shadowed: {node.name}")
            elif isinstance(node, (ast.AsyncFunctionDef, ast.ClassDef)) and _is_reserved_helper_name(node.name):
                raise BuildFault("PY_DOMAIN_ARITHMETIC_GUARD", f"reserved helper shadowed: {node.name}")
            elif isinstance(node, ast.arg) and _is_reserved_helper_name(node.arg):
                raise BuildFault("PY_DOMAIN_ARITHMETIC_GUARD", f"reserved helper shadowed: {node.arg}")
            elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)) and _is_reserved_helper_name(node.id):
                raise BuildFault("PY_DOMAIN_ARITHMETIC_GUARD", f"reserved helper shadowed: {node.id}")
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    bound = (alias.asname or alias.name).split(".")[0]
                    if _is_reserved_helper_name(bound):
                        raise BuildFault("PY_DOMAIN_ARITHMETIC_GUARD", f"reserved helper shadowed: {bound}")
            elif isinstance(node, (ast.Global, ast.Nonlocal)):
                for name in node.names:
                    if _is_reserved_helper_name(name):
                        raise BuildFault("PY_DOMAIN_ARITHMETIC_GUARD", f"reserved helper shadowed: {name}")

        existing_names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        candidate_tree = copy.deepcopy(tree)
        guard_top_body = set(candidate_tree.body)

        class Guard(ast.NodeTransformer):
            def __init__(self) -> None:
                self._tmp_idx = 0

            def _fresh_tmp(self, stem: str) -> str:
                while True:
                    cand = f"_invar_aug_{stem}_{self._tmp_idx}"
                    self._tmp_idx += 1
                    if cand not in existing_names:
                        existing_names.add(cand)
                        return cand

            def visit_FunctionDef(self, node):
                return node if node in guard_top_body and node.name in helpers else self.generic_visit(node)

            def visit_BinOp(self, node):
                self.generic_visit(node)
                if isinstance(node.op, ast.Div):
                    needed.add("_invar_sdiv")
                    return ast.copy_location(_sdiv_call(node.left, node.right), node)
                return node

            def visit_AugAssign(self, node):
                self.generic_visit(node)
                if not isinstance(node.op, ast.Div):
                    return node
                needed.add("_invar_sdiv")
                tgt = node.target
                if isinstance(tgt, ast.Name):
                    return ast.copy_location(ast.Assign(targets=[ast.Name(id=tgt.id, ctx=ast.Store())], value=_sdiv_call(ast.Name(id=tgt.id, ctx=ast.Load()), node.value)), node)
                if isinstance(tgt, ast.Subscript):
                    obj_v, key_v, kv = self._fresh_tmp("obj"), self._fresh_tmp("key"), tgt.slice
                    if isinstance(kv, ast.Slice):
                        kv = ast.Call(func=ast.Name(id="slice", ctx=ast.Load()), args=[x if x is not None else ast.Constant(None) for x in (kv.lower, kv.upper, kv.step)], keywords=[])
                    sub = lambda ctx: ast.Subscript(value=ast.Name(id=obj_v, ctx=ast.Load()), slice=ast.Name(id=key_v, ctx=ast.Load()), ctx=ctx)
                    stmts = [ast.Assign(targets=[ast.Name(id=obj_v, ctx=ast.Store())], value=tgt.value), ast.Assign(targets=[ast.Name(id=key_v, ctx=ast.Store())], value=kv), ast.Assign(targets=[sub(ast.Store())], value=_sdiv_call(sub(ast.Load()), node.value))]
                    return [ast.copy_location(s, node) for s in stmts]
                if isinstance(tgt, ast.Attribute):
                    obj_v = self._fresh_tmp("obj")
                    attr = lambda ctx: ast.Attribute(value=ast.Name(id=obj_v, ctx=ast.Load()), attr=tgt.attr, ctx=ctx)
                    stmts = [ast.Assign(targets=[ast.Name(id=obj_v, ctx=ast.Store())], value=tgt.value), ast.Assign(targets=[attr(ast.Store())], value=_sdiv_call(attr(ast.Load()), node.value))]
                    return [ast.copy_location(s, node) for s in stmts]
                return node

            def visit_Call(self, node):
                self.generic_visit(node)
                if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == "math" and node.func.attr in {"sqrt", "log", "exp"}:
                    name = "safe_" + node.func.attr
                    needed.add(name)
                    node.func = ast.Name(id=name, ctx=ast.Load())
                return node

        prev_dump = ast.dump(tree, annotate_fields=False, include_attributes=False)
        candidate_tree = Guard().visit(candidate_tree)
        if not needed:
            return code
        names = _defined_names(candidate_tree)
        index = 0
        while index < len(candidate_tree.body) and (isinstance(candidate_tree.body[index], (ast.Import, ast.ImportFrom)) or (isinstance(candidate_tree.body[index], ast.Expr) and isinstance(candidate_tree.body[index].value, ast.Constant) and isinstance(candidate_tree.body[index].value.value, str))):
            index += 1
        injected = sorted(needed - names)
        for name in injected:
            defs = ast.parse(helpers[name]).body
            candidate_tree.body[index:index] = defs
            index += len(defs)
        req_mods = (["math"] if set(injected) & {"safe_sqrt", "safe_log", "safe_exp"} else []) + (["numbers", "cmath"] if "_invar_sdiv" in injected else [])
        for mod_name in req_mods:
            if not any(isinstance(n, ast.Import) and any(a.name == mod_name and a.asname in {None, mod_name} for a in n.names) for n in candidate_tree.body):
                imp_idx = 0
                while imp_idx < len(candidate_tree.body) and ((isinstance(candidate_tree.body[imp_idx], ast.Expr) and isinstance(candidate_tree.body[imp_idx].value, ast.Constant) and isinstance(candidate_tree.body[imp_idx].value.value, str)) or (isinstance(candidate_tree.body[imp_idx], ast.ImportFrom) and candidate_tree.body[imp_idx].module == "__future__")):
                    imp_idx += 1
                candidate_tree.body.insert(imp_idx, ast.Import(names=[ast.alias(name=mod_name)]))
        _ensure_nonempty_blocks(candidate_tree)
        if ast.dump(candidate_tree, annotate_fields=False, include_attributes=False) == prev_dump:
            return code
        result = ast.unparse(candidate_tree) + "\n"
        ast.parse(result)
        return result
    except BuildFault:
        raise
    except Exception as exc:  # noqa: BLE001
        raise BuildFault("PY_DOMAIN_ARITHMETIC_GUARD", f"failed to sanitize builder module: {exc}") from exc


@dataclass
class HealingResult:
    source: str
    tokens_used: int = 0
    frozen_his_digest: str | None = None


class HealingController:
    def __init__(self, llm_client=None, *, diagnostics_dir=None):
        self.llm_client = llm_client
        self.diagnostics_dir = diagnostics_dir

    def tier0(self, source: str, module_kind="llm_extension_slot") -> HealingResult:
        try:
            result = json.loads(builder_backend().heal_builder_tier0(source, module_kind))
        except ValueError as exc:
            raise BuildFault("PY_SYNTAX_ERROR", str(exc)) from exc
        code = result["code"]
        sanitized = _sanitize_builder_module(code)
        ast.parse(sanitized)
        return HealingResult(sanitized)

    def causal_slice(self, uast, module_id):
        return json.loads(builder_backend().extract_hin_causal_slice(uast.model_dump_json(), module_id, 3))

    def tier1(self, source, port, *, error_code="HIS_CONTRACT_DRIFT", details=None) -> HealingResult:
        details = details or {}
        if interface_digest(port_signature(port)) != port.his_digest:
            raise BuildFault("HIS_CONTRACT_DRIFT", "Frozen port itself changed")
        tree = ast.parse(source)
        function = next((node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == port.port_name), None)
        if function is None or function.args.vararg or function.args.kwarg or function.args.posonlyargs or function.args.kwonlyargs:
            raise BuildFault("HIS_CONTRACT_DRIFT", "No unambiguous structural adapter exists")
        expected = [field.name for field in port.inputs]
        current = [arg.arg for arg in function.args.args]
        if set(expected) != set(current):
            raise BuildFault("HIS_CONTRACT_DRIFT", "Structural adaptation cannot invent missing input semantics")
        original = "_invar_original_" + port.port_name
        if any(isinstance(node, ast.FunctionDef) and node.name == original for node in tree.body):
            raise BuildFault("HIS_CONTRACT_DRIFT", "Structural adapter already installed")
        function.name = original
        arguments = ", ".join(f"{name}={name}" for name in current)
        body = [f"def {port.port_name}({', '.join(expected)}):", f"    result = {original}({arguments})"]
        if len(port.outputs) == 1:
            name = port.outputs[0].name
            body += ["    if not isinstance(result, dict):", f"        result = {{{name!r}: getattr(result, {name!r}) if hasattr(result, {name!r}) else result}}"]
        else:
            names = [field.name for field in port.outputs]
            body += ["    if isinstance(result, (list, tuple)):", f"        result = dict(zip({names!r}, result))",
                     "    elif not isinstance(result, dict):", f"        result = {{name: getattr(result, name) for name in {names!r}}}"]
        if error_code == "HIN_SI_DIM_MISMATCH":
            if details.get("source_dimension") != details.get("target_dimension") or details.get("source_dimension") is None:
                raise BuildFault("HIN_SI_DIM_MISMATCH", "Incommensurable dimensions cannot be coerced")
            scale = float(details.get("unit_scale", 1))
            if not math.isfinite(scale) or scale <= 0:
                raise BuildFault("HIN_SI_DIM_MISMATCH", "Invalid SI coercion scale")
            for field in port.outputs:
                if field.scalar_type == "f64":
                    body.append(f"    result[{field.name!r}] *= {scale!r}")
        if error_code == "HIN_SEMANTIC_TAG_MISMATCH":
            raise BuildFault(error_code, "Semantic tags require an authorized scientific correction")
        if error_code == "BOUND_CLAMP_VIOLATION":
            raise BuildFault(error_code, "leaf output violates its declared bounds; values are never clamped")
        body.append("    return result")
        code = ast.unparse(tree) + "\n\n" + "\n".join(body) + "\n"
        ast.parse(code)
        return HealingResult(code, frozen_his_digest=port.his_digest)

    def tier2(self, source, node, port, uast, diagnostic, budget: BuildBreakerBudget) -> HealingResult:
        if node.kind != "llm_extension_slot":
            raise BuildFault("TIER2_FORBIDDEN_FOR_DETERMINISTIC_MODULE", "Tier-2 is restricted to extension slots")
        if self.llm_client is None:
            raise BuildFault("LLM_AUTH_ERROR", "No leaf synthesis client is configured")
        payload = {"entry_point_signature": f"def {port.port_name}({', '.join(field.name for field in port.inputs)}):",
            "required_output_keys": [field.name for field in port.outputs],
            "intent": node.intent_summary,
            "hin_causal_slice": self.causal_slice(uast, node.node_id),
            "frozen_interface": {"schema": port.model_dump(mode="json"), "frozen_his_digest": node.frozen_his_digest},
            "diagnostic": str(diagnostic)[-4000:], "source": source[:16000]}
        prompt = canonical_json(payload)
        remaining = budget.max_global_repair_tokens - budget.used_repair_tokens
        estimate = len(prompt.encode()) + 512
        if remaining <= estimate:
            raise BuildFault("LLM_QUOTA_EXHAUSTED", "Repair token reservation would exceed global budget")
        response = complete_for_builder(self.llm_client, prompt, system=LEAF_SYSTEM_PROMPT,
            max_tokens=min(4096, remaining - estimate), temperature=0.0)
        tokens = max(0, response.input_tokens) + max(0, response.output_tokens)
        budget.used_repair_tokens += tokens
        if self.diagnostics_dir is not None:
            self.diagnostics_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            path = self.diagnostics_dir / (uuid4().hex + ".json")
            payload = dict(module_id=node.node_id, input_tokens=response.input_tokens, output_tokens=response.output_tokens,
                raw_response=redact_secrets(response.content, api_key=getattr(self.llm_client, "api_key", None)))
            with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as stream:
                json.dump(payload, stream, ensure_ascii=True, indent=2)
        if budget.used_repair_tokens > budget.max_global_repair_tokens:
            raise BuildFault("LLM_QUOTA_EXHAUSTED", "Provider exceeded reserved repair tokens")
        code = response.content.strip()
        fenced = re.fullmatch(r"```(?:python|py)?[ \t]*\r?\n([\s\S]*?)\r?\n```[ \t]*", code, re.IGNORECASE)
        if fenced:
            code = fenced.group(1).strip()
        return HealingResult(code + "\n", tokens_used=tokens)
