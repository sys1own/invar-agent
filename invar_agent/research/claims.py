"""Typed claim records, obligation classification and computation certificates (UPG-002)."""
from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_serializer



class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class ClaimRole(str, Enum):
    HYPOTHESIS = "HYPOTHESIS"
    OPERATING_DOMAIN = "OPERATING_DOMAIN"
    SIMULATION_SETTING = "SIMULATION_SETTING"
    REQUESTED_QUANTITY = "REQUESTED_QUANTITY"


class Relation(str, Enum):
    LT = "<"
    LE = "<="
    GT = ">"
    GE = ">="
    EQ = "=="
    NE = "!="
    IN = "in"
    NONE = "none"


class SpanRef(_Strict):
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    quote: str = Field(min_length=1, max_length=600)


class ClaimRecord(_Strict):
    id: str = Field(pattern=r"^c[0-9]{1,3}$")
    role: ClaimRole
    modality: Literal["REQUIREMENT", "CLAIM"] = "CLAIM"
    subject: str = Field(min_length=1, max_length=120)
    symbol: str | None = None
    relation: Relation = Relation.NONE
    value: str | None = None
    value_hi: str | None = None
    unit: str | None = None
    quantifier: Literal["FORALL", "EXISTS", "BOUNDARY", "POINT"] = "POINT"
    time_scope: Literal["NONE", "ALWAYS", "EVENTUALLY", "AT_END", "WINDOW"] = "NONE"
    window: tuple[str, str] | None = None
    entity: str = "system"
    scope_id: str = "s0"
    condition: str | None = None
    span: SpanRef


class ClaimSet(_Strict):
    question_kind: Literal["POLAR", "EXISTENTIAL", "UNIVERSAL", "COMPUTE", "DESIGN", "MIXED"] = "MIXED"
    records: list[ClaimRecord] = Field(default_factory=list, max_length=64)


class ObligationClass(str, Enum):
    NONTRIVIAL = "NONTRIVIAL"
    DEFINITIONAL = "DEFINITIONAL"
    DOMAIN_ENTAILED = "DOMAIN_ENTAILED"
    UNDECIDED = "UNDECIDED"


# ---------------------------------------------------------------------------
# UPG-002 Full (Sprint 2): Quantitative clause scanner, role admissibility,
# coverage & strength verification, obligation classification, COMPUTED_NO_CLAIM
# ---------------------------------------------------------------------------

import ast as _ast
import copy as _copy
import hmac as _hmac
import json as _json
from typing import Any as _Any, Mapping as _Mapping, Sequence as _Sequence

from invar_agent.ir.provenance import (
    QuantitativeClause as QuantitativeClause,  # noqa: F401
    _CLAUSE_BREAK as _CLAUSE_BREAK,  # noqa: F401
    _NUM_TOKEN_RE as _NUM_TOKEN_RE,  # noqa: F401
    _QUANT_PHRASE_RE as _QUANT_PHRASE_RE,  # noqa: F401
    _TEMPORAL_SCOPE as _TEMPORAL_SCOPE,  # noqa: F401
    _TRAJECTORY_FUNCTIONALS as _TRAJECTORY_FUNCTIONALS,  # noqa: F401
    _uses_trajectory_functional as _uses_trajectory_functional,  # noqa: F401
    check_bound_temporal_scope as check_bound_temporal_scope,  # noqa: F401
    enforce_role_admissibility as enforce_role_admissibility,  # noqa: F401
    scan_quantitative_clauses as scan_quantitative_clauses,  # noqa: F401
)



def _inline_ast_fixed_point(
    expr_str: str,
    algebraic_defs: _Mapping[str, str],
    max_iters: int = 16,
) -> Optional[str]:
    """Inline algebraic observables & lets to a fixed point on the AST; return None on cycle."""
    try:
        tree = _ast.parse(expr_str, mode="eval").body
        def_asts = {k: _ast.parse(v, mode="eval").body for k, v in algebraic_defs.items()}
    except SyntaxError:
        return expr_str

    for _ in range(max_iters):
        changed = False

        class _Inline(_ast.NodeTransformer):
            def visit_Name(self, node: _ast.Name) -> _ast.AST:
                nonlocal changed
                if node.id in def_asts:
                    changed = True
                    return _copy.deepcopy(def_asts[node.id])
                return node

        tree = _Inline().visit(tree)
        _ast.fix_missing_locations(tree)
        if not changed:
            return _ast.unparse(tree)
    return None  # Cycle detected


def classify_obligations(
    obligations: _Sequence[_Mapping[str, _Any]],
    algebraic_defs: _Mapping[str, str],
    env_assumptions: _Sequence[str],
    claim_box: _Mapping[str, tuple[float, float]],
    *,
    conservation_pools: set[str] | None = None,
) -> dict[str, _Any]:
    """UPG-002 obligation classification & auxiliary pruning before preflight/ingest.

    Returns:
      {
        "hypothesis_obligations": [...],
        "conservation_guards": [...],
        "diagnostic_assertions": [...],
        "pruned_auxiliary": [...],
        "classifications": {ob_id: ObligationClass.value},
        "abort_tautological": bool,
      }
    """
    import sympy as sp
    from invar_agent.research import meaningfulness as m

    pools = conservation_pools or set()
    hyp_obs: list[dict[str, _Any]] = []
    guards: list[dict[str, _Any]] = []
    diag_asserts: list[dict[str, _Any]] = []
    pruned: list[dict[str, _Any]] = []
    classes: dict[str, str] = {}

    env_expr = m._and(env_assumptions) if env_assumptions else "True"

    for idx, raw_ob in enumerate(obligations):
        ob = dict(raw_ob)
        ob_id = str(ob.get("id") or f"ob_{idx}")
        expr_str = str(ob.get("expression") or "").strip()
        claim_ids = list(ob.get("claim_ids") or [])

        inlined = _inline_ast_fixed_point(expr_str, algebraic_defs)
        if inlined is None:
            cls = ObligationClass.UNDECIDED
        else:
            # (a) Exact symbolic identity check (cancel / trigsimp)
            is_identity = False
            try:
                node = m._parse(inlined)
                if isinstance(node, _ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], _ast.Eq):
                    lhs_s = sp.sympify(_ast.unparse(node.left), rational=True)
                    rhs_s = sp.sympify(_ast.unparse(node.comparators[0]), rational=True)
                    diff = sp.cancel(lhs_s - rhs_s)
                    if diff == 0 or sp.trigsimp(diff) == 0:
                        is_identity = True
            except Exception:
                is_identity = False

            if is_identity:
                cls = ObligationClass.DEFINITIONAL
            else:
                # (b)/(c)/(d) Z3 check on inlined expression over claim_box
                try:
                    free_vars = m._variables(m._parse(inlined))
                    if env_assumptions:
                        free_vars |= m._variables(m._parse(env_expr))
                    box = dict(claim_box)
                    for fv in free_vars:
                        if fv not in box:
                            box[fv] = (-1e6, 1e6)
                    q_expr = m._and([env_expr, f"not ({inlined})"]) if env_assumptions else f"not ({inlined})"
                    res = m.solve_query(q_expr, box, witness=False, timeout_ms=500)
                    if res.status == "UNSAT":
                        cls = ObligationClass.DOMAIN_ENTAILED
                    elif res.status == "SAT":
                        cls = ObligationClass.NONTRIVIAL
                    else:
                        cls = ObligationClass.UNDECIDED
                except Exception:
                    cls = ObligationClass.UNDECIDED

        classes[ob_id] = cls.value
        is_hypothesis = bool(claim_ids) or ob.get("obligation_class") == "HYPOTHESIS_TARGET"
        if not is_hypothesis:
            # Auxiliary obligation
            if cls in (ObligationClass.DEFINITIONAL, ObligationClass.DOMAIN_ENTAILED):
                pruned.append({
                    "code": "PRUNED_AUXILIARY_OBLIGATION",
                    "id": ob_id,
                    "expression": expr_str,
                    "classification": cls.value,
                })
            elif ob.get("pool_id") in pools or ob.get("obligation_class") == "CONSERVATION_GUARD":
                guards.append(ob)
            else:
                diag_asserts.append(ob)
        else:
            hyp_obs.append(ob)

    # Abort TAUTOLOGICAL_TARGET iff EVERY hypothesis obligation is DEFINITIONAL or DOMAIN_ENTAILED
    abort_taut = bool(hyp_obs) and all(
        classes[str(ob.get("id") or f"ob_{i}")] in (ObligationClass.DEFINITIONAL.value, ObligationClass.DOMAIN_ENTAILED.value)
        for i, ob in enumerate(hyp_obs)
        if str(ob.get("id") or f"ob_{i}") in classes
    )
    return {
        "hypothesis_obligations": hyp_obs,
        "conservation_guards": guards,
        "diagnostic_assertions": diag_asserts,
        "pruned_auxiliary": pruned,
        "classifications": classes,
        "abort_tautological": abort_taut,
    }


# ---------------------------------------------------------------------------
# COMPUTED_NO_CLAIM (deliberately NOT a member of EpistemicVerdict)
# ---------------------------------------------------------------------------

class ComputedVerdict(str, Enum):
    COMPUTED_NO_CLAIM = "COMPUTED_NO_CLAIM"


class ComputedQuantity(_Strict):
    name: str
    expression: str
    unit: str
    value: float
    lo: float
    hi: float
    epsilon_total: float = Field(ge=0.0)
    method: Literal[
        "ALGEBRAIC_INTERVAL",
        "ODE_GCI",
        "TRAJECTORY_FUNCTIONAL",
        "VALIDATED_FLOW",
        "VALIDATED_BOUNDARY",
        "FIXED_POINT_KRAWCZYK",
        "MC_EMPIRICAL_BERNSTEIN",
    ]
    claim_ids: tuple[str, ...] = ()


class ComputationCertificate(_Strict):
    schema_version: Literal["computation_no_claim.v1"] = "computation_no_claim.v1"
    run_id: str
    epistemic_verdict: ComputedVerdict = ComputedVerdict.COMPUTED_NO_CLAIM
    ihcg_digest: str
    uast_digest: str
    purity_audit: _Any
    fidelity_audits: dict[str, _Any] = Field(default_factory=dict)
    quantities: tuple[ComputedQuantity, ...]
    claim_set_digest: str
    assumptions_ledger: tuple[_Any, ...] = ()
    boundary: dict[str, _Any] | None = None  # the record of a certified threshold search
    blake3_receipt: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_serializer(mode="wrap")
    def serialize_computation(self, handler):
        data = handler(self)
        if self.boundary is None:  # certificates sealed without a search keep their receipts
            data.pop("boundary", None)
        return data


def seal_computation_certificate(cert: ComputationCertificate) -> ComputationCertificate:
    from invar_agent import _native

    unsigned = cert.model_copy(update={"blake3_receipt": "0" * 64})
    receipt = _native.py_compute_certificate_receipt(
        _json.dumps(unsigned.model_dump(mode="json"), allow_nan=False)
    )
    return unsigned.model_copy(update={"blake3_receipt": receipt})


def verify_computation_certificate(cert: ComputationCertificate) -> bool:
    from invar_agent import _native

    unsigned = cert.model_copy(update={"blake3_receipt": "0" * 64})
    expected = _native.py_compute_certificate_receipt(
        _json.dumps(unsigned.model_dump(mode="json"), allow_nan=False)
    )
    return _hmac.compare_digest(cert.blake3_receipt, expected)


# ---------------------------------------------------------------------------
# PROVED_ON_DOMAIN (a proof of the stated claim; deliberately NOT a member of EpistemicVerdict)
# ---------------------------------------------------------------------------

class ProofVerdict(str, Enum):
    PROVED_ON_DOMAIN = "PROVED_ON_DOMAIN"


class ProvedAxis(_Strict):
    """One input of the model the proof holds over, with where its value came from."""
    name: str
    lo: float
    hi: float
    provenance: Literal["stated", "standard", "assumed"]


class ClaimProofCertificate(_Strict):
    """A claim proved by rigorous enclosure over the domain it was stated on. It asserts neither novelty nor a mechanism."""
    schema_version: Literal["claim_proved_on_domain.v1"] = "claim_proved_on_domain.v1"
    run_id: str
    epistemic_verdict: ProofVerdict = ProofVerdict.PROVED_ON_DOMAIN
    ihcg_digest: str
    uast_digest: str
    hypothesis_quote: str
    claim: tuple[str, ...] = Field(min_length=1)
    quantifier: Literal["FORALL", "EXISTS"]
    domain: tuple[ProvedAxis, ...] = ()
    margin_lo: float
    margin_hi: Optional[float] = None  # unbounded where an event never happens
    witness: dict[str, float] | None = None
    cover: dict[str, _Any]  # engine, boxes, calls and the digest of the leaves
    conditions: tuple[str, ...] = ()
    purity_audit: dict[str, _Any] = Field(default_factory=dict)
    blake3_receipt: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_serializer(mode="wrap")
    def serialize_proof(self, handler):
        data = handler(self)
        if self.witness is None:
            data.pop("witness", None)
        return data


def seal_claim_proof_certificate(cert: ClaimProofCertificate) -> ClaimProofCertificate:
    from invar_agent import _native

    unsigned = cert.model_copy(update={"blake3_receipt": "0" * 64})
    receipt = _native.py_compute_certificate_receipt(_json.dumps(unsigned.model_dump(mode="json"), allow_nan=False))
    return unsigned.model_copy(update={"blake3_receipt": receipt})


def verify_claim_proof_certificate(cert: ClaimProofCertificate) -> bool:
    """The receipt matches and the margin is a proof: a bound strictly on the proving side of zero."""
    from invar_agent import _native

    unsigned = cert.model_copy(update={"blake3_receipt": "0" * 64})
    expected = _native.py_compute_certificate_receipt(_json.dumps(unsigned.model_dump(mode="json"), allow_nan=False))
    return _hmac.compare_digest(cert.blake3_receipt, expected) and cert.margin_lo > 0.0
