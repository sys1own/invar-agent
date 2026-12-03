"""`invar.intent.v1` / `invar.patch.v1` surface contracts (invar_agent/nl/contracts.py).

Wire standard: no unions, no optionals, no $ref, no const, closed objects, object depth <= 3.
Structural checks live here. Semantic checks (undefined symbols, quotes, units, balance of
equations) belong to the compiler passes so that they surface as repairable diagnostics.
"""
from __future__ import annotations

import copy
import keyword
import re
from typing import Any, Literal, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

IDENT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
ITEM_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
RESERVED_NAMES = frozenset(keyword.kwlist) | frozenset(
    """abs clamp cos cosh exp hill_eq if implies inf kl_term ln log log10 logistic_sigmoid max
    michaelis_menten min nan pow sin sinh sqrt step tan tanh where lap ddx ddy ddz d d2 pi e
    true false and or not state initial telemetry variants math dt""".split()
)


class _Wire(BaseModel):
    """Closed model with case-insensitive enum normalisation on every Literal field."""

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _normalise_enum_case(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = dict(data)
        for name, info in cls.model_fields.items():
            ann = info.annotation
            if get_origin(ann) is list and get_args(ann):
                ann, many = get_args(ann)[0], True
            else:
                many = False
            if get_origin(ann) is not Literal or name not in data:
                continue
            canon = {str(v).lower(): v for v in get_args(ann)}

            def fix(v: Any, canon=canon) -> Any:
                return canon.get(v.strip().lower(), v) if isinstance(v, str) else v

            value = data[name]
            data[name] = [fix(v) for v in value] if many and isinstance(value, list) else fix(value)
        return data


def _check_symbol_name(v: str) -> str:
    if not IDENT_RE.match(v):
        raise ValueError(f"invalid ASCII identifier (1-64 chars): {v!r}")
    if v in RESERVED_NAMES or "__" in v:  # "__" is compiler-owned (u__0, eq__x, y__lag1)
        raise ValueError(f"reserved identifier: {v!r}")
    return v


def _check_item_id(v: str) -> str:
    if not ITEM_ID_RE.match(v):
        raise ValueError(f"invalid item id: {v!r}")
    return v


Provenance = Literal["user_explicit", "literature_standard", "assumed_default", "derived"]


class IntentSymbol(_Wire):
    name: str = Field(..., description="ASCII identifier, e.g. V_m, ATP, Re, eps_D")
    role: Literal["state", "parameter", "constant", "independent", "auxiliary", "input_signal", "output_metric"]
    unit: str = Field(..., description="Human unit string as the user wrote it, e.g. 'mV', 'mol/(m^3*s)', 'degC', '1'")
    value_expr: str = Field(..., description="Initial value or numeric literal in `unit`; '' if not given")
    domain_low: str = Field(..., description="Lower bound in `unit`, or ''")
    domain_high: str = Field(..., description="Upper bound in `unit`, or ''")
    positivity: Literal["unspecified", "positive", "nonnegative"]
    discrete_values: list[str] = Field(..., description="Allowed discrete values, usually []")
    provenance: Provenance
    description: str

    _n = field_validator("name")(classmethod(lambda cls, v: _check_symbol_name(v)))


class IntentEquation(_Wire):
    id: str = Field(..., description="Stable id, e.g. eq_atp, eq_colebrook")
    form: Literal["ode", "algebraic_explicit", "implicit_residual", "fixed_point_map",
                  "discrete_recurrence", "monte_carlo_estimand"]
    lhs: str = Field(..., description="'d(A)/dt', 'y[n]', a symbol name, or '0' for an implicit residual")
    rhs: str = Field(..., description="Canonical ASCII infix expression")
    solve_for: str = Field(..., description="Unknown symbol of an implicit residual or fixed-point map, else ''")
    regime_condition: str = Field(..., description="Boolean guard of this piecewise branch, or ''")
    provenance: Provenance

    _i = field_validator("id")(classmethod(lambda cls, v: _check_item_id(v)))


class IntentAxis(_Wire):
    length_symbol: str
    coordinate_symbol: str
    grid_points: int
    bc_low_kind: Literal["dirichlet", "neumann", "periodic"]
    bc_low_value: str
    bc_high_kind: Literal["dirichlet", "neumann", "periodic"]
    bc_high_value: str


class IntentFamily(_Wire):
    id: str
    state_name: str = Field(..., description="Declared state symbol expanded over the grid")
    rhs_expr: str = Field(..., description="Time derivative using lap(u), ddx(u), ddy(u), ddz(u)")
    axes: list[IntentAxis] = Field(..., description="1 to 3 spatial axes")

    _i = field_validator("id")(classmethod(lambda cls, v: _check_item_id(v)))


class IntentPool(_Wire):
    id: str
    members: list[str]
    coefficients: list[str] = Field(..., description="One numeric coefficient per member")
    total_expr: str

    _i = field_validator("id")(classmethod(lambda cls, v: _check_item_id(v)))


class IntentFunctional(_Wire):
    id: str = Field(..., description="New output symbol name, e.g. A_min")
    op: Literal["max", "min", "final", "peak_abs", "period", "point", "integral", "first_time"]
    target: str = Field(..., description="Observable: expr, u[last], u@x0; MC: mean(f) variance(f) std(f) prob(f>c); first_time: predicate")
    window_low: str
    window_high: str

    _i = field_validator("id")(classmethod(lambda cls, v: _check_symbol_name(v)))


class IntentClaim(_Wire):
    id: str = Field(..., description="Stable id, e.g. claim_1, cfg_steps, id_temp")
    role: Literal["HYPOTHESIS_CLAIM", "OPERATING_DOMAIN", "SIMULATION_CONFIG", "DEFINITIONAL_IDENTITY",
                  "REQUESTED_QUANTITY", "BUILDER_SOFTWARE_REQUIREMENT"]
    predicate_expr: str = Field(..., description="Formal predicate or target; numbers exactly as the user wrote them")
    quantifier: Literal["forall_domain", "exists_domain", "boundary_threshold", "at_steady_state",
                        "at_final_time", "point_eval", "none"]
    time_scope: Literal["none", "always", "eventually", "at_end", "window"]
    unit: str = Field(..., description="Unit of the threshold literal as written, or ''")
    config_key: Literal["none", "min_steps", "max_step_size", "rel_tol", "abs_tol", "mc_samples", "seed",
                        "grid_points", "confidence_alpha", "max_iterations"]
    provenance: Literal["user_explicit", "derived_from_user"]
    source_quote: str = Field(..., description="Verbatim substring of the user prompt, including every threshold number")

    _i = field_validator("id")(classmethod(lambda cls, v: _check_item_id(v)))


class IntentAnalysis(_Wire):
    id: str
    kind: Literal["equilibrium", "jacobian", "eigenvalues", "stability", "sensitivity", "min_satisfying", "max_satisfying"]
    states: list[str]
    parameter: str
    output: str

    _i = field_validator("id")(classmethod(lambda cls, v: _check_item_id(v)))


class IntentAssumption(_Wire):
    id: str
    symbol_or_eq_ref: str
    assumption_text: str
    justification: str

    _i = field_validator("id")(classmethod(lambda cls, v: _check_item_id(v)))


class IntentColumnBinding(_Wire):
    file: str = Field(..., description="Uploaded file name, never a path")
    column: str
    symbol: str
    unit: str
    column_role: Literal["time", "input", "observation", "uncertainty"]


class IntentLeaf(_Wire):
    id: str = Field(..., description="slot_<snake_case>")
    slot_kind: Literal["bespoke_data_adapter", "domain_visualization", "workflow_glue", "narrative_documentation"]
    intent_summary: str
    input_symbols: list[str]
    output_names: list[str]
    postconditions: list[str]

    @field_validator("id")
    @classmethod
    def _slot_id(cls, v: str) -> str:
        if not re.fullmatch(r"slot_[a-z][a-z0-9_]*", v):
            raise ValueError("leaf id must match slot_[a-z][a-z0-9_]*")
        return v


class IntentLeafOutput(_Wire):
    leaf_id: str
    name: str
    scalar_type: Literal["f64", "i64", "bool", "str", "enum"]
    enum_values: list[str]
    range_low: str
    range_high: str


class BuilderIntentOverlay(_Wire):
    enabled: bool
    profiles: list[Literal["hybrid_compute_library", "interactive_workbench", "executable_paper_audit",
                           "calibration_inverse_design"]]
    target_languages: list[Literal["python", "cpp20", "rust"]]
    input_ports: list[str]
    output_ports: list[str]
    sweep_parameters: list[str]
    calibration_targets: list[str]
    dataset_bindings: list[IntentColumnBinding]
    leaf_extensions: list[IntentLeaf]
    leaf_outputs: list[IntentLeafOutput]


def disabled_overlay() -> dict[str, Any]:
    return {k: [] for k in BuilderIntentOverlay.model_fields if k != "enabled"} | {"enabled": False}


class IntentBlueprint(_Wire):
    schema_version: Literal["invar.intent.v1"]
    feasibility_verdict: Literal["OPTIMAL_DIRECT", "REFORMULATED_SURROGATE", "REFUSED_IMPOSSIBLE",
                                 "REFUSED_UNSUITABLE", "NEEDS_CLARIFICATION"]
    question_kind: Literal["POLAR", "EXISTENTIAL", "UNIVERSAL", "COMPUTE", "DESIGN", "MIXED"]
    scientific_domain: Literal["PHYSICS_THERMO", "BIOCHEM_SYSTEMS", "CLIMATE_EARTH", "ECOLOGY_EPIDEM",
                               "FLUID_CONTINUUM", "QUANTUM_STATMECH", "ENGINEERING_CTRL", "ECON_COMPLEX",
                               "MATHEMATICS"]
    problem_summary: str = Field(..., description="1-2 sentence neutral technical summary; for a refusal, say why")
    independent_var: str
    horizon_low: str
    horizon_high: str
    symbols: list[IntentSymbol]
    equations: list[IntentEquation]
    families: list[IntentFamily]
    conservation_pools: list[IntentPool]
    functionals: list[IntentFunctional]
    intent_items: list[IntentClaim]
    analyses: list[IntentAnalysis]
    assumptions_ledger: list[IntentAssumption]
    builder_overlay: BuilderIntentOverlay
    clarification_needed: list[str]

    @model_validator(mode="after")
    def _unique_ids(self) -> "IntentBlueprint":
        groups = {
            "symbols.name": [s.name for s in self.symbols],
            "equations.id": [e.id for e in self.equations],
            "families.id": [f.id for f in self.families],
            "conservation_pools.id": [p.id for p in self.conservation_pools],
            "functionals.id": [f.id for f in self.functionals],
            "intent_items.id": [c.id for c in self.intent_items],
            "analyses.id": [a.id for a in self.analyses],
            "assumptions_ledger.id": [a.id for a in self.assumptions_ledger],
            "leaf_extensions.id": [x.id for x in self.builder_overlay.leaf_extensions],
            "leaf_outputs": [f"{o.leaf_id}.{o.name}" for o in self.builder_overlay.leaf_outputs],
        }
        for label, ids in groups.items():
            if len(ids) != len(set(ids)):
                raise ValueError(f"duplicate identifier in {label}")
        clash = {f.id for f in self.functionals} & {s.name for s in self.symbols}
        if clash:
            raise ValueError(f"functional id collides with a declared symbol: {sorted(clash)}")
        return self


def blueprint_from_wire(payload: dict[str, Any], *, mode: Literal["research", "builder"]) -> IntentBlueprint:
    """`mode` is decided by the caller (UI/CLI), never by the model."""
    data = dict(payload)
    if mode == "research":
        data["builder_overlay"] = disabled_overlay()
    bp = IntentBlueprint.model_validate(data)
    if mode == "builder" and not bp.builder_overlay.enabled:
        raise ValueError("builder mode requires builder_overlay.enabled=true")
    return bp


ErrorCode = Literal[
    "E_SCHEMA", "E_PARSE_SYNTAX", "E_UNSUPPORTED_SYNTAX", "E_AMBIGUOUS_LOG_BASE", "E_RESERVED_IDENTIFIER",
    "E_ALIAS_COLLISION", "E_UNDEFINED_SYMBOL", "E_DANGLING_REFERENCE", "E_UNIT_UNKNOWN", "E_UNIT_INCOHERENT",
    "E_CLAIM_UNIT_MISMATCH", "E_DIMENSIONAL_MISMATCH", "E_AFFINE_UNIT_CALCULUS", "E_UNDERDETERMINED_SYSTEM",
    "E_OVERDETERMINED_SYSTEM", "E_ALGEBRAIC_LOOP", "E_CONSERVATION_MISMATCH", "E_REGIME_GAP",
    "E_REGIME_OVERLAP", "E_DROPPED_REGIME_BRANCH", "E_NUMERIC_LITERAL_LOST", "E_PREDICATE_DRIFT",
    "E_UNGROUNDED_CLAIM", "E_GAMED_CLAIM_DEMOTION", "E_TEMPORAL_SCOPE_UNBOUND", "E_UNSUPPORTED_ARCHETYPE",
    "E_UNSUPPORTED_FUNCTIONAL", "E_PROBE_OUT_OF_DOMAIN", "E_STATE_FAMILY_BUDGET", "E_DOMAIN_UNBOUND", "E_CONTRACT_VIOLATION",
]

Collection = Literal["symbols", "equations", "families", "conservation_pools", "functionals", "intent_items",
                     "analyses", "assumptions_ledger", "dataset_bindings", "leaf_extensions", "leaf_outputs",
                     "builder_overlay", "root"]


class DiagnosticItem(_Wire):
    error_code: ErrorCode
    offending_collection: Collection
    offending_id: str
    math_explanation: str
    valid_options: list[str]


class CompilerDiagnosticSlice(_Wire):
    diagnostic_fingerprint: str
    attempt_number: int
    diagnostics: list[DiagnosticItem]
    def_use_context_json: str = Field(..., description="Compact JSON of the 1-hop def-use closure")
    allowed_patch_targets: list[str] = Field(..., description="'collection:id' or 'collection:id.field'")


class PatchOp(_Wire):
    op: Literal["replace", "add", "remove"]
    collection: Collection
    target_id: str
    field: str = Field(..., description="Field to replace; '' when adding or removing a whole item")
    value_json: str = Field(..., description="JSON-encoded value or object; '' for remove")


class BlueprintPatch(_Wire):
    patch_version: Literal["invar.patch.v1"]
    operations: list[PatchOp]
    residual_clarification: list[str]


_STRIP = ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "minLength",
          "maxLength", "pattern", "format", "minItems", "maxItems", "uniqueItems", "title", "default")


def to_portable_wire_schema(model_cls: type[BaseModel], *, exclude: tuple[str, ...] = ()) -> dict[str, Any]:
    """Compile a Pydantic v2 model to the cross-provider subset.

    Keyword rewriting happens only at schema positions. Keys inside `properties` are field
    names and are never treated as keywords. `exclude` drops root properties.
    """
    raw = model_cls.model_json_schema()
    defs = raw.pop("$defs", {})

    def schema(node: dict[str, Any]) -> dict[str, Any]:
        if "$ref" in node:
            resolved = schema(copy.deepcopy(defs[node["$ref"].split("/")[-1]]))
            if "description" in node:
                resolved["description"] = node["description"]
            return resolved
        out: dict[str, Any] = {}
        hints: list[str] = []
        for key, value in node.items():
            if key in _STRIP:
                if key not in ("title", "default"):
                    hints.append(f"{key}={value}")
            elif key == "const":
                out["enum"] = [value]
            elif key == "properties":
                out["properties"] = {name: schema(sub) for name, sub in value.items()}
            elif key == "items":
                out["items"] = schema(value)
            elif key in ("anyOf", "oneOf", "allOf"):
                raise ValueError(f"non-portable schema keyword {key} in {model_cls.__name__}")
            else:
                out[key] = value
        if hints:
            out["description"] = f"{out.get('description', '')} [{', '.join(hints)}]".strip()
        if out.get("type") == "object":
            if "properties" not in out:
                raise ValueError(f"open object (dict field) is not portable: {model_cls.__name__}")
            out["additionalProperties"] = False
            out["required"] = list(out["properties"])
        return out

    result = schema(raw)
    for name in exclude:
        result["properties"].pop(name, None)
    result["required"] = list(result["properties"])
    return result
