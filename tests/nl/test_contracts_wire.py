"""Wire schema contract tests (Section 4.1–4.2, 9.2)."""
from __future__ import annotations

import copy
import json

import pytest
from pydantic import ValidationError

from invar_agent.nl.contracts import (
    BlueprintPatch,
    IntentBlueprint,
    IntentSymbol,
    blueprint_from_wire,
    to_portable_wire_schema,
)
from tests.fixtures.nl.golden_blueprints import ALL, REPAIR_PATCH


def _schema_metrics(schema: dict) -> dict[str, int]:
    props = 0
    max_depth = 0
    unions = 0
    refs = 0
    consts = 0
    open_objs = 0
    enum_vals = 0
    max_enum = 0

    def walk(node: dict, obj_depth: int) -> None:
        nonlocal props, max_depth, unions, refs, consts, open_objs, enum_vals, max_enum
        if "$ref" in node or "$defs" in node:
            refs += 1
        if "const" in node:
            consts += 1
        for k in ("anyOf", "oneOf", "allOf"):
            if k in node:
                unions += 1
        if "enum" in node:
            n = len(node["enum"])
            enum_vals += n
            max_enum = max(max_enum, n)
        if node.get("type") == "object":
            max_depth = max(max_depth, obj_depth)
            p = node.get("properties")
            if not p or node.get("additionalProperties") is not False:
                open_objs += 1
            else:
                props += len(p)
                for sub in p.values():
                    walk(sub, obj_depth + 1)
        elif node.get("type") == "array" and "items" in node:
            walk(node["items"], obj_depth)

    walk(schema, 0)
    return dict(
        properties=props,
        depth=max_depth,
        unions=unions,
        refs=refs,
        consts=consts,
        open_objects=open_objs,
        enum_values=enum_vals,
        max_enum=max_enum,
    )


def test_wire_schema_metrics_match_section_4_2() -> None:
    builder_s = to_portable_wire_schema(IntentBlueprint)
    research_s = to_portable_wire_schema(IntentBlueprint, exclude=("builder_overlay",))
    patch_s = to_portable_wire_schema(BlueprintPatch)

    bm = _schema_metrics(builder_s)
    rm = _schema_metrics(research_s)
    pm = _schema_metrics(patch_s)

    assert bm["properties"] <= 100
    assert bm["depth"] <= 3
    assert bm["unions"] == bm["refs"] == bm["consts"] == bm["open_objects"] == 0
    assert bm["enum_values"] <= 150

    assert rm["properties"] <= 72
    assert rm["depth"] <= 3
    assert rm["unions"] == rm["refs"] == rm["consts"] == rm["open_objects"] == 0

    assert pm["properties"] <= 10
    assert pm["depth"] <= 2
    assert pm["unions"] == pm["refs"] == pm["consts"] == pm["open_objects"] == 0

    # Compact serialization is deterministic
    assert json.dumps(research_s, sort_keys=True, separators=(",", ":")) == json.dumps(
        to_portable_wire_schema(IntentBlueprint, exclude=("builder_overlay",)),
        sort_keys=True,
        separators=(",", ":"),
    )


def test_keyword_named_fields_survive_wire_transformer() -> None:
    from pydantic import BaseModel, ConfigDict

    class KeywordHolder(BaseModel):
        model_config = ConfigDict(extra="forbid")
        title: str
        format: str
        pattern: str
        default: str

    s = to_portable_wire_schema(KeywordHolder)
    assert set(s["properties"].keys()) == {"title", "format", "pattern", "default"}
    assert set(s["required"]) == {"title", "format", "pattern", "default"}


def test_appendix_a_payloads_validate_and_case_normalise() -> None:
    for name, (mode, _prompt, payload) in ALL.items():
        bp = blueprint_from_wire(payload, mode=mode)
        assert bp.schema_version == "invar.intent.v1", name
        if mode == "research":
            assert bp.builder_overlay.enabled is False
        else:
            assert bp.builder_overlay.enabled is True

    patch = BlueprintPatch.model_validate(REPAIR_PATCH)
    assert patch.patch_version == "invar.patch.v1"

    # Case-insensitive enum normalization
    p_upper = copy.deepcopy(ALL["trace1"][2])
    p_upper["question_kind"] = "polar"
    bp_u = blueprint_from_wire(p_upper, mode="research")
    assert bp_u.question_kind == "POLAR"


def test_reserved_long_and_duplicate_names_rejected() -> None:
    with pytest.raises(ValidationError):
        IntentSymbol(
            name="sin", role="state", unit="1", value_expr="0", domain_low="", domain_high="",
            positivity="unspecified", discrete_values=[], provenance="user_explicit", description="bad",
        )
    with pytest.raises(ValidationError):
        IntentSymbol(
            name="a__b", role="state", unit="1", value_expr="0", domain_low="", domain_high="",
            positivity="unspecified", discrete_values=[], provenance="user_explicit", description="dunder",
        )
    with pytest.raises(ValidationError):
        IntentSymbol(
            name="x" * 65, role="state", unit="1", value_expr="0", domain_low="", domain_high="",
            positivity="unspecified", discrete_values=[], provenance="user_explicit", description="too long",
        )
    dup = copy.deepcopy(ALL["trace1"][2])
    dup["symbols"].append(dict(dup["symbols"][0]))
    with pytest.raises(ValidationError, match="duplicate"):
        blueprint_from_wire(dup, mode="research")
