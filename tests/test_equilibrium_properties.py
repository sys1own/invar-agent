"""Certified equilibria of sealed models: known ground truth and independent checks (offline)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from invar_agent.nl import compile_blueprint
from invar_agent.research.equilibrium import analyze_equilibria
from invar_agent.research.epistemic import incomplete_certificate
from invar_agent.research.report import render_meaningfulness_certificate
from tests.fixtures.nl.golden_blueprints import claim, doc, eq, sym
from tests.nl.test_query_execution import _run

_PROMPT = ("Two species obey du/dt = a - (b+1)*u + u^2*v and dv/dt = b*u - u^2*v with a = 2.0 and b = 3.5. "
           "Report the steady state values of u and v.")
_ANALYSES = [{"id": "an_eq", "kind": "equilibrium", "states": ["u", "v"], "parameter": "", "output": ""},
             {"id": "an_s", "kind": "sensitivity", "states": ["u", "v"], "parameter": "b", "output": ""}]
_ITEMS = [claim("q1", "REQUESTED_QUANTITY", "u", "the steady state values of u and v")]


def _rate_model():
    document = doc(
        "COMPUTE", "BIOCHEM_SYSTEMS", "Two species.",
        [sym("t", "independent", "1", "0"), sym("u", "state", "1", "1", "0", "10"), sym("v", "state", "1", "1", "0", "10"),
         sym("a", "constant", "1", "2.0"), sym("b", "constant", "1", "3.5")],
        [eq("eq_u", "ode", "d(u)/dt", "a - (b+1)*u + u^2*v"), eq("eq_v", "ode", "d(v)/dt", "b*u - u^2*v")],
        items=_ITEMS, indep="t", lo="0", hi="5",
    )
    document["analyses"] = _ANALYSES
    return document


def _residual_model():
    document = doc(
        "COMPUTE", "BIOCHEM_SYSTEMS", "Two species.",
        [sym("u", "output_metric", "1", "", "0", "10", prov="derived"),
         sym("v", "output_metric", "1", "", "0", "10", prov="derived"),
         sym("a", "constant", "1", "2.0"), sym("b", "constant", "1", "3.5")],
        [eq("eq_u", "implicit_residual", "0", "a - (b+1)*u + u^2*v", solve="u"),
         eq("eq_v", "implicit_residual", "0", "b*u - u^2*v", solve="v")],
        items=_ITEMS, indep="", lo="", hi="",
    )
    document["analyses"] = _ANALYSES
    return document


@pytest.mark.parametrize("build", [_rate_model, _residual_model], ids=["rates", "residuals"])
def test_known_equilibrium_is_enclosed_with_eigenvalues_and_sensitivities(build) -> None:
    compiled = compile_blueprint(build(), mode="research", user_prompt=_PROMPT)
    assert compiled.ok, compiled.diagnostics
    result = analyze_equilibria(compiled.sealed_sciir.ir, compiled.analyses)
    (record,) = result["equilibria"]
    for name, truth in (("u", 2.0), ("v", 1.75)):
        assert record["values"][name]["lo"] <= truth <= record["values"][name]["hi"]
        assert record["values"][name]["hi"] - record["values"][name]["lo"] < 1e-5
    imaginary = sorted(e["im"] for e in record["eigenvalues"])
    assert imaginary == pytest.approx([-math.sqrt(4 - 0.5625), math.sqrt(4 - 0.5625)], abs=1e-9)
    assert [e["re"] for e in record["eigenvalues"]] == pytest.approx([-0.75, -0.75], abs=1e-9)
    assert record["stability_certified"]
    assert record["sensitivities"]["b"]["u"] == pytest.approx(0.0, abs=1e-9)
    assert record["sensitivities"]["b"]["v"] == pytest.approx(0.5, abs=1e-9)


@pytest.mark.parametrize("seed", range(6))
def test_planted_root_of_a_random_coupled_system_is_enclosed(seed: int) -> None:
    rng = np.random.default_rng(seed)
    root = np.round(rng.uniform(1.0, 4.0, 2), 3)
    c = np.round(rng.uniform(0.01, 0.05, 2), 3)
    constants = [root[0] ** 3 + c[0] * root[1], root[1] ** 2 + c[1] * root[0]]
    document = doc(
        "COMPUTE", "MATHEMATICS", "Coupled residuals.",
        [sym("p", "output_metric", "1", "", "0", "6", prov="derived"),
         sym("q", "output_metric", "1", "", "0", "6", prov="derived")],
        [eq("eq_p", "implicit_residual", "0", f"p^3 + {c[0]}*q - {float(constants[0])!r}", solve="p"),
         eq("eq_q", "implicit_residual", "0", f"q^2 + {c[1]}*p - {float(constants[1])!r}", solve="q")],
        items=[claim("q1", "REQUESTED_QUANTITY", "p", "the root p")], indep="", lo="", hi="",
    )
    compiled = compile_blueprint(document, mode="research", user_prompt="Report the root p of the coupled equations.")
    assert compiled.ok, compiled.diagnostics
    result = analyze_equilibria(compiled.sealed_sciir.ir, ())
    assert any(
        all(record["values"][n]["lo"] - 1e-9 <= t <= record["values"][n]["hi"] + 1e-9 for n, t in zip("pq", root))
        for record in result["equilibria"]
    ), result


@pytest.mark.parametrize("build", [_rate_model, _residual_model], ids=["rates", "residuals"])
def test_claimless_run_reports_certified_values_not_residuals(build, tmp_path: Path) -> None:
    state = _run(_PROMPT, build(), tmp_path)
    assert state.status == "COMPUTED_NO_CLAIM", (state.reason_code, state.last_error)
    quantities = {q.name: q for q in state.meaningfulness_certificate.quantities}
    for name, truth in (("u", 2.0), ("v", 1.75)):
        found = quantities[f"{name}[equilibrium 1]"]
        assert found.method == "FIXED_POINT_KRAWCZYK" and found.lo <= truth <= found.hi


def _existence_claim(threshold: int):
    quote = f"m * n > {threshold}"
    return doc(
        "EXISTENTIAL", "ENGINEERING_CTRL", "Two settings.",
        [sym("m", "parameter", "1", "2", "1", "4"), sym("n", "parameter", "1", "2", "1", "5")], [],
        items=[claim("c1", "HYPOTHESIS_CLAIM", quote, quote, "exists_domain", "none", "1")],
        indep="", lo="", hi="",
    )


def test_impossible_existence_claim_over_a_swept_box_is_refuted_exactly(tmp_path: Path) -> None:
    state = _run("Is there any setting with m * n > 30 for m from 1 to 4 and n from 1 to 5?", _existence_claim(30), tmp_path)
    assert state.status == "VERIFIED_FALSIFICATION", (state.reason_code, state.last_error)


def test_attainable_existence_claim_is_never_refuted(tmp_path: Path) -> None:
    state = _run("Is there any setting with m * n > 12 for m from 1 to 4 and n from 1 to 5?", _existence_claim(12), tmp_path)
    assert state.status != "VERIFIED_FALSIFICATION", state.reason_code


def test_builder_import_carries_every_residual_of_a_fixed_point_model() -> None:
    from invar_agent.builder.ingestion.equation_lowerer import FormalGateError
    from invar_agent.builder.ingestion.schemas import CanonicalResearchIR

    compiled = compile_blueprint(_residual_model(), mode="research", user_prompt=_PROMPT)
    assert compiled.ok, compiled.diagnostics
    try:
        imported = CanonicalResearchIR.from_sci_ir(compiled.sealed_sciir)
    except FormalGateError:
        return  # a typed refusal is acceptable; silently dropping a residual is not
    assert {e.lhs_symbol for e in imported.equations} >= {"u", "v"}


def test_claim_certificates_report_equilibria_without_judging_them() -> None:
    certificate = incomplete_certificate("run_x", "a hypothesis", "NOT_RUN")
    found = {"equilibria": [{"values": {"u": {"value": 1.25, "lo": 1.2499, "hi": 1.2501}}, "eigenvalues": [{"re": -2.0, "im": 0.0}],
                             "stability_certified": True, "sensitivities": {"k": {"u": 0.5}}}],
             "search": "further equilibria are not excluded", "assumptions": [], "uncertified_candidates": 1}
    text = render_meaningfulness_certificate(certificate, None, found)
    for expected in ("## Equilibrium Analysis", "does not decide", "| `u` | 1.25 | [1.2499, 1.2501] |", "du/dk = 0.5",
                     "further equilibria are not excluded", "1 further numerical candidate"):
        assert expected in text
    failed = render_meaningfulness_certificate(certificate, None, {"error": "EQUILIBRIUM_NOT_SMOOTH", "equilibria": []})
    assert "Not established: `EQUILIBRIUM_NOT_SMOOTH`" in failed
    assert "Equilibrium Analysis" not in render_meaningfulness_certificate(certificate)
