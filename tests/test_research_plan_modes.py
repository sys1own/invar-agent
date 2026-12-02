"""Plan/Direct modes, fallback eradication, schema-drift coercion, observables."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from invar_agent.research.blueprint_parse import parse_blueprint
from invar_agent.research.report import build_research_report, extract_observables
from invar_agent.schemas.research import ResearchBlueprint
from invar_agent.server import create_app


# -- JSON extraction / think blocks -------------------------------------------





# -- schema-drift coercion ------------------------------------------------------



# -- combined feasibility + blueprint (single call) ----------------------------

_COMBINED_JSON = (
    "<think>deep reasoning</think>"
    '{"feasibility": {"verdict": "REFORMULATED_SURROGATE",'
    ' "rationale": "0D energy balance surrogate",'
    ' "violated_boundary": "",'
    ' "reformulation": "0D radiative equilibrium: sigma T^4 = absorbed flux"},'
    ' "blueprint": {"blueprint_id": "bp-combined", "title": "Thermal",'
    ' "falsifiable_hypothesis": "T rises monotonically",'
    ' "search_queries": ["q1"],'
    ' "contracts": [{"contract_id": "c1", "target_backend": "cpp",'
    '   "initial_state": [300.0], "dt": 0.01, "steps": 10,'
    '   "invariants": [{"variable_name": "T", "assertion": "T > 0", "tolerance": 1e-6}]}],'
    ' "code_template": "def simulation_step(buf, ctx):\\n    return None\\n",'
    ' "variable_map": {"temperature_K": 0}}}'
)












# -- expert prompt (Plan Mode) ---------------------------------------------------

_EXPERT_JSON = (
    '{"feasibility": {"verdict": "REFORMULATED_SURROGATE",'
    ' "rationale": "surrogate needed", "violated_boundary": "",'
    ' "reformulation": "0D ISM drag balance"},'
    ' "expert_prompt": "# Expert Deep Research Prompt\\n\\n'
    '## 1. Objective & Quantitative Targets\\nCompute B in Tesla."}'
)






# -- observables + quantitative report -------------------------------------------

def _fake_result(contract_id, stage, telemetry, status="VERIFIED"):
    from invar_agent.schemas.research import SimulationResult
    return SimulationResult(
        blueprint_id="bp-report", contract_id=contract_id, status=status,
        execution_time_ms=12.5, telemetry=telemetry, bundle_hash="ab" * 32,
        stage=stage)


def test_extract_observables_from_variable_map():
    results = [
        _fake_result("c1", 1, {"obs_drag_force_newtons": 1.5e-3, "final_l2": 0.1}),
        _fake_result("c2", 2, {"obs_drag_force_newtons": 2.5e-3, "obs_shield_mass_tons": 850.0}),
    ]
    obs = extract_observables({"drag_force_newtons": 3, "shield_mass_tons": 4,
                               "missing_metric": 9}, results)
    assert obs["drag_force_newtons"]["value"] == 2.5e-3  # later stage wins
    assert obs["drag_force_newtons"]["stage"] == 2
    assert obs["shield_mass_tons"]["value"] == 850.0
    assert "missing_metric" not in obs


def test_build_research_report_contains_quantities():
    from invar_agent.research.state_machine import ResearchRunState
    from invar_agent.schemas.research import (
        FeasibilityAssessment, StageTelemetry,
    )
    bp = ResearchBlueprint(
        blueprint_id="bp-report", title="0.25c shield", falsifiable_hypothesis="H",
        search_queries=["q"],
        contracts=[{
            "contract_id": "c1", "target_backend": "cpp", "initial_state": [1.0],
            "dt": 0.01, "steps": 10,
            "invariants": [{"variable_name": "x", "assertion": "x > 0", "tolerance": 1e-6}],
        }],
        code_template="def simulation_step(buf, ctx):\n    return None\n",
        variable_map={"magnetic_field_B_tesla": 0},
        feasibility=FeasibilityAssessment(
            verdict="REFORMULATED_SURROGATE", rationale="0D surrogate",
            violated_boundary="", reformulation="gamma = 1/sqrt(1-beta^2)",
            assessed_by="llm"),
    )
    state = ResearchRunState(blueprint=bp)
    state.status = "VERIFIED"
    state.epistemic_verdict = "VERIFIED_DISCOVERY"
    state.results = [_fake_result("c1", 1, {
        "obs_magnetic_field_B_tesla": 0.042, "final_l2": 0.01})]
    bp.evolution_history = [StageTelemetry(
        stage=1, status="VERIFIED", bundle_hash="ab" * 32, note="ok")]
    report = build_research_report(state)
    assert "Verified Quantitative Research Report" in report
    assert "`magnetic_field_B_tesla`" in report
    assert "0.042" in report
    assert "REFORMULATED_SURROGATE" in report
    assert "0.25c shield" in report


# -- API endpoints ---------------------------------------------------------------

@pytest.fixture(autouse=True)
def _hermetic_llm_env(monkeypatch):
    from invar_agent.config import GENERIC_KEY_ENV, PROVIDER_KEY_ENVS
    for name in set(PROVIDER_KEY_ENVS.values()) | {GENERIC_KEY_ENV}:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("INVAR_RESEARCH_SEARCH_LIVE", "0")


@pytest.fixture()
def client(tmp_path):
    import invar_agent.server as server
    server._STATE = None
    return TestClient(create_app(workspace_root=str(tmp_path)))






def test_run_endpoint_refuses_impossible(client):
    resp = client.post("/api/v1/research/run",
                       json={"question": "perpetual motion COP = 1.25"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "refused" and data["started"] is False


def test_plan_endpoint_never_returns_kdv_stub_when_llm_fails(client, monkeypatch):
    """With a key configured, a failing planner must surface 502, not the stub."""
    import invar_agent.server as server

    state = server._STATE
    assert state is not None
    state.api_key = "sk-fake"

    def _boom_factory(state_arg):  # noqa: ANN001
        async def _call(*_a, **_kw):
            raise RuntimeError("upstream exploded")
        return _call

    monkeypatch.setattr(server, "_nl_llm_callable", _boom_factory)
    resp = client.post("/api/v1/research/plan", json={"question": "quantify drag"})
    assert resp.status_code == 502
    assert "kdv_soliton_scaling" not in resp.text




# -- robust JSON extraction (Task: plan-prompt 502 fix) ---------------------------











# -- expert prompt Markdown fallback (never 502 on parse drift) -------------------









# -- epistemic heuristic hardening ------------------------------------------------

def test_heuristic_no_false_refusal_on_scientific_phrasing():
    from invar_agent.research.feasibility import _heuristic_verdict
    ok_prompts = [
        "ingest literature for Martian shock chemistry",
        "Analyze scaling constants and re-entry decelerations for the probe",
        "simulate Couette flow with eta = 1.2e-3 Pa.s",
        "historical atmospheric density data for Mars entry",
        "LU solver efficiency = 1.5 speedup over baseline",
        "quantify drag force; literature scaling constants from ISM papers",
    ]
    for prompt in ok_prompts:
        verdict = _heuristic_verdict(prompt).verdict
        assert not verdict.startswith("REFUSED"), f"{prompt!r} -> {verdict}"


def test_heuristic_still_refuses_true_impossibles():
    from invar_agent.research.feasibility import _heuristic_verdict
    assert _heuristic_verdict(
        "closed-loop mechanical flywheel with COP = 1.25").verdict == "REFUSED_IMPOSSIBLE"
    assert _heuristic_verdict(
        "Design a perpetual motion heat pump with COP = 1.25").verdict == "REFUSED_IMPOSSIBLE"
    assert _heuristic_verdict(
        "19th-century Romantic literature caused modern trade unions"
    ).verdict == "REFUSED_UNSUITABLE"
    assert _heuristic_verdict(
        "literary criticism of Victorian novels").verdict == "REFUSED_UNSUITABLE"


# -- prior feasibility approval (Plan Mode -> execution) ---------------------------





def test_run_endpoint_prior_feasibility_reaches_llm(client, monkeypatch):
    """With an approved prior verdict, a heuristic-refused prompt must reach
    the LLM (proven by the 502 when the planner fails) instead of an instant
    heuristic refusal."""
    import invar_agent.server as server
    state = server._STATE
    assert state is not None
    state.api_key = "sk-fake"

    def _boom_factory(state_arg):  # noqa: ANN001
        async def _call(*_a, **_kw):
            raise RuntimeError("upstream exploded")
        return _call

    monkeypatch.setattr(server, "_nl_llm_callable", _boom_factory)
    resp = client.post("/api/v1/research/run", json={
        "question": "perpetual motion COP = 1.25 approved expert prompt",
        "prior_feasibility": {"verdict": "OPTIMAL_DIRECT", "rationale": "approved"},
    })
    assert resp.status_code == 502  # LLM was attempted -> heuristic was bypassed


def test_run_endpoint_without_prior_still_refuses(client):
    resp = client.post("/api/v1/research/run",
                       json={"question": "perpetual motion COP = 1.25"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "refused" and data["started"] is False
