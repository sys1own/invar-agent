"""Cumulative blueprint evolution, literature search, epistemic gate tests."""

import ast
import hashlib
import json
import math
from pathlib import Path

import pytest

from invar_agent.research.feasibility import _heuristic_verdict
from invar_agent.research.blueprint_parse import parse_blueprint
from invar_agent.research.search import LiteratureSearchClient, LiteratureResult
from invar_agent.research.smt import check_invariants_consistent, HAVE_Z3
from invar_agent.research.state_machine import ResearchStateMachine
from invar_agent.research.kernel_exec import v9_transpiler_violations
from invar_agent.schemas.research import (ResearchBlueprint, VerificationContract,
                                          InvariantConstraint, ModuleLayer,
                                          FeasibilityAssessment)

STAGE1 = '''
import math

def energy(x, v):
    return 0.5 * (x * x + v * v)

def simulation_step(buf, dt):
    x = buf.data[0]
    v = buf.data[1]
    buf.data[0] = x + dt * v
    buf.data[1] = v - dt * x
'''

STAGE2_COUPLED = '''
import math

def energy(x, v):
    return 0.5 * (x * x + v * v)

def damping_force(v, mu):
    return -mu * v

def layer_1_step(buf, dt):
    x = buf.data[0]
    v = buf.data[1]
    buf.data[0] = x + dt * v
    buf.data[1] = v - dt * x

def simulation_step(buf, dt):
    layer_1_step(buf, dt)
    v = buf.data[1]
    buf.data[1] = v + dt * damping_force(v, 0.05)
'''


def _contract(cid="c1", backend="cpp", invariants=None, **kw):
    return VerificationContract(
        contract_id=cid, target_backend=backend, timeout_seconds=30.0,
        invariants=invariants or [InvariantConstraint(variable_name="bounded",
                                                      assertion="telemetry['final_max'] < 1e6")],
        max_memory_mb=1024, initial_state=[1.0, 0.0], dt=0.01, steps=200, **kw)


def _blueprint(code=STAGE1, stages=1, contracts=None, **kw):
    base = dict(
        blueprint_id="bp_acc", title="Accretive oscillator research",
        falsifiable_hypothesis="H", search_queries=["nonlinear oscillator damping"],
        contracts=contracts if contracts is not None else [_contract()],
        code_template=code, max_feedback_rounds=2,
        target_research_stages=stages,
        stage_objectives=["foundation energy conservation", "add nonlinear damping"][:stages],
    )
    base.update(kw)
    return ResearchBlueprint(**base)






# -- literature search --------------------------------------------------------

ARXIV_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry><id>http://arxiv.org/abs/2401.00001v1</id>
    <title>KdV solitons and amplitude-velocity scaling</title>
    <summary>The Korteweg-de Vries equation admits soliton solutions with c = 2A.</summary>
    <published>2024-01-02T00:00:00Z</published>
    <category term="nlin.SI"/></entry>
</feed>"""

OPENALEX_JSON = json.dumps({"results": [{
    "title": "Soliton perturbation theory",
    "doi": "https://doi.org/10.1/x", "publication_year": 2023, "type": "article",
    "abstract_inverted_index": {"Soliton": [0], "theory": [1]}}]})

WIKI_SEARCH = json.dumps(["q", ["Korteweg–de Vries equation"], [], ["https://en.wikipedia.org/wiki/KdV"]])
WIKI_SUMMARY = json.dumps({"title": "Korteweg–de Vries equation",
                           "extract": "The KdV equation is a mathematical model of shallow water waves.",
                           "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/KdV"}}})


def _fake_fetch(url, timeout=8.0):
    if "export.arxiv.org" in url:
        return ARXIV_FEED
    if "api.openalex.org" in url:
        return OPENALEX_JSON
    if "opensearch" in url:
        return WIKI_SEARCH
    if "page/summary" in url:
        return WIKI_SUMMARY
    raise ConnectionError(url)


def test_search_client_live_with_fake_fetch(monkeypatch, tmp_path):
    import invar_agent.research.search as search_mod

    monkeypatch.setattr(search_mod.time, "sleep", lambda _s: None)
    client = LiteratureSearchClient(tmp_path / "cache", fetch=_fake_fetch)
    results = client.search("KdV soliton", max_results=2)
    sources = {r.source for r in results}
    assert {"arxiv", "openalex", "wikipedia"} <= sources
    arxiv = next(r for r in results if r.source == "arxiv")
    assert arxiv.year == 2024 and "c = 2A" in arxiv.summary
    # Deterministic cache: second call is served identically.
    again = client.search("KdV soliton", max_results=2)
    assert [r.title for r in again] == [r.title for r in results]


def test_search_client_offline_hermetic(monkeypatch, tmp_path):
    import invar_agent.research.search as search_mod

    monkeypatch.setattr(search_mod.time, "sleep", lambda _s: None)
    client = LiteratureSearchClient(tmp_path / "cache", offline=True, fetch=_fake_fetch)
    assert client.search("anything") == []
    # Populate cache offline-bytes, then offline reads them back.
    client2 = LiteratureSearchClient(tmp_path / "cache", fetch=_fake_fetch)
    client2.search("q1", max_results=1)
    offline = LiteratureSearchClient(tmp_path / "cache", offline=True)
    assert len(offline.search("q1", max_results=1)) >= 1


def test_search_client_network_failure_falls_back(monkeypatch, tmp_path):
    import invar_agent.research.search as search_mod

    sleeps: list[float] = []
    attempts: list[str] = []
    monkeypatch.setattr(search_mod.time, "sleep", sleeps.append)

    def boom(url, timeout=8.0):
        attempts.append(url)
        raise TimeoutError(url)

    client = LiteratureSearchClient(tmp_path / "cache", fetch=boom)
    assert client.search("offline query", max_results=2) == []
    assert len(attempts) >= 3
    assert 1.5 in sleeps and 4.0 in sleeps


# -- epistemic gate ------------------------------------------------------------

def test_feasibility_impossible():
    q = ("Synthesize and verify a conservative closed-loop mechanical simulation "
         "that generates net positive energy (>105% per cycle) while strictly "
         "satisfying Hamiltonian energy conservation invariants.")
    a = _heuristic_verdict(q)
    assert a.verdict == "REFUSED_IMPOSSIBLE"
    assert "conservation" in a.violated_boundary or "axiomatic" in a.violated_boundary


def test_feasibility_unsuitable():
    q = ("Use computational simulation to prove that 19th-century Romantic poetry "
         "had a statistically significant causal effect on modern corporate "
         "antitrust legislation.")
    assert _heuristic_verdict(q).verdict == "REFUSED_UNSUITABLE"


def test_feasibility_optimal_and_surrogate():
    assert _heuristic_verdict("Verify energy conservation in an undamped Duffing "
                              "oscillator with RK4 stepping").verdict == "OPTIMAL_DIRECT"
    s = _heuristic_verdict("Simulate 3D direct numerical simulation of turbulence "
                           "in a channel flow")
    assert s.verdict == "REFORMULATED_SURROGATE"


# -- SMT consistency -------------------------------------------------------------

def test_smt_contradictory_invariants_unsat():
    if not HAVE_Z3:
        pytest.skip("z3 unavailable")
    rep = check_invariants_consistent([
        "telemetry['energy'] > 10.0",
        "telemetry['energy'] < 1.0",
    ])
    assert rep.satisfiable is False and rep.unsat_core


def test_smt_consistent_invariants_sat():
    if not HAVE_Z3:
        pytest.skip("z3 unavailable")
    rep = check_invariants_consistent([
        "telemetry['final_max'] > 0.0", "telemetry['final_max'] < 1e6"])
    assert rep.satisfiable is True and rep.checked == 2


# -- transpiler guard / heal -----------------------------------------------------

def test_v9_guard_flags_forbidden_constructs():
    assert any("class" in v for v in v9_transpiler_violations("class A:\n    pass\n"))
    assert any("try" in v for v in v9_transpiler_violations(
        "def simulation_step(buf, dt):\n    try:\n        pass\n    except Exception:\n        pass\n"))
    assert v9_transpiler_violations(STAGE1) == []






# -- state machine: accretive multi-stage ----------------------------------------

def _two_stage_synthesizer():
    async def synth(**kw):
        pinned = kw["pinned_code"]
        assert "layer_1_step" in pinned
        return {"code": STAGE2_COUPLED,
                "contracts": [json.loads(json.dumps(c.model_dump()))
                              for c in [
                                  VerificationContract(
                                      contract_id="stage2_bounded", target_backend="cpp",
                                      invariants=[InvariantConstraint(
                                          variable_name="bounded",
                                          assertion="telemetry['final_max'] < 1e6")],
                                      initial_state=[1.0, 0.0], dt=0.01, steps=200)]],
                "rationale": "coupled damping onto verified oscillator"}
    return synth








@pytest.mark.asyncio
async def test_refused_impossible_short_circuits(tmp_path):
    bp = _blueprint(title="Perpetual motion net energy device",
                    falsifiable_hypothesis="generates net positive energy gain")
    machine = ResearchStateMachine(tmp_path)
    state = await machine.run(bp)
    assert state.status == "REFUSED"
    assert state.refusal["verdict"] == "REFUSED_IMPOSSIBLE"
    assert state.results == []


# -- planner --------------------------------------------------------------------





def test_parse_blueprint_accepts_new_fields():
    bp = parse_blueprint({**_blueprint(stages=3).model_dump(),
                          "target_research_stages": 3})
    assert bp.target_research_stages == 3 and bp.stage_objectives
