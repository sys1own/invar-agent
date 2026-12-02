"""Replay the saved normalized live plan; raw provider text was not retained."""
import copy
import json
from pathlib import Path

import pytest

from invar_agent.research.epistemic import compile_blueprint_ihcg
from invar_agent.research.formal_evidence import attach_formal_evidence
from invar_agent.research.blueprint_parse import parse_blueprint
from invar_agent.schemas.research import ResearchBlueprint


@pytest.fixture
def saved_plan():
    return json.loads((Path(__file__).parent/"fixtures"/"live_carnot_normalized_plan.json").read_text(encoding="utf-8"))


def repaired_plan(saved):
    """An explicit schema-repair reply, not a purported historical LLM response."""
    prompt = saved["blueprint"]["research_prompt"]
    names = ["Tc","Th","Qin","W","Qout","eta"]
    energy = [1,2,-2,0,0,0,0]
    temperature = [0,0,0,0,1,0,0]
    dimensions = [temperature,temperature,energy,energy,energy,[0]*7]
    equations = dict(W="Qin*(1-Tc/Th)",Qout="Qin-W",eta="W/Qin",
        first_law="Qin == W+Qout",second_law="Qout/Tc >= Qin/Th")
    claim = "eta >= 0.65"
    start = prompt.index(claim)
    return dict(blueprint_id="carnot_repaired",title="Carnot ceiling benchmark",
        falsifiable_hypothesis=claim,research_prompt=prompt,search_queries=[],
        variable_map=dict(zip(names,range(6))),
        slot_roles={name:"read_only_parameter" if i < 3 else "diagnostic" for i,name in enumerate(names)},
        code_template="def simulation_step(buf,dt):\n    buf.data[3] = buf.data[2]*(1-buf.data[0]/buf.data[1])\n    buf.data[4] = buf.data[2]-buf.data[3]\n    buf.data[5] = buf.data[3]/buf.data[2]\n",
        contracts=[dict(contract_id="c1",target_backend="cpp",initial_state=[300,600,100,0,0,0],dt=.125,steps=1,
            invariants=[dict(variable_name="eta",assertion="state[5] >= 0.65")])],
        ihcg_evidence=dict(archetype="ODE_PDE",domain=dict(zip(names,[[300,300],[600,600],[1,200],[0,200],[0,200],[0,1]])),
            evidence=dict(slots=[dict(symbol=name,slot_idx=i,role="CONTROL_PARAM" if i < 3 else "DERIVED_OBSERVABLE",si_dim=dimensions[i]) for i,name in enumerate(names)],
                equations={name:dict(expression=value,si_dim=dimensions[names.index(name)] if name in names else [0]*7) for name,value in equations.items()},
                obligations=[dict(id="h",expression=claim,obligation_class="HYPOTHESIS_TARGET",prompt_quote=claim,prompt_span=[start,start+len(claim)],
                    provenance=dict(origin="USER_PROMPT",span=[start,start+len(claim)],quote=claim,thresholds=["0.65"]))],
                environmental_assumptions=[],quantifier_mode="EXISTS",mechanism_parameters=[])))






def test_normalizer_preserves_emitted_evidence(saved_plan):
    payload = repaired_plan(saved_plan)
    bp = parse_blueprint(payload)
    assert {key:value for key,value in bp.ihcg_evidence.items() if key != 'execution'} == payload["ihcg_evidence"]
    assert compile_blueprint_ihcg(bp) is not None


@pytest.mark.parametrize("quote",["eta≥0.65","eta  >=  0.65"])
def test_quote_reanchoring_preserves_original_bytes_and_formula(saved_plan,quote):
    payload = repaired_plan(saved_plan)
    obligation = payload["ihcg_evidence"]["evidence"]["obligations"][0]
    start = obligation["prompt_span"][0]
    obligation.update(prompt_quote=quote,prompt_span=[start,start+len(quote)])
    bp = parse_blueprint(payload)
    anchored = bp.ihcg_evidence["evidence"]["obligations"][0]
    left,right = anchored["prompt_span"]
    assert bp.research_prompt[left:right] == anchored["prompt_quote"] == "eta >= 0.65"
    assert anchored["expression"] == "eta >= 0.65"
    assert compile_blueprint_ihcg(bp) is not None
    assert obligation["prompt_quote"] == quote


@pytest.mark.parametrize("quote",["eta >= 0.64","eta > 0.65","eta can reach at least 0.65"])
def test_quote_reanchoring_is_nonblocking_provenance_for_paraphrased_quotes(saved_plan,quote):
    payload = repaired_plan(saved_plan)
    payload["ihcg_evidence"]["evidence"]["obligations"][0]["provenance"]["quote"] = quote
    bp = parse_blueprint(payload)
    anchored = bp.ihcg_evidence["evidence"]["obligations"][0]
    assert anchored.get("prompt_span") is None
    assert anchored["obligation_class"] == "AUXILIARY"
    assert anchored["expression"] == "eta >= 0.65"
    assert compile_blueprint_ihcg(bp) is not None


def test_quote_reanchoring_drops_ambiguous_offsets_nonblockingly(saved_plan):
    payload = repaired_plan(saved_plan)
    payload["ihcg_evidence"]["evidence"]["obligations"][0]["provenance"].update(quote="eta≥0.65",span=[0,1])
    bp = parse_blueprint(payload)
    anchored = bp.ihcg_evidence["evidence"]["obligations"][0]
    assert anchored.get("prompt_span") is None
    assert anchored["obligation_class"] == "AUXILIARY"
    assert compile_blueprint_ihcg(bp) is not None


def test_prose_extractor_does_not_guess_live_aliases_or_units(saved_plan):
    bp = ResearchBlueprint.model_validate(saved_plan["blueprint"])
    assert attach_formal_evidence(bp).ihcg_evidence is None
    assert "eta" not in bp.variable_map


