"""Encoding normalization preserves science; evidence repair cannot rewrite programs."""

import copy
import json
from pathlib import Path

import pytest

from invar_agent import _native
from invar_agent.research import meaningfulness as m
from invar_agent.research.epistemic import compile_blueprint_ihcg, formal_contracts, incomplete_certificate, parse_run_certificate
from invar_agent.research.formal_evidence import bind_obligation_provenance, classify_evidence_provenance
from invar_agent.research.ihcg_normalization import normalize_ihcg_evidence
from invar_agent.research.blueprint_parse import _parse_planned_blueprint
from invar_agent.research.state_machine import ResearchStateMachine


def scalar_blueprint():
    return dict(blueprint_id='scalar',title='Scalar relation',research_prompt='For x in [0, 1], y = 2*x. Claim: y >= x.',
        falsifiable_hypothesis='y >= x',search_queries=[],variable_map={'x':0,'y':1},
        code_template='def simulation_step(buf,dt):\n    buf.data[1] = 2*buf.data[0]\n',
        contracts=[dict(contract_id='c1',target_backend='cpp',initial_state=[.25,.5],dt=1,steps=1,
            invariants=[dict(variable_name='y',assertion='state[1] >= state[0]')])])












@pytest.mark.parametrize('raw',[None,{},'not an object'])
def test_empty_evidence_fails_precisely(raw):
    with pytest.raises(ValueError,match='ihcg_evidence'): normalize_ihcg_evidence(raw)


















def replay_cases():
    root = Path(__file__).parent/'fixtures'
    run2 = json.loads((root/'live_carnot_shbt_raw_plans.json').read_text(encoding="utf-8"))
    run2['seir'] = json.loads((root/'live_seir_raw_plans.json').read_text(encoding="utf-8"))
    run3 = json.loads((root/'live_run3_raw_plans.json').read_text(encoding="utf-8"))
    return [(run,name,index,item['prompt'],response) for run,data in [(2,run2),(3,run3)] for name,item in data.items() for index,response in enumerate(item['responses'])]




@pytest.mark.parametrize('diagnostics',[{}, {'validation_attempts':[{'attempt':1,'error':'invalid expression'}]}])
def test_incomplete_receipts_bind_diagnostics_and_accept_legacy_certificates(diagnostics):
    certificate = incomplete_certificate('diagnostic-run','claim','PLANNING_VALIDATION_FAILED',diagnostics=diagnostics)
    raw = certificate.model_dump(mode='json')
    assert parse_run_certificate(raw).diagnostics == diagnostics
    tampered = copy.deepcopy(raw)
    tampered['diagnostics']['error'] = 'changed'
    with pytest.raises(ValueError,match='receipt mismatch'): parse_run_certificate(tampered)
    legacy = copy.deepcopy(raw)
    legacy.pop('diagnostics')
    legacy['blake3_receipt'] = _native.py_compute_certificate_receipt(json.dumps(legacy))
    assert parse_run_certificate(legacy).diagnostics == {}






RUN4 = json.loads((Path(__file__).parent/'fixtures'/'live_run4_raw_plans.json').read_text(encoding="utf-8"))




@pytest.mark.parametrize('suffix',['. Next sentence.','? Next sentence.','! Next sentence.'])
def test_exact_quote_binding_preserves_integer_and_sentence_boundaries(suffix):
    quote = 'x between 0 and 1'
    prompt = 'Use '+quote+suffix
    obligation = {"expression": "x >= 0 and x <= 1", "provenance": {
        "origin": "USER_PROMPT", "quote": quote, "span": [4, 4 + len(quote)], "thresholds": ["0", "1"],
    }}
    anchored = bind_obligation_provenance(prompt, obligation, question_kind="MIXED")
    assert anchored['prompt_quote'] == quote
    assert prompt[slice(*anchored['prompt_span'])] == quote
    # Non-blocking provenance: changed numbers drop prompt_span cleanly without raising.
    for changed in ['x between 0 and 10','x between 0 and 1.0','x between 0 and 1e0']:
        unanchored = bind_obligation_provenance('Use '+changed+suffix, obligation, question_kind="MIXED")
        assert unanchored.get('prompt_span') is None
