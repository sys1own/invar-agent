import json

from invar_agent.research.epistemic import compile_blueprint_ihcg
from invar_agent.research.planner import generate_plan_with_feasibility
from invar_agent.research.state_machine import ResearchStateMachine

from test_round5_staged_planning import fake_staged_llm, staged_responses


async def test_compute_only_hawking_replay_cannot_certify_an_invented_threshold(tmp_path):
    question = "Compute the Hawking temperature T_H of a Schwarzschild black hole of one solar mass, in kelvin."
    replies = staged_responses(
        {"id": "invented", "lhs_text": "T_H", "comparator": ">=", "rhs_text": "6e-08",
         "epistemic_origin": "USER_PROMPT", "source_text": "T_H >= 6e-08"},
        symbol="T_H", formula="6.170e-8", value=6.170e-8, bounds=(0.0, 1e-7),
    )

    async def interpreter(_prompt):
        return json.dumps({"question_kind": "COMPUTE", "blueprint": None})

    outcome = await generate_plan_with_feasibility(
        question, llm_complete=interpreter, staged_llm_call=fake_staged_llm(replies), fallback=False,
    )
    assert outcome["source"] == "llm_staged_sciir"
    blueprint = outcome["blueprint"]
    graph = compile_blueprint_ihcg(blueprint)
    assert graph.claimless
    assert [(ob.obligation_class, ob.prompt_quote) for ob in graph.obligations] == [("AUXILIARY", "")]
    machine = ResearchStateMachine(tmp_path / "research", workspace_root=tmp_path)
    run = await machine.run(blueprint)
    assert run.epistemic_verdict == "INCONCLUSIVE_UNVERIFIED"
    assert run.ihcg.claimless and run.results
    assert run.meaningfulness_certificate.epistemic_verdict.value == "INCONCLUSIVE_UNVERIFIED"
    assert not run.status.startswith("VERIFIED")
