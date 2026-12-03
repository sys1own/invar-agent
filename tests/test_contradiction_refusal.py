"""UPG-003 + UPG-002 Part 1 (BUG-003, NF-10) tests: sound contradiction refusal & no state pinning."""
from __future__ import annotations

from invar_agent.ir.ihcg_bridge import seal_sciir_ihcg
from invar_agent.research.sciir_blueprint import sciir_to_research_blueprint
from invar_agent.ir.schema import (
    Archetype,
    FrozenSymbolTable,
    ModelBodyDraft,
    OdePdeConfig,
    RawEquationDraft,
    ScientificDomain,
    SiDimension,
    SlotRole,
    SymbolDecl,
)
from invar_agent.ir.typechecker import scope_check_and_lower
from invar_agent.research.claim_ledger import extract_claim_ledger
from invar_agent.research.claims import (
    ClaimRecord,
    ClaimRole,
    Relation,
    SpanRef,
)
from invar_agent.research.feasibility import _heuristic_verdict


def _rec(prompt: str, cid: str, quote: str, subject: str, relation: Relation, value: str, *,
         unit: str | None = None, entity: str = "system", scope_id: str = "s0",
         condition: str | None = None, modality: str = "REQUIREMENT") -> ClaimRecord:
    idx = prompt.index(quote)
    return ClaimRecord(
        id=cid,
        role=ClaimRole.OPERATING_DOMAIN,
        modality=modality,
        subject=subject,
        symbol=subject,
        relation=relation,
        value=value,
        unit=unit,
        entity=entity,
        scope_id=scope_id,
        condition=condition,
        span=SpanRef(start=idx, end=idx + len(quote), quote=quote),
    )


def test_heuristic_no_longer_regex_refuses_legitimate_prompts():
    for prompt in [
        "Set u = 1 for t < 10 and u = 0.5 for t > 40.",
        "Compare underdamped zeta < 1.0 vs overdamped zeta > 1.0.",
        "Operate at P >= 2000 kPa and P <= 30 MPa.",
        "Reactor A has T > 350 K and Reactor B has T < 300 K.",
        "Treatment has k > 0.05 and control has k < 0.01.",
    ]:
        h = _heuristic_verdict(prompt)
        assert h.verdict.value != "REFUSED_IMPOSSIBLE", f"False refusal on: {prompt}"


def test_nf10_no_state_pinning_and_operator_guarded_literals():
    # Operator-adjacent equation fragments must not pin literals
    ledger = extract_claim_ledger("With C = 3/(32*pi^2) and (u_c = 1.0 - x), solve ODE.")
    pinned_names = {lit.symbol for lit in ledger.pinned_literals}
    assert "C" not in pinned_names
    assert "u_c" not in pinned_names

    # Even if a state name appears in pinned_literals, STATE must NOT get a point domain [v0, v0]
    dimless = SiDimension.dimensionless()
    table = FrozenSymbolTable(
        ir_id="no_state_pin",
        archetype=Archetype.ODE_PDE,
        domain=ScientificDomain.PHYSICS_THERMO,
        symbols=[
            SymbolDecl(name="u_c", display_symbol="u_c", role=SlotRole.STATE, slot_index=0, dimension=dimless, initial_or_default=1.0),
        ],
    )
    body = ModelBodyDraft(
        dynamics_or_residuals=[RawEquationDraft(target="u_c", expr_text="-u_c")],
        config=OdePdeConfig(t_span=(0.0, 5.0), sample_points=50),
    )
    outcome = scope_check_and_lower(table, body)
    assert outcome.ok and outcome.sci_ir is not None
    bp = sciir_to_research_blueprint(seal_sciir_ihcg(outcome.sci_ir), user_prompt="Start at u_c = 1.0 and evolve.")
    lo, hi = bp["ihcg_evidence"]["domain"]["u_c"]
    assert hi > lo, f"STATE u_c was pinned to point domain [{lo}, {hi}]"
