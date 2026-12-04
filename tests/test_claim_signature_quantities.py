"""A claim's quantity and threshold survive canonicalisation; names and units do not.

Before this rule a comparison with a repeating quantity set that quantity to one, so every
such claim became the same constant predicate and unrelated vault entries compared equal.
"""
import itertools
import json
import random
from fractions import Fraction

import pytest

from invar_agent import _native
from invar_agent.research import meaningfulness as m
from invar_agent.research import uniqueness as u

from test_falsification_uniqueness_core import graph

DISCOVERY = m.EpistemicVerdict.VERIFIED_DISCOVERY
# Distinct SI dimensions: every quantity alone in a model is its own repeating quantity.
DIMENSIONS = ([0, 1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0],
              [0, 0, 0, 0, 1, 0, 0], [1, 2, -2, 0, 0, 0, 0], [0, 1, -1, 0, 0, 0, 0])
THRESHOLDS = (Fraction(3, 8), Fraction(5, 2), Fraction(7), Fraction(1200))
COMPARATORS = ("<", "<=", ">")


def signature(model, scales=()):
    data = {"equation_form": "residual", "symbol_metadata": {s: {"unit_scale": list(pair)} for s, pair in dict(scales).items()}}
    return u.CanonicalSignatureEngine().compute_cds(model, data, DISCOVERY)


def identity(cds):
    """A Pi claim is read in its chart; an SI claim also differs by its own text."""
    return cds.canonical_claim, cds.pi_domain.coordinate_system


def vault_entry(cds, run_id="prior"):
    return u.VaultEntry(run_id=run_id, cds=cds, verdict=DISCOVERY, epsilon_disc=1e-3, epsilon_total=1e-3)


def decide(cds, model, entries, error=1e-3):
    return u.check_intra_vault_uniqueness(cds, model, DISCOVERY, entries, epsilon_disc=error, epsilon_total=error)


def single(name, dimension, claim, scale=1, environment=()):
    return graph(claim, equations={"law": f"{name}*{name} == {name}*{name}"}, domain={name: [1 / scale, 2 / scale]},
                 dimensions={name: dimension}, environment=environment)


def pair(names, claim, scales=(1, 1), dimensions=None):
    """Two quantities; with one shared dimension the law tells them apart (else they are interchangeable)."""
    a, b = names
    law = f"{a}*{a} == {a}*{b}" if dimensions and dimensions[0] == dimensions[1] else f"{a}*{b} == {b}*{a}"
    return graph(claim, equations={"law": law},
                 domain={a: [1 / scales[0], 2 / scales[0]], b: [3 / scales[1], 4 / scales[1]]},
                 dimensions=dict(zip(names, dimensions or DIMENSIONS[:2])))


def test_generated_claims_keep_quantity_and_threshold_across_unrelated_models():
    generated = list(itertools.product(range(len(DIMENSIONS)), THRESHOLDS, COMPARATORS))
    signatures = [signature(single("q", DIMENSIONS[d], f"q {op} {float(c)!r}")) for d, c, op in generated]
    assert len({s.canonical_claim for s in signatures}) == len(generated)
    entries = [vault_entry(s, f"run{i:03}") for i, s in enumerate(signatures) if generated[i][0] != generated[-1][0]]
    assert signatures[-1].model_hash not in {e.cds.model_hash for e in entries}
    last = DIMENSIONS[generated[-1][0]]
    novel = decide(signatures[-1], single("q", last, f"q {generated[-1][2]} {float(generated[-1][1])!r}"), entries)
    assert novel.passed and novel.vault_class == "NOVEL_INDEPENDENT"


@pytest.mark.parametrize("seed", range(8))
def test_generated_symbol_and_unit_renaming_keeps_the_signature(seed):
    draw = random.Random(seed)
    names = draw.sample(["alpha", "k2", "zeta", "b", "Y", "node"], 2)
    dimensions = draw.sample(DIMENSIONS[:4], 2)
    # Power-of-two unit factors keep the rescaled literals and bounds exact.
    scales = [draw.choice([1, 2, 8, 64]), draw.choice([4, 16, 256])]
    op, threshold, claimed = draw.choice(COMPARATORS), draw.choice([3, 5, 640]), draw.randrange(2)
    first = pair(("x", "y"), f"{'xy'[claimed]} {op} {threshold}", dimensions=dimensions)
    clone = pair(names, f"{names[claimed]} {op} {threshold / scales[claimed]!r}", scales, dimensions)
    a, b = signature(first), signature(clone, {n: (s, 1) for n, s in zip(names, scales)})
    assert (a.model_hash, a.claim_hash, a.full_hash) == (b.model_hash, b.claim_hash, b.full_hash)
    assert decide(b, clone, [vault_entry(a)]).vault_class == "EXACT_ALGEBRAIC_DUPLICATE"


@pytest.mark.parametrize("dimensions", [DIMENSIONS[:2], (DIMENSIONS[0], DIMENSIONS[0])])
def test_distinct_claims_on_one_model_earn_neither_duplicate_nor_sharpening(dimensions):
    claims = ["x < 5", "x < 9", "y < 5", "y < 9", "x > 0", "y > 0", "x*y < 5"]
    models = [pair(("x", "y"), claim, dimensions=dimensions) for claim in claims]
    signatures = [signature(model) for model in models]
    assert len({s.model_hash for s in signatures}) == 1
    assert len({identity(s) for s in signatures}) == len(claims)
    bounded = [s.canonical_claim for claim, s in zip(claims, signatures) if claim[-1] != "0"]
    assert len(set(bounded)) == len(bounded)
    for (i, old), (j, new) in itertools.permutations(enumerate(signatures), 2):
        # A sharper error budget is the other route to a lineage edge.
        for error in (1e-3, 1e-6):
            audit = decide(new, models[j], [vault_entry(old)], error)
            assert not audit.passed and audit.vault_class is None and audit.lineage_edge is None, (claims[i], claims[j])


def test_a_ratio_claim_differs_from_a_bound_on_one_of_its_quantities():
    same = (DIMENSIONS[0], DIMENSIONS[0])
    claims = ["x < 5", "y < 5", "y/x < 5", "abs(x) < 5", "x - 5 < y"]
    signatures = {claim: signature(pair(("x", "y"), claim, dimensions=same)) for claim in [*claims, "x/y < 5"]}
    assert len({signatures[claim].canonical_claim for claim in claims}) == len(claims)
    assert identity(signatures["x/y < 5"]) != identity(signatures["y/x < 5"])


def test_environment_thresholds_survive():
    bounds = [signature(single("x", DIMENSIONS[0], "x > 0", environment=(text,))) for text in ("x < 5", "x < 9")]
    assert bounds[0].pi_domain.environmental_constraints != bounds[1].pi_domain.environmental_constraints
    assert bounds[0].full_hash != bounds[1].full_hash


def test_reusing_a_claim_over_a_swapped_model_is_still_refused():
    old = signature(single("q", DIMENSIONS[0], "q < 5"))
    swapped = graph("w < 5", equations={"law": "w*w*w == w*w*w"}, domain={"u": [1, 2], "w": [1, 2]},
                    dimensions={"w": DIMENSIONS[0], "u": DIMENSIONS[2]})
    new = signature(swapped)
    assert new.model_hash != old.model_hash
    audit = decide(new, swapped, [vault_entry(old)])
    assert not audit.passed and audit.failure_reason == "ACTIVE_COUPLING_AND_PRIOR_BASELINE_SIGNIFICANCE_REQUIRED"


def stored_before_the_rule(cds):
    """The same signed entry as the earlier canonicalisation wrote it: a constant predicate."""
    predicates = ("((((1)*(1))) > 0)",)
    claim = m._json({"predicates": predicates})
    hashes = json.loads(_native.py_compute_cds_digests(cds.canonical_model, claim, cds.domain_and_verdict))
    return u.CdsTriplet.model_validate_json(json.dumps(
        {**cds.model_dump(mode="json"), **hashes, "canonical_claim": claim, "canonical_claim_expressions": predicates}))


def test_an_older_constant_entry_cannot_be_sharpened():
    model = single("x", DIMENSIONS[0], "x < 5")
    current = signature(model)
    audit = decide(current, model, [vault_entry(stored_before_the_rule(current))], 1e-6)
    assert not audit.passed and audit.vault_class is None


def test_vault_loader_compares_an_older_entry_by_its_rederived_claim(tmp_path, monkeypatch):
    from test_round5_vault_tolerance import _archive

    from invar_agent.research.vault import ResearchVaultManager

    model = single("x", DIMENSIONS[0], "x < 5")
    current = signature(model)
    old = stored_before_the_rule(current)
    certificate = m.build_meaningfulness_certificate(
        run_id="older", verdict=m.EpistemicVerdict.INCONCLUSIVE_UNVERIFIED, ihcg=model,
        contract_audit=m.ContractAudit(entailment_locked=True, classification="CONSTRAINING", z3_logic_tier="QF_LRA"),
        nontriviality_audit=m.verify_claim_nontriviality(model, ["x < 5"]),
        purity_audit=m.PurityAudit(static_purity_passed=True, domain_tag="test"),
        fidelity_audit=m.FidelityAudit(passed=True, algebraic_equiv_passed=True, si_and_semantic_tag_passed=True,
                                       convergence_passed=True, physical_checks_passed=True,
                                       convergence_reliability_ratio=0.5, epsilon_disc=1e-3, epsilon_total=1e-3),
        identifiability_audit=m.IdentifiabilityAudit(coupling_passed=True),
        uniqueness_audit=m.UniquenessAudit(passed=True, cds_model_hash=old.model_hash, cds_claim_hash=old.claim_hash,
                                           cds_full_hash=old.full_hash, vault_class="NOVEL_FIRST_IN_VAULT",
                                           reference_nontrivial=True),
        uast_digest="d" * 64)
    # Loader admission is by verdict; the certificate content is otherwise irrelevant here.
    verified = certificate.model_copy(update={"epistemic_verdict": DISCOVERY})
    vault = ResearchVaultManager(tmp_path)
    _archive(vault, certificate, signature=old)
    monkeypatch.setattr("invar_agent.research.epistemic.parse_run_certificate", lambda text: verified)
    monkeypatch.setattr(u, "_archived_signature", lambda *args: current)
    entries = u.load_verified_vault_entries(vault)
    assert [(e.cds.claim_hash, e.rederived_claim) for e in entries] == [(old.claim_hash, current.canonical_claim)]
    replay = decide(current, model, entries)
    assert not replay.passed and replay.vault_class == "EXACT_ALGEBRAIC_DUPLICATE"
    swapped = graph("w < 5", equations={"law": "w*w*w == w*w*w"}, domain={"w": [1, 2]}, dimensions={"w": DIMENSIONS[0]})
    audit = decide(signature(swapped), swapped, entries)
    assert not audit.passed and audit.failure_reason == "ACTIVE_COUPLING_AND_PRIOR_BASELINE_SIGNIFICANCE_REQUIRED"
