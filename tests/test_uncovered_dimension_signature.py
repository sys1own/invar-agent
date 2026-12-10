"""Canonical signatures when a dimension is carried only by quantities that may be zero.

Such a dimension has no repeating quantity to divide by, so its coordinates stay in coherent SI units
while every covered dimension is reduced as before.
"""
from __future__ import annotations

import json
import math
from fractions import Fraction

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from invar_agent.research import meaningfulness as m
from invar_agent.research import uniqueness as u

MASS, LENGTH, TIME = 0, 1, 2
RATE = (0, 0, -1, 0, 0, 0, 0)
VERDICT = m.EpistemicVerdict.VERIFIED_DISCOVERY


def _dim(mass=0, length=0, time=0):
    return (mass, length, time, 0, 0, 0, 0)


def _graph(slots, rhs, claim):
    """slots: [(name, role, dim, (lo, hi))]; rhs: {state: expression}."""
    evidence = dict(
        slots=[dict(slot_idx=i, symbol=name, si_dim=list(dim), role=role) for i, (name, role, dim, _) in enumerate(slots)],
        equations={f"d_{state}": dict(expression=text, si_dim=[0] * 7, kind="ODE_RHS", state_symbol=state) for state, text in rhs.items()},
        environmental_assumptions=[], quantifier_mode="FORALL",
        obligations=[dict(id="h", expression=claim, obligation_class="HYPOTHESIS_TARGET", prompt_quote=claim,
                          prompt_span=[0, len(claim)], provenance=dict(origin="USER_PROMPT", span=[0, len(claim)], quote=claim))],
    )
    return m.IhcgCompiler().compile_from_prompt(claim, evidence, {name: list(box) for name, _, _, box in slots}, "ODE_PDE")


def _cds(graph, scales=None, verdict=VERDICT, **kwargs):
    uast = {"equation_form": "assignment", "symbol_metadata": {s: {"unit_scale": list(v)} for s, v in (scales or {}).items()}}
    return u.CanonicalSignatureEngine().compute_cds(graph, uast, verdict, **kwargs)


def _digests(signature):
    return signature.model_hash, signature.claim_hash, signature.full_hash


# Systems are written once in base units; `scene` rewrites one under new names, slot order and coordinate units.
# slot: (key, role, dim, (lo, hi) in base units); equation text and claim use {key} placeholders.
CHAIN = (
    (("p", "DYNAMIC_STATE", _dim(mass=1), (0, 35)), ("q", "DYNAMIC_STATE", _dim(mass=1), (0, 20)),
     ("g", "CONTROL_PARAM", RATE, (2, 5)), ("h", "CONTROL_PARAM", RATE, (7, 7))),
    {"p": "-{g}*{p}", "q": "{g}*{p} - {h}*{q}"}, ("q", "<", 13),
)
FLUSH = (
    (("s", "DYNAMIC_STATE", _dim(mass=1), (0, 18)), ("f", "CONTROL_PARAM", _dim(length=3, time=-1), (3, 9)),
     ("w", "CONTROL_PARAM", _dim(length=3), (250, 250))),
    {"s": "-({f}/{w})*{s}"}, ("s", "<", 17),
)
# Concentration states: length is covered by the vessel size, mass is not.
DILUTION = (
    (("c", "DYNAMIC_STATE", _dim(mass=1, length=-3), (0, 44)), ("f", "CONTROL_PARAM", _dim(length=3, time=-1), (3, 9)),
     ("w", "CONTROL_PARAM", _dim(length=3), (250, 250))),
    {"c": "-({f}/{w})*{c}"}, ("c", "<", 41),
)
# Nothing positive at all: both dimensions stay in SI.
BARE = (
    (("x", "DYNAMIC_STATE", _dim(length=1), (0, 6)), ("v", "DYNAMIC_STATE", _dim(length=1, time=-1), (0, 4))),
    {"x": "{v}"}, ("x", "<", 11),
)
SYSTEMS = {"chain": CHAIN, "flush": FLUSH, "dilution": DILUTION, "bare": BARE}


def _scene(system, names, order, units):
    """units[d] = how many new units make one base unit of dimension d (exact in binary or decimal)."""
    slots, rhs, (target, operator, level) = system
    factor = {key: math.prod((units[d] ** dim[d] for d in range(3)), start=Fraction(1)) for key, _, dim, _ in slots}
    built = [(names[key], role, dim, tuple(float(v * factor[key]) for v in box)) for key, role, dim, box in slots]
    equations = {names[state]: text.format(**names) for state, text in rhs.items()}
    claim = f"{names[target]} {operator} {float(level * factor[target])!r}"
    scales = {names[key]: ((1 / factor[key]).numerator, (1 / factor[key]).denominator) for key in factor}
    return _graph([built[i] for i in order], equations, claim), scales


def _base(system):
    keys = [slot[0] for slot in system[0]]
    return _scene(system, {k: k for k in keys}, range(len(keys)), [Fraction(1)] * 3)


_UNIT = st.sampled_from([Fraction(1), Fraction(8), Fraction(1, 4), Fraction(1000), Fraction(1, 1000)])
_NAMES = ["alpha", "beta_2", "zz", "k9", "mu", "aa", "rho_x", "Q"]


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(data=st.data(), kind=st.sampled_from(sorted(SYSTEMS)))
def test_signature_is_invariant_under_renaming_reordering_and_unit_rescaling(data, kind):
    system = SYSTEMS[kind]
    keys = [slot[0] for slot in system[0]]
    names = dict(zip(keys, data.draw(st.permutations(_NAMES))[: len(keys)]))
    order = data.draw(st.permutations(range(len(keys))))
    units = [data.draw(_UNIT) for _ in range(3)]
    if any(abs(dim[LENGTH]) == 3 for _, _, dim, _ in system[0]) and units[LENGTH] in (1000, Fraction(1, 1000)):
        units[LENGTH] = Fraction(8)  # keep cubed factors exactly representable
    original, scales = _base(system)
    clone, clone_scales = _scene(system, names, order, units)
    for duplicate in (False, True):
        assert _digests(_cds(original, scales, _duplicate_comparison=duplicate)) == _digests(
            _cds(clone, clone_scales, _duplicate_comparison=duplicate))


@pytest.mark.parametrize("kind", sorted(SYSTEMS))
def test_uncovered_coordinates_are_recorded_and_never_divided_by_a_possibly_zero_quantity(kind):
    graph, scales = _base(SYSTEMS[kind])
    signature = _cds(graph, scales)
    chart = json.loads(signature.pi_domain.coordinate_system)
    assert chart["si_references"]
    covered = [tag["positive"] for tag in chart["tags"]]
    for vector in chart["basis"]:
        # Only positive quantities may appear in a denominator.
        assert all(power >= 0 or covered[i] for i, power in enumerate(vector))
    assert any(lo == "0" for lo, _ in signature.pi_domain.bounds.values())


def test_a_covered_system_is_reduced_without_si_references():
    slots, rhs, claim = CHAIN
    dosed = (slots + (("e", "CONTROL_PARAM", _dim(mass=1), (35, 35)),), rhs, claim)
    graph, scales = _base(dosed)
    assert "si_references" not in json.loads(_cds(graph, scales).pi_domain.coordinate_system)


@pytest.mark.parametrize("kind", sorted(SYSTEMS))
def test_a_different_threshold_or_state_range_is_a_different_signature(kind):
    slots, rhs, (target, operator, level) = SYSTEMS[kind]
    original = _cds(*_base(SYSTEMS[kind]))
    tighter = _cds(*_base((slots, rhs, (target, operator, level - 1))))
    assert tighter.model_hash == original.model_hash and tighter.claim_hash != original.claim_hash
    key, role, dim, (lo, hi) = slots[0]
    wider = _cds(*_base((((key, role, dim, (lo, hi + 1)),) + slots[1:], rhs, (target, operator, level))))
    assert wider.claim_hash == original.claim_hash and wider.full_hash != original.full_hash


def test_a_root_of_a_possibly_signed_coordinate_still_fails_closed():
    graph = _graph([("reach", "DYNAMIC_STATE", _dim(length=1), (-2, 2)), ("area", "CONTROL_PARAM", _dim(length=2), (4, 4)),
                    ("load", "DYNAMIC_STATE", _dim(mass=1), (0, 3)), ("g", "CONTROL_PARAM", RATE, (2, 2))],
                   {"load": "-g*load*(reach*reach/area)"}, "load < 5")
    with pytest.raises(u.CanonicalizationError, match="rational-power Pi groups require a positive free quantity"):
        _cds(graph)


def _entry(signature):
    return u.VaultEntry(run_id="prior", cds=signature, verdict=VERDICT, epsilon_disc=1e-6, epsilon_total=1e-6)


def _novelty(candidate, graph, prior):
    return u.check_intra_vault_uniqueness(candidate, graph, VERDICT, [_entry(prior)], epsilon_disc=1e-6, epsilon_total=1e-6)


def test_a_mass_rescaled_replay_is_never_admitted_as_a_new_result():
    """Without a positive mass reference the replay keeps another claim hash; it must not count as an extension."""
    def release(mass_scale, level, g=(2, 6), h=(7, 9)):
        slots = [("s", "DYNAMIC_STATE", _dim(mass=1), (0, 18 * mass_scale)), ("g", "CONTROL_PARAM", RATE, g),
                 ("h", "CONTROL_PARAM", RATE, h)]
        return _graph(slots, {"s": "-(g + h)*s"}, f"s < {level}")

    def audit(graph, prior):
        return _novelty(_cds(graph), graph, _cds(prior))

    for scale in (2, 5):
        assert not audit(release(scale, 17 * scale), release(1, 17)).passed
        assert not audit(release(1, 17), release(scale, 17 * scale)).passed
    assert audit(release(1, 17), release(1, 17)).vault_class == "EXACT_ALGEBRAIC_DUPLICATE"
    assert audit(release(2, 17), release(1, 17)).vault_class == "VALID_DOMAIN_EXTENSION"

    def decay(mass_scale, level):
        slots = [("s", "DYNAMIC_STATE", _dim(mass=1), (0, 18 * mass_scale)), ("g", "CONTROL_PARAM", RATE, (2, 2))]
        return _graph(slots, {"s": "-g*s"}, f"s < {level}")

    # With claims kept in SI coordinates (a bare number against a mass, see test_claim_signature_quantities) a
    # strictly stronger claim cannot be ordered over the Pi box, so the sharpening is not proven: fail-closed.
    sharper = audit(decay(1, 16), decay(1, 17))
    assert not sharper.passed and sharper.failure_reason == "PI_DOMAIN_OR_STRICT_STRENGTHENING_UNPROVEN"
    assert not audit(decay(1, 16), decay(2, 34)).passed
