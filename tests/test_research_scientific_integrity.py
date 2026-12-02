"""Scientific predicates must test observations rather than manufacture them."""
import ast
import subprocess
from types import SimpleNamespace

import pytest

from invar_agent.research.blueprint_parse import _reconcile_time_horizon
from invar_agent.research.scientific_integrity import (
    output_dataflow, physical_projection_contracts, validate_observables, validate_protocol, validate_variant_schemes,
    prove_nonnegative, _bounded_nonnegative_proof, observed_roundoff_scales,
)
from invar_agent.research.state_machine import _BufView, _eval_invariant, _guard_contract_initial_state
from invar_agent.schemas.research import VerificationContract
from invar_agent.runtime.research_reference import ReferenceError, _safe_namespace


def contract(assertion='state[0] >= 0', **kwargs):
    return dict(contract_id='c1_probe', target_backend='cpp', initial_state=[1., 0., 0.],
                dt=0.1, steps=10, invariants=[{'variable_name': 'measurement', 'assertion': assertion}], **kwargs)




def test_initial_conditions_are_not_seeded_or_projected_to_outcome_bounds():
    c = VerificationContract.model_validate({**contract('state[1] >= 0.78'), 'initial_state': [0.0, 0.0, 0.5]})
    initial, warnings = _guard_contract_initial_state('def simulation_step(buf, dt):\n    buf.data[0] = buf.data[0] + dt\n', c)
    assert initial[:3] == c.initial_state
    assert warnings and 'NEVER assigned' in warnings[0]


@pytest.mark.parametrize('source', [
    'def simulation_step(buf, dt):\n    buf.data[0] = buf.data[0] + dt\n',
    'def simulation_step(buf, dt):\n    buf.data[1] = 0.78\n',
    'def simulation_step(buf, dt):\n    buf.data[1] = buf.data[0] / 2\n    if buf.data[1] < 0.78:\n        buf.data[1] = 0.78\n',
    'def simulation_step(buf, dt):\n    buf.data[1] = max(0.78, buf.data[0] / 2)\n',
    'def simulation_step(buf, dt):\n    ratio = buf.data[0] / 2\n    ratio = max(0.78, ratio)\n    buf.data[1] = ratio\n',
    'def simulation_step(buf, dt):\n    ratio = buf.data[0] / 2\n    if ratio < 0.78:\n        ratio = 0.78\n    buf.data[1] = ratio\n',
])
def test_uncomputed_constant_or_projected_outcomes_rejected(source):
    with pytest.raises(ValueError, match='SCIENTIFIC_INTEGRITY'):
        validate_observables(source, [contract('state[1] >= 0.78')], {'corridor_value': 1}, {})


def test_computed_boolean_outcome_and_empty_contracts():
    source = 'def simulation_step(buf, dt):\n    buf.data[1] = 0.0\n    if buf.data[0] > 0.0:\n        buf.data[1] = 1.0\n'
    validate_observables(source, [contract('state[1] == 1')], {'corridor_found': 1}, {})
    validate_observables('def simulation_step(buf, dt):\n    pass\n', [], {}, {})


def test_seconds_horizon_overrides_hallucinated_duration_and_preserves_grid():
    bp = {'code_template': '', 'contracts': [dict(dt=0.5, steps=1800)]}
    result = _reconcile_time_horizon(bp, 'Simulate a 600 s time-phased protocol.')
    assert result['contracts'][0] == {'dt': 0.5, 'steps': 1200}
    assert bp['contracts'][0]['steps'] == 1800
    assert _reconcile_time_horizon(bp, 'No stated horizon.') is bp
    assert _reconcile_time_horizon(bp, 'Simulate a 600-second protocol.') == result


@pytest.mark.parametrize('switch,valid', [(0.5, True), (1.0, False), (2.0, False)])
def test_all_time_phases_must_execute_inside_horizon(switch, valid):
    code = f'def simulation_step(buf, dt):\n    t = buf.data[0]\n    rate = 1.0\n    if t < {switch}:\n        rate = 0.2\n    buf.data[1] = buf.data[1] + dt * rate\n    buf.data[0] = t + dt\n'
    c = contract()
    c['initial_state'] = [0., 0., 0.]
    if valid:
        coverage = validate_protocol(code, c, 'Simulate a phased protocol.')
        assert coverage and all(min(counts.values()) > 0 for counts in coverage.values())
    else:
        with pytest.raises(ValueError, match='unreachable protocol phases'):
            validate_protocol(code, c, 'Simulate a phased protocol.')
    assert validate_protocol(code, c, 'A stationary experiment.') == {}


def test_relabelled_euler_does_not_pass_as_rk4():
    code = 'def simulation_step_rk4(buf, dt):\n    buf.data[0] = buf.data[0] + dt * buf.data[0]\n\ndef simulation_step(buf, dt):\n    simulation_step_rk4(buf, dt)\n'
    with pytest.raises(ValueError, match='executed scheme is euler'):
        validate_variant_schemes(code, SimpleNamespace(variable_map={'x': 0}), [contract()])


def test_actual_rk4_and_static_constant_arithmetic_are_supported():
    code = '''RATE = 0.1 / 2.0
def rhs(x):
    return RATE * x
def simulation_step_rk4(buf, dt):
    x = buf.data[0]
    k1 = rhs(x)
    k2 = rhs(x + dt * k1 / 2)
    k3 = rhs(x + dt * k2 / 2)
    k4 = rhs(x + dt * k3)
    buf.data[0] = x + dt * (k1 + 2*k2 + 2*k3 + k4) / 6
def simulation_step(buf, dt):
    simulation_step_rk4(buf, dt)
'''
    assert _safe_namespace(code)['RATE'] == 0.05
    assert validate_variant_schemes(code, SimpleNamespace(variable_map={'x': 0}), [contract()]) == {'simulation_step_rk4': 'rk4'}


@pytest.mark.parametrize('expression', ['__import__("os")', 'open("anything")', '2 ** 1000000000'])
def test_module_constant_folding_does_not_enable_capabilities(expression):
    with pytest.raises((ReferenceError, ValueError)):
        _safe_namespace(f'X = {expression}\ndef simulation_step(buf, dt):\n    pass\n')






@pytest.mark.parametrize('source', ['', 'def simulation_step(buf, dt):\n    pass\n'])
def test_empty_projection_contract_filter(source):
    assert physical_projection_contracts(ast.parse(source), []) == []




def test_discriminant_zero_domain_guard_has_bounded_algebraic_proof():
    source = '''import math
def simulation_step(buf, dt):
    a = buf.data[0]
    b = buf.data[1]
    c = buf.data[2]
    tr = a + b
    det = a*b - c*c
    disc = tr*tr - 4*det
    if disc < 0.0:
        disc = 0.0
    buf.data[3] = math.sqrt(max(disc, 0.0))
'''
    validate_observables(source, [contract('state[3] >= 0.0')], {'diagnostic': 3}, {'diagnostic': 'diagnostic'})
    assert prove_nonnegative(ast.parse('(a+b)**2 - 4*a*b', mode='eval').body)
    assert not prove_nonnegative(ast.parse('a-b', mode='eval').body)
    assert not prove_nonnegative(ast.parse('old_x-x', mode='eval').body,
                                 {'old_x': [ast.Name(id='x', ctx=ast.Load())],
                                  'x': [ast.Constant(-1), ast.Constant(1)]})
    with pytest.raises(ValueError, match='clipped'):
        validate_observables(source.replace('max(disc, 0.0)', 'max(disc, 0.78)'),
                             [contract('state[3] >= 0.0')], {'diagnostic': 3}, {'diagnostic': 'diagnostic'})
    with pytest.raises(ValueError, match='clipped'):
        validate_observables(source.replace('disc < 0.0', 'disc < 0.78'),
                             [contract('state[3] >= 0.0')], {'diagnostic': 3}, {'diagnostic': 'diagnostic'})


def test_nonnegative_proof_fails_closed_on_size_capability_and_timeout(monkeypatch):
    assert not prove_nonnegative(ast.parse('(x+1)**1000000', mode='eval').body)
    assert not prove_nonnegative(ast.parse('__import__("os")', mode='eval').body)
    assert not prove_nonnegative(ast.parse(' + '.join(f'x{i}**2' for i in range(13)), mode='eval').body)
    def timeout(*args, **kwargs):
        assert kwargs['timeout'] == 1.0
        raise subprocess.TimeoutExpired(args[0], 1.0)
    monkeypatch.setattr(subprocess, 'run', timeout)
    assert not _bounded_nonnegative_proof('["number","1234567"]')


def test_roundoff_allowance_is_term_scaled_and_never_changes_observables():
    source = '''def simulation_step(buf, dt):
    current = buf.data[0]
    previous = buf.data[1]
    buf.data[2] = current - previous
'''
    state = [0.5, 0.5, 1.0865867827722063e-15]
    run = {'state': state, 'trace_min': [0.0, 0.0, 0.0], 'trace_max': [0.5, 0.5, state[2]]}
    scales = observed_roundoff_scales(source, run)
    extra = {'tol': 1e-15, '_roundoff_scales': scales}
    assert _eval_invariant('state[2] <= tol', state, {}, extra)
    assert _eval_invariant('abs(state[2]) <= tol', state, {}, extra)
    assert _eval_invariant('state[2] == 0.0', [0.5, 0.5, scales[2] / 2], {}, extra)
    assert not _eval_invariant('state[2] == 0.0', state, {}, extra)
    assert not _eval_invariant('state[2] <= 1e-15', state, {}, extra)
    assert state[2] == 1.0865867827722063e-15
    assert not _eval_invariant('state[2] <= 1e-15', [0.5, 0.5, 1e-9], {}, extra)
    assert not _eval_invariant('state[2] <= tol', [0.5, 0.5, 1e-9], {}, extra)
    large = [1e15 + 0.875, 1e15, 0.875]
    large_scales = observed_roundoff_scales(source, {'state': large, 'initial': large})
    assert not _eval_invariant('state[2] <= 0.78', large, {}, {'tol': 0.78, '_roundoff_scales': large_scales})
    assert not _eval_invariant('state[2] >= 0.78', [0.5, 0.5, 0.78-1e-16], {}, extra)
    assert not _eval_invariant('state[2] > 0.0', [0.5, 0.5, 0.0], {}, extra)
    assert _eval_invariant('0.1 + 0.2 == 0.3', [], {})
    assert not _eval_invariant('1e-20 + 1e-20 == 2.00001e-20', [], {})




