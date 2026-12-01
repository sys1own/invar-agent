"""Golden wire payloads for the four walkthroughs (research payloads omit builder_overlay)."""
from __future__ import annotations


def sym(name, role, unit, value="", low="", high="", prov="user_explicit", desc="", pos="unspecified"):
    return dict(name=name, role=role, unit=unit, value_expr=value, domain_low=low, domain_high=high,
                positivity=pos, discrete_values=[], provenance=prov, description=desc or name)


def eq(i, form, lhs, rhs, prov="user_explicit", solve="", regime=""):
    return dict(id=i, form=form, lhs=lhs, rhs=rhs, solve_for=solve, regime_condition=regime, provenance=prov)


def claim(i, role, expr, quote, quant="none", scope="none", unit="", key="none", prov="user_explicit"):
    return dict(id=i, role=role, predicate_expr=expr, quantifier=quant, time_scope=scope, unit=unit,
                config_key=key, provenance=prov, source_quote=quote)


def asm(i, ref, text, why):
    return dict(id=i, symbol_or_eq_ref=ref, assumption_text=text, justification=why)


def doc(kind, domain, summary, symbols, equations, items=(), functionals=(), ledger=(), indep="", lo="", hi="",
        pools=(), overlay=None):
    out = dict(schema_version="invar.intent.v1", feasibility_verdict="OPTIMAL_DIRECT", question_kind=kind, scientific_domain=domain,
               problem_summary=summary, independent_var=indep, horizon_low=lo, horizon_high=hi,
               symbols=list(symbols), equations=list(equations), families=[], conservation_pools=list(pools),
               functionals=list(functionals), intent_items=list(items), analyses=[],
               assumptions_ledger=list(ledger), clarification_needed=[])
    if overlay is not None:
        out["builder_overlay"] = overlay
    return out


TRACE1_PROMPT = "Does cutting mitochondrial inner membrane potential in half stop ATP synthesis?"
_L = "literature_standard"
TRACE1 = doc(
    "POLAR", "BIOCHEM_SYSTEMS",
    "Evaluate the thermodynamic driving force for ATP synthesis when membrane potential is halved.",
    [sym("delta_psi_base", "constant", "mV", "150.0", prov=_L), sym("delta_psi_half", "auxiliary", "mV", prov="derived"),
     sym("delta_pH", "constant", "1", "0.6", prov=_L), sym("T", "constant", "K", "310.15", prov=_L),
     sym("R", "constant", "J/(mol*K)", "8.314462618", prov=_L), sym("F_far", "constant", "C/mol", "96485.33212", prov=_L),
     sym("n_H", "constant", "1", "4.0", prov=_L), sym("dG_ATP", "constant", "kJ/mol", "50.101", prov=_L),
     sym("PMF_half", "output_metric", "V", prov="derived"), sym("net_drive_half", "output_metric", "J/mol", prov="derived")],
    [eq("eq_half", "algebraic_explicit", "delta_psi_half", "0.5 * delta_psi_base"),
     eq("eq_pmf", "algebraic_explicit", "PMF_half", "delta_psi_half + (ln(10) * R * T / F_far) * delta_pH", _L),
     eq("eq_drive", "algebraic_explicit", "net_drive_half", "n_H * F_far * PMF_half - dG_ATP", _L)],
    items=[claim("q_drive", "REQUESTED_QUANTITY", "net_drive_half",
                 "cutting mitochondrial inner membrane potential in half stop ATP synthesis",
                 prov="derived_from_user")],
    ledger=[asm(f"asm_{n}", n, f"{n} uses a textbook physiological default", "mammalian OXPHOS physiology")
            for n in ("delta_psi_base", "delta_psi_half", "delta_pH", "T", "R", "F_far", "n_H", "dG_ATP",
                      "PMF_half", "net_drive_half", "eq_pmf", "eq_drive")],
)

TRACE2_PROMPT = (
    "Model a conserved 2-pool adenylate system at T_C = 37 degC (with T_K = T_C + 273.15) where A(t) is ATP and "
    "D(t) is ADP, initialized at A(0) = 8.0 mM, D(0) = 2.0 mM (total pool 10.0 mM). Synthesis is v_syn = V_max * D "
    "/ (K_m + D) with V_max = 2.0 mM/s, K_m = 0.5 mM; hydrolysis is v_hyd = u(t) * A / (K_a + A) with K_a = 0.2 mM. "
    "The piecewise workload is u(t) = 0.5 mM/s for t < 10 s, burst u(t) = 2.4 mM/s for 10 <= t < 30 s, and u(t) = "
    "0.5 mM/s for t >= 30 s over t in [0, 60] s. Use at least N_steps >= 2000 steps. Claim: A(t) remains >= 4.0 mM "
    "for all t in [0, 60] s."
)
TRACE2 = doc(
    "UNIVERSAL", "BIOCHEM_SYSTEMS", "Conserved ATP/ADP pools under a piecewise hydrolysis workload.",
    [sym("t", "independent", "s", "0"), sym("A", "state", "mM", "8.0", "0", "10.0", pos="nonnegative"),
     sym("D", "state", "mM", "2.0", "0", "10.0", pos="nonnegative"), sym("V_max", "constant", "mM/s", "2.0"),
     sym("K_m", "constant", "mM", "0.5"), sym("K_a", "constant", "mM", "0.2"), sym("T_C", "constant", "degC", "37"),
     sym("T_K", "auxiliary", "K", prov="derived"), sym("u", "input_signal", "mM/s"),
     sym("v_syn", "auxiliary", "mM/s", prov="derived"), sym("v_hyd", "auxiliary", "mM/s", prov="derived")],
    [eq("eq_u1", "algebraic_explicit", "u", "0.5", regime="t < 10"),
     eq("eq_u2", "algebraic_explicit", "u", "2.4", regime="10 <= t and t < 30"),
     eq("eq_u3", "algebraic_explicit", "u", "0.5", regime="t >= 30"),
     eq("eq_v_syn", "algebraic_explicit", "v_syn", "V_max * D / (K_m + D)"),
     eq("eq_v_hyd", "algebraic_explicit", "v_hyd", "u * A / (K_a + A)"),
     eq("eq_TK", "algebraic_explicit", "T_K", "T_C + 273.15"),
     eq("eq_dA", "ode", "d(A)/dt", "v_syn - v_hyd", "derived"),
     eq("eq_dD", "ode", "d(D)/dt", "-v_syn + v_hyd", "derived")],
    items=[claim("claim_1", "HYPOTHESIS_CLAIM", "A_min >= 4.0", "A(t) remains >= 4.0 mM for all t in [0, 60] s",
                 "forall_domain", "always", "mM"),
           claim("cfg_steps", "SIMULATION_CONFIG", "N_steps >= 2000", "Use at least N_steps >= 2000 steps",
                 key="min_steps"),
           claim("id_temp", "DEFINITIONAL_IDENTITY", "T_K == T_C + 273.15", "T_K = T_C + 273.15")],
    functionals=[dict(id="A_min", op="min", target="A", window_low="", window_high="")],
    pools=[dict(id="pool_AD", members=["A", "D"], coefficients=["1", "1"], total_expr="10.0")],
    indep="t", lo="0", hi="60",
)

TRACE3A_PROMPT = (
    "Build a C++20 and Python Colebrook-White turbulent pipe friction factor and Darcy-Weisbach pressure-drop "
    "library, plus an LLM leaf that classifies the pipe flow regime and roughness diagnosis."
)
TRACE3A = doc(
    "DESIGN", "FLUID_CONTINUUM", "Implicit Colebrook-White friction factor and Darcy-Weisbach pressure drop.",
    [sym("Re", "parameter", "1", "1e5", "4000", "1e8", _L), sym("eps_D", "parameter", "1", "1e-4", "0", "0.05", _L),
     sym("rho", "parameter", "kg/m^3", "998.2", "1", "2000", "assumed_default"),
     sym("v", "parameter", "m/s", "1.0", "0.01", "50", "assumed_default"),
     sym("L", "parameter", "m", "10.0", "0.1", "1000", "assumed_default"),
     sym("D", "parameter", "m", "0.1", "0.005", "3", "assumed_default"),
     sym("x", "auxiliary", "1", "7.0", "2", "20", "derived"), sym("f_darcy", "output_metric", "1", prov="derived"),
     sym("delta_P", "output_metric", "Pa", prov="derived")],
    [eq("eq_colebrook", "implicit_residual", "0", "x + 2 * log10(eps_D / 3.7 + 2.51 * x / Re)", _L, solve="x"),
     eq("eq_f", "algebraic_explicit", "f_darcy", "1 / x^2", _L),
     eq("eq_dp", "algebraic_explicit", "delta_P", "f_darcy * (L / D) * rho * v^2 / 2", _L)],
    items=[claim("req_lib", "BUILDER_SOFTWARE_REQUIREMENT", "python and cpp20 library",
                 "Build a C++20 and Python Colebrook-White turbulent pipe friction factor")],
    ledger=[asm(f"asm_{n}", n, f"default operating value for {n}", "water in a commercial pipe")
            for n in ("Re", "eps_D", "rho", "v", "L", "D", "x", "f_darcy", "delta_P", "eq_colebrook", "eq_f", "eq_dp")],
    overlay=dict(
        enabled=True, profiles=["hybrid_compute_library"], target_languages=["python", "cpp20"],
        input_ports=["Re", "eps_D", "rho", "v", "L", "D"], output_ports=["f_darcy", "delta_P"], sweep_parameters=[],
        calibration_targets=[], dataset_bindings=[],
        leaf_extensions=[dict(id="slot_regime_diagnosis", slot_kind="workflow_glue",
                              intent_summary="Classify flow regime and roughness from verified kernel outputs.",
                              input_symbols=["Re", "eps_D", "f_darcy"], output_names=["regime"], postconditions=[])],
        leaf_outputs=[dict(leaf_id="slot_regime_diagnosis", name="regime", scalar_type="enum",
                           enum_values=["hydraulically_smooth", "transitional", "fully_rough"], range_low="",
                           range_high="")]),
)

TRACE3B_PROMPT = ("Build a 4th-order Butterworth low-pass digital filter workbench in Rust and Python "
                  "(fs = 1000 Hz, fc = 100 Hz)")
_sos = []
_syms = [sym("n", "independent", "1", "0", prov="derived"), sym("fs", "constant", "Hz", "1000"),
         sym("fc", "constant", "Hz", "100"), sym("K", "auxiliary", "1", prov="derived"),
         sym("x_in", "input_signal", "1", prov="derived"), sym("s1", "state", "1", "0", prov="derived"),
         sym("y_out", "output_metric", "1", prov="derived")]
_sos.append(eq("eq_K", "algebraic_explicit", "K", "tan(pi * fc / fs)", _L))
for sec, zeta2, src, dst in ((1, "1.8477590650225735", "x_in", "s1"), (2, "0.7653668647301796", "s1", "y_out")):
    a0 = f"(1 + {zeta2} * K + K^2)"
    _sos.append(eq(f"eq_sos{sec}", "discrete_recurrence", f"{dst}[n]",
                   f"(K^2 / {a0}) * ({src}[n] + 2 * {src}[n-1] + {src}[n-2])"
                   f" - (2 * (K^2 - 1) / {a0}) * {dst}[n-1]"
                   f" - ((1 - {zeta2} * K + K^2) / {a0}) * {dst}[n-2]", _L))
TRACE3B = doc(
    "DESIGN", "ENGINEERING_CTRL", "Fourth-order Butterworth low-pass filter as two cascaded second-order sections.",
    _syms, _sos, indep="n",
    items=[claim("req_wb", "BUILDER_SOFTWARE_REQUIREMENT", "rust and python workbench",
                 "digital filter workbench in Rust and Python")],
    ledger=[asm(f"asm_{n}", n, "standard Butterworth design", "bilinear transform with prewarping")
            for n in ("n", "K", "x_in", "s1", "y_out", "eq_K", "eq_sos1", "eq_sos2")],
    overlay=dict(enabled=True, profiles=["interactive_workbench"], target_languages=["python", "rust"],
                 input_ports=["x_in"], output_ports=["y_out"], sweep_parameters=[], calibration_targets=[],
                 dataset_bindings=[], leaf_extensions=[], leaf_outputs=[]),
)

TRACE4_PROMPT = (
    "Test whether a standard continuous bulk quantum field theory in de Sitter spacetime with cosmological constant "
    "Lambda = 1.1056e-52 m^-2 can simultaneously saturate a finite holographic horizon information capacity "
    "(~10^122 bits) and derive the observed cosmic baryon-to-photon asymmetry eta_B ~ 6e-10 without introducing "
    "arbitrary UV cutoffs."
)
TRACE4 = doc(
    "POLAR", "QUANTUM_STATMECH", "De Sitter horizon information capacity versus continuum mode counting.",
    [sym("Lambda", "constant", "m^-2", "1.1056e-52"), sym("c_light", "constant", "m/s", "299792458", prov=_L),
     sym("G_N", "constant", "m^3/(kg*s^2)", "6.67430e-11", prov=_L),
     sym("hbar", "constant", "J*s", "1.054571817e-34", prov=_L),
     sym("R_dS", "output_metric", "m", prov="derived"), sym("l_P", "output_metric", "m", prov="derived"),
     sym("S_dS", "output_metric", "1", prov="derived"), sym("N_bits", "output_metric", "bits", prov="derived")],
    [eq("eq_R", "algebraic_explicit", "R_dS", "sqrt(3 / Lambda)", _L),
     eq("eq_lP", "algebraic_explicit", "l_P", "sqrt(hbar * G_N / c_light^3)", _L),
     eq("eq_S", "algebraic_explicit", "S_dS", "pi * R_dS^2 / l_P^2", _L),
     eq("eq_N", "algebraic_explicit", "N_bits", "S_dS / ln(2)", _L)],
    items=[claim("q_bits", "REQUESTED_QUANTITY", "N_bits", "finite holographic horizon information capacity",
                 prov="derived_from_user")],
    ledger=[asm(f"asm_{n}", n, "CODATA or standard GR relation", "standard physics")
            for n in ("c_light", "G_N", "hbar", "R_dS", "l_P", "S_dS", "N_bits", "eq_R", "eq_lP", "eq_S", "eq_N")],
)
TRACE4["clarification_needed"] = []

REPAIR_PATCH = dict(patch_version="invar.patch.v1",
                    operations=[dict(op="replace", collection="symbols", target_id="u", field="unit",
                                     value_json='"mM/s"')],
                    residual_clarification=[])

ALL = {
    "trace1": ("research", TRACE1_PROMPT, TRACE1),
    "trace2": ("research", TRACE2_PROMPT, TRACE2),
    "trace3a": ("builder", TRACE3A_PROMPT, TRACE3A),
    "trace3b": ("builder", TRACE3B_PROMPT, TRACE3B),
    "trace4": ("research", TRACE4_PROMPT, TRACE4),
}
