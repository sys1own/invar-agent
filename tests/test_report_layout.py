"""The certified quantities lead the report; the fixed-step sandbox table is labelled as raw telemetry."""
from __future__ import annotations

from invar_agent.research.reporter import lead_with_certified_findings

REPORT = (
    "# Quantitative Research Report: t\n\n**Hypothesis:** h\n\n"
    "## 1. Executive Summary & Observed Numerical Findings (Unverified)\n\n| Metric | Value |\n| c | 0.1 |\n\n"
    "## 2. Epistemic Feasibility & Governing Modeling Regime\n\n- x\n"
)
CERTIFICATE = "## Computation Certificate (Compute-Only)\n\n| `h_final` | 4.79272 |\n"


def test_certified_values_come_before_the_raw_sandbox_table() -> None:
    out = lead_with_certified_findings(REPORT, CERTIFICATE, True)
    assert out.index("Certified Numerical Findings") < out.index("h_final") < out.index("Sandbox telemetry") < out.index("| c | 0.1 |")
    assert "Executive Summary" in out and "Observed Numerical Findings" not in out
    assert out.count("## 2. Epistemic Feasibility") == 1


def test_without_certified_quantities_the_report_is_unchanged_with_the_certificate_appended() -> None:
    assert lead_with_certified_findings(REPORT, CERTIFICATE, False) == REPORT + "\n\n" + CERTIFICATE


def test_equilibrium_stability_and_search_scope_are_in_the_report(monkeypatch) -> None:
    from types import SimpleNamespace

    from invar_agent.research import epistemic
    from invar_agent.research.report import render_meaningfulness_certificate

    root = SimpleNamespace(name="x[equilibrium 1]", value=0.274, lo=0.274, hi=0.274, epsilon_total=1e-13, unit="1", method="FIXED_POINT_KRAWCZYK",
                           expression="stability certified; midpoint eigenvalues -0.49+0i; further equilibria are not excluded")
    certificate = SimpleNamespace(schema_version="computation_no_claim.v1", epistemic_verdict="COMPUTED_NO_CLAIM", blake3_receipt="r",
                                  quantities=(root,), fidelity_audits={}, boundary=None)
    monkeypatch.setattr(epistemic, "parse_run_certificate", lambda raw: certificate)
    text = render_meaningfulness_certificate(certificate)
    assert "stability certified" in text and "further equilibria are not excluded" in text
