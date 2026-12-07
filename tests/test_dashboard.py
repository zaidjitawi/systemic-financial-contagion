"""Dashboard tests: every page renders through the router, and displayed KPIs equal the stored experiment outputs.

The expected values are computed here directly from results/*.json / *.csv (not from the dashboard's own helpers or
the shared headline macros), so a formatting or wiring error on the site fails the test.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
APP = str(ROOT / "dashboard" / "app.py")
VIEWS = sorted(p.stem for p in (ROOT / "dashboard" / "views").glob("*.py"))
needs_results = pytest.mark.skipif(not (RES / "e19_audit_supplement" / "summary.json").exists(),
                                   reason="pre-computed results not present")


def _js(rel: str) -> dict:
    return json.loads((RES / rel).read_text())


def _metrics(at: AppTest) -> dict[str, str]:
    return {m.label: m.value for m in at.metric}


def _page(view: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    if view != "overview":
        at.switch_page(f"views/{view}.py")
        at.run()
    return at


@needs_results
@pytest.mark.slow
@pytest.mark.parametrize("view", VIEWS)
def test_every_page_renders_without_errors(view):
    at = _page(view)
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


@needs_results
def test_overview_numbers_match_results():
    m = _metrics(_page("overview"))
    e01, e02, e04 = _js("e01_data/summary.json"), _js("e02_network_spectral/summary.json"), _js("e04_monte_carlo/summary.json")
    sc = pd.read_csv(RES / "e07_scenarios" / "scenarios.csv").set_index("scenario")
    t, g = e04["student_t"], e04["gaussian"]
    assert m["Big Six total assets · CAD bn"] == f"{e01['aggregate_total_assets_gross']:,.0f}"
    assert m["Shareholders' equity · CAD bn"] == f"{e01['aggregate_equity']:,.0f}"
    assert m["Interbank exposures · CAD bn"] == f"{e01['aggregate_interbank_within']:.1f}"
    assert m["Spectral radius ρ(M)"] == f"{e02['spectral_radius']:.3f}"
    assert m["ES 99% · Student-t · CAD bn"] == f"{t['CVaR_99']:,.0f} ± {t['CVaR_99_se']:.1f}"
    assert m["ES 99% · Gaussian · CAD bn"] == f"{g['CVaR_99']:,.0f} ± {g['CVaR_99_se']:.1f}"
    assert m["Crisis prob. · Student-t"] == f"{100 * t['crisis_prob']:.2f}%"
    assert m["Crisis prob. · severe recession"] == f"{100 * sc.loc['severe_recession', 'crisis_prob']:.1f}%"


@needs_results
def test_monte_carlo_numbers_match_results():
    m = _metrics(_page("monte_carlo"))
    t = _js("e04_monte_carlo/summary.json")["student_t"]  # default selection: Student-t, 99%
    assert m["Expected loss · CAD bn"] == f"{t['expected_loss']:,.1f} ± {t['expected_loss_se']:,.1f}"
    assert m["VaR 99% · CAD bn"] == f"{t['VaR_99']:,.0f}"
    assert m["Expected shortfall 99% · CAD bn"] == f"{t['CVaR_99']:,.0f} ± {t['CVaR_99_se']:,.1f}"
    assert m["Crisis probability"] == f"{100 * t['crisis_prob']:.2f}% ± {100 * t['crisis_prob_se']:.2f}"


@needs_results
def test_network_and_data_numbers_match_results():
    m = _metrics(_page("network_spectral"))
    e02 = _js("e02_network_spectral/summary.json")
    lo, hi = e02["rho_ensemble_range"]
    assert m["Spectral radius ρ(M)"] == f"{e02['spectral_radius']:.3f}"
    assert m[f"ρ(M) range · {len(e02['rho_ensemble_by_method'])} methods"] == f"{lo:.3f}–{hi:.3f}"
    assert m["Exposure concentration · HHI"] == f"{e02['system_metrics']['exposure_hhi']:.3f}"
    d = _metrics(_page("data_balance_sheets"))  # default bank: RBC
    bs = pd.read_csv(RES / "e01_data" / "canadian_balance_sheets.csv", index_col=0)
    t = _js("e04_monte_carlo/summary.json")["student_t"]
    assert d["Total assets · CAD bn"] == f"{bs.loc['RBC', 'total_assets']:,.0f}"
    assert d["Equity / total assets"] == f"{100 * bs.loc['RBC', 'equity_to_assets']:.2f}%"
    assert d["CET1 ratio (BCAR)"] == f"{100 * bs.loc['RBC', 'cet1_ratio_bcar']:.2f}%"
    assert d["PD · 1 year · Student-t"] == f"{100 * t['pd']['RBC']:.2f}%"


@needs_results
def test_capital_robustness_numbers_match_results():
    m = _metrics(_page("capital_allocation"))
    b = _js("e19_audit_supplement/summary.json")["blend_robustness"]
    assert m["Samples × confidence levels"] == f"{len(b['samples'])} × {len(b['alphas'])}"
    assert m["Max budget moved"] == f"{100 * b['blend_L1_share_vs_ref']['w0.5_all_alpha_all_samples_max']:.0f}%"
    assert m["Max regret of the reference blend"] == f"{b['regret_pct_blend_ref']['w0.5']['max']:.1f}%"
    assert m["Max regret of the tail corner"] == f"{b['regret_pct_corner_ref']['w0.5']['max']:.1f}%"


@needs_results
def test_simulator_default_run_is_the_documented_scenario():
    """The simulator opens on the severe-recession mean shift and its numbers satisfy the loss identity."""
    at = _page("contagion_simulator")
    assert not at.exception
    r = at.session_state["sim_result"]
    assert abs(r["systemic_loss"] - (r["shock_loss"] + r["fire_sale_loss"] + r["default_costs"])) < 1e-6 * max(1.0, r["systemic_loss"])
    assert _metrics(at)["Systemic loss · bn"] == f"{r['systemic_loss']:,.1f}"
    assert r["converged"]
