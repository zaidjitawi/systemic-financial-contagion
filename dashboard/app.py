"""Systemic Contagion Lab - research dashboard router.

Run from the project root:
    .venv/bin/python -m streamlit run dashboard/app.py

Every page reads pre-computed results from results/ (see results/manifest.json); only the contagion simulator
runs the model live, and only when its button is pressed.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import streamlit as st  # noqa: E402

st.set_page_config(page_title="Systemic Contagion Lab", page_icon=":material/hub:", layout="wide",
                   initial_sidebar_state="auto")

st.logo(str(HERE / "assets" / "logo.svg"), size="large")
V = HERE / "views"
pages = {
    "Overview": [
        st.Page(V / "overview.py", title="Executive overview", icon=":material/dashboard:", default=True),
        st.Page(V / "guided_tour.py", title="Guided demonstration", icon=":material/tour:"),
    ],
    "Data & network": [
        st.Page(V / "data_balance_sheets.py", title="Data & balance sheets", icon=":material/account_balance:"),
        st.Page(V / "network_spectral.py", title="Network & spectral stability", icon=":material/hub:"),
    ],
    "Contagion & risk": [
        st.Page(V / "contagion_simulator.py", title="Contagion simulator", icon=":material/bolt:"),
        st.Page(V / "monte_carlo.py", title="Monte Carlo risk", icon=":material/stacked_line_chart:"),
        st.Page(V / "stress_testing.py", title="Stress testing & history", icon=":material/thunderstorm:"),
        st.Page(V / "systemic_importance.py", title="Systemic importance", icon=":material/leaderboard:"),
        st.Page(V / "topology.py", title="Topology experiments", icon=":material/scatter_plot:"),
    ],
    "Capital & policy": [
        st.Page(V / "capital_allocation.py", title="Capital allocation", icon=":material/savings:"),
        st.Page(V / "policy_sensitivity.py", title="Policy & sensitivity", icon=":material/policy:"),
    ],
    "Validation & documentation": [
        st.Page(V / "validation_audit.py", title="Model validation & audit", icon=":material/verified:"),
        st.Page(V / "methodology.py", title="Methodology & limitations", icon=":material/menu_book:"),
        st.Page(V / "reports.py", title="Reports & downloads", icon=":material/download:"),
    ],
}
nav = st.navigation(pages, position="sidebar", expanded=True)
try:
    nav.run()
except Exception as exc:  # st.stop()/reruns derive from BaseException and pass through untouched
    import logging
    import traceback

    logging.getLogger("dashboard").error("page %s failed:\n%s", nav.title, traceback.format_exc())
    st.error(f"This page could not be displayed ({type(exc).__name__}). The other pages are unaffected. "
             "If you are running locally, the terminal shows the full traceback; a missing results file can be "
             "regenerated with `python scripts/run_experiments.py --mode standard`.", icon=":material/error:")
