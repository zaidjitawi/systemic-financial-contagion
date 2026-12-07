"""UI kit for the dashboard: page chrome, data-status badges, KPI cards, call-outs, plotly theme.

Every page calls :func:`page` first. Data-status labels are part of the content, not decoration:
each figure, KPI and table is tagged with what kind of number it is.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

import plotly.graph_objects as go
import plotly.io as pio
import store
import streamlit as st

from systemic_risk.visualization.style import CATEGORICAL, GRID, SEQUENTIAL, TEXT, TEXT_2

# --------------------------------------------------------------------------------------------- data status
# Each label has a fixed colour, a symbol and a one-line definition: identity is never carried by colour alone.
STATUS: dict[str, tuple[str, str, str]] = {
    "OBSERVED": ("green", "●", "Public data as reported (OSFI returns, Bank of Canada / Statistics Canada series)."),
    "RECONSTRUCTED": ("violet", "◆", "Bilateral interbank exposures inferred from observed totals (maximum entropy and "
                                     "an ensemble of alternatives). Not observed."),
    "CALIBRATED": ("yellow", "◐", "Model parameters set from data moments or literature ranges (e.g. recovery rates, "
                                  "price impact, shock volatilities)."),
    "HYPOTHETICAL": ("orange", "▲", "User- or analyst-specified scenarios, budgets and policies. Not forecasts."),
    "SIMULATED": ("blue", "∿", "Model output from Monte Carlo or deterministic runs. Not a real-world prediction."),
    "SYNTHETIC": ("gray", "○", "Generated test systems (not Canadian banks), used for topology and scaling experiments."),
    "ILLUSTRATIVE": ("primary", "◇", "Computed live in your browser session from the same engine and calibration, on a "
                                    "single scenario or a small sample. A demonstration, not a research result: the "
                                    "research numbers are the precomputed experiments shown elsewhere."),
}
CERT: dict[str, tuple[str, str]] = {
    "CERTIFIED": ("green", "Solver optimality or an identity verified numerically (see Validation)."),
    "DIAGNOSTIC": ("gray", "Reported for transparency; not used for substantive conclusions."),
    "LOCAL": ("orange", "Local optimiser - no global optimality claimed."),
    "LOW POWER": ("orange", "Too few observations for statistical inference; descriptive only."),
}

DISCLAIMER = ("Independent research project and hypothetical consulting engagement. Not affiliated with, endorsed by, or "
              "based on confidential information from any bank, OSFI or the Bank of Canada. Balance sheets are public OSFI "
              "returns; bilateral interbank exposures are reconstructed, not observed; stress scenarios are hypothetical; "
              "simulated probabilities are model outputs, not forecasts.")


def badge(label: str) -> str:
    """Markdown badge for a data-status or certification label."""
    if label in STATUS:
        color, sym, _ = STATUS[label]
        return f":{color}-badge[{sym} {label}]"
    color = CERT.get(label, ("gray", ""))[0]
    return f":{color}-badge[{label}]"


def badges(labels: Iterable[str]) -> str:
    return " ".join(badge(x) for x in labels)


# --------------------------------------------------------------------------------------------- plotly theme
FONT = "Inter, Helvetica Neue, Helvetica, Arial, sans-serif"
pio.templates["research"] = go.layout.Template(layout=dict(
    font=dict(family=FONT, size=13, color=TEXT),
    colorway=CATEGORICAL, plot_bgcolor="white", paper_bgcolor="white",
    title=dict(x=0, xanchor="left", font=dict(size=15, color=TEXT)),
    xaxis=dict(gridcolor=GRID, zeroline=False, linecolor="#c4c9d1", ticks="outside", tickcolor="#c4c9d1",
               title=dict(font=dict(color=TEXT_2, size=12))),
    yaxis=dict(gridcolor=GRID, zeroline=False, linecolor="#c4c9d1", title=dict(font=dict(color=TEXT_2, size=12))),
    hovermode="closest", hoverlabel=dict(bgcolor="white", bordercolor="#c4c9d1", font=dict(family=FONT, size=12, color=TEXT)),
    margin=dict(l=10, r=10, t=48, b=10), legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=-0.18, x=0),
    coloraxis=dict(colorbar=dict(thickness=12, outlinewidth=0)),
))
pio.templates.default = "research"
SEQ_SCALE = [[i / (len(SEQUENTIAL) - 1), c] for i, c in enumerate(SEQUENTIAL)]
SEQ_SCALE_0 = [[0.0, "#f7f9fc"]] + [[0.08 + 0.92 * i / (len(SEQUENTIAL) - 1), c] for i, c in enumerate(SEQUENTIAL)]
PLOT_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
               "toImageButtonOptions": {"format": "png", "scale": 2}}


def chart(fig: go.Figure, height: int | None = None, key: str | None = None) -> None:
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG, key=key)


# --------------------------------------------------------------------------------------------- CSS
_CSS = """
<style>
/* page width + rhythm */
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1380px;}
h1, h2, h3 {letter-spacing: -0.01em;}
h2 {margin-top: 1.4rem;}
/* KPI cards */
[data-testid="stMetric"] {background: #ffffff; border: 1px solid #dfe3ea; border-radius: 8px; padding: 14px 16px 12px 16px;
  box-shadow: 0 1px 2px rgba(16, 30, 54, 0.04);}
[data-testid="stMetricLabel"] p {font-size: 0.80rem; color: #4d5562; font-weight: 500; line-height: 1.25;}
[data-testid="stMetricValue"] {color: #0f1e33; font-variant-numeric: tabular-nums;}
[data-testid="stMetricDelta"] {font-size: 0.78rem;}
/* tables */
[data-testid="stDataFrame"], [data-testid="stTable"] {font-variant-numeric: tabular-nums;}
/* page header */
.rp-eyebrow {font-size: 0.74rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; color: #1d4e89;
  margin-bottom: -0.2rem;}
.rp-sub {color: #4d5562; font-size: 1.0rem; margin-top: -0.4rem; max-width: 980px;}
/* call-outs */
.rp-callout {border: 1px solid #dfe3ea; border-left: 4px solid #1d4e89; border-radius: 6px; padding: 12px 16px;
  background: #f8fafc; margin: 6px 0 14px 0;}
.rp-callout.caveat {border-left-color: #b45d09; background: #fffaf3;}
.rp-callout.method {border-left-color: #5f6670; background: #f7f7f8;}
.rp-callout.negative {border-left-color: #b42828; background: #fdf6f6;}
.rp-callout .rp-title {font-weight: 650; font-size: 0.86rem; letter-spacing: 0.02em; margin-bottom: 4px; color: #0f1e33;}
.rp-callout .rp-body {font-size: 0.92rem; color: #2b313b; line-height: 1.5;}
.rp-callout .rp-body ul {margin: 0.2rem 0 0 1.1rem; padding: 0;}
/* footer */
.rp-footer {color: #6b7280; font-size: 0.78rem; border-top: 1px solid #e6e9ef; margin-top: 2.5rem; padding-top: 0.8rem;}
/* sidebar logo */
[data-testid="stSidebarHeader"] img, [data-testid="stLogo"] {height: 2.6rem; max-width: 100%;}
/* sidebar brand */
.rp-brand {font-weight: 700; font-size: 1.02rem; color: #ffffff; letter-spacing: 0.01em; line-height: 1.25;}
.rp-brand-sub {font-size: 0.74rem; color: #9fb0c8; margin-top: 2px;}
/* step indicator for the guided tour */
.rp-steps {display: flex; gap: 6px; margin: 4px 0 14px 0;}
.rp-step {flex: 1; height: 4px; border-radius: 2px; background: #dfe3ea;}
.rp-step.done {background: #1d4e89;}
/* narrow screens (phones, small tablets): Streamlit stacks columns below 640 px; tighten the chrome */
@media (max-width: 640px) {
  .block-container {padding-left: 0.9rem; padding-right: 0.9rem; padding-top: 1.2rem;}
  h1 {font-size: 1.6rem !important;}
  .rp-sub {font-size: 0.92rem;}
  [data-testid="stMetric"] {padding: 10px 12px 8px 12px;}
  [data-testid="stMetricValue"] {font-size: 1.5rem;}
  .rp-callout {padding: 10px 12px;}
  .rp-footer {font-size: 0.72rem;}
}
</style>
"""


def css() -> None:
    st.html(_CSS)


# --------------------------------------------------------------------------------------------- page chrome
def page(title: str, subtitle: str, status: Iterable[str], eyebrow: str = "") -> None:
    """Standard page header: eyebrow, title, one-line purpose, data-status badges."""
    try:
        st.set_page_config(page_title=f"{title} · Systemic Contagion Research", page_icon=":material/hub:", layout="wide")
    except Exception:  # pragma: no cover - already configured by the router
        pass
    css()
    if eyebrow:
        st.html(f'<div class="rp-eyebrow">{eyebrow}</div>')
    st.title(title)
    st.html(f'<div class="rp-sub">{subtitle}</div>')
    st.markdown("Data status: " + badges(status))


def sidebar_brand() -> None:
    with st.sidebar:
        st.html('<div class="rp-brand">Systemic Contagion Lab</div>'
                '<div class="rp-brand-sub">Canadian Big Six · network, contagion &amp; capital research</div>')


def footer() -> None:
    m = store.manifest()
    run = f"Results mode <b>{m.get('mode', '?')}</b> · {len(m.get('experiments', {}))} experiments in manifest" if m else ""
    st.html(f'<div class="rp-footer">{DISCLAIMER}<br>{run} · research numbers are read from the precomputed '
            f'<code>results/</code>, nothing is typed in by hand; interactive runs are computed live and labelled '
            f'ILLUSTRATIVE.</div>')


def illustrative_note(what: str) -> None:
    """Banner that separates a live, small interactive run from the precomputed research experiments."""
    callout("Interactive illustration, not a research result",
            f"{what} It runs the validated engine live in your session. The research results (seeded, "
            "standard-mode experiments listed in the run manifest) are precomputed and shown on the other pages; "
            "this page never triggers them.", kind="method")


def callout(title: str, body: str, kind: str = "finding") -> None:
    """kind: finding | caveat | method | negative. Body is markdown-light HTML."""
    st.html(f'<div class="rp-callout {kind}"><div class="rp-title">{title}</div><div class="rp-body">{body}</div></div>')


def kpi(col, label: str, value: str, help: str | None = None, delta: str | None = None,
        delta_color: str = "off") -> None:
    col.metric(label, value, delta=delta, delta_color=delta_color, help=help, border=False)


def kpis(items: list[tuple[str, str, str | None]], cols: int | None = None) -> None:
    """Row of KPI cards: [(label, value, help), ...]."""
    c = st.columns(cols or len(items))
    for i, (label, value, h) in enumerate(items):
        kpi(c[i % len(c)], label, value, h)


def raw(obj: Any, label: str = "Raw technical output (JSON)") -> None:
    with st.expander(label, expanded=False):
        if isinstance(obj, (dict, list)):
            st.json(json.loads(json.dumps(obj, default=str)), expanded=1)
        else:
            st.write(obj)


def status_legend(compact: bool = False) -> None:
    if compact:
        st.markdown(" ".join(badge(k) for k in STATUS))
        return
    for k, (_, _, desc) in STATUS.items():
        st.markdown(f"{badge(k)} &nbsp; {desc}")


def missing(what: str) -> None:
    st.warning(f"{what} not found in `results/`. Run `python scripts/run_experiments.py --mode standard` first.",
               icon=":material/database_off:")


# --------------------------------------------------------------------------------------------- number formatting
def bn(x: float, d: int = 0) -> str:
    return f"{x:,.{d}f}"


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def bank_names() -> list[str]:
    return ["RBC", "TD", "BMO", "BNS", "CIBC", "NBC"]


BANK_LONG = {"RBC": "Royal Bank of Canada", "TD": "Toronto-Dominion Bank", "BMO": "Bank of Montreal",
             "BNS": "Bank of Nova Scotia", "CIBC": "Canadian Imperial Bank of Commerce", "NBC": "National Bank of Canada"}


def link(page_path: str, label: str, icon: str | None = None) -> None:
    """st.page_link that degrades to plain text when a page runs outside the router (e.g. AppTest on one file)."""
    try:
        st.page_link(page_path, label=label, icon=icon)
    except Exception:
        st.markdown(f"→ {label}")
