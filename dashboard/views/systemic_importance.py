"""Systemic importance: simulated single-bank shocks across the reconstruction ensemble, and what predicts impact."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import charts as C  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import store as S  # noqa: E402
import streamlit as st  # noqa: E402
import ui  # noqa: E402

ui.page("Systemic importance",
        "What happens to the system when one bank is hit hard enough to exhaust its equity? Repeated on every "
        "reconstructed network, then compared with standard centrality measures.",
        ["SIMULATED", "RECONSTRUCTED", "SYNTHETIC"], eyebrow="Contagion & risk")

imp = S.csv("e06_importance/importance_all_members.csv")
s = S.js("e06_importance/summary.json")
if imp is None or s is None:
    ui.missing("e06_importance")
    st.stop()

METRICS = {"systemic_loss": "Systemic loss (CAD bn)", "amplification": "Amplification (systemic loss / direct shock)",
           "secondary_defaults": "Secondary defaults", "external_creditor_loss": "Loss to outside creditors (CAD bn)",
           "fire_sale_loss": "Fire-sale loss (CAD bn)"}
c1, c2 = st.columns([1, 2])
kind = c1.segmented_control("Shock type", sorted(imp.kind.unique()), default=sorted(imp.kind.unique())[0], key="imp_kind") \
    or sorted(imp.kind.unique())[0]
metric = c2.segmented_control("Metric", list(METRICS), default="systemic_loss", format_func=lambda k: METRICS[k].split(" (")[0],
                              key="imp_metric") or "systemic_loss"
g = imp[imp.kind == kind]
order = g.groupby("bank")[metric].mean().sort_values(ascending=False).index.tolist()
fig = go.Figure()
for b in order:
    d = g[g.bank == b]
    fig.add_trace(go.Box(y=d[metric], name=b, boxpoints="all", jitter=0.35, pointpos=0, marker=dict(color=C.bank_color(b), size=6),
                         line=dict(color=C.bank_color(b)), fillcolor="rgba(0,0,0,0)",
                         hovertemplate=b + ": %{y:,.2f}<extra></extra>"))
fig.update_layout(title=f"{METRICS[metric]} when each bank is shocked · {g.member.nunique()} reconstructed networks",
                  yaxis_title=METRICS[metric], showlegend=False, height=440)
ui.chart(fig)
st.caption("Each point is one reconstructed network. A narrow spread means the result does not depend on the unobserved "
           "bilateral exposures.")

c1, c2 = st.columns(2)
with c1:
    rc = pd.DataFrame(s["rank_correlations_with_simulated_impact"]).T.sort_values("spearman")
    fig = go.Figure(go.Bar(y=rc.index.str.replace("_", " "), x=rc.spearman, orientation="h",
                           marker=dict(color=[C.DIVERGING_POS if v < 0 else C.CATEGORICAL[0] for v in rc.spearman]),
                           hovertemplate="%{y}: Spearman %{x:.2f}<extra></extra>"))
    fig.update_layout(title="Rank correlation of each indicator with simulated impact", xaxis=dict(range=[-1, 1], title="Spearman ρ"),
                      height=380)
    ui.chart(fig)
    st.markdown(ui.badge("LOW POWER") + " With n = 6 banks, a Spearman correlation needs to be about 0.89 to reach the "
                "5% level. These are descriptive, not tests.")
with c2:
    rk = pd.DataFrame(s["rank_distribution_across_ensemble"]).set_index("index")
    st.markdown("**Impact rank across the ensemble** (1 = most systemic)")
    st.dataframe(rk, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.1f") for c in rk.columns})
    st.caption(s.get("caveat", ""))

syn = s.get("synthetic_n50")
if syn:
    st.subheader("Does size predict impact? A 50-institution synthetic system")
    t = pd.DataFrame(syn["table"])
    fig = go.Figure(go.Scatter(x=t.total_assets, y=t.systemic_loss, mode="markers", marker=dict(size=9, color=C.CATEGORICAL[0],
                               line=dict(color="white", width=1)), text=t.bank,
                               hovertemplate="%{text}<br>assets %{x:,.0f}<br>systemic loss %{y:,.1f}<extra></extra>"))
    fig.update_layout(title="SYNTHETIC: systemic loss vs total assets of the shocked institution", xaxis_title="total assets",
                      yaxis_title="systemic loss", height=400)
    ui.chart(fig)
    k = [("Spearman: total assets", f"{syn['spearman_total_assets']['rho']:.2f}", f"p = {syn['spearman_total_assets']['p']:.1e}"),
         ("Spearman: PageRank", f"{syn['spearman_pagerank']['rho']:.2f}", f"p = {syn['spearman_pagerank']['p']:.1e}"),
         ("Spearman: DebtRank", f"{syn['spearman_debtrank']['rho']:.2f}", f"p = {syn['spearman_debtrank']['p']:.1e}"),
         ("Spearman: spectral", f"{syn['spearman_spectral']['rho']:.2f}", f"p = {syn['spearman_spectral']['p']:.2f}")]
    ui.kpis(k)
    st.caption("SYNTHETIC institutions (not Canadian banks). Size is the strongest single predictor here; the spectral "
               "measure is not significant at 5%.")
ui.raw(s, "Raw systemic-importance output (JSON)")
ui.footer()
