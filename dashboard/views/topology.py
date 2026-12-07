"""Topology experiments on SYNTHETIC systems: network shape, density, leverage and market illiquidity."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import charts as C  # noqa: E402
import numpy as np  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import store as S  # noqa: E402
import streamlit as st  # noqa: E402
import ui  # noqa: E402

ui.page("Topology experiments",
        "Does the shape of the interbank network matter? Eight topologies with matched balance sheets, a density sweep "
        "and a leverage × market-illiquidity phase diagram, on generated (synthetic) systems.",
        ["SYNTHETIC", "SIMULATED", "CALIBRATED"], eyebrow="Contagion & risk")

topo = S.csv("e09_topology/topology.csv")
dens = S.csv("e09_topology/density_phase.csv")
lev = S.csv("e09_topology/leverage_illiquidity.csv")
H = S.headline()
if topo is None:
    ui.missing("e09_topology")
    st.stop()

ui.callout("These are not Canadian banks",
           f"The synthetic systems are deliberately fragile: ρ(M) &gt; 1 in every run (minimum {H.get('topoSpecRadMin', '?')}), "
           f"against {H.get('rho', '?')} for the reconstructed Big Six. Results here describe the mechanics of the model, "
           "not the Canadian system. The robust-yet-fragile hypothesis cannot be tested on systems that are fragile "
           "everywhere.", kind="caveat")
ui.kpis([
    ("Topologies compared", H.get("topoNTop", "–"), ", ".join(t.replace("_", " ") for t in topo.topology.unique())),
    ("Max spread in default share across topologies", f"{H.get('topoSpreadMax8', '–')} / {H.get('topoSpreadMax20', '–')} pp",
     "At 8% / 20% interbank share of assets, maximised over shock sizes."),
    ("Density effect on default share (Spearman range)", f"{H.get('topoDensRhoLo', '–')} to {H.get('topoDensRhoHi', '–')}",
     f"Across {H.get('topoDensNRuns', '–')} shock levels; smallest p-value {H.get('topoDensPMin', '–')}: no detectable effect."),
    ("Default share: equity ratio 9% → 3%", f"{H.get('topoLev90Imp1p0', '–')}% → {H.get('topoLev30Imp1p0', '–')}%",
     "Mean default share at price-impact scale 1, from the best- to the worst-capitalised synthetic system."),
])

tab_top, tab_dens, tab_lev = st.tabs(["Topology comparison", "Density phase diagram", "Leverage × illiquidity"])
with tab_top:
    c1, c2 = st.columns([1, 2])
    shares = sorted(topo.interbank_share.unique())
    share = c1.segmented_control("Interbank assets / total assets", shares, default=shares[0], format_func=lambda x: f"{x:.0%}",
                                 key="topo_share") or shares[0]
    MET = {"default_share": "Default share", "crisis_prob": "Crisis probability", "ES_99": "ES 99%"}
    metric = c2.segmented_control("Metric", list(MET), default="default_share", format_func=MET.get, key="topo_metric") or "default_share"
    g = topo[topo.interbank_share == share]
    agg = g.groupby(["topology", "shock"])[metric].agg(["mean", "std", "count"]).reset_index()
    fig = go.Figure()
    for k, (tname, d) in enumerate(agg.groupby("topology")):
        ci = 1.96 * d["std"].fillna(0) / np.sqrt(d["count"])
        fig.add_trace(go.Scatter(x=100 * d.shock, y=d["mean"], mode="lines+markers", name=tname.replace("_", " "),
                                 line=dict(color=C.CATEGORICAL[k % 8], width=2), marker=dict(size=7),
                                 error_y=dict(type="data", array=ci, thickness=1, width=3)))
    fig.update_layout(title=f"{MET[metric]} by topology (mean over seeds, 95% interval)", xaxis_title="initial shock (% of assets)",
                      yaxis_title=MET[metric], height=460)
    ui.chart(fig)
    st.caption("The lines almost coincide: with matched balance sheets, topology changes outcomes by at most a few "
               "percentage points. Intervals are across random seeds (computed for display from topology.csv).")

with tab_dens:
    if dens is not None:
        p = dens.groupby(["density", "shock"]).default_share.mean().unstack()
        fig = C.heatmap(100 * p.to_numpy(), [f"{100 * x:g}%" for x in p.columns], [f"{x:g}" for x in p.index],
                        "Default share (%) by link density (rows) and shock size (columns)", ".0f", "%",
                        hover="density %{y}, shock %{x}: %{z:.1f}%")
        fig.update_layout(yaxis=dict(autorange=True))
        ui.chart(fig, height=460)
        st.caption("Each column changes from left to right with the shock, but hardly at all from top to bottom with "
                   "density.")

with tab_lev:
    if lev is not None:
        p = lev.groupby(["equity_ratio", "impact_scale"]).default_share.mean().unstack()
        fig = C.heatmap(100 * p.to_numpy(), [f"{x:g}" for x in p.columns], [f"{100 * x:.1f}%" for x in p.index],
                        "Default share (%) by mean equity ratio (rows) and price-impact scale (columns)", ".0f", "%",
                        hover="equity ratio %{y}, impact ×%{x}: %{z:.1f}%")
        fig.update_layout(yaxis=dict(autorange=True))
        ui.chart(fig, height=460)
        st.caption("Leverage and market illiquidity interact: thin equity combined with high price impact produces "
                   "near-complete default. This is the phase diagram behind the fire-sale finding.")
ui.raw(S.js("e09_topology/summary.json"), "Raw topology output (JSON)")
ui.footer()
