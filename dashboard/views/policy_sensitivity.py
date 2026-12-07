"""Policy, channel ablation and global sensitivity, with an economic interpretation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import charts as C  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import store as S  # noqa: E402
import streamlit as st  # noqa: E402
import ui  # noqa: E402

ui.page("Policy & sensitivity",
        "Stylised macroprudential instruments compared under identical severe-recession shocks, which contagion "
        "channels matter, and which parameters the results are most sensitive to.",
        ["HYPOTHETICAL", "SIMULATED", "CALIBRATED"], eyebrow="Capital & policy")

pol = S.csv("e14_policy/policy.csv")
ps = S.js("e14_policy/summary.json")
ab = S.csv("e10_ablation/ablation.csv")
s11 = S.js("e11_sensitivity/summary.json")
H = S.headline()
if pol is None:
    ui.missing("e14_policy")
    st.stop()

tab_pol, tab_ab, tab_sens, tab_int = st.tabs(["Policy instruments", "Channel ablation", "Global sensitivity", "Economic interpretation"])
with tab_pol:
    d = pol[pol.policy != "baseline"].copy()
    d["label"] = d.policy.str.replace("_", " ")
    d["EL_reduction"] = float(pol.loc[pol.policy == "baseline", "expected_loss"].iloc[0]) - d.expected_loss
    which = st.segmented_control("Measure", ["ES_reduction", "EL_reduction"], default="ES_reduction",
                                 format_func=lambda k: {"ES_reduction": "Reduction in ES 99%", "EL_reduction": "Reduction in mean loss"}[k],
                                 key="pol_measure") or "ES_reduction"
    d = d.sort_values(which)
    inst = list(dict.fromkeys(d.instrument))
    fig = go.Figure()
    for k, i in enumerate(inst):
        g = d[d.instrument == i]
        fig.add_trace(go.Bar(y=g.label, x=g[which], orientation="h", name=i, marker=dict(color=C.CATEGORICAL[k % 8]),
                             customdata=g[["resources_cad_bn"]], hovertemplate="%{y}<br>%{x:,.1f} bn<br>resources %{customdata[0]:.1f} bn<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=C.TEXT_2, dash="dot"))
    fig.update_layout(title=("Reduction in ES 99%" if which == "ES_reduction" else "Reduction in expected loss") +
                      " vs no policy (CAD bn; identical shocks)", xaxis_title="CAD bn (positive = less loss)",
                      yaxis=dict(categoryorder="array", categoryarray=list(d.label)), height=470)
    ui.chart(fig)
    st.caption(f"Capital-based instruments use the same resources (CAD {ps['budget_equivalent_cad_bn']:.1f} bn = 1 pp of RWA). "
               "Policies are stylised, not replicas of actual OSFI or Bank of Canada tools. Each policy is one simulation on "
               "common random numbers; no standard errors are stored for these differences.")
    st.dataframe(pol.set_index("policy"), width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.2f") for c in pol.columns if pol[c].dtype.kind == "f"})
    if ps and ps.get("exposure_limit_binding"):
        eb = pd.DataFrame(ps["exposure_limit_binding"]).T
        eb.columns = ["exposure rerouted (CAD bn, mean over test networks)", "max exposure / equity (mean)"]
        st.markdown("**Do exposure limits bind?**")
        st.dataframe(eb, width="stretch")
    if ps:
        st.caption(ps.get("note", ""))

with tab_ab:
    if ab is not None:
        a = ab.copy()
        a["label"] = a.variant.str.replace("_", " ")
        fig = go.Figure([go.Bar(y=a.label, x=a["CVaR_0.99"], orientation="h", name="ES 99%", marker=dict(color=C.SEQUENTIAL[10])),
                         go.Bar(y=a.label, x=a["expected_loss"], orientation="h", name="expected loss", marker=dict(color=C.SEQUENTIAL[4]))])
        fig.update_layout(barmode="group", title="Severe recession: losses with contagion channels switched on and off (CAD bn)",
                          yaxis=dict(autorange="reversed"), height=460, xaxis_title="CAD bn")
        ui.chart(fig)
        ui.callout("Fire sales are the amplifier",
                   f"Direct interbank contagion alone adds nothing over no contagion (ES {H.get('abdirectinterbankonlyES', '?')} vs "
                   f"{H.get('abnocontagionES', '?')} bn). Common-asset fire sales alone reach {H.get('abcommonassetsfiresalesonlyES', '?')} bn, "
                   f"close to the full multilayer model ({H.get('abcombinedmultilayerES', '?')}). Removing default costs from the full "
                   f"model lowers ES to {H.get('abcombinednodefaultcostsES', '?')} bn.")
        st.dataframe(ab.set_index("variant"), width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ab.columns if ab[c].dtype.kind == "f"})

with tab_sens:
    if s11:
        st.markdown(f"**Morris elementary effects**: {s11['n_runs']} model runs × {s11['S_per_run']:,} scenarios. μ* ranks "
                    "parameters by their overall influence; σ indicates non-linearity and interactions. Error bars show the "
                    "bootstrap interval of μ*.")
        c1, c2 = st.columns(2)
        for col, name, lab in [(c1, "CVaR_0.99", "ES 99% (CAD bn)"), (c2, "crisis_prob", "crisis probability")]:
            se = pd.DataFrame(s11[name]).set_index("index").sort_values("mu_star")
            fig = go.Figure(go.Bar(y=se.index.str.replace("_", " "), x=se.mu_star, orientation="h", marker=dict(color=C.CATEGORICAL[0]),
                                   error_x=dict(type="data", array=se.mu_star_conf, thickness=1.5, width=4, color=C.TEXT),
                                   customdata=se.sigma, hovertemplate="%{y}: μ* %{x:.3g}, σ %{customdata:.3g}<extra></extra>"))
            fig.update_layout(title=f"μ* for {lab}", height=400, xaxis_title="μ*")
            with col:
                ui.chart(fig)
        rng = pd.DataFrame({k: {"low": v[0], "base": v[1] if len(v) > 2 else None, "high": v[-1]} for k, v in s11["params"].items()}).T
        st.markdown("**Parameter ranges explored** (CALIBRATED ranges)")
        st.dataframe(rng, width="stretch")
        st.caption("Morris screening ranks parameters; it does not decompose variance. The recovery rate on defaulted "
                   "assets (α) and price impact dominate tail loss; volatility scaling and price impact dominate crisis "
                   "probability. This is why parameter uncertainty outweighs network uncertainty in the audit.")

with tab_int:
    ui.callout("1 · Liquidity and market-functioning tools act on the dominant channel",
               f"In this model, instruments that reduce forced selling or its price impact cut tail loss most. A 2%-of-assets "
               f"liquidity requirement lowers ES 99% by {H.get('polliquidityrequirement2pctTARed', '?')} bn, and stylised "
               f"market-stabilisation purchases by {H.get('polmarketstabilisationpurchasesRed', '?')} bn. Capital tools of "
               f"CAD {ps['budget_equivalent_cad_bn']:.1f} bn lower it by {H.get('poldsibsurchargesizeweightedRed', '?')}–"
               f"{H.get('polcvaroptimizedcapitalRed', '?')} bn. The comparison is not like-for-like: the model does not "
               f"price the liquidity requirement or the purchases, so their resources are recorded as zero.")
    ui.callout("2 · Capital works through default prevention, so its targeting matters",
               "Capital changes losses only by preventing defaults and fire sales (capital-neutrality proposition). A "
               "uniform 1 pp surcharge and a size-weighted surcharge perform about the same. ES-optimised targeting does "
               "somewhat better in the tail but concentrates capital (see Capital allocation).")
    ui.callout("3 · ELA and buffer releases do not reduce solvency losses here",
               f"Emergency liquidity is a loan: it changes no one's equity. In a solvency-driven scenario it barely moves "
               f"ES ({H.get('polemergencyliquidityassistanceRed', '?')} bn). A countercyclical buffer release lowers mean "
               f"loss but not tail loss ({H.get('polcountercyclicalbufferreleaseRed', '?')} bn ES change). Even in a pure "
               f"funding run, ELA leaves ES unchanged ({H.get('audLiqpurefundingrunbaselineES', '?')} vs "
               f"{H.get('audLiqpurefundingrunELAcashliabilityES', '?')} bn). In this engine a liquidity shortfall is "
               f"flagged but does not cause default. Liquidity-driven insolvency is a Version 2 extension.", kind="method")
    ui.callout("Not policy advice",
               "Instruments are stylised and costless in the model. The welfare cost of liquidity requirements and the "
               "moral hazard of market support are not modelled. Results are conditional on reconstructed exposures and "
               "calibrated price impact, the most influential and least observed parameter.", kind="caveat")
ui.footer()
