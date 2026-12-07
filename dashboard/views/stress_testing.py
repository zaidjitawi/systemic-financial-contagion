"""Stress testing & history: scenario results with standard errors, scenario design, historical windows, macro mapping."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import charts as C  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import store as S  # noqa: E402
import streamlit as st  # noqa: E402
import ui  # noqa: E402

ui.page("Stress testing & history",
        "Ten macro-financial stress scenarios run through the full model, and a check of the model against four "
        "historical windows. Scenarios are hypothetical unless labelled estimated.",
        ["HYPOTHETICAL", "OBSERVED", "CALIBRATED", "SIMULATED"], eyebrow="Contagion & risk")

sc = S.csv("e07_scenarios/scenarios.csv")
s7 = S.js("e07_scenarios/summary.json")
H = S.headline()
if sc is None or s7 is None:
    ui.missing("e07_scenarios")
    st.stop()
sc["label"] = sc.scenario.str.replace("_", " ")

tab_res, tab_design, tab_hist, tab_econ = st.tabs(["Scenario results", "Scenario design", "Historical windows",
                                                   "Macro-to-asset mapping"])
with tab_res:
    METRICS = {"ES_99": ("Expected shortfall 99% (CAD bn)", "ES_99_se", 1), "crisis_prob": ("Crisis probability (%)", "crisis_prob_se", 100),
               "expected_loss": ("Expected systemic loss (CAD bn)", None, 1), "expected_defaults": ("Expected number of defaults", None, 1),
               "fire_sale_loss": ("Expected fire-sale loss (CAD bn)", None, 1), "external_loss": ("Expected loss to outside creditors (CAD bn)", None, 1)}
    metric = st.segmented_control("Metric", list(METRICS), default="ES_99", format_func=lambda k: METRICS[k][0].split(" (")[0],
                                  key="sc_metric") or "ES_99"
    lab, se_col, mult = METRICS[metric]
    d = sc.sort_values(metric)
    colors = [C.CATEGORICAL[1] if k == "estimated" else C.CATEGORICAL[0] for k in d.kind]
    fig = go.Figure(go.Bar(y=d.label, x=d[metric] * mult, orientation="h", marker=dict(color=colors, line=dict(color="white", width=1)),
                           error_x=dict(type="data", array=1.96 * d[se_col] * mult, thickness=1.5, width=4, color=C.TEXT) if se_col else None,
                           customdata=d[["kind", "description"]], hovertemplate="<b>%{y}</b> (%{customdata[0]})<br>%{x:,.2f}<br>"
                           "%{customdata[1]}<extra></extra>"))
    fig.update_layout(title=lab + (" · error bars ±1.96 MC standard errors" if se_col else ""), height=470, showlegend=False,
                      xaxis_title=lab)
    ui.chart(fig)
    st.caption("Blue bars: HYPOTHETICAL scenarios. Orange bar: the scenario ESTIMATED from a VAR (var_severe_estimated). "
               "Every scenario uses identical random numbers, so differences between scenarios are not Monte Carlo noise.")
    st.dataframe(sc.drop(columns=["label"]).set_index("scenario"), width="stretch",
                 column_config={"description": st.column_config.TextColumn(width="large"),
                                **{c: st.column_config.NumberColumn(format="%.3f") for c in sc.columns if sc[c].dtype.kind == "f"}})

with tab_design:
    dec = s7["decomposition"]
    shift = pd.DataFrame({k.replace("_", " "): v["total"] for k, v in dec.items()}).T * 100
    ui.chart(C.heatmap(shift.to_numpy(), list(shift.columns.str.replace("_", " ")), list(shift.index),
                       "Annual mean log-return shift by asset class (%), estimated mapping + hypothetical overlay", ".1f", "%",
                       diverging=True, hover="%{y} · %{x}: %{z:.2f}%"), height=470)
    macro = pd.DataFrame({k.replace("_", " "): v["macro"] for k, v in dec.items()}).T
    eng = pd.DataFrame({k.replace("_", " "): {"volatility multiplier": v["vol_mult"],
                                              **{f"override: {a}": b for a, b in v["engine_overrides"].items()}} for k, v in dec.items()}).T
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("**Macro inputs** (changes over the horizon; HYPOTHETICAL)")
        st.dataframe(macro, width="stretch")
    with c2:
        st.markdown("**Volatility scaling and mechanism overrides**")
        st.dataframe(eng, width="stretch")
    ui.callout("How a scenario becomes a shock",
               "<ol><li>Macro paths are mapped to asset-class mean shifts with an estimated satellite model "
               "(Macro-to-asset mapping tab).</li>"
               "<li>A hypothetical overlay adds losses outside the historical range, such as mortgage losses in the "
               "housing crash.</li>"
               "<li>Volatility is scaled up.</li>"
               "<li>Some scenarios also stress market liquidity or funding.</li></ol>", kind="method")

with tab_hist:
    h = S.csv("e08_historical/historical.csv")
    hd = S.csv("e18_audit/historical_diagnosis.csv")
    if h is not None:
        h["label"] = h.window.str.replace("_", " ")
        fig = go.Figure([
            go.Bar(x=h.label, y=h.model_mean_equity_loss_pct, name="model: mean equity loss (%)", marker=dict(color=C.CATEGORICAL[0])),
            go.Bar(x=h.label, y=-h.realised_mean_equity_log_return_pct, name="realised: market equity decline (%)",
                   marker=dict(color=C.CATEGORICAL[1]))])
        fig.update_layout(barmode="group", title="Model equity loss vs realised market-equity decline (%, positive = loss)",
                          yaxis_title="%", height=400)
        ui.chart(fig)
        k1 = st.columns(len(h))
        for i, r in h.iterrows():
            k1[i].metric(r.label, f"{100 * r.model_prob_any_default:.1f}%",
                         help=f"Model P(at least one default) in the window; observed defaults: {int(r.observed_defaults)}. "
                              f"{'Historical reconstruction (in the estimation sample)' if r.kind.startswith('historical') else 'Pseudo-out-of-sample (model estimated on data to 2019)'}.")
        st.caption("Values above: model probability of at least one default per window. No Big Six bank defaulted in any "
                   "window.")
    if hd is not None:
        hd["label"] = hd.window.str.replace("_", " ")
        fig = go.Figure()
        cols = [("model_stochastic_pct", "model (predicted asset return, stochastic)", 0),
                ("model_deterministic_no_fire_sales_pct", "model without fire sales (deterministic)", 4),
                ("oracle_stochastic_pct", "oracle: REALISED asset return fed in", 2),
                ("naive_equity_loss_from_realised_pct", "naive book-equity loss from realised return", 6)]
        for c, lab, k in cols:
            fig.add_trace(go.Bar(x=hd.label, y=hd[c], name=lab, marker=dict(color=C.CATEGORICAL[k])))
        fig.update_layout(barmode="group", title="Where does the historical error come from? (equity loss, %)", yaxis_title="%",
                          height=420)
        ui.chart(fig)
        ui.callout("Diagnosis",
                   "<ul><li>The <b>oracle</b> rows replace the macro mapping with the realised bank asset return. They "
                   "diagnose the source of the error and are not forecasts.</li>"
                   "<li>Part of the over-prediction in 2008–09 and 2020 comes from the macro-to-asset mapping, and part "
                   "from the engine's amplification (fire sales).</li>"
                   "<li>Four windows with no defaults cannot validate tail probabilities, and the model is not claimed "
                   "to be validated on them.</li></ul>", kind="caveat")
        hc = S.csv("e18_audit/historical_prediction_contributions_pp.csv", index_col=0)
        if hc is not None:
            fig = go.Figure()
            for k, c in enumerate(hc.columns):
                fig.add_trace(go.Bar(y=hc.index.str.replace("_", " "), x=hc[c], name=c.replace("_", " "), orientation="h",
                                     marker=dict(color=C.CATEGORICAL[k % 8])))
            fig.update_layout(barmode="relative", title="Contribution of each macro variable to the predicted bank asset return (pp)",
                              xaxis_title="pp", height=360)
            ui.chart(fig)
        ui.raw(S.js("e08_historical/summary.json"), "Raw historical output (JSON)")

with tab_econ:
    sat = S.csv("e17_econometrics/satellite_panel.csv", index_col=0)
    if sat is not None:
        fig = go.Figure(go.Scatter(x=sat.coef, y=sat.index.str.replace("_", " "), mode="markers",
                                   marker=dict(size=10, color=C.CATEGORICAL[0]),
                                   error_x=dict(type="data", array=1.96 * sat.se_driscoll_kraay, thickness=2, width=5),
                                   customdata=sat.p_value, hovertemplate="%{y}: %{x:.3f} (p = %{customdata:.3f})<extra></extra>"))
        fig.add_vline(x=0, line=dict(color=C.TEXT_2, dash="dot"))
        fig.update_layout(title="Satellite panel: bank asset return on macro variables (95% Driscoll–Kraay intervals)",
                          xaxis_title="coefficient", yaxis=dict(autorange="reversed"), height=380)
        ui.chart(fig)
        if H:
            ui.kpis([("Out-of-sample RMSE", H.get("satoosrmse", "–"), "Satellite model, test period."),
                     ("Benchmark RMSE", H.get("satoosrmsebenchmark", "–"), "Benchmark: training-sample bank means, same test period."),
                     ("Train / test observations", f"{H.get('satntrain', '–')} / {H.get('satntest', '–')}", "Bank-quarters.")])
    irf = S.csv("e17_econometrics/var_irf_policy_shock.csv")
    st_ = S.csv("e17_econometrics/stationarity.csv")
    c1, c2 = st.columns(2)
    if irf is not None:
        with c1:
            fig = go.Figure()
            for k, c in enumerate([c for c in irf.columns if c != "quarter"]):
                fig.add_trace(go.Scatter(x=irf.quarter, y=irf[c], mode="lines+markers", name=c.replace("_", " "),
                                         line=dict(color=C.CATEGORICAL[k])))
            fig.add_hline(y=0, line=dict(color=C.TEXT_2, dash="dot"))
            fig.update_layout(title="VAR impulse responses to a policy-rate shock", xaxis_title="quarter", yaxis_title="pp",
                              height=380)
            ui.chart(fig)
    if st_ is not None:
        with c2:
            st.markdown("**Stationarity tests (ADF and KPSS)**")
            st.dataframe(st_, hide_index=True, width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ["adf_stat", "adf_p", "kpss_stat", "kpss_p"]})
    ui.callout("Interpretation limits",
               "These are reduced-form associations used to translate scenarios into asset-class shocks. Recursive VAR "
               "ordering is an identification assumption, not a claim of causal identification. P-values are reported "
               "as estimated and are not corrected for multiple testing.", kind="caveat")
ui.footer()
