"""Monte Carlo risk: loss distributions, VaR / ES with Monte Carlo errors, per-bank PDs, convergence."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import charts as C  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import store as S  # noqa: E402
import streamlit as st  # noqa: E402
import ui  # noqa: E402

ui.page("Monte Carlo risk",
        "One-year systemic-loss distributions under four calibrated shock models, all on the same reconstructed network. "
        "Tail measures carry Monte Carlo standard errors.",
        ["SIMULATED", "CALIBRATED", "RECONSTRUCTED"], eyebrow="Contagion & risk")

mc = S.js("e04_monte_carlo/summary.json")
if mc is None:
    ui.missing("e04_monte_carlo")
    st.stop()
DISTS = {"gaussian": "Gaussian", "student_t": "Student-t", "jump": "Jump-diffusion", "regime": "Regime-switching"}
LEVELS = {"95": 0.95, "99": 0.99, "99.5": 0.995}
losses = S.npz("e04_monte_carlo/losses.npz")
H = S.headline()

c1, c2 = st.columns([2, 1])
d = c1.segmented_control("Shock model", list(DISTS), default="student_t", format_func=DISTS.get, key="mc_dist") or "student_t"
lv = c2.segmented_control("Confidence level", list(LEVELS), default="99", format_func=lambda x: f"{x}%", key="mc_lvl") or "99"
m = mc[d]
ui.kpis([
    ("Expected loss · CAD bn", f"{m['expected_loss']:,.1f} ± {m['expected_loss_se']:,.1f}", "Mean systemic loss ± 1 MC standard error."),
    (f"VaR {lv}% · CAD bn", ui.bn(m[f"VaR_{lv}"]), f"Loss exceeded in {100 - float(lv):.1f}% of scenarios."),
    (f"Expected shortfall {lv}% · CAD bn", f"{m[f'CVaR_{lv}']:,.0f} ± {m[f'CVaR_{lv}_se']:,.1f}",
     f"Mean loss beyond VaR, ± 1 MC standard error. Tail scenarios: {m[f'tail_obs_{lv}']:,.0f}"
     f" ({'reliable' if m[f'tail_reliable_{lv}'] else 'too few for a reliable estimate'})."),
    ("Crisis probability", f"{100 * m['crisis_prob']:.2f}% ± {100 * m['crisis_prob_se']:.2f}",
     "≥ 2 defaults, or ≥ 30% of aggregate equity destroyed, or defaulted banks holding ≥ 20% of assets."),
    ("P(at least one default)", ui.pct(m["prob_any_default"], 2), f"Over {m['n_scenarios']:,} scenarios."),
], cols=5)

tab_dist, tab_cmp, tab_bank, tab_conv, tab_live = st.tabs(["Loss distribution", "Shock-model comparison", "Bank-level risk",
                                                            "Convergence & diagnostics", "Run a small sample (illustrative)"])
with tab_dist:
    if losses and d in losses:
        a = LEVELS[lv]
        ui.chart(C.loss_histogram(losses[d], m[f"VaR_{lv}"], m[f"CVaR_{lv}"], a, DISTS[d], C.CATEGORICAL[0]),
                 height=430, key="hist")
        st.caption("Logarithmic count scale. Negative values are gains in good years. The separate cluster on the right "
                   "is the system-wide default regime: once defaults trigger fire sales, losses jump discontinuously "
                   "rather than growing smoothly with the shock. VaR and ES lines are the stored estimates.")
        fig = go.Figure()
        for k, (dk, lab) in enumerate(DISTS.items()):
            if dk in losses:
                x = np.sort(losses[dk])[::-1]
                p = np.arange(1, len(x) + 1) / len(x)
                sel = np.unique(np.r_[np.arange(0, min(400, len(x))), np.geomspace(400, len(x) - 1, 400).astype(int)])
                fig.add_trace(go.Scatter(x=p[sel], y=x[sel], mode="lines", name=lab, line=dict(color=C.CATEGORICAL[k], width=2),
                                         hovertemplate=lab + "<br>P(loss ≥ %{y:,.0f}) = %{x:.4f}<extra></extra>"))
        fig.update_layout(title="Exceedance curves: probability that the one-year loss exceeds y",
                          xaxis=dict(type="log", title="exceedance probability", autorange="reversed"),
                          yaxis_title="systemic loss (CAD bn)", height=420)
        ui.chart(fig)
    else:
        st.info("Scenario-level losses (results/e04_monte_carlo/losses.npz) are not present; summary statistics below.")

with tab_cmp:
    rows = []
    for dk, lab in DISTS.items():
        for lk in LEVELS:
            rows.append({"model": lab, "level": f"ES {lk}%", "ES": mc[dk][f"CVaR_{lk}"], "se": mc[dk][f"CVaR_{lk}_se"]})
    df = pd.DataFrame(rows)
    fig = go.Figure()
    for k, (lvl, g) in enumerate(df.groupby("level", sort=False)):
        fig.add_trace(go.Bar(x=g.model, y=g.ES, name=lvl, marker=dict(color=C.SEQUENTIAL[4 + 4 * k], line=dict(color="white", width=1)),
                             error_y=dict(type="data", array=1.96 * g.se, thickness=1.5, width=4, color=C.TEXT),
                             hovertemplate="%{x} · " + lvl + ": %{y:,.0f} bn<extra></extra>"))
    fig.update_layout(barmode="group", title="Expected shortfall by shock model (error bars: ±1.96 MC standard errors)",
                      yaxis_title="CAD bn", height=430)
    ui.chart(fig)
    gh = S.csv("e04_monte_carlo/gaussian_vs_heavy.csv", index_col=0)
    tail = S.csv("e04_monte_carlo/tail_measures.csv", index_col=0)
    if tail is not None:
        st.markdown("**Tail measures (CAD bn)**")
        st.dataframe(tail.rename(columns=DISTS), width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.1f") for c in DISTS.values()})
    if gh is not None:
        st.markdown("**Gaussian vs heavy-tailed shocks**")
        st.dataframe(gh.rename(columns=DISTS), width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.4f") for c in DISTS.values()})
    ui.callout("Reading the comparison",
               "All four models share the same calibrated means, volatilities and correlations. They differ only in "
               "tail shape: Student-t and jump shocks fatten the tails, and the regime model adds a crisis state with "
               "higher volatility and correlation. ES moves far more than expected loss across models, which is why "
               "tail metrics, not means, drive the capital analysis.", kind="method")

with tab_bank:
    pdv = pd.Series(m["pd"])
    n = m["n_scenarios"]
    se = np.sqrt(pdv * (1 - pdv) / n)
    fig = go.Figure(go.Bar(x=pdv.index, y=100 * pdv, marker=dict(color=[C.bank_color(b) for b in pdv.index]),
                           error_y=dict(type="data", array=196 * se, thickness=1.5, width=5, color=C.TEXT),
                           hovertemplate="%{x}: %{y:.2f}%<extra></extra>"))
    fig.update_layout(title=f"One-year default probability · {DISTS[d]} (error bars: 95% binomial interval)",
                      yaxis_title="%", height=380, showlegend=False)
    b1, b2 = st.columns(2)
    with b1:
        ui.chart(fig)
    mes = pd.Series(m["MES_95"])
    fig = go.Figure(go.Bar(x=mes.index, y=mes.values, marker=dict(color=[C.bank_color(b) for b in mes.index]),
                           hovertemplate="%{x}: %{y:,.1f} bn<extra></extra>"))
    fig.update_layout(title="Marginal expected shortfall (MES 95%, CAD bn)", yaxis_title="CAD bn", height=380, showlegend=False)
    with b2:
        ui.chart(fig)
    st.caption("PD intervals are binomial normal approximations, √(p(1−p)/n), computed for display from the stored PD "
               "and n. MES is the bank's expected equity loss in the system's worst 5% of scenarios.")
    cd = S.csv("e04_monte_carlo/conditional_default_t.csv", index_col=0)
    if cd is not None:
        ui.chart(C.heatmap(100 * cd.to_numpy(), list(cd.columns), list(cd.index),
                           "P(row bank defaults | column bank defaults), %, Student-t scenarios", ".0f", "%",
                           hover="P(%{y} defaults | %{x} defaults) = %{z:.1f}%"), height=430)
        st.caption("SIMULATED. Default clustering: defaults are strongly co-dependent because the shocks share a common "
                   "factor and fire sales hit everyone's assets. The diagonal is 100% by construction.")
    st.markdown("**Empirical CoVaR (5% distress sets)** " + ui.badge("DIAGNOSTIC"))
    cv = pd.DataFrame(m["CoVaR"]).set_index("index")
    st.dataframe(cv, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.1f") for c in cv.columns})
    ui.callout("Why this CoVaR is not used to rank banks",
               "This simulation CoVaR conditions on each bank being in its own 5% distress set. System loss includes "
               "the bank's own equity-capped loss, and the most severe scenarios in every distress set are the same "
               "all-default scenarios, so the conditional tail barely differs between banks even though the distress "
               f"sets themselves differ (Jaccard {H.get('audCvgaussianbaselineJacLo', '?')}–{H.get('audCvgaussianbaselineJacHi', '?')} "
               "at baseline). The audit reports two bank-specific variants, including a quantile-regression ΔCoVaR now "
               "solved exactly as a linear programme (Validation → CoVaR estimators). MES and single-bank shocks "
               "(Systemic importance) are the ranking tools.", kind="caveat")

with tab_conv:
    conv = S.csv("e04_monte_carlo/convergence.csv", index_col=0)
    if conv is not None:
        fig = go.Figure([
            go.Scatter(x=list(conv.N) + list(conv.N[::-1]), y=list(conv.hi) + list(conv.lo[::-1]), fill="toself",
                       line=dict(width=0), fillcolor="rgba(37,125,224,0.15)", name="95% interval", hoverinfo="skip"),
            go.Scatter(x=conv.N, y=conv["CVaR_0.99"], mode="lines+markers", name="ES 99%", line=dict(color=C.CATEGORICAL[0]))])
        fig.update_layout(title="Monte Carlo convergence of ES 99% (Student-t)", xaxis=dict(type="log", title="scenarios"),
                          yaxis_title="CAD bn", height=400)
        ui.chart(fig)
    diag = pd.DataFrame({lab: {"scenarios": mc[dk]["n_scenarios"], "non-converged clearings": mc[dk]["n_nonconverged"],
                               "mean rounds": mc[dk]["mean_rounds"], "max rounds": mc[dk]["max_rounds"],
                               "tail amplification (95%)": mc[dk]["tail_amplification_ratio_95"],
                               "runtime (s)": mc[dk]["runtime_s"]} for dk, lab in DISTS.items()})
    st.dataframe(diag, width="stretch")
    ui.raw(mc, "Raw Monte Carlo output (JSON)")

with tab_live:
    st.markdown(ui.badges(["ILLUSTRATIVE", "SIMULATED"]))
    ui.illustrative_note("Draw a small Monte Carlo sample yourself and see how much the tail estimate moves with the "
                         "sample size and the random seed.")
    LIVE = {"student_t": "Student-t", "gaussian": "Gaussian"}
    with st.form("quick_mc_form"):
        f1, f2, f3 = st.columns([1.2, 1.6, 1])
        q_dist = f1.radio("Shock model", list(LIVE), format_func=LIVE.get, horizontal=True)
        q_n = f2.select_slider("Scenarios", options=list(S.QUICK_MC_SIZES), value=5_000,
                               format_func=lambda v: f"{v:,}")
        q_seed = f3.number_input("Random seed", min_value=0, max_value=2**31 - 1, value=1, step=1)
        go_ = st.form_submit_button("Run sample", type="primary")
    if go_:
        st.session_state["quick_mc"] = (q_dist, int(q_n), int(q_seed))
    if "quick_mc" in st.session_state:
        qd, qn, qs = st.session_state["quick_mc"]
        try:
            q = S.quick_monte_carlo(qd, qn, qs)
        except Exception as exc:  # keep the rest of the page usable
            st.error(f"The illustrative run failed ({type(exc).__name__}: {exc}). The precomputed results above are "
                     "unaffected.", icon=":material/error:")
        else:
            ref = mc[qd]
            tail_ok = q["tail_obs_0.99"] >= 50
            ui.kpis([
                ("Expected loss · CAD bn", f"{q['expected_loss']:,.1f} ± {q['expected_loss_se']:,.1f}",
                 "Mean systemic loss ± 1 Monte Carlo standard error, this sample."),
                ("ES 99% · CAD bn", f"{q['ES_0.99']:,.0f} ± {q['ES_0.99_se']:,.0f}",
                 f"{q['tail_obs_0.99']} tail scenarios"
                 + ("." if tail_ok else ": below the 50 needed for a reliable estimate.")),
                ("Crisis probability", f"{100 * q['crisis_prob']:.2f}%", "Same crisis definition as the research runs."),
                ("Runtime", f"{q['runtime_s']:.2f} s", f"{qn:,} scenarios, seed {qs}."),
            ])
            if not tail_ok:
                st.warning(f"Only {q['tail_obs_0.99']} scenarios lie in the worst 1%: the ES 99% estimate is unreliable at "
                           "this sample size. Increase the number of scenarios.", icon=":material/warning:")
            def _f(v, d=1):
                return f"{v:,.{d}f}"

            cmp = pd.DataFrame({
                "this sample (illustrative)": [_f(q["expected_loss"]), _f(q["ES_0.95"]), _f(q["ES_0.99"]),
                                               _f(100 * q["crisis_prob"], 2), f"{qn:,}"],
                "± 1 s.e.": [_f(q["expected_loss_se"]), _f(q["ES_0.95_se"]), _f(q["ES_0.99_se"]),
                             _f(100 * np.sqrt(q["crisis_prob"] * (1 - q["crisis_prob"]) / qn), 2), ""],
                "research result (e04, precomputed)": [_f(ref["expected_loss"]), _f(ref["CVaR_95"]), _f(ref["CVaR_99"]),
                                                       _f(100 * ref["crisis_prob"], 2), f"{ref['n_scenarios']:,}"],
                "± 1 s.e. ": [_f(ref["expected_loss_se"]), _f(ref["CVaR_95_se"]), _f(ref["CVaR_99_se"]),
                              _f(100 * ref["crisis_prob_se"], 2), ""],
            }, index=["expected loss (CAD bn)", "ES 95% (CAD bn)", "ES 99% (CAD bn)", "crisis probability (%)", "scenarios"])
            st.dataframe(cmp, width="stretch")
            ui.chart(C.loss_histogram(q["losses"], q["VaR_0.99"], q["ES_0.99"], 0.99, f"{LIVE[qd]} · illustrative",
                                      C.CATEGORICAL[1]), height=380, key="quick_hist")
            st.caption("Same engine, calibration, network and crisis definition as experiment e04; only the sample size "
                       "and seed differ. With the research seed and 20,000 scenarios this function reproduces e04 exactly "
                       "(automated test). Differences from the research column are Monte Carlo noise.")
    else:
        st.caption("Nothing is computed until you press **Run sample**. The largest option takes about a tenth of a second.")
ui.footer()
