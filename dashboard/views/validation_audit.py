"""Model validation & methodological audit: verification scorecard, CoVaR estimators, liquidity, uncertainty, scaling."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import charts as C  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import store as S  # noqa: E402
import streamlit as st  # noqa: E402
import ui  # noqa: E402

ui.page("Model validation & audit",
        "What has been verified, what is diagnostic only, and what cannot be tested with the available data. The audit "
        "(experiments e18 and e19) re-examines the headline results.",
        ["SIMULATED", "RECONSTRUCTED", "OBSERVED"], eyebrow="Validation & documentation")

e18 = S.js("e18_audit/summary.json")
e19 = S.js("e19_audit_supplement/summary.json")
e16 = S.js("e16_benchmark/summary.json")
mc = S.js("e04_monte_carlo/summary.json")
H = S.headline()
if e18 is None:
    ui.missing("e18_audit")
    st.stop()

tab_sc, tab_cv, tab_liq, tab_unc, tab_perf = st.tabs(["Verification scorecard", "CoVaR estimators", "Liquidity & ELA",
                                                      "Network vs parameter uncertainty", "Scaling & performance"])

with tab_sc:
    rows = []
    if e16:
        sc = pd.DataFrame(e16["scaling_n"])
        rows.append(("Loss accounting identity (systemic loss = shock + fire sales + default costs)",
                     f"max gap {sc.accounting_gap_max.max():.0e} CAD bn over n = {sc.n_institutions.min()}–{sc.n_institutions.max()}",
                     "CERTIFIED", "e16_benchmark"))
        rows.append(("Clearing solver: default-set algorithm vs Picard iteration",
                     f"max |difference| {e16['solver_check']['max_abs_diff']:.1e}", "CERTIFIED", "e16_benchmark"))
    if mc:
        nonconv = sum(mc[d]["n_nonconverged"] for d in ("gaussian", "student_t", "jump", "regime"))
        rows.append(("Clearing convergence in the Monte Carlo runs", f"{nonconv} non-converged of "
                     f"{4 * mc['gaussian']['n_scenarios']:,} scenarios", "CERTIFIED", "e04_monte_carlo"))
        rel = all(mc[d][f"tail_reliable_{a}"] for d in ("gaussian", "student_t", "jump", "regime") for a in ("95", "99", "99.5"))
        rows.append(("Tail estimates backed by ≥ 50 tail scenarios, with MC standard errors", "all reported levels" if rel else "not all",
                     "CERTIFIED" if rel else "DIAGNOSTIC", "e04_monte_carlo"))
    if e19:
        sol = [v["optimal"] for var in e19["covar_exact"].values() for v in var["quantile_regression_solver"].values()]
        rows.append(("Quantile-regression ΔCoVaR: exact linear programme (HiGHS)", f"{sum(sol)}/{len(sol)} fits certified optimal",
                     "CERTIFIED" if all(sol) else "DIAGNOSTIC", "e19_audit_supplement"))
    rows.append(("Capital allocation: exhaustive grid", f"{H.get('audGridN', '?')} allocations, step {H.get('audGridStep', '?')} bn: "
                 "global on the grid only", "CERTIFIED", "e18_audit"))
    rows.append(("Gradient and derivative-free optimisers (greedy, SLP, COBYLA, DE)", "local; no global optimality claimed",
                 "LOCAL", "e12_optimization"))
    rows.append(("CoVaR as a ranking tool", "GE-CoVaR identical across banks (own capped loss included; same all-default tail)",
                 "DIAGNOSTIC", "e18 / e19"))
    rows.append(("Six-bank rank correlations (centrality vs impact)", "n = 6", "LOW POWER", "e06_importance"))
    rows.append(("Historical validation (4 windows, 0 defaults observed)", "cannot validate tail probabilities", "LOW POWER",
                 "e08 / e18"))
    rows.append(("Robust-yet-fragile hypothesis", "untestable on the synthetic systems (ρ(M) > 1 everywhere)", "DIAGNOSTIC",
                 "e09_topology"))
    md = "| Check | Result | Status | Source (`results/`) |\n|---|---|---|---|\n" + "\n".join(
        f"| {c} | {r} | {ui.badge(s)} | `{src}` |" for c, r, s, src in rows)
    st.markdown(md)
    st.markdown(" · ".join(f"{ui.badge(k)} {v[1]}" for k, v in ui.CERT.items()))
    ui.callout("Independent verification in the test suite",
               "The automated tests (tests/) check the core mathematics against independent implementations:\n"
               "<ul><li>Eisenberg–Noe clearing against an independent linear programme.</li>"
               "<li>Rogers–Veraart clearing against a hand-written Picard iteration.</li>"
               "<li>The loss accounting identity and the capital-neutrality proposition.</li>"
               "<li>CVaR against the minimised Rockafellar–Uryasev objective and the sorted tail mean.</li>"
               "<li>Grid optimality and the Pareto front.</li>"
               "<li>Quantile regression against brute force.</li></ul>"
               "Run <code>pytest</code> to reproduce; the current count is recorded in REQUIREMENTS_CHECKLIST.md.",
               kind="method")

with tab_cv:
    cv = e19["covar_exact"] if e19 else e18["covar"]
    variant = st.segmented_control("Correlation structure", list(cv), default=list(cv)[0],
                                   format_func=lambda k: k.replace("_", " "), key="cv_var") or list(cv)[0]
    v = cv[variant]
    t = pd.DataFrame({"GE-CoVaR (loss | bank in distress)": v["covar_inequality_GE"],
                      "CoVaR excluding the bank's own loss": v["covar_excluding_own_loss"],
                      "ΔCoVaR, quantile regression (exact LP)": v["delta_covar_quantile_regression"],
                      "PD": v["pd"]})
    if "quantile_regression_solver" in v:
        t["LP optimal"] = {b: x["optimal"] for b, x in v["quantile_regression_solver"].items()}
    st.dataframe(t, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.1f") for c in t.columns[:3]} |
                 {"PD": st.column_config.NumberColumn(format="%.4f")})
    st.markdown(ui.badge("CERTIFIED") + " ΔCoVaR by quantile regression is solved exactly as a linear programme, and the "
                "solver reports optimality for every bank and variant. " + ui.badge("DIAGNOSTIC") +
                " GE-CoVaR and the exclusion variant are shown for transparency and are not used to rank banks.")
    c1, c2 = st.columns(2)
    with c1:
        jac = pd.DataFrame(v["distress_jaccard"]).set_index("index")
        ui.chart(C.heatmap(jac.to_numpy(), list(jac.columns), list(jac.index), "Overlap of 5% distress sets (Jaccard)", ".2f",
                           "Jaccard", hover="%{y} & %{x}: %{z:.2f}"), height=420)
    with c2:
        corr = pd.DataFrame(v["bank_loss_correlation"]).set_index("index")
        ui.chart(C.heatmap(corr.to_numpy(), list(corr.columns), list(corr.index), "Correlation of bank losses", ".2f", "ρ",
                           hover="%{y} & %{x}: %{z:.2f}"), height=420)
    if "qr_crosscheck" in v:
        qc = pd.DataFrame(v["qr_crosscheck"]).T
        with st.expander("Cross-check against the iterative statsmodels fit"):
            st.dataframe(qc, width="stretch")
            st.caption("The iterative solver reaches the LP optimum to within its tolerance. Its iteration-limit warning, "
                       "where present, did not change the estimate; the LP is now the estimator of record.")
    ui.callout("Why GE-CoVaR is identical across banks (corrected diagnosis, METHODOLOGY.md §10.4 and §14.2)",
               "<ul><li>The distress sets are distinct: Jaccard overlap is about 0.4–0.6, as in the heatmap.</li>"
               "<li>But system loss includes the conditioning bank's own equity-capped loss, and the most severe "
               "scenarios inside every bank's distress set are the same all-default scenarios. Conditioning on "
               "different banks therefore returns the same CoVaR.</li>"
               "<li>Two bank-specific variants are reported: CoVaR excluding the bank's own loss, and "
               "quantile-regression ΔCoVaR (certified exact LP).</li>"
               "<li>MES and the single-bank shock experiments remain the preferred per-bank tail measures.</li></ul>",
               kind="caveat")

with tab_liq:
    lq = S.csv("e18_audit/liquidity_audit.csv")
    if lq is not None:
        show = lq[["case", "variant", "ES_0.99", "expected_loss", "fire_sale_loss", "share_scen_liq_fail_but_solvent",
                   "ES_0.99_liq_fail_as_default_first_order", "expected_loss_liq_fail_as_default_first_order"]].copy()
        show.columns = ["case", "variant", "ES 99%", "mean loss", "fire-sale loss", "share of scenarios: solvent but illiquid",
                        "ES 99% if illiquid = default (first order)", "mean loss if illiquid = default (first order)"]
        st.dataframe(show, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.1f") for c in show.columns[2:]} |
                     {"share of scenarios: solvent but illiquid": st.column_config.NumberColumn(format="%.3f")})
    facts = e18["liquidity"]["engine_facts"]
    st.markdown("**How the engine treats liquidity** (documented behaviour, not a result)")
    st.markdown("\n".join(f"- **{k.replace('_', ' ')}**: {v}" for k, v in facts.items()))
    ui.callout("Implication", "Because a liquidity shortfall never causes default in Version 1, ELA cannot prevent default "
               "here, and its measured effect is close to zero. The first-order columns bound how much this convention "
               "could matter. Liquidity-driven insolvency is specified in EXTENSION_ROADMAP.md §1.", kind="caveat")

with tab_unc:
    u = {k: v for k, v in e18["uncertainty"].items() if isinstance(v, dict)}
    shares = pd.DataFrame({k: {"network": v["share_network"], "parameter draw": v["share_param_draw"], "Monte Carlo": v["share_mc_rep"],
                               "interaction / residual": v["share_interaction_residual"]} for k, v in u.items()}).T * 100
    fig = go.Figure()
    for k, c in enumerate(shares.columns):
        fig.add_trace(go.Bar(y=shares.index.str.replace("_", " "), x=shares[c], name=c, orientation="h",
                             marker=dict(color=[C.CATEGORICAL[2], C.CATEGORICAL[0], C.CATEGORICAL[3], "#c4c9d1"][k],
                                         line=dict(color="white", width=1)),
                             hovertemplate=c + ": %{x:.3f}%<extra></extra>"))
    fig.update_layout(barmode="stack", title="Share of variance by source (main effects, full factorial)", xaxis=dict(title="%", range=[0, 100]),
                      height=320)
    ui.chart(fig)
    st.caption("Networks: " + ", ".join(e18["uncertainty"].get("networks_used", [])) +
               f". Median range of ES 99% across networks for fixed parameters: {H.get('audUncES099mediannetworkrangegivenparams', '?')} bn; "
               f"across parameter draws for a fixed network: {H.get('audUncES099medianparameterrangegivennetwork', '?')} bn.")
    uf = S.csv("e18_audit/uncertainty_factorial.csv")
    if uf is not None:
        fig = go.Figure()
        for k, (pdraw, d) in enumerate(uf.groupby("param_draw")):
            fig.add_trace(go.Box(y=d["ES_0.99"], name=f"draw {pdraw}", boxpoints="all", jitter=0.4, pointpos=0,
                                 marker=dict(color=C.CATEGORICAL[0], size=5), line=dict(color=C.CATEGORICAL[0])))
        fig.update_layout(title="ES 99% for each parameter draw: points are reconstructed networks and MC repetitions",
                          yaxis_title="CAD bn", showlegend=False, height=420)
        ui.chart(fig)
    ui.raw(e18["uncertainty"], "Raw variance decomposition (JSON)")

with tab_perf:
    if e16:
        sc = pd.DataFrame(e16["scaling_n"])
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure(go.Scatter(x=sc.n_institutions, y=sc.runtime_s, mode="lines+markers", marker=dict(size=9, color=C.CATEGORICAL[0]),
                                       customdata=sc[["mean_defaults", "max_rounds"]],
                                       hovertemplate="n = %{x}: %{y:.2f} s<br>mean defaults %{customdata[0]:.1f}, max rounds %{customdata[1]}<extra></extra>"))
            fig.update_layout(title=f"Runtime vs number of institutions (S = {int(sc.S.iloc[0]):,} scenarios)", xaxis_title="institutions",
                              yaxis_title="seconds", height=360)
            ui.chart(fig)
            st.caption("Runtime is driven by the number of defaults to re-clear, not by n itself: the n = 100 and 250 "
                       "synthetic systems have many more defaults.")
        with c2:
            bm = pd.DataFrame(e16["benchmark"])
            bm["config"] = bm.system + " · " + bm.n_jobs.astype(str) + " worker(s)"
            fig = go.Figure()
            for k, (cfg, d) in enumerate(bm.groupby("config")):
                fig.add_trace(go.Scatter(x=d.scenarios, y=d.scenarios_per_s, mode="lines+markers", name=cfg,
                                         line=dict(color=C.CATEGORICAL[k])))
            fig.update_layout(title="Throughput (scenarios per second)", xaxis=dict(type="log", title="scenarios"),
                              yaxis_title="scenarios / s", height=360)
            ui.chart(fig)
            st.caption(f"Big Six, 100,000 scenarios: {H.get('benchBigSerial', '?')} s serial vs {H.get('benchBigPool', '?')} s with "
                       f"{H.get('benchBigPoolJobs', '?')} workers. Process start-up outweighs the gain at this size, so "
                       "parallelism is used only for the large grid and audit runs.")
        st.dataframe(sc, hide_index=True, width="stretch")
ui.footer()
