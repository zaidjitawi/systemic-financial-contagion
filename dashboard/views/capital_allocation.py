"""Capital allocation: strategies, capital-risk frontier, mean-ES Pareto front, corner vs blend, e19 robustness."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import charts as C  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import store as S  # noqa: E402
import streamlit as st  # noqa: E402
import ui  # noqa: E402

ui.page("Capital allocation",
        "Where should a fixed, hypothetical CAD 50 bn capital budget go to reduce systemic loss in a severe recession? "
        "Allocations are optimised in-sample and evaluated on new shocks and held-out reconstructed networks.",
        ["HYPOTHETICAL", "SIMULATED", "RECONSTRUCTED"], eyebrow="Capital & policy")

s12 = S.js("e12_optimization/summary.json")
e18 = S.js("e18_audit/summary.json")
e19 = S.js("e19_audit_supplement/summary.json")
H = S.headline()
if s12 is None:
    ui.missing("e12_optimization")
    st.stop()
BANKS = S.BANKS
NICE = {"no_intervention": "no intervention", "equal": "equal", "asset_size": "by asset size", "leverage": "by leverage",
        "centrality": "by centrality", "debtrank": "by DebtRank", "spectral": "by spectral sensitivity",
        "marginal_systemic_risk": "marginal systemic risk", "cvar_optimized_single_network": "ES-optimised (1 network)",
        "robust_cvar_mixture": "robust ES (mixture)", "robust_cvar_worstcase": "robust ES (worst case)",
        "alt_min_crisis_prob_systemic": "min crisis probability", "alt_min_cvar_external": "min outside-creditor ES",
        "alt_min_mean_systemic": "min mean loss", "alt_min_defaults_systemic": "min expected defaults",
        "grid_argmin_ES99": "grid optimum of ES 99% (corner)", "grid_argmin_mean": "grid optimum of mean loss",
        "blend_w0.5": "blend: ½ mean + ½ ES 99%", "cap_40pct": "ES optimum, ≤ 40% per bank", "cap_20pct": "ES optimum, ≤ 20% per bank",
        "blend_w0.5_ES99_sample0": "blend: ½ mean + ½ ES 99%", "corner_ES99_sample0": "ES 99% corner", "mean_opt_sample0": "mean-loss optimum"}


def nice(k: str) -> str:
    return NICE.get(k, k.replace("_", " "))


ui.callout("Bottom line",
           f"Optimising ES 99% alone gives a <b>corner</b>: the whole budget in one bank ({H.get('audArgmin99', '?')}). It "
           f"lowers the tail but raises mean loss by {H.get('supCornerdMeanLo', '?')}–{H.get('supCornerdMeanHi', '?')} bn "
           f"relative to equal allocation, and which bank is optimal changes with the confidence level and the shock "
           f"sample. A <b>blend</b> weighting mean and ES equally ({H.get('supRef', '?')}) is stable across samples and "
           f"confidence levels. It beats equal allocation on mean and ES in {H.get('supDomBlendPoint', '?')}/3 new samples "
           f"by point estimate, and in {H.get('supDomBlendCI', '?')}/3 by 95% interval. Capital lowers systemic loss only "
           "by preventing defaults and fire sales (capital-neutrality proposition, METHODOLOGY.md).")

tab_str, tab_front, tab_corner, tab_rob = st.tabs(["Strategies", "Efficient frontiers", "Tail corner vs blend",
                                                   "Robustness of the blend (new samples)"])

with tab_str:
    al = pd.DataFrame(s12["allocations"]).T[BANKS]
    al.index = [nice(i) for i in al.index]
    ui.chart(C.allocation_bars(al, f"Allocations of the CAD {s12['budget']:.0f} bn budget by strategy"), key="alloc")
    oos = S.csv("e12_optimization/strategies_oos_maxent.csv", index_col=0)
    ho = S.csv("e12_optimization/strategies_oos_heldout_networks.csv", index_col=0)
    if oos is not None:
        tbl = pd.DataFrame({"ES 99% · new shocks": oos["CVaR_0.99"], "mean loss · new shocks": oos["expected_systemic_loss"],
                            "crisis prob.": oos["crisis_prob"], "expected defaults": oos["expected_defaults"]})
        if ho is not None:
            tbl.insert(1, "ES 99% · held-out networks", ho["CVaR_0.99"])
            tbl.insert(2, "ES 99% · worst held-out network", ho["CVaR_worst_network"])
        tbl.index = [nice(i) for i in tbl.index]
        st.markdown(f"**Out-of-sample performance** ({s12['S_eval']:,} new scenarios; {s12['n_test_networks']} held-out networks)")
        st.dataframe(tbl, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.1f" if "prob" not in c else "%.3f")
                                                           for c in tbl.columns})
    pv = s12.get("paired_vs_equal", {})
    if pv:
        df = pd.DataFrame([{"strategy": nice(k), "d": v["diff_CVaR_vs_equal"], "lo": v["ci95"][0], "hi": v["ci95"][1]} for k, v in pv.items()])
        ui.chart(C.errorbar_h(df, "d", "lo", "hi", "strategy", "Paired difference in ES 99% vs equal allocation (95% bootstrap CI)",
                              "CAD bn (negative = lower tail loss than equal)"), height=320)
    st.markdown(ui.badge("LOCAL") + " Greedy, SLP and COBYLA are local methods and no global optimality is claimed. "
                "The exhaustive grid in the next tabs is global on the 5-bn grid only.")
    runs = pd.DataFrame({k: {"in-sample objective": v["value_in_sample"], "evaluations": v["n_evals"], "runtime (s)": v["runtime_s"],
                             "converged": v["converged"], "solver note": v["notes"]} for k, v in s12["optimizer_runs"].items()}).T
    with st.expander("Optimiser runs (diagnostics)"):
        st.dataframe(runs, width="stretch")

with tab_front:
    fr = S.csv("e13_frontier/frontier.csv")
    if fr is not None:
        MET = {"CVaR_0.99": "ES 99% (CAD bn)", "expected_systemic_loss": "Mean systemic loss (CAD bn)", "crisis_prob": "Crisis probability",
               "expected_defaults": "Expected defaults"}
        m = st.segmented_control("Frontier metric", list(MET), default="CVaR_0.99", format_func=lambda k: MET[k].split(" (")[0],
                                 key="fr_metric") or "CVaR_0.99"
        fig = go.Figure()
        for k, (strat, d) in enumerate(fr.groupby("strategy", sort=False)):
            fig.add_trace(go.Scatter(x=d.budget, y=d[m], mode="lines+markers", name=nice(strat), line=dict(color=C.CATEGORICAL[k], width=2),
                                     marker=dict(size=8), hovertemplate=nice(strat) + "<br>budget %{x} bn: %{y:,.2f}<extra></extra>"))
        fig.update_layout(title=f"Capital-risk frontier: {MET[m]} vs capital budget", xaxis_title="capital budget (CAD bn)",
                          yaxis_title=MET[m], height=430)
        ui.chart(fig)
        st.caption(f"Each point is re-optimised at its budget. On this budget grid, a 5% reduction in ES 99% is first reached "
                   f"at CAD {H.get('frontierFor5', '?')} bn and a 10% reduction at CAD {H.get('frontierFor10', '?')} bn; a 20% "
                   f"reduction is {H.get('frontierFor20', '?')}. The optimised curve is not monotone at the largest budget "
                   "because the optimiser is local (greedy plus refinement), not global.")
    gm = S.csv("e18_audit/grid_metrics.csv")
    pf = S.csv("e18_audit/pareto_front.csv")
    if gm is not None:
        cand = e18["allocation"]["candidates"] if e18 else {}
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=gm["mean"], y=gm["ES_0.99"], mode="markers", name=f"all {len(gm):,} grid allocations",
                                   marker=dict(size=4, color="#c4c9d1"), hoverinfo="skip"))
        if pf is not None:
            fig.add_trace(go.Scatter(x=pf["mean"], y=pf["ES_0.99"], mode="lines+markers", name="Pareto front (mean vs ES 99%)",
                                     line=dict(color=C.CATEGORICAL[0], width=2), marker=dict(size=7),
                                     customdata=pf[[f"c_{b}" for b in BANKS]].to_numpy(),
                                     hovertemplate="mean %{x:,.0f} · ES %{y:,.0f}<br>" + " ".join(f"{b} %{{customdata[{i}]:.0f}}" for i, b in enumerate(BANKS)) + "<extra></extra>"))
        cols = [f"c_{b}" for b in BANKS]
        for k, (name, a) in enumerate([(n, cand.get(n)) for n in ("equal", "grid_argmin_ES99", "grid_argmin_mean", "blend_w0.5", "cap_40pct")]):
            if a is None:
                continue
            sel = gm[(gm[cols].sub([a[b] for b in BANKS]).abs().max(axis=1) < 1e-6)]
            if len(sel):
                fig.add_trace(go.Scatter(x=sel["mean"], y=sel["ES_0.99"], mode="markers", name=nice(name),
                                         marker=dict(size=13, symbol=["diamond", "star", "square", "circle", "triangle-up"][k],
                                                     color=C.CATEGORICAL[k + 1], line=dict(color="white", width=1.5))))
        fig.update_layout(title="Mean vs tail trade-off across every allocation on the 5-bn grid (optimisation sample)",
                          xaxis_title="mean systemic loss (CAD bn)", yaxis_title="ES 99% (CAD bn)", height=520)
        ui.chart(fig)
        st.caption(f"{H.get('audGridN', '?')} allocations (step CAD {H.get('audGridStep', '?')} bn) evaluated on "
                   f"{H.get('audSGrid', '?')} common-random-number scenarios. The front has {H.get('audParetoN', '?')} points. "
                   "Moving from the blend to the corner buys a modest ES reduction at the cost of a much higher mean loss. "
                   f"On this sample ES 99% rests on {H.get('audGridTailNinetynine', '?')} tail scenarios, so the grid is a "
                   f"search device; selected candidates are re-evaluated on {H.get('audSEval', '?')} independent scenarios "
                   "(Tail corner vs blend tab).")

with tab_corner:
    oc = S.csv("e18_audit/candidates_out_of_sample.csv")
    if oc is not None:
        d = oc[oc.allocation != "equal"].copy()
        d["label"] = d.allocation.map(nice)
        d["net"] = d.network.str.replace("_", " ")
        ui.chart(C.errorbar_h(d, "dES99_vs_equal", "ci_lo", "ci_hi", "label", "ES 99% vs equal allocation on new shocks "
                              "(paired bootstrap 95% CI); colour = network", "CAD bn (negative = better than equal)", color_by="net"),
                 height=440)
        piv = oc.pivot_table(index="allocation", columns="network", values="mean").rename(index=nice)
        st.markdown("**Mean systemic loss on new shocks (CAD bn)**: the price of the corner")
        st.dataframe(piv, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.0f") for c in piv.columns})
    if e18:
        a = e18["allocation"]
        rows = [{"confidence level": f"ES {float(al_) * 100:g}%", **v["argmin_allocation"], "ES at optimum": v["ES_at_argmin"]}
                for al_, v in a["argmin_by_alpha"].items()]
        rows += [{"confidence level": f"new shock seed {sd} (coarse grid)", **v["argmin"], "ES at optimum": v["ES"]}
                 for sd, v in a["argmin_by_seed_coarse"].items()]
        rows += [{"confidence level": f"held-out network {nw} (coarse grid)", **v["argmin"], "ES at optimum": v["ES"]}
                 for nw, v in a["argmin_by_network_coarse"].items()]
        st.markdown("**Where the ES-minimising allocation goes** (CAD bn per bank)")
        t = pd.DataFrame(rows).set_index("confidence level")
        st.dataframe(t.style.background_gradient(cmap="Blues", subset=BANKS, vmin=0, vmax=50).format(precision=1), width="stretch")
        mt = pd.DataFrame(a["mechanism_table_argmin"]).set_index("index")
        saved = (mt.default_freq_tail_base - mt.default_freq_tail_alloc).idxmax()
        ui.callout("Why a corner",
                   f"Capital lowers systemic loss only by preventing defaults and the fire sales they trigger. In the "
                   f"worst 1% of scenarios ({a['mechanism_argmin']['tail_n']} scenarios), every bank defaults in at least "
                   f"{100 * mt.default_freq_tail_base.min():.0f}% of cases without intervention, so spreading CAD 50 bn "
                   f"saves no one. The corner keeps {saved} solvent in "
                   f"{100 * (1 - mt.loc[saved, 'default_freq_tail_alloc']):.0f}% of those scenarios. Which bank is "
                   "optimal depends on the confidence level, the sample and the cash convention, though not on the "
                   "network.", kind="method")
        with st.expander("Mechanism table: PD and tail default frequency with the corner allocation"):
            st.dataframe(mt, width="stretch")
        ui.raw(a["mechanism_argmin"], "Raw mechanism output (JSON)")

with tab_rob:
    if e19 is None:
        ui.missing("e19_audit_supplement")
    else:
        b = e19["blend_robustness"]
        ui.kpis([
            ("Samples × confidence levels", f"{len(b['samples'])} × {len(b['alphas'])}",
             "Sample 0 = optimisation sample; samples 1–3 are new seeds (" + H.get("supSeeds", "") + ")."),
            ("Max budget moved", f"{H.get('supLOneMax', '?')}%", "Largest share of the budget that moves away from the reference blend (L1 distance / 2)."),
            ("Max regret of the reference blend", f"{H.get('supRegretBlend0p5Max', '?')}%",
             "Objective of the reference blend minus the best blend on that sample and level, in %."),
            ("Max regret of the tail corner", f"{H.get('supRegretCorner0p5Max', '?')}%", "Same comparison for the ES 99% corner."),
        ])
        ba = S.csv("e19_audit_supplement/blend_argmins.csv")
        if ba is not None:
            w = st.segmented_control("Weight on mean loss (w)", sorted(ba.w_mean.unique()), default=0.5, key="rob_w") or 0.5
            g = ba[ba.w_mean == w].copy()
            g["case"] = "sample " + g["sample"].astype(str) + " · ES " + (100 * g.alpha).map(lambda x: f"{x:g}") + "%"
            al = g.set_index("case")[[f"c_{x}" for x in BANKS]]
            al.columns = BANKS
            ui.chart(C.allocation_bars(al, f"Optimal blended allocation (w = {w}) on each sample and confidence level"), key="rob_bars")
        rg = S.csv("e19_audit_supplement/blend_regret.csv")
        if rg is not None:
            fig = go.Figure()
            for k, (ref, d) in enumerate(rg.groupby("reference", sort=False)):
                fig.add_trace(go.Box(x=d.w_mean.astype(str), y=d.regret_pct, name=nice(ref), boxpoints="all", jitter=0.3,
                                     pointpos=0, marker=dict(color=C.CATEGORICAL[k], size=6), line=dict(color=C.CATEGORICAL[k])))
            fig.update_layout(boxmode="group", title="Regret on new samples (% above the best allocation for that objective)",
                              xaxis_title="weight on mean loss (w)", yaxis_title="regret (%)", height=420)
            ui.chart(fig)
        dv = S.csv("e19_audit_supplement/blend_vs_equal_new_samples.csv")
        if dv is not None:
            rows = []
            for _, r in dv.iterrows():
                for mlab, c in [("mean", "d_mean"), ("ES 95%", "d_ES_0.95"), ("ES 99%", "d_ES_0.99"), ("ES 99.5%", "d_ES_0.995")]:
                    rows.append({"ref": nice(r.reference), "case": f"{nice(r.reference)} · sample {r['sample']} · {mlab}",
                                 "metric": mlab, "d": r[c], "lo": r[f"{c}_lo"], "hi": r[f"{c}_hi"]})
            fd = pd.DataFrame(rows)
            pick = st.segmented_control("Compare with equal allocation", list(fd.ref.unique()), default=list(fd.ref.unique())[0],
                                        key="rob_ref") or list(fd.ref.unique())[0]
            ui.chart(C.errorbar_h(fd[fd.ref == pick], "d", "lo", "hi", "case", f"{pick} minus equal allocation (paired bootstrap 95% CI)",
                                  "CAD bn (negative = better than equal)", color_by="metric"), height=480)
            dom = dv[["sample", "reference", "dominates_equal_all_alpha", "dominates_equal_all_alpha_ci"]].copy()
            dom["reference"] = dom.reference.map(nice)
            dom.columns = ["sample", "allocation", "beats equal on mean and all ES (point)", "… and all 95% CIs exclude 0"]
            st.dataframe(dom, hide_index=True, width="stretch")
        ui.callout("What this does and does not show",
                   "<ul><li>The blend's stability is shown across three new shock seeds, four confidence levels and three "
                   "objective weights, all on the maxent network and the severe-recession scenario.</li>"
                   "<li>It is not shown under other scenarios or parameter draws. Parameter uncertainty dominates "
                   "network uncertainty (Validation → uncertainty split).</li>"
                   "<li>In one of three samples the ES 95% interval against equal allocation includes zero.</li>"
                   f"<li>Each new sample has {H.get('supS', '?')} scenarios, so ES 99% and ES 99.5% rest on only "
                   f"{H.get('supTailNinetynine', '?')} and {H.get('supTailNinetyninefive', '?')} tail scenarios, below the "
                   "50-observation reliability threshold used elsewhere. Read their intervals as indicative; the mean-loss "
                   "and ES 95% comparisons carry the most weight.</li></ul>",
                   kind="caveat")
        ui.raw(b, "Raw robustness output (JSON)")
ui.footer()
