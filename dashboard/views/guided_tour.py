"""Guided demonstration: a seven-step tour of the research using verified, pre-computed results only."""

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

ui.page("Guided demonstration",
        "A five-minute tour of the project: the question, the data, the model, the risk, the capital decision and the "
        "checks. Everything shown is a pre-computed, seeded result. Nothing is run live.",
        ["OBSERVED", "RECONSTRUCTED", "SIMULATED", "HYPOTHETICAL"], eyebrow="Overview")

H = S.headline()
R = S.headline_raw()
if not H:
    ui.missing("results/headline_numbers.json")
    st.stop()

STEPS = ["The question", "The data", "The hidden network", "The amplifier", "The tail", "The capital decision", "The checks"]
st.session_state.setdefault("tour_step", 0)


def go_to(k: int) -> None:
    st.session_state["tour_step"] = max(0, min(len(STEPS) - 1, k))
    st.session_state["tour_pick"] = STEPS[st.session_state["tour_step"]]


st.session_state.setdefault("tour_pick", STEPS[0])
pick = st.segmented_control("Step", STEPS, key="tour_pick", label_visibility="collapsed")
step = STEPS.index(pick) if pick in STEPS else st.session_state["tour_step"]
st.session_state["tour_step"] = step
st.html('<div class="rp-steps">' + "".join(f'<div class="rp-step{" done" if i <= step else ""}"></div>' for i in range(len(STEPS)))
        + "</div>")
st.markdown(f"#### Step {step + 1} of {len(STEPS)} · {STEPS[step]}")

left, right = st.columns([2, 3], gap="large")

if step == 0:
    with left:
        st.markdown(
            "Canada's six largest banks hold about **CAD " + H["totalAssets"] + " bn** of assets and are tightly linked: "
            "they lend to each other and hold the same kinds of assets.\n\n"
            "**Research questions**\n"
            "1. Can a loss at one bank spread to the others, and through which channel?\n"
            "2. How large could a one-year systemic loss be in a bad year?\n"
            "3. If a regulator had CAD " + H["budget"] + " bn of extra capital to place, where should it go?\n\n"
            "**Approach.** Public regulatory data feed a network-contagion model with fire sales and funding runs. "
            "The model runs on tens of thousands of simulated scenarios. A methodological audit then tests whether the "
            "headline answers survive.")
        ui.link("views/methodology.py", "Model pipeline and glossary", ":material/menu_book:")
    with right:
        ui.callout("What makes it credible",
                   "<ul><li>Every downloaded file has a provenance record (URL, time, SHA-256).</li>"
                   "<li>Every number on the site and in the paper comes from one seeded results set.</li>"
                   "<li>Core mathematics is tested against independent implementations.</li>"
                   "<li>Negative findings are reported, not hidden: the tail-optimal allocation is not robust, and the "
                   "historical windows cannot validate the tail.</li></ul>")
        ui.status_legend()

elif step == 1:
    bs = S.csv("e01_data/canadian_balance_sheets.csv", index_col=0)
    with left:
        ui.kpis([("Total assets · CAD bn", H["totalAssets"], "OBSERVED"), ("Equity · CAD bn", H["equity"], "OBSERVED")])
        st.markdown(f"OSFI M4 balance sheets at {H['date']} and BCAR capital returns, mapped to ten asset classes. "
                    f"{H['bankMonthsChecked']} bank-months pass the accounting checks.\n\n"
                    f"Equity is only {bs.equity_to_assets.min():.1%}–{bs.equity_to_assets.max():.1%} of assets, so a loss of a few "
                    "percent on assets can wipe out a bank.")
        ui.link("views/data_balance_sheets.py", "Inspect each bank's balance sheet", ":material/account_balance:")
    with right:
        if bs is not None:
            fig = go.Figure(go.Bar(x=bs.index, y=100 * bs.equity_to_assets, marker=dict(color=[C.bank_color(b) for b in bs.index]),
                                   text=[f"{100 * v:.1f}%" for v in bs.equity_to_assets], textposition="outside"))
            fig.update_layout(title="Equity / total assets (OBSERVED)", yaxis=dict(title="%", range=[0, 8]), height=380, showlegend=False)
            ui.chart(fig)

elif step == 2:
    sysc = S.system("canadian")
    nm = S.csv("e02_network_spectral/node_metrics.csv", index_col=0)
    with left:
        ui.kpis([("Within-network exposures · CAD bn", H["interbankWithin"], "RECONSTRUCTED"),
                 ("Spectral radius ρ(M)", H["rho"], "RECONSTRUCTED")])
        st.markdown("Who owes whom is **not published**. The bilateral exposures are reconstructed from observed totals "
                    "(maximum entropy plus an ensemble of alternatives).\n\n"
                    f"The key number is **ρ(M) = {H['rho']}**, the loss multiplier of direct exposures. It is far below 1 "
                    f"in every reconstruction ({H['rhoEnsLo']}–{H['rhoEnsHi']}), so direct interbank links alone cannot "
                    "amplify a loss.")
        ui.link("views/network_spectral.py", "Explore the network and its spectrum", ":material/hub:")
    with right:
        if nm is not None:
            ui.chart(C.network_figure(sysc.L, sysc.names, nm.total_assets.to_numpy(), nm.equity.to_numpy(),
                                      title="Reconstructed interbank network (arrow: who owes whom)"), height=460)

elif step == 3:
    ab = S.csv("e10_ablation/ablation.csv")
    with left:
        st.markdown("If direct links don't amplify, what does? Switching channels on and off in a severe recession "
                    "answers it:\n\n"
                    f"- Interbank links only: ES 99% = **{H['abdirectinterbankonlyES']} bn**, the same as no contagion.\n"
                    f"- Fire sales only: **{H['abcommonassetsfiresalesonlyES']} bn**.\n"
                    f"- Everything together: **{H['abcombinedmultilayerES']} bn**.\n\n"
                    "**Common-asset fire sales are the amplifier.** Banks forced to sell the same assets push prices down "
                    "for everyone.")
        ui.link("views/contagion_simulator.py", "Run your own stress test and watch the cascade", ":material/bolt:")
    with right:
        if ab is not None:
            a = ab.copy()
            a["label"] = a.variant.str.replace("_", " ")
            fig = go.Figure(go.Bar(y=a.label, x=a["CVaR_0.99"], orientation="h", marker=dict(color=C.SEQUENTIAL[9]),
                                   text=[f"{v:,.0f}" for v in a["CVaR_0.99"]], textposition="outside"))
            fig.update_layout(title="ES 99% by active contagion channel, severe recession (CAD bn, SIMULATED)",
                              yaxis=dict(autorange="reversed"), height=420, xaxis=dict(range=[0, 1.15 * a["CVaR_0.99"].max()]))
            ui.chart(fig)

elif step == 4:
    losses = S.npz("e04_monte_carlo/losses.npz")
    mc = S.js("e04_monte_carlo/summary.json")
    with left:
        ui.kpis([("ES 99% · Student-t · CAD bn", f"{H['studenttES99']} ± {H['studenttES99se']}", "SIMULATED"),
                 ("ES 99% · Gaussian · CAD bn", f"{H['gaussianES99']} ± {H['gaussianES99se']}", "SIMULATED")])
        st.markdown(f"Across {H['studenttN']} simulated years, most produce small losses, but a few destroy a large "
                    "share of system equity. **The shape of the shock distribution matters:** thin-tailed Gaussian shocks "
                    f"understate ES 99% by {1 - R['gaussianES99'] / R['studenttES99']:.0%} relative to Student-t.\n\n"
                    "Every tail estimate carries a Monte Carlo standard error and a tail-sample-size check. These are "
                    "model outputs, not forecasts.")
        ui.link("views/monte_carlo.py", "Loss distributions, VaR and ES", ":material/stacked_line_chart:")
    with right:
        if losses and mc:
            fig = go.Figure()
            for k, (d, lab) in enumerate([("gaussian", "Gaussian"), ("student_t", "Student-t")]):
                x = np.sort(losses[d])[::-1]
                p = np.arange(1, len(x) + 1) / len(x)
                sel = np.unique(np.r_[np.arange(0, 400), np.geomspace(400, len(x) - 1, 300).astype(int)])
                fig.add_trace(go.Scatter(x=p[sel], y=x[sel], mode="lines", name=lab, line=dict(color=C.CATEGORICAL[k], width=2.5)))
            fig.update_layout(title="Exceedance curve: P(one-year loss ≥ y) (SIMULATED)",
                              xaxis=dict(type="log", title="probability", autorange="reversed"), yaxis_title="CAD bn", height=420)
            ui.chart(fig)

elif step == 5:
    dv = S.csv("e19_audit_supplement/blend_vs_equal_new_samples.csv")
    with left:
        st.markdown(f"Where should **CAD {H['budget']} bn** go? Minimising tail loss alone gives a **corner**: everything "
                    f"in one bank ({H['audArgmin99']}). On new shock samples the corner lowers ES but raises mean loss by "
                    f"{H['supCornerdMeanLo']}–{H['supCornerdMeanHi']} bn, and the optimal bank changes with the confidence "
                    "level and the sample.\n\n"
                    f"A **blend** weighting mean and tail equally ({H['supRef']}) is stable: at most "
                    f"{H['supRegretBlend0p5Max']}% regret across 3 new samples × 4 confidence levels. It beats equal "
                    f"allocation on mean and ES in {H['supDomBlendPoint']}/3 samples by point estimate, and in "
                    f"{H['supDomBlendCI']}/3 with 95% intervals" + f" (S = {H['supS']} per sample: ES 99% rests on {H['supTailNinetynine']} tail scenarios, so tail intervals are indicative).")
        ui.link("views/capital_allocation.py", "Frontiers, Pareto front and robustness", ":material/savings:")
    with right:
        if dv is not None:
            names = {"blend_w0.5_ES99_sample0": "blend (½ mean + ½ ES)", "corner_ES99_sample0": "ES 99% corner",
                     "mean_opt_sample0": "mean-loss optimum"}
            d = dv.copy()
            d["ref"] = d.reference.map(names)
            d["case"] = d.ref + " · sample " + d["sample"].astype(str)
            fig = C.errorbar_h(d.rename(columns={"d_mean": "x", "d_mean_lo": "lo", "d_mean_hi": "hi"}), "x", "lo", "hi", "case",
                               "Mean loss vs equal allocation on NEW shock samples (95% CI)", "CAD bn (negative = better)",
                               color_by="ref")
            ui.chart(fig, height=420)

else:
    with left:
        st.markdown("The audit tests the headline results:\n\n"
                    f"- **Uncertainty**: {H['audUncES099paramdraw']}% of the variance of ES comes from parameters and "
                    f"{'< 0.01' if R.get('audUncES099network', 1) < 0.01 else H['audUncES099network']}% from the unobserved network.\n"
                    "- **Estimators**: quantile-regression CoVaR is solved exactly (an LP certified optimal for every "
                    "fit); CoVaR is diagnostic only.\n"
                    "- **History**: four windows, zero defaults observed. The model over-predicts equity losses in 2008–09 "
                    "and 2020, and it cannot validate tail probabilities.\n"
                    "- **Optimality**: global on the grid only; the other optimisers are local.")
        ui.link("views/validation_audit.py", "Full verification scorecard", ":material/verified:")
        ui.link("views/reports.py", "Download the paper, report and slides", ":material/download:")
    with right:
        e18 = S.js("e18_audit/summary.json")
        if e18:
            u = {k: v for k, v in e18["uncertainty"].items() if isinstance(v, dict)}
            sh = pd.DataFrame({k.replace("_", " "): {"network": 100 * v["share_network"], "parameters": 100 * v["share_param_draw"],
                                                     "Monte Carlo": 100 * v["share_mc_rep"],
                                                     "residual": 100 * v["share_interaction_residual"]} for k, v in u.items()}).T
            fig = go.Figure()
            for k, c in enumerate(sh.columns):
                fig.add_trace(go.Bar(y=sh.index, x=sh[c], name=c, orientation="h",
                                     marker=dict(color=[C.CATEGORICAL[2], C.CATEGORICAL[0], C.CATEGORICAL[3], "#c4c9d1"][k])))
            fig.update_layout(barmode="stack", title="Where the uncertainty comes from (% of variance)", xaxis=dict(range=[0, 100]),
                              height=300)
            ui.chart(fig)

st.divider()
b1, _, b2 = st.columns([1, 4, 1])
b1.button("← Previous", on_click=go_to, args=(step - 1,), disabled=step == 0, width="stretch")
b2.button("Next →", on_click=go_to, args=(step + 1,), disabled=step == len(STEPS) - 1, type="primary", width="stretch")
ui.footer()
