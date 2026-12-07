"""Methodology & limitations: metric glossary, model pipeline, limitations, full methodology, run manifest."""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402
import store as S  # noqa: E402
import streamlit as st  # noqa: E402
import ui  # noqa: E402

ui.page("Methodology & limitations",
        "What each metric means, how the pieces fit together, and what the model cannot tell you.",
        ["OBSERVED", "RECONSTRUCTED", "CALIBRATED", "HYPOTHETICAL", "SIMULATED", "SYNTHETIC"], eyebrow="Validation & documentation")

tab_g, tab_p, tab_l, tab_m, tab_r = st.tabs(["Metric glossary", "Model pipeline", "Limitations", "Full methodology", "Run manifest"])

GLOSSARY = [
    ("Systemic loss", r"\text{SL} = \underbrace{\textstyle\sum_i (E_i^0 - E_i^{+})}_{\text{equity destroyed}} + "
     r"\underbrace{\text{losses of outside creditors}}_{\text{external}}",
     "The headline loss variable. Interbank losses are transfers between banks and are not added twice. It decomposes "
     "exactly into direct shock + fire-sale losses + default costs (verified to about 1e−12)."),
    ("Value-at-Risk (VaR)", r"\mathrm{VaR}_\alpha = \inf\{\ell : P(\text{SL} \le \ell) \ge \alpha\}",
     "The loss exceeded with probability 1 − α. It says nothing about how bad losses are beyond that point."),
    ("Expected shortfall (ES, CVaR)", r"\mathrm{ES}_\alpha = \min_\eta \Big\{ \eta + \tfrac{1}{1-\alpha} E[(\text{SL}-\eta)^+] \Big\}",
     "The mean loss in the worst 1 − α of scenarios (Rockafellar–Uryasev). Coherent and convex, it is the objective "
     "of the capital optimisation. Reported with Monte Carlo standard errors."),
    ("Eisenberg–Noe clearing", r"p^* = \min\Big\{\bar p,\; \max\Big\{0,\; x + \Pi^\top p^*\Big\}\Big\}",
     "Each bank pays the lesser of what it owes and what it has. p̄ are nominal liabilities, Π relative liabilities and "
     "x external assets. The greatest fixed point is computed."),
    ("Rogers–Veraart default costs", r"p_i = \alpha x_i + \beta (\Pi^\top p)_i \quad \text{if bank } i \text{ defaults}",
     "Defaulting banks recover only α of external assets and β of interbank claims (α = 0.9, β = 0.95, CALIBRATED). "
     "These costs make default destroy value."),
    ("Spectral radius ρ(M)", r"M_{ij} = L_{ji}/E_i, \qquad \rho(M) = \max_k |\lambda_k(M)|",
     "The first-order loss multiplier of direct exposures under zero recovery. Below 1, small losses die out through "
     "direct links alone."),
    ("DebtRank", r"h_i(t+1) = \min\Big\{1,\; h_i(t) + \textstyle\sum_{j \in \text{active}} M_{ij}\, h_j(t)\Big\}",
     "The share of system equity lost through the network after an initial distress, with each node propagating once "
     "(Battiston et al. 2012)."),
    ("Fire-sale price impact", r"P_k = \exp(-\lambda_k\, Q_k)",
     "The price of marketable class k falls exponentially in cumulative sales Q_k. λ_k is CALIBRATED: for example, "
     "CAD 100 bn of sales moves government bonds 0.5%, corporate bonds 3% and equities 2%."),
    ("Marginal expected shortfall (MES)", r"\mathrm{MES}_i = E[\text{loss}_i \mid \text{SL} \ge \mathrm{VaR}_{95}]",
     "Bank i's expected loss when the system is in its worst 5%. This is the preferred per-bank tail measure here."),
    ("ΔCoVaR (quantile regression)", r"Q_q(\text{SL} \mid \text{loss}_i) = a + b\,\text{loss}_i, \quad "
     r"\Delta\mathrm{CoVaR}_i = b\,(\mathrm{VaR}_q(\text{loss}_i) - \mathrm{med}(\text{loss}_i))",
     "The estimate is solved exactly as a linear programme (Koenker–Bassett), and solver optimality is certified for "
     "every fit."),
    ("Crisis", r"\#\text{defaults} \ge 2 \;\lor\; \tfrac{\Delta E}{E} \ge 30\% \;\lor\; \tfrac{\text{assets of defaulted}}{\text{assets}} \ge 20\%",
     "A scenario counts as a systemic crisis if any of the three conditions holds."),
    ("Blended allocation objective", r"\min_{c \in \Delta_B}\; w\, E[\text{SL}(c)] + (1-w)\, \mathrm{ES}_\alpha(\text{SL}(c))",
     "This trades mean loss against tail loss over budget allocations c on the simplex. Regret = objective of the "
     "reference allocation minus the best objective on that sample, in % of the best."),
]
with tab_g:
    q = st.text_input("Filter metrics", "", placeholder="e.g. shortfall, clearing, CoVaR")
    for name, tex, txt in GLOSSARY:
        if q and q.lower() not in (name + txt).lower():
            continue
        with st.container(border=True):
            c1, c2 = st.columns([1, 2])
            c1.markdown(f"**{name}**")
            c1.caption(txt)
            c2.latex(tex)

with tab_p:
    st.graphviz_chart("""
digraph G { rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11,
  color="#c4c9d1", fillcolor="#f4f6f9"]; edge [color="#8a93a1"];
  osfi [label="OSFI M4 / BCAR\\n(OBSERVED)", fillcolor="#e7f3ec"]; macro [label="BoC / StatCan / FRED series\\n(OBSERVED)", fillcolor="#e7f3ec"];
  recon [label="Max-entropy + ensemble\\nbilateral exposures\\n(RECONSTRUCTED)", fillcolor="#efebfb"];
  shocks [label="Shock models: Gaussian, t,\\njump, regime (CALIBRATED)", fillcolor="#fdf6e0"];
  scen [label="Stress scenarios\\n(HYPOTHETICAL)", fillcolor="#fdf1dc"];
  engine [label="Joint engine: EN/RV clearing\\n+ fire sales + runs", fillcolor="#e6effb"];
  risk [label="Losses, VaR/ES, PD, MES,\\nCoVaR (SIMULATED)", fillcolor="#e6effb"];
  alloc [label="Capital allocation:\\ngrid, robust ES, blends", fillcolor="#e6effb"];
  audit [label="Audit & validation\\n(e18, e19, tests)", fillcolor="#f7f7f8"];
  osfi -> recon; osfi -> engine; recon -> engine; macro -> shocks; macro -> scen; shocks -> engine; scen -> engine;
  engine -> risk; risk -> alloc; risk -> audit; alloc -> audit; }
""", width="stretch")
    st.markdown("""
**One-period structure.** A one-year shock hits asset values. Banks below the leverage trigger sell marketable assets,
which moves prices for everyone. Wholesale funding runs on banks below the run trigger. Payments clear with default
costs. The process repeats until the default set and sales stop changing. Every number on this site comes from that loop,
run on the same seeded scenarios.

**Experiments.** e01–e19 are registered in `src/systemic_risk/reporting/experiments.py`. Each is recorded in
`results/manifest.json` with its seed, parameters, outputs and runtime.
""")

with tab_l:
    LIMITS = [
        ("Bilateral exposures are reconstructed, not observed", "RECONSTRUCTED",
         "Direct-contagion results are conditional on the within-network share θ and the reconstruction method. The audit "
         "finds that network uncertainty explains almost none of the variance of ES, but no single reconstruction is the "
         "truth."),
        ("Calibrated, not estimated, market-liquidity parameters", "CALIBRATED",
         "Price impact and recovery rates are the most influential parameters (Morris μ*) and the least observed."),
        ("Off-balance-sheet and cross-border exposures are absent", "OBSERVED",
         "Derivatives, guarantees, foreign subsidiaries and non-bank counterparties are outside the model."),
        ("One-period model", "SIMULATED",
         "There are no earnings, management actions or central-bank backstops beyond the explicit policy experiments."),
        ("Liquidity does not cause default", "SIMULATED",
         "A solvent bank that cannot meet run-offs is flagged, not defaulted. ELA effects are therefore near zero by "
         "construction (Version 2, roadmap §1)."),
        ("Scenarios are hypothetical; macro mapping is reduced-form", "HYPOTHETICAL",
         "There is no causal identification. Large scenarios extrapolate beyond the estimation sample."),
        ("Historical validation has very low power", "OBSERVED",
         "There are four windows and zero observed defaults, so tail probabilities cannot be validated."),
        ("Optimisation results are sample- and objective-dependent", "SIMULATED",
         "The ES-optimal corner is not robust. The blended allocation is robust across seeds and confidence levels, but "
         "was tested only under one scenario and the maxent network."),
        ("Accounting equity is not regulatory capital", "OBSERVED",
         "CET1 is used only for the capital-shortfall approximation."),
        ("Synthetic topology results do not transfer", "SYNTHETIC",
         "The synthetic systems have ρ(M) > 1 in every run. The Canadian system has ρ(M) ≈ 0.14."),
    ]
    for t, lab, txt in LIMITS:
        st.markdown(f"**{t}** &nbsp; {ui.badge(lab)}  \n{txt}")
    ui.callout("Claims this project does not make",
               "<ul><li>It makes no real-world default forecast.</li>"
               "<li>It claims no causal effect of macro variables.</li>"
               "<li>It claims no global optimality beyond the discrete grid.</li>"
               "<li>It does not claim that the reconstructed exposures are the true ones.</li>"
               "<li>It claims no affiliation with or endorsement by any bank, OSFI or the Bank of Canada.</li></ul>",
               kind="caveat")

with tab_m:
    text = (S.ROOT / "METHODOLOGY.md").read_text()
    parts = re.split(r"(?m)^## ", text)
    st.markdown(parts[0])
    for part in parts[1:]:
        title, _, body = part.partition("\n")
        with st.expander(title.strip(), expanded=False):
            st.markdown(body)
    dd = S.ROOT / "documentation" / "DATA_DICTIONARY.md"
    if dd.exists():
        with st.expander("Data dictionary", expanded=False):
            st.markdown(dd.read_text())

with tab_r:
    m = S.manifest()
    if m:
        st.markdown(f"Mode **{m.get('mode')}** · started {m.get('started_utc', '')[:16].replace('T', ' ')} UTC")
        rows = [{"experiment": k, "completed (UTC)": v.get("completed_utc", "")[:16].replace("T", " "), "seed": v.get("seed"),
                 "runtime (s)": float(v.get("runtime_s") or 0), "outputs": len(v.get("outputs", []))}
                for k, v in m.get("experiments", {}).items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={"runtime (s)": st.column_config.NumberColumn(format="%.1f")})
        env = m.get("environment", {})
        st.caption("Environment: " + ", ".join(f"{k} {v}" for k, v in env.items() if k in ("python", "numpy", "scipy", "pandas", "networkx")))
        ui.raw(m, "Raw run manifest (JSON)")
    else:
        st.info("results/manifest.json not found.")
ui.footer()
