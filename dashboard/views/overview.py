"""Executive overview: the research question, headline numbers and the five findings, each with its evidence."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import store as S  # noqa: E402
import streamlit as st  # noqa: E402
import ui  # noqa: E402

ui.page("Systemic contagion in Canadian banking",
        "How would losses spread through Canada's six largest banks, and where would extra capital do the most good? "
        "A network, contagion and capital-allocation study built on public OSFI data.",
        ["OBSERVED", "RECONSTRUCTED", "CALIBRATED", "SIMULATED"], eyebrow="Research platform · Version 1")

H = S.headline()
R = S.headline_raw()
mc = S.js("e04_monte_carlo/summary.json")
sp = S.js("e02_network_spectral/summary.json")
e18 = S.js("e18_audit/summary.json")
e19 = S.js("e19_audit_supplement/summary.json")
if not H or mc is None or sp is None:
    ui.missing("Core results (headline_numbers.json, e02, e04)")
    st.stop()

c1, c2 = st.columns([3, 2], gap="large")
with c1:
    st.markdown(
        "This platform reports a **multi-channel contagion model** of the Big Six:\n"
        "- **Interbank defaults**: Eisenberg–Noe clearing with Rogers–Veraart default costs.\n"
        "- **Fire sales** of common assets, with price impact.\n"
        "- **Wholesale funding runs.**\n\n"
        "The model is driven by **calibrated one-year asset-class shocks**. It asks three questions:\n"
        "1. Do direct exposures amplify losses?\n"
        "2. How large is the simulated systemic tail?\n"
        "3. How should a fixed capital budget be allocated across banks?\n\n"
        "Every figure is read from pre-computed, seeded experiments (`results/`). The paper, the consulting report and "
        "this site share one number file.")
with c2:
    with st.container(border=True):
        st.markdown("**Start here**")
        ui.link("views/guided_tour.py", "Guided demonstration (7 steps, ~5 min)", ":material/tour:")
        ui.link("views/contagion_simulator.py", "Run a stress test yourself", ":material/bolt:")
        ui.link("views/reports.py", "Download paper, report & slides", ":material/download:")

st.subheader("The system")
ui.kpis([
    ("Big Six total assets · CAD bn", H["totalAssets"], f"OBSERVED. OSFI M4 balance sheets, month-end {H['date']}."),
    ("Shareholders' equity · CAD bn", H["equity"], "OBSERVED. OSFI M4, incl. preferred shares and NCI."),
    ("Interbank exposures · CAD bn", H["interbankWithin"],
     "RECONSTRUCTED. Observed interbank totals × calibrated within-network share θ = 0.25; bilateral split by maximum entropy."),
    ("Spectral radius ρ(M)", H["rho"],
     f"RECONSTRUCTED. ρ(M) < 1 means direct exposures alone do not amplify a small equity loss. "
     f"Range over the reconstruction ensemble: {H['rhoEnsLo']}–{H['rhoEnsHi']}."),
])
st.subheader("Simulated one-year systemic risk")
st.caption("SIMULATED: 20,000 scenarios per shock model on the reconstructed network. Systemic loss = equity "
           "destruction + losses to outside creditors (CAD bn). These are model outputs, not forecasts.")
ui.kpis([
    ("ES 99% · Student-t · CAD bn", f"{H['studenttES99']} ± {H['studenttES99se']}",
     "Mean loss in the worst 1% of scenarios, ± one Monte Carlo standard error."),
    ("ES 99% · Gaussian · CAD bn", f"{H['gaussianES99']} ± {H['gaussianES99se']}",
     f"Same, with thin-tailed shocks: {1 - R['gaussianES99'] / R['studenttES99']:.0%} lower than with Student-t "
     "shocks, so the shock distribution matters."),
    ("Crisis prob. · Student-t", f"{H['studenttCrisis']}%",
     "Share of scenarios with a systemic crisis: ≥ 2 defaults, or ≥ 30% of aggregate equity destroyed, or defaulted "
     "banks holding ≥ 20% of system assets."),
    ("Crisis prob. · severe recession", f"{H['scsevererecessionCrisis']}%",
     "HYPOTHETICAL GFC-scale scenario (GDP −5%, unemployment +4 pp, house prices −15%)."),
])

st.subheader("Five findings and their evidence")
heavy = [R[f"{d}ES99"] for d in ("studentt", "jump", "regime")]
net_share = "< 0.01%" if R.get("audUncES099network", 1) < 0.01 else f"{H['audUncES099network']}%"
heavy_lo, heavy_hi = min(heavy), max(heavy)
blend = e19["blend_robustness"] if e19 else None
f1, f2 = st.columns(2, gap="medium")
with f1:
    ui.callout("1 · Direct interbank exposures do not drive the tail; fire sales do",
               f"ρ(M) = {H['rho']} &lt; 1 in every reconstructed network. In the severe-recession ablation, removing "
               f"interbank links barely moves ES 99% ({H['abcombinedmultilayerES']} vs "
               f"{H['abcommonassetsfiresalesonlyES']} bn with fire sales only). Removing fire sales cuts it to "
               f"{H['abdirectinterbankonlyES']} bn. <i>Evidence: Network &amp; spectral; Policy &amp; sensitivity.</i>")
    ui.callout("2 · The tail is heavy and depends on the shock model",
               f"ES 99% is {H['gaussianES99']} bn with Gaussian shocks and {heavy_lo:,.0f}–{heavy_hi:,.0f} bn with "
               f"Student-t, jump and regime-switching shocks, all calibrated to the same data. Every tail measure has "
               f"a Monte Carlo standard error and is flagged reliable only with ≥ 50 tail scenarios. "
               f"<i>Evidence: Monte Carlo risk.</i>")
    ui.callout("3 · Parameter uncertainty dwarfs network uncertainty",
               f"Across a factorial of {H['audUncNNetworks']} reconstructed networks × parameter draws × Monte Carlo repetitions, "
               f"{H['audUncES099paramdraw']}% of the variance of ES 99% comes from parameter draws and "
               f"{net_share} from the network. The unobserved bilateral exposures matter less than "
               f"recovery rates and price impact. <i>Evidence: Model validation &amp; audit.</i>")
with f2:
    if blend:
        ui.callout("4 · A tail-optimal capital allocation is a corner and does not dominate equal allocation",
                   f"Minimising ES 99% puts the whole CAD {H['budget']} bn in one bank ({H['audArgmin99']}). On three "
                   f"new shock samples it lowers ES versus equal allocation but raises mean loss by "
                   f"{H['supCornerdMeanLo']}–{H['supCornerdMeanHi']} bn. Which bank is optimal changes with the "
                   f"confidence level and the shock sample. <i>Evidence: Capital allocation; audit.</i>", kind="negative")
        ui.callout("5 · A blended mean/ES allocation is stable and beats equal allocation on point estimates",
                   f"Weighting mean and ES 99% equally gives {H['supRef']} (CAD bn). On {H['supNSamples']} new shock "
                   f"samples × 4 confidence levels, it costs at most {H['supRegretBlend0p5Max']}% relative to each "
                   f"sample's best blended allocation. It has lower mean loss and ES than equal allocation by point "
                   f"estimate in {H['supDomBlendPoint']}/3 samples, and by 95% interval in {H['supDomBlendCI']}/3 (S = {H['supS']} per sample: ES 99% rests on {H['supTailNinetynine']} tail scenarios, so tail intervals are indicative). "
                   f"<i>Evidence: Capital allocation → Robustness.</i>")
    ui.callout("Limits of what this shows",
               "<ul><li>Bilateral exposures are reconstructed, not observed.</li>"
               "<li>Scenarios are hypothetical; probabilities are model-conditional.</li>"
               "<li>Four historical windows cannot validate tail probabilities, and no Big Six bank defaulted in any "
               "of them.</li>"
               "<li>No causal identification is claimed for the macro mapping.</li>"
               "<li>Grid optima are global only on the grid.</li></ul>",
               kind="caveat")

st.subheader("How to read the labels")
st.caption("Every page header, chart and KPI states what kind of number it shows.")
ui.status_legend()
ui.footer()
