"""Build the 12-13-slide deck (reports/slides/systemic_contagion.pptx) from results/ and figures/.

Every number comes from results/headline_numbers.json (written by build_numbers.py).
"""

from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
N = json.loads((ROOT / "results" / "headline_numbers.json").read_text())["formatted"]
ACCENT = RGBColor(0x25, 0x7D, 0xE0)
TEXT = RGBColor(0x19, 0x19, 0x19)
MUTED = RGBColor(0x66, 0x66, 0x66)
WARN = RGBColor(0xF4, 0x72, 0x30)
FOOT = ("Independent academic research - not affiliated with any bank, OSFI or the Bank of Canada. Interbank exposures RECONSTRUCTED; "
        "scenarios HYPOTHETICAL unless labelled estimated; probabilities are model outputs, not forecasts.")

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def text(slide, x, y, w, h, s, size=18, bold=False, color=TEXT, align=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    lines = s if isinstance(s, list) else [s]
    for k, line in enumerate(lines):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.text = line
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = color
        p.font.name = "Helvetica Neue"
        p.space_after = Pt(6)
        if align:
            p.alignment = align
    return tb


def slide(title, message, bullets=None, figure=None, notes="", fig_w=7.4):
    s = prs.slides.add_slide(BLANK)
    text(s, 0.5, 0.3, 12.3, 0.8, title, 28, True, TEXT)
    text(s, 0.5, 1.05, 12.3, 0.8, message, 17, False, ACCENT)
    if figure:
        path = FIG / f"{figure}.png"
        pic = s.shapes.add_picture(str(path), Inches(13.333 - fig_w - 0.4), Inches(1.9), width=Inches(fig_w))
        if pic.height > Inches(5.0):  # keep inside the slide
            ratio = Inches(5.0) / pic.height
            pic.height = Inches(5.0)
            pic.width = Emu(int(pic.width * ratio))
            pic.left = Inches(13.333 - 0.4) - pic.width
    if bullets:
        text(s, 0.5, 2.0, 13.333 - fig_w - 1.2 if figure else 12.3, 4.8, ["• " + b for b in bullets], 15)
    text(s, 0.5, 6.95, 12.3, 0.4, FOOT, 9, False, MUTED)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


# 1 title
s = prs.slides.add_slide(BLANK)
text(s, 0.8, 2.0, 11.5, 1.5, "Systemic Contagion in Canadian Banking", 40, True, TEXT)
text(s, 0.8, 3.2, 11.5, 1.0, "Spectral network theory, stochastic dynamics and robust capital allocation", 22, False, ACCENT)
text(s, 0.8, 4.4, 11.5, 0.6, f"Independent research  ·  Data as of {N['date']}  ·  Results mode: {N['mode']}", 16, False, MUTED)
text(s, 0.8, 6.2, 11.8, 0.8, FOOT, 11, False, WARN)

slide("The question", "Can one large Canadian bank's distress cascade, and where does a capital dollar cut tail risk most?",
      ["Big Six hold CAD " + N["totalAssets"] + " bn of assets (OSFI, observed)",
       "Two channels: direct interbank claims vs. common assets / fire sales",
       "Bilateral exposures are confidential → reconstruct an ensemble of plausible networks",
       "Deliverables: channel attribution, tail risk, robust capital allocation, policy ranking"],
      notes="Frame the three research questions. Emphasise what is observed vs reconstructed.")

slide("Data and model", "Public OSFI balance sheets + reconstructed network + one engine that balances its books exactly",
      ["Clearing: Eisenberg–Noe with Rogers–Veraart default costs",
       "Fire sales with price impact, deleveraging, wholesale runs",
       "Shocks calibrated to 2007–2026 market data; Gaussian, Student-t, jumps, regimes",
       "Macro scenarios via an estimated satellite panel (Driscoll–Kraay SEs)",
       f"Accounting checks pass on {N['bankMonthsChecked']} bank-months"],
      figure="f01_network", fig_w=6.0, notes="The network shown is the maximum-entropy reconstruction - not observed data.")

slide("Finding 1: the direct channel is weak", f"Spectral radius ρ(M) = {N['rho']} (ensemble {N['rhoEnsLo']}–{N['rhoEnsHi']}) ≪ 1",
      ["Interbank claims among the Big Six are small relative to equity",
       "First-order losses die out quickly through direct exposures",
       "Teaching network for contrast: ρ ≈ 1.43 → full cascade",
       "Unknown network barely moves tail losses"],
      figure="f05_spectral_radius_sensitivity", notes="ρ<1 is about the linear direct channel only - not overall stability.")

slide("Finding 2: fire sales drive systemic losses", f"Severe recession: expected loss {N['abcombinedmultilayerEL']} bn with fire sales vs {N['abnocontagionEL']} bn without",
      [f"Interbank only: {N['abdirectinterbankonlyEL']} bn ≈ no contagion",
       f"Common assets only: {N['abcommonassetsfiresalesonlyEL']} bn ≈ full model",
       f"Removing default costs: ES {N['abcombinedmultilayerES']} → {N['abcombinednodefaultcostsES']} bn",
       "Portfolios overlap strongly (cosine similarity ≥ 0.9 among the five largest)"],
      figure="f22_ablation", notes="Channel switch-off with common random numbers.")

slide("Finding 3: tail assumptions matter", f"ES 99%: {N['gaussianES99']} bn (Gaussian) vs {N['studenttES99']} bn (Student-t, same variance)",
      [f"Bank PDs: {N['gaussianPDmin']}–{N['gaussianPDmax']}% (Gaussian), {N['studenttPDmin']}–{N['studenttPDmax']}% (t)",
       f"Tail amplification (systemic ÷ direct ES): {N['gaussianAmp']} / {N['studenttAmp']}",
       "MC standard errors reported; convergence checked to 100k paths"],
      figure="f16_gaussian_vs_heavy", notes="Model outputs conditional on calibration - not forecasts.")

slide("Stress scenarios", f"Crisis probability from {N['scbaselineCrisis']}% (baseline) to {N['scmultifactorcrisisCrisis']}% (multi-factor)",
      ["Liquidity and multi-factor crises produce the largest tails",
       f"Statistically estimated VAR scenario: {N['scvarsevereestimatedCrisis']}% crisis probability",
       "Narrative scenarios are hypothetical; mapping estimated, overlays hypothetical"],
      figure="f21_stress_scenarios")

slide("Robust capital allocation", f"Tail-optimised allocation cuts out-of-sample ES by {N['optGainVsEqual']} bn vs equal (95% CI {N['optGainLo']}–{N['optGainHi']})",
      [f"Puts {N['optTopShare']}% of a CAD {N['budget']} bn budget in {N['optTopBank']}",
       "Holds on held-out networks never seen by the optimiser",
       f"But raises expected loss: {N['optrobustcvarmixtureEL']} bn vs {N['optequalEL']} bn (equal), {N['optaltminmeansystemicEL']} bn (mean-optimal)",
       "Non-convex problem: no global optimality claimed. Audited next."],
      figure="f17b_strategy_oos", notes="Objective choice is a policy decision: tail vs average.")

if "audArgmin99" in N:
    slide("Audit: is the tail optimum robust?", f"Always one bank ({N['audArgmin99']} at 99%), but which bank is not robust",
          [f"Grid ({N['audGridN']} allocations) argmin at 95% / 99% / 99.5%: {N['audArgmin95']} / {N['audArgmin99']} / {N['audArgmin995']}",
           f"New shock samples: {N['audSeedArgmins']}; held-out networks: all {N['audArgmin99'].split()[0]}",
           f"99% gap to runner-up ({N['audArgmin99RunnerUp']}): {N['audArgmin99RunnerUpGap']} bn, CI {N['audArgmin99GapLo']} to {N['audArgmin99GapHi']}",
           f"Why {N['audMechBank']}: PD {N['audMechBankPDbase']}% → {N['audMechBankPDalloc']}%, survives {N['audMechBankTailSurv']}% of tail; others still fail",
           f"Out of sample: ES {N['audOosmaxentgridargminES99dES']} bn vs equal, but mean {N['audOosmaxentgridargminES99Mean']} vs {N['audOosmaxentequalMean']} bn",
           f"Blend (w=0.5) {N['audBlend0p5']}: beats equal on ES and mean; 40% cap does not help"]
          + ([f"Blend is stable (e19): {N['supNSamples']} new samples × 4 levels move it ≤ {N['supLOneMax']}% of budget; "
              f"regret ≤ {N['supRegretBlend0p5Max']}% vs {N['supRegretCorner0p5Max']}% for the tail corner"]
             if "supLOneMax" in N else []),
          figure="f26_pareto_mean_vs_tail", fig_w=6.2,
          notes="Capital lowers systemic loss only by preventing defaults or fire sales; in the tail only concentration does that. Report the Pareto front, not a single 'best bank'.")
    slide("Audit: what else held up, and what did not", "Parameters, not the network, drive model uncertainty",
          [f"ES99 variance: parameters {N['audUncES099paramdraw']}%, network {N['audUncES099network']}%, Monte Carlo {N['audUncES099mcrep']}%",
           f"CoVaR identical across banks ({N['audCvgaussianbaselineGELo']} bn): self-inclusion of capped losses; ex-own-loss {N['audCvgaussianbaselineExLo']}–{N['audCvgaussianbaselineExHi']} bn",
           *([f"Quantile-regression CoVaR now certified: LP optimum matches brute force (gap ≤ {N['supCvidiosyncraticvolx3SMgapMax']})"]
             if "supCvidiosyncraticvolx3SMgapMax" in N else []),
           f"ELA has no effect even in a pure run ({N['audLiqpurefundingrunbaselineES']} vs {N['audLiqpurefundingrunELAcashliabilityES']} bn): no liquidity-driven default in model",
           f"Liquidity failure as default (first order): pure-run ES {N['audLiqpurefundingrunbaselineES']} → {N['audLiqpurefundingrunbaselineESfo']} bn, mean {N['audLiqpurefundingrunbaselineEL']} → {N['audLiqpurefundingrunbaselineELfo']} bn"],
          figure="f28_historical_contributions", fig_w=5.6,
          notes="ELA result is a modelling artefact, not evidence against liquidity facilities.")

slide("Policy ranking (modelled)", "Acting on market liquidity beats bilateral exposure limits",
      [f"Halve price impact: ΔES {N['polmarketstabilisationpurchasesRed']} bn",
       f"Liquidity requirement 2% TA: ΔES {N['polliquidityrequirement2pctTARed']} bn",
       f"+1pp RWA capital: ΔES {N['poluniformcapitalplus1ppRWARed']} bn (larger effect on mean)",
       f"25% exposure limit: ΔES {N['polexposurelimit25pctequityRed']} bn (does not bind)",
       "Costs to lending / incentives not modelled"],
      figure="f24_policy_comparison")

slide("Validation and limits", "Over-predicts deep downturns; misses rate-driven stress",
      [f"GFC (in-sample): model equity loss {N['histGFCEqLoss']}% vs realised log-return {N['histGFCEqReal']}%",
       f"COVID (pseudo-OOS): {N['histCOVIDEqLoss']}% vs {N['histCOVIDEqReal']}%",
       (f"Oracle (realised asset return imposed): GFC {N['audHistGFCOracleStochasticPct']}%, COVID {N['audHistCOVIDOracleStochasticPct']}%"
        " → macro mapping is the main source" if "audHistGFCOracleStochasticPct" in N else "Macro mapping is the main error source"),
       "2022–23 tightening: wrong sign. No interest-rate risk in the model",
       "Zero observed defaults → tail probabilities cannot be validated; nothing re-tuned to history"],
      figure="f21b_historical_validation")

slide("Conclusions and next steps", "Systemic risk among the Big Six is a common-asset problem, not a counterparty problem",
      ["Use the model for relative comparisons, not point forecasts",
       "Do not single out one bank from a tail optimiser; report the mean–tail trade-off",
       "Next: estimate price impact from Canadian transaction data",
       "Next: liquidity-driven default and rate risk",
       "Next: test the blended allocation under alternative parameter calibrations, with intervention costs",
       "Code, data provenance and every number reproducible: make standard"])

out = ROOT / "reports" / "slides" / "systemic_contagion.pptx"
out.parent.mkdir(parents=True, exist_ok=True)
# Neutral document metadata (the python-pptx template otherwise carries its own author / editor fields).
cp = prs.core_properties
cp.author = "Independent research project"
cp.last_modified_by = "Independent research project"
cp.title = "Systemic financial contagion: Canada's Big Six (independent research)"
cp.comments = "Model outputs conditional on documented assumptions; not affiliated with any bank or regulator."
prs.save(out)
print(f"wrote {out} ({len(prs.slides)} slides)")
