# CV and career materials

Every claim below is backed by code in this repository and by executed experiments. Numbers are taken from `results/headline_numbers.json` (generated, never typed by hand) or from the test log.

This is **independent research**. It is not employment, not a publication and not client work. Do not describe it as any of those, and do not imply any affiliation with the banks, OSFI or the Bank of Canada.

---

## Three CV bullets
* Built a reproducible systemic-risk engine for Canada's Big Six banks from public OSFI data. It combines Eisenberg–Noe/Rogers–Veraart clearing, common-asset fire sales with price impact, funding runs and heavy-tailed correlated shocks. Accounting losses reconcile to within 1e-12 in every scenario.
* Reconstructed unobserved interbank exposures as a maximum-entropy, sparse and structured network ensemble. A factorial experiment showed that parameter uncertainty, not network uncertainty, dominates tail-risk estimates.
* Formulated robust CVaR capital allocation under network uncertainty and tested it out of sample. An exhaustive 3,003-point grid audit explained why the tail-optimal allocation is a single-bank corner and showed that the choice of bank is not robust, so the analysis reports a mean–tail Pareto front rather than a single "optimal" bank.

## Longer technical description (about 150 words)
An independent research project on how losses propagate among Canada's six largest banks.
* **Data.** Public OSFI regulatory returns, Bank of Canada, Statistics Canada and market series, ingested with SHA-256 provenance.
* **Network.** Bilateral exposures are confidential, so the interbank network is reconstructed as an ensemble (maximum entropy, sparse, core–periphery and others).
* **Model.** A joint clearing and fire-sale engine (greatest clearing vector, default costs, deleveraging, wholesale runs) runs under Gaussian, Student-t, jump and regime shocks. A panel satellite model with Driscoll–Kraay errors links macro scenarios to the shocks.
* **Findings.** Direct interbank contagion is weak (spectral radius ≪ 1); fire sales and default costs drive tail losses.
* **Optimisation.** Capital allocation uses Rockafellar–Uryasev CVaR with common random numbers, held-out networks and an exhaustive-grid audit.
* **Honest negatives.** The tail optimum's choice of bank is not robust. CoVaR is uninformative here. The model misses rate-driven stress.
* **Engineering.** A Python package with a 150+-test suite (including independent re-derivations), a CLI, a Streamlit dashboard, and an auto-generated LaTeX paper and consulting report.

## LinkedIn project description
> **Systemic contagion risk in Canadian banking: independent research.**
> I built an open, reproducible model of how losses could spread among Canada's six largest banks, using only public data. Interbank exposures aren't public, so I reconstructed an ensemble of plausible networks and showed that conclusions are robust to that uncertainty.
> The main finding: amplification runs through banks selling the same assets, not through interbank loans.
> I also audited my own headline result. A "tail-optimal" capital allocation put everything in one bank; I proved why, and showed which bank is not robust, so I report the trade-off between average and tail losses instead.
> Python · NumPy/SciPy · CVXPY · statsmodels · Streamlit · LaTeX.
> *Independent academic work; not affiliated with any bank or regulator.*

## 30-second explanation
"I modelled contagion among Canada's Big Six banks from public OSFI data. Bilateral exposures are confidential, so I reconstructed many plausible networks. The direct interbank channel turns out to be weak; tail losses come from everyone selling the same assets. I then asked how a regulator should allocate a fixed capital budget. A tail-risk optimiser wants to put everything in one bank, but when I audited that with an exhaustive grid, *which* bank changed with the confidence level and the sample. So the honest output is a trade-off curve, not a single answer."

## Two-minute technical explanation
1. **Setup.** I use L[i,j] = what i owes j, with balance sheets from OSFI M4 and capital from BCAR. Within-Big-Six interbank totals are a calibrated share θ of reported positions, and the network is reconstructed by IPF maximum entropy plus sparse and structured alternatives.
2. **Engine.** Each round computes a provisional greatest clearing vector (Rogers–Veraart costs). Banks below 4% equity/assets sell to reach 4.5% at an exponential price impact, banks below 3% face a wholesale run, and defaulted banks liquidate. The identity *equity destroyed + creditor loss = shock + fire-sale + default costs* holds to machine precision.
3. **Results.** The spectral radius of the exposure matrix is about 0.14. Ablation shows that removing fire sales collapses losses while removing interbank links does nothing. Student-t shocks raise ES99 sharply relative to Gaussian at the same variance.
4. **Optimisation.** CVaR via Rockafellar–Uryasev with common random numbers, evaluated on new shocks and held-out networks. An exhaustive grid shows concentration helps the tail a little but hurts the mean, and the best bank is not stable. A short proof explains why: capital only reduces losses by preventing defaults or fire sales.
5. **Limits.** No liquidity-driven default (so liquidity assistance looks useless by construction), no rate risk (the 2022–23 sign error), calibrated price impact. Parameter uncertainty dwarfs network uncertainty.

## Five-minute research presentation script
1. **(0:00) Motivation.** Systemic risk is about correlation and amplification, not single-bank failure. Canada's Big Six are large and similar, and their bilateral exposures are confidential.
2. **(0:40) Data and reconstruction.** OSFI returns, the accounting checks, θ and the ensemble. "Exposures are reconstructed, not observed": say it explicitly.
3. **(1:20) Model.** Clearing, fire sales and runs. Show the loss identity and explain why consolidated loss avoids double counting.
4. **(2:00) Findings.** Spectral radius, ablation, heavy tails, scenarios. Fig. f22 and f16.
5. **(2:50) Capital allocation.** The optimiser, out-of-sample testing, then the audit: the Pareto front (f26), the caps (f27), and the fragile argmin. Make the point that objectives encode values.
6. **(3:50) Validation and limits.** Historical decomposition (f28): the mapping overshoots and there is no rate channel. Liquidity-driven default is missing. Parameter versus network uncertainty.
7. **(4:30) Takeaways.** Prioritise market-liquidity instruments (conditionally), avoid single-institution targeting from tail optimisers, and estimate price impact next.

## What not to claim
* That the model predicts Canadian bank failures, or that any named bank is "the most dangerous".
* That the optimiser found a global optimum, or that a single bank should receive capital.
* Causal effects from the satellite regression.
* That ELA is ineffective in reality.
