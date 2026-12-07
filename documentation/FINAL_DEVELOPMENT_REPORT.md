# Final development report: Version 1

Date: 2026-12-07. This is independent academic research, framed as a hypothetical consulting engagement. It is not affiliated with any bank, OSFI or the Bank of Canada. All numbers below come from `results/` through `results/headline_numbers.json`. The paper and report quote the same values through `reports/paper/numbers.tex`.

## 1. Status
Version 1 is complete:
- **Experiments:** all 19 (e01–e19) have run in standard mode and are recorded in `results/manifest.json`.
- **Tests:** 186 passed, 0 failed (167 engine, 19 dashboard). `ruff check` is clean.
- **Deliverables:**

| Deliverable | Location | Size |
|---|---|---|
| Research paper | `reports/paper/main.pdf` | 38 pages |
| Consulting report (hypothetical engagement) | `reports/consulting/report.pdf` | 9 pages |
| Executive slides | `reports/slides/systemic_contagion.pptx` | 13 slides |
| Dashboard | `dashboard/` | 14 pages |
| Methodology, data dictionary, progress log, requirements matrix, Version 2 roadmap | `METHODOLOGY.md`, `documentation/`, `PROGRESS.md`, `EXTENSION_ROADMAP.md` | |

Launch the dashboard from the project root:
```bash
.venv/bin/python -m streamlit run dashboard/app.py
```

## 2. Findings by strength of evidence

### Verified
Each of these is computed exactly or with quantified Monte Carlo error, and checked by an independent test.

- **The direct interbank channel is weak for the reconstructed network.**
  - The spectral radius is ρ(M) = 0.139, with a range of 0.135–0.141 across the ensemble.
  - The linear propagation of losses through the network is therefore strongly damped.
  - This is conditional on the reconstructed exposures and the within-network share θ.
- **Fire sales drive systemic losses in the model.** In the severe-recession scenario, expected loss is 879 bn with fire sales and 285 bn without them.
- **Tail assumptions matter.** At equal variance, ES 99% is 732 bn under Gaussian shocks and 1,218 bn under Student-t shocks.
- **Engine correctness.** Each of the following agrees with an independent implementation:
  - clearing (an LP and a hand-written Picard iteration);
  - the fire-sale loss identity (≈ 1e−12);
  - capital neutrality;
  - CVaR, computed three ways;
  - optimality on the exhaustive grid;
  - the quantile-regression LP, checked against brute force.

  Serial and parallel runs are bit-for-bit identical.
- **The pure-tail capital optimum is a fragile corner (e18).**
  - ES99 is minimised by putting the whole budget in one bank.
  - Which bank that is changes with the confidence level and the shock sample.
  - Out of sample, this allocation raises mean loss sharply.
- **The blended mean–tail allocation (w = 0.5) is stable (e19).** This was tested on 3 new shock samples × 4 confidence levels:
  - the optimum moves by at most 10% of the budget;
  - keeping the reference blend costs at most 0.4% against each sample's best blend.

### Supported, with stated limits
- **The blend beats equal allocation.** It has lower mean loss and ES in 3/3 new samples by point estimate. The 95% CIs confirm this in 2/3 samples; in sample 1 the ES95 CI reaches +0.7 bn. Each e19 sample has 2,000 scenarios, so ES 99% and ES 99.5% rest on 20 and 10 tail scenarios; their intervals are indicative only.
- **The robust CVaR allocation beats equal allocation on tail risk, at the cost of average loss.**
  - Out of sample it improves ES by 16.7 bn (95% CI 12.1–21.7).
  - Its expected loss is higher: 722 bn, against 617 bn for equal allocation.
- **Policy ranking: market-liquidity tools beat bilateral exposure limits in the model.**
  - The costs of the liquidity requirement and of market purchases are not modelled.
  - These tools are therefore not like-for-like with the capital tools.
- **Parameters, not the network, dominate model uncertainty.** Parameters account for 99.8% of ES99 variance.

### Preliminary or diagnostic only (not used for conclusions)
- **CoVaR.**
  - Girardi–Ergün CoVaR is identical across banks. This is an artefact: each bank's own capped loss is included, and all banks share a common all-default tail.
  - The quantile-regression estimator is now certified as numerically optimal, but CoVaR is still labelled DIAGNOSTIC.
- **Systemic-importance rank correlations.** With n = 6, the 5% critical value of Spearman's ρ is about 0.89, so these are labelled LOW POWER.
- **Topology results.** These come from synthetic networks (SYNTHETIC) and say nothing directly about the Canadian system.

### Failed or negative
- **Historical validation.**
  - The model over-predicts equity losses in the GFC (64.9% model vs −24.3% realised log-return, in-sample) and in COVID (34.8% vs −23.9%, pseudo-out-of-sample).
  - It gets the sign wrong in 2022–23.
  - The oracle diagnosis places the main error in the macro-to-asset mapping. The model also has no interest-rate risk.
  - With zero observed defaults, tail probabilities cannot be validated.
- **Emergency liquidity assistance has no effect in the model, even in a pure funding run.** This is because liquidity shortfalls never trigger default in Version 1. It is a modelling artefact, not evidence about real facilities.
- **The 25% exposure limit does not bind.** It has no modelled effect.

## 3. What was not done
These items are recorded in `documentation/REQUIREMENTS_CHECKLIST.md`:
- liquidity-driven default;
- interest-rate risk;
- collateral and haircut dynamics;
- a dedicated minimum-capital-cost solver;
- non-performing loans and provisioning;
- notebooks;
- international systems;
- Numba.

Also not done: testing the blended allocation under alternative parameter calibrations. Parameter uncertainty dominates, so this is the most important open robustness check.

## 4. Version 2 sequence
`EXTENSION_ROADMAP.md` specifies each extension and the order. In summary:
1. liquidity-driven insolvency;
2. banking-book interest-rate risk;
3. estimated price impact and default costs;
4. a capital-cost solver on the mean–tail–cost Pareto surface, including recalibration tests of the blend;
5. the remaining items.

None of these has been started.

## 5. Publication status
- Nothing has been pushed to a remote repository or published externally.
- Raw data, logs and large result arrays are excluded by `.gitignore`. The exceptions are two small files the dashboard needs:
  - `results/dashboard/canadian_system.npz` (3 KB);
  - `results/e04_monte_carlo/losses.npz` (604 KB).
