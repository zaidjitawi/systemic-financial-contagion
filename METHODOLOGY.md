# Methodology

Technical reference for every model in `src/systemic_risk/`. Section numbers are cited in code docstrings.
Results are in `results/` and summarised in `README.md` and `reports/`. Independent academic research. The project is not affiliated with any bank, OSFI or the Bank of Canada, and uses no confidential data.

---

## 1. Conventions

| Symbol | Meaning | Units |
|---|---|---|
| $n$ | number of banks (Big Six: RBC, TD, BMO, BNS, CIBC, NBC). Everything outside the six is the **outside node**: external creditors, external assets and markets | – |
| $L_{ij}$ | nominal interbank liability: **bank *i* owes bank *j*** | CAD bn |
| $\bar p_i = \sum_j L_{ij} + \ell^{ext}_i$ | total nominal liabilities | CAD bn |
| $\Pi_{ij} = L_{ij}/\bar p_i$ | relative liability matrix (row-substochastic) | – |
| $H_{ik}$ | holdings of external asset class $k$, at initial price 1 | CAD bn |
| $x_i=\sum_k H_{ik}$ | external assets | CAD bn |
| $E_i = x_i + \sum_j L_{ji} - \bar p_i$ | book equity (**derived**: external liabilities are set so the identity holds exactly) | CAD bn |
| $\ell^{ext}_i = \ell^{stable}_i + \ell^{wholesale}_i$ | external liabilities split into stable (deposits, other) and runnable wholesale funding | CAD bn |

Row sums of $L$ are interbank liabilities; column sums are interbank assets. The diagonal is zero.
All monetary quantities are in CAD billions. Shocks are gross multipliers on asset values (log-returns in the shock model).

**Data status labels** are used everywhere (figure footnotes, JSON outputs, `FinancialSystem.data_status`):
*observed* (public returns), *reconstructed* (estimated from observed marginals), *calibrated* (assumption chosen to match a moment or a literature value), *synthetic* (simulated institutions), *hypothetical* (designed scenario inputs), *simulated* (model output).

## 2. Data

### 2.1 Sources (all public; provenance with URL, retrieval time and SHA-256 in `data/metadata/provenance/`)
* **OSFI financial data for banks** (open data CKAN): M4 balance sheet (monthly), BCAR capital (quarterly), leverage-ratio return (quarterly).
* **Bank of Canada Valet**: Government of Canada yields, Bank Rate (the overnight-rate proxy is Bank Rate − 25 bp, to obtain a long history), and other series.
* **Statistics Canada**: real GDP, unemployment rate, CPI, house prices.
* **FRED**: Moody's BAA–10y spread (`BAA10Y`), used as a long-history credit-spread proxy. The ICE BofA OAS series on FRED have only ~3 years of public history.
* **Yahoo Finance**: monthly prices for the six banks' equity, the S&P/TSX Composite, and the XBB, XCB and XRE ETFs.

Series retrieval is logged in `data/metadata/series_verification.json`. Anything that failed was replaced by a documented alternative, never filled with invented values.

### 2.2 OSFI processing
M4 line codes are mapped to model classes in `data/osfi.py::M4_CODES`. Accounting checks run on every month and bank: assets equal liabilities plus equity within 2%, no double counting, positive equity. They are tested in `tests/test_integration_empirical.py`.
BCAR RWA changed code in 2026, so RWA is coalesced from codes 1202 → 1472 → 1200, and CET1 = ratio × RWA. Fiscal quarters are mapped to calendar quarter-ends assuming an October 31 fiscal year-end, which holds for all six banks.

### 2.3 Canadian system construction (`balance_sheets/canadian.py`)
1. The latest month for which all six banks report is selected.
2. External assets are mapped to ten classes: cash, government bonds, secured repo, corporate bonds, equities, residential mortgages, CRE, corporate loans, consumer loans, other.
3. **Interbank marginals.** OSFI reports deposits with and loans to *all* regulated deposit-taking institutions, not to the other five Big Six banks. A within-network share θ (baseline 0.25, *calibrated*; sensitivity θ ∈ [0.05, 0.6]) scales the aggregate: $T=\theta\cdot\min(\sum A^{ib},\sum L^{ib})$. Bank-level marginals are proportional to the reported amounts. The remainder of interbank exposure is treated as outside-node exposure.
4. Wholesale funding = repo + borrowed money + fixed-term "other" deposits + outside interbank liabilities. Stable funding is the remainder.
5. External liabilities are set as $\ell^{ext}=x+\sum_j L_{ji}-\sum_j L_{ij}-E$, so the balance-sheet identity holds exactly.

## 3. Network reconstruction (`reconstruction/`)
Bilateral exposures among the Big Six are **not public**, so every network in this project is reconstructed.

### 3.1 Feasibility
A matrix with zero diagonal and given marginals $(r,c)$ exists iff a max-flow / transportation LP is feasible. This is checked with HiGHS. Infeasible inputs raise `InfeasibleMarginals`; they are never patched silently.

### 3.2 Maximum entropy
$\min \sum L_{ij}\ln(L_{ij}/Q_{ij})$ subject to the marginals and $L_{ii}=0$, with prior $Q=rc^\top$, solved by iterative proportional fitting (IPF). The result is the densest, most "diversified" network. Anand, Craig & von Peter (2015) show maximum entropy tends to **under**state contagion.

### 3.3 Sparse ("minimum-density") reconstruction
The constraint matrix of the transportation polytope has rank ≤ 2n − 1, so a basic feasible solution from a simplex method has at most 2n − 1 links. Random cost vectors give different vertices. This guarantees sparsity but is a **heuristic**, not the exact NP-hard minimum-density solution. Anand et al. (2015) show sparse reconstructions tend to **over**state contagion, so the two methods bracket the plausible range.

### 3.4 Ensemble
`generate_ensemble` produces maxent plus several families: random feasible (Gamma-noise prior + IPF), sparse vertices, core–periphery, concentrated, and a fitness model. All have the same marginals.
For the optimisation experiments, the maxent network plus a random permutation of the other members are split into *training* networks (used by the optimiser) and disjoint *held-out* networks (used only for evaluation). Spread across members is reported as **reconstruction uncertainty**, separate from Monte Carlo error.

### 3.5 Synthetic topologies (`networks/topologies.py`)
These are used only in synthetic experiments. Supports: complete, Erdős–Rényi, scale-free, small-world, sparse ring, core–periphery, modular, hub-and-spoke. IPF fills the support with exact marginals.
If marginals are infeasible on the support, random links are added and the number added is recorded (`augmented_links`).
For **density sweeps** this augmentation can overshoot the requested density, so `density_controlled_network` is used instead. It starts from a feasible sparse backbone (§3.3) and adds uniformly random links until the realised density equals the target exactly. Realised density is then monotone in the requested density (tested).

## 4. Spectral analysis and network metrics

### 4.1 Exposure matrix
$M_{ij} = L_{ji}/E_i$ is the loss to bank *i*'s equity, in units of its equity, per unit of equity lost by debtor *j*, under zero recovery and linear propagation.
With $h_t$ the vector of relative equity losses, linear DebtRank-type propagation gives $h_{t+1}=Mh_t$. The **Perron root** ρ(M) governs first-order amplification: if ρ < 1, small shocks die out through the direct-exposure channel alone.
ρ < 1 does **not** imply stability of the full model, because fire sales, runs and default costs are nonlinear and are not in $M$.

### 4.2 Eigen-sensitivity
For a simple Perron root with right eigenvector $v$ and left eigenvector $u$, $\partial\rho/\partial M_{ij} = u_i v_j / u^\top v$.
Because row *k* of $M$ scales as $1/E_k$, $\partial\rho/\partial E_k = -\rho\,u_k v_k/(E_k\,u^\top v)$. The analogous expression holds for exposures.
Both are verified against central finite differences in `tests/test_spectral_debtrank.py`. Transient growth $\max_t\|M^t\|$ and a non-normality index are also reported, because non-normal $M$ can amplify transiently even when ρ < 1.

### 4.3 Network metrics
Degree, strength, betweenness, clustering, eigenvector/PageRank/Katz centrality, HHI concentration, core–periphery fit (Craig–von Peter error score), modularity and robustness curves.
Orientation matters: **centrality on $G_L$ (who owes whom) measures debtor importance; on the reversed graph it measures creditor exposure.** `networks/metrics.py` documents which graph each metric uses.

## 5. Clearing (`clearing/eisenberg_noe.py`)
Eisenberg & Noe (2001): $p = \min\{\bar p,\ \max\{0,\ x + \Pi^\top p\}\}$.
With Rogers & Veraart (2013) default costs, a defaulting bank realises only $\alpha x + \beta\,\Pi^\top p$, with baseline α = 0.9 and β = 0.95.

* **Default-set algorithm** (primary). Iterate: given the default set $D$, solve the linear system for $p_D$ with $p_{\neg D}=\bar p$, then update $D$. This converges in at most *n* iterations to the **greatest** clearing vector. It is batched over scenarios with `np.linalg.solve`.
* **Picard iteration** from $\bar p$ (monotone decreasing; cross-check).
* **LP** (EN case): maximise $\sum p$ subject to the clearing constraints (HiGHS). Its solution coincides with the greatest clearing vector.

Tests cover analytic 2- and 3-bank cases, property-based agreement of all three methods (Hypothesis), monotonicity in $x$, and uniqueness under regularity.
`fixed_recovery_cascade` implements the Furfine-type sequential default cascade (fixed recovery rate) for comparison.

## 6. DebtRank (`contagion/debtrank.py`)
* **Original** (Battiston et al. 2012). States are undistressed, distressed or inactive. Each distressed node propagates distress **once**: $h_i(t+1)=\min\{1, h_i(t)+\sum_{j\in D(t)} M_{ij}h_j(t)\}$.
* **Linear / differential** (Bardoscia et al. 2015). Shocks propagate along increments, $\Delta h(t+1) = M\,\Delta h(t)$, capped at 1. Repeated propagation is allowed.

The importance of bank *k* is the economic value lost after an initial shock to *k* (default: full equity loss).

## 7. Common-asset contagion (fire sales)

### 7.1 Price impact (`fire_sales/price_impact.py`)
Price of marketable class *k* after cumulative sales $Q_k$ (CAD bn at initial price):
* exponential (baseline): $P_k = P^s_k e^{-\lambda_k Q_k}$;
* linear: $P_k = P^s_k\max(0, 1-\lambda_k Q_k)$;
* square-root: $P_k = P^s_k\max(0, 1-\lambda_k\sqrt{Q^\star Q_k})$ with $Q^\star$ = 100.

$\lambda_k$ is **calibrated**, not estimated:

| Class | λ |
|---|---|
| cash, repo | 0 (repo runs off at par) |
| government bonds | 0.5% per CAD 100 bn |
| corporate bonds | 3% per 100 bn |
| equities | 2% per 100 bn |
| loan classes | non-marketable (held to resolution) |

These are of the order used in Greenwood, Landier & Thesmar (2015) and Cont & Schaanning (2017). A global `impact_scale` multiplier is varied in sensitivity analysis and phase diagrams.

### 7.2 Liquidation behaviour
* **Deleveraging** (Cifuentes–Ferrucci–Shin threshold rule). A bank whose equity/total assets falls below the trigger (0.040) sells enough to restore the target (0.045). Proceeds repay debt, shrinking the balance sheet.
* **Wholesale run.** If equity/TA < 0.030, a share 0.25 of remaining wholesale funding is withdrawn each round and must be met from cash or sales.
* **Resolution.** Defaulted banks liquidate 0.5 of remaining marketable holdings per round; the proceeds stay in the estate.
* **Strategies:**
  * *pecking order* (cash → government bonds → repo → corporate bonds → equities);
  * *proportional*;
  * *least impact* (sell where λ is smallest);
  * *optimized*: minimise own price impact; solved by KKT water-filling for the exponential law.

### 7.3 Joint engine (`fire_sales/engine.py`)
The module docstring gives the full round structure: provisional clearing → triggers → cash needs → sales → impact → execution at the post-impact price → repayment → repeat. Interbank clearing payments are recomputed as a **valuation** each round, never executed as cash flows, so nothing is settled twice.

Loss identity (tested to ~1e-12):
$\sum_i(E^0_i-E^{+}_i) + L^{ext} = \text{shock loss}+\text{fire-sale loss}+\text{default costs}.$

**Systemic loss** = equity destruction + external creditor loss. This consolidated loss nets interbank transfers to avoid double counting.
When capital is injected, losses are measured against the **recapitalised** baseline, so the injected capital itself never counts as a reduction in loss.

## 8. Stochastic shocks (`stochastic/`)
The shock vector has two parts: log-returns for asset classes (common to all banks for marketable classes) and bank-specific log-returns on illiquid loan books. They are drawn jointly:

* **Gaussian** with calibrated covariance;
* **Student-t** (ν = 4; scaled to the same covariance);
* **jump-diffusion** (Gaussian + compound Poisson jumps; variance-matched);
* **two-regime** (crisis regime with higher vol and correlation; probability-weighted).

**Calibration** (§`stochastic/calibration.py` docstring). Monthly data 2007–2026:
* The bank asset factor is the deleveraged bank equity return $(E/A)\,r^E$, with volatility ≈ 0.9% per year. The Merton (1974) cross-check gives ≈ 1.0%.
* Marketable-class vols and correlations come from the ETF and index series. Bond vols are scaled by 0.5, because ETF duration exceeds the duration of bank bond books.
* Loan classes are multiples of the bank factor (residential 0.6, CRE 1.8, corporate 1.2, consumer 1.5; mutual correlation 0.8). These multiples are **calibrated**.
* `match_asset_vol` rescales class vols so that the mean model-implied bank asset vol equals the mean equity-implied asset vol. This moment-matching keeps unconditional PDs plausible.

Correlation matrices are repaired with Higham's (2002) nearest-correlation algorithm and optional shrinkage. Random streams use `numpy.random.SeedSequence`, one independent child stream per batch and worker, so results are reproducible and independent of parallelism.

## 9. Econometrics and scenarios (`econometrics/`)
* **Stationarity**: ADF and KPSS on all macro series. Differences or growth rates are used where needed.
* **Satellite model**: a panel of the six banks' quarterly deleveraged returns on GDP growth, Δunemployment, Δpolicy rate, ΔGoC10y, house-price growth, Δcredit spread and ΔVIX. It uses bank fixed effects and Driscoll–Kraay (1998) standard errors.
  * Estimation window is 2007–2019; 2020+ is held out (chronological split, no look-ahead).
  * Diagnostics: VIF, Breusch–Pagan, Ljung–Box.
  * The coefficients are **reduced-form associations, not causal effects.**
* **Asset-class regressions** map macro variables to marketable-class returns.
* **VAR** on macro variables, with lag order chosen by BIC and stability checked. Its 1% quantile GDP path defines the only **statistically estimated** scenario, `var_severe_estimated`.
* **Scenario mapping** (`MacroMapping`):
  * Marketable classes use their regression predictions.
  * Loan classes use a standardised-shift rule: loan class *k* receives $m_k\,\sigma$-scaled multiples of the predicted bank asset return.
  * An earlier "moment-match" approach could produce loan *gains* in recessions and was rejected.
  * Overlays (e.g. extra mortgage loss in a housing crash) and engine overrides (market illiquidity, run rates) are **hypothetical**.
  * Every scenario stores its decomposition into estimated and hypothetical parts.

## 10. Risk metrics (`risk_metrics/measures.py`)
* **VaR / ES** at 95, 99 and 99.5% on systemic loss. ES uses the Rockafellar–Uryasev estimator.
  * Standard errors use the influence-function formula.
  * Bootstrap confidence intervals are optional, with block bootstrap available.
  * The number of tail observations is reported, and tails with fewer than 50 observations are flagged unreliable.
* **PD**: per-bank default frequency. **Joint PD**: conditional default matrix $P(D_j\mid D_i)$, NaN where $P(D_i)=0$.
* **Crisis** (configurable `CrisisDefinition`): at least 2 defaults, **or** ≥ 30% aggregate equity destroyed, **or** defaulted banks holding ≥ 20% of system assets.
* **Capital shortfall**: $\sum_i\max(0, k\cdot TA_i^{fin} - E_i^+)$ for a leverage-type ratio *k*. **CET1 breach** is approximated by assuming equity losses reduce CET1 one-for-one with RWA unchanged, which is a labelled approximation. **Tail amplification ratio** = ES of systemic loss ÷ ES of direct shock loss.

### 10.4 MES and CoVaR
* **MES** (Acharya et al. 2017): $E[\text{loss}_i\mid\text{system loss}\ge\text{VaR}_{95}]$.
* **CoVaR** (Adrian & Brunnermeier 2016), simulation analogue with the Girardi–Ergün (2013) conditioning $\{\text{loss}_i\ge\text{VaR}_q(\text{loss}_i)\}$. ΔCoVaR is relative to the median state (losses between their 45th and 55th percentiles).
* **Observed limitation (corrected diagnosis, §14.2).** The inequality-conditioned CoVaR is identical across banks. The distress sets are **not** identical (they are distinct, with Jaccard overlap of about 0.4–0.6). The cause is that system loss includes the conditioning bank's own capped loss, and the upper 5% of every distress set consists of the same all-default scenarios. Two variants are bank-specific: CoVaR computed on system loss *excluding* the bank's own loss, and quantile-regression ΔCoVaR. Both are reported in e18. MES remains the preferred per-bank tail measure.

## 11. Capital allocation (`optimization/capital.py`)

### 11.1 Problem
Choose injections $c\ge 0$, $\sum c_i\le B$, to minimise ES$_\alpha$ (α = 0.99) of systemic loss under a stress distribution.
Injections are cash plus equity. Losses are measured against the recapitalised baseline. Scenarios are common random numbers (CRN) across allocations.
* *Mixture* objective: ES of the loss pooled over the training networks.
* *Worst-case* objective: the maximum over training networks of per-network ES. This is a min–max over the **sampled** ensemble only, not over all feasible networks.

### 11.2 Solvers and honesty about optimality
The loss is a nonconvex, discontinuous function of $c$ because defaults and fire-sale thresholds switch on and off. **No global optimality is claimed.** Methods:
* **greedy** marginal allocation in budget steps (default 20 steps);
* **SLP**: the Rockafellar–Uryasev LP on a finite-difference linearisation with a trust region (CVXPY);
* **COBYLA**;
* optionally **differential evolution**;
* a **marginal-gradient** heuristic.

Heuristic baselines are equal, asset-size, leverage, PageRank centrality, DebtRank and spectral sensitivity. Alternative objectives are crisis probability, mean loss, expected defaults and external-creditor ES.

Evaluation is **out of sample**:
1. new shock draws on the maxent network;
2. new draws on **held-out** networks never seen by the optimiser.

The difference from equal allocation gets a paired bootstrap 95% CI, valid under CRN.

### 11.3 Frontier and policy comparisons
The frontier is ES versus budget for robust-optimised, equal and asset-size allocations. Policies are evaluated on identical shocks and held-out networks:
* uniform capital +1 pp of RWA;
* size-weighted surcharge;
* CVaR-optimised capital;
* bilateral exposure limits (25% of creditor equity, and a hypothetical binding 5% limit). These are applied to **each** evaluation network, with the excess re-routed to the outside node;
* a liquidity requirement (2% of TA from bonds/equities into cash);
* emergency liquidity assistance (a loan: cash and liabilities rise, equity is unchanged);
* countercyclical buffer release (triggers lowered 1 pp);
* market stabilisation (price impact halved).

Effects on lending, profitability and incentives are **not modelled**.

## 12. Validation
* **Unit and property tests**: identities, monotonicity, analytic cases, FD checks for eigen-sensitivities, reproducibility under seeds.
* **Historical windows** (`validation/analysis.py`):
  * GFC 2008Q3–2009Q1 is an **in-sample historical reconstruction**.
  * COVID 2020Q1, tightening 2022–23 and banking turmoil 2023Q1 are **pseudo-out-of-sample** (econometrics estimated to 2019).
  * Realised macro changes drive the mapping, and model outputs are compared with realised deleveraged returns, equity returns and observed defaults (none).
  * With four windows and zero defaults, tail probabilities **cannot be validated**. The comparison checks direction and order of magnitude only.
* **Ablation**: interbank-only, fire-sales-only, neither, combined, without default costs, heavy-tailed, and network-ensemble variants.
* **Global sensitivity**: Morris elementary effects (optional Sobol, via SALib) over θ, α, β, impact scale, deleveraging trigger, run rate, a volatility multiplier and a correlation stress (`validation/analysis.py::SENS_PARAMS` lists the ranges).
* **Convergence**: ES versus *N* with confidence bands up to 100k paths, plus a runtime benchmark.

## 13. Main limitations
1. **Bilateral exposures are reconstructed.** Direct-contagion results are conditional on θ and the reconstruction method.
2. **Off-balance-sheet exposures are not modelled**: derivatives, securities financing beyond the repo line, guarantees, and foreign subsidiaries' local exposures. Neither are cross-border networks.
3. **Price-impact parameters are calibrated, not estimated** from Canadian transaction data.
4. **One-period model.** There are no earnings, loss absorption from pre-provision profit, management actions or central-bank backstops (except as explicit policy experiments).
5. **Accounting equity ≠ regulatory capital**: CET1 is used only for the capital-shortfall metric.
6. **Scenario mapping is reduced-form.** Large hypothetical scenarios extrapolate far outside the estimation sample.
7. **Historical validation has very low power** because no defaults are observed.

## 14. Methodological audit (experiment `e18_audit`, `validation/audit.py`)
The audit re-examines the headline results with independent methods. **It changes no model parameter in response to what it finds.** Numbers are in `results/e18_audit/summary.json` and the CSVs beside it, and are quoted in the paper through `scripts/build_numbers.py`.

### 14.1 Capital allocation robustness
* **Exhaustive simplex grid.** Every allocation $c\in (B/u)\mathbb Z^n_{\ge0}$ with $\sum c=B$ is evaluated: $u=10$ gives 3,003 allocations plus no intervention. All use the same $S$ common-random-number scenarios, run in parallel (`evaluate_grid`). The grid minimiser is the exact minimiser of the sample objective **on the grid**. It is not a statement about the continuum or about the population objective.
* **Checks.**
  * argmin at α ∈ {0.95, 0.975, 0.99, 0.995};
  * a paired-bootstrap CI for the ES gap between the argmin and the runner-up;
  * argmin on independent shock seeds (coarse grid, $u=5$) and on held-out reconstructed networks;
  * same-sample comparison with greedy (10 and 20 steps), SLP, COBYLA and differential evolution;
  * an engine variant with injected cash realised at 100% in default (`EngineConfig.cash_exempt_in_default`).
* **Trade-offs.**
  * the Pareto front of (mean, ES$_{99}$) over the grid;
  * blended objectives $wE[L]+(1-w)\mathrm{ES}_{99}$;
  * per-bank caps (max share 100/60/40/30/20%);
  * candidates re-evaluated out of sample (new shocks; held-out networks), with paired bootstrap CIs against equal allocation.
* **Mechanism.** Proposition (paper, Appendix): with α = β = 1 and no fire sales, systemic loss equals the shock loss for any injection. Capital therefore acts only through default costs and fire sales. Under CRN, `tail_mechanism` compares default frequencies, default costs and fire-sale losses in the baseline's 1% tail.

### 14.2 CoVaR
`covar_audit` reports:
* distress thresholds and Jaccard overlap of distress sets;
* the share of distress scenarios at the capped maximum loss;
* four estimators: Girardi–Ergün inequality conditioning, an equality window around the VaR, ex-own-loss, and linear quantile-regression ΔCoVaR.

**Quantile-regression ΔCoVaR is solved exactly (since e19).** e18 used statsmodels' iterative `QuantReg`, which reached its 1,000-iteration limit for at least one fit, so convergence was not certified. The estimator is now the Koenker–Bassett linear programme
$\min_{b,u^\pm\ge0}\ q\,\mathbf 1'u^+ + (1-q)\,\mathbf 1'u^-$ s.t. $b_0+b_1x_s+u^+_s-u^-_s=y_s$,
solved with SciPy's HiGHS (`validation/audit.py::quantile_regression_lp`). The solver status certifies primal and dual optimality. ΔCoVaR $=\hat b_1\,(\mathrm{VaR}_q(\text{loss}_i)-\mathrm{median}(\text{loss}_i))$.
* A test (`test_quantile_regression_lp_matches_brute_force`) checks the LP optimum against exhaustive enumeration of lines through two observations. A linear QR optimum always interpolates at least two points, so the enumeration finds the exact minimum.
* e19 re-runs the CoVaR audit with the same seeds as e18 and records, per fit, the LP status, the statsmodels slope and check loss, and whether statsmodels emitted an iteration warning.

Four shock variants are run: baseline; idiosyncratic vol ×3; common-factor correlations halved (class block shrunk halfway to the identity); and both together. Bank-specific shocks are uncorrelated with the class factors **by construction**, so editing that block is a no-op. An earlier variant did exactly that and is recorded as such.

### 14.3 Liquidity and ELA
Three cases are run: severe recession, liquidity crisis, and a pure funding run (run trigger 7% E/TA, rate 50%, no change in asset means). Each has five variants: baseline, ELA, equal capital, ELA with deleveraging off, and baseline with deleveraging off.

Reported facts about the engine:
1. A liquidity failure of a solvent bank is flagged but does **not** cause default.
2. ELA lowers equity/assets, so the leverage-target rule spends it on debt repayment.
3. Runs start only below a solvency trigger.

A first-order estimate treats liquidity-failed solvent banks as defaulting (remaining equity + (1−α)·assets added; no re-clearing). It bounds the missing channel. **Liquidity-driven insolvency is an unresolved limitation.**

### 14.4 Historical diagnosis
For each window the mean equity loss is computed in four ways:
* model (macro mapping) versus oracle (realised deleveraged asset return imposed);
* each with and without fire sales;
* each stochastic and deterministic.

Per-variable contributions to the predicted asset return are reported. The oracle is a diagnostic, not a forecast. Nothing is re-estimated or rescaled to match the windows: with four windows and no defaults, that would overfit.

### 14.5 Uncertainty decomposition
A full factorial crosses reconstructed networks (maxent, dense random, sparse, core–periphery, concentrated, fitness, …), stratified parameter draws and Monte Carlo repetitions. The parameters drawn are α, β, impact scale, deleveraging trigger, run rate, a volatility multiplier and a correlation stress, over the `SENS_PARAMS` ranges.

`variance_decomposition` reports main-effect variance shares (network, parameters, MC, interaction/residual) for ES$_{99}$, expected loss and crisis probability. It also reports the median range across networks given parameters, and across parameters given a network.

### 14.5b Blended-allocation robustness (experiment `e19_audit_supplement`)
The question is whether the blended allocation $\arg\min_c\ w\,E[L(c)]+(1-w)\,\mathrm{ES}_a(L(c))$ is stable.
* **Grid.** The same fine simplex grid as e18 (3,003 allocations) plus exact equal allocation.
* **Samples.**
  * Sample 0 is the e18 optimisation sample. Its grid metrics are read from e18, not recomputed.
  * Samples 1–3 are **new independent shock draws**, with seeds `seed + 9101..9103`, disjoint from every other experiment.
* **Settings.** For every sample, $a\in\{0.95, 0.975, 0.99, 0.995\}$ and $w\in\{0.25, 0.5, 0.75\}$.
* **Reported.**
  * the blend minimiser;
  * its L1 distance from the sample-0 reference (as a share of the budget, $\tfrac{1}{2B}\lVert c-c_{\mathrm{ref}}\rVert_1$);
  * the number of banks funded and the largest single share;
  * the **regret** of three sample-0 references on each new sample: the blend at $w=0.5$, $a=0.99$; the ES99 corner; the mean optimum. Regret is the objective at the reference minus the sample's grid minimum, in % of the minimum, together with the reference's rank among the 3,003 grid points;
  * paired-bootstrap differences against exact equal allocation in mean and in ES at each $a$. "Dominates" means lower mean and lower ES at every $a$. The CI version requires every upper 95% bound to be below zero.

### 14.6 Independent verification (`tests/test_independent_verification.py`)
* EN clearing vs a SciPy/HiGHS LP written in the test.
* RV clearing (scalar and bank-specific α) vs a hand-written Picard iteration.
* Batched vs looped clearing.
* Zero fire-sale loss without impact; monotonicity in the impact scale.
* Capital neutrality without deadweight channels; the (1−α) haircut on injected cash and its removal by the cash-exempt option.
* CVaR three ways.
* Simplex-grid completeness; brute-force grid optimality and Pareto non-dominance.
* The CoVaR self-inclusion mechanism.

### 14.7 Performance engineering
Profiling showed the dense batched clearing solve dominated run time. Two changes were made:
1. **Reduced systems.** For default set *D* only $(I-\beta\Pi_{DD}^\top)p_D=\alpha x_D+\beta(\Pi^\top[(1-d)\bar p])_D$ is solved. Scenarios are grouped by |D|, and only scenarios whose default set changed are re-solved.
2. **Process pool.** `SYSRISK_JOBS`, spawn context, one BLAS thread per worker, scenario chunks.

Equivalence is tested against the dense reference (≈1e−13) and between serial, chunked and multiprocess runs (identical). Synthetic regression snapshots are unchanged. Numba was not adopted: after these changes the remaining time is in LAPACK solves and einsum.

