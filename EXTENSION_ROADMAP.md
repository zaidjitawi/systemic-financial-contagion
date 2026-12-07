# Extension roadmap (Version 2)

This document specifies the methodological extensions that Version 1 deliberately does **not** implement. Each one targets a limitation recorded in `METHODOLOGY.md` §14, `PROGRESS.md` or the paper's audit section.

**Nothing here is implemented.** Equations are design specifications, not results. Data sources are marked:
* **[verified]**: used in Version 1, with provenance in `data/metadata/provenance/`;
* **[to verify]**: believed to be publicly available, but not yet retrieved or checked. Confirm availability, licence and granularity before relying on it.

Version 1 notation is used throughout:
* $L_{ij}$: what bank $i$ owes bank $j$;
* $\Pi_{ij}=L_{ij}/\bar p_i$: relative liabilities;
* $\bar p_i$: total nominal liabilities;
* $x_i$: external assets;
* $E_i$: equity;
* $q_{ik}$: units of asset class $k$ held by bank $i$;
* $P_k$: the price of class $k$;
* $(\alpha,\beta)$: Rogers–Veraart recovery rates on external assets and interbank claims;
* $c_i$: capital injection.

## Design rules for every extension
1. **Feature flag.** Each extension is opt-in through `EngineConfig` or `configs/*.yaml`. With every flag off, all Version 1 results, including the regression snapshots, must reproduce bit-for-bit. CI enforces this as a test.
2. **Loss identity first.** Each new channel adds a term to the accounting identity (Proposition 1 in the paper). The property test that checks the identity to about 1e−12 must be extended before results are trusted.
3. **No tuning to history.** Historical windows remain validation targets. Parameters come from independent data, or are varied in sensitivity analysis.
4. **Negative results stay.** If an extension leaves a conclusion unchanged, say so.

---

## 1. Liquidity-driven insolvency and funding runs

**Problem in Version 1.** A solvent bank that cannot meet wholesale outflows is flagged but never defaults. Runs start only below a solvency trigger (3% E/TA). ELA is absorbed by the leverage-targeting rule. The e18 first-order estimate shows the omission is material: in the hypothetical pure-funding-run scenario, expected loss rises from 435 to 911 CAD bn.

**Economic justification.** Rollover risk and coordination failures can close a solvent bank (Diamond–Dybvig; Morris–Shin global games; Rochet–Vives). Liquidity assistance exists to stop exactly this, so without the channel the model cannot evaluate liquidity policy.

### Equations
Within a cascade round $t$, the liquidity position of bank $i$ is
$$
\ell_{i,t} = m_{i,t} + \sum_k h_{k}\,q_{ik,t}P_{k,t} + A^{\mathrm{CB}}_{i,t} - O_{i,t},
$$
where:
* $m$ is cash;
* $h_k\in[0,1]$ is the collateral value per unit of market value (one minus the haircut; see §3);
* $A^{\mathrm{CB}}$ is available central-bank credit;
* $O_{i,t}$ is contractual plus behavioural outflow.

Outflows separate runs from insolvency. The run fraction is
$$
O_{i,t}=r_i(\pi_{i,t})\,W_i + D^{\mathrm{ins}}_i\,\delta_i(\pi_{i,t}),\qquad r_i(\pi)=\bar r\,\Phi\!\left(\frac{\pi-\pi^\ast}{s}\right),
$$
with:
* $W_i$: wholesale funding;
* $D^{\mathrm{ins}}_i$: uninsured deposits;
* $\pi_{i,t}$: creditors' perceived default probability, a function of the market equity ratio and observed fire-sale losses.

This replaces the hard solvency trigger with a smooth global-games style run function. A Morris–Shin threshold version is an alternative: the run occurs iff fundamentals $\theta_i<\theta^\ast(\text{liquidity ratio})$.

**Liquidity default.** If $\ell_{i,t}<0$ after the bank has sold all eligible assets (subject to §3 haircuts), bank $i$ enters resolution even if $E_i>0$. Resolution then follows the Version 1 path: RV clearing with $(\alpha,\beta)$ and resolution sales. Insolvency default and liquidity default are recorded separately, so the three distress states the master prompt asks for (insolvency, illiquidity, capital breach) become three outcomes rather than two plus a flag.

**ELA.** Central-bank credit $A^{\mathrm{CB}}_i\le \sum_k h^{\mathrm{CB}}_k q_{ik}P_k$ is lent against collateral at central-bank haircuts. It must be exempt from the leverage-target rule, or the rule must target risk-weighted or Tier-1 leverage that treats central-bank funding explicitly. Otherwise ELA is mechanically absorbed, as in Version 1.

### Implementation architecture
* `fire_sales/engine.py`: new `LiquidityModule` called inside each round after provisional clearing.
* `EngineConfig`: new fields `liquidity_default: bool`, `run_function: {"threshold", "probit"}`, `run_params`, `ela_exempt_from_leverage: bool`.
* `EngineResult`: new fields `liquidity_default`, `insolvency_default`, `ela_drawn`.
* The default-set algorithm must accept exogenously imposed defaults (liquidity defaults) and remain monotone. Resolve liquidity defaults first, then re-clear.

### Data
* **[verified]** OSFI M4: deposits, wholesale funding and liquid assets.
* **[to verify]** LCR and NSFR public disclosures by each D-SIB (quarterly Pillar 3 / supplementary regulatory disclosures). These give HQLA levels and run-off assumptions.
* **[to verify]** Bank of Canada collateral eligibility and margin schedules for its standing facilities.

### Validation tests
1. With `liquidity_default=False`, results are unchanged (snapshot test).
2. Two-bank analytic case: a solvent bank with zero liquid assets and a run larger than its cash must default; with ELA collateral it must not.
3. Monotonicity: more cash never increases defaults in the pure clearing-plus-liquidity model without fire sales.
4. Loss identity extended with a "liquidity-default deadweight" term, to about 1e−12.
5. Reproduce the e18 first-order bound as a limiting case (immediate default with no re-clearing) and report the gap.

### Computational implications
One extra pass per round, $O(Sn)$. Liquidity defaults enlarge $D$, so the cost of the reduced solves rises with $|D|$, as the e16 scaling results show. Expect 1.2–2× runtime in stress scenarios. A smooth run function avoids the discontinuities that complicate optimisation.

### Limitations
* Run parameters ($\bar r,\pi^\ast,s$) are weakly identified; there are no Canadian bank runs in the sample. They need wide sensitivity ranges and must not be tuned to 2008.
* Multiple equilibria in run games are resolved by selection (global games), which is itself an assumption.

---

## 2. Interest-rate risk, asset duration and liability repricing

**Problem in Version 1.** The model has no banking-book rate risk. In the 2022–23 tightening window it predicts an asset *gain* (+1.3% from the regression stage) against a realised loss. The oracle diagnosis attributes the error to transmission, not to the balance-sheet engine.

**Economic justification.** Rising rates lower the value of fixed-rate assets in proportion to duration and raise funding costs as liabilities reprice. Net interest margins respond with lags. The 2023 US regional bank failures illustrate the combination of duration losses and run risk.

### Equations
For a parallel shift $\Delta y$ and a non-parallel term-structure shift $\Delta y(\tau)$, the economic value of the banking book changes by
$$
\Delta EVE_i \approx -\sum_k D_{ik}\,V_{ik}\,\Delta y_k+\tfrac12\sum_k C_{ik}V_{ik}\Delta y_k^2 \;+\; \sum_l D^{L}_{il}\,V^{L}_{il}\,\Delta y_l ,
$$
where:
* $D,C$ are modified duration and convexity of asset buckets $k$;
* $D^{L}$ is the effective duration of liabilities. For deposits this is a behavioural duration that depends on the deposit beta $\beta^{d}$.

Net interest income over horizon $H$ is
$$
\Delta NII_i(H)=\sum_{b}\big(\mathrm{RSA}_{ib}-\mathrm{RSL}_{ib}\big)\,\Delta y\,(H-t_b)/H\;-\;\beta^{d}_i\,D^{\mathrm{dep}}_i\,\Delta y ,
$$
with rate-sensitive assets and liabilities by repricing bucket $b$ (repricing-gap model).

Two accounting regimes must be kept apart. Assets at fair value (FVOCI/FVTPL) pass $\Delta EVE$ to accounting equity immediately. Amortised-cost assets affect equity only through $\Delta NII$, unless sold. Forced sales (fire sales or runs, §1) crystallise the unrealised loss. Concretely: a sale of amortised-cost asset $k$ realises $q\,(P^{\mathrm{mkt}}_k-P^{\mathrm{book}}_k)$, which links duration risk to the liquidity channel.

### Implementation architecture
* `balance_sheets/system.py`: per asset class, add `duration`, `convexity`, `accounting: {"AC", "FV"}`, and repricing buckets for liabilities.
* `stochastic/`: extend the shock model with yield-curve factors, using level and slope from BoC Valet GoC yields **[verified]**. Map them to asset-class returns with $-D\,\Delta y$ instead of the reduced-form class regressions, whose estimated rate coefficients have the wrong sign for this purpose.
* `econometrics/scenarios.py`: rate scenarios such as parallel ±200 bp, steepener, flattener and the 2022–23 realised path.
* New `rates/` module for EVE and NII computations, kept separate so it can be unit-tested.

### Data
* **[verified]** BoC Valet: GoC benchmark yields and the policy rate.
* **[to verify]** D-SIB annual reports and Pillar 3 disclosures. These typically include EVE and NII sensitivity to ±100 bp. They give calibration *targets*, not inputs: use them to check the duration assumptions.
* **[to verify]** OSFI returns with maturity and repricing breakdowns of securities and loans (e.g. Interest Rate Risk return series, if published).
* Deposit betas: estimate from OSFI deposit volumes and posted rates, or from the literature. If neither is available, treat them as sensitivity parameters.

### Validation tests
1. Zero rate shock gives zero EVE and NII change.
2. A pure discount bond's analytic price change matches $-D\Delta y+\frac12C\Delta y^2$ to second order (finite-difference test).
3. Sign test: with long-duration fixed-rate assets and short-duration deposits, $\Delta y>0$ gives $\Delta EVE<0$.
4. **Out-of-sample** 2022–23 window: report whether the *sign* error disappears without re-estimating anything on that window. Pre-register this as the headline validation.
5. Reconcile model EVE sensitivities against disclosed sensitivities, as a range check rather than a fit.

### Computational implications
These are cheap vector operations, $O(Snk)$. Adding two to three yield factors to the shock model raises the Cholesky dimension slightly.

### Limitations
* Hedging (swaps) is not observed at the bank level, so model EVE sensitivities will overstate exposure unless disclosed sensitivities are used to calibrate net duration.
* Behavioural deposit duration is uncertain and drives results.

---

## 3. Dynamic collateral requirements and endogenous haircuts

**Problem in Version 1.** Repo and secured funding run off at par. There are no margin calls, no haircut spirals and no collateral constraints (master prompt §12: "Not done").

**Economic justification.** Haircuts rise as prices fall and volatility rises (Brunnermeier–Pedersen's liquidity spiral; Geanakoplos's leverage cycle). Rising haircuts force deleveraging even without equity losses, adding a funding-liquidity channel to the market-liquidity channel already modelled.

### Equations
The haircut on class $k$ in round $t$ is
$$
h_{k,t}=\min\Big\{\bar h_k,\; h^0_k+\gamma_k\,\hat\sigma_{k,t}+\eta_k\,\big(1-P_{k,t}/P_{k,0}\big)^+\Big\},
$$
which rises in realised volatility and price decline and is capped at $\bar h_k\le 1$.

Secured funding capacity is
$$
F^{\mathrm{sec}}_{i,t}=\sum_k (1-h_{k,t})\,q^{\mathrm{pledged}}_{ik,t}P_{k,t}.
$$
The margin call is $MC_{i,t}=\max\{0,\;F^{\mathrm{sec}}_{i,t-1}-F^{\mathrm{sec}}_{i,t}\}$. It is met from cash, then by selling unencumbered assets. That feeds back into $P_{k,t+1}$ through the existing impact function $P_k=P_k^0e^{-\lambda_kQ_k}$.

Encumbrance constraint: $q^{\mathrm{pledged}}_{ik}\le q_{ik}$. Pledged assets cannot be sold, which reduces the liquidity buffer $\ell$ in §1.

A fixed point (prices, haircuts, sales) exists when the composite map is monotone and bounded. Haircuts rise and prices fall, so the iteration is monotone decreasing in prices from the pre-shock state and converges by Tarski. This needs a proof alongside Version 1's Lemma.

### Implementation architecture
* `fire_sales/collateral.py`: haircut function, encumbrance state and margin-call computation.
* The engine loop gains, in each round: update haircuts → compute margin calls → add the calls to the sale queue before the deleveraging step.
* Configuration: `haircut_model: {"static", "procyclical"}` with parameters $h^0,\gamma,\eta,\bar h$.

### Data
* **[to verify]** Bank of Canada published margin and haircut schedules for collateral in its facilities. These give static anchors $h^0$ and stressed values.
* **[to verify]** CDCC (the Canadian repo CCP) margin methodology or rate publications.
* **[verified]** Market price series (Yahoo: bond and REIT ETFs) for $\hat\sigma_k$.
* Repo volumes by bank are largely not public. Treat the encumbrance share as a parameter, informed by Pillar 3 asset-encumbrance disclosures **[to verify]**.

### Validation tests
1. Static haircuts with no price move give zero margin calls.
2. Monotonicity: a larger $\gamma$ or $\eta$ never lowers total sales.
3. Convergence of the price–haircut fixed point (property test), with the loss identity extended by a "margin-driven sales" component.
4. Limiting case: $\gamma=\eta=0$ reproduces Version 1 exactly.

### Computational implications
More cascade rounds (spirals). Expect up to 2× more rounds in severe scenarios; the cost is dominated by the existing clearing solves.

### Limitations
* Bilateral repo counterparties are unobserved, and so are CCP default funds.
* Haircut dynamics are calibrated to stress anchors, not estimated. Results will be sensitive to $\gamma,\eta$, which must be included in the uncertainty factorial.

---

## 4. Dedicated minimum-capital-cost optimisation

**Problem in Version 1.** The master prompt asks to minimise capital cost subject to a risk limit. Version 1 reads this off the budget frontier (e13): the minimum budget for which the optimised ES falls below the target. There is no dedicated solver, and the e18 audit shows the pure ES objective has single-bank corner solutions that change with the sample (e19 confirms the blended objective does not).

**Economic justification.** Regulators set risk *limits* and minimise private and social cost. Capital is costly: lending is reduced and funding costs rise, as in Admati–Hellwig and Miles–Yang–Marcheggiano. The cost differs across banks.

### Equations
The base problem is
$$
\min_{c\ge0}\;\sum_i \kappa_i c_i\quad\text{s.t.}\quad \mathrm{CVaR}_\alpha\big(L(c)\big)\le \bar\rho,\qquad c_i\le \bar s\,B_{\max},
$$
with bank-specific unit costs $\kappa_i$. The cost of equity relative to debt is $\kappa_i\approx(r^{E}_i-r^{D}_i)(1-\tau)$ per unit of capital.

**Rockafellar–Uryasev constraint form.**
$$
\eta+\frac{1}{(1-\alpha)S}\sum_s u_s\le\bar\rho,\qquad u_s\ge L_s(c)-\eta,\;u_s\ge0 .
$$
Because $L_s(c)$ is discontinuous (defaults switch on at thresholds), use one of three approaches:
1. **Mixed-integer reformulation.** Introduce binary default indicators $d_{is}$ with big-M constraints linking $E_{is}(c)<0\Leftrightarrow d_{is}=1$. This applies to the linearised (single-round) model; it is exact there and a heuristic for the full cascade.
2. **Scenario-wise linearisation with trust region.** As in the Version 1 SLP, but with the CVaR *constraint* and a cost objective. This needs feasibility restoration.
3. **Grid certificate.** For $n=6$, extend the exhaustive simplex grid to a budget dimension. This is exact on the grid and gives a reference against which methods 1 and 2 are checked. The Version 1 grid is 3,003 points per budget, so about 10 budgets is about 30k evaluations: hours, not days, with the existing process pool.

Also report the **mean–tail–cost Pareto surface** rather than a single solution, since e18/e19 showed the pure-tail (ES) optimum is a fragile single-bank corner. The blended mean–tail optimum was stable across new shock samples and confidence levels in e19, so the fragility is specific to the tail objective, not to every single solution.

### Implementation architecture
* `optimization/min_cost.py`: problem class, MILP builder (CVXPY with HiGHS-MIP, both already dependencies), and grid certificate.
* Reuse `validation/audit.py::evaluate_grid` and `simplex_grid`.
* Out-of-sample evaluation reuses the e12/e18 machinery: held-out shocks and networks, paired bootstrap.

### Data
* **[to verify]** Bank cost of equity: CAPM betas from **[verified]** Yahoo equity prices and the TSX index, with a risk-free rate from BoC Valet **[verified]**.
* Cost of debt: senior unsecured spreads. Public index-level spreads only (FRED BAA10Y **[verified]** as a proxy). Bank-level spreads **[to verify]**.

### Validation tests
1. On a one-bank system, the MILP solution equals the analytic minimum injection that brings the tail below $\bar\rho$.
2. With linear losses (no defaults), the problem is an LP. Check against a direct LP.
3. MILP and SLP solutions are never better than the grid certificate on grid points (where comparable). A grid-best that is better than the MILP indicates a modelling error.
4. Feasibility out of sample: report the share of held-out samples in which the constraint holds (a chance-constraint diagnostic).

### Computational implications
* MILP size grows with $S\times n$ binaries. At $S=2000$, $n=6$ that is 12k binaries: tractable for HiGHS on the single-round model, not on the full cascade.
* Grid certificate: about 3,003 evaluations per budget level, using the existing parallel grid. e18 measured 177 s per 3,004 points at $S=2000$ with 6 workers.

### Limitations
* $\kappa_i$ is a private cost, not a social one. Lending externalities are not modelled.
* The MILP is exact only for a simplified loss model. The cascade remains a heuristic.
* Sample-based CVaR constraints need out-of-sample feasibility checks.

---

## 5. Empirical calibration using verifiable public data

**Problem in Version 1.** Parameter uncertainty explains 99.8% of ES variance in the e18 factorial. Price impact $\lambda$ and default costs $(\alpha,\beta)$ dominate the Morris screening. Both are calibrated from the literature, not estimated.

**Economic justification.** The model's central conclusion (amplification runs through common assets) is conditional on $\lambda$. Estimating it is the highest-value improvement.

### Equations
**Price impact.** Estimate $\lambda_k$ from the return–volume relationship
$$
\Delta\log P_{k,t}=-\lambda_k\,\frac{Q_{k,t}}{V_{k,t}}+\varepsilon_{k,t},
$$
where $Q$ is signed net selling (or a proxy, such as ETF creation/redemption or mutual-fund outflows) and $V$ is market volume or outstanding amount. An Amihud-type illiquidity ratio $\mathrm{ILLIQ}_k=\overline{|r_{k,t}|/\mathrm{DVol}_{k,t}}$ serves as a robustness alternative.

Identification requires flow shocks uncorrelated with fundamentals, such as mutual-fund flow-induced trading (Coval–Stafford style). Without that, estimates are associations.

**Default costs.** Use recovery rates on bank resolutions or on corporate defaults as bounds. $1-\alpha$ maps to the asset-recovery discount and $1-\beta$ to the interbank-claim recovery discount.

**Bayesian treatment.** Replace the uniform sensitivity ranges with posteriors $p(\lambda,\alpha\mid\text{data})$. Propagate them by sampling into the uncertainty factorial, so the variance shares become probability-weighted rather than range-weighted. This addresses the e18 caveat that the shares depend on the chosen ranges.

### Implementation architecture
* `calibration/` (new): estimators returning point estimates, standard errors and posterior draws.
* `configs/*.yaml` gain an `estimated:` block with provenance hashes. Every estimate records its data hash.
* `stochastic/calibration.py` consumes them. The existing `match_asset_vol` stays.

### Data
* **[verified]** Yahoo Finance prices and volumes for Canadian bank equities, bond ETFs (e.g. XBB, ZAG) and REIT ETFs. These are proxies for asset-class price impact.
* **[to verify]** CIRO (formerly IIROC) debt market transparency data for Canadian corporate and government bond trades.
* **[to verify]** Bank of Canada staff working papers on Canadian bond market liquidity and price impact. Use them as priors, and cite them only after reading.
* **[verified]** OSFI M4 / BCAR / LR for balance-sheet structure.

### Validation tests
1. Simulated data with known $\lambda$: the estimator recovers it (bias and coverage tests).
2. Placebo: estimate $\lambda$ on days with no flow shock and expect zero.
3. Stability across sub-periods; report breaks rather than averaging over them.
4. Re-run e10 (ablation), e11 (sensitivity) and e18 (uncertainty) with estimated parameters. Report which Version 1 conclusions change.

### Computational implications
Estimation is cheap. Bayesian propagation multiplies the uncertainty factorial by the number of posterior draws (e.g. 200 draws × 8 networks × 2 MC reps at $S=2000$, about 1 hour with the pool).

### Limitations
* ETF prices proxy asset-class liquidity imperfectly.
* Flow instruments may be weak. Crisis-period impact is non-linear and under-sampled.

---

## 6. Non-performing loans and provisioning

**Problem in Version 1.** Credit losses appear only as asset-class price shocks. There is no stock of non-performing loans, no IFRS 9 staging and no provisioning lag (master prompt §6: "NPLs and provisions: Partial, not used by the model").

**Economic justification.** For a loan-heavy bank, credit losses arrive through provisioning, which is forward-looking under IFRS 9 expected credit loss (ECL). Provisions hit capital before defaults are realised, and the stage-2 "cliff effect" (12-month to lifetime ECL) amplifies losses in downturns.

### Equations
For loan portfolio segment $g$ of bank $i$:
$$
\mathrm{ECL}_{ig}=\sum_{s\in\{1,2,3\}} \mathrm{EAD}_{igs}\cdot \mathrm{LGD}_{g}\cdot
\begin{cases}\mathrm{PD}^{12m}_{g}(z) & s=1\\ \mathrm{PD}^{\mathrm{life}}_{g}(z) & s=2\\ 1 & s=3\end{cases}
$$
with macro-conditional PDs from a Vasicek single-factor model:
$$
\mathrm{PD}_g(z)=\Phi\!\left(\frac{\Phi^{-1}(\overline{\mathrm{PD}}_g)-\sqrt{\rho_g}\,z}{\sqrt{1-\rho_g}}\right).
$$
Here $z$ is the systematic factor, linked to the existing macro scenarios through the satellite model.

Stage migration: the share of exposures moving to stage 2 follows the increase in lifetime PD relative to origination. Under the simplest rule, migration occurs when $\mathrm{PD}^{\mathrm{life}}/\mathrm{PD}^{\mathrm{life}}_0>\kappa$.

The equity impact is $\Delta E_i=-\Delta\mathrm{ECL}_i(1-\tau)$ through provisions, and the loan book is valued net of allowances. This replaces part of the asset-class price shock for loans, which must not be double-counted.

### Implementation architecture
* `credit/` (new): Vasicek PD mapping, staging, ECL.
* The loan asset classes in `balance_sheets/system.py` get a `credit_model` attribute. When it is set, the class's price shock is replaced by $-\Delta\mathrm{ECL}/\mathrm{EAD}$, so the loss is not counted twice.
* `econometrics/` extends the satellite model to provide $z$ per scenario.

### Data
* **[to verify]** OSFI quarterly returns: impaired loans and allowances by bank, if published in the open financial data series.
* **[to verify]** D-SIB supplementary financial information: gross impaired loans, provisions for credit losses (PCL) and ECL by stage. Disclosed quarterly by the Big Six in supplementary packages.
* **[verified]** StatCan unemployment and GDP, and FRED credit spreads, for the systematic factor.

### Validation tests
1. With $\rho_g=0$, PD equals $\overline{\mathrm{PD}}$ regardless of $z$.
2. Monotonicity: worse $z$ never lowers ECL.
3. Backtest the *direction* and rough size of PCL in GFC and COVID against disclosed PCL. This is pseudo-out-of-sample, with no fitting on those windows.
4. No-double-count test: with the credit model on, the total loan-class loss equals ECL plus market-value effects, never more.

### Computational implications
Negligible ($O(Sng)$ closed-form).

### Limitations
* Segment-level PDs, LGDs and correlations are not public at the bank level. Disclosed stage totals constrain them only loosely.
* Management overlays on ECL are discretionary and cannot be modelled.

---

## 7. Reproducible Jupyter notebooks

**Problem in Version 1.** `notebooks/` is empty. Experiments are configured in YAML and run by scripts, which is reproducible but less accessible for teaching and review.

### Design
Notebooks are **thin readers**, never a second implementation:
1. `01_data_and_provenance.ipynb`: loads processed data, verifies SHA-256 hashes against `data/metadata/provenance/` and reproduces the balance-sheet table.
2. `02_clearing_walkthrough.ipynb`: two- and three-bank analytic examples (from `LEARNING_GUIDE.md`), checked against `clear()`.
3. `03_fire_sales_and_loss_identity.ipynb`: one scenario traced round by round; the loss identity is verified numerically.
4. `04_monte_carlo_and_tails.ipynb`: reads `results/e04_monte_carlo`; ES convergence plot.
5. `05_capital_allocation_audit.ipynb`: reads e18/e19; Pareto front, corner mechanism and blended robustness.
6. `06_uncertainty.ipynb`: the variance decomposition, recomputed from the CSV.

### Implementation and validation
* Each notebook imports only `systemic_risk` and reads `results/`. Heavy computation is forbidden in notebooks; they call the experiment registry in `fast` mode if results are missing.
* CI executes them headless with `jupyter nbconvert --execute` (or `nbclient`) in `fast` mode. An `nbval`-style comparison checks key numbers against `results/headline_numbers.json` within tolerance.
* Outputs are stripped before commit (`nbstripout`) so diffs are clean and no local paths leak into committed metadata.
* **Dependencies.** `jupyter`/`nbclient` and `nbstripout` would be new development-only dependencies. Add them under an optional `[notebooks]` extra, not the core install.

### Limitations
Notebooks drift from code unless CI executes them. Keep them few and thin.

---

## 8. Optional international banking system extensions

**Problem in Version 1.** Only Canada's Big Six plus an outside node. Foreign operations of Canadian banks (notably US subsidiaries) and cross-border exposures are not modelled.

**Economic justification.** Canadian banks have large US and international operations, and common-asset channels are global (US Treasuries, US MBS, global equities). A multi-country model tests whether the "common assets, not bilateral links" conclusion holds when foreign banks are added as both counterparties and fellow sellers.

### Equations
Extend the node set to $\mathcal N=\mathcal N_{\mathrm{CA}}\cup\mathcal N_{\mathrm{US}}\cup\mathcal N_{\mathrm{EU}}\cup\{\text{outside}\}$, with currency-specific holdings and an FX factor:
$$
x_i=\sum_k q_{ik}P_k\,e_{c(k)},\qquad e_c=\text{CAD per unit of currency }c,
$$
with FX returns added to the shock model. Cross-border bilateral exposures are reconstructed with country-pair marginals as constraints (block-structured maximum entropy, as in Version 1's IPF with additional row and column-block totals).

### Implementation architecture
* `balance_sheets/international.py`: loaders producing `FinancialSystem` objects. The engine is already general in $n$; e16 shows it handles $n=250$.
* Reconstruction: IPF with block constraints (country-pair totals).
* Shock model: add FX and foreign asset-class factors, estimated from public market data.

### Data
* **[to verify]** BIS consolidated banking statistics (country-pair foreign claims). These are aggregate, not bank-level, so suitable only as block constraints.
* **[to verify]** FFIEC / FR Y-9C (US bank holding company data, public) and the EBA EU-wide transparency exercise (bank-level exposures).
* **[verified]** FRED for US market and credit series.
* Licensing differs by source and must be checked per file. Large bank-level datasets must not be committed.

### Validation tests
1. Restricting to Canadian nodes reproduces Version 1 exactly.
2. Block marginals are matched exactly by the reconstruction (IPF residual < 1e−9).
3. FX neutrality: with zero FX volatility, results equal the single-currency model with converted balance sheets.

### Computational implications
$n$ rises to about 30–100. From e16, a serial evaluation of 1,000 scenarios takes 0.15–10 s depending mainly on the number of defaults, so Monte Carlo at $S=10^4$ remains minutes. Capital-allocation grid search becomes infeasible: $\binom{u+n-1}{n-1}$ explodes. Use the min-cost MILP (§4) or restrict allocation to Canadian banks.

### Limitations
* Cross-jurisdiction accounting differs (US GAAP vs IFRS). Resolution regimes differ, so $(\alpha,\beta)$ should become jurisdiction-specific.
* Aggregate BIS data cannot identify bilateral bank-level links.

---

## Proposed Version 2 implementation sequence
The order is chosen by (i) how much each item changes the main conclusions, according to the e18/e19 diagnostics, and (ii) dependencies.

| Step | Extension | Why at this point | Depends on |
|---|---|---|---|
| 0 | Freeze the Version 1 baseline: tag the results, snapshot tests, `headline_numbers.json` | Every later change must be compared with V1 | none |
| 1 | §5 Empirical calibration of λ and (α, β) | Parameter risk is 99.8% of ES variance; nothing else matters until this narrows | V1 |
| 2 | §1 Liquidity-driven insolvency and runs | Largest *known* omitted channel (first-order: expected loss ×2 in the pure run); prerequisite for any liquidity-policy claim | V1 |
| 3 | §3 Collateral and endogenous haircuts | Shares the liquidity state and sale queue with step 2 | Step 2 |
| 4 | §2 Interest-rate risk and repricing | Fixes the 2022–23 sign failure; interacts with forced sales (realised AC losses) | Steps 2–3 for the sale channel |
| 5 | §6 NPLs and IFRS 9 provisioning | Improves the credit-loss path in recession scenarios; independent of steps 2–4 | V1 (satellite model) |
| 6 | §4 Minimum-capital-cost optimisation | Should be built on the improved loss model, with a grid certificate | Steps 1–5 (any subset) |
| 7 | §7 Notebooks | Thin readers over final results; CI-executed | Any |
| 8 | §8 International extension | Largest data effort; optional | Steps 1–2 at minimum |

After each step:
1. Re-run e10, e11, e18 and e19 in `standard` mode.
2. Report which Version 1 conclusions survive.
3. Update `PROGRESS.md` with verified, preliminary and failed findings.
