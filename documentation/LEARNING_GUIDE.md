# Learning guide

This guide is for someone who knows intermediate economics, linear algebra and probability, but not network finance. Read it alongside `METHODOLOGY.md`, which gives the precise definitions, and the code. Each section ends with the file to open next.

---

## 1. The one picture to keep in mind

A bank's balance sheet:

```
ASSETS                                   LIABILITIES + EQUITY
external assets x (loans, bonds, ...)    external liabilities (deposits, wholesale funding)
interbank assets  Σ_j L[j,i]             interbank liabilities  Σ_j L[i,j]
                                          equity E = assets − liabilities
```

`L[i, j]` is the amount **bank *i* owes bank *j***. The same number is a liability for *i* and an asset for *j*.
When *i* cannot pay in full, *j* loses part of an asset, and *j*'s equity falls. That is **direct (counterparty) contagion**.

When distressed banks sell assets to raise cash, prices fall. **Every** bank holding the same asset is marked down, even with no bilateral link to the seller. That is **indirect (common-asset / fire-sale) contagion**.

Most of what this project finds about Canada comes down to one comparison: the second channel is much larger than the first (see §7).

Code: `src/systemic_risk/balance_sheets/system.py`.

## 2. Worked example: the Appendix C six-bank network (SYNTHETIC)

Banks A–F have equity A = 10, B = 7, C = 9, D = 6, E = 8, F = 5 (hypothetical CAD bn). The interbank liabilities are:

| debtor → creditor | amount |
|---|---|
| A → B | 12 |
| A → C | 8 |
| B → D | 9 |
| B → C | 4 |
| C → E | 11 |
| C → D | 4 |
| D → F | 8 |
| E → F | 7 |
| F → A | 5 |

Bank A suffers a CAD 15 bn loss on its external assets.

### 2.1 Fixed-recovery cascade (recovery R = 20%) — the "textbook" simulation

The rule: a bank defaults when its equity is ≤ 0. Each creditor of a newly defaulted bank then loses (1 − R) × the amount owed to it, i.e. 80% of the exposure.

| Round | Event | Arithmetic | Result |
|---|---|---|---|
| 0 | A is shocked | 10 − 15 = −5 | **A defaults** |
| 1 | A's creditors lose 80% | B: 7 − 0.8·12 = −2.6<br>C: 9 − 0.8·8 = 2.6 | **B defaults**; C survives (for now) |
| 2 | B's creditors lose 80% | D: 6 − 0.8·9 = −1.2<br>C: 2.6 − 0.8·4 = −0.6 | **D and C default** |
| 3 | C's and D's creditors lose 80% | E: 8 − 0.8·11 = −0.8<br>F: 5 − 0.8·8 = −1.4 | **E and F default** |

All six banks fail. The default rounds are [0, 1, 2, 2, 3, 3], exactly what `tests/test_clearing.py::test_appendix_c_cascade` asserts.

### 2.2 Eisenberg–Noe clearing — the same shock, recovery determined in equilibrium

Each bank here has CAD 30 bn of external liabilities. A therefore owes 20 (interbank) + 30 (external) = 50 in total.

After the shock, A has 55 − 15 = 40 of external assets, plus 5 receivable from F. F is solvent, so it pays in full.
A can pay 45 of 50, a recovery rate of **90%**, not 20%. Creditors share the shortfall pro rata:
* B receives 12 × 0.9 = 10.8, a loss of 1.2, leaving equity 5.8;
* C receives 8 × 0.9 = 7.2, a loss of 0.8, leaving equity 8.2.

**Only A defaults.** The clearing vector is p = (45, 43, 45, 38, 37, 35) = p̄ for every bank except A (`results/e03_demo/summary.json`).

**Lesson.** Recovery assumptions drive cascade results. Under the fixed-recovery cascade, six banks fail at R ≤ 0.2, four at R = 0.3, two at R = 0.4, and only A from R = 0.5 upward (figure `f07b_failure_rate_by_recovery`).
Assuming low exogenous recovery mechanically creates contagion. Endogenous clearing computes the recovery from the balance sheets.
Default costs (Rogers–Veraart α = 0.9, β = 0.95) reduce A's payment to 40.75 in this example. It is still only A that defaults.

Code: `src/systemic_risk/clearing/eisenberg_noe.py`. Experiment: `e03_demo`.

## 3. Why the greatest clearing vector, and how it is computed
The clearing condition $p = \min(\bar p, \max(0, x + \Pi^\top p))$ is a fixed point of a monotone map. By Tarski's theorem a greatest fixed point exists.

* **Picard iteration** starting from $\bar p$ decreases monotonically to the greatest fixed point.
* The **default-set algorithm** guesses who defaults, solves a linear system for their payments, and updates the guess. The default set only grows, so it finishes in at most *n* steps.
* The **LP** maximises total payments subject to the clearing constraints.

All three agree in the tests to 1e-8. Seeing *why* they agree is a good exercise (hint: the LP's objective is increasing in *p*).

## 4. Spectral radius: the one-number summary of direct amplification
$M_{ij}=L_{ji}/E_i$ converts a 1% equity loss at debtor *j* into the equity loss it causes at creditor *i*.
Starting from an initial loss vector $h_0$, losses after *t* rounds of linear propagation are $M^t h_0$, so they grow or shrink like $\rho(M)^t$.

Compare two cases:

* **Appendix C demo network: ρ(M) ≈ 1.43.** Interbank claims there are large relative to equity, so first-order losses are amplified. That is why the fixed-recovery cascade of §2.1 can wipe out every bank.
* **Big Six, baseline reconstruction: ρ(M) ≈ 0.14** (`results/e02_network_spectral`). Interbank claims among the six are small relative to their equity, so direct propagation dies out quickly.

ρ < 1 is a statement about the *linear, direct* channel only.

**Exercise.** Use `sensitivity_to_equity` to find which bank's equity most reduces ρ. Then check the answer with a finite difference (`finite_difference_equity`).

## 5. Fire sales in five lines
1. A shock lowers equity.
2. A bank below its leverage trigger must sell assets to deleverage.
3. Selling *Q* of asset *k* lowers its price by a factor $e^{-\lambda_k Q}$.
4. Every holder of *k* is marked down.
5. More banks breach their triggers → more sales → go to step 3.

The engine iterates this together with clearing until nothing changes. The accounting identity (equity destroyed + external creditor loss = shock + fire-sale loss + default costs) is checked every time.

Code: `fire_sales/engine.py` (read the docstring first).

## 6. Monte Carlo and tail risk
Random scenarios are drawn from a calibrated multivariate distribution (Gaussian, Student-t, jumps or regimes), and the engine runs on each.
* VaR$_{99}$ is the 99th percentile of systemic loss.
* ES$_{99}$ is the average loss beyond VaR$_{99}$.

ES responds to how bad the tail is; VaR does not. Monte Carlo error shrinks like $1/\sqrt{N}$ (figure `f09b_mc_convergence`). Heavy tails, as in Student-t, raise ES far more than VaR$_{95}$.

## 7. How to read the main findings
* **Ablation** (`results/e10_ablation`): switching off fire sales collapses expected systemic loss. Switching off interbank exposures barely changes it.
* **Capital allocation** (`results/e12_optimization`): minimising the 1% tail can favour concentrating capital in one bank. That improves ES but worsens *average* losses. Optimisation objectives encode values.
* **Policy** (`results/e14_policy`): instruments acting on the common-asset channel (market stabilisation, liquidity requirements) dominate bilateral exposure limits in this model. That is a model statement, conditional on calibrated price impact.

## 8. Reading order for the code
1. `balance_sheets/system.py`
2. `clearing/eisenberg_noe.py`
3. `spectral/stability.py`
4. `contagion/debtrank.py`
5. `fire_sales/engine.py`
6. `stochastic/processes.py`
7. `simulation/montecarlo.py`
8. `risk_metrics/measures.py`
9. `optimization/capital.py`
10. `reporting/experiments.py`, where every experiment is wired up

## 9. Exercises
1. Re-run §2.1 with R = 0.35 by hand, then check the result with `fixed_recovery_cascade`.
2. Prove that the default-set algorithm terminates in at most *n* iterations.
3. Show that if *Q* is sold continuously along the exponential inverse demand curve, proceeds are $\frac{1}{\lambda}(1-e^{-\lambda Q})$ and the impact cost is $Q-\frac{1}{\lambda}(1-e^{-\lambda Q})$. Compare this with the engine's conservative convention of executing a whole round at the post-impact price $Qe^{-\lambda Q}$.
4. Explain why ES is subadditive and VaR is not, using a two-asset example.
5. Change `deleverage_trigger` in `configs/fast.yaml`, re-run `e10_ablation`, and interpret the result.

---

# Part II: Model cards

Each card follows the same ten-point template:
1. what the model does and why it is needed;
2. its economic relevance;
3. the formal definition;
4. the symbols;
5. its assumptions;
6. a worked numerical example;
7. where it is in the code;
8. its limitations;
9. how to interpret its output;
10. interview questions.

The worked numbers were produced by running the package code (the snippets are in the cards). Those labelled *synthetic* are toy examples, not Canadian data.

## C1. Graph theory and adjacency matrices
1. **What and why.** A financial system is a weighted directed graph G = (V, E, W). Banks are nodes; an edge i→j means *i owes j*. Graphs make "who is exposed to whom" computable.
2. **Economics.** Counterparty losses travel *against* the edge direction, from a failing debtor to its creditors. Centrality and connectivity are candidate summaries of exposure, but they are **not** risk measures by themselves.
3. **Definition.** Weighted adjacency $L\in\mathbb R_{\ge0}^{n\times n}$ with $L_{ij}$ = amount *i* owes *j*, and binary adjacency $A_{ij}=1[L_{ij}>0]$.
   * out-degree $k_i^{out}=\sum_j A_{ij}$ (number of creditors);
   * in-degree $k_i^{in}=\sum_j A_{ji}$ (number of debtors);
   * density $\sum A/(n(n-1))$.
4. **Symbols.** *n* institutions; $L_{ij}$ in CAD bn; row sum = interbank liabilities; column sum = interbank assets.
5. **Assumptions.** Exposures are netted at the bilateral level, and one layer is shown at a time.
6. **Example (Appendix C, synthetic).** Out-degrees are (2,2,2,1,1,1) and in-degrees (1,1,2,2,1,2). There are 9 links among 30 possible ordered pairs, so density = 0.30.
7. **Code.** `networks/metrics.py::node_metrics, system_metrics`.
8. **Limits.** Degree ignores size, and the Canadian matrix is **reconstructed**, so its topology is an assumption.
9. **Interpretation.** In this project centrality rankings correlate only partly with simulated systemic losses (e06). Centrality is a screening tool, not a verdict.
10. **Questions.** Why can PageRank on the *liability* graph mislead about who is systemically important? Which orientation do you use for "who transmits losses"?

## C2. Eigenvalues, spectral radius and linear stability
1. **What and why.** The spectral radius of the capital-adjusted exposure matrix summarises whether *linear* distress propagation dies out.
2. **Economics.** It measures how large interbank claims are relative to the capital that absorbs losses.
3. **Definition.** $M_{ij}=L_{ji}/E_i$, $\rho(M)=\max|\lambda(M)|$, with linear propagation $h_{t+1}=Mh_t$. If ρ < 1 then $M^t\to0$. The sensitivity is $\partial\rho/\partial E_k = -\rho\,u_kv_k/(E_k\,u^\top v)$, with *u* and *v* the left and right Perron vectors.
4. **Symbols.** $h_t$ = relative equity losses; $E_i$ = equity.
5. **Assumptions.** Linear transmission, losses not capped at 100%, zero recovery on the linear term, and a simple Perron root (needed for differentiability).
6. **Example.** For the 2×2 matrix $M=\begin{pmatrix}0&a\\b&0\end{pmatrix}$, ρ = √(ab). With a = 2 and b = 0.5, ρ = 1: distress oscillates without decay. For Appendix C, ρ = 1.430. In row A of M, the only non-zero entry is 5/10 = 0.5, F's debt to A over A's equity.
7. **Code.** `spectral/stability.py` (`exposure_matrix`, `perron`, `sensitivity_to_equity`, `finite_difference_equity`, `transient_growth`).
8. **Limits.** ρ < 1 does not rule out defaults. Nonlinear channels (fire sales, default costs) sit outside M. For a non-normal M, $\|M^t\|$ can grow transiently even when ρ < 1.
9. **Interpretation.** Big Six ρ ≈ 0.14 means the direct linear channel is weak, so the model's tail risk must come from other channels.
10. **Questions.** Derive ∂ρ/∂E_k. When does it fail to exist? Why does a non-normal M matter?

## C3. Fixed-point theory and Eisenberg–Noe / Rogers–Veraart clearing
1. **What and why.** Clearing computes mutually consistent payments when some banks cannot pay in full. Recovery is then an equilibrium outcome, not an assumption.
2. **Economics.** It separates insolvency losses from creditor losses and gives creditor recovery rates.
3. **Definition.** $\bar p_i=\sum_jL_{ij}+\ell_i$, $\Pi_{ij}=L_{ij}/\bar p_i$.
   * EN: $p=\min(\bar p,\ x+\Pi^\top p)$.
   * RV: $p_i=\bar p_i$ if $x_i+(\Pi^\top p)_i\ge\bar p_i$, else $\alpha x_i+\beta(\Pi^\top p)_i$.
   * The map is monotone on the lattice $[0,\bar p]$, so Tarski gives greatest and least fixed points.
4. **Symbols.** *x* = external assets after shock; $\ell$ = external liabilities; α, β = realisation rates on external and interbank assets in default.
5. **Assumptions.** Pro-rata priority among creditors (including external), limited liability, and a one-shot simultaneous settlement.
6. **Example (synthetic).** Bank 1 owes 10 to bank 2 plus 5 externally ($\bar p_1=15$). Bank 2 owes 4 to bank 1 plus 6 externally ($\bar p_2=10$), with x = (8, 12).
   * Bank 2 is solvent and pays 10, including 4 to bank 1.
   * Bank 1 has 8 + 4 = 12 < 15, so it pays 12 (recovery 80%).
   * Bank 2 receives 12 × 10/15 = 8 and stays solvent.
   * `clear` returns p = (12, 10) with defaults (True, False).
7. **Code.** `clearing/eisenberg_noe.py` (default-set algorithm, Picard, LP). `tests/test_independent_verification.py` checks it against an LP and a hand-written iteration.
8. **Limits.** With α, β < 1, equilibria can be multiple; the project reports the greatest. Clearing is one-period and ignores timing.
9. **Interpretation.** Endogenous recovery is usually much higher than "textbook" fixed recoveries (Appendix C: 90% vs 20%).
10. **Questions.** Why is Picard from $\bar p$ monotone decreasing? Why does the LP give the EN vector, and why not the RV one?

## C4. DebtRank
1. **What and why.** DebtRank propagates *distress* (equity impairment) before any default, capturing mark-to-market contagion.
2. **Economics.** It models creditors revaluing claims on weakened debtors.
3. **Definition (original, Battiston et al. 2012).** $W_{ij}=\min(1, L_{ji}/E_i)$. Distressed nodes transmit **once**:
   * $h_i(t)=\min(1, h_i(t-1)+\sum_{j\in D(t-1)}W_{ij}h_j(t-1))$;
   * states move U → D → I (undistressed, distressed, inactive).
4. **Symbols.** $h_i\in[0,1]$ = relative equity loss.
5. **Assumptions.** Linear loss transmission, capped at 1, and a single transmission per node (avoids double counting along cycles).
6. **Example (Appendix C, synthetic; A starts at 50% distress).** The rounds give:

   | Round | A | B | C | D | E | F |
   |---|---|---|---|---|---|---|
   | 1 | 0.5 | 0.5 | 0.444 | 0 | 0 | 0 |
   | 2 | 0.5 | 0.5 | 0.667 | 0.796 | 0.444 | 0 |
   | 3 | 0.5 | 0.5 | 0.667 | 0.796 | 0.444 | 1 |
   | final | 1 | 0.5 | 0.667 | 0.796 | 0.444 | 1 |

   For example, $h_C$ = 8/9 × 0.5 = 0.444, then + 4/9 × 0.5 = 0.667. The DebtRank value is 0.619 (`debtrank_original`).
7. **Code.** `contagion/debtrank.py` (original and linear/differential variants).
8. **Limits.** No clearing, no recovery, and no fire sales; it overstates transmission when exposures exceed equity (the cap at 1).
9. **Interpretation.** Use it as a ranking device, compared with simulated losses (e06).
10. **Questions.** Why the U/D/I states? How does the differential (Bardoscia et al.) version differ?

## C5. Brownian motion, SDEs and geometric Brownian motion
1. **What and why.** Asset values evolve randomly. GBM keeps them positive and gives log-normal returns.
2. **Economics.** Shocks to loan books, bonds and equities drive the stress.
3. **Definition.** $dV=\mu V\,dt+\sigma V\,dW$. The exact solution is $V_T=V_0\exp((\mu-\sigma^2/2)T+\sigma\sqrt T Z)$ with Z ~ N(0,1).
4. **Symbols.** μ = drift; σ = volatility; W = Brownian motion with independent Gaussian increments of variance dt.
5. **Assumptions.** Constant μ and σ, continuous paths. Student-t, jump and regime variants relax this (variance-matched).
6. **Example.** $V_0$ = 100, μ = 5%, σ = 20%, T = 1, and a 1-in-100 shock z = −2.326 give $V_T$ = 100·exp(0.03 − 0.465) = **64.7**.
7. **Code.** `stochastic/processes.py::ShockModel.sample_log_returns` (exact discretisation, one step = horizon).
8. **Limits.** Gaussian tails are thin. A one-step horizon has no path dependence.
9. **Interpretation.** At matched variance, the Student-t model raises ES99 well above Gaussian (e04).
10. **Questions.** Why is the drift of log V equal to μ − σ²/2? Why must variance be matched before comparing tails?

## C6. Correlation and Cholesky decomposition
1. **What and why.** Generates correlated shocks from independent normals.
2. **Economics.** A common factor is what makes losses arrive together.
3. **Definition.** For a correlation C = LLᵀ with L lower-triangular, Z = Lε has Cov(Z) = C. A non-PSD matrix is repaired with Higham's nearest-correlation projection.
4. **Symbols.** ε ~ N(0, I).
5. **Assumptions.** Joint normality (or a normal-variance mixture for *t*).
6. **Example.** For C = [[1, 0.5], [0.5, 1]], L = [[1, 0], [0.5, 0.866]]: $Z_2=0.5\varepsilon_1+0.866\varepsilon_2$.
7. **Code.** `stochastic/processes.py::safe_cholesky, nearest_correlation`.
8. **Limits.** Linear correlation does not describe tail dependence; the regime model adds stress-dependent correlation.
9. **Interpretation.** In the Canadian calibration, class correlations of 0.7–0.9 dominate idiosyncratic bank shocks (vol ≈ 0.5%). The e18 CoVaR audit shows this.
10. **Questions.** What happens to Cholesky when C is singular? How does the project handle it?

## C7. Monte Carlo integration
1. **What and why.** Estimates expectations and tail measures that have no closed form.
2. **Economics.** Gives distributions of system losses, not just one scenario.
3. **Definition.** $\hat\mu_N=\frac1N\sum f(X_s)$, with standard error $\hat\sigma/\sqrt N$. For a probability *p*, SE = √(p(1−p)/N).
4. **Symbols.** N = number of paths.
5. **Assumptions.** IID draws with finite variance.
6. **Example.** Estimate P(Z > 2.326) = 1%:
   * N = 1,000: 0.0080 (SE 0.0028);
   * N = 100,000: 0.0102 (SE 0.0003).
7. **Code.** `simulation/montecarlo.py` (seeded `SeedSequence` streams, CRN, batching, process pool).
8. **Limits.** Tail estimates converge slowly. ES99 rests on only 1% of the paths.
9. **Interpretation.** Always quote MC SEs or bootstrap CIs (f09b).
10. **Questions.** Why do common random numbers reduce the variance of *differences* between allocations?

## C8. VaR and CVaR (expected shortfall)
1. **What and why.** These are tail risk summaries; CVaR is the project's optimisation objective.
2. **Economics.** Regulators care about severe but plausible losses.
3. **Definition.** $\text{VaR}_\alpha$ = α-quantile. $\text{CVaR}_\alpha=\min_\eta\{\eta+\frac{1}{(1-\alpha)N}\sum_s(L_s-\eta)^+\}$ (Rockafellar–Uryasev). Its minimiser is $\eta=\text{VaR}_\alpha$.
4. **Symbols.** $L_s$ = scenario loss.
5. **Assumptions.** Equally weighted scenarios.
6. **Example.** Losses {0, 1, 1, 2, 3, 3, 5, 8, 13, 40}:
   * VaR90 = 13, CVaR90 = 13 + (40 − 13)/(0.1 × 10) = **40**;
   * VaR80 = 8, CVaR80 = **26.5**, the mean of the top two (13 and 40).
7. **Code.** `risk_metrics/measures.py::var, cvar, cvar_ru_objective`. Tests compare the three representations.
8. **Limits.** ES is estimated from few points, and a discrete tail needs the RU form to handle ties.
9. **Interpretation.** ES is coherent (subadditive) and convex in the loss vector, which makes the RU LP possible.
10. **Questions.** Show that VaR is not subadditive. Why is the RU objective convex in (η, losses)?

## C9. Fire sales and price impact
1. **What and why.** Forced sales depress prices for everyone holding the same asset.
2. **Economics.** This is the indirect contagion channel; it dominates in this model (e10 ablation).
3. **Definition.** $P_k=P_{k,0}e^{-\lambda_kQ_k}$. Each round's sales execute at the post-impact price. The mark-to-market loss is holdings × price drop.
4. **Symbols.** λ = impact per CAD bn sold; Q = cumulative sales.
5. **Assumptions.** Price impact is permanent within the horizon. Sales are triggered by a leverage target (trigger 4%, target 4.5%), runs, or resolution.
6. **Example.** λ = 2% per 100 bn and Q = 50 bn give a price factor of exp(−0.01) = 0.990: a 1% drop on every holder's position.
7. **Code.** `fire_sales/engine.py`, `fire_sales/price_impact.py`.
8. **Limits.** λ is **calibrated, not estimated** from Canadian data. There are no buyers' balance sheets and no central-bank backstop except as a policy experiment.
9. **Interpretation.** Policies that act on prices or reduce forced selling score best, conditional on λ.
10. **Questions.** Why is the leverage-target rule pro-cyclical? Why does ELA not help in this engine (see e18)?

## C10. Econometrics (satellite model, diagnostics, VAR)
1. **What and why.** Links macro-financial shocks to bank asset returns so that scenarios can be translated into shocks.
2. **Economics.** It transmits macro conditions to bank balance sheets.
3. **Definition.** Panel regression of deleveraged bank asset returns on macro changes, with bank fixed effects and Driscoll–Kraay SEs. A VAR(1) captures macro dynamics. Diagnostics: ADF/KPSS (unit roots), Ljung–Box (autocorrelation), Breusch–Pagan (heteroskedasticity), VIF (collinearity).
4. **Symbols.** See METHODOLOGY §9.
5. **Assumptions.** Linearity, stable coefficients over 2005–2019, **no causal interpretation**.
6. **Example (OBSERVED data, `results/e17_econometrics`).**
   * Credit-spread change coefficient −0.69 (DK SE 0.10). GDP growth +0.14 (SE 0.06, p ≈ 0.02).
   * Unemployment change +0.35 (p ≈ 0.06): wrong sign, attributed to collinearity.
   * OOS RMSE 0.596 vs 0.648 for the benchmark. Breusch–Pagan p ≈ 2e−6 (heteroskedastic), hence robust SEs.
7. **Code.** `econometrics/models.py, econometrics/scenarios.py`.
8. **Limits.** Six banks and common regressors give few effective observations. There is no rate risk in the banking book, which explains the 2022–23 sign error.
9. **Interpretation.** Use the coefficients as a reduced-form mapping, not as structural effects.
10. **Questions.** Why Driscoll–Kraay rather than clustered SEs? What would identification require?

## C11. Numerical optimisation of capital allocation
1. **What and why.** Chooses injections c ≥ 0 with Σc ≤ B to minimise ES of systemic loss.
2. **Economics.** It is a stylised macroprudential capital allocation.
3. **Definition.** $\min_c \text{CVaR}_{0.99}(L(c))$. Because defaults switch on and off, L(c) is **nonconvex and discontinuous** in c. Solvers used:
   * greedy;
   * SLP (an RU LP on a linearisation, trust region);
   * COBYLA;
   * differential evolution;
   * an exhaustive simplex grid (global **on the grid**).
4. **Symbols.** B = budget (CAD 50 bn in standard mode).
5. **Assumptions.** Capital enters as cash plus equity. Losses are measured from the recapitalised baseline.
6. **Example.** Allocating B = 10 in units of 5 among 3 banks gives 6 grid points: (10,0,0), (0,10,0), (0,0,10), (5,5,0), (5,0,5), (0,5,5). The grid evaluates all of them on the same scenarios and takes the minimum.
7. **Code.** `optimization/capital.py`; `validation/audit.py::simplex_grid, evaluate_grid`.
8. **Limits.** No global optimality on the continuum. The ES argmin is a **single-bank corner** (e18) whose bank changes with α, the shock seed and the cash convention (not with the network), and it raises mean loss.
9. **Interpretation.** Report the mean–tail Pareto front and blended solutions, not a single argmin. Per-bank caps are a blunt tool: in e18 a 40% cap kept most of the mean cost and little of the tail gain.
10. **Questions.** Why can a local optimiser stall at the equal allocation? Why use common random numbers?

## C12. Robust optimisation
1. **What and why.** Guards against network misspecification.
2. **Economics.** Bilateral exposures are unknown, so decisions should not hinge on one reconstruction.
3. **Definition.**
   * Mixture: $\text{CVaR}(\cup_m L_m(c))$, the ES of losses pooled across networks.
   * Worst case: $\max_m \text{CVaR}(L_m(c))$ over the **sampled** ensemble.
4. **Symbols.** m = network index.
5. **Assumptions.** Ensemble members are equally plausible (a modelling choice, not an estimate).
6. **Example.** Allocation a has ES (100, 140) on two networks; allocation b has (120, 125). The worst case picks b (125 < 140). Pooling with equal weight would compare tail averages instead, and could pick a.
7. **Code.** `optimization/capital.py::Problem(aggregation=...)`.
8. **Limits.** Robust only to the sampled networks. In this model network uncertainty is small relative to parameter uncertainty (e18).
9. **Interpretation.** Most of the uncertainty is in parameters (λ, recovery, triggers), not in the network.
10. **Questions.** What is the price of robustness? How would you choose ensemble weights?

## C13. Financial accounting and regulatory capital
1. **What and why.** Every model step must preserve Assets = Liabilities + Equity.
2. **Economics.** Recapitalisation and liquidity support have different balance-sheet effects.
3. **Definitions.**
   * Capital injection: cash +c, equity +c.
   * ELA: cash +c, liabilities +c, equity unchanged.
   * CET1 ratio = CET1 / RWA (risk-weighted); leverage ratio ≈ Tier 1 / exposure measure. Neither is the same as book equity / total assets.
4. **Symbols.** RWA = risk-weighted assets.
5. **Assumptions.** The project uses book equity for solvency and reports CET1 only as a labelled approximation.
6. **Example (synthetic).** A bank with assets 100, liabilities 95 and equity 5 receives 2.
   * Injection: assets 102, equity 7, ratio 6.9%.
   * ELA: assets 102, liabilities 97, equity 5, ratio 4.9%. The ratio *falls*, which in this engine can trigger deleveraging that repays the loan.
7. **Code.** `balance_sheets/system.py::with_capital_injection, with_liquidity_assistance`.
8. **Limits.** No risk weights inside the engine. Regulatory thresholds are not hard-coded as rules.
9. **Interpretation.** This is why ELA has no effect in e14/e18: under a leverage target, liquidity that adds liabilities is used to repay debt.
10. **Questions.** Why does ELA lower the equity/assets ratio? What would make ELA effective in the model (e.g. exempting ELA from the leverage target)?

## C14. The economics of contagion
1. **What and why.** This card ties the channels together.
2. **Economics.** There are three channels:
   * direct counterparty losses (clearing);
   * indirect common-asset losses (fire sales);
   * funding runs.
   Connectivity can diversify small shocks and spread large ones ("robust yet fragile").
3. **Definition.** Loss identity: equity destroyed + external creditor loss = shock loss + fire-sale loss + default costs (verified to about 1e−12).
4–5. **Symbols and assumptions.** See METHODOLOGY §7.
6. **Example.** In the ablation, switching off fire sales removes most systemic loss; switching off the interbank layer barely changes it (`results/e10_ablation`).
7. **Code.** `validation/analysis.py::ablation`.
8. **Limits.** Conditional on the calibrated λ and the reconstructed network.
9. **Interpretation.** For Canada's Big Six in this model, the common-asset channel, not the bilateral network, drives tail risk.
10. **Questions.** Why is a small ρ(M) consistent with large systemic tail losses?
