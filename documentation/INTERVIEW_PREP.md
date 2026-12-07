# Interview preparation

How to talk about this project in quant, risk, central-bank, consulting and PhD interviews.
Headline numbers are in `results/headline_numbers.json`, generated from the results and never typed by hand. Quote them from there.

---

## 1. The 30-second pitch
> "I built a reproducible systemic-risk model of Canada's Big Six banks from public OSFI data. Bilateral exposures are confidential, so I reconstructed an ensemble of interbank networks consistent with the published totals.
> I then combined Eisenberg–Noe clearing with fire sales, funding runs and fat-tailed, market-calibrated shocks. The main finding is that the direct interbank channel is weak (spectral radius far below one), and systemic tail losses come from common-asset fire sales and default costs.
> I also built a robust CVaR capital-allocation optimiser and tested it strictly out of sample, including on networks it never saw. Then I audited it with an exhaustive grid. The tail optimum always concentrates capital, but which bank gets it isn't stable, and it raises average losses. So I report the trade-off rather than a single answer."

## 2. The 2-minute version (structure)
1. **Problem.** Contagion has two channels, and Canadian bilateral exposures are not public.
2. **Data.** OSFI M4/BCAR returns. Accounting checks pass on every bank-month. Every number is labelled observed, reconstructed, calibrated, hypothetical or simulated.
3. **Model.** Clearing (greatest fixed point) + fire sales + runs, with an exact loss-accounting identity.
4. **Findings.** ρ(M) ≪ 1; the ablation shows fire sales dominate; heavy tails raise ES substantially.
5. **Optimisation.** CVaR with common random numbers; out-of-sample and held-out-network evaluation; an exhaustive-grid audit showing that the tail optimum is a fragile corner, so the output is a Pareto front.
6. **Honesty.** The historical back-check over-predicts GFC/COVID losses and misses 2022–23 because there is no rate risk in the model. That limitation is reported, not hidden.

## 3. Likely technical questions and model answers

**Q: Why does a greatest clearing vector exist? Why compute the greatest one?**
The clearing map is monotone on the complete lattice $[0,\bar p]$, so Tarski's theorem gives greatest and least fixed points.
The greatest is the economically natural one: maximal payments, the outcome of a decentralised process starting from full payment. Picard iteration from $\bar p$ converges to it monotonically.
With default costs (Rogers–Veraart), fixed points can be non-unique. That is why the choice matters.

**Q: What does the spectral radius tell you, and what doesn't it?**
$M_{ij}=L_{ji}/E_i$ maps relative equity losses of debtors into creditors' relative losses. With ρ < 1, linear direct propagation dies out geometrically.
It says nothing about fire sales, runs or default costs, which are nonlinear and outside $M$. It also says nothing about transient amplification when $M$ is non-normal, so I report transient growth as well.

**Q: How do you derive ∂ρ/∂E_k?**
For a simple eigenvalue, $d\rho = u^\top dM\, v/(u^\top v)$. Equity $E_k$ enters only row *k* as $1/E_k$. Differentiating gives $-\rho u_k v_k/(E_k u^\top v)$. I verified it with central finite differences.

**Q: How did you reconstruct the network, and how wrong could it be?**
I used maximum entropy (IPF) as the baseline, plus sparse vertices of the transportation polytope (≤ 2n−1 links), core–periphery, random-feasible and fitness-model networks, all with exact marginals.
Anand–Craig–von Peter show maximum entropy understates contagion and sparse networks overstate it. I report the whole ensemble, and the tail-loss range across it is narrow.
The big unknown is θ, the within-Big-Six share of reported interbank positions. I vary it in sensitivity analysis.

**Q: Why ES rather than VaR?**
ES is coherent (subadditive) and sensitive to the shape of the tail. It can also be optimised as a linear programme via Rockafellar–Uryasev. VaR ignores everything beyond the quantile, and in this model the loss distribution is bimodal in the tail (defaults vs no defaults).

**Q: Your optimiser put all capital in one bank. Isn't that a bug?**
It isn't a bug, but the single-bank answer isn't robust, and finding that out was the point of the audit.
1. **Check it globally.** I evaluated every allocation on a 3,003-point simplex grid with common random numbers. The ES-minimiser is always a corner (one bank gets everything), so the concentration is real for this objective.
2. **Check stability.** BNS wins at 95%, 97.5% and 99% and on every held-out network; the network doesn't matter because the direct channel is weak. But TD wins at 99.5%, CIBC wins on one of three fresh shock samples, and TD wins if injected cash isn't haircut in default. At 99% the paired-bootstrap CI for the gap to the runner-up (CIBC) includes zero. COBYLA found the grid optimum; greedy, SLP and differential evolution did not.
3. **Explain it.** With no default costs and no fire sales, capital doesn't change systemic loss at all; that follows from the loss identity. So capital only helps by *preventing* defaults. In the 1% tail every bank defaults, so spreading capital saves nobody. Fifty billion in BNS cuts its stressed PD from about 28% to under 1% and keeps it solvent in 57% of tail scenarios. BNS is chosen because it combines a high equity ratio, a low stressed PD and large size, so saving it avoids the most deadweight cost per dollar.
4. **The cost.** Out of sample, the corner lowers ES by about 4% versus equal, but raises expected loss by about a third. Spread allocations that minimise mean loss beat equal allocation on *both*. A 40% cap is a bad compromise: most of the mean cost, little of the tail gain.

So I report the mean–tail Pareto front and blended allocations rather than "give it all to bank X".

**Q: How do you avoid overfitting the optimiser?**
I use separate shock samples for optimisation and evaluation, and separate training and held-out networks. Common random numbers are used only *within* each comparison.

**Q: Is the satellite regression causal?**
No. These are reduced-form associations with bank fixed effects and Driscoll–Kraay standard errors (cross-sectional dependence across six banks facing common shocks).
The unemployment coefficient even has the wrong sign. I report it and attribute it to collinearity with GDP growth.

**Q: How would you validate a model with zero observed defaults?**
You can't validate tail probabilities statistically. I validate the mechanics (identities, analytic cases, solver agreement), convergence, and direction/magnitude in historical windows.
The honest result is over-prediction in deep downturns and a sign error in a rate-driven episode.

**Q: What would you do with more time or data?**
* Estimate price impact from Canadian transaction data.
* Add interest-rate risk in the banking book and net-interest-margin dynamics.
* Use supervisory bilateral data under appropriate access.
* Optimise a blended mean–tail objective that includes the cost of capital.

**Q: Why is CoVaR identical for all six banks?**
The distress sets aren't identical; they overlap only about 50%. The cause is mechanical. System loss *includes* the conditioning bank's own loss, which is capped at its equity, and the top 5% of every distress set is the same all-default scenarios. So the 95% quantile is the same order statistic. Excluding the bank's own loss, or using quantile-regression ΔCoVaR, gives bank-specific values. The lesson: check what a measure conditions on before interpreting it.

**Q: Why does emergency liquidity assistance do nothing in your model?**
Three model features, not an empirical fact:
1. ELA adds cash and an equal liability, so equity/assets *falls*, and the leverage-target rule spends the cash on repaying debt.
2. Runs only start when a bank is already nearly insolvent.
3. A solvent bank that can't meet outflows is flagged but never defaults.

There is no liquidity-driven insolvency, so a liquidity facility has nothing to prevent. I estimated the size of the missing channel: in a pure funding run it more than doubles expected loss and list it as the main open limitation.

**Q: Which uncertainty matters most: the network or the parameters?**
Parameters, by far. In a factorial over 8 reconstructed networks (all methods) × parameter draws × MC repetitions, parameters explain about 95% of the variance of ES99 and the network almost none. Effort should go into estimating price impact and default costs.

## 4. Behavioural angles
* **A hard bug:** a structural policy (exposure limit) was silently overwritten when evaluated on held-out networks, so it always showed zero effect. I caught it by noticing the limit didn't bind even when tightened, traced the network override, and made policies transform each evaluation network.
* **A result I didn't like:** the historical back-check missing the 2022–23 sign. I reported it and diagnosed the missing rate channel. An "oracle" run with the realised asset return gets the sign right, so the failure is in macro transmission, not in the balance-sheet engine.
* **Auditing my own headline:** the tail-optimal capital allocation looked clean in fast mode, but at standard precision different optimisers disagreed. I built an exhaustive grid, found the "best bank" was not robust, and withdrew the claim.
* **Communicating uncertainty:** every figure has a footnote stating data status, and every number in the paper is generated from results files.

## 5. Questions to ask interviewers
* How do you handle reconstruction uncertainty when bilateral data are unavailable?
* Which channel do you consider most under-modelled in your current stress-testing framework?
* How are price-impact parameters calibrated in your fire-sale models?
