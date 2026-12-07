# Version 1 final audit

**Date:** 2026-12-07. **Scope:** the complete Version 1 project after the dashboard overhaul: mathematics, statistics, software, research deliverables and dashboard.

**Basis:** the 38-section master specification, the supplementary instructions, the e18/e19 audits, every file in `results/`, the paper, consulting report, slides, README, dashboard and `EXTENSION_ROADMAP.md`.

**Nature of this audit.** This is an internal audit. It was carried out by the same AI-assisted process that built the project. It is not an independent external review. Nothing in it amounts to independent *empirical* validation of the model, which the available data cannot provide (Section 3.7).

**Reproduce the checks:**
```bash
.venv/bin/python -m pytest                        # 186 tests
.venv/bin/ruff check .                            # lint
.venv/bin/python scripts/smoke_dashboard.py       # all dashboard pages + one simulator run
.venv/bin/python scripts/final_audit_checks.py    # 56 independent re-derivations (new, ~1 min)
```

## 1. Verdict

| Area | Verdict |
|---|---|
| Mathematics | **Sound.** Every core computation agrees with an independent re-implementation, within floating-point tolerance (Section 2). |
| Statistics | **Sound, with disclosed limits.** No data leakage in the out-of-sample exercises. Held-out evaluation is genuine. One overstatement of statistical confidence was corrected (C1). Tail estimates in the optimisation samples rest on few scenarios; this is now disclosed (N1). |
| Software | **Passes.** 186/186 tests, lint clean, 15/15 dashboard smoke checks, no broken dependencies. Dependency declarations were incomplete and are fixed (N5). Code formatting is not enforced (U1). |
| Deliverables | **Consistent.** Every number in the paper, report and slides is generated from `results/`. The hard-coded numbers were checked one by one. Reconstructed exposures are never presented as observed. Four uncited references were fixed (N4). |
| Publication readiness | **Ready as an independent research portfolio and working paper.** Not ready for journal submission without the items in Section 6. |

**Issue counts:**
- 1 critical issue, found and fixed;
- 7 noncritical issues, fixed;
- 9 noncritical issues, open and documented;
- Version 2 items as listed in `EXTENSION_ROADMAP.md`.

No validated mathematical logic was changed, and no experiment was rerun. The only re-simulation was e04 at its stored seed, to test reproducibility; it wrote nothing.

## 2. Mathematics: independent re-derivations

`scripts/final_audit_checks.py` re-derives each quantity with its own code and compares it with the package output or the stored result. Result: **56/56 checks passed.**

| Item | Check (own implementation) | Result |
|---|---|---|
| Accounting identities | Total assets and equity equal the OSFI-reported values for every bank; A − (L + E) = 0; no negative entries; zero diagonal | Max diff 3e−13. The identity holds by construction, because external liabilities are derived. The real check is that assets and equity reproduce OSFI, and they do. |
| Network orientation | Row sums of L equal scaled reported interbank **liabilities**; column sums equal scaled **assets**; total = θ·min(assets, liabilities) with θ = 0.25 | ≤ 2e−9. Convention L[i,j] = i owes j confirmed. |
| Max-entropy reconstruction | KKT structure: off-diagonal L_ij = x_i·y_j, so every 2×2 cross-ratio equals 1 | Max \|log ratio\| 1e−15 |
| Spectral radius | M[i,j] = L[j,i]/E_i built element-wise; ρ by eigendecomposition and by power iteration, compared with e02 | Exact match; ρ = 0.139 |
| Eigenvalue sensitivity | Analytic ∂ρ/∂E_k against own central finite differences | Relative error 3e−7 |
| Eisenberg–Noe / Rogers–Veraart clearing | Own Picard iteration from p̄ (greatest fixed point by monotonicity) against the default-set algorithm. 800 scenarios, EN and RV (α = 0.9, β = 0.95), 2,696 bank defaults | ≤ 9e−13; fixed-point residual ≤ 9e−13 |
| DebtRank | Own Battiston et al. (2012) implementation on 20 random networks | Exact match |
| Fire-sale accounting | 3,000 Student-t scenarios: systemic loss = shock + fire-sale + default costs; fire-sale and default costs ≥ 0; impact never raises a price above its shocked level; all scenarios converged; zero shock gives zero loss | Gap ≤ 1.4e−12; all pass |
| Capital neutrality | A capital injection with zero shock gives zero systemic loss | 1e−13 |
| Stochastic dynamics / MC reproducibility | e04 Gaussian and Student-t re-simulated at the stored seed (20,000 scenarios each) | Max diff 9e−13. **Not bit-for-bit:** 67 and 152 of 20,000 losses differ in the last bits (see U2) |
| VaR / ES | Own empirical quantile and Acerbi–Tasche ES at 95 / 99 / 99.5%, plus expected loss, against `summary.json` and the package `cvar()` | ≤ 2e−13 |
| Optimisation constraints | c ≥ 0 and Σc ≤ B for every e12 and e19 allocation | Pass. e12 allocations are stored to 3 dp, so the sum is 50.001 for one heuristic. |
| Blended-allocation robustness (e19) | Max regret (blend and corner, w = 0.25 / 0.5 / 0.75), L1 budget share moved, and dominance counts, recomputed from the CSVs | Exact match: regret ≤ 0.37%; L1 ≤ 10%; dominance 3/3 by point estimate, 2/3 by CI |

**Also verified by reading the code, or by the test suite:**
- **MES** = E[L_i | L_sys ≥ VaR_α] follows Acharya et al.
- **CoVaR:**
  - The Girardi–Ergün CoVaR identity across banks is a documented artefact: self-inclusion of capped own losses plus a common all-default tail.
  - The quantile-regression estimator is an exact LP, certified optimal in all 24 fits and tested against brute force.
  - It is labelled DIAGNOSTIC everywhere and not used for any conclusion.
- **Robust optimisation:**
  - The mixture and worst-case objectives use disjoint training (8) and held-out (12) networks.
  - Both select the same allocation (BNS 35, CIBC 15). This is consistent with the weak direct channel and is now disclosed (N7).
- **No global-optimality claim.** The exhaustive grid is described as global only on its grid.
- **The test suite** independently checks:
  - clearing against an LP and against Picard;
  - CVaR computed three ways;
  - the analytic eigen-sensitivity against finite differences;
  - capital neutrality;
  - the performance-equivalence tests: serial vs multiprocess, and reduced vs dense clearing.

## 3. Statistics

### 3.1 Reproducibility
- Fixed seeds are recorded in `results/manifest.json`, along with the environment (Python 3.13.14, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2).
- Re-simulation reproduces stored losses to about 1e−12 and every reported statistic to ≤ 1e−9 (U2).

### 3.2 Independent held-out evaluation
- Optimisation and evaluation shocks use different seeds: S_opt = 4,000 (seed + 41) and S_eval = 20,000 (seed + 42).
- Training and held-out networks are disjoint.
- e18 selects candidates on 2,000 scenarios and re-evaluates them on the independent 20,000.
- e19's new samples use seed offsets 9101–9103, disjoint from every other offset in the code (1–500, 9000–9002).

### 3.3 Statistical uncertainty
- Every reported tail measure carries a Monte Carlo SE and a tail-observation count.
- Strategy comparisons use paired bootstrap CIs under common random numbers.
- PDs have binomial CIs.
- The n = 6 Spearman rank correlations are labelled LOW POWER (5% critical value ≈ 0.886).

### 3.4 Monte Carlo convergence
- e04 Student-t ES99 is 1,218 ± 17.9 at S = 20,000.
- An independent seed at S = 100,000 gives 1,206 ± 7.7.
- The two agree within their SEs, and the convergence path to 100,000 is reported.

### 3.5 Network reconstruction uncertainty
- Across 30 reconstructed networks, ρ ranges over 0.135–0.141 and severe-recession ES99 over 1,690–1,692 bn.
- In the e18 factorial, the network share of ES99 variance is < 0.01%.

### 3.6 Parameter sensitivity
- Morris screening (e11) and the e18 factorial both show that parameter draws dominate: 99.8% of ES99 variance.
- The factorial has only 8 parameter draws, so the share is a qualitative finding, not a precise estimate (U5).

### 3.7 Historical validation and its limits
- There are four windows and zero observed defaults, so tail probabilities cannot be validated.
- The GFC window is in-sample. The COVID, 2022–23 and 2023 windows are pseudo-out-of-sample:
  - the macro mapping is estimated on data to 2019;
  - the shock calibration ends at the window start;
  - the balance sheets are point-in-time.
- The model over-predicts the GFC and COVID windows and gets the sign wrong in 2022–23 (no rate risk).
- These are reported as negative findings, and nothing was re-tuned to history.
- Book-equity loss and market-equity returns are different quantities. This is now stated where the comparison is first made, together with the model-consistent benchmark (26.1% for the GFC, which the model also exceeds) (N3).

### 3.8 Data leakage
- None found in the pseudo-out-of-sample design.
- One minor, documented point: OSFI publication lag (one to two months) is not modelled, so balance sheets dated at the window start would not yet have been published then (U3).
- The exercises are explicitly conditional on *realised* macro changes. They are conditional validations, not real-time forecasts, and are labelled as such.

### 3.9 Causal claims
- None unsupported.
- "Drive" and "carry the amplification" refer to model-internal channel ablations, and the conditioning on calibrated price impact is stated.
- The VAR's recursive ordering is labelled as an identification assumption.

### 3.10 Negative findings
All are retained and stated prominently:
- the historical errors;
- ELA has no effect (a modelling artefact);
- the 25% exposure limit does not bind;
- the tail corner is not robust;
- the CoVaR artefact;
- the robust-yet-fragile pattern remains untested.

## 4. Software

| Check | Result |
|---|---|
| Full test suite | **186 passed**, 0 failed, 0 skipped (27 s). Per file: independent verification 68, dashboard 19, reconstruction/networks 18, clearing 16, spectral/DebtRank 16, stochastic/metrics/optimisation 16, fire sales 11, balance sheets 9, performance equivalence 7, empirical integration 3, regression 3. |
| Integration tests | The empirical-data integration and pinned-regression tests ran (data present). |
| Dashboard | Smoke test: 15/15 OK (14 pages plus the simulator run), 0 warnings or exceptions. Page tests compare displayed numbers with `results/`. |
| Lint (`ruff check .`) | All checks passed. |
| Formatting (`ruff format --check .`) | **59 files would be reformatted** (U1). Formatting is not enforced by the Makefile or CI. |
| Dependencies | `pip check`: no broken requirements. Declarations were incomplete; see N5. |
| Numerical consistency across modules | e04 ↔ `headline_numbers.json` ↔ `numbers.tex` ↔ dashboard: verified by the checks above and the dashboard tests. Hard-coded TeX numbers verified individually (Section 5). |
| Security | No `eval`/`exec`, no pickle loading (`allow_pickle=False`), no `shell=True`, no unsafe YAML. No credentials (only `.env.example`). No home-directory paths or personal data in tracked files. |
| Error handling | Broad `except` clauses exist only where a networkx metric may fail to converge (→ NaN) and in two dashboard fallbacks (→ plain text, or a missing page count). Input validation raises on infeasible marginals, negative balances, wrong shapes and invalid α/β. |

## 5. Research deliverables

**Number provenance.**
- The paper and report take every result number from `numbers.tex` (774 macros), generated from `results/`. The slides and dashboard read `headline_numbers.json`, which is generated from the same results.
- The quantitative statements hard-coded in the paper and report (not macros) were each checked against the results:

| Statement | Evidence |
|---|---|
| "about 4% of tail loss" | 61.6 / 1,648.8 = 3.7% |
| "about one third more expected loss" | 828.3 / 616.9 = 1.34 |
| "a reduction of about one percent" | 16.7 / 1,648.8 = 1.0% |
| "every bank defaults in at least 99%" of tail scenarios | Minimum 0.990 |
| "TD has the highest equity ratio" | 5.83% |
| "a 20% cap behaves like the blend" | Mean 589.7 vs 585.2 |
| "25% limit does not bind; 5% negligible" | 0 rerouted; ΔES 0.2 bn |
| "Merton cross-check ≈ 1%" | 0.97–1.16% by bank |
| Appendix six-bank example | e03 |
| PROGRESS historical numbers | e18 diagnosis CSV |
| "ELA changes ES99 by at most CAD 2 bn in every case" | Imprecise: +2.8 bn like-for-like with deleveraging off. Corrected (N2). |

**Consistency.**
- Paper, consulting report, slides, README results block and dashboard all draw on the same files.
- The README results block is regenerated by `build_numbers.py`.
- Every result number on the dashboard is either read from `results/` or is a configuration constant (θ, the budget).

**References.**
- All 23 cited keys are defined, with no undefined citations or references in the TeX logs.
- Four entries were in the bib but never cited (N4).
- 8 entries are web-verified and 19 are tagged `[standard]`: canonical, but details not re-checked online (U7).

**Assumptions and limitations** are stated in the paper (§Limitations and the audit), the report, `METHODOLOGY.md` §13–14, the README and the dashboard Methodology page.

**Reconstructed vs observed.**
- No document presents bilateral exposures as observed.
- Interbank *totals* are labelled observed and scaled by a calibrated θ; the bilateral split is labelled RECONSTRUCTED.
- Search terms used: "observed/actual/real/reported bilateral/interbank exposure".

## 6. Issues

### Critical (found and fixed)
| ID | Issue | Fix | Re-validated |
|---|---|---|---|
| C1 | The consulting report said the blend beats equal allocation in 2/3 samples "with statistical confidence". The paper and dashboard gave the same count as "by 95% interval" without qualification. Those intervals come from 2,000-scenario samples, where ES99 and ES99.5 rest on only 20 and 10 tail scenarios, below the project's own 50-observation reliability threshold. This overstated the statistical support. | Reworded in the report, paper, dashboard overview, guided tour, capital page, README and final development report. Tail intervals are now described as indicative, with the tail counts generated as macros (`\NSupS`, `\NSupTailNinetynine`, …). | PDFs rebuilt, no unresolved refs; dashboard tests and smoke test pass |

### Noncritical (fixed)
| ID | Issue | Fix |
|---|---|---|
| N1 | The e18 grid and the e12 in-sample objective select on 2,000 and 4,000 scenarios (20 and 40 tail scenarios at 99%). This was not disclosed. | Disclosed in the paper (grid design; optimisation section), the dashboard Pareto caption and the README. The text notes that candidates are re-evaluated on 20,000 independent scenarios, and that the corner's instability may partly reflect the small tail. |
| N2 | The ELA effect was stated as "at most CAD 2 bn in every case"; it is 2.8 bn with deleveraging off. | "less than CAD 3 bn in every case, with or without the deleveraging rule" |
| N3 | The main historical paragraph compared model book-equity loss with realised market-equity log returns without saying they differ. | Sentence added, with the model-consistent benchmark (26.1%). |
| N4 | `merton1974`, `morris1991`, `driscoll1998` and `higham2002` were in the bib but not cited, although the methods are used. | Cited where each method is used; they now appear in the bibliography. |
| N5 | Dependencies: `streamlit>=1.30` was too low (the app uses APIs from ≥ 1.46); `python-pptx` was undeclared; `pypdf` was undeclared; the lock file lacked 4 installed packages. | `dashboard = streamlit>=1.46, pypdf>=4`; new `report` extra; Makefile, Dockerfile and README install `[dev,dashboard,report]`; `requirements-lock.txt` regenerated. |
| N6 | The CI lint step skipped `dashboard/`. | Added. CI has never run, because nothing has been pushed. |
| N7 | The robust mixture and worst-case formulations give identical allocations, which was not mentioned. | Disclosed in the paper. |

### Noncritical (open, documented)
| ID | Issue | Why left open |
|---|---|---|
| U1 | 59 files are not `ruff format`-clean. | Style only. Reformatting validated code would create a large diff for no functional gain. Run `ruff format .` before a public release. |
| U2 | Cross-session reproducibility is to about 1e−12, not bit-for-bit. Within one environment, serial and parallel runs are identical (tested). | Last-bit differences, plausibly from BLAS threading; no reported statistic changes. The README wording is corrected. |
| U3 | OSFI publication lag is not modelled in the historical windows. | Minor; the exercises are conditional on realised macro anyway. |
| U4 | e18/e19 selection samples are small (2,000 scenarios). | Rerunning at 20,000 is about 10× the cost (e18 allocation audit 403 s, of which the grid takes 177 s; e19 new samples 332 s), so roughly 2 h. Deferred: run before journal submission. |
| U5 | The uncertainty factorial uses 8 parameter draws × 8 networks × 2 MC repetitions. | The dominance of parameter risk is clear qualitatively; the precise share is not. |
| U6 | The deck has 13 slides against a 10–12 target. | The audit needs two slides; recorded in the checklist. |
| U7 | 19 of 27 references are `[standard]`, not web-verified. | Verify DOIs before submission (noted in the bib header). |
| U8 | No independent empirical validation: zero defaults, four windows. | A data limitation; stated throughout. |
| U9 | The blend is untested under alternative parameter calibrations. | This is the most important open robustness check; it belongs to Version 2. |

### Deferred to Version 2
These are specified in `EXTENSION_ROADMAP.md` and none has been started:
- liquidity-driven insolvency;
- banking-book interest-rate risk;
- dynamic collateral haircuts;
- a minimum-capital-cost solver on the mean–tail–cost surface, including recalibration tests of the blend (U9);
- estimated price impact and default costs;
- NPLs and IFRS 9 provisioning;
- notebooks;
- an international extension;
- the robust-yet-fragile test;
- Numba.

## 7. Requirements coverage
`documentation/REQUIREMENTS_CHECKLIST.md` assesses each requirement of the master specification:

| Status | Count |
|---|---|
| Complete | 68 |
| Partial | 7 |
| Not done | 3 |

**Partial:**
- SEDAR+/BIS/IMF/EBA sources;
- NPLs;
- liquidity-driven insolvency;
- the funding layer;
- the capital-cost solver;
- blend robustness;
- notebooks.

**Not done:**
- international extensions;
- collateral dynamics;
- Numba.

Every partial or missing item is either blocked by data or deferred to Version 2, with a reason.

## 8. Publication readiness

**Ready now:**
- the research repository as a portfolio piece;
- the paper as an independent working paper;
- the consulting report as a hypothetical engagement;
- the dashboard as a demonstration.

Each is labelled as independent research, with no implied affiliation, and with reconstructed and hypothetical inputs marked.

**Before journal submission:**
1. Verify the DOIs of the `[standard]` references (U7).
2. Rerun the e18 grid and e19 at S = 20,000 so the tail comparisons meet the 50-observation threshold (U4).
3. Test the blend under alternative parameter calibrations (U9).
4. Obtain an external review. This audit is internal.
5. Run `ruff format` (U1).

**Not done, by instruction:**
- Nothing has been committed, pushed or published.
- No Version 2 work has started.

## 9. Files changed by this audit
| File | Change |
|---|---|
| `scripts/final_audit_checks.py` | New: the 56 independent checks |
| `VERSION_1_FINAL_AUDIT.md` | New: this document |
| `scripts/build_numbers.py` | Tail-count and evaluation-size macros |
| `reports/paper/main.tex` | Citations (N4), robust-optimisation disclosure (N1, N7), historical benchmark (N3) |
| `reports/paper/audit_section.tex` | Grid small-tail disclosure (N1), e19 interval wording (C1), ELA wording (N2) |
| `reports/consulting/report.tex` | e19 interval wording (C1) |
| `dashboard/views/overview.py`, `guided_tour.py`, `capital_allocation.py` | C1 and N1 caveats |
| `pyproject.toml`, `requirements-lock.txt`, `Makefile`, `Dockerfile`, `.github/workflows/ci.yml` | N5, N6 |
| `README.md`, `documentation/FINAL_DEVELOPMENT_REPORT.md`, `documentation/REQUIREMENTS_CHECKLIST.md`, `PROGRESS.md` | Caveats, page count, reproducibility wording |
| Rebuilt | `numbers.tex` (774 macros), `main.pdf` (38 pp), `report.pdf` (9 pp), slides (13), screenshots 01, 02, 10, 11 |
