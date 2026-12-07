# Requirements compliance matrix

This matrix checks the project against the original master prompt, section by section.
Status:
* **Complete**: implemented, executed and evidenced.
* **Partial**: implemented in part, or implemented but with a material limitation.
* **Not done**: not implemented.
* **Blocked**: not possible with public data or the available tools.

Evidence points to code, results files or documents in this repository. Numbers quoted elsewhere come from `results/` via `scripts/build_numbers.py`.

Last updated: 2026-12-07, after e19, the dashboard overhaul and the final audit (`VERSION_1_FINAL_AUDIT.md`). Test suite: 186 passed, 0 failed (167 engine + 19 dashboard); `ruff check` clean.

## Scope, data and accounting (§4–§6)
| Requirement | Status | Evidence / note |
|---|---|---|
| Big Six + outside node | Complete | `balance_sheets/canadian.py`. The outside node carries all non-Big-Six obligations |
| Arbitrary n; synthetic 20/50/100/250 | Complete | `balance_sheets/synthetic.py::random_system`. n = 50 in e06/e09, n up to 250 in the e16 benchmark |
| Optional US/European/non-bank extensions | Not done | Out of scope; listed under future research |
| Automated, cached, provenance-tracked downloads | Complete | `data/provenance.py`: URL, UTC time and SHA-256 per file in `data/metadata/provenance/` (paths stored project-relative) |
| Sources: OSFI, BoC Valet, StatCan, FRED, market prices | Complete | `data/osfi.py`, `data/market.py`. `documentation/DATA_DICTIONARY.md` lists 30 series, all retrieved |
| SEDAR+, annual reports, BIS, IMF FSI, EBA | Partial | Not integrated. OSFI regulatory returns supply the balance sheets; BIS credit series are pulled via FRED |
| Interbank assets/liabilities, CET1, RWA, leverage, holdings by class | Complete | OSFI M4 / BCAR / LR. Codes are in `data/osfi.py::M4_CODES` |
| NPLs and provisions | Partial | Not used by the model |
| Frequency alignment, units (CAD bn), identifiers, duplicates, reconciliation | Complete | `data/osfi.py::validate`. Accounting checks pass for every bank-month |
| raw / interim / processed / synthetic / metadata dirs; large data not in Git | Complete | `data/`, `.gitignore` |
| L[i,j] = i owes j, used throughout | Complete | METHODOLOGY §1; `tests/test_balance_sheets.py` |
| Assets = Liabilities + Equity enforced | Complete | `FinancialSystem.validate`; tests |
| Network metrics (degree, density, reciprocity, clustering, betweenness, eigenvector, PageRank, Katz, assortativity, communities, SCC, core–periphery, HHI, robustness) | Complete | `networks/metrics.py`; e02 results |
| Centrality compared with simulated losses | Complete | e06 rank correlations (Spearman/Kendall) |

## Reconstruction and spectral analysis (§7–§8)
| Requirement | Status | Evidence / note |
|---|---|---|
| Max entropy (IPF) with a feasibility test | Complete | `reconstruction/maxent.py`; infeasible-marginal tests |
| Sparse / minimum-density, random feasible, core–periphery, concentrated, degree-constrained (fitness) ensembles | Complete | `reconstruction/ensemble.py`; e05 |
| Effect of reconstruction uncertainty on losses and recommendations | Complete | e05 (ensemble ranges) and e12 (held-out networks). e18 separates it from parameter uncertainty |
| M = L^T / E, ρ(M), linear propagation, transient growth, singular values | Complete | `spectral/stability.py`; e02 |
| Eigen-sensitivity with FD verification | Complete | `tests/test_spectral_debtrank.py` |

## Clearing, DebtRank, multilayer, fire sales (§9–§12)
| Requirement | Status | Evidence / note |
|---|---|---|
| EN/RV clearing: greatest vector, Picard, LP verification, residuals, recovery | Complete | `clearing/eisenberg_noe.py`; `tests/test_clearing.py`. `tests/test_independent_verification.py` checks against a separate LP and a hand-written Picard iteration |
| Analytic 2- and 3-bank cases, zero shock, zero liabilities | Complete | `tests/test_clearing.py` |
| Insolvency vs liquidity distress vs capital breach | Partial | All three are reported separately. **Liquidity failure does not trigger default**; e18 gives a first-order estimate of the effect (METHODOLOGY §14.3) |
| DebtRank (original and differential) compared with other rankings | Complete | `contagion/debtrank.py`; e06 |
| Common-asset layer H, marketable vs illiquid, overlap metrics | Complete | `balance_sheets/system.py`; f03 |
| Funding layer | Partial | Wholesale vs stable funding with runs. No bilateral funding network (no data) |
| exp / linear / sqrt impact; four liquidation strategies | Complete | `fire_sales/price_impact.py`, `fire_sales/engine.py` |
| Joint clearing–fire-sale iteration; no double execution; execution-price convention | Complete | METHODOLOGY §7.3. The loss identity is verified to about 1e-12 (property test) |
| Collateral constraints | Not done | Repo runs off at par; no haircut dynamics |

## Stochastics, econometrics, Monte Carlo, metrics (§13–§16)
| Requirement | Status | Evidence / note |
|---|---|---|
| Correlated GBM, Cholesky, PSD repair | Complete | `stochastic/processes.py` |
| Student-t, jumps, regimes; Gaussian vs heavy-tailed at matched variance | Complete | e04, f16 |
| Equity vol ≠ asset vol (deleveraging, Merton cross-check) | Complete | `stochastic/calibration.py` |
| ADF, KPSS, Ljung–Box, Breusch–Pagan, VIF; FE panel with Driscoll–Kraay; VAR; chronological split | Complete | `econometrics/models.py`; e17 |
| Nine scenarios; estimated vs hypothetical labelled | Complete | `econometrics/scenarios.py`; e07 (includes a VAR-estimated scenario) |
| MC at 1k / 10k / 100k; seeded independent streams; convergence; SEs | Complete | e04, f09b. 100k is in `full` mode |
| Batching, vectorisation, multiprocessing | Complete | Reduced-system clearing and a process pool. `tests/test_performance_equivalence.py` shows identical results |
| Separate shock / parameter / network uncertainty | Complete | e18 factorial decomposition (METHODOLOGY §14.5) |
| PD, joint PD, conditional PD, VaR/ES 95/99/99.5, amplification, cascades, breach probability, crisis definitions and sensitivity | Complete | `risk_metrics/measures.py`; e04 |
| MES, CoVaR (formal definitions) | Complete | CoVaR is audited in e18: four estimators, with the self-inclusion artefact explained. e19 certifies the quantile-regression estimator: solved as an LP, all 24 fits optimal, tested against brute force. CoVaR remains DIAGNOSTIC, not used for rankings |
| Separate loss components; consolidated objective; recapitalised baseline | Complete | `EngineResult`; `tests/test_independent_verification.py` |

## Topology, SIFIs, optimisation, policy (§17–§21)
| Requirement | Status | Evidence / note |
|---|---|---|
| Eight topologies, matched marginals | Complete | `networks/topologies.py`; e09 (two interbank shares) |
| Density sweep and phase diagrams | Complete | `density_controlled_network`; f12, f15, f15b |
| Institution-specific shocks (proportional and absolute), rankings, rank correlations, ranking uncertainty | Complete | e06 |
| CVaR (RU) objective, c ≥ 0, Σc ≤ B, capital = cash + equity | Complete | `optimization/capital.py`; budget tests |
| Alternative objectives: mean, crisis probability, defaults, worst case | Complete | `Problem.objective` |
| Minimise capital cost subject to a risk limit | Partial | Read off the frontier (minimum budget reaching a target ES); no dedicated solver |
| 10 strategies with CRN and separate optimisation/evaluation samples | Complete | e12 |
| Methods: greedy, SLP (CVXPY convex subproblem), COBYLA, DE, plus exhaustive grid | Complete | e12; e18 adds the grid as a global search **on the grid** |
| Robust: single vs mixture vs worst case; held-out networks | Complete | e12 |
| Efficient frontier, marginal benefit, opportunity-cost discussion | Complete | e13, f18, f19; paper §Policy |
| Mean–tail Pareto front, diversification caps | Complete | e18, f26, f27 |
| Robustness of the recommended (blended) allocation | Partial | e19: stable across 3 new shock samples × 4 confidence levels (budget moved ≤ 10%, regret ≤ 0.4%); beats equal on mean and ES in 3/3 samples by point estimate, 2/3 with 95% CIs. Not tested under alternative parameter calibrations (Version 2). Each e19 sample has 2,000 scenarios (20 tail scenarios at 99%), so tail intervals are indicative |
| Policy comparison under identical shocks | Complete | e14. Lending and profitability effects are not modelled (documented) |
| ELA vs recapitalisation distinguished | Complete | `with_liquidity_assistance` vs `with_capital_injection`; e18 liquidity audit |

## Validation (§22–§23)
| Requirement | Status | Evidence / note |
|---|---|---|
| GFC (in-sample), COVID, 2022–23, 2023 (pseudo-OOS) | Complete | e08. **The model over-predicts GFC/COVID and misses the sign in 2022–23**; diagnosed in e18 |
| Bootstrap and MC CIs, sensitivity (Morris/Sobol), ablation, convergence | Complete | e10, e11, e04 |
| Model variants list (direct only, fire sale only, combined, Gaussian/t, fixed vs ensemble, with/without optimisation) | Complete | e10 |

## Software, CLI, tests (§24–§26)
| Requirement | Status | Evidence / note |
|---|---|---|
| Package layout as specified | Complete | `src/systemic_risk/*` |
| `notebooks/`, `experiments/` | Partial | Directories exist. Experiments are configured in `configs/*.yaml` and run by `scripts/run_experiments.py`; no notebook is provided |
| Numba | Not done | Profiling showed linear solves and einsum dominate. Numba was not needed after reduced-system clearing and multiprocessing |
| CLI: data, synthetic, reconstruct, metrics, clearing, stress, MC, optimise, validate, audit, figures, report, dashboard | Complete | `src/systemic_risk/cli.py` |
| Fast / standard / full modes | Complete | `configs/` |
| Test list in §26 | Complete | `tests/`: 186 tests pass (2026-12-07), including the independent-verification, performance-equivalence and dashboard number checks |

## Dashboard, figures, paper, deliverables (§27–§34)
| Requirement | Status | Evidence / note |
|---|---|---|
| Streamlit pages reading computed results; explicit run button for simulation | Complete | `dashboard/`: 14 pages in 5 groups (`st.navigation`). The simulator runs the engine only on form submit (one preset runs on first visit). `tests/test_dashboard.py` renders every page and checks displayed numbers against `results/`; `scripts/smoke_dashboard.py` |
| Data-status and estimator labels | Complete | Every page labels OBSERVED / RECONSTRUCTED / CALIBRATED / HYPOTHETICAL / SIMULATED / SYNTHETIC; estimators labelled CERTIFIED / DIAGNOSTIC / LOCAL / LOW POWER (`dashboard/ui.py`) |
| Guided demonstration from precomputed results | Complete | `dashboard/views/guided_tour.py` (7 steps) |
| Cascade animation | Complete | `dashboard/charts.py::cascade_animation`, from the engine's recorded per-round path |
| Page-to-spec mapping | Complete (re-organised) | Exec overview = `views/overview.py`; network explorer + spectral = `network_spectral.py`; balance sheets = `data_balance_sheets.py`; simulator = `contagion_simulator.py`; MC = `monte_carlo.py`; macro stress + history = `stress_testing.py`; capital = `capital_allocation.py`; policy = `policy_sensitivity.py`; validation = `validation_audit.py`; methodology = `methodology.py`; downloads = `reports.py` |
| 22 named figures, PNG + PDF | Complete | `figures/f01`–`f22` plus supplementary b-figures and f23–f28 |
| Literature verified or marked | Complete | `documentation/LITERATURE.md`; `[web-verified]` / `[standard]` tags in `references.bib` |
| LaTeX paper 25–40 pp | Complete | `reports/paper/main.pdf`: 38 pages (rebuilt 2026-12-07 with e19 and the final-audit corrections) |
| Consulting report 8–15 pp, 10–12 slides | Complete / deviation | Report 9 pages. Slides: 13 (one over the 10–12 target, because the audit needs two slides) |
| README, LICENSE, CITATION.cff, CI, Docker | Complete | Root files; `.github/workflows/ci.yml` (not run on GitHub: nothing has been pushed) |
| README screenshots | Complete | Figures and 14 live dashboard screenshots (`documentation/screenshots/01_…14_`, via `scripts/dashboard_screenshots.py`) |
| Learning guide, interview prep, CV materials | Complete | `documentation/` |

## Principles (§38, Appendix A)
| Requirement | Status | Evidence / note |
|---|---|---|
| No fabricated data, results or citations; negative results kept | Complete | PROGRESS.md and METHODOLOGY §14 record failed hypotheses |
| No implied affiliation; hypothetical-engagement labels | Complete | Disclaimers in README, dashboard, paper, report and slides |
| No credentials or personal data in the repo | Complete | `.env.example` only. Provenance paths are made project-relative |
| No push without authorisation | Complete | Repository not pushed |
