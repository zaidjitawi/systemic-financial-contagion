# Progress log

Status of the research engine, newest first. Each entry says what was done, what was found and what remains open. Failures and fixes are recorded rather than hidden.

## 2026-12-07 (release): GitHub publication preparation, v1.0.0 (nothing pushed)
* Added a one-page executive summary (`reports/executive_summary/`, built by `make report`; every number is a generated macro), a Mermaid architecture diagram, exact fresh-clone reproduction steps with measured runtimes and a data-vintage note in the README.
* Version 1.0.0 in `pyproject.toml`, `__init__.py` and `CITATION.cff` (author left as a placeholder for the owner to fill in).
* CI rewritten: separate lint job; tests on Python 3.11, 3.12 and 3.13 with all extras; a job that installs only `dashboard/requirements.txt` and runs the smoke and deployment tests. Python 3.11 and 3.12 were not tested locally (not installed).
* Publication audit of every file to be committed (346 files, 18 MB): no credentials, personal data, local paths, raw or processed third-party data, logs, virtual environments or caches. Largest file 1.6 MB (slides). Document metadata is neutral.
* Publication test on an export of exactly the staged files: fresh install 24 s, `pip check` clean, ruff clean, 189 passed and 3 skipped (need raw data), dashboard smoke 15/15, and regenerating the numbers from the committed results reproduces the paper, report and README tables byte for byte.
* Local Git repository initialised; baseline commit tagged `v1.0.0`. Publication steps: `DEPLOYMENT.md` §11.

## 2026-12-07 (latest): Deployment preparation (nothing deployed)
* Assessed Streamlit Community Cloud against its documented limits (stated "as of February 2024": 0.078–2 CPU cores, 690 MB–2.7 GB memory). The dashboard fits: in a clean checkout with only `dashboard/requirements.txt` installed and the cloud's forced server options, the server was healthy after 1.2 s, the first page rendered in 0.8 s, and memory peaked at about 200 MB after visiting every page.
* Added `dashboard/requirements.txt` (11 pinned packages, matching `requirements-lock.txt`; Linux wheels checked for Python 3.12 and 3.13).
* Added a small live Monte Carlo tab (1,000–10,000 scenarios, cached, button-triggered) labelled ILLUSTRATIVE. At the research seed and size it reproduces the e04 results (test in `tests/test_deployment.py`). The contagion simulator is also labelled ILLUSTRATIVE. No research experiment runs automatically.
* Page-level error handling in `dashboard/app.py`: a failing page shows an error and the rest of the app keeps working. Tested by hiding `results/e18_audit`: smoke test still 15/15.
* Mobile layout: sidebar collapsed by default, stacked columns below 640 px. Mobile screenshots in `documentation/screenshots/mobile/`. Known issue: long Plotly titles are clipped on phones.
* Added `Dockerfile.dashboard` and its `.dockerignore` for other hosts. **Not tested** (Docker is not installed on this machine).
* `DEPLOYMENT.md`: exact steps, entry point, dependencies, limits, measured usage, licensing review of committed artifacts (not legal advice), troubleshooting, alternatives.
* Tests: 192 passed in the project environment; 25/25 dashboard and deployment tests and smoke 15/15 in the clean environment; ruff clean.

## 2026-12-07 (later): Version 1 final audit
See `VERSION_1_FINAL_AUDIT.md`. Results:
- 56/56 independent re-derivations pass (`scripts/final_audit_checks.py`);
- 186/186 tests pass;
- lint is clean.

One critical wording issue was fixed. The e19 "statistical confidence" claim rested on tail intervals with 10–20 tail scenarios; these are now described as indicative. Seven noncritical issues were fixed:
- small-tail disclosure;
- ELA wording;
- the book vs market equity comparison;
- four uncited references;
- dependency declarations;
- CI lint scope;
- the robust mixture and worst case giving the same allocation.

Nine are open and documented. No experiment was rerun.

## 2026-12-07: Version 1 completion and dashboard overhaul

### Experiments completed since the audit entry
| Item | Result | Where |
|---|---|---|
| e09 topology (rerun) | Complete in standard mode, with the extended shock grid | `results/e09_topology/` |
| e16 scaling | n = 20 to 250 institutions; every scenario converged; accounting identity holds to 5e−12 | `results/e16_benchmark/scaling_n.csv` |
| e19 blend robustness | Blended allocation (w = 0.5) across 3 new shock samples × 4 confidence levels: always funds 5 banks, never NBC, ≤ 30% to one bank; moves ≤ 10% of the budget from the reference blend; regret ≤ 0.4% vs each sample's best blend. Beats equal allocation on mean and ES by point estimate in 3/3 samples, with 95% CIs in 2/3 (sample 1 ES95 CI reaches +0.7 bn). The all-to-BNS tail corner beats equal in 0/3 and has regret 8–10% | `results/e19_audit_supplement/` |
| Quantile-regression CoVaR | Now solved exactly as a linear programme; all 24 fits certified optimal; matches e18 within ~1e−5; bank ΔCoVaR (158–179 bn baseline) unchanged. New test against brute force | `results/e19_audit_supplement/summary.json` |
| Arrow conversion warning | A historical-validation table column (`GFC_2008_09`) mixed strings and floats. It was fixed in the old audit page; the rebuilt pages display that data with typed columns | Smoke test and page tests (see checklist) |

Not yet tested: the blend under alternative parameter calibrations. Parameter uncertainty dominates ES variance (e18), so this is the most important open robustness check (Version 2).

### Documents
* e19 added to the paper (audit section: blend robustness paragraph, estimator certification), the consulting report (§ recommendations: the "not yet tested" sentence replaced with results and a calibration caveat), the slides (audit slides) and the README.
* `numbers.tex` / `headline_numbers.json` regenerated (767 macros); paper 38 pages, consulting report 9 pages, slides 13; no undefined references.
* `EXTENSION_ROADMAP.md` §4 corrected: the fragility finding applies to the pure-tail corner, not to the blended optimum.

### Dashboard overhaul
* Rebuilt as a multipage app with `st.navigation` (14 pages in 5 groups), a shared design layer (`dashboard/ui.py`, `charts.py`, `store.py`) and a theme in `.streamlit/config.toml` using the validated figure palette.
* New: executive overview, guided demonstration (precomputed results only), bank inspector, directed network and heatmaps, eigenvalue spectrum, animated cascade from the engine's recorded path, VaR/ES with standard errors, PD confidence intervals, capital frontiers, tail-corner vs blend comparison, e19 robustness tab, validation scorecard, metric glossary, report downloads with a freshness check.
* Data-status labels (OBSERVED / RECONSTRUCTED / CALIBRATED / HYPOTHETICAL / SIMULATED / SYNTHETIC) and estimator labels (CERTIFIED / DIAGNOSTIC / LOCAL / LOW POWER) throughout. CoVaR is labelled DIAGNOSTIC; the n = 6 rank correlations are labelled LOW POWER.
* Raw JSON moved to collapsed "Raw output" sections.
* Startup: cached loaders, plus a 3 KB committed snapshot of the Canadian system so the app runs without raw OSFI files.
* `tests/test_dashboard.py` (19 tests) renders every page and checks displayed numbers against `results/`; `scripts/smoke_dashboard.py` also runs a simulator preset.
* Corrections made while checking page text against the methodology:
  * the conditional-default matrix orientation;
  * the tail-reliability threshold (50 observations);
  * the CoVaR artefact explanation;
  * the CVaR test description (RU minimum, not an LP);
  * the RMSE benchmark (training-sample bank means);
  * the non-costed policy instruments.

## 2026-12-06 (later): Methodological audit, performance, verification

### Engineering completed
| Area | Change | Verification |
|---|---|---|
| Clearing performance | Default-set algorithm solves only the reduced \|D\|×\|D\| systems, grouped by \|D\|; only changed scenarios are re-solved. Dense solver kept as `clear_dense_reference` | Max diff vs dense ≈ 1e−13; engine outputs ≤ 1e−12 (`tests/test_performance_equivalence.py`) |
| Parallelism | `evaluate(..., n_jobs)` uses a spawn process pool (`SYSRISK_JOBS`) with single-threaded BLAS per worker; the grid search is parallel | Serial = chunked = multiprocess, bit-for-bit (test) |
| Bank-specific α | `clear()` accepts α as an array; new `EngineConfig.cash_exempt_in_default` (default off, so baseline results are unchanged) | Hand-written Picard with vector α (test); loss identity holds |
| Audit experiment | `e18_audit` (`validation/audit.py`, `reporting/audit_experiments.py`): exhaustive grid, Pareto front, caps, blends, OOS candidates, mechanism, CoVaR, liquidity/ELA, historical oracle, uncertainty factorial | Fast mode debugged; standard run recorded below |
| Independent verification | `tests/test_independent_verification.py`: LP, Picard, capital neutrality, cash haircut, CVaR three ways, grid optimality, Pareto, CoVaR mechanism | All pass |
| e09 | Shock grid extended to 0.5% and 1% (the 2% shock already defaulted ~22% of synthetic banks, so the "robust" regime was untested); leverage diagram shock fixed at 6% | Rerun after the main run |
| e16 | Scaling benchmark over n = 20, 50, 100, 250 institutions | Rerun after the main run |
| CLI / Make | `audit`, `figures`, `report` commands; `make audit`, `make report` | `--help` checked |
| Dashboard | Page 10 (validation & audit) and page 11 (methodology & data) | `scripts/smoke_dashboard.py` |
| Privacy | Provenance records stored absolute local paths (including the home-directory name). They now store project-relative paths; 33 existing records were rewritten | `grep` for the home path returns nothing outside `.venv`/raw data |

### Bugs and design errors found during the audit
* **CoVaR "weak correlation" variant was a no-op.** Bank-specific shocks are independent of the class factors by construction, so scaling that block changed nothing. It was replaced with a common-factor-halved variant.
* **Uncertainty factorial used only dense networks.** The ensemble is ordered by method, and the first 8 members were maximum entropy plus 7 dense random draws. Selection is now stratified by method.
* **Lint:** a closure in `audit_historical` captured a loop variable; it is now bound explicitly.
* **The documentation claimed CV_MATERIALS / REQUIREMENTS_CHECKLIST / README existed before they did.** They have now been written; the earlier line is corrected.

### Audit findings (standard run, `results/e18_audit/`)
Numbers below are copied from the results for orientation. The paper quotes them through generated macros.

**Capital allocation (S = 2,000 CRN scenarios, severe recession, Student-t, CAD 50 bn).**
* The exhaustive grid (3,003 allocations + no intervention) puts the whole budget in one bank at every confidence level: BNS at 95%, 97.5% and 99%, TD at 99.5%.
* Independent shock samples (coarse grid) give CIBC / BNS / BNS. All 4 held-out networks give BNS. With injected cash not haircut in default, TD wins.
* At 99% the runner-up is CIBC, 12.8 bn worse; the paired 95% CI is −10.1 to 38.0, so not separated.
* **Why BNS.** The full budget is 3.1% of BNS assets. It cuts the BNS stressed PD from 27.9% to 0.6%, and BNS survives 57% of tail scenarios, while every other bank still defaults in ≥ 99% of them. BNS combines the second-highest equity ratio (5.66%), a low stressed PD and large size (1,601 bn). TD has a higher equity ratio, but its stressed PD is 67.7%.
* Optimisers on the same sample: COBYLA reaches the grid optimum. Greedy (CIBC-heavy, 1,641), SLP (1,650) and DE (1,647, iteration limit) do not.
* **Out of sample (fresh shocks; max-entropy and held-out networks), vs equal allocation:**
  * corner ES −61.6 bn (CI −70.7 to −54.8), about 4%, but mean 828 vs 617;
  * mean-optimal grid allocation ES −4.7 **and** mean 584, so equal allocation is dominated;
  * 40% cap ES −7.1 with mean 816, a poor compromise;
  * 20% cap ES −3.3, mean 590.
  * The rankings are identical on every held-out network.
* **Tail mechanism (CRN):**
  * default costs 664 → 585 (corner) vs 617 (equal);
  * fire-sale losses 424 → 415 (corner) vs 456 (equal: surviving banks deleverage into falling prices).

**CoVaR.**
* Girardi–Ergün CoVaR is 1,078 bn for all six banks. Distinct distress sets, Jaccard about 0.48.
* Excluding own loss gives 932–1,043; QR ΔCoVaR gives 158–179.
* Halving common-factor correlations drops it to about 241 (still equal). Idiosyncratic vol ×3 gives about 1,162 (still equal).
* Simulated bank losses correlate 0.85–0.93.

**Liquidity / ELA.**
* ELA moves ES99 by ≤ 1.6 bn in all three cases.
* Deleveraging off moves severe-recession ES from 1,680 to 1,710 and EL from 896 to 563.
* Recapitalisation in the liquidity crisis lowers EL (1,337 → 1,087) but raises ES slightly (2,111 → 2,116).
* Liquidity-failed but solvent banks occur in 61% of severe-recession and 83% of pure-run scenarios. The first-order default treatment raises pure-run ES from 1,204 to 1,295 and EL from 435 to 911.

**Historical.**
* GFC:
  * regression predicts −1.8% asset return, class shifts imply −2.2%, realised −1.2%;
  * model 65% equity loss, oracle 40%, oracle without fire sales 24%;
  * realised log return −24%.
* COVID:
  * regression −1.0% (milder than realised −1.4%), but class shifts −2.1%;
  * model 35% vs oracle 25% vs realised −24%. The error is in the class-shift stage.
* 2022–23: model gain of 8% vs oracle loss of 11% vs realised −8%. This is a rate-channel failure.

**Uncertainty.**
* ES99 variance: parameters 99.8%, network < 0.01%, MC 0.04%.
* Median network range given parameters is 5 bn (max 46); median parameter range given network is 2,513 bn.
* The parameter share depends on the chosen sensitivity ranges.

**Runtime.** Allocation audit 403 s with 6 workers; the full e18 took about 7 min.

## 2026-12-06: Pipeline hardening, deliverables

### Fixes found while reviewing fast-mode results
| Issue | Diagnosis | Fix |
|---|---|---|
| Exposure-limit policy always showed exactly zero effect | `evaluate(sp, …, L=L)` overrode the limited matrix with each held-out network, so the limit was never applied | Structural policies now transform **each** evaluation network (`e14_policy`). A hypothetical binding 5% limit was added; binding diagnostics are reported |
| Density sweep was not a sweep | Feasibility augmentation in `matched_network` pushed every target density (0.05–0.5) to a realised 0.5–0.7 | New `density_controlled_network`: feasible sparse backbone plus random links to the exact target. A test asserts realised density is monotone and exact |
| Spearman trend reported p = 0 with three points | With n = 3, scipy's asymptotic p-value is meaningless | The trend is now reported only with ≥ 5 runs, with n and a permutation p-value (descriptive; runs pooled over seeds) |
| Topology comparison uninformative (all topologies identical) | At 8% interbank share the direct channel is too weak to separate topologies | A 20% interbank-share variant was added, giving a separate figure |
| f18/f19 used different colours for the same strategy | Series order differed | f19 now uses the same order (and so the same colours) as f18 |
| Paper/report said "reduces ES by −73.8 bn" | Sign convention | Separate "gain" macros (positive = reduction) |

### Findings examined in the first review (superseded by the audit above)
The first review recorded four findings. The methodological audit (entry above) revised each:
* "All CVaR optimisers allocate to one bank and agree". **Revised**: the grid argmin is a single-bank corner (BNS at 95–99%), but its identity is not robust to α, shock sample or cash convention, and only COBYLA among the local optimisers reaches it.
* CoVaR identical because distress sets overlap. **Revised**: the sets are distinct; the cause is self-inclusion of capped losses.
* ELA shows no effect because it is a loan. **Extended**: the leverage-target rule absorbs it, and there is no liquidity-driven insolvency.
* Historical back-check failures. **Diagnosed** with an oracle decomposition.

### Added
* CLI `sysrisk`, with subcommands data download/process/validate, system, synthetic, reconstruct, metrics, clearing, stress, montecarlo, run, optimize, validate and dashboard.
* Streamlit dashboard: overview page plus 9 pages. It reads pre-computed results; the simulator computes only on button press. All pages were smoke-tested headless with `streamlit.testing`.
* Makefile, CITATION.cff, GitHub Actions CI (ruff + pytest on 3.11/3.12), Dockerfile, `requirements-lock.txt`.
* Regression snapshot tests (synthetic systems only, so data refreshes don't break them).
* `scripts/build_numbers.py` generates every number and table in the paper and report from `results/`. `scripts/build_slides.py` builds the deck.
* Documentation: METHODOLOGY, DATA_DICTIONARY, LEARNING_GUIDE (with the Appendix C hand calculation the tests reference), INTERVIEW_PREP and LITERATURE (verification log). CV_MATERIALS and REQUIREMENTS_CHECKLIST were added later, in the audit entry; an earlier version of this line listed them before they existed.
* Literature: the four URLs from the brief were checked (see `documentation/LITERATURE.md`). The original NY Fed URL serves the blog front page; the post was identified by search. The IMF URL in the brief 404s; WP/2023/173 was identified by search. Cont & Schaanning (2017) is cited as a Norges Bank working paper; a journal version was not confirmed.

## Earlier (before 2026-12-06)
* Core library: balance sheets, clearing (default-set / Picard / LP), reconstruction, spectral, DebtRank, fire-sale engine, stochastic shocks, Monte Carlo, risk metrics, econometrics, scenarios, optimisation, validation, visualisation.
* Data pipelines for OSFI M4/BCAR/LR, Bank of Canada Valet, StatCan, FRED and Yahoo, with SHA-256 provenance.
* Calibration fixes recorded at the time:
  * repo λ set to 0;
  * asset-volatility moment matching, after an initial 30% crisis probability was traced to an over-dispersed loan shock;
  * standardised-shift scenario mapping, after a "moment-match" rule produced loan gains in recessions;
  * the BCAR RWA code change was handled by coalescing;
  * BAA10Y replaced short-history ICE spreads.

## Open items / known limitations
See README "Limitations" and METHODOLOGY §13. The most important: no interest-rate risk, calibrated (not estimated) price impact, reconstructed exposures, a one-period horizon.
