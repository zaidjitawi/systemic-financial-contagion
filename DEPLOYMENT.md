# Deploying the dashboard

This guide shows how to publish the Version 1 dashboard (Systemic Contagion Lab) as a public demonstration. The recommended host is **Streamlit Community Cloud**. Alternatives are listed in §9.

**Status:** prepared and tested locally. **Nothing has been deployed or pushed.** Every step that publishes something (§4, steps 2–6) needs the repository owner to do it, or to authorise it explicitly.

## 1. Summary

| Question | Answer |
|---|---|
| Is Community Cloud suitable? | **Yes.** The app peaks at about 200 MB of memory against a floor of at least 690 MB per app. It starts in about 1 s and needs no secrets or raw data. Every pinned package has a Linux binary wheel. |
| Entry point | `dashboard/app.py` (repository-relative; Community Cloud runs from the repo root) |
| Dependency file | `dashboard/requirements.txt` (pinned; takes precedence over the root `pyproject.toml`) |
| Python version | **3.13** (validated). 3.12 also has wheels for every pin but was not run. |
| Secrets | None |
| Data shipped | Precomputed results, figures, reports and provenance metadata (341 files, 18 MB). No raw downloads. |
| Live computation | Only two capped, labelled illustrations: a single deterministic contagion run (≤ 1 s) and a Monte Carlo of ≤ 10,000 scenarios (~0.1 s). No research experiment can be started from the app. |

## 2. What the app runs, and what it only displays

| Page or feature | What it does | Label on the page |
|---|---|---|
| All research pages (overview, network, Monte Carlo summary, stress tests, capital, policy, validation, methodology) | Read `results/` (precomputed, seeded, standard-mode experiments e01–e19). **Nothing is computed.** | OBSERVED / RECONSTRUCTED / CALIBRATED / HYPOTHETICAL / SIMULATED / SYNTHETIC |
| Contagion simulator | Runs the research engine on **one deterministic scenario** the user chooses (Eisenberg–Noe/Rogers–Veraart clearing, fire sales, runs). On first visit it replays the severe-recession mean shift once (~0.3–0.7 s). Results are cached, up to 64 entries. | **ILLUSTRATIVE** banner and badge |
| Monte Carlo → "Run a small sample (illustrative)" | Runs **only when the button is pressed**. 1,000–10,000 scenarios (Student-t or Gaussian), user seed, about 0.1 s. Shows the result beside the precomputed 20,000-scenario research result, and warns when the 99% tail has fewer than 50 scenarios. Cached, up to 24 entries. | **ILLUSTRATIVE** banner and badge |

**How the illustrative runs relate to the research.**
- Both live features use the same engine configuration, calibration (`results/calibration/shock_model_estimates.json`), network snapshot and crisis definition as the research runs.
- `tests/test_deployment.py` checks that the live Monte Carlo, run with the research seed and 20,000 scenarios, reproduces the stored e04 results exactly. The UI caps live runs at 10,000.
- The page footer states that research numbers come from `results/` and that interactive runs are computed live and labelled ILLUSTRATIVE.

## 3. Repository contents for deployment

**What is included.** Everything the app needs is committed under the existing `.gitignore`:
- `dashboard/`, `src/`, `configs/` and `.streamlit/config.toml`;
- `results/` (JSON/CSV summaries, plus two small arrays: `results/dashboard/canadian_system.npz`, 3 KB, and `results/e04_monte_carlo/losses.npz`, 0.6 MB);
- `figures/`, `reports/` (paper, consulting report, slides) and `data/metadata/` (provenance records);
- the documentation.

A simulated `git add` gave 341 files and 18 MB. Largest files: the slides (1.6 MB), the paper (1.25 MB) and `losses.npz` (0.6 MB). No Git LFS is needed.

**What is excluded.**
- `data/raw`, `data/interim` and `data/processed`: downloaded source data;
- `logs/`: contains local paths;
- `.venv`, `.env*` and `secrets*.toml`.

The app does not need the raw data. It falls back automatically to the committed network snapshot, which reproduces the live-built system exactly (verified).

**Licensing of what is shipped.** This is an assessment, not legal advice; confirm before publishing.

| Source | What is in the repository | Assessment |
|---|---|---|
| OSFI financial returns (M4, BCAR, LR) | Bank-level balance-sheet aggregates in `results/e01_data/*` and figure f00 | Open Government Licence – Canada (per `documentation/DATA_DICTIONARY.md`); attribution is given on the pages and in the figures |
| Bank of Canada Valet, Statistics Canada | Only derived statistics (regression coefficients, calibration moments) | Both permit reuse with attribution; no series is redistributed |
| FRED (incl. ICE BofA spreads, CBOE VIX) | Only derived statistics; no series | Some FRED series are third-party copyrighted, so **raw series must not be committed** (they are not) |
| Yahoo Finance (bank equity, ETFs, TSX) | Only derived statistics (volatilities, correlations, window returns); no price series | The provider's terms restrict redistribution of data; derived statistics only (see `DATA_DICTIONARY.md`) |
| Code, figures, reports | All original work | MIT (`LICENSE`) |

**Checks performed.**
- No CSV under `results/` is date-indexed.
- No JSON under `results/` embeds a date-keyed series (24 or more dates).
- Provenance records contain public URLs only, with no API keys or tokens.
- No home-directory paths or e-mail addresses appear in committed files.
- The app needs no secrets; `tests/test_deployment.py` asserts there is no `st.secrets` usage and no `secrets.toml`.

## 4. Deploying to Streamlit Community Cloud

**Prerequisites:**
- a GitHub account;
- a Streamlit Community Cloud account linked to it (https://share.streamlit.io);
- admin rights on the repository. Public or private repositories both work.

1. **Local repository.** Already done: the project is a local Git repository on branch `main`, with the Version 1 baseline commit tagged `v1.0.0` (no network involved). Check with `git log --oneline -1 && git tag`. Exact publication commands are in §11.
2. **Create an empty GitHub repository** (owner action), for example `systemic-financial-contagion`. Choose public or private.
3. **Push** (owner action; this publishes the code):
   ```bash
   git remote add origin git@github.com:<your-account>/systemic-financial-contagion.git
   git push -u origin main
   git push origin v1.0.0
   ```
4. **Create the app** (owner action) at https://share.streamlit.io → *Create app* → *Deploy a public app from GitHub*:
   - **Repository:** `<your-account>/systemic-financial-contagion`
   - **Branch:** `main`
   - **Main file path:** `dashboard/app.py`
   - **App URL:** choose a subdomain, e.g. `systemic-contagion-lab`
   - **Advanced settings → Python version: 3.13**
   - **Secrets:** leave empty
5. **Deploy.** The first build installs the 11 pinned packages from `dashboard/requirements.txt` and their dependencies. Locally this took 16 s; the cloud build time was not measured.
6. **Visibility.** Apps from public repositories are public. For a private repository, set who can view the app under the app's *Share* settings.

**Why these settings:**
- `dashboard/requirements.txt` sits next to the entry point, so Community Cloud reads it before anything in the repository root.
- **Do not delete or rename this file.** Otherwise Community Cloud falls back to the root `pyproject.toml` and treats it as a Poetry project, which it is not.
- `requirements-lock.txt` is not read by Community Cloud; it records the full research environment.
- `.streamlit/config.toml` must stay at the repository root, which is the only location Community Cloud reads.
- The working directory is the repository root, and every path in the app resolves from `__file__`, so it works from any directory.
- The app adds `src/` to `sys.path` itself, so no `pip install -e .` is needed.

**Updating.**
- Pushing to `main` redeploys automatically.
- To change results, rerun the experiments locally (`make standard && make audit && make report`), check them with `pytest`, then commit `results/`, `reports/` and `figures/`.
- The *Reports & downloads* page flags documents older than the results as OUT OF DATE.

## 5. Hosting limits on Community Cloud

These limits come from the Community Cloud documentation, where they are stated as approximate, "as of February 2024", and liable to change without notice. Re-check them at deployment time.

| Limit | Documented | This app (measured locally, production settings) |
|---|---|---|
| Memory | 690 MB minimum, 2.7 GB maximum | ~90 MB idle; ~136 MB after all 14 pages in one session; peak ~200 MB observed with the simulator and 5 sessions of 10,000-scenario live Monte Carlo |
| CPU | 0.078 to 2 cores | Single-threaded; the largest live computation is ~0.1–0.7 s on one core (expect several times slower on a throttled core) |
| Storage | up to 50 GB | 18 MB repository |
| Sleep | Apps without traffic for 12 hours go to sleep; a visitor can wake them | Wake-up time not measured; expect a short delay |
| Region | United States only | No personal data is collected by the app |
| Forced settings | `showErrorDetails=false`, `runOnSave=true`, `fastReruns=true`, `enableXsrfProtection=false`, `gatherUsageStats=true` | Compatible. Errors are shown as friendly messages by the router; nothing depends on the overridden options. Streamlit's own usage statistics are collected on the hosted platform regardless of local config. |
| Docs also say | One dependency file per app; `packages.txt` (apt) only in the root; no more than five app updates per minute | No apt packages are needed |

**Before sharing a link** (for example with recruiters), open the app once so it is awake.

## 6. Performance and caching

**Startup.**
- The server is healthy 1.2 s after launch.
- The first overview render is 0.8 s; warm renders take 0.24 s.
- The simulator page, including its default engine run, takes 0.67 s.
- Measured in a clean Python 3.13 virtualenv containing only `dashboard/requirements.txt`, on a checkout of exactly the files git would commit.

**Caching.**
- Every results file is read once per process (`st.cache_data`).
- The Canadian system is built once (`st.cache_resource`), from raw data when present and from the snapshot otherwise.
- Live runs are memoised with bounded caches (64 simulator entries, 24 Monte Carlo entries).
- Report files are cached as bytes for download.

**No background work.**
- No experiment, optimisation or download can be started from the app.
- Worker processes are never spawned (`n_jobs=1`; `SYSRISK_JOBS` defaults to 1).

**Responsive layout.**
- The sidebar starts collapsed on phones.
- Columns stack below 640 px, and a mobile stylesheet tightens spacing.
- All charts are full-width, interactive Plotly charts.
- Checked at 390 px width with phone emulation; screenshots are in `documentation/screenshots/mobile/`.

**Error handling.**
- A missing results file shows a "not found" notice on the affected section. Tested by deleting `results/e18_audit/` in the clean checkout: all 15 smoke checks still passed without exceptions.
- An unexpected page error is caught by the router, which shows a short message and logs the traceback. Other pages are unaffected.
- A failing live run shows an error inside its tab, and the precomputed results stay visible.

## 7. Testing the production configuration locally

This reproduces what Community Cloud does: a clean checkout of the committed files, a fresh environment from `dashboard/requirements.txt` only, and the platform's forced options.

```bash
# from the project root; scratch directory of your choice
W=$(mktemp -d)
rsync -a --exclude .venv --exclude data/raw --exclude data/interim --exclude data/processed ./ "$W/repo/"
(cd "$W/repo" && git init -q && git add -A && git ls-files > ../tracked.txt)        # exactly what would be committed
mkdir "$W/clean" && (cd "$W/repo" && rsync -a --files-from=../tracked.txt ./ ../clean/)
python3.13 -m venv "$W/venv" && "$W/venv/bin/pip" install -r "$W/clean/dashboard/requirements.txt"
cd "$W/clean" && "$W/venv/bin/python" -m streamlit run dashboard/app.py --server.port 8600 \
   --client.showErrorDetails=none --runner.fastReruns=true --server.enableXsrfProtection=false
# in another shell:
"$W/venv/bin/python" scripts/smoke_dashboard.py                                       # 15/15 ok expected
"$W/venv/bin/pip" install pytest && "$W/venv/bin/python" -m pytest -o addopts="" tests/test_dashboard.py tests/test_deployment.py
```

**Results on 2026-12-07:**
- install 16 s, 46 packages, `pip check` clean;
- 15/15 smoke checks;
- 25/25 dashboard and deployment tests in the clean environment;
- 192/192 tests in the full research environment;
- `ruff check` clean;
- binary wheels confirmed for every pin on manylinux (glibc ≤ 2.31, x86_64) for Python 3.13 and 3.12.

## 8. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Build fails resolving `pyproject.toml` / Poetry error | `dashboard/requirements.txt` missing or renamed | Restore it next to `dashboard/app.py` |
| `ModuleNotFoundError: systemic_risk` | `src/` not in the repository, or `dashboard/store.py` changed | Commit `src/`; `store.py` inserts `ROOT/src` on `sys.path` |
| `ModuleNotFoundError` for another package | A new import was added to the dashboard or engine | Add the package, pinned to the version in `requirements-lock.txt`; `tests/test_deployment.py` checks that pins match the lock |
| Pages say "… not found in `results/`" | Results not committed (e.g. a `.gitignore` change) | Commit the JSON/CSV files and the two whitelisted `.npz` files |
| Wheel or build errors for numpy, scipy or pyarrow | A Python version was chosen for which the pins have no wheels | Select Python 3.13 (or 3.12) under *Advanced settings* (redeploy to change it) |
| "This app has gone over its resource limits" | Unexpected load, or a code change that removed the caps | Keep `QUICK_MC_SIZES` ≤ 10,000 and the cache bounds; reboot the app from the workspace menu |
| Theme or fonts differ from local | `.streamlit/config.toml` not at the repository root | Keep it at the root. The Inter font is not bundled, so Helvetica/Arial fallbacks are expected |
| Download buttons missing | `reports/*.pdf` / `.pptx` not committed | Rebuild (`make report`) and commit `reports/` |
| App asleep | No traffic for 12 h | Open the URL and press the wake button |
| Generic error message on a page | An exception was caught by the router; details are hidden on the cloud | Run locally with the same commit; the terminal shows the traceback |

## 9. Alternatives if Community Cloud is unsuitable

Community Cloud is suitable for this app. Reasons to choose something else would be:
- a need for a non-US region;
- no sleeping;
- a custom domain;
- avoiding platform usage telemetry;
- organisational policy.

The resource and price details below are not verified here; check each provider's current terms.

| Option | How | Notes |
|---|---|---|
| Hugging Face Spaces (Docker Space) | Push the repository to a Space and use `Dockerfile.dashboard` (port 8501 or `$PORT`) | Free CPU tier; Spaces may also sleep. Popular for research demos. |
| Render / Railway / Fly.io | Deploy `Dockerfile.dashboard` as a web service | Paid tiers avoid sleeping; custom domains supported |
| Google Cloud Run / AWS App Runner / Azure Container Apps | Build `Dockerfile.dashboard`, deploy with min instances 0 or 1 | Region choice, scale-to-zero, custom domain; needs a cloud billing account |
| Self-hosted VM | `pip install -r dashboard/requirements.txt` and `streamlit run dashboard/app.py` behind a reverse proxy (nginx/Caddy with TLS) | Full control; you maintain it |
| Static fallback (no server) | Publish the PDFs, slides and `documentation/screenshots/` (e.g. GitHub Pages) | No interactivity, but no runtime cost or limits |

`Dockerfile.dashboard`:
- uses `python:3.13-slim`, installs only `dashboard/requirements.txt` and copies the files the app reads;
- runs as a non-root user and has a health check on `/_stcore/health`;
- uses `Dockerfile.dashboard.dockerignore`, so raw data, logs, `.venv` and secrets stay out of the image.

**It has not been built**, because Docker is not installed on the development machine. Build and run it once locally before relying on it:
```bash
docker build -f Dockerfile.dashboard -t contagion-dashboard .
docker run --rm -p 8501:8501 contagion-dashboard
```
The research image (`Dockerfile`) is different: it excludes `results/` and is meant for re-running experiments, not for serving the dashboard.

## 10. Files added or changed for deployment
| File | Purpose |
|---|---|
| `dashboard/requirements.txt` | Pinned runtime dependencies for the cloud (11 packages, matching `requirements-lock.txt`) |
| `dashboard/app.py` | Sidebar `auto` (collapsed on phones); router-level error handling |
| `dashboard/ui.py` | ILLUSTRATIVE label, interactive-vs-research banner, corrected footer, mobile stylesheet |
| `dashboard/store.py` | `quick_monte_carlo()` (capped, cached, research ingredients) |
| `dashboard/views/monte_carlo.py` | "Run a small sample (illustrative)" tab |
| `dashboard/views/contagion_simulator.py` | ILLUSTRATIVE badge and banner |
| `tests/test_deployment.py` | 6 tests: exact reproduction of e04, size cap, UI run, pins match lock, no secrets |
| `scripts/dashboard_screenshots.py` | `--outdir`, `--mobile`; new live Monte Carlo shot |
| `Dockerfile.dashboard`, `Dockerfile.dashboard.dockerignore` | Container for the alternative hosts |
| `documentation/screenshots/` | Refreshed from the production configuration; `mobile/` added |

## 11. Publishing the repository to GitHub (owner action)
The local baseline is commit-tagged `v1.0.0`. Nothing has been pushed. Before publishing:

1. **Author identity.** Commits carry the name and email from your Git configuration, and they become public when pushed. To use GitHub's private no-reply address instead, set it and rewrite the baseline before the first push:
   ```bash
   git config user.email "<id>+<username>@users.noreply.github.com"   # from GitHub → Settings → Emails
   git commit --amend --reset-author --no-edit
   git tag -f -a v1.0.0 -m "Version 1.0.0"
   ```
2. **Citation author.** Replace the placeholder author in `CITATION.cff` (and optionally `authors` in `pyproject.toml`), then commit and move the tag (`git tag -f -a v1.0.0 -m "Version 1.0.0"`).
3. **Final review:** `git ls-files | wc -l`, `git status --ignored`, and `git show --stat v1.0.0 | head`.

Then, with the GitHub CLI (`gh auth login` first):
```bash
gh repo create systemic-financial-contagion --public --source=. --remote=origin \
  --description "Systemic financial contagion among Canada's Big Six banks (independent research)"
git push -u origin main
git push origin v1.0.0
gh release create v1.0.0 --title "Version 1.0.0" --notes "Version 1 baseline. See README.md and VERSION_1_FINAL_AUDIT.md."   # optional
```
Or without the CLI: create an **empty** repository on github.com (no README, licence or .gitignore, which would conflict), then:
```bash
git remote add origin git@github.com:<your-account>/systemic-financial-contagion.git
git push -u origin main
git push origin v1.0.0
```
Use `--private` (or choose Private on github.com) to publish privately first. After the first push, check the *Actions* tab: CI runs lint, tests on Python 3.11–3.13 and the pinned dashboard configuration. Python 3.11 and 3.12 were not tested locally.

