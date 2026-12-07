# Data dictionary

All data are **public**. Raw files are not committed (`.gitignore`). Run `make data` to download them. Each download writes a provenance record (URL, UTC retrieval time, SHA-256, size, licence) to `data/metadata/provenance/`.

## 1. OSFI returns (Open Government Licence – Canada)

| Resource | CKAN id | File | Frequency |
|---|---|---|---|
| M4 | `d0f6040e-671c-4301-a235-e9e7ba164604` | `banks_monthly_m4.csv` | monthly |
| BA | `fe7617f7-a676-4966-aae3-c4cfbab4b935` | `banks_quarterly_ba.csv` | quarterly |
| LR | `817d4005-aa4a-4c4f-9dad-6ce7eca40700` | `banks_quarterly_lr.csv` | quarterly |

### 1.1 M4 line codes → processed variables (`data/osfi.py::M4_CODES`), CAD thousands → CAD bn

| Variable | M4 code(s) |
|---|---|
| `total_assets` | 1045 |
| `total_liabilities_and_equity` | 2230 |
| `equity_common_shares` | 2357 |
| `equity_preferred_shares` | 2355 |
| `equity_contributed_surplus` | 0503 |
| `equity_retained_earnings` | 2225 |
| `equity_aoci` | 2604 |
| `equity_nci` | 1202 |
| `cash_and_central_bank` | 0863 |
| `deposits_with_regulated_fis` | 0488 |
| `loans_to_regulated_fis` | 2057 |
| `government_securities` | 0865, 0866 |
| `other_debt_securities` | 0518 |
| `equity_securities` | 0520 |
| `residential_mortgages` | 0540, 0542, 0608 |
| `nonresidential_mortgages` | 2117 |
| `business_loans` | 0572 |
| `consumer_loans` | 0534 |
| `government_loans` | 0524, 0526 |
| `reverse_repos` | 0666 |
| `call_loans` | 2310 |
| `derivative_assets` | 1897 |
| `deposits_by_dtis_demand_notice` | 0875 |
| `deposits_by_dtis_fixed_term` | 2202 |
| `repo_liabilities` | 0634 |
| `securities_borrowed_obligations` | 0632 |
| `subordinated_debt` | 1065 |
| `derivative_liabilities` | 2000 |
| `fixed_term_deposits_other` | 2339 |

Equity = common shares + preferred shares + contributed surplus + retained earnings + AOCI + non-controlling interests. Interbank assets = deposits with regulated FIs + loans to regulated FIs (0488 + 2057). Interbank liabilities = deposits by DTIs, demand/notice + fixed term (0875 + 2202).

BCAR (BA return): RWA is coalesced from codes 1202 → 1472 → 1200 (the code changed in 2026), and CET1 = CET1 ratio × RWA. Quarter-ends assume an October 31 fiscal year-end.

### 1.2 Model asset classes (`balance_sheets/canadian.py::CLASS_MAP`)

| Model class | Built from |
|---|---|
| `cash` | `cash_and_central_bank` |
| `gov_bonds` | `government_securities` |
| `repo_secured` | `reverse_repos`, `call_loans` |
| `corp_bonds` | `other_debt_securities` |
| `equities` | `equity_securities` |
| `res_mortgages` | `residential_mortgages` |
| `cre` | `nonresidential_mortgages` |
| `corp_loans` | `business_loans`, `government_loans` |
| `consumer_loans` | `consumer_loans` |
| `other` | total assets − mapped classes − interbank assets (derivatives, goodwill, other; treated as illiquid) |

## 2. Market and macro series (`data/market.py::REGISTRY`)

| Key | Source | Code | Freq | Unit | Role | Retrieval status | Sample |
|---|---|---|---|---|---|---|---|
| `policy_rate` | valet | `V39079` | D | percent | monetary policy stance | ok | 2009-04-21 – 2026-12-03 |
| `goc_2y` | valet | `BD.CDN.2YR.DQ.YLD` | D | percent | yield curve | ok | 2001-01-02 – 2026-12-03 |
| `goc_5y` | valet | `BD.CDN.5YR.DQ.YLD` | D | percent | yield curve | ok | 2001-01-02 – 2026-12-03 |
| `goc_10y` | valet | `BD.CDN.10YR.DQ.YLD` | D | percent | yield curve; bond returns | ok | 2001-01-02 – 2026-12-03 |
| `goc_long` | valet | `BD.CDN.LONG.DQ.YLD` | D | percent | yield curve | ok | 2001-01-02 – 2026-12-03 |
| `bank_rate` | valet | `V122530` | D | percent | monetary policy stance (pre-2009 extension) | ok | 1995-01-01 – 2026-11-01 |
| `usdcad` | valet | `FXUSDCAD` | D | CAD per USD | currency normalisation | ok | 2017-01-03 – 2026-12-04 |
| `real_gdp_q` | fred | `NAEXKP01CAQ189S` | Q | CAD, constant prices, SA | macro activity | ok | 1961-01-01 – 2023-07-01 |
| `unemployment_rate` | fred | `LRUNTTTTCAM156S` | M | percent, SA | macro activity | ok | 1955-01-01 – 2026-10-01 |
| `cpi_index` | fred | `CANCPIALLMINMEI` | M | index 2015=100 | inflation | ok | 1914-01-01 – 2025-03-01 |
| `house_price_real` | fred | `QCAR628BIS` | Q | index 2010=100 | housing | ok | 1970-01-01 – 2026-04-01 |
| `house_price_nominal` | fred | `QCAN628BIS` | Q | index 2010=100 | housing | ok | 1970-01-01 – 2026-04-01 |
| `vix` | fred | `VIXCLS` | D | index | market volatility (global) | ok | 1990-01-02 – 2026-12-03 |
| `us_bbb_oas` | fred | `BAMLC0A4CBBB` | D | percent | credit spread proxy (US) | ok | 2023-12-05 – 2026-12-03 |
| `baa_10y_spread` | fred | `BAA10Y` | D | percent | credit spread proxy (US, long history) | ok | 1986-01-02 – 2026-12-03 |
| `us_hy_oas` | fred | `BAMLH0A0HYM2` | D | percent | credit spread proxy (US) | ok | 2023-12-05 – 2026-12-03 |
| `ca_3m_interbank` | fred | `IR3TIB01CAM156N` | M | percent | money-market rate | ok | 1956-01-01 – 2026-10-01 |
| `gdp_monthly` | statcan | `65201210` | M | CAD millions chained 2017, SAAR | macro activity (monthly) | ok | 1997-01-01 – 2026-09-01 |
| `cpi_statcan` | statcan | `41690973` | M | index 2002=100 | inflation | ok | 1995-01-01 – 2026-10-01 |
| `unemployment_statcan` | statcan | `2062815` | M | percent, SA | macro activity | ok | 1995-01-01 – 2026-11-01 |
| `eq_RBC` | yahoo | `RY.TO` | D | CAD, adjusted close | bank equity returns | ok | 2000-01-04 – 2026-12-04 |
| `eq_TD` | yahoo | `TD.TO` | D | CAD, adjusted close | bank equity returns | ok | 2000-01-04 – 2026-12-04 |
| `eq_BMO` | yahoo | `BMO.TO` | D | CAD, adjusted close | bank equity returns | ok | 2000-01-04 – 2026-12-04 |
| `eq_BNS` | yahoo | `BNS.TO` | D | CAD, adjusted close | bank equity returns | ok | 2000-01-04 – 2026-12-04 |
| `eq_CIBC` | yahoo | `CM.TO` | D | CAD, adjusted close | bank equity returns | ok | 2000-01-04 – 2026-12-04 |
| `eq_NBC` | yahoo | `NA.TO` | D | CAD, adjusted close | bank equity returns | ok | 2000-01-04 – 2026-12-04 |
| `idx_tsx` | yahoo | `^GSPTSE` | D | index points | equity asset class | ok | 2000-01-04 – 2026-12-04 |
| `etf_bond_universe` | yahoo | `XBB.TO` | D | CAD, adjusted close | government/universe bond asset class proxy | ok | 2000-11-23 – 2026-12-04 |
| `etf_corp_bond` | yahoo | `XCB.TO` | D | CAD, adjusted close | corporate bond asset class proxy | ok | 2006-11-10 – 2026-12-04 |
| `etf_reit` | yahoo | `XRE.TO` | D | CAD, adjusted close | commercial real estate proxy | ok | 2002-10-22 – 2026-12-04 |

Status and sample come from `data/metadata/series_verification.json`, written at download time. Where a primary series was unavailable or too short, the documented substitute in METHODOLOGY.md §2.1 was used. Missing values are never imputed with invented numbers.

Yahoo Finance data are used for research only; check the provider's terms before redistributing.

## 3. Processed files (`data/processed/`, not committed)

| File | Content |
|---|---|
| `osfi_balance_sheet_monthly.parquet` | long panel, bank × month × M4 variable, CAD bn |
| `osfi_capital_quarterly.parquet` | RWA, CET1, CET1 ratio by bank-quarter |
| `osfi_leverage_quarterly.parquet` | leverage-ratio exposure measure and ratio |
| `market_macro_raw_frequency.parquet` | all REGISTRY series at native frequency |

## 4. Derived / non-observed quantities (never presented as observed)

| Quantity | Status | Where |
|---|---|---|
| Bilateral interbank matrix L | **reconstructed** | `reconstruction/`, METHODOLOGY §3 |
| Within-network share θ | **calibrated** (0.25) | `configs/*.yaml` |
| Price-impact λ | **calibrated** | `balance_sheets/system.py::DEFAULT_ASSET_CLASSES` |
| Loan-class volatility multipliers | **calibrated** | `stochastic/calibration.py` |
| Stress scenarios (except VAR) | **hypothetical** | `econometrics/scenarios.py` |
| Synthetic banks / Appendix C network | **synthetic** | `balance_sheets/synthetic.py` |
