"""OSFI open-data ingestion for the six large Canadian banks.

Source: Office of the Superintendent of Financial Institutions, "Banks" open
dataset on open.canada.ca (Open Government Licence - Canada), returns:

* M4  - Consolidated Balance Sheet (monthly, 1996-), CAD thousands
* BA  - Basel III Capital Adequacy Reporting / BCAR (quarterly, 2008-)
* LR  - Leverage Requirements Return (quarterly, 2015-)

The raw CSVs are long-format: one row per (institution, period, data point
address). We stream them (M4 is ~750 MB), keep only the six banks plus the
industry aggregates, and map selected data point addresses ("codes") into a
documented set of model variables. Code -> variable mappings were verified
against the label text in the files themselves (see ``M4_CODES`` comments) and
are recorded in the data dictionary.

Important definitional notes (also in DATA_DICTIONARY.md):

* M4 is the *consolidated* balance sheet as filed with OSFI. It includes
  foreign operations of the consolidated entity; it is not a domestic-only view.
* "Deposits with regulated financial institutions" and "loans to regulated
  financial institutions" are exposures to ALL regulated FIs (domestic and
  foreign, banks and non-banks) - not bilateral exposures among the six banks.
* "Deposits by deposit-taking institutions" likewise aggregates all DTI
  depositors. Bilateral exposures among the six are NOT observed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from systemic_risk.config import INTERIM_DIR, PROCESSED_DIR, RAW_DIR, get_logger
from systemic_risk.data.provenance import ProvenanceRecord, fetch, read_record, sha256_file, write_record

log = get_logger(__name__)

CKAN_BASE = "https://open.canada.ca/data/dataset/91ed76b4-a1a2-4f87-9c4c-59cd64f7a9de/resource"
RESOURCES = {
    "m4": ("d0f6040e-671c-4301-a235-e9e7ba164604", "banks_monthly_m4.csv"),
    "ba": ("fe7617f7-a676-4966-aae3-c4cfbab4b935", "banks_quarterly_ba.csv"),
    "lr": ("817d4005-aa4a-4c4f-9dad-6ce7eca40700", "banks_quarterly_lr.csv"),
}
LICENCE = "Open Government Licence - Canada (https://open.canada.ca/en/open-government-licence-canada)"

# Canonical identifiers ------------------------------------------------------
BANKS = {
    "Royal Bank of Canada": "RBC",
    "The Toronto-Dominion Bank": "TD",
    "Bank of Montreal": "BMO",
    "The Bank of Nova Scotia": "BNS",
    "Canadian Imperial Bank of Commerce": "CIBC",
    "National Bank of Canada": "NBC",
    "Total Domestic Banks": "DOMESTIC_TOTAL",
    "Total All Banks": "ALL_TOTAL",
}
BIG_SIX = ["RBC", "TD", "BMO", "BNS", "CIBC", "NBC"]

# M4 data point addresses (all are "total currency" lines, CAD thousands).
M4_CODES: dict[str, list[str]] = {
    "total_assets": ["1045"],
    "total_liabilities_and_equity": ["2230"],
    # shareholders' equity components (common, preferred, contributed surplus, RE, AOCI, NCI)
    "equity_common_shares": ["2357"],
    "equity_preferred_shares": ["2355"],
    "equity_contributed_surplus": ["0503"],
    "equity_retained_earnings": ["2225"],
    "equity_aoci": ["2604"],
    "equity_nci": ["1202"],
    # asset classes
    "cash_and_central_bank": ["0863"],  # gold, notes, deposits with BoC, items in transit
    "deposits_with_regulated_fis": ["0488"],  # interbank asset (aggregate)
    "loans_to_regulated_fis": ["2057"],  # interbank asset (aggregate)
    "government_securities": ["0865", "0866"],  # issued/guaranteed by Canada/province/municipal
    "other_debt_securities": ["0518"],  # corporate & other debt securities
    "equity_securities": ["0520"],
    "residential_mortgages": ["0540", "0542", "0608"],  # insured + uninsured + reverse
    "nonresidential_mortgages": ["2117"],
    "business_loans": ["0572"],
    "consumer_loans": ["0534"],
    "government_loans": ["0524", "0526"],
    "reverse_repos": ["0666"],
    "call_loans": ["2310"],
    "derivative_assets": ["1897"],
    # liabilities
    "deposits_by_dtis_demand_notice": ["0875"],
    "deposits_by_dtis_fixed_term": ["2202"],
    "repo_liabilities": ["0634"],
    "securities_borrowed_obligations": ["0632"],
    "subordinated_debt": ["1065"],
    "derivative_liabilities": ["2000"],
    "fixed_term_deposits_other": ["2339"],
}

BA_CODES = {
    "cet1_ratio_pct": ["1000"],
    "rwa_total_1472": ["1472"],  # summary of RWA (pre-2026 form)
    "rwa_adjusted_1202": ["1202"],  # adjusted RWA (ratio denominator)
    "rwa_before_floor_1200": ["1200"],
    "cet1_capital_net": ["1551"],
    "total_capital": ["1639"],
}
LR_CODES = {"lr_total_exposures": ["D1501"], "lr_tier1_capital": ["D1502"]}

_M4_COLS = ["year", "date", "id", "fi", "fi_fr", "grp", "grp_fr", "ret", "rt", "rt_fr", "addr", "label", "label_fr", "inactive", "value"]
_Q_COLS = ["fiscal_year", "fiscal_quarter", "fq_fr", "id", "fi", "fi_fr", "grp", "grp_fr", "ret", "rt", "rt_fr", "addr", "label", "label_fr", "inactive", "value"]


def _register_existing(local: Path, url: str, desc: str) -> None:
    """Attach a provenance record to a file that was downloaded before the pipeline existed."""
    if local.exists() and read_record(local) is None:
        from datetime import UTC, datetime

        write_record(
            ProvenanceRecord(
                source="OSFI open data",
                url=url,
                local_path=str(local),
                retrieved_utc=datetime.fromtimestamp(local.stat().st_mtime, UTC).isoformat(timespec="seconds"),
                sha256=sha256_file(local),
                n_bytes=local.stat().st_size,
                description=desc,
                licence_note=LICENCE,
            )
        )


def download(max_age_days: float | None = 90) -> dict[str, Path]:
    out = {}
    for key, (rid, fname) in RESOURCES.items():
        url = f"{CKAN_BASE}/{rid}/download/{fname}"
        local = RAW_DIR / "osfi" / fname
        _register_existing(local, url, f"OSFI banks return {key.upper()}")
        out[key] = fetch(url, local, source="OSFI open data", description=f"OSFI banks return {key.upper()}",
                         licence_note=LICENCE, max_age_days=max_age_days, timeout=1800)
    return out


def _filter_stream(path: Path, cols: list[str], fi_col: str) -> pd.DataFrame:
    keep = set(BANKS)
    parts = []
    for ch in pd.read_csv(path, chunksize=1_500_000, dtype=str, header=0, names=cols):
        parts.append(ch[ch[fi_col].isin(keep)])
    df = pd.concat(parts, ignore_index=True)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["bank"] = df["fi"].map(BANKS)
    return df


def fiscal_quarter_end(fiscal_year: int, q: int) -> pd.Timestamp:
    """Quarter-end date under an October 31 fiscal year-end (all Big Six banks).

    A fiscal year ``Y`` with an Oct-31 year end runs Nov 1 (Y-1) - Oct 31 (Y):
    Q1 ends Jan 31 Y, Q2 Apr 30 Y, Q3 Jul 31 Y, Q4 Oct 31 Y. This is an
    assumption about OSFI's fiscal-quarter labels for these filers; it is
    checked in ``scripts/check_fiscal_alignment.py`` against M4 month-end equity.
    """
    month = {1: 1, 2: 4, 3: 7, 4: 10}[q]
    return pd.Timestamp(year=fiscal_year, month=month, day=1) + pd.offsets.MonthEnd(0)


def _map_codes(df: pd.DataFrame, codes: dict[str, list[str]], date_col: str) -> pd.DataFrame:
    rows = []
    for var, addrs in codes.items():
        sub = df[df["addr"].isin(addrs)]
        g = sub.groupby(["bank", date_col])["value"].agg(lambda s: s.sum(min_count=1)).rename(var)
        rows.append(g)
    wide = pd.concat(rows, axis=1).reset_index()
    return wide


def process(paths: dict[str, Path] | None = None) -> dict[str, pd.DataFrame]:
    """Build tidy processed panels (CAD billions) from the raw OSFI CSVs."""
    paths = paths or {k: RAW_DIR / "osfi" / f for k, (_, f) in RESOURCES.items()}
    INTERIM_DIR.mkdir(exist_ok=True, parents=True)
    out: dict[str, pd.DataFrame] = {}

    # ---- M4 balance sheet (monthly) ----
    interim = INTERIM_DIR / "osfi_m4_bigsix.parquet"
    if interim.exists() and interim.stat().st_mtime >= paths["m4"].stat().st_mtime:
        m4 = pd.read_parquet(interim)
    else:
        log.info("streaming M4 (large file)...")
        m4 = _filter_stream(paths["m4"], _M4_COLS, "fi")
        m4.to_parquet(interim)
    m4 = m4.drop_duplicates(["bank", "date", "addr"])  # duplicate detection
    m4["date"] = pd.to_datetime(m4["date"])
    bs = _map_codes(m4, M4_CODES, "date")
    num = bs.columns.difference(["bank", "date"])
    bs[num] = bs[num] / 1e6  # CAD thousands -> CAD billions
    eq_cols = [c for c in bs.columns if c.startswith("equity_") and c != "equity_securities"]
    bs["total_equity"] = bs[eq_cols].sum(axis=1, min_count=1)
    bs["interbank_assets_reported"] = bs[["deposits_with_regulated_fis", "loans_to_regulated_fis"]].sum(axis=1, min_count=1)
    bs["interbank_liabilities_reported"] = bs[["deposits_by_dtis_demand_notice", "deposits_by_dtis_fixed_term"]].sum(axis=1, min_count=1)
    bs["total_liabilities"] = bs["total_liabilities_and_equity"] - bs["total_equity"]
    bs["equity_to_assets"] = bs["total_equity"] / bs["total_assets"]
    bs = bs.sort_values(["bank", "date"]).reset_index(drop=True)
    out["balance_sheet_monthly"] = bs

    # ---- BCAR capital (quarterly) ----
    for key, codes, name in (("ba", BA_CODES, "capital_quarterly"), ("lr", LR_CODES, "leverage_quarterly")):
        interim = INTERIM_DIR / f"osfi_{key}_bigsix.parquet"
        if interim.exists() and interim.stat().st_mtime >= paths[key].stat().st_mtime:
            q = pd.read_parquet(interim)
        else:
            q = _filter_stream(paths[key], _Q_COLS, "fi")
            q.to_parquet(interim)
        q = q.drop_duplicates(["bank", "fiscal_year", "fiscal_quarter", "addr"])
        qn = q["fiscal_quarter"].str.extract(r"Q(\d)")[0].astype(int)
        q["date"] = [fiscal_quarter_end(int(y), int(n)) for y, n in zip(q["fiscal_year"], qn, strict=True)]
        w = _map_codes(q, codes, "date")
        for c in w.columns:
            if c not in ("bank", "date") and not c.endswith("_pct"):
                w[c] = w[c] / 1e6
        if key == "ba":
            # Data point addresses change across BCAR form revisions; coalesce in documented order.
            w["rwa_total"] = w["rwa_adjusted_1202"].combine_first(w["rwa_total_1472"]).combine_first(w["rwa_before_floor_1200"])
            w["cet1_capital"] = (w["cet1_ratio_pct"] / 100 * w["rwa_total"]).combine_first(w["cet1_capital_net"])
        if key == "lr":
            w["leverage_ratio"] = w["lr_tier1_capital"] / w["lr_total_exposures"]
        out[name] = w.sort_values(["bank", "date"]).reset_index(drop=True)

    PROCESSED_DIR.mkdir(exist_ok=True, parents=True)
    for name, df in out.items():
        df.to_parquet(PROCESSED_DIR / f"osfi_{name}.parquet")
    return out


def validate(bs: pd.DataFrame, tol: float = 0.02) -> pd.DataFrame:
    """Accounting reconciliation checks on the processed M4 panel.

    Returns a table of checks with pass/fail per bank-date. Checks:
    1. total assets == total liabilities and equity (reported identity)
    2. mapped asset classes do not exceed total assets (no double counting)
    3. equity strictly positive
    """
    asset_cols = ["cash_and_central_bank", "deposits_with_regulated_fis", "loans_to_regulated_fis", "government_securities",
                  "other_debt_securities", "equity_securities", "residential_mortgages", "nonresidential_mortgages",
                  "business_loans", "consumer_loans", "government_loans", "reverse_repos", "call_loans", "derivative_assets"]
    chk = bs[["bank", "date"]].copy()
    chk["identity_gap"] = (bs["total_assets"] - bs["total_liabilities_and_equity"]).abs() / bs["total_assets"]
    chk["identity_ok"] = chk["identity_gap"] < 1e-6
    chk["mapped_share"] = bs[asset_cols].sum(axis=1) / bs["total_assets"]
    chk["no_double_count_ok"] = chk["mapped_share"] <= 1 + tol
    chk["equity_positive_ok"] = bs["total_equity"] > 0
    return chk


def snapshot(bs: pd.DataFrame, date: str | pd.Timestamp, banks: list[str] = BIG_SIX) -> pd.DataFrame:
    """Balance-sheet cross-section of the six banks at month-end ``date`` (CAD bn)."""
    d = pd.Timestamp(date) + pd.offsets.MonthEnd(0)
    snap = bs[(bs["date"] == d) & (bs["bank"].isin(banks))].set_index("bank").reindex(banks)
    if snap["total_assets"].isna().any():
        raise ValueError(f"missing M4 data for some banks at {d.date()}")
    return snap


def latest_common_date(bs: pd.DataFrame, banks: list[str] = BIG_SIX) -> pd.Timestamp:
    sub = bs[bs["bank"].isin(banks)].dropna(subset=["total_assets", "total_equity"])
    counts = sub.groupby("date")["bank"].nunique()
    return counts[counts == len(banks)].index.max()


def capital_snapshot(cap: pd.DataFrame, date: str | pd.Timestamp, banks: list[str] = BIG_SIX) -> pd.DataFrame:
    """Latest BCAR quarter at or before ``date``."""
    d = pd.Timestamp(date)
    sub = cap[(cap["bank"].isin(banks)) & (cap["date"] <= d)]
    return sub.sort_values("date").groupby("bank").tail(1).set_index("bank").reindex(banks)


if __name__ == "__main__":  # pragma: no cover
    p = download()
    res = process(p)
    print({k: v.shape for k, v in res.items()})
    print(np.round(snapshot(res["balance_sheet_monthly"], latest_common_date(res["balance_sheet_monthly"]))[["total_assets", "total_equity"]], 1))
