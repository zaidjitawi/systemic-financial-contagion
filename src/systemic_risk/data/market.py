"""Macroeconomic and market data ingestion with a verified series registry.

Each registry entry states the source, the native frequency, the unit and the
economic role of the series. ``download_all`` fetches every series, verifies
that the response actually contains observations (the brief requires checking
that each source provides the variable before integrating it) and records the
verification result in ``data/metadata/series_verification.json``.

Sources (all public, key-less):
* Bank of Canada Valet API (policy rate, Government of Canada benchmark yields)
* FRED public CSV endpoint (OECD/BIS mirrors of Canadian macro series, VIX,
  ICE BofA credit spreads)
* Statistics Canada Web Data Service (CPI, unemployment, monthly GDP)
* Yahoo Finance public chart endpoint (daily adjusted closes of bank equities
  and market indices; personal/academic research use; not redistributed)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime

import pandas as pd
import requests

from systemic_risk.config import METADATA_DIR, PROCESSED_DIR, RAW_DIR, get_logger
from systemic_risk.data.provenance import USER_AGENT, fetch

log = get_logger(__name__)


@dataclass(frozen=True)
class Series:
    key: str  # internal variable name
    source: str  # valet | fred | statcan | yahoo
    code: str  # source identifier (Valet series, FRED id, StatCan vector, Yahoo ticker)
    freq: str  # D, M, Q
    unit: str
    description: str
    role: str  # how the model uses the series


REGISTRY: list[Series] = [
    # --- Bank of Canada Valet ---
    Series("policy_rate", "valet", "V39079", "D", "percent", "Target for the overnight rate", "monetary policy stance"),
    Series("goc_2y", "valet", "BD.CDN.2YR.DQ.YLD", "D", "percent", "GoC benchmark bond yield, 2 year", "yield curve"),
    Series("goc_5y", "valet", "BD.CDN.5YR.DQ.YLD", "D", "percent", "GoC benchmark bond yield, 5 year", "yield curve"),
    Series("goc_10y", "valet", "BD.CDN.10YR.DQ.YLD", "D", "percent", "GoC benchmark bond yield, 10 year", "yield curve; bond returns"),
    Series("goc_long", "valet", "BD.CDN.LONG.DQ.YLD", "D", "percent", "GoC benchmark bond yield, long-term", "yield curve"),
    Series("bank_rate", "valet", "V122530", "D", "percent", "Bank Rate (policy rate + 25bp corridor ceiling; long history)", "monetary policy stance (pre-2009 extension)"),
    Series("usdcad", "valet", "FXUSDCAD", "D", "CAD per USD", "USD/CAD daily exchange rate", "currency normalisation"),
    # --- FRED (public CSV) ---
    Series("real_gdp_q", "fred", "NAEXKP01CAQ189S", "Q", "CAD, constant prices, SA", "Canada real GDP (OECD MEI via FRED)", "macro activity"),
    Series("unemployment_rate", "fred", "LRUNTTTTCAM156S", "M", "percent, SA", "Canada unemployment rate (OECD via FRED)", "macro activity"),
    Series("cpi_index", "fred", "CANCPIALLMINMEI", "M", "index 2015=100", "Canada CPI all items (OECD MEI via FRED)", "inflation"),
    Series("house_price_real", "fred", "QCAR628BIS", "Q", "index 2010=100", "Canada real residential property prices (BIS via FRED)", "housing"),
    Series("house_price_nominal", "fred", "QCAN628BIS", "Q", "index 2010=100", "Canada nominal residential property prices (BIS via FRED)", "housing"),
    Series("vix", "fred", "VIXCLS", "D", "index", "CBOE VIX (US equity implied volatility)", "market volatility (global)"),
    Series("us_bbb_oas", "fred", "BAMLC0A4CBBB", "D", "percent", "ICE BofA BBB US corporate OAS", "credit spread proxy (US)"),
    Series("baa_10y_spread", "fred", "BAA10Y", "D", "percent", "Moody's Baa corporate yield minus 10y Treasury", "credit spread proxy (US, long history)"),
    Series("us_hy_oas", "fred", "BAMLH0A0HYM2", "D", "percent", "ICE BofA US high yield OAS", "credit spread proxy (US)"),
    Series("ca_3m_interbank", "fred", "IR3TIB01CAM156N", "M", "percent", "Canada 3-month interbank rate (OECD via FRED)", "money-market rate"),
    # --- Statistics Canada WDS (vectors) ---
    Series("gdp_monthly", "statcan", "65201210", "M", "CAD millions chained 2017, SAAR", "Real GDP at basic prices, all industries (Table 36-10-0434)", "macro activity (monthly)"),
    Series("cpi_statcan", "statcan", "41690973", "M", "index 2002=100", "CPI all-items, Canada (Table 18-10-0004)", "inflation"),
    Series("unemployment_statcan", "statcan", "2062815", "M", "percent, SA", "Unemployment rate, Canada, 15+ (Table 14-10-0287)", "macro activity"),
    # --- Yahoo Finance equities / indices ---
    Series("eq_RBC", "yahoo", "RY.TO", "D", "CAD, adjusted close", "Royal Bank of Canada common shares (TSX)", "bank equity returns"),
    Series("eq_TD", "yahoo", "TD.TO", "D", "CAD, adjusted close", "Toronto-Dominion Bank common shares (TSX)", "bank equity returns"),
    Series("eq_BMO", "yahoo", "BMO.TO", "D", "CAD, adjusted close", "Bank of Montreal common shares (TSX)", "bank equity returns"),
    Series("eq_BNS", "yahoo", "BNS.TO", "D", "CAD, adjusted close", "Bank of Nova Scotia common shares (TSX)", "bank equity returns"),
    Series("eq_CIBC", "yahoo", "CM.TO", "D", "CAD, adjusted close", "CIBC common shares (TSX)", "bank equity returns"),
    Series("eq_NBC", "yahoo", "NA.TO", "D", "CAD, adjusted close", "National Bank of Canada common shares (TSX)", "bank equity returns"),
    Series("idx_tsx", "yahoo", "^GSPTSE", "D", "index points", "S&P/TSX Composite index", "equity asset class"),
    Series("etf_bond_universe", "yahoo", "XBB.TO", "D", "CAD, adjusted close", "iShares Core Canadian Universe Bond ETF", "government/universe bond asset class proxy"),
    Series("etf_corp_bond", "yahoo", "XCB.TO", "D", "CAD, adjusted close", "iShares Canadian Corporate Bond ETF", "corporate bond asset class proxy"),
    Series("etf_reit", "yahoo", "XRE.TO", "D", "CAD, adjusted close", "iShares S&P/TSX Capped REIT ETF", "commercial real estate proxy"),
]
REG = {s.key: s for s in REGISTRY}


def _valet(s: Series, max_age: float) -> pd.Series:
    url = f"https://www.bankofcanada.ca/valet/observations/{s.code}/json?start_date=1995-01-01"
    p = fetch(url, RAW_DIR / "valet" / f"{s.code}.json", source="Bank of Canada Valet", description=s.description,
              licence_note="Bank of Canada terms of use https://www.bankofcanada.ca/terms/", max_age_days=max_age)
    d = json.loads(p.read_text())
    obs = d.get("observations", [])
    vals = {o["d"]: o.get(s.code, {}).get("v") for o in obs}
    out = pd.to_numeric(pd.Series(vals), errors="coerce")
    out.index = pd.to_datetime(out.index)
    return out.dropna()


def _fred(s: Series, max_age: float) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={s.code}"
    p = fetch(url, RAW_DIR / "fred" / f"{s.code}.csv", source="FRED (Federal Reserve Bank of St. Louis)", description=s.description,
              licence_note="FRED terms of use; underlying series copyright of original source (OECD/BIS/ICE/CBOE)", max_age_days=max_age, timeout=120)
    df = pd.read_csv(p)
    df.columns = ["date", "value"]
    out = pd.to_numeric(df.set_index(pd.to_datetime(df["date"]))["value"], errors="coerce")
    return out.dropna()


def _statcan(s: Series, max_age: float) -> pd.Series:
    url = "https://www150.statcan.gc.ca/t1/wds/rest/getDataFromVectorByReferencePeriodRange"
    full = f"{url}?vectorIds=%22{s.code}%22&startRefPeriod=1995-01-01&endReferencePeriod=2030-12-31"
    p = fetch(full, RAW_DIR / "statcan" / f"v{s.code}.json", source="Statistics Canada WDS", description=s.description,
              licence_note="Statistics Canada Open Licence", max_age_days=max_age, timeout=120)
    d = json.loads(p.read_text())
    pts = d[0]["object"]["vectorDataPoint"]
    out = pd.Series({pt["refPer"]: pt["value"] for pt in pts}, dtype=float)
    out.index = pd.to_datetime(out.index)
    return out.dropna()


def _yahoo(s: Series, max_age: float) -> pd.Series:
    p1 = int(datetime(2000, 1, 1, tzinfo=UTC).timestamp())
    p2 = int(datetime.now(UTC).timestamp())
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{requests.utils.quote(s.code)}"
           f"?period1={p1}&period2={p2}&interval=1d&events=div%2Csplit")
    p = fetch(url, RAW_DIR / "yahoo" / f"{s.code.replace('^', 'IDX_')}.json", source="Yahoo Finance chart endpoint",
              description=s.description, licence_note="Yahoo terms of service: personal/research use; not redistributed",
              max_age_days=max_age, headers={"User-Agent": "Mozilla/5.0 " + USER_AGENT}, timeout=120)
    d = json.loads(p.read_text())["chart"]["result"][0]
    ts = pd.to_datetime(d["timestamp"], unit="s").normalize()
    ind = d["indicators"]
    vals = ind["adjclose"][0]["adjclose"] if "adjclose" in ind else ind["quote"][0]["close"]
    out = pd.Series(vals, index=ts, dtype=float)
    out = out[~out.index.duplicated(keep="last")]
    return out.dropna()


FETCHERS = {"valet": _valet, "fred": _fred, "statcan": _statcan, "yahoo": _yahoo}


def download_all(max_age_days: float = 30, keys: list[str] | None = None) -> dict[str, pd.Series]:
    """Fetch and verify every registry series. Failures are recorded, not hidden."""
    out: dict[str, pd.Series] = {}
    verification = []
    for s in REGISTRY:
        if keys and s.key not in keys:
            continue
        rec = asdict(s)
        try:
            ser = FETCHERS[s.source](s, max_age_days)
            if ser.empty:
                raise ValueError("no observations returned")
            out[s.key] = ser.sort_index()
            rec.update(status="ok", n_obs=int(ser.size), start=str(ser.index.min().date()), end=str(ser.index.max().date()))
        except Exception as e:  # recorded as a data limitation
            log.warning("series %s (%s:%s) unavailable: %s", s.key, s.source, s.code, e)
            rec.update(status="unavailable", error=str(e)[:300])
        verification.append(rec)
    (METADATA_DIR / "series_verification.json").write_text(json.dumps(verification, indent=2))
    if out:
        wide = pd.concat(out, axis=1, sort=True)
        wide.to_parquet(PROCESSED_DIR / "market_macro_raw_frequency.parquet")
    return out


def load_raw() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "market_macro_raw_frequency.parquet")


def to_frequency(raw: pd.DataFrame, freq: str = "QE") -> pd.DataFrame:
    """Frequency alignment: end-of-period for levels/prices; averages are not used to
    avoid mixing point-in-time and period-average definitions (documented)."""
    return raw.resample(freq).last()


def build_macro_panel(freq: str = "QE") -> pd.DataFrame:
    """Transform raw series into stationary-candidate macro-financial variables.

    Transformations (all documented in the data dictionary):
      gdp_growth      : 100 * log-difference of real GDP (quarterly, OECD series)
      unemp_change    : first difference of unemployment rate (pp)
      inflation_yoy   : 100 * 4/12-period log change in CPI
      policy_change   : first difference of policy rate (pp)
      term_spread     : 10y - 2y GoC yield (pp)
      d_goc10         : change in 10y yield (pp)
      hpi_growth      : 100 * log-difference of nominal house prices
      credit_spread   : Moody's Baa - 10y UST spread (pp; US proxy, documented)
      d_credit_spread : change in credit spread (pp)
      vix             : period-end VIX level
      ret_<asset>     : log return of equity / ETF over the period
    """
    import numpy as np

    raw = load_raw()
    q = raw.resample(freq).last()
    per_year = {"QE": 4, "ME": 12}[freq]
    out = pd.DataFrame(index=q.index)
    # GDP is a flow: use the period AVERAGE of StatCan monthly real GDP (primary source,
    # current to the latest release); the OECD quarterly mirror on FRED ends in 2023.
    if "gdp_monthly" in raw:
        g = raw["gdp_monthly"].dropna().resample(freq).mean()
        cnt = raw["gdp_monthly"].dropna().resample(freq).count()
        g = g[cnt >= (3 if freq == "QE" else 1)]
        out["gdp_growth"] = 100 * np.log(g).diff().reindex(out.index)
    elif "real_gdp_q" in q:
        out["gdp_growth"] = 100 * np.log(q["real_gdp_q"]).diff()
    unemp = q["unemployment_statcan"] if "unemployment_statcan" in q else q.get("unemployment_rate")
    if unemp is not None:
        out["unemployment"] = unemp
        out["unemp_change"] = unemp.diff()
    cpi = q["cpi_statcan"] if "cpi_statcan" in q else q.get("cpi_index")
    if cpi is not None:
        out["inflation_yoy"] = 100 * np.log(cpi).diff(per_year)
    if "bank_rate" in q:
        # Bank Rate = top of the operating band (policy rate + 25bp since 1996); its
        # changes equal policy-rate changes, giving a consistent pre-2009 history.
        out["policy_rate"] = q["bank_rate"] - 0.25
        out["policy_change"] = q["bank_rate"].diff()
    if {"goc_10y", "goc_2y"} <= set(q):
        out["term_spread"] = q["goc_10y"] - q["goc_2y"]
        out["d_goc10"] = q["goc_10y"].diff()
    if "house_price_nominal" in q:
        out["hpi_growth"] = 100 * np.log(q["house_price_nominal"]).diff()
    if "baa_10y_spread" in q:
        out["credit_spread"] = q["baa_10y_spread"]
        out["d_credit_spread"] = q["baa_10y_spread"].diff()
    if "vix" in q:
        out["vix"] = q["vix"]
    for c in q.columns:
        if c.startswith(("eq_", "idx_", "etf_")):
            out["ret_" + c] = 100 * np.log(q[c]).diff()
    return out


if __name__ == "__main__":  # pragma: no cover
    res = download_all()
    print({k: (v.index.min().date(), v.index.max().date(), len(v)) for k, v in res.items()})
