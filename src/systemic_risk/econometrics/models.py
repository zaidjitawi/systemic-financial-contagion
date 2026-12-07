"""Macro-financial econometrics: diagnostics, satellite models, VAR.

Design principles (brief §14):

* simplest defensible specification first (pooled OLS with bank fixed
  effects; univariate time-series regressions for asset-class returns);
* inference robust to the panel's cross-sectional dependence: with only six
  banks and COMMON macro regressors, bank-clustered SEs are unreliable
  (6 clusters) and errors are strongly correlated across banks within a
  quarter, so we use Driscoll-Kraay (1998) standard errors (HAC across time,
  robust to arbitrary cross-sectional correlation);
* chronological train / test split - no look-ahead: coefficients are
  estimated on data up to the split date and evaluated after it;
* coefficients are reduced-form associations, NOT causal effects. The VAR's
  impulse responses rest on a recursive (Cholesky) identification
  assumption that is stated explicitly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller, kpss

from systemic_risk.config import PROCESSED_DIR

MACRO_REGRESSORS = ["gdp_growth", "unemp_change", "policy_change", "d_goc10", "hpi_growth", "d_credit_spread", "d_vix"]
BANKS = ["RBC", "TD", "BMO", "BNS", "CIBC", "NBC"]


def load_panel(freq: str = "QE", start: str = "2005-01-01") -> pd.DataFrame:
    from systemic_risk.data.market import build_macro_panel

    p = build_macro_panel(freq)
    p["d_vix"] = p["vix"].diff()
    return p.loc[start:]


def stationarity_table(df: pd.DataFrame) -> pd.DataFrame:
    """ADF (H0: unit root) and KPSS (H0: level stationarity) for each column."""
    import warnings

    rows = []
    for c in df.columns:
        x = df[c].dropna()
        if len(x) < 20:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            adf = adfuller(x, autolag="AIC")
            kp = kpss(x, regression="c", nlags="auto")
        rows.append({"variable": c, "n": len(x), "adf_stat": adf[0], "adf_p": adf[1], "kpss_stat": kp[0], "kpss_p": kp[1],
                     "verdict": "stationary" if adf[1] < 0.05 and kp[1] > 0.05 else
                     ("unit root" if adf[1] >= 0.05 and kp[1] <= 0.05 else "inconclusive")})
    return pd.DataFrame(rows).set_index("variable")


def vif_table(X: pd.DataFrame) -> pd.Series:
    Xc = sm.add_constant(X.dropna())
    return pd.Series({c: variance_inflation_factor(Xc.values, i) for i, c in enumerate(Xc.columns) if c != "const"})


def bank_asset_returns(freq: str = "QE") -> pd.DataFrame:
    """Deleveraged bank equity log returns (%), r_A ~ (E/A)_{t-1} r_E (point-in-time leverage)."""
    p = load_panel(freq)
    bs = pd.read_parquet(PROCESSED_DIR / "osfi_balance_sheet_monthly.parquet")
    ea = bs[bs.bank.isin(BANKS)].pivot(index="date", columns="bank", values="equity_to_assets")
    ea.index = pd.to_datetime(ea.index)
    ea = ea.resample(freq).last().shift(1)  # beginning-of-period leverage: no look-ahead
    out = pd.DataFrame({b: p[f"ret_eq_{b}"] * ea[b].reindex(p.index) for b in BANKS})
    return out


def satellite_panel(split: str = "2019-12-31", regressors: list[str] | None = None, maxlags: int = 4) -> dict:
    """Pooled panel: deleveraged bank return_it = a_i + b' macro_t + e_it with
    Driscoll-Kraay SEs; estimated on t <= split, evaluated out-of-sample after."""
    regs = regressors or MACRO_REGRESSORS
    macro = load_panel()[regs]
    y = bank_asset_returns().stack().rename("y").reset_index()
    y.columns = ["date", "bank", "y"]
    df = y.merge(macro.reset_index().rename(columns={"index": "date"}), on="date").dropna()
    df = df.sort_values(["date", "bank"])
    train = df[df.date <= split]
    test = df[df.date > split]

    def design(d):
        X = pd.get_dummies(d["bank"], prefix="fe", dtype=float)  # bank fixed effects (no common constant)
        return pd.concat([X, d[regs]], axis=1)

    Xtr, Xte = design(train), design(test)
    tcodes = pd.factorize(train["date"])[0]
    model = sm.OLS(train["y"].to_numpy(), Xtr.to_numpy())
    res = model.fit(cov_type="hac-groupsum", cov_kwds={"time": tcodes, "maxlags": maxlags})
    params = pd.Series(res.params, index=Xtr.columns)
    bse = pd.Series(res.bse, index=Xtr.columns)
    pv = pd.Series(res.pvalues, index=Xtr.columns)
    # diagnostics
    resid = train["y"].to_numpy() - Xtr.to_numpy() @ res.params
    bp = het_breuschpagan(resid, sm.add_constant(train[regs].to_numpy()))
    mean_resid = pd.Series(resid, index=train["date"].to_numpy()).groupby(level=0).mean()
    lb = acorr_ljungbox(mean_resid, lags=[4])["lb_pvalue"].iloc[0]
    # out-of-sample vs. benchmark (training-sample bank means)
    pred = Xte.reindex(columns=Xtr.columns, fill_value=0).to_numpy() @ res.params
    bench = test["bank"].map(train.groupby("bank")["y"].mean()).to_numpy()
    rmse = float(np.sqrt(np.mean((test["y"].to_numpy() - pred) ** 2))) if len(test) else np.nan
    rmse_b = float(np.sqrt(np.mean((test["y"].to_numpy() - bench) ** 2))) if len(test) else np.nan
    from statsmodels.stats.diagnostic import breaks_cusumolsresid

    cus = breaks_cusumolsresid(mean_resid.to_numpy() - mean_resid.mean())
    table = pd.DataFrame({"coef": params, "se_driscoll_kraay": bse, "p_value": pv}).loc[regs]
    return {
        "table": table,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "train_period": [str(train.date.min().date()), str(train.date.max().date())],
        "test_period": [str(test.date.min().date()), str(test.date.max().date())] if len(test) else None,
        "r2_within_like": float(1 - np.var(resid) / np.var(train["y"] - train.groupby("bank")["y"].transform("mean"))),
        "breusch_pagan_p": float(bp[1]),
        "ljung_box_p_mean_resid_lag4": float(lb),
        "cusum_p": float(cus[1]),
        "oos_rmse": rmse,
        "oos_rmse_benchmark": rmse_b,
        "vif": vif_table(train[regs]).to_dict(),
        "fixed_effects": params.drop(regs).to_dict(),
        "params": params,
        "regressors": regs,
        "note": "Driscoll-Kraay SEs (Bartlett kernel); 6 banks share common regressors so effective sample ~ number of quarters.",
    }


def asset_class_regressions(split: str = "2019-12-31", regressors: list[str] | None = None) -> dict[str, dict]:
    """Time-series OLS (Newey-West SEs) of market asset-class proxy returns on macro shocks."""
    regs = regressors or MACRO_REGRESSORS
    p = load_panel()
    out = {}
    for cls, col in {"equities": "ret_idx_tsx", "gov_bonds": "ret_etf_bond_universe", "corp_bonds": "ret_etf_corp_bond",
                     "cre": "ret_etf_reit"}.items():
        d = p[[col] + regs].dropna()
        tr = d.loc[:split]
        res = sm.OLS(tr[col], sm.add_constant(tr[regs])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
        te = d.loc[split:].iloc[1:]
        pred = res.predict(sm.add_constant(te[regs], has_constant="add"))
        out[cls] = {"params": res.params, "se": res.bse, "p": res.pvalues, "r2": float(res.rsquared), "n": int(res.nobs),
                    "oos_rmse": float(np.sqrt(((te[col] - pred) ** 2).mean())),
                    "oos_rmse_benchmark": float(np.sqrt(((te[col] - tr[col].mean()) ** 2).mean()))}
    return out


VAR_ORDER = ["gdp_growth", "inflation_yoy", "unemp_change", "hpi_growth", "policy_rate", "term_spread", "credit_spread"]


def fit_var(maxlags: int = 4, end: str | None = None, order: list[str] | None = None):
    """Reduced-form VAR on macro-financial variables; lag order by BIC.

    Identification for impulse responses: recursive (Cholesky) ordering
    ``VAR_ORDER`` - slow-moving real activity and prices first, policy rate
    responds contemporaneously to them, financial variables last. This is an
    ASSUMPTION; results are reported as conditional on it."""
    cols = order or VAR_ORDER
    d = load_panel()[cols].dropna()
    if end:
        d = d.loc[:end]
    model = VAR(d)
    sel = model.select_order(maxlags)
    p = max(1, int(sel.bic))
    res = model.fit(p)
    return res, {"lag_order_bic": p, "stable": bool(res.is_stable()), "n_obs": int(res.nobs),
                 "sample": [str(d.index.min().date()), str(d.index.max().date())],
                 "max_root_modulus": float(np.max(np.abs(res.roots) ** -1)) if len(res.roots) else float("nan")}


def var_scenario_quantile(res, horizon: int = 4, q: float = 0.01, n_sims: int = 20_000, seed: int = 0) -> pd.DataFrame:
    """Statistically estimated severe scenario: simulate the VAR forward from the last
    observation (Gaussian residuals) and return the path whose cumulative GDP growth
    is closest to the q-quantile. Labelled 'estimated', unlike hypothetical scenarios."""
    rng = np.random.default_rng(seed)
    k = res.neqs
    p = res.k_ar
    y = res.endog[-p:].copy()
    coefs = res.coefs  # (p, k, k)
    c = res.intercept
    chol = np.linalg.cholesky(res.sigma_u)
    paths = np.zeros((n_sims, horizon, k))
    for s in range(n_sims):
        hist = list(y)
        for h in range(horizon):
            val = c + sum(coefs[i] @ hist[-1 - i] for i in range(p)) + chol @ rng.standard_normal(k)
            hist.append(val)
            paths[s, h] = val
    gi = res.names.index("gdp_growth")
    cum = paths[:, :, gi].sum(1)
    target = np.quantile(cum, q)
    s_star = int(np.argmin(np.abs(cum - target)))
    return pd.DataFrame(paths[s_star], columns=res.names, index=[f"h{h + 1}" for h in range(horizon)])
