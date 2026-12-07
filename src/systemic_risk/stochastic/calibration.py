r"""Calibration of the shock model to Canadian market data (2007-).

What is ESTIMATED from data (monthly log returns, annualised by x12 for
variances under an i.i.d. assumption - checked with Ljung-Box in the
econometrics module):

* volatilities and correlations of the marketable classes:
  gov_bonds <- XBB.TO (universe bond ETF), corp_bonds <- XCB.TO,
  equities <- S&P/TSX Composite, cre market factor <- XRE.TO (REITs);
* a systematic "bank asset" factor: the equal-weighted average of the six
  banks' DELEVERAGED equity returns, :math:`r^A_i \approx (E_i/A_i)\, r^E_i`
  (first-order Merton/KMV mapping; equity volatility is NOT bank asset
  volatility), and its correlation with each market factor;
* bank idiosyncratic volatilities: residual standard deviation of each bank's
  deleveraged return after removing the systematic bank factor.

What is CALIBRATED (assumptions, varied in sensitivity analysis):

* relative riskiness multipliers of illiquid loan classes w.r.t. the
  systematic bank-asset factor, and their mutual correlation;
* the repo/secured class volatility;
* zero drift (no carry: interest income/expense are not modelled).

The optional :func:`merton_asset_vol` solves the Merton (1974) system for
asset value and volatility as a structural cross-check of the first-order
deleveraging approximation.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import optimize, stats

from systemic_risk.config import PROCESSED_DIR, RESULTS_DIR
from systemic_risk.stochastic.processes import ShockModel, is_psd, nearest_correlation

SHOCK_CLASSES = ["gov_bonds", "repo_secured", "corp_bonds", "equities", "res_mortgages", "cre", "corp_loans",
                 "consumer_loans"]
MARKET_PROXY = {"gov_bonds": "etf_bond_universe", "corp_bonds": "etf_corp_bond", "equities": "idx_tsx",
                "cre": "etf_reit"}
# Calibrated loan-class riskiness relative to the systematic bank-asset factor (assumption)
LOAN_MULT = {"res_mortgages": 0.6, "cre": 1.8, "corp_loans": 1.2, "consumer_loans": 1.5}
LOAN_CORR = 0.8  # correlation among loan-class factors (common credit cycle; assumption)
REPO_VOL = 0.005  # annual vol of short-term secured claims (assumption)
# Bank securities portfolios are assumed to have about half the duration of the
# universe bond index (XBB/XCB duration ~7y) and are partly hedged: bond-class
# volatilities are scaled by BOND_VOL_SCALE (calibrated assumption, sensitivity-tested).
BOND_VOL_SCALE = 0.5
BANKS = ["RBC", "TD", "BMO", "BNS", "CIBC", "NBC"]


def monthly_returns(start: str = "2007-01-01", end: str | None = None) -> pd.DataFrame:
    raw = pd.read_parquet(PROCESSED_DIR / "market_macro_raw_frequency.parquet")
    cols = [c for c in raw.columns if c.startswith(("eq_", "idx_", "etf_"))]
    m = raw[cols].resample("ME").last()
    m = m[m.index <= raw.index.max()]  # drop the incomplete current month
    r = np.log(m).diff().loc[start:end].dropna(how="any")
    return r


def equity_to_assets_series() -> pd.DataFrame:
    bs = pd.read_parquet(PROCESSED_DIR / "osfi_balance_sheet_monthly.parquet")
    w = bs[bs.bank.isin(BANKS)].pivot(index="date", columns="bank", values="equity_to_assets")
    w.index = pd.to_datetime(w.index)
    return w


def calibrate(start: str = "2007-01-01", end: str | None = None, save: bool = True) -> dict:
    """Estimate the shock-model parameters; returns a JSON-serialisable dict."""
    r = monthly_returns(start, end)
    ea = equity_to_assets_series().reindex(r.index, method="ffill")
    # deleveraged bank returns (point-in-time E/A, no look-ahead)
    dl = pd.DataFrame({b: r[f"eq_{b}"] * ea[b] for b in BANKS}).dropna()
    sysf = dl.mean(axis=1).rename("bank_asset_factor")
    resid = dl.sub(sysf, axis=0)
    mk = pd.DataFrame({k: r[v] for k, v in MARKET_PROXY.items()}).loc[dl.index]
    ann = np.sqrt(12)
    est = {
        "sample": [str(dl.index.min().date()), str(dl.index.max().date())],
        "n_months": int(len(dl)),
        "market_vol": (mk.std() * ann).to_dict(),
        "market_corr": mk.corr().to_dict(),
        "bank_factor_vol": float(sysf.std() * ann),
        "bank_factor_market_corr": mk.corrwith(sysf).to_dict(),
        "bank_idio_vol": (resid.std() * ann).to_dict(),
        "equity_vol": {b: float(r[f"eq_{b}"].std() * ann) for b in BANKS},
        "mean_equity_to_assets": {b: float(ea[b].mean()) for b in BANKS},
        "ljung_box_p_bank_factor": float(_ljung_box_p(sysf)),
        "excess_kurtosis_bank_factor": float(stats.kurtosis(sysf)),
        "excess_kurtosis_tsx": float(stats.kurtosis(mk["equities"])),
    }
    if save:
        (RESULTS_DIR / "calibration").mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / "calibration" / "shock_model_estimates.json").write_text(json.dumps(est, indent=2))
    return est


def _ljung_box_p(x: pd.Series, lags: int = 6) -> float:
    from statsmodels.stats.diagnostic import acorr_ljungbox

    return float(acorr_ljungbox(x.dropna(), lags=[lags])["lb_pvalue"].iloc[0])


def build_shock_model(est: dict, n_banks: int = 6, bank_names: list[str] | None = None, horizon: float = 1.0,
                      loan_mult: dict | None = None, loan_corr: float = LOAN_CORR,
                      bond_vol_scale: float = BOND_VOL_SCALE, **kw) -> ShockModel:
    """Assemble a ShockModel from estimates + documented calibrated assumptions."""
    loan_mult = loan_mult or LOAN_MULT
    names = SHOCK_CLASSES
    k = len(names)
    sig = np.zeros(k)
    for j, c in enumerate(names):
        if c in ("gov_bonds", "corp_bonds"):
            sig[j] = bond_vol_scale * est["market_vol"][c]
        elif c == "equities":
            sig[j] = est["market_vol"][c]
        elif c == "repo_secured":
            sig[j] = REPO_VOL
        else:
            sig[j] = loan_mult[c] * est["bank_factor_vol"]
    d = k + n_banks
    C = np.eye(d)
    mkt = ["gov_bonds", "corp_bonds", "equities"]
    loans = ["res_mortgages", "cre", "corp_loans", "consumer_loans"]
    idx = {c: j for j, c in enumerate(names)}
    for a in mkt:
        for b in mkt:
            C[idx[a], idx[b]] = est["market_corr"][a][b]
    for a in loans:
        for b in loans:
            if a != b:
                C[idx[a], idx[b]] = loan_corr
        for m in mkt:
            rho = est["bank_factor_market_corr"][m]
            if a == "cre":  # CRE loan factor: use REIT correlation with the market factors where higher
                rho = max(rho, est["market_corr"]["cre"][m]) if m != "cre" else rho
            C[idx[a], idx[m]] = C[idx[m], idx[a]] = rho
    C[idx["repo_secured"], idx["gov_bonds"]] = C[idx["gov_bonds"], idx["repo_secured"]] = 0.3
    if not is_psd(C):
        C = nearest_correlation(C)
    bank_names = bank_names or BANKS[:n_banks]
    bsig = np.array([est["bank_idio_vol"].get(b, np.median(list(est["bank_idio_vol"].values()))) for b in bank_names])
    return ShockModel(class_names=names, mu=np.zeros(k), sigma=sig, bank_sigma=bsig, corr=C, horizon=horizon,
                      meta={"calibration_sample": est["sample"], "loan_mult": loan_mult, "loan_corr": loan_corr,
                            "bond_vol_scale": bond_vol_scale}, **kw)


def generic_shock_model(n_banks: int, class_vol: float = 0.03, rho: float = 0.5, bank_vol: float = 0.01,
                        horizon: float = 1.0, **kw) -> ShockModel:
    """Parametric model for synthetic experiments: equal class vols with one-factor
    correlation ``rho`` and independent bank idiosyncratic factors."""
    k = len(SHOCK_CLASSES)
    C = np.eye(k + n_banks)
    C[:k, :k] = rho
    np.fill_diagonal(C, 1.0)
    vol = np.full(k, class_vol)
    vol[SHOCK_CLASSES.index("repo_secured")] = class_vol / 5
    return ShockModel(SHOCK_CLASSES, np.zeros(k), vol, np.full(n_banks, bank_vol), C, horizon, **kw)


def merton_asset_vol(E: float, sigma_E: float, D: float, r: float = 0.02, T: float = 1.0) -> tuple[float, float]:
    """Solve Merton (1974): E = V N(d1) - D e^{-rT} N(d2), sigma_E E = N(d1) sigma_V V.

    Returns (V, sigma_V). Used as a structural cross-check of the first-order
    deleveraging approximation sigma_V ~ sigma_E E / (E + D)."""
    def eqs(z):
        V, sv = np.exp(z[0]), np.exp(z[1])
        d1 = (np.log(V / D) + (r + 0.5 * sv**2) * T) / (sv * np.sqrt(T))
        d2 = d1 - sv * np.sqrt(T)
        return [(V * stats.norm.cdf(d1) - D * np.exp(-r * T) * stats.norm.cdf(d2) - E) / E,
                (stats.norm.cdf(d1) * sv * V - sigma_E * E) / (sigma_E * E)]

    z0 = [np.log(E + D), np.log(sigma_E * E / (E + D))]
    sol = optimize.root(eqs, z0, method="hybr")
    if not sol.success:
        raise RuntimeError(sol.message)
    return float(np.exp(sol.x[0])), float(np.exp(sol.x[1]))


def model_asset_vol(model: ShockModel, system) -> np.ndarray:
    """Model-implied annual volatility of each bank's EXTERNAL asset value (log-linearised):
    sqrt(w_i' Sigma w_i) with w_i = class value shares (shocked classes) and the bank
    idiosyncratic factor loading on the illiquid share."""
    cls = [a.name for a in system.asset_classes]
    k = len(model.class_names)
    n = system.n
    W = np.zeros((n, k + n))
    ext = system.H.sum(1)
    for j, c in enumerate(model.class_names):
        W[:, j] = system.H[:, cls.index(c)] / ext
    illiq = system.H[:, ~system.marketable_mask].sum(1) / ext
    W[np.arange(n), k + np.arange(n)] = illiq
    Sig = model.covariance() / model.horizon
    return np.sqrt(np.einsum("ia,ab,ib->i", W, Sig, W))


def match_asset_vol(model: ShockModel, system, est: dict, target_mult: float = 1.0) -> tuple[ShockModel, dict]:
    """Scale all CLASS volatilities by a common factor s so that the cross-bank mean
    model asset volatility equals the mean equity-implied asset volatility
    sqrt(bank_factor_vol^2 + idio_i^2) (x ``target_mult`` for sensitivity analysis).

    Rationale: gross holdings x index volatilities ignore hedging and overstate risk;
    the market's (equity-implied) view of asset risk is the calibration target.
    Relative class riskiness and all correlations are preserved."""
    from scipy.optimize import brentq

    names = system.names
    idio = np.array([est["bank_idio_vol"].get(b, np.median(list(est["bank_idio_vol"].values()))) for b in names])
    target = target_mult * np.sqrt(est["bank_factor_vol"] ** 2 + idio**2)

    def gap(s):
        return model_asset_vol(model.with_(sigma=model.sigma * s), system).mean() - target.mean()

    s = brentq(gap, 1e-4, 10.0)
    m2 = model.with_(sigma=model.sigma * s, meta={**model.meta, "vol_scale": float(s), "target_asset_vol": target.tolist()})
    return m2, {"scale": float(s), "target_mean": float(target.mean()),
                "model_vol_after": model_asset_vol(m2, system).tolist(), "model_vol_before": model_asset_vol(model, system).tolist()}
