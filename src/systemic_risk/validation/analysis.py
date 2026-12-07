"""Model validation: ablations, global sensitivity analysis, historical scenarios.

Terminology (brief §22) - every historical exercise is labelled as one of:

* ``historical_reconstruction`` - realised macro changes over a past window fed
  through the model on the point-in-time balance sheet; the econometric
  mapping was ESTIMATED ON DATA INCLUDING the window (in-sample).
* ``pseudo_out_of_sample`` - as above, but the mapping was estimated only on
  data ending before the window starts (2005-2019 for the COVID and 2022-23
  windows). This is the closest thing to a genuine predictive test the data
  allow; no Big Six bank defaulted in any window, so validation targets
  intermediate observables (equity drawdowns), not defaults.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from systemic_risk.balance_sheets.system import FinancialSystem
from systemic_risk.fire_sales.engine import EngineConfig
from systemic_risk.risk_metrics.measures import CrisisDefinition, cvar
from systemic_risk.simulation.montecarlo import ShockSample, evaluate


def strip_interbank(system: FinancialSystem) -> FinancialSystem:
    """Counterfactual WITHOUT direct interbank exposures but with identical equity and
    total assets: interbank claims become short-term outside claims (repo_secured) and
    interbank liabilities become outside wholesale funding."""
    H = system.H.copy()
    H[:, system.class_index("repo_secured")] += system.L.sum(0)
    return system.copy(L=np.zeros_like(system.L), H=H,
                       ext_liab_wholesale=system.ext_liab_wholesale + system.L.sum(1))


def ablation(system: FinancialSystem, shocks_gauss: ShockSample, shocks_heavy: ShockSample, cfg: EngineConfig,
             networks: list[np.ndarray], alpha: float = 0.99, crisis: CrisisDefinition | None = None) -> pd.DataFrame:
    crisis = crisis or CrisisDefinition()
    nofs = replace(cfg, fire_sales=False)
    no_dc = replace(cfg, alpha=1.0, beta=1.0)
    stripped = strip_interbank(system)
    variants = {
        "direct_interbank_only (no fire sales)": (system, shocks_gauss, nofs, None),
        "common_assets_fire_sales_only (no interbank)": (stripped, shocks_gauss, cfg, None),
        "no_contagion (no interbank, no fire sales)": (stripped, shocks_gauss, nofs, None),
        "combined_multilayer": (system, shocks_gauss, cfg, None),
        "combined_no_default_costs (EN)": (system, shocks_gauss, no_dc, None),
        "combined_heavy_tailed": (system, shocks_heavy, cfg, None),
    }
    rows = []
    for name, (s, sh, c, L) in variants.items():
        r = evaluate(s, sh, c, L=L)
        rows.append(_row(name, r, s, alpha, crisis))
    # network ensemble (pooled across members)
    rs = [evaluate(system, shocks_gauss, cfg, L=L) for L in networks]
    pooled = np.concatenate([r.systemic_loss for r in rs])
    rows.append({"variant": "combined_network_ensemble (mixture)", "expected_loss": float(pooled.mean()),
                 f"CVaR_{alpha}": cvar(pooled, alpha),
                 "crisis_prob": float(np.mean([crisis.indicator(r, system.total_assets).mean() for r in rs])),
                 "expected_defaults": float(np.mean([r.n_defaults.mean() for r in rs])),
                 "fire_sale_loss": float(np.mean([r.fire_sale_loss.mean() for r in rs])),
                 "default_costs": float(np.mean([r.default_costs.mean() for r in rs]))})
    return pd.DataFrame(rows).set_index("variant")


def _row(name, r, s, alpha, crisis):
    return {"variant": name, "expected_loss": float(r.systemic_loss.mean()), f"CVaR_{alpha}": cvar(r.systemic_loss, alpha),
            "crisis_prob": float(crisis.indicator(r, s.total_assets).mean()), "expected_defaults": float(r.n_defaults.mean()),
            "fire_sale_loss": float(r.fire_sale_loss.mean()), "default_costs": float(r.default_costs.mean())}


# ------------------------------------------------------------------ sensitivity
SENS_PARAMS = {
    # name: (low, high, description)
    "theta": (0.05, 0.5, "within-network share of reported interbank positions"),
    "alpha": (0.6, 1.0, "realisation rate of external assets in default"),
    "beta": (0.6, 1.0, "realisation rate of interbank assets in default"),
    "impact_scale": (0.25, 4.0, "price-impact multiplier (market illiquidity)"),
    "deleverage_trigger": (0.03, 0.05, "equity/assets trigger for forced deleveraging"),
    "run_rate": (0.0, 0.6, "wholesale run-off per round"),
    "vol_mult": (0.7, 1.5, "volatility multiplier on all class shocks"),
    "class_corr_shift": (0.0, 0.6, "correlation stress (pull towards 1)"),
}


def run_sensitivity(build_system, base_model, cfg: EngineConfig, S: int, seed: int, method: str = "morris",
                    n_traj: int = 10, n_sobol: int = 64, alpha: float = 0.99) -> dict:
    """Global sensitivity (Morris elementary effects or Sobol indices via SALib)
    of CVaR_alpha and crisis probability. ``build_system(theta)`` returns a system.
    Each model run uses common random numbers (same seed)."""
    from SALib.analyze import morris as morris_an
    from SALib.analyze import sobol as sobol_an
    from SALib.sample import morris as morris_s
    from SALib.sample import sobol as sobol_s

    from systemic_risk.simulation.montecarlo import sample_shocks
    from systemic_risk.stochastic.processes import shrink_correlation

    names = list(SENS_PARAMS)
    problem = {"num_vars": len(names), "names": names, "bounds": [[SENS_PARAMS[n][0], SENS_PARAMS[n][1]] for n in names]}
    X = morris_s.sample(problem, n_traj, num_levels=4, seed=seed) if method == "morris" else \
        sobol_s.sample(problem, n_sobol, calc_second_order=False, seed=seed)
    cache: dict[float, FinancialSystem] = {}
    Y = np.zeros((len(X), 2))
    crisis = CrisisDefinition()
    for k, x in enumerate(X):
        p = dict(zip(names, x, strict=True))
        th = round(p["theta"], 4)
        if th not in cache:
            cache[th] = build_system(th)
        sys_ = cache[th]
        k_cls = len(base_model.mu)
        C = base_model.corr.copy()
        C[:k_cls, :k_cls] = shrink_correlation(C[:k_cls, :k_cls], p["class_corr_shift"])
        m = base_model.with_(sigma=base_model.sigma * p["vol_mult"], corr=C)
        sh = sample_shocks(m, S, seed, [a.name for a in sys_.asset_classes])
        c = replace(cfg, alpha=p["alpha"], beta=p["beta"], impact_scale=p["impact_scale"],
                    deleverage_trigger=p["deleverage_trigger"], deleverage_target=p["deleverage_trigger"] + 0.005,
                    run_rate=p["run_rate"])
        r = evaluate(sys_, sh, c)
        Y[k] = [cvar(r.systemic_loss, alpha), crisis.indicator(r, sys_.total_assets).mean()]
    out = {"method": method, "n_runs": int(len(X)), "S_per_run": S, "params": SENS_PARAMS}
    for j, yname in enumerate([f"CVaR_{alpha}", "crisis_prob"]):
        if method == "morris":
            a = morris_an.analyze(problem, X, Y[:, j], num_levels=4, seed=seed)
            out[yname] = pd.DataFrame({"mu_star": a["mu_star"], "sigma": a["sigma"], "mu_star_conf": a["mu_star_conf"]},
                                      index=names).sort_values("mu_star", ascending=False)
        else:
            a = sobol_an.analyze(problem, Y[:, j], calc_second_order=False, seed=seed)
            out[yname] = pd.DataFrame({"S1": a["S1"], "S1_conf": a["S1_conf"], "ST": a["ST"], "ST_conf": a["ST_conf"]},
                                      index=names).sort_values("ST", ascending=False)
    return out


# ------------------------------------------------------------------ historical
HISTORICAL_WINDOWS = {
    "GFC_2008_09": ("2008-06-30", "2009-03-31", "historical_reconstruction"),
    "COVID_2020": ("2019-12-31", "2020-03-31", "pseudo_out_of_sample"),
    "Tightening_2022_23": ("2021-12-31", "2023-06-30", "pseudo_out_of_sample"),
    "Banking_turmoil_2023": ("2022-12-31", "2023-03-31", "pseudo_out_of_sample"),
}


def realised_macro(panel: pd.DataFrame, start: str, end: str, regs: list[str]) -> dict[str, float]:
    """Cumulative changes of the regressors over (start, end]."""
    w = panel.loc[pd.Timestamp(start) + pd.Timedelta(days=1): end, regs]
    return w.sum().to_dict()


def realised_outcomes(start: str, end: str) -> dict:
    """Observable outcomes over the window: deleveraged and raw bank equity returns,
    change in book equity/assets (OSFI M4). No defaults occurred."""
    from systemic_risk.config import PROCESSED_DIR
    from systemic_risk.econometrics.models import BANKS, bank_asset_returns, load_panel

    p = load_panel()
    w = p.loc[pd.Timestamp(start) + pd.Timedelta(days=1): end]
    eq_ret = {b: float(w[f"ret_eq_{b}"].sum()) for b in BANKS}
    ar = bank_asset_returns().loc[pd.Timestamp(start) + pd.Timedelta(days=1): end].sum()
    bs = pd.read_parquet(PROCESSED_DIR / "osfi_balance_sheet_monthly.parquet")
    ea = bs[bs.bank.isin(BANKS)].pivot(index="date", columns="bank", values="equity_to_assets")
    ea.index = pd.to_datetime(ea.index)
    d0 = ea.index[ea.index <= start].max()
    d1 = ea.index[ea.index <= end].max()
    return {"equity_log_return_pct": eq_ret, "deleveraged_return_pct": ar.to_dict(),
            "mean_equity_log_return_pct": float(np.mean(list(eq_ret.values()))),
            "mean_deleveraged_return_pct": float(ar.mean()),
            "change_equity_to_assets_pp": ((ea.loc[d1] - ea.loc[d0]) * 100).to_dict(),
            "defaults_observed": 0}
