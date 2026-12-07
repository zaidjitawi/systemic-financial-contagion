"""Methodological audit (METHODOLOGY.md §14).

Independent checks of the headline results:

* exhaustive simplex-grid evaluation of capital allocations (a GLOBAL search on a
  discrete grid, independent of the local optimisers), reused for confidence
  levels, mean-tail Pareto frontiers and per-institution caps;
* mechanism diagnostics for the concentrated CVaR allocation;
* CoVaR implementation and distress-overlap audit;
* liquidity / emergency-liquidity-assistance audit;
* historical-validation error decomposition;
* separation of reconstruction, parameter and Monte Carlo uncertainty.
"""

from __future__ import annotations

import itertools
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

from systemic_risk.fire_sales.engine import EngineConfig
from systemic_risk.risk_metrics.measures import cvar, var
from systemic_risk.simulation.montecarlo import ShockSample, evaluate


# ----------------------------------------------------------------------------- grid search
def simplex_grid(n: int, budget: float, units: int) -> np.ndarray:
    """All allocations c in (budget/units) * Z_{>=0}^n with sum c = budget (stars and bars)."""
    out = []
    for bars in itertools.combinations(range(units + n - 1), n - 1):
        prev, parts = -1, []
        for b in bars:
            parts.append(b - prev - 1)
            prev = b
        parts.append(units + n - 2 - prev)
        out.append(parts)
    return np.array(out, float) * budget / units


def _grid_worker(args):
    system, shocks, cfg, L, allocs = args
    rows = []
    for c in allocs:
        r = evaluate(system.with_capital_injection(c), shocks, cfg, L=L, n_jobs=1)
        rows.append((r.systemic_loss.astype(np.float32), r.default.astype(np.bool_)))
    return rows


def evaluate_grid(system, shocks: ShockSample, cfg: EngineConfig, allocs: np.ndarray, L: np.ndarray | None = None,
                  n_jobs: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-scenario systemic losses (A, S) and default indicators (A, S, n) for each allocation.

    Common random numbers: every allocation sees the same shocks.
    """
    n_jobs = n_jobs or max(1, int(os.environ.get("SYSRISK_JOBS", "1")))
    chunks = np.array_split(np.arange(len(allocs)), max(1, min(len(allocs), n_jobs * 4)))
    jobs = [(system, shocks, cfg, L, allocs[ch]) for ch in chunks if len(ch)]
    if n_jobs > 1:
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(v, "1")
        with ProcessPoolExecutor(n_jobs, mp_context=mp.get_context("spawn")) as ex:
            parts = list(ex.map(_grid_worker, jobs))
    else:
        parts = [_grid_worker(j) for j in jobs]
    flat = [r for p in parts for r in p]
    return np.stack([f[0] for f in flat]), np.stack([f[1] for f in flat])


def grid_metrics(losses: np.ndarray, alphas=(0.95, 0.975, 0.99, 0.995)) -> pd.DataFrame:
    out = {"mean": losses.mean(1)}
    for a in alphas:
        out[f"ES_{a}"] = np.array([cvar(x.astype(float), a) for x in losses])
    return pd.DataFrame(out)


def pareto_front(mean: np.ndarray, tail: np.ndarray) -> np.ndarray:
    """Indices of allocations not dominated in (mean, tail) - both minimised."""
    order = np.lexsort((tail, mean))
    front, best_tail = [], np.inf
    for i in order:
        if tail[i] < best_tail - 1e-9:
            front.append(i)
            best_tail = tail[i]
    return np.array(front)


def capped_optimum(metric: np.ndarray, allocs: np.ndarray, budget: float, cap_share: float) -> int:
    ok = allocs.max(1) <= cap_share * budget + 1e-9
    idx = np.where(ok)[0]
    return int(idx[np.argmin(metric[idx])])


# ----------------------------------------------------------------------------- mechanism
def tail_mechanism(system, shocks, cfg, c: np.ndarray, alpha: float = 0.99, L=None) -> pd.DataFrame:
    """Compare baseline vs allocation c in the baseline's alpha-tail scenarios (CRN):
    default frequency, default costs and fire-sale losses per bank / in total."""
    r0 = evaluate(system, shocks, cfg, L=L)
    r1 = evaluate(system.with_capital_injection(c), shocks, cfg, L=L)
    tail = r0.systemic_loss >= var(r0.systemic_loss, alpha)
    rows = {
        "PD_all_scen_base": r0.default.mean(0), "PD_all_scen_alloc": r1.default.mean(0),
        "default_freq_tail_base": r0.default[tail].mean(0), "default_freq_tail_alloc": r1.default[tail].mean(0),
        "equity_ratio": system.equity / system.total_assets, "total_assets": system.total_assets,
        "capital_injected": c,
    }
    df = pd.DataFrame(rows, index=system.names)
    agg = {
        "tail_n": int(tail.sum()),
        "tail_mean_loss_base": float(r0.systemic_loss[tail].mean()), "tail_mean_loss_alloc": float(r1.systemic_loss[tail].mean()),
        "tail_default_costs_base": float(r0.default_costs[tail].mean()), "tail_default_costs_alloc": float(r1.default_costs[tail].mean()),
        "tail_fire_sale_base": float(r0.fire_sale_loss[tail].mean()), "tail_fire_sale_alloc": float(r1.fire_sale_loss[tail].mean()),
        "mean_loss_base": float(r0.systemic_loss.mean()), "mean_loss_alloc": float(r1.systemic_loss.mean()),
        "nontail_mean_loss_base": float(r0.systemic_loss[~tail].mean()),
        "nontail_mean_loss_alloc": float(r1.systemic_loss[~tail].mean()),
    }
    return df, agg


# ----------------------------------------------------------------------------- CoVaR audit
def quantile_regression_lp(y: np.ndarray, x: np.ndarray, q: float) -> dict:
    """Exact linear quantile regression y ~ b0 + b1 x at level q, solved as a linear programme.

    min_{b, u+, u-}  q 1'u+ + (1-q) 1'u-   s.t.  b0 + b1 x_s + u+_s - u-_s = y_s,  u+, u- >= 0.

    The optimum of this LP is the Koenker-Bassett estimator. HiGHS reports optimality (primal and dual
    feasibility), which iterative IRLS-type solvers do not certify.
    """
    from scipy import sparse
    from scipy.optimize import linprog

    y = np.asarray(y, float)
    x = np.asarray(x, float)
    S = len(y)
    eye = sparse.identity(S, format="csr")
    A = sparse.hstack([sparse.csr_matrix(np.ones((S, 1))), sparse.csr_matrix(x[:, None]), eye, -eye], format="csr")
    cost = np.concatenate([[0.0, 0.0], np.full(S, q), np.full(S, 1 - q)])
    bounds = [(None, None), (None, None)] + [(0, None)] * (2 * S)
    res = linprog(cost, A_eq=A, b_eq=y, bounds=bounds, method="highs")
    params = res.x[:2] if res.x is not None else np.array([np.nan, np.nan])
    return {"params": params, "optimal": bool(res.status == 0), "message": str(res.message),
            "objective": float(res.fun) if res.fun is not None else float("nan")}


def check_loss(y: np.ndarray, fitted: np.ndarray, q: float) -> float:
    """Koenker-Bassett check-function loss sum rho_q(y - fitted)."""
    u = np.asarray(y, float) - np.asarray(fitted, float)
    return float(np.sum(u * (q - (u < 0))))


def covar_audit(bank_loss: np.ndarray, sys_loss: np.ndarray, names: list[str], q: float = 0.95) -> dict:
    """Distress-set overlap, ties, and three CoVaR estimators."""
    n = bank_loss.shape[1]
    dist = np.zeros_like(bank_loss, bool)
    thr = np.zeros(n)
    for i in range(n):
        thr[i] = var(bank_loss[:, i], q)
        dist[:, i] = bank_loss[:, i] >= thr[i]
    jac = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            u = (dist[:, i] | dist[:, j]).sum()
            jac[i, j] = (dist[:, i] & dist[:, j]).sum() / u if u else np.nan
    # ties: share of distress scenarios in which the bank loses its ENTIRE equity (loss capped)
    cap_share = [(np.isclose(bank_loss[dist[:, i], i], bank_loss[:, i].max())).mean() for i in range(n)]
    # estimator 1: Girardi-Ergun inequality conditioning (as implemented)
    ge = [var(sys_loss[dist[:, i]], q) for i in range(n)]
    # estimator 2: equality conditioning via a narrow quantile window around VaR_q(loss_i) (Adrian-Brunnermeier spirit)
    eqc = []
    for i in range(n):
        lo, hi = np.quantile(bank_loss[:, i], [q - 0.01, q + 0.01])
        w = (bank_loss[:, i] >= lo) & (bank_loss[:, i] <= hi)
        eqc.append(var(sys_loss[w], q) if w.sum() >= 30 else np.nan)
    # estimator 3: system loss EXCLUDING bank i's own loss (removes the mechanical self-inclusion)
    ex = [var((sys_loss - bank_loss[:, i])[dist[:, i]], q) for i in range(n)]
    # estimator 4: linear quantile regression of system loss on bank loss (Adrian-Brunnermeier).
    # Solved EXACTLY as a linear programme (HiGHS); the solver status certifies optimality. Delta-CoVaR is
    # the fitted q-quantile at the bank's distress threshold minus that at its median loss.
    qr, qr_status = [], []
    for i in range(n):
        fit = quantile_regression_lp(sys_loss, bank_loss[:, i], q)
        if fit["optimal"]:
            b0, b1 = fit["params"]
            qr.append(float(b1 * (thr[i] - np.median(bank_loss[:, i]))))
        else:
            qr.append(np.nan)
        qr_status.append({"optimal": fit["optimal"], "status": fit["message"], "slope": float(fit["params"][1]),
                          "check_loss": fit["objective"]})
    corr = np.corrcoef(bank_loss.T)
    return {
        "distress_threshold": dict(zip(names, thr, strict=True)),
        "distress_jaccard": pd.DataFrame(jac, index=names, columns=names),
        "share_distress_scen_at_max_loss": dict(zip(names, cap_share, strict=True)),
        "covar_inequality_GE": dict(zip(names, ge, strict=True)),
        "covar_equality_window": dict(zip(names, eqc, strict=True)),
        "covar_excluding_own_loss": dict(zip(names, ex, strict=True)),
        "delta_covar_quantile_regression": dict(zip(names, qr, strict=True)),
        "quantile_regression_solver": dict(zip(names, qr_status, strict=True)),
        "bank_loss_correlation": pd.DataFrame(corr, index=names, columns=names),
        "n_distinct_distress_sets": int(len({dist[:, i].tobytes() for i in range(n)})),
    }


# ----------------------------------------------------------------------------- uncertainty decomposition
def variance_decomposition(table: pd.DataFrame, value: str, factors: list[str]) -> dict:
    """Two-way main-effect decomposition of a metric over a full factorial (network x parameter draw)."""
    tot = table[value].var(ddof=0)
    out = {"total_var": float(tot)}
    for f in factors:
        out[f"share_{f}"] = float(table.groupby(f)[value].mean().var(ddof=0) / tot) if tot > 0 else np.nan
    out["share_interaction_residual"] = float(1 - sum(out[f"share_{f}"] for f in factors)) if tot > 0 else np.nan
    return out


def sampled_parameters(n_draws: int, seed: int, ranges: dict) -> pd.DataFrame:
    """Latin-hypercube-like (stratified uniform) draws over parameter ranges."""
    rng = np.random.default_rng(seed)
    cols = {}
    for k, (lo, hi, *_rest) in ranges.items():
        u = (rng.permutation(n_draws) + rng.random(n_draws)) / n_draws
        cols[k] = lo + u * (hi - lo)
    return pd.DataFrame(cols)


def engine_with(cfg: EngineConfig, params: dict) -> EngineConfig:
    keys = {k: v for k, v in params.items() if hasattr(cfg, k)}
    return replace(cfg, **keys)
