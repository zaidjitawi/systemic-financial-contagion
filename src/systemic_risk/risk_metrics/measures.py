r"""Systemic risk metrics from Monte Carlo output.

VaR / CVaR conventions (METHODOLOGY.md §10). For a loss sample
:math:`L_1..L_N` with empirical distribution :math:`F_N`:

* :math:`\mathrm{VaR}_\alpha = \inf\{l : F_N(l)\ge\alpha\}` = the
  :math:`\lceil\alpha N\rceil`-th order statistic (lower quantile; no interpolation).
* :math:`\mathrm{CVaR}_\alpha` (= Expected Shortfall) via Rockafellar-Uryasev:

  .. math:: \mathrm{CVaR}_\alpha = \min_\eta\ \eta + \frac{1}{(1-\alpha)N}\sum_s (L_s-\eta)^+

  whose minimum is attained at :math:`\eta=\mathrm{VaR}_\alpha`. This formula
  is exact for discrete distributions with ties / atoms at the quantile (it
  splits the probability mass of the atom correctly), unlike "mean of losses
  >= VaR", which is biased upward when there are ties at VaR.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def var(losses: np.ndarray, alpha: float) -> float:
    x = np.sort(np.asarray(losses, float))
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    k = int(np.ceil(alpha * len(x))) - 1
    return float(x[max(k, 0)])


def cvar(losses: np.ndarray, alpha: float) -> float:
    x = np.asarray(losses, float)
    v = var(x, alpha)
    return float(v + np.maximum(x - v, 0.0).sum() / ((1 - alpha) * len(x)))


def cvar_ru_objective(losses: np.ndarray, eta: float, alpha: float) -> float:
    x = np.asarray(losses, float)
    return float(eta + np.maximum(x - eta, 0.0).sum() / ((1 - alpha) * len(x)))


def tail_count(n: int, alpha: float) -> float:
    return (1 - alpha) * n


def bootstrap_ci(x: np.ndarray, stat, n_boot: int = 1000, level: float = 0.95, seed: int = 0,
                 block: int | None = None) -> tuple[float, float]:
    """Percentile bootstrap CI. ``block`` > 1 uses a moving-block bootstrap for
    dependent data (time series); i.i.d. Monte Carlo scenarios use block=None."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    n = len(x)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        if block and block > 1:
            starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
            idx = (starts[:, None] + np.arange(block)[None]).ravel()[:n]
        else:
            idx = rng.integers(0, n, n)
        vals[b] = stat(x[idx])
    a = (1 - level) / 2
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))


def mean_se(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, float)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def prob_se(p: float, n: int) -> float:
    return float(np.sqrt(max(p * (1 - p), 0.0) / n)) if n > 0 else float("nan")


def cvar_se(losses: np.ndarray, alpha: float) -> float:
    """Asymptotic standard error of the CVaR estimator (influence-function form):
    Var[ VaR + (L - VaR)^+ / (1 - alpha) ] / N."""
    x = np.asarray(losses, float)
    v = var(x, alpha)
    psi = v + np.maximum(x - v, 0) / (1 - alpha)
    return float(psi.std(ddof=1) / np.sqrt(len(x)))


@dataclass
class CrisisDefinition:
    """A scenario is a systemic crisis if ANY enabled criterion holds."""

    min_defaults: int | None = 2
    equity_destruction_share: float | None = 0.30  # aggregate equity destroyed / initial equity
    defaulted_asset_share: float | None = 0.20  # assets of defaulted banks / system assets
    capital_shortfall: float | None = None  # CAD bn shortfall vs. threshold ratio
    shortfall_ratio: float = 0.04

    def indicator(self, res, total_assets0: np.ndarray) -> np.ndarray:
        S = res.default.shape[0]
        crit = np.zeros(S, bool)
        if self.min_defaults is not None:
            crit |= res.default.sum(1) >= self.min_defaults
        if self.equity_destruction_share is not None:
            crit |= res.equity_destruction / res.equity0.sum(1) >= self.equity_destruction_share
        if self.defaulted_asset_share is not None:
            crit |= (res.default * total_assets0[None]).sum(1) / total_assets0.sum() >= self.defaulted_asset_share
        if self.capital_shortfall is not None:
            crit |= capital_shortfall(res, self.shortfall_ratio) >= self.capital_shortfall
        return crit


def tail_amplification(res, alpha: float = 0.95) -> float:
    """Contagion amplification in the tail: mean systemic loss / mean direct shock loss over
    scenarios with systemic loss >= VaR_alpha. (Unconditional means are uninformative
    because the zero-drift shock has mean ~0.) = 1 + (fire-sale + default costs)/shock."""
    L = res.systemic_loss
    tail = L >= var(L, alpha)
    sh = res.shock_loss[tail].mean()
    return float(L[tail].mean() / sh) if sh > 0 else float("nan")


def capital_shortfall(res, ratio: float) -> np.ndarray:
    """System capital shortfall: sum_i max(0, ratio * TA_i - E_i^+) (CAD bn)."""
    return np.maximum(ratio * res.total_assets_final - res.equity_plus, 0.0).sum(1)


def cet1_breach(res, cet1: np.ndarray, rwa: np.ndarray, threshold: float) -> np.ndarray:
    """CET1 ratio after losses < threshold, ASSUMING equity losses reduce CET1 one-for-one
    and RWA is unchanged (labelled approximation; RWA would also move)."""
    loss = res.equity0 - res.equity_plus
    return (cet1[None] - loss) / rwa[None] < threshold


def conditional_default_matrix(default: np.ndarray) -> np.ndarray:
    """P(i defaults | j defaults); NaN where P(j defaults) = 0 (undefined, not zero)."""
    D = default.astype(float)
    joint = D.T @ D / len(D)
    pj = D.mean(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(pj[None, :] > 0, joint / pj[None, :], np.nan)


def marginal_expected_shortfall(bank_loss: np.ndarray, sys_loss: np.ndarray, alpha: float = 0.95) -> np.ndarray:
    """MES_i = E[loss_i | system loss >= VaR_alpha(system)] (Acharya et al. 2017)."""
    v = var(sys_loss, alpha)
    tail = sys_loss >= v
    return bank_loss[tail].mean(0) if tail.any() else np.full(bank_loss.shape[1], np.nan)


def covar(bank_loss: np.ndarray, sys_loss: np.ndarray, q: float = 0.95) -> pd.DataFrame:
    """Simulation CoVaR with the Girardi-Ergun (2013) conditioning {loss_i >= VaR_q(loss_i)}
    and Delta-CoVaR relative to the median state {loss_i in [q45, q55]}. (Adrian-Brunnermeier
    condition on equality, typically estimated by quantile regression; the inequality
    conditioning is the standard simulation analogue. Documented in METHODOLOGY.md §10.4.)"""
    rows = []
    for i in range(bank_loss.shape[1]):
        li = bank_loss[:, i]
        vi = var(li, q)
        distress = li >= vi
        lo, hi = np.quantile(li, [0.45, 0.55])
        median = (li >= lo) & (li <= hi)
        cv = var(sys_loss[distress], q) if distress.sum() >= 20 else np.nan
        cm = var(sys_loss[median], q) if median.sum() >= 20 else np.nan
        rows.append({"CoVaR": cv, "CoVaR_median": cm, "DeltaCoVaR": cv - cm, "n_distress": int(distress.sum())})
    return pd.DataFrame(rows)


def summarize(res, total_assets0: np.ndarray, names: list[str], crisis: CrisisDefinition | None = None,
              alphas=(0.95, 0.99, 0.995), loss: str = "systemic") -> dict:
    """Headline metrics with Monte Carlo standard errors. Every metric is
    conditional on the model assumptions (MC error only)."""
    crisis = crisis or CrisisDefinition()
    L = getattr(res, f"{loss}_loss") if loss != "external" else res.external_creditor_loss
    N = len(L)
    cr = crisis.indicator(res, total_assets0)
    out = {
        "n_scenarios": N,
        "n_nonconverged": int((~res.converged).sum()),
        "expected_loss": mean_se(L)[0],
        "expected_loss_se": mean_se(L)[1],
        "crisis_prob": float(cr.mean()),
        "crisis_prob_se": prob_se(float(cr.mean()), N),
        "expected_defaults": float(res.n_defaults.mean()),
        "prob_any_default": float((res.n_defaults > 0).mean()),
        "max_defaults": int(res.n_defaults.max()),
        "expected_contagion_defaults": float(res.contagion_default.sum(1).mean()),
        "expected_shock_loss": float(res.shock_loss.mean()),
        "expected_fire_sale_loss": float(res.fire_sale_loss.mean()),
        "expected_default_costs": float(res.default_costs.mean()),
        "expected_external_creditor_loss": float(res.external_creditor_loss.mean()),
        "expected_interbank_loss_transfer": float(res.interbank_loss.mean()),
        "tail_amplification_ratio_95": tail_amplification(res, 0.95),
        "mean_rounds": float(res.rounds.mean()),
        "max_rounds": int(res.rounds.max()),
        "pd": dict(zip(names, res.default.mean(0).round(6).tolist(), strict=True)),
    }
    for a in alphas:
        tag = f"{a * 100:g}"
        out[f"VaR_{tag}"] = var(L, a)
        out[f"CVaR_{tag}"] = cvar(L, a)
        out[f"CVaR_{tag}_se"] = cvar_se(L, a)
        out[f"tail_obs_{tag}"] = tail_count(N, a)
        out[f"tail_reliable_{tag}"] = bool(tail_count(N, a) >= 50)
    return out
