r"""DebtRank: continuous distress propagation without formal default.

Two documented variants (METHODOLOGY.md §6):

1. **Original DebtRank** (Battiston, Puliga, Kaushik, Tasca & Caldarelli 2012).
   Impact matrix :math:`W_{ij} = \min(1, L_{ji}/E_i)` (impact of j's distress on
   i via i's claim on j). Node states: Undistressed, Distressed, Inactive.

   .. math::  h_i(t) = \min\Big(1,\ h_i(t-1) + \sum_{j\in D(t-1)} W_{ij} h_j(t-1)\Big)

   A distressed node propagates ONCE and then becomes inactive - this rule
   prevents repeated counting of the same transmission along cycles.

2. **Linear / differential DebtRank** (Bardoscia, Battiston, Caccioli &
   Caldarelli 2015): only NEW distress is propagated,

   .. math::  h_i(t+1) = \min\Big(1,\ h_i(t) + \sum_j \Lambda_{ij}[h_j(t)-h_j(t-1)]\Big),
       \quad \Lambda_{ij} = (1-R) L_{ji}/E_i = (1-R) M_{ij}.

   Without the cap this is exactly the linear model of
   :mod:`systemic_risk.spectral.stability`, so :math:`\rho(\Lambda)` governs
   amplification. Increments, not levels, are transmitted, so nothing is
   double counted.

DebtRank of a shock: :math:`DR = \sum_i v_i h_i(T) - \sum_i v_i h_i(1)` with
economic weights :math:`v_i` (equity shares by default), i.e. distress caused
by contagion beyond the initial shock. This is a MARKET-VALUE / distress
measure; it is not a realised credit loss.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DebtRankResult:
    h: np.ndarray  # final relative equity losses
    path: np.ndarray  # (T+1, n)
    debtrank: float  # induced distress (beyond initial shock), weighted
    total_distress: float  # including initial shock
    rounds: int


def _weights(equity: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
    v = np.asarray(equity if weights is None else weights, float)
    return v / v.sum()


def debtrank_original(L: np.ndarray, equity: np.ndarray, h0: np.ndarray, weights: np.ndarray | None = None,
                      max_rounds: int = 200) -> DebtRankResult:
    E = np.asarray(equity, float)
    W = np.minimum(1.0, np.asarray(L, float).T / E[:, None])
    h = np.asarray(h0, float).copy()
    state = np.where(h > 0, 1, 0)  # 0 = U, 1 = D, 2 = I
    path = [h.copy()]
    t = 0
    for t in range(1, max_rounds + 1):
        D = state == 1
        if not D.any():
            break
        h_new = np.minimum(1.0, h + W[:, D] @ h[D])
        state[D] = 2
        state[(h_new > 0) & (state == 0)] = 1
        h = h_new
        path.append(h.copy())
    v = _weights(E, weights)
    return DebtRankResult(h, np.array(path), float(v @ h - v @ h0), float(v @ h), t)


def debtrank_linear(L: np.ndarray, equity: np.ndarray, h0: np.ndarray, recovery: float = 0.0,
                    weights: np.ndarray | None = None, max_rounds: int = 1000, tol: float = 1e-12) -> DebtRankResult:
    E = np.asarray(equity, float)
    Lam = (1 - recovery) * np.asarray(L, float).T / E[:, None]
    h_prev = np.zeros_like(E)
    h = np.minimum(1.0, np.asarray(h0, float).copy())
    path = [h.copy()]
    t = 0
    for t in range(1, max_rounds + 1):
        h_new = np.minimum(1.0, h + Lam @ (h - h_prev))
        h_prev, h = h, h_new
        path.append(h.copy())
        if np.max(np.abs(h - h_prev)) < tol:
            break
    v = _weights(E, weights)
    return DebtRankResult(h, np.array(path), float(v @ h - v @ np.minimum(1, h0)), float(v @ h), t)


def debtrank_ranking(L: np.ndarray, equity: np.ndarray, names: list[str], variant: str = "original",
                     shock: float = 1.0, weights: np.ndarray | None = None) -> dict[str, float]:
    """DebtRank of each institution: distress induced when it alone loses ``shock`` of equity."""
    n = len(equity)
    out = {}
    for i in range(n):
        h0 = np.zeros(n)
        h0[i] = shock
        f = debtrank_original if variant == "original" else debtrank_linear
        out[names[i]] = f(L, equity, h0, weights=weights).debtrank
    return out
