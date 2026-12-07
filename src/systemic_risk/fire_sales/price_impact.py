r"""Inverse demand (price-impact) functions.

Price of marketable asset ``k`` after cumulative liquidation :math:`Q_k`
(units = CAD bn at the initial price), relative to its post-shock level
:math:`P_k^{s}`:

* exponential (baseline, Cifuentes-Ferrucci-Shin 2005; Cont-Schaanning 2017):
  :math:`P_k = P^s_k\,e^{-\lambda_k Q_k}` - never negative.
* linear: :math:`P_k = P^s_k\max(0, 1-\lambda_k Q_k)` - same slope at Q = 0.
* square-root ("power", exponent 1/2; empirical market-impact literature):
  :math:`P_k = P^s_k\max(0, 1-\lambda_k\sqrt{Q^\star Q_k})`, with
  :math:`Q^\star` = 100 CAD bn so that impact at Q = 100 equals the linear case.

All three agree at :math:`Q_k = 0` and at :math:`Q_k = 100` to first order and
are used for sensitivity analysis. :math:`\lambda_k` has units 1 / CAD bn.
"""

from __future__ import annotations

import numpy as np

Q_REF = 100.0  # CAD bn reference volume for the square-root law


def price_factor(Q: np.ndarray, lam: np.ndarray, kind: str = "exp") -> np.ndarray:
    Q = np.maximum(np.asarray(Q, float), 0.0)
    lam = np.asarray(lam, float)
    if kind == "exp":
        return np.exp(-lam * Q)
    if kind == "linear":
        return np.maximum(0.0, 1.0 - lam * Q)
    if kind in ("sqrt", "power"):
        return np.maximum(0.0, 1.0 - lam * np.sqrt(Q_REF * Q))
    raise ValueError(f"unknown price impact kind {kind!r}")
