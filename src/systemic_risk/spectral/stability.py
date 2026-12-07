r"""Spectral stability of capital-adjusted exposure networks.

Capital-adjusted exposure matrix (METHODOLOGY.md §4):

.. math::  M_{ij} = \frac{L_{ji}}{E_i} \qquad\text{(exposure of i to j, per unit of i's equity)}

Linear distress propagation. Let :math:`h_j(t)\in[0,1]` be the relative equity
loss of bank j. If a creditor's claim on j loses the fraction :math:`h_j` of its
value, bank i's relative equity loss is :math:`\sum_j L_{ji}h_j/E_i = (Mh)_i`:

.. math::  h(t+1) = M\,h(t).

For this LINEAR model :math:`h(t) = M^t h(0)`; :math:`\rho(M)<1` implies
:math:`h(t)\to 0` for every initial condition (Gelfand: :math:`\|M^t\|^{1/t}\to\rho`),
:math:`\rho(M)>1` permits geometric amplification along the Perron vector, and
:math:`\rho(M)=1` is the boundary case requiring the Jordan structure. These
statements concern the linear map only: the nonlinear engine has caps,
default costs and fire sales, so :math:`\rho<1` is NOT a no-crisis guarantee
(research question 9). A recovery-adjusted variant uses :math:`(1-R)M`.

Eigenvalue sensitivity. For a simple eigenvalue :math:`\lambda` with right
eigenvector :math:`v` and left eigenvector :math:`u` (:math:`u^H M=\lambda u^H`),

.. math::  \frac{\partial\lambda}{\partial\theta}=\frac{u^H(\partial M/\partial\theta)v}{u^Hv}.

Because M is entrywise non-negative, Perron-Frobenius gives a real dominant
eigenvalue :math:`\rho(M)` with non-negative u, v; if M is irreducible
(strongly connected network) the Perron root is simple and u, v > 0, so the
derivative exists. Closed forms used here:

* w.r.t. exposure :math:`L_{ji}` (enters only :math:`M_{ij}=L_{ji}/E_i`):
  :math:`\partial\rho/\partial L_{ji} = u_i v_j / (E_i\,u^\top v)`.
* w.r.t. equity :math:`E_k` (scales row k): :math:`\partial M/\partial E_k = -e_k e_k^\top M/E_k`,
  so :math:`\partial\rho/\partial E_k = -u_k (Mv)_k/(E_k u^\top v) = -\rho\,u_k v_k/(E_k u^\top v)`.

The latter is the marginal reduction of the spectral radius per CAD of
additional capital at bank k - the basis of the "spectral-sensitivity"
allocation rule. Analytic derivatives are verified against finite
differences in the test suite.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd
from scipy import linalg


def exposure_matrix(L: np.ndarray, equity: np.ndarray, recovery: float = 0.0) -> np.ndarray:
    E = np.asarray(equity, float)
    if np.any(E <= 0):
        raise ValueError("capital-adjusted exposure matrix requires strictly positive equity")
    return (1.0 - recovery) * np.asarray(L, float).T / E[:, None]


def spectral_radius(M: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(M)))) if M.size else 0.0


@dataclass
class PerronResult:
    rho: float
    right: np.ndarray  # v, normalised to sum 1 (non-negative)
    left: np.ndarray  # u, normalised to sum 1
    simple: bool  # algebraic multiplicity 1 (numerical check)
    irreducible: bool
    gap: float  # rho - |second largest eigenvalue|


def perron(M: np.ndarray) -> PerronResult:
    w, vl, vr = linalg.eig(M, left=True, right=True)
    k = int(np.argmax(np.abs(w)))
    rho = float(np.abs(w[k]))
    v = np.real(vr[:, k])
    u = np.real(vl[:, k])
    v = v / v.sum() if abs(v.sum()) > 0 else v
    u = u / u.sum() if abs(u.sum()) > 0 else u
    mods = np.sort(np.abs(w))[::-1]
    simple = bool(np.sum(np.abs(w - w[k]) < 1e-8 * max(1, rho)) == 1)
    G = nx.from_numpy_array((M > 0).astype(int), create_using=nx.DiGraph)
    irreducible = nx.is_strongly_connected(G) if len(M) else False
    return PerronResult(rho, v, u, simple, irreducible, float(mods[0] - (mods[1] if len(mods) > 1 else 0)))


def sensitivity_to_equity(L: np.ndarray, equity: np.ndarray, recovery: float = 0.0) -> np.ndarray:
    """d rho / d E_k for every bank k (analytic; requires a simple Perron root)."""
    M = exposure_matrix(L, equity, recovery)
    pr = perron(M)
    if not pr.simple:
        raise ValueError("Perron root not simple - derivative undefined (repeated eigenvalue)")
    uv = float(pr.left @ pr.right)
    if abs(uv) < 1e-14:
        raise ValueError("u^T v ~ 0: eigenvalue ill-conditioned / reducible structure")
    return -pr.rho * pr.left * pr.right / (np.asarray(equity) * uv)


def sensitivity_to_exposure(L: np.ndarray, equity: np.ndarray, recovery: float = 0.0) -> np.ndarray:
    """Matrix D with D[j, i] = d rho / d L[j, i] (analytic, same orientation as L)."""
    M = exposure_matrix(L, equity, recovery)
    pr = perron(M)
    uv = float(pr.left @ pr.right)
    # d rho / d L_ji = (1-R) u_i v_j / (E_i u.v)
    D = (1.0 - recovery) * np.outer(pr.right, pr.left / np.asarray(equity)) / uv
    np.fill_diagonal(D, 0.0)
    return D


def finite_difference_equity(L: np.ndarray, equity: np.ndarray, h: float = 1e-6, recovery: float = 0.0) -> np.ndarray:
    E = np.asarray(equity, float)
    g = np.zeros_like(E)
    for k in range(len(E)):
        Ep, Em = E.copy(), E.copy()
        Ep[k] += h * E[k]
        Em[k] -= h * E[k]
        g[k] = (spectral_radius(exposure_matrix(L, Ep, recovery)) - spectral_radius(exposure_matrix(L, Em, recovery))) / (2 * h * E[k])
    return g


def transient_growth(M: np.ndarray, t_max: int = 30) -> pd.DataFrame:
    """||M^t||_2 for t = 0..t_max. For non-normal M, ||M^t|| can exceed rho^t by a
    large factor before decaying (transient amplification)."""
    rows = []
    P = np.eye(len(M))
    rho = spectral_radius(M)
    for t in range(t_max + 1):
        rows.append({"t": t, "norm": float(np.linalg.norm(P, 2)), "rho_t": rho**t})
        P = P @ M
    return pd.DataFrame(rows)


def nonnormality(M: np.ndarray) -> dict:
    """Departure from normality and related bounds."""
    s = np.linalg.svd(M, compute_uv=False)
    w = np.linalg.eigvals(M)
    henrici = float(np.sqrt(max(0.0, np.linalg.norm(M, "fro") ** 2 - np.sum(np.abs(w) ** 2))) / max(np.linalg.norm(M, "fro"), 1e-300))
    # numerical abscissa of the symmetric part: governs initial growth of continuous analogue
    num_abscissa = float(np.max(np.linalg.eigvalsh((M + M.T) / 2)))
    tg = transient_growth(M, 50)
    return {
        "spectral_radius": spectral_radius(M),
        "spectral_norm": float(s[0]),
        "min_singular_value": float(s[-1]),
        "frobenius_norm": float(np.linalg.norm(M, "fro")),
        "inf_norm_max_row_sum": float(np.abs(M).sum(1).max()),
        "one_norm_max_col_sum": float(np.abs(M).sum(0).max()),
        "henrici_departure": henrici,
        "numerical_abscissa": num_abscissa,
        "max_transient_norm": float(tg["norm"].max()),
        "argmax_transient_t": int(tg["norm"].idxmax()),
        "is_normal": bool(np.allclose(M @ M.T, M.T @ M)),
    }


def linear_propagation(M: np.ndarray, h0: np.ndarray, t_max: int = 50, cap: bool = False) -> np.ndarray:
    """h(t+1) = M h(t) (optionally capped at 1). Returns path (t_max+1, n)."""
    H = [np.asarray(h0, float)]
    for _ in range(t_max):
        nxt = M @ H[-1]
        H.append(np.minimum(nxt, 1.0) if cap else nxt)
    return np.array(H)


def spectral_report(L: np.ndarray, equity: np.ndarray, names: list[str], recovery: float = 0.0) -> pd.DataFrame:
    M = exposure_matrix(L, equity, recovery)
    pr = perron(M)
    out = pd.DataFrame(index=names)
    out["vulnerability_right_v"] = pr.right  # exposed to vulnerable banks
    out["impact_left_u"] = pr.left  # banks important creditors are exposed to
    out["row_sum_exposure_to_equity"] = M.sum(1)
    try:
        out["d_rho_d_equity"] = sensitivity_to_equity(L, equity, recovery)
        out["d_rho_per_cad_bn"] = -out["d_rho_d_equity"]
    except ValueError:
        out["d_rho_d_equity"] = np.nan
    return out
