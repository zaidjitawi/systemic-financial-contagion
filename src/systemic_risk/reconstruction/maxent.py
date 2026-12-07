r"""Network reconstruction from aggregate interbank positions.

Problem. Observe row totals :math:`r_i = \sum_j L_{ij}` (interbank liabilities)
and column totals :math:`c_j = \sum_i L_{ij}` (interbank assets). Find
:math:`L \ge 0` with :math:`L_{ii} = 0` (no self-lending) and the given marginals.

Maximum entropy / minimum relative entropy. Among feasible matrices choose

.. math::

    \min_{L \ge 0} \sum_{(i,j)\in\Omega} L_{ij}\log\frac{L_{ij}}{Q_{ij}} - L_{ij} + Q_{ij}
    \quad\text{s.t.}\quad L\mathbf 1 = r,\ \mathbf 1^\top L = c,\ L_{ij}=0\ \forall (i,j)\notin\Omega

where :math:`\Omega` is the admissible support (off-diagonal by default) and
:math:`Q` a prior. With :math:`Q_{ij} \propto r_i c_j` this is the classical
maximum-entropy (Upper & Worms 2004) estimate; the solution has the form
:math:`L_{ij} = a_i Q_{ij} b_j` and is computed by iterative proportional
fitting (RAS / Sinkhorn). IPF converges to the unique minimiser whenever the
problem is feasible with a solution that has the same support as Q
(Csiszar 1975); if the problem is feasible only on a smaller support,
convergence is slow and the limit has additional zeros; if infeasible, IPF
does not converge. We therefore TEST FEASIBILITY FIRST with a linear program.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


class InfeasibleMarginals(ValueError):
    pass


@dataclass
class ReconstructionResult:
    L: np.ndarray
    converged: bool
    iterations: int
    max_marginal_error: float
    method: str
    density: float

    def check(self, r: np.ndarray, c: np.ndarray, atol: float = 1e-6) -> None:
        if np.any(self.L < -1e-12):
            raise AssertionError("negative exposures")
        if np.any(np.abs(np.diag(self.L)) > 1e-12):
            raise AssertionError("non-zero diagonal")
        scale = max(1.0, float(np.max(r)))
        if np.max(np.abs(self.L.sum(1) - r)) > atol * scale or np.max(np.abs(self.L.sum(0) - c)) > atol * scale:
            raise AssertionError("marginals not satisfied")


def default_mask(n: int) -> np.ndarray:
    return ~np.eye(n, dtype=bool)


def feasibility(r: np.ndarray, c: np.ndarray, mask: np.ndarray | None = None, rtol: float = 1e-9) -> tuple[bool, str]:
    """Is there L >= 0 supported on ``mask`` with row sums r and column sums c?

    Solved as an LP (transportation problem). Returns (feasible, reason).
    """
    r = np.asarray(r, float)
    c = np.asarray(c, float)
    n = len(r)
    mask = default_mask(n) if mask is None else mask.astype(bool)
    if np.any(r < 0) or np.any(c < 0):
        return False, "negative marginal"
    if abs(r.sum() - c.sum()) > rtol * max(1.0, r.sum()):
        return False, f"total liabilities {r.sum():.6g} != total assets {c.sum():.6g}"
    # necessary conditions for zero-diagonal case (quick diagnostics)
    for i in range(n):
        if r[i] > (c * mask[i]).sum() * (1 + rtol) + 1e-12:
            return False, f"row {i} total exceeds admissible column capacity"
        if c[i] > (r * mask[:, i]).sum() * (1 + rtol) + 1e-12:
            return False, f"column {i} total exceeds admissible row capacity"
    idx = np.argwhere(mask)
    m = len(idx)
    A = np.zeros((2 * n, m))
    A[idx[:, 0], np.arange(m)] = 1.0
    A[n + idx[:, 1], np.arange(m)] = 1.0
    res = linprog(np.zeros(m), A_eq=A, b_eq=np.concatenate([r, c]), bounds=(0, None), method="highs")
    return (res.status == 0), ("feasible" if res.status == 0 else f"LP: {res.message}")


def ipf(
    r: np.ndarray,
    c: np.ndarray,
    prior: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    tol: float = 1e-10,
    max_iter: int = 20_000,
    check_feasible: bool = True,
) -> ReconstructionResult:
    """Iterative proportional fitting (RAS) of ``prior`` to marginals (r, c) on ``mask``."""
    r = np.asarray(r, float)
    c = np.asarray(c, float)
    n = len(r)
    mask = default_mask(n) if mask is None else mask.astype(bool)
    if check_feasible:
        ok, why = feasibility(r, c, mask)
        if not ok:
            raise InfeasibleMarginals(why)
    Q = np.outer(r, c) if prior is None else np.asarray(prior, float).copy()
    if np.any(Q < 0):
        raise ValueError("prior must be non-negative")
    X = np.where(mask, Q, 0.0)
    # rows/cols with zero target are zeroed; remaining support must be non-empty
    X[r == 0, :] = 0.0
    X[:, c == 0] = 0.0
    scale = max(1.0, float(r.max(initial=0)))
    err = np.inf
    it = 0
    for it in range(1, max_iter + 1):
        rs = X.sum(1)
        X *= np.divide(r, rs, out=np.zeros_like(r), where=rs > 0)[:, None]
        cs = X.sum(0)
        X *= np.divide(c, cs, out=np.zeros_like(c), where=cs > 0)[None, :]
        err = max(np.max(np.abs(X.sum(1) - r)), np.max(np.abs(X.sum(0) - c))) / scale
        if err < tol:
            break
    density = float((X > 1e-12 * scale).sum() / max(1, mask.sum()))
    return ReconstructionResult(L=X, converged=err < tol, iterations=it, max_marginal_error=float(err * scale),
                                method="ipf", density=density)


def max_entropy(r: np.ndarray, c: np.ndarray, **kw) -> ReconstructionResult:
    """Maximum-entropy reconstruction with zero diagonal (prior Q = r c^T)."""
    res = ipf(r, c, prior=None, **kw)
    res.method = "maxent"
    return res


def entropy(L: np.ndarray) -> float:
    """Shannon entropy of normalised exposures  -sum x log x, x = L / sum(L)."""
    x = L[L > 0] / L.sum()
    return float(-(x * np.log(x)).sum())


def minimum_density(r: np.ndarray, c: np.ndarray, rng: np.random.Generator | None = None) -> ReconstructionResult:
    """Sparse reconstruction via a VERTEX of the transportation polytope.

    Anand, Craig & von Peter (2015) argue that real interbank networks are sparse,
    while maximum entropy spreads exposures over every admissible link. A basic
    feasible solution of the LP {L >= 0, L 1 = r, 1'L = c, L_ii = 0} has at most
    rank(constraints) <= 2n - 1 non-zero entries, so solving the LP with a simplex
    method returns a feasible network with at most 2n - 1 links (versus n(n-1)
    for maxent). With a random cost vector (``rng``) different sparse vertices are
    obtained. This guarantees sparsity but is NOT the exact minimum-density
    solution (an NP-hard cardinality problem) - documented as a heuristic.
    """
    r = np.asarray(r, float)
    c = np.asarray(c, float)
    n = len(r)
    ok, why = feasibility(r, c)
    if not ok:
        raise InfeasibleMarginals(why)
    mask = default_mask(n)
    idx = np.argwhere(mask)
    m = len(idx)
    A = np.zeros((2 * n, m))
    A[idx[:, 0], np.arange(m)] = 1.0
    A[n + idx[:, 1], np.arange(m)] = 1.0
    cost = rng.random(m) if rng is not None else np.ones(m)
    res = linprog(cost, A_eq=A, b_eq=np.concatenate([r, c]), bounds=(0, None), method="highs-ds")
    if res.status != 0:
        raise InfeasibleMarginals(res.message)
    L = np.zeros((n, n))
    L[idx[:, 0], idx[:, 1]] = np.where(res.x > 1e-12 * max(1, r.max()), res.x, 0.0)
    # tiny clean-up so marginals hold to machine precision
    fit = ipf(r, c, prior=L + 0.0, mask=L > 0, check_feasible=False) if (L > 0).any() else None
    if fit is not None and fit.converged:
        L = fit.L
    return ReconstructionResult(L=L, converged=True, iterations=int(res.nit), max_marginal_error=float(
        max(np.abs(L.sum(1) - r).max(), np.abs(L.sum(0) - c).max())), method="min_density",
        density=float((L > 0).sum() / (n * (n - 1))))
