r"""Eisenberg-Noe (2001) clearing with optional Rogers-Veraart (2013) default costs.

Notation (METHODOLOGY.md §5):

* :math:`\bar p_i = \sum_j L_{ij} + \ell^{ext}_i` - total nominal liabilities,
  including obligations to the outside (external) sector.
* :math:`\Pi_{ij} = L_{ij}/\bar p_i` (0 if :math:`\bar p_i=0`). Rows of
  :math:`\Pi` sum to :math:`1 - \ell^{ext}_i/\bar p_i \le 1`; the remainder is
  owed to external creditors, who rank pari passu with interbank creditors.
* :math:`x_i \ge 0` - value of external assets available for clearing.

Eisenberg-Noe clearing vector: :math:`p^* = \min(\bar p, x + \Pi^\top p^*)`.

Rogers-Veraart extension: a defaulting bank (one that cannot pay in full)
realises only a fraction :math:`\alpha` of external assets and :math:`\beta`
of interbank receivables:

.. math::

    p_i = \bar p_i \;\text{ if }\; x_i + (\Pi^\top p)_i \ge \bar p_i,\quad
    p_i = \alpha x_i + \beta(\Pi^\top p)_i \;\text{ otherwise.}

With :math:`\alpha=\beta=1` this is exactly Eisenberg-Noe.

Algorithms
----------
* :func:`clear` - greatest clearing vector via the default-set ("fictitious
  default") algorithm of Eisenberg-Noe / Rogers-Veraart: start from "nobody
  defaults", solve the linear system implied by the current default set,
  update the default set, repeat. The default set grows monotonically, so the
  algorithm terminates in at most n iterations and returns the GREATEST
  clearing vector. Vectorised over a batch of scenarios.
* :func:`clear_picard` - monotone fixed-point (Picard) iteration from
  :math:`\bar p`; converges downward to the greatest clearing vector (Tarski).
* :func:`clear_lp` - EN clearing vector as the solution of the LP
  :math:`\max \mathbf 1^\top p` s.t. :math:`p\le\bar p,\ p\le x+\Pi^\top p,\ p\ge0`
  (independent verification; valid only for alpha=beta=1).

Uniqueness: EN show the clearing vector is unique if every strongly connected
component of the liability graph has an outside "sink" with positive equity
or outside liabilities ("regular" financial system). With outside
liabilities > 0 for every bank, the restriction of :math:`\Pi^\top` to any set
of banks has spectral radius < 1 and the clearing vector is unique. With
default costs (alpha, beta < 1) multiple clearing vectors can exist; we always
report the GREATEST one (documented equilibrium-selection rule).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ClearingResult:
    p: np.ndarray  # clearing payments, shape (..., n)
    default: np.ndarray  # bool, p < p_bar (insolvency / payment default)
    iterations: int
    residual: float  # max |p - Phi(p)|
    converged: bool
    method: str

    def recovery_rate(self, p_bar: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(p_bar > 0, self.p / p_bar, 1.0)


def relative_liabilities(L: np.ndarray, p_bar: np.ndarray) -> np.ndarray:
    """Pi[i, j] = L[i, j] / p_bar[i]; zero rows where p_bar[i] == 0 (safe division)."""
    L = np.asarray(L, float)
    p_bar = np.asarray(p_bar, float)
    out = np.zeros_like(L)
    pos = p_bar > 0
    out[pos] = L[pos] / p_bar[pos, None]
    return out


def _inflow(p: np.ndarray, Pi: np.ndarray) -> np.ndarray:
    """(Pi^T p)_i = sum_j Pi[j, i] p_j for a common Pi (n, n) or batched Pi (S, n, n)."""
    if Pi.ndim == 3:
        return np.einsum("sj,sji->si", np.atleast_2d(p), Pi)
    return p @ Pi


def clearing_map(p: np.ndarray, x: np.ndarray, Pi: np.ndarray, p_bar: np.ndarray, alpha: float = 1.0,
                 beta: float = 1.0) -> np.ndarray:
    """Phi(p): the RV/EN clearing operator. Works on batches (..., n)."""
    inflow = _inflow(p, Pi)
    solvent = x + inflow >= p_bar - 1e-12
    return np.where(solvent, p_bar, np.minimum(p_bar, np.maximum(alpha * x + beta * inflow, 0.0)))


def clear(
    x: np.ndarray,
    Pi: np.ndarray,
    p_bar: np.ndarray,
    alpha: float = 1.0,
    beta: float = 1.0,
    tol: float = 1e-10,
) -> ClearingResult:
    """Greatest clearing vector via the default-set algorithm (batched, reduced systems).

    Parameters
    ----------
    x : (S, n) or (n,) external asset values (non-negative).
    Pi : (n, n) relative liabilities matrix, or (S, n, n) scenario-specific matrices.
    p_bar : (n,) or (S, n) nominal liabilities.

    Given a default set D, non-defaulted banks pay p_bar and defaulted banks solve
    the REDUCED |D| x |D| system  p_D = alpha x_D + beta (Pi^T p)_D, i.e.
    (I - beta Pi_DD^T) p_D = alpha x_D + beta (Pi^T [(1-d) p_bar])_D.
    Scenarios are grouped by |D| so the reduced systems are solved in batches, and
    only scenarios whose default set changed are re-solved. Mathematically identical
    to :func:`clear_dense_reference` (verified in tests to ~1e-10).
    """
    x = np.asarray(x, float)
    single = x.ndim == 1
    X = np.atleast_2d(x)
    S, n = X.shape
    PB = np.broadcast_to(np.asarray(p_bar, float), (S, n)).copy()
    if np.any(X < -1e-12):
        raise ValueError("external asset values must be non-negative")
    alpha_arr = np.asarray(alpha, float)
    if not (np.all((alpha_arr >= 0) & (alpha_arr <= 1)) and 0 <= beta <= 1):
        raise ValueError("alpha and beta must lie in [0, 1]")
    # alpha may be a scalar or an array broadcastable to (S, n) (bank-specific realisation rates)
    AL = np.broadcast_to(alpha_arr, (S, n)) if alpha_arr.ndim else None
    batched = Pi.ndim == 3
    p = PB.copy()
    D = np.zeros((S, n), bool)
    it = 0
    for it in range(1, n + 2):
        inflow = _inflow(p, Pi)
        D_new = X + inflow < PB - tol * np.maximum(1.0, PB)
        D_new |= D  # default set is monotone (greatest clearing vector)
        changed = np.where((D_new != D).any(axis=1))[0]
        if it > 1 and changed.size == 0:
            break
        D = D_new
        if changed.size == 0:
            continue
        p[changed] = PB[changed]
        k_all = D[changed].sum(1)
        for k in np.unique(k_all):
            if k == 0:
                continue
            rows = changed[k_all == k]
            d = D[rows]
            idx = np.argsort(~d, axis=1, kind="stable")[:, :k]  # (r, k) defaulted node indices
            # inflow from solvent banks paying in full
            inflow_nd = _inflow(np.where(d, 0.0, PB[rows]), Pi[rows] if batched else Pi)
            a_k = alpha if AL is None else np.take_along_axis(AL[rows], idx, 1)
            b = a_k * np.take_along_axis(X[rows], idx, 1) + beta * np.take_along_axis(inflow_nd, idx, 1)
            if batched:
                sub = Pi[rows[:, None, None], idx[:, None, :], idx[:, :, None]]  # [r,a,b] = Pi[idx_b, idx_a]
            else:
                sub = Pi[idx[:, None, :], idx[:, :, None]]
            A = np.eye(k)[None] - beta * sub
            try:
                sol = np.linalg.solve(A, b[..., None])[..., 0]
            except np.linalg.LinAlgError:
                sol = np.stack([np.linalg.lstsq(A[j], b[j], rcond=None)[0] for j in range(len(rows))])
            pk = PB[rows].copy()
            np.put_along_axis(pk, idx, np.clip(sol, 0.0, np.take_along_axis(PB[rows], idx, 1)), 1)
            p[rows] = pk
    phi = clearing_map(p, X, Pi, PB, alpha if AL is None else AL, beta)
    resid = float(np.max(np.abs(p - phi))) if p.size else 0.0
    res = ClearingResult(p=p, default=p < PB - tol * np.maximum(1.0, PB), iterations=it, residual=resid,
                         converged=resid < 1e-7 * max(1.0, float(PB.max(initial=1.0))), method="default-set")
    if single:
        res.p, res.default = res.p[0], res.default[0]
    return res


def clear_dense_reference(
    x: np.ndarray,
    Pi: np.ndarray,
    p_bar: np.ndarray,
    alpha: float = 1.0,
    beta: float = 1.0,
    tol: float = 1e-10,
) -> ClearingResult:
    """REFERENCE implementation (full n x n solve for every scenario each iteration).

    Kept for verification of :func:`clear`; numerically identical but slower.
    Greatest clearing vector via the default-set algorithm (batched).

    Parameters
    ----------
    x : (S, n) or (n,) external asset values (non-negative).
    Pi : (n, n) relative liabilities matrix, or (S, n, n) scenario-specific matrices.
    p_bar : (n,) or (S, n) nominal liabilities.
    """
    x = np.asarray(x, float)
    single = x.ndim == 1
    X = np.atleast_2d(x)
    S, n = X.shape
    PB = np.broadcast_to(np.asarray(p_bar, float), (S, n)).copy()
    if np.any(X < -1e-12):
        raise ValueError("external asset values must be non-negative")
    if not (0 <= alpha <= 1 and 0 <= beta <= 1):
        raise ValueError("alpha and beta must lie in [0, 1]")
    p = PB.copy()
    D = np.zeros((S, n), bool)
    eye = np.eye(n)
    it = 0
    batched = Pi.ndim == 3
    for it in range(1, n + 2):
        inflow = _inflow(p, Pi)
        D_new = X + inflow < PB - tol * np.maximum(1.0, PB)
        D_new |= D  # default set is monotone (greatest clearing vector)
        if it > 1 and np.array_equal(D_new, D):
            break
        D = D_new
        rows = np.where(D.any(axis=1))[0]
        p = PB.copy()
        if rows.size:
            d = D[rows].astype(float)  # (r, n)
            # (I - beta * diag(d) Pi^T) p = alpha * d * x + (1 - d) * p_bar
            PiT = Pi[rows].transpose(0, 2, 1) if batched else Pi.T[None]
            A = eye[None] - beta * d[:, :, None] * PiT
            b = alpha * d * X[rows] + (1 - d) * PB[rows]
            try:
                sol = np.linalg.solve(A, b[..., None])[..., 0]
            except np.linalg.LinAlgError:
                sol = np.stack([np.linalg.lstsq(A[k], b[k], rcond=None)[0] for k in range(len(rows))])
            p[rows] = np.clip(sol, 0.0, PB[rows])
    phi = clearing_map(p, X, Pi, PB, alpha, beta)
    resid = float(np.max(np.abs(p - phi))) if p.size else 0.0
    res = ClearingResult(p=p, default=p < PB - tol * np.maximum(1.0, PB), iterations=it, residual=resid,
                         converged=resid < 1e-7 * max(1.0, float(PB.max(initial=1.0))), method="default-set")
    if single:
        res.p, res.default = res.p[0], res.default[0]
    return res


def clear_picard(
    x: np.ndarray,
    Pi: np.ndarray,
    p_bar: np.ndarray,
    alpha: float = 1.0,
    beta: float = 1.0,
    tol: float = 1e-12,
    max_iter: int = 100_000,
) -> ClearingResult:
    """Monotone Picard iteration p_{k+1} = Phi(p_k) started at p_bar (batched)."""
    x = np.asarray(x, float)
    single = x.ndim == 1
    X = np.atleast_2d(x)
    PB = np.broadcast_to(np.asarray(p_bar, float), X.shape).copy()
    p = PB.copy()
    k = 0
    delta = np.inf
    for k in range(1, max_iter + 1):
        p_new = clearing_map(p, X, Pi, PB, alpha, beta)
        delta = float(np.max(np.abs(p_new - p)))
        p = p_new
        if delta < tol:
            break
    resid = float(np.max(np.abs(p - clearing_map(p, X, Pi, PB, alpha, beta))))
    res = ClearingResult(p=p, default=p < PB - 1e-9 * np.maximum(1.0, PB), iterations=k, residual=resid,
                         converged=delta < tol, method="picard")
    if single:
        res.p, res.default = res.p[0], res.default[0]
    return res


def clear_lp(x: np.ndarray, Pi: np.ndarray, p_bar: np.ndarray) -> ClearingResult:
    """EN clearing vector via linear programming (single scenario; alpha=beta=1).

    The greatest clearing vector maximises any strictly increasing function of p
    over the feasible set {0 <= p <= p_bar, p <= x + Pi^T p} (Eisenberg-Noe Lemma 4).
    """
    from scipy.optimize import linprog

    n = len(p_bar)
    A_ub = np.eye(n) - Pi.T
    res = linprog(-np.ones(n), A_ub=A_ub, b_ub=x, bounds=list(zip(np.zeros(n), p_bar, strict=True)), method="highs")
    if not res.success:
        raise RuntimeError(f"LP clearing failed: {res.message}")
    p = np.clip(res.x, 0, p_bar)
    resid = float(np.max(np.abs(p - clearing_map(p, x, Pi, p_bar))))
    return ClearingResult(p=p, default=p < p_bar - 1e-7 * np.maximum(1, p_bar), iterations=res.nit, residual=resid,
                          converged=res.success, method="lp")


@dataclass
class ClearingOutcome:
    """Balance-sheet consequences of a clearing vector (single scenario or batch)."""

    p: np.ndarray
    default: np.ndarray
    equity: np.ndarray  # x + Pi^T p - p_bar (can be negative for defaulters under EN)
    equity_plus: np.ndarray  # shareholder value max(equity, 0)
    interbank_inflow: np.ndarray  # (Pi^T p)
    payments_to_external: np.ndarray  # p * ext_share
    external_shortfall: np.ndarray  # nominal external claims - payments to external creditors
    creditor_losses: np.ndarray  # losses suffered by each bank on its interbank claims
    default_costs: np.ndarray  # deadweight cost (1-alpha) x + (1-beta) inflow for defaulters
    recovery: np.ndarray  # p / p_bar


def outcome(x: np.ndarray, L: np.ndarray, ext_liab: np.ndarray, res: ClearingResult, alpha: float = 1.0,
            beta: float = 1.0) -> ClearingOutcome:
    x = np.asarray(x, float)
    p_bar = L.sum(1) + ext_liab
    Pi = relative_liabilities(L, p_bar)
    p = res.p
    inflow = _inflow(p, Pi) if p.ndim > 1 else p @ Pi
    eq = x + inflow - p_bar
    with np.errstate(divide="ignore", invalid="ignore"):
        ext_share = np.where(p_bar > 0, ext_liab / p_bar, 0.0)
        rec = np.where(p_bar > 0, p / p_bar, 1.0)
    pay_ext = p * ext_share
    # creditor losses on interbank claims: sum_j L[j,i] (1 - rec_j)
    cred_loss = (1 - rec) @ L if p.ndim == 1 else (1 - rec) @ L
    dc = np.where(res.default, (1 - alpha) * x + (1 - beta) * inflow, 0.0)
    return ClearingOutcome(p=p, default=res.default, equity=eq, equity_plus=np.maximum(eq, 0.0) * (~res.default),
                           interbank_inflow=inflow, payments_to_external=pay_ext,
                           external_shortfall=ext_liab - pay_ext, creditor_losses=cred_loss, default_costs=dc,
                           recovery=rec)


def is_regular(L: np.ndarray, ext_liab: np.ndarray) -> bool:
    """Sufficient condition for uniqueness of the EN clearing vector: every bank
    that is part of a strongly connected component reaches some bank with
    positive outside liabilities (no closed interbank cycle). Implemented as:
    spectral radius of Pi restricted to every SCC is < 1 (checked globally by
    rho(Pi) < 1, which holds iff every closed class leaks to the outside)."""
    p_bar = L.sum(1) + ext_liab
    Pi = relative_liabilities(L, p_bar)
    return float(np.max(np.abs(np.linalg.eigvals(Pi)))) < 1 - 1e-12 if len(L) else True


# ---------------------------------------------------------------------------
# Educational comparison: fixed-recovery default cascade (Appendix C)
# ---------------------------------------------------------------------------
@dataclass
class CascadeResult:
    defaulted: np.ndarray
    default_round: np.ndarray  # -1 if never defaulted
    equity_path: list[np.ndarray]
    rounds: int


def fixed_recovery_cascade(L: np.ndarray, equity: np.ndarray, shock: np.ndarray, recovery: float,
                           max_rounds: int = 100) -> CascadeResult:
    """Simplified sequential default cascade with EXOGENOUS fixed recovery.

    Round 0: equity_i -= shock_i. A bank defaults when equity <= 0. In each
    subsequent round, every creditor j of a NEWLY defaulted debtor i loses
    ``L[i, j] * (1 - recovery)``. Each default transmits losses exactly once.
    This is the textbook "Furfine-style" cascade; it is NOT a clearing
    equilibrium (recoveries are not endogenous) and is used only for the
    educational comparison with the Eisenberg-Noe solver.
    """
    if not 0 <= recovery <= 1:
        raise ValueError("recovery must be in [0, 1]")
    E = np.asarray(equity, float) - np.asarray(shock, float)
    n = len(E)
    defaulted = np.zeros(n, bool)
    rnd = -np.ones(n, int)
    path = [E.copy()]
    new = E <= 0
    r = 0
    while new.any() and r < max_rounds:
        defaulted |= new
        rnd[new] = r
        loss = (L[new].sum(axis=0)) * (1 - recovery)  # losses to creditors of the newly defaulted
        E = E - loss
        r += 1
        path.append(E.copy())
        new = (E <= 0) & ~defaulted
    return CascadeResult(defaulted=defaulted, default_round=rnd, equity_path=path, rounds=r)
