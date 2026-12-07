r"""Robust optimal allocation of regulatory capital under network uncertainty.

Decision: :math:`c\in\mathbb R^n_+`, :math:`\sum_i c_i\le B` (CAD bn). Capital
enters as an equity recapitalisation held in cash (assets and equity +c;
:meth:`FinancialSystem.with_capital_injection`).

Loss convention (METHODOLOGY.md §11.2). For allocation c and scenario s the
PRIMARY loss is the consolidated systemic loss

.. math:: L_s(c) = \sum_i (E^0_i + c_i - E^{fin,+}_{i,s}(c)) + L^{ext}_s(c)
       = \text{shock}_s + \text{fire-sale}_s(c) + \text{default costs}_s(c),

measured against the RECAPITALISED baseline equity :math:`E^0+c`. The
injection is a transfer and is not itself counted as a loss reduction;
capital lowers :math:`L_s` only by preventing deadweight default costs and
fire-sale losses. Alternative objectives (external-creditor loss,
crisis probability, expected defaults) are distributional and are reported
separately; capital lowers them mechanically by absorbing losses.

Objective: sample CVaR (Rockafellar-Uryasev)

.. math:: \min_{c\in C}\ \min_\eta\ \eta + \frac{1}{(1-\alpha)N}\sum_s (L_s(c)-\eta)^+ .

:math:`L_s(c)` is a nonconvex, piecewise-smooth function of c (default sets
and fire-sale triggers switch discretely), so the full problem is NOT convex
and no global optimality is claimed. We use:

* ``greedy``  : coordinate search in budget increments (B/steps), choosing the
  bank with the largest objective reduction at each step;
* ``slp``     : sequential linear programming - linearise each :math:`L_s` by
  finite differences around the iterate and solve the RU-CVaR LP (a CONVEX
  subproblem, solved with CVXPY/HiGHS) inside an l_inf trust region; accept
  steps that reduce the TRUE sample objective;
* ``cobyla``  : constrained derivative-free optimisation (SciPy);
* ``de``      : differential evolution on the simplex (global heuristic).

Robust variants over a network ensemble {L^(m)} with common shocks:

* ``mixture`` : CVaR of the pooled (mixture) loss distribution - networks equally weighted;
* ``average`` : mean of network-specific CVaRs (different from the mixture CVaR);
* ``worst``   : max_m CVaR_m - a worst case over the SAMPLED ensemble only, not
  over all feasible networks.
Equal weights are a modelling convention, not estimated probabilities.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from systemic_risk.balance_sheets.system import FinancialSystem
from systemic_risk.fire_sales.engine import EngineConfig, EngineResult
from systemic_risk.risk_metrics.measures import CrisisDefinition, cvar, var
from systemic_risk.simulation.montecarlo import ShockSample, evaluate

LOSS_FIELDS = {"systemic": "systemic_loss", "external": "external_creditor_loss", "deadweight": "deadweight_loss"}


@dataclass
class Problem:
    system: FinancialSystem
    shocks: ShockSample
    networks: list[np.ndarray]  # ensemble members (use [system.L] for a single network)
    budget: float
    cfg: EngineConfig = field(default_factory=EngineConfig)
    alpha: float = 0.99
    objective: str = "cvar"  # cvar | mean | crisis_prob | defaults | worst_scenario
    loss: str = "systemic"  # systemic | external | deadweight
    aggregation: str = "mixture"  # mixture | average | worst (only used if len(networks) > 1)
    crisis: CrisisDefinition = field(default_factory=CrisisDefinition)
    n_evals: int = 0
    cache: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.system.n

    def results(self, c: np.ndarray) -> list[EngineResult]:
        key = tuple(np.round(c, 10))
        if key not in self.cache:
            sys_c = self.system.with_capital_injection(c)
            self.cache[key] = [evaluate(sys_c, self.shocks, self.cfg, L=L) for L in self.networks]
            self.n_evals += 1
            if len(self.cache) > 400:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[key]

    def scenario_losses(self, c: np.ndarray) -> list[np.ndarray]:
        return [getattr(r, LOSS_FIELDS[self.loss]) for r in self.results(c)]

    def risk_of(self, r: EngineResult, losses: np.ndarray) -> float:
        if self.objective == "cvar":
            return cvar(losses, self.alpha)
        if self.objective == "mean":
            return float(losses.mean())
        if self.objective == "crisis_prob":
            return float(self.crisis.indicator(r, self.system.total_assets).mean())
        if self.objective == "defaults":
            return float(r.n_defaults.mean())
        if self.objective == "worst_scenario":
            return float(losses.max())
        raise ValueError(self.objective)

    def value(self, c: np.ndarray) -> float:
        c = np.asarray(c, float)
        rs = self.results(c)
        ls = [getattr(r, LOSS_FIELDS[self.loss]) for r in rs]
        if len(rs) == 1:
            return self.risk_of(rs[0], ls[0])
        if self.aggregation == "mixture":
            if self.objective == "cvar":
                return cvar(np.concatenate(ls), self.alpha)
            return float(np.mean([self.risk_of(r, x) for r, x in zip(rs, ls, strict=True)]))
        per = [self.risk_of(r, x) for r, x in zip(rs, ls, strict=True)]
        return float(np.mean(per) if self.aggregation == "average" else np.max(per))

    def per_network(self, c: np.ndarray) -> np.ndarray:
        rs = self.results(c)
        return np.array([self.risk_of(r, getattr(r, LOSS_FIELDS[self.loss])) for r in rs])


def project_budget(c: np.ndarray, B: float) -> np.ndarray:
    """Euclidean projection onto {c >= 0, sum c <= B}."""
    c = np.maximum(c, 0)
    if c.sum() <= B:
        return c
    u = np.sort(c)[::-1]
    css = np.cumsum(u)
    k = np.nonzero(u * np.arange(1, len(u) + 1) > (css - B))[0][-1]
    tau = (css[k] - B) / (k + 1)
    return np.maximum(c - tau, 0)


# ---------------------------------------------------------------- heuristics
def weights_to_allocation(w: np.ndarray, B: float) -> np.ndarray:
    w = np.maximum(np.nan_to_num(np.asarray(w, float)), 0)
    return B * w / w.sum() if w.sum() > 0 else np.full(len(w), B / len(w))


def heuristic_allocations(system: FinancialSystem, B: float, L: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Rule-based allocations (strategies 1-7 of the brief)."""
    from systemic_risk.contagion.debtrank import debtrank_ranking
    from systemic_risk.networks.metrics import node_metrics
    from systemic_risk.spectral.stability import sensitivity_to_equity

    L = system.L if L is None else L
    nm = node_metrics(L, system.names, system.total_assets, system.equity)
    out = {
        "no_intervention": np.zeros(system.n),
        "equal": np.full(system.n, B / system.n),
        "asset_size": weights_to_allocation(system.total_assets, B),
        "leverage": weights_to_allocation(system.total_assets / system.equity, B),
        "centrality": weights_to_allocation(nm["pagerank_exposure"].to_numpy(), B),
        "debtrank": weights_to_allocation(np.array(list(debtrank_ranking(L, system.equity, system.names).values())), B),
    }
    try:
        out["spectral"] = weights_to_allocation(-sensitivity_to_equity(L, system.equity), B)
    except ValueError:
        out["spectral"] = out["equal"].copy()
    return out


def marginal_allocation(prob: Problem, delta: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Strategy 8: allocate proportionally to the positive marginal risk reduction
    -dR/dc_i at c = 0 (forward finite differences on common random numbers)."""
    delta = delta or prob.budget / 10
    base = prob.value(np.zeros(prob.n))
    g = np.zeros(prob.n)
    for i in range(prob.n):
        e = np.zeros(prob.n)
        e[i] = delta
        g[i] = (prob.value(e) - base) / delta
    return weights_to_allocation(-g, prob.budget), g


# ---------------------------------------------------------------- optimisers
@dataclass
class OptResult:
    c: np.ndarray
    value: float
    method: str
    history: list = field(default_factory=list)
    n_evals: int = 0
    runtime_s: float = 0.0
    converged: bool = True
    notes: str = ""


def greedy(prob: Problem, steps: int = 10, c0: np.ndarray | None = None) -> OptResult:
    t0 = time.perf_counter()
    e0 = prob.n_evals
    c = np.zeros(prob.n) if c0 is None else c0.copy()
    inc = prob.budget / steps
    hist = [(c.copy(), prob.value(c))]
    for _ in range(steps):
        best, best_v = None, np.inf
        for i in range(prob.n):
            cand = c.copy()
            cand[i] += inc
            v = prob.value(cand)
            if v < best_v - 1e-12:
                best, best_v = cand, v
        c = best
        hist.append((c.copy(), best_v))
    return OptResult(c, hist[-1][1], "greedy", hist, prob.n_evals - e0, time.perf_counter() - t0)


def slp(prob: Problem, c0: np.ndarray | None = None, iters: int = 15, trust: float | None = None,
        fd: float | None = None, min_trust: float | None = None) -> OptResult:
    """Sequential LP on the RU-CVaR representation (objective must be 'cvar')."""
    import cvxpy as cp

    if prob.objective != "cvar":
        raise ValueError("slp supports the CVaR objective")
    t0 = time.perf_counter()
    e0 = prob.n_evals
    B, n = prob.budget, prob.n
    c = np.full(n, B / n) if c0 is None else c0.copy()
    trust = trust or B / 2
    fd = fd or B / 50
    min_trust = min_trust or B / 200
    f = prob.value(c)
    hist = [(c.copy(), f)]
    M = len(prob.networks)
    for _ in range(iters):
        base = prob.scenario_losses(c)  # list over networks of (S,)
        grads = []
        for i in range(n):
            e = c.copy()
            e[i] += fd
            li = prob.scenario_losses(e)
            grads.append([(li[m] - base[m]) / fd for m in range(M)])
        G = [np.stack([grads[i][m] for i in range(n)], axis=1) for m in range(M)]  # (S, n)
        x = cp.Variable(n)
        cons = [x >= 0, cp.sum(x) <= B, cp.abs(x - c) <= trust]
        if M == 1 or prob.aggregation == "mixture":
            Lin = cp.hstack([base[m] + G[m] @ (x - c) for m in range(M)])
            eta = cp.Variable()
            obj = eta + cp.sum(cp.pos(Lin - eta)) / ((1 - prob.alpha) * Lin.shape[0])
        else:
            etas = cp.Variable(M)
            cv = [etas[m] + cp.sum(cp.pos(base[m] + G[m] @ (x - c) - etas[m])) / ((1 - prob.alpha) * len(base[m]))
                  for m in range(M)]
            if prob.aggregation == "average":
                obj = sum(cv) / M
            else:
                t = cp.Variable()
                cons += [t >= cvm for cvm in cv]
                obj = t
        cp.Problem(cp.Minimize(obj), cons).solve(solver=cp.HIGHS if "HIGHS" in cp.installed_solvers() else None)
        if x.value is None:
            break
        cand = project_budget(np.asarray(x.value).ravel(), B)
        fc = prob.value(cand)
        if fc < f - 1e-9:
            c, f = cand, fc
            hist.append((c.copy(), f))
        else:
            trust /= 2
            if trust < min_trust:
                break
    return OptResult(c, f, "slp", hist, prob.n_evals - e0, time.perf_counter() - t0)


def cobyla(prob: Problem, c0: np.ndarray | None = None, maxiter: int = 200) -> OptResult:
    from scipy.optimize import minimize

    t0 = time.perf_counter()
    e0 = prob.n_evals
    B = prob.budget
    c0 = np.full(prob.n, B / prob.n) if c0 is None else c0
    cons = [{"type": "ineq", "fun": lambda c: B - c.sum()}] + [{"type": "ineq", "fun": (lambda c, i=i: c[i])} for i in range(prob.n)]
    r = minimize(lambda c: prob.value(project_budget(c, B)), c0, method="COBYLA", constraints=cons,
                 options={"maxiter": maxiter, "rhobeg": B / 4})
    c = project_budget(r.x, B)
    return OptResult(c, prob.value(c), "cobyla", [], prob.n_evals - e0, time.perf_counter() - t0, bool(r.success), str(r.message))


def differential_evolution(prob: Problem, maxiter: int = 20, popsize: int = 8, seed: int = 0) -> OptResult:
    """Global heuristic on the budget simplex: z in [0,1]^n -> c = B z / max(1, sum z)."""
    from scipy.optimize import differential_evolution as de

    t0 = time.perf_counter()
    e0 = prob.n_evals
    B = prob.budget

    def to_c(z):
        z = np.asarray(z)
        return B * z / max(1.0, z.sum())

    r = de(lambda z: prob.value(to_c(z)), [(0, 1)] * prob.n, maxiter=maxiter, popsize=popsize, seed=seed, tol=1e-6,
           polish=False, init="sobol")
    c = to_c(r.x)
    return OptResult(c, prob.value(c), "differential_evolution", [], prob.n_evals - e0, time.perf_counter() - t0,
                     bool(r.success), str(r.message))


# ---------------------------------------------------------------- evaluation
def evaluate_allocation(system: FinancialSystem, c: np.ndarray, shocks: ShockSample, networks: list[np.ndarray],
                        cfg: EngineConfig, alpha: float = 0.99, crisis: CrisisDefinition | None = None) -> dict:
    """Out-of-sample evaluation of an allocation on held-out shocks and networks (pooled)."""
    crisis = crisis or CrisisDefinition()
    sys_c = system.with_capital_injection(c)
    rs = [evaluate(sys_c, shocks, cfg, L=L) for L in networks]
    Ls = np.concatenate([r.systemic_loss for r in rs])
    Le = np.concatenate([r.external_creditor_loss for r in rs])
    per_net = np.array([cvar(r.systemic_loss, alpha) for r in rs])
    cr = np.concatenate([crisis.indicator(r, system.total_assets) for r in rs])
    nd = np.concatenate([r.n_defaults for r in rs])
    return {
        "allocated": float(np.sum(c)),
        "expected_systemic_loss": float(Ls.mean()),
        f"VaR_{alpha}": var(Ls, alpha),
        f"CVaR_{alpha}": cvar(Ls, alpha),
        "CVaR_worst_network": float(per_net.max()),
        "CVaR_best_network": float(per_net.min()),
        "CVaR_mean_of_networks": float(per_net.mean()),
        "expected_external_loss": float(Le.mean()),
        f"CVaR_external_{alpha}": cvar(Le, alpha),
        "crisis_prob": float(cr.mean()),
        "expected_defaults": float(nd.mean()),
        "prob_any_default": float((nd > 0).mean()),
        "expected_deadweight": float(np.concatenate([r.deadweight_loss for r in rs]).mean()),
    }


def compare_strategies(allocs: dict[str, np.ndarray], system: FinancialSystem, shocks: ShockSample,
                       networks: list[np.ndarray], cfg: EngineConfig, alpha: float = 0.99) -> pd.DataFrame:
    rows = []
    for name, c in allocs.items():
        r = evaluate_allocation(system, c, shocks, networks, cfg, alpha)
        r["strategy"] = name
        r.update({f"c_{b}": float(v) for b, v in zip(system.names, c, strict=True)})
        rows.append(r)
    return pd.DataFrame(rows).set_index("strategy")
