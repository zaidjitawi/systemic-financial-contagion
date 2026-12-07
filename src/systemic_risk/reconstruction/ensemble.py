"""Ensembles of plausible interbank networks with identical aggregate marginals.

Every generated matrix satisfies EXACTLY the same row totals (interbank
liabilities), column totals (interbank assets), non-negativity and zero
diagonal. The ensemble therefore holds balance sheets fixed and varies only
the unobserved bilateral structure - isolating reconstruction uncertainty.

IMPORTANT: the ensemble is a *sensitivity ensemble*. Members are not draws
from a statistically identified posterior over the true exposures, and the
equal weights used when averaging across members are a modelling convention,
not estimated probabilities (METHODOLOGY.md §3.4).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from systemic_risk.reconstruction.maxent import (
    InfeasibleMarginals,
    default_mask,
    feasibility,
    ipf,
    max_entropy,
    minimum_density,
)


@dataclass
class NetworkMember:
    L: np.ndarray
    method: str
    params: dict = field(default_factory=dict)

    @property
    def density(self) -> float:
        n = len(self.L)
        return float((self.L > 1e-12 * max(1, self.L.max())).sum() / (n * (n - 1)))


def random_feasible(r, c, rng: np.random.Generator, dispersion: float = 1.0) -> NetworkMember:
    """Random dense member: prior r c^T multiplied by i.i.d. Gamma(1/dispersion, dispersion)
    noise (mean 1, variance = dispersion), then fitted by IPF. Larger dispersion
    gives more heterogeneous bilateral weights."""
    n = len(r)
    noise = rng.gamma(1.0 / dispersion, dispersion, size=(n, n))
    res = ipf(r, c, prior=np.outer(r, c) * noise, check_feasible=False)
    return NetworkMember(res.L, "random_dense", {"dispersion": dispersion})


def sparse_random(r, c, rng: np.random.Generator, density: float = 0.5, max_tries: int = 200) -> NetworkMember:
    """Random sparse support (each off-diagonal link kept w.p. ``density``) with an
    LP feasibility check; weights by IPF on the support."""
    n = len(r)
    for _ in range(max_tries):
        mask = (rng.random((n, n)) < density) & default_mask(n)
        ok, _ = feasibility(r, c, mask)
        if ok:
            res = ipf(r, c, mask=mask, check_feasible=False, max_iter=50_000)
            if res.converged:
                return NetworkMember(res.L, "sparse_random", {"target_density": density})
    raise InfeasibleMarginals(f"no feasible support found at density {density}")


def core_periphery(r, c, rng: np.random.Generator | None = None, n_core: int | None = None,
                   cp_weight: float = 0.3, pp_weight: float = 0.02) -> NetworkMember:
    """Core-periphery prior: core = largest institutions by gross interbank
    activity. Core-core links get weight 1, core-periphery ``cp_weight``,
    periphery-periphery ``pp_weight`` (times r_i c_j). Fitted by IPF."""
    n = len(r)
    size = np.asarray(r) + np.asarray(c)
    k = n_core or max(2, int(round(np.sqrt(n))))
    core = np.zeros(n, bool)
    core[np.argsort(-size)[:k]] = True
    W = np.full((n, n), pp_weight)
    W[np.ix_(core, ~core)] = cp_weight
    W[np.ix_(~core, core)] = cp_weight
    W[np.ix_(core, core)] = 1.0
    if rng is not None:
        W = W * rng.gamma(4.0, 0.25, size=(n, n))
    res = ipf(r, c, prior=np.outer(r, c) * W, check_feasible=False)
    return NetworkMember(res.L, "core_periphery", {"n_core": k, "cp_weight": cp_weight, "pp_weight": pp_weight})


def concentrated(r, c, rng: np.random.Generator, concentration: float = 0.8) -> NetworkMember:
    """Concentrated exposures: each debtor directs a share ``concentration`` of its
    prior mass to one randomly chosen main creditor. Fitted by IPF."""
    n = len(r)
    W = np.full((n, n), (1 - concentration))
    for i in range(n):
        j = rng.choice([k for k in range(n) if k != i])
        W[i, j] = concentration * (n - 1)
    res = ipf(r, c, prior=np.outer(r, c) * W, check_feasible=False)
    return NetworkMember(res.L, "concentrated", {"concentration": concentration})


def fitness_model(r, c, rng: np.random.Generator, density: float = 0.5, max_tries: int = 200) -> NetworkMember:
    """Degree-constrained ensemble via the fitness model (Cimini et al. 2015):
    link probability p_ij = z s_i^out s_j^in / (1 + z s_i^out s_j^in), with z
    chosen so the expected density matches ``density``; weights by IPF on
    the sampled support (a 'degree-corrected' rather than exactly
    degree-constrained ensemble - documented)."""
    from scipy.optimize import brentq

    n = len(r)
    so = np.asarray(r) / np.sum(r)
    si = np.asarray(c) / np.sum(c)
    prod = np.outer(so, si)
    off = default_mask(n)

    def exp_density(logz):
        z = np.exp(logz)
        p = z * prod / (1 + z * prod)
        return p[off].mean() - density

    logz = brentq(exp_density, -20, 40)
    P = np.exp(logz) * prod / (1 + np.exp(logz) * prod)
    for _ in range(max_tries):
        mask = (rng.random((n, n)) < P) & off
        ok, _ = feasibility(r, c, mask)
        if ok:
            res = ipf(r, c, mask=mask, check_feasible=False, max_iter=50_000)
            if res.converged:
                return NetworkMember(res.L, "fitness", {"target_density": density, "z": float(np.exp(logz))})
    raise InfeasibleMarginals("fitness model: no feasible support")


def generate_ensemble(r, c, n_members: int = 30, seed: int = 0,
                      composition: dict[str, float] | None = None) -> list[NetworkMember]:
    """Build an ensemble. The first member is always the maximum-entropy network.

    ``composition`` maps method -> share of remaining members. Default mixes
    dense random, sparse, fitness, core-periphery and concentrated structures.
    """
    ok, why = feasibility(r, c)
    if not ok:
        raise InfeasibleMarginals(why)
    rng = np.random.default_rng(seed)
    comp = composition or {"random_dense": 0.25, "sparse_random": 0.2, "fitness": 0.2,
                           "core_periphery": 0.15, "concentrated": 0.15, "min_density": 0.05}
    members = [NetworkMember(max_entropy(r, c).L, "maxent", {})]
    methods = list(comp)
    probs = np.array([comp[m] for m in methods], float)
    probs /= probs.sum()
    n_each = np.floor(probs * (n_members - 1)).astype(int)
    n_each[np.argmax(probs)] += (n_members - 1) - n_each.sum()
    for m, k in zip(methods, n_each, strict=True):
        for _ in range(k):
            try:
                if m == "random_dense":
                    members.append(random_feasible(r, c, rng, dispersion=float(rng.uniform(0.3, 2.0))))
                elif m == "sparse_random":
                    members.append(sparse_random(r, c, rng, density=float(rng.uniform(0.35, 0.8))))
                elif m == "fitness":
                    members.append(fitness_model(r, c, rng, density=float(rng.uniform(0.35, 0.8))))
                elif m == "core_periphery":
                    members.append(core_periphery(r, c, rng, cp_weight=float(rng.uniform(0.1, 0.5))))
                elif m == "concentrated":
                    members.append(concentrated(r, c, rng, concentration=float(rng.uniform(0.5, 0.95))))
                elif m == "min_density":
                    members.append(NetworkMember(minimum_density(r, c, rng).L, "min_density", {}))
            except InfeasibleMarginals:
                continue
    for mem in members:  # every member must satisfy the constraints exactly
        mem.L[np.abs(mem.L) < 1e-14] = 0.0
        np.fill_diagonal(mem.L, 0.0)
        assert np.all(mem.L >= 0)
        assert np.allclose(mem.L.sum(1), r, rtol=1e-6, atol=1e-8)
        assert np.allclose(mem.L.sum(0), c, rtol=1e-6, atol=1e-8)
    return members
