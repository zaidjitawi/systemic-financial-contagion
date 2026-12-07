"""Directed weighted network topologies with matched balance-sheet marginals.

To compare topologies fairly (brief §17) we hold EVERY bank's interbank assets
and liabilities fixed and vary only the support (who lends to whom):

1. generate a directed support ``mask`` from the topology model
   (undirected generators are directed by orienting each undirected edge in
   both directions - a reciprocal credit relationship - unless stated);
2. check feasibility of the marginals on the support with an LP;
3. fit weights by IPF on the support (minimum relative entropy w.r.t. r c^T).

If the marginals are infeasible on the sampled support (e.g. a star whose
hub cannot absorb all flows), the support is augmented with the smallest
number of random extra links needed (recorded in ``info['augmented_links']``),
and the failure is documented rather than hidden.
"""

from __future__ import annotations

import networkx as nx
import numpy as np

from systemic_risk.reconstruction.maxent import feasibility, ipf, minimum_density

TOPOLOGIES = ("complete", "maxent", "erdos_renyi", "scale_free", "small_world", "sparse_ring", "core_periphery",
              "modular", "hub_spoke")


def _undirected_to_mask(G: nx.Graph, n: int) -> np.ndarray:
    m = np.zeros((n, n), bool)
    for u, v in G.edges():
        if u != v:
            m[u, v] = m[v, u] = True
    return m


def support(topology: str, n: int, rng: np.random.Generator, size: np.ndarray | None = None, density: float = 0.2,
            **kw) -> np.ndarray:
    """Boolean (n, n) directed support with zero diagonal. ``size`` orders nodes by
    importance for topologies with designated hubs/cores (largest banks become hubs)."""
    seed = int(rng.integers(2**31 - 1))
    order = np.argsort(-size) if size is not None else np.arange(n)  # rank -> node
    relabel = np.empty(n, int)
    relabel[np.arange(n)] = order  # generator node r (rank r) -> actual node order[r]
    if topology in ("complete", "maxent"):
        m = np.ones((n, n), bool)
    elif topology == "erdos_renyi":
        m = rng.random((n, n)) < density
    elif topology == "scale_free":
        k = max(1, int(round(density * (n - 1) / 2)))
        G = nx.barabasi_albert_graph(n, min(k, n - 1), seed=seed)
        # BA: early nodes become hubs -> map them to the largest banks
        m = _undirected_to_mask(nx.relabel_nodes(G, dict(enumerate(relabel))), n)
    elif topology == "small_world":
        k = max(2, 2 * int(round(density * (n - 1) / 2)))
        G = nx.watts_strogatz_graph(n, min(k, n - 1 - (n - 1) % 2), kw.get("rewire", 0.1), seed=seed)
        m = _undirected_to_mask(G, n)
    elif topology == "sparse_ring":
        m = np.zeros((n, n), bool)
        perm = rng.permutation(n)
        for a, b in zip(perm, np.roll(perm, -1), strict=True):
            m[a, b] = True
        extra = rng.random((n, n)) < kw.get("extra_density", 1.0 / n)
        m |= extra
    elif topology == "core_periphery":
        n_core = kw.get("n_core", max(2, int(round(0.15 * n))))
        core = np.zeros(n, bool)
        core[order[:n_core]] = True
        m = np.zeros((n, n), bool)
        m[np.ix_(core, core)] = True
        # each periphery bank links to a few core banks in both directions
        for i in np.where(~core)[0]:
            cs = rng.choice(np.where(core)[0], size=min(n_core, kw.get("links_per_periphery", 2)), replace=False)
            m[i, cs] = m[cs, i] = True
    elif topology == "modular":
        n_mod = kw.get("n_modules", max(2, n // 10))
        lab = rng.integers(0, n_mod, n)
        same = lab[:, None] == lab[None, :]
        p_in = min(1.0, density * kw.get("modularity", 4.0))
        p_out = density / kw.get("modularity", 4.0)
        m = np.where(same, rng.random((n, n)) < p_in, rng.random((n, n)) < p_out)
    elif topology == "hub_spoke":
        hub = order[0]
        m = np.zeros((n, n), bool)
        m[hub, :] = m[:, hub] = True
    else:
        raise ValueError(f"unknown topology {topology!r}")
    np.fill_diagonal(m, False)
    return m


def matched_network(topology: str, r: np.ndarray, c: np.ndarray, rng: np.random.Generator, density: float = 0.2,
                    **kw) -> tuple[np.ndarray, dict]:
    """Interbank matrix on ``topology`` with row sums r and column sums c exactly."""
    n = len(r)
    m = support(topology, n, rng, size=np.asarray(r) + np.asarray(c), density=density, **kw)
    info = {"topology": topology, "augmented_links": 0}
    ok, _ = feasibility(r, c, m)
    tries = 0
    while not ok:
        cand = np.argwhere(~m & ~np.eye(n, dtype=bool))
        if len(cand) == 0:
            from systemic_risk.reconstruction.maxent import InfeasibleMarginals

            raise InfeasibleMarginals("marginals infeasible even on the complete off-diagonal support")
        add = cand[rng.integers(len(cand), size=max(1, n // 10))]
        m[add[:, 0], add[:, 1]] = True
        info["augmented_links"] += len(add)
        ok, _ = feasibility(r, c, m)
        tries += 1
        if tries > 10 * n:
            raise RuntimeError("could not make marginals feasible")
    res = ipf(r, c, mask=m, check_feasible=False, max_iter=100_000)
    info.update(converged=res.converged, marginal_error=res.max_marginal_error,
                density=float(m.sum() / (n * (n - 1))))
    return res.L, info


def density_controlled_network(r: np.ndarray, c: np.ndarray, rng: np.random.Generator,
                               density: float) -> tuple[np.ndarray, dict]:
    """Interbank matrix with exact marginals and a CONTROLLED link density.

    A feasible sparse backbone (a vertex of the transportation polytope, <= 2n-1
    links; see ``minimum_density``) guarantees feasibility; uniformly random extra
    off-diagonal links are then added until the support has exactly
    round(density * n(n-1)) links (or the backbone size, if larger), and IPF
    spreads the exposures over that support. Unlike ``matched_network`` (which
    augments a random support until it is feasible and can therefore overshoot the
    requested density badly), realised density is monotone in the requested one.
    """
    n = len(r)
    back = minimum_density(np.asarray(r, float), np.asarray(c, float), rng)
    m = back.L > 0
    target = int(round(density * n * (n - 1)))
    cand = np.argwhere(~m & ~np.eye(n, dtype=bool))
    k = max(0, min(len(cand), target - int(m.sum())))
    if k:
        pick = cand[rng.choice(len(cand), size=k, replace=False)]
        m[pick[:, 0], pick[:, 1]] = True
    res = ipf(r, c, mask=m, check_feasible=False, max_iter=100_000)
    return res.L, {"topology": "density_controlled", "backbone_links": int((back.L > 0).sum()), "converged": res.converged,
                   "marginal_error": res.max_marginal_error, "density": float(m.sum() / (n * (n - 1)))}
