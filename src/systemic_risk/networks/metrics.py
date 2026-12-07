"""Graph-theoretic metrics for directed weighted financial networks.

Two graphs are used, and every metric states which one (METHODOLOGY.md §4):

* Liability graph ``G_L``: edge i -> j with weight L[i, j] ("i owes j").
  This is the direction in which PAYMENT shortfalls and default losses
  propagate (debtor -> creditor).
* Exposure graph ``G_E`` = reverse of ``G_L``: edge j -> i with weight L[i, j]
  ("j is exposed to i"). Used where a centrality should reward being lent TO
  by important (exposed) institutions.

Weights are STRENGTHS (CAD bn). Path-based metrics (betweenness, closeness)
need DISTANCES: we use distance = 1 / (strength / max strength), so that large
exposures are "short" links. In-/out- naming always refers to ``G_L``.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd


def liability_graph(L: np.ndarray, names: list[str] | None = None) -> nx.DiGraph:
    n = len(L)
    names = names or list(range(n))
    G = nx.DiGraph()
    G.add_nodes_from(names)
    mx = float(L.max()) if L.size and L.max() > 0 else 1.0
    for i, j in zip(*np.nonzero(L), strict=True):
        if i != j:
            G.add_edge(names[i], names[j], weight=float(L[i, j]), distance=mx / float(L[i, j]))
    return G


def hhi(x: np.ndarray) -> float:
    s = np.asarray(x, float)
    tot = s.sum()
    return float(((s / tot) ** 2).sum()) if tot > 0 else float("nan")


def node_metrics(L: np.ndarray, names: list[str], total_assets: np.ndarray | None = None,
                 equity: np.ndarray | None = None) -> pd.DataFrame:
    """Per-institution metrics. See module docstring for orientation."""
    G = liability_graph(L, names)
    GE = G.reverse(copy=True)
    out = pd.DataFrame(index=names)
    out["out_degree"] = pd.Series(dict(G.out_degree()))  # number of creditors
    out["in_degree"] = pd.Series(dict(G.in_degree()))  # number of debtors
    out["interbank_liabilities"] = L.sum(1)  # weighted out-degree (strength)
    out["interbank_assets"] = L.sum(0)  # weighted in-degree
    out["net_interbank"] = out["interbank_assets"] - out["interbank_liabilities"]
    out["betweenness"] = pd.Series(nx.betweenness_centrality(G, weight="distance", normalized=True))
    out["clustering"] = pd.Series(nx.clustering(G, weight="weight"))
    try:
        # eigenvector centrality on G_E: a bank is central if important (exposed) banks lend to it
        out["eigenvector_exposure"] = pd.Series(nx.eigenvector_centrality_numpy(GE, weight="weight"))
    except Exception:
        out["eigenvector_exposure"] = np.nan
    out["pagerank_exposure"] = pd.Series(nx.pagerank(GE, weight="weight"))
    rho = _spectral_radius(nx.to_numpy_array(GE, nodelist=names, weight="weight"))
    a = 0.85 / rho if rho > 0 else 0.1
    try:
        out["katz_exposure"] = pd.Series(nx.katz_centrality_numpy(GE, alpha=a, weight="weight"))
    except Exception:
        out["katz_exposure"] = np.nan
    out["creditor_hhi"] = [hhi(L[i]) if L[i].sum() > 0 else np.nan for i in range(len(L))]  # concentration of i's creditors
    out["debtor_hhi"] = [hhi(L[:, j]) if L[:, j].sum() > 0 else np.nan for j in range(len(L))]  # of j's debtors
    if total_assets is not None:
        out["total_assets"] = total_assets
    if equity is not None:
        out["equity"] = equity
        out["interbank_assets_to_equity"] = L.sum(0) / equity
    return out


def _spectral_radius(A: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(A)))) if A.size else 0.0


def core_periphery_fit(L: np.ndarray, max_core: int | None = None) -> dict:
    """Craig & von Peter (2014)-style discrete core-periphery fit on the binary
    adjacency: choose the core set minimising errors (missing core-core links +
    periphery-periphery links + periphery rows/cols with no core link). Exhaustive
    for n <= 12, greedy (degree-ordered) otherwise."""
    A = (L > 0).astype(int)
    np.fill_diagonal(A, 0)
    n = len(A)
    deg = A.sum(0) + A.sum(1)

    def err(core):
        c = np.zeros(n, bool)
        c[list(core)] = True
        cc = A[np.ix_(c, c)]
        e_cc = c.sum() * (c.sum() - 1) - cc.sum()
        e_pp = A[np.ix_(~c, ~c)].sum()
        e_cp = sum(1 for i in np.where(~c)[0] if A[i, c].sum() == 0) + sum(1 for i in np.where(~c)[0] if A[c, i].sum() == 0)
        return e_cc + e_pp + e_cp

    best = (np.inf, ())
    if n <= 12:
        from itertools import combinations

        for k in range(1, (max_core or n - 1) + 1):
            for core in combinations(range(n), k):
                e = err(core)
                if e < best[0]:
                    best = (e, core)
    else:
        order = list(np.argsort(-deg))
        for k in range(1, (max_core or n // 2) + 1):
            e = err(order[:k])
            if e < best[0]:
                best = (e, tuple(order[:k]))
    links = max(1, A.sum())
    return {"core": list(best[1]), "errors": int(best[0]), "error_score": float(best[0] / links)}


def system_metrics(L: np.ndarray) -> dict:
    """Network-level metrics of the liability graph."""
    n = len(L)
    G = liability_graph(L)
    A = (L > 0).astype(float)
    np.fill_diagonal(A, 0)
    m = A.sum()
    recip = float((A * A.T).sum() / m) if m else float("nan")
    try:
        assort = float(nx.degree_pearson_correlation_coefficient(G, x="out", y="in"))
    except Exception:
        assort = float("nan")
    U = G.to_undirected()
    try:
        comms = nx.community.greedy_modularity_communities(U, weight="weight")
        modularity = float(nx.community.modularity(U, comms, weight="weight"))
        n_comm = len(comms)
    except Exception:
        modularity, n_comm = float("nan"), 0
    sccs = list(nx.strongly_connected_components(G))
    w = L[L > 0]
    out = {
        "n": n,
        "links": int(m),
        "density": float(m / (n * (n - 1))) if n > 1 else 0.0,
        "reciprocity": recip,
        "assortativity_out_in": assort,
        "avg_clustering": float(nx.average_clustering(G, weight="weight")) if m else 0.0,
        "n_strongly_connected_components": len(sccs),
        "largest_scc": max(len(s) for s in sccs) if sccs else 0,
        "modularity": modularity,
        "n_communities": n_comm,
        "total_exposure": float(L.sum()),
        "exposure_hhi": hhi(w) if w.size else float("nan"),
        "spectral_radius_adjacency": _spectral_radius(A),
    }
    if n <= 60:
        out.update({f"cp_{k}": v for k, v in core_periphery_fit(L).items() if k != "core"})
    return out


def robustness_curve(L: np.ndarray, order: str = "strength") -> pd.DataFrame:
    """Network robustness: size of the largest weakly connected component as nodes
    are removed in decreasing order of strength (targeted) or at random."""
    n = len(L)
    G = liability_graph(L)
    strength = L.sum(0) + L.sum(1)
    seq = list(np.argsort(-strength)) if order == "strength" else list(np.random.default_rng(0).permutation(n))
    rows = []
    H = G.copy()
    for k, node in enumerate(seq):
        lcc = max((len(c) for c in nx.weakly_connected_components(H)), default=0)
        rows.append({"removed": k, "largest_component_share": lcc / n})
        H.remove_node(node)
    return pd.DataFrame(rows)
