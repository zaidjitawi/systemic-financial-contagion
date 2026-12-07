"""Synthetic financial systems (clearly labelled SYNTHETIC; not real institutions).

* :func:`demo_six_bank` - the illustrative six-bank network of Appendix C of
  the research brief (hypothetical CAD bn), completed with documented external
  assets/liabilities so that it can be used in the full clearing model.
* :func:`random_system` - heterogeneous n-bank systems for theoretical
  experiments (n = 20, 50, 100, 250), with balance-sheet marginals drawn from
  documented distributions and interbank exposures generated on a chosen
  topology with matched marginals (see :mod:`systemic_risk.networks.topologies`).
"""

from __future__ import annotations

import numpy as np

from systemic_risk.balance_sheets.system import DEFAULT_ASSET_CLASSES, FinancialSystem, build_system

# Average external-asset composition of the Big Six (share of external assets),
# computed from OSFI M4 2026-09 in scripts/derive_composition.py and rounded.
# Used ONLY as the centre of the Dirichlet distribution for synthetic banks.
CANADIAN_COMPOSITION = {
    "cash": 0.015,
    "gov_bonds": 0.06,
    "repo_secured": 0.17,
    "corp_bonds": 0.12,
    "equities": 0.06,
    "res_mortgages": 0.21,
    "cre": 0.02,
    "corp_loans": 0.17,
    "consumer_loans": 0.07,
    "other": 0.105,
}

DEMO_EQUITY = {"A": 10.0, "B": 7.0, "C": 9.0, "D": 6.0, "E": 8.0, "F": 5.0}
DEMO_EDGES = [("A", "B", 12), ("A", "C", 8), ("B", "D", 9), ("B", "C", 4), ("C", "E", 11), ("D", "F", 8),
              ("E", "F", 7), ("F", "A", 5), ("C", "D", 4)]
DEMO_EXTERNAL_LIABILITIES = 30.0  # hypothetical, identical for all banks (documented choice)
DEMO_COMPOSITION = {"cash": 0.10, "gov_bonds": 0.15, "repo_secured": 0.0, "corp_bonds": 0.10, "equities": 0.05,
                    "res_mortgages": 0.30, "cre": 0.0, "corp_loans": 0.30, "consumer_loans": 0.0, "other": 0.0}


def demo_six_bank(external_liabilities: float = DEMO_EXTERNAL_LIABILITIES, wholesale_share: float = 0.3) -> FinancialSystem:
    """Appendix C network: equities and interbank liabilities as specified.

    The brief's data do not pin down complete balance sheets, so external
    liabilities are set to ``external_liabilities`` for every bank and external
    assets are solved from the accounting identity:
    ``external assets = external liabilities + interbank liabilities + equity - interbank assets``.
    """
    names = list(DEMO_EQUITY)
    idx = {b: k for k, b in enumerate(names)}
    L = np.zeros((6, 6))
    for d, c, v in DEMO_EDGES:
        L[idx[d], idx[c]] = v
    E = np.array([DEMO_EQUITY[b] for b in names])
    ext_assets = external_liabilities + L.sum(1) + E - L.sum(0)
    w = np.array([DEMO_COMPOSITION[a.name] for a in DEFAULT_ASSET_CLASSES])
    H = np.outer(ext_assets, w / w.sum())
    sys_ = build_system(names, L, H, E, wholesale_share=wholesale_share, label="Appendix C demo (SYNTHETIC)")
    sys_.data_status = {"all": "synthetic"}
    return sys_


def random_balance_sheets(n: int, rng: np.random.Generator, size_tail: float = 1.2, mean_equity_ratio: float = 0.055,
                          interbank_share: float = 0.08, concentration: float = 60.0) -> dict[str, np.ndarray]:
    """Draw heterogeneous balance-sheet marginals.

    * total assets ~ Pareto(size_tail) scaled so the largest bank is ~CAD 2,000bn
      (heavy-tailed bank size distribution; Janicki & Prescott 2006 for US banks);
    * equity ratio ~ mean_equity_ratio * LogNormal(0, 0.2), clipped to [2%, 15%];
    * interbank assets / liabilities ~ interbank_share * TA * LogNormal(0, 0.3),
      then rescaled so aggregate interbank assets == aggregate liabilities;
    * external asset composition ~ Dirichlet(concentration * CANADIAN_COMPOSITION).
    """
    ta = (rng.pareto(size_tail, n) + 1.0)
    ta = ta / ta.max() * 2000.0
    ta = np.maximum(ta, 5.0)
    eq_ratio = np.clip(mean_equity_ratio * rng.lognormal(0, 0.2, n), 0.02, 0.15)
    ib_a = interbank_share * ta * rng.lognormal(0, 0.3, n)
    ib_l = interbank_share * ta * rng.lognormal(0, 0.3, n)
    ib_l *= ib_a.sum() / ib_l.sum()
    # Feasibility of a zero-diagonal network requires r_i <= sum_{j!=i} c_j and
    # c_i <= sum_{j!=i} r_j. Capping every share at 45% of the total guarantees it.
    ib_a, ib_l = _cap_share(ib_a, 0.45), _cap_share(ib_l, 0.45)
    comp = rng.dirichlet(concentration * np.array(list(CANADIAN_COMPOSITION.values())), n)
    return {"total_assets": ta, "equity": eq_ratio * ta, "ib_assets": ib_a, "ib_liabilities": ib_l, "composition": comp}


def _cap_share(x: np.ndarray, cap: float) -> np.ndarray:
    """Cap each entry at ``cap`` of the (preserved) total, redistributing the excess
    proportionally over uncapped entries."""
    x = np.asarray(x, float).copy()
    T = x.sum()
    for _ in range(100):
        over = x > cap * T
        if not over.any():
            break
        excess = (x[over] - cap * T).sum()
        x[over] = cap * T
        x[~over] += excess * x[~over] / x[~over].sum()
    return x


def system_from_marginals(marg: dict[str, np.ndarray], L: np.ndarray, wholesale_share: float = 0.3,
                          names: list[str] | None = None, label: str = "") -> FinancialSystem:
    """Complete balance sheets given marginals and an interbank matrix L whose
    row/column sums equal the marginals' interbank liabilities/assets."""
    n = len(marg["total_assets"])
    names = names or [f"B{i:03d}" for i in range(n)]
    ext_assets = marg["total_assets"] - L.sum(0)
    if np.any(ext_assets <= 0):
        raise ValueError("interbank assets exceed total assets")
    H = marg["composition"] * ext_assets[:, None]
    sys_ = build_system(names, L, H, marg["equity"], wholesale_share=wholesale_share, label=label)
    sys_.data_status = {"all": "synthetic"}
    return sys_


def random_system(n: int, seed: int = 0, topology: str = "maxent", **kw) -> FinancialSystem:
    """Convenience: random marginals + interbank matrix on ``topology`` (matched marginals)."""
    from systemic_risk.networks.topologies import matched_network

    rng = np.random.default_rng(seed)
    topo_kw = kw.pop("topology_kwargs", {})
    marg = random_balance_sheets(n, rng, **kw)
    L, _info = matched_network(topology, marg["ib_liabilities"], marg["ib_assets"], rng, **topo_kw)
    return system_from_marginals(marg, L, label=f"synthetic n={n} {topology} seed={seed}")
