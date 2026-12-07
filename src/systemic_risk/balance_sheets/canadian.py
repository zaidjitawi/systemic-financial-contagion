"""Canadian Big Six banking system built from OSFI M4 / BCAR data.

Data status of every component (also stored in ``FinancialSystem.data_status``):

* total assets, equity, asset-class holdings, aggregate interbank positions,
  wholesale funding lines, RWA, CET1 ................................. OBSERVED (OSFI)
* within-network share ``theta`` of reported interbank positions ....... CALIBRATED ASSUMPTION
* bilateral exposures L among the six .................................. RECONSTRUCTED
* external liabilities ................................................. DERIVED (identity)

Construction (METHODOLOGY.md §2.3):

1. Reported interbank assets ``A^IB_i`` = deposits with + loans to regulated FIs;
   reported interbank liabilities ``L^IB_i`` = deposits by deposit-taking
   institutions. These cover ALL regulated-FI counterparties.
2. Within-network total ``T = theta * min(sum A^IB, sum L^IB)``; row targets
   ``r_i = T L^IB_i / sum L^IB`` and column targets ``c_i = T A^IB_i / sum A^IB``.
   (Equal row and column totals are required for feasibility; the outside node
   absorbs the reconciliation.)
3. The remainder ``A^IB_i - c_i`` is a claim on the outside financial sector,
   placed in the ``repo_secured`` class (short-term claims on FIs);
   ``L^IB_i - r_i`` is outside wholesale funding.
4. External liabilities follow from the identity with OBSERVED equity.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from systemic_risk.balance_sheets.system import DEFAULT_ASSET_CLASSES, FinancialSystem, build_system
from systemic_risk.config import PROCESSED_DIR
from systemic_risk.data import osfi
from systemic_risk.reconstruction.maxent import max_entropy

CLASS_MAP = {
    "cash": ["cash_and_central_bank"],
    "gov_bonds": ["government_securities"],
    "repo_secured": ["reverse_repos", "call_loans"],
    "corp_bonds": ["other_debt_securities"],
    "equities": ["equity_securities"],
    "res_mortgages": ["residential_mortgages"],
    "cre": ["nonresidential_mortgages"],
    "corp_loans": ["business_loans", "government_loans"],
    "consumer_loans": ["consumer_loans"],
}
WHOLESALE_LINES = ["repo_liabilities", "securities_borrowed_obligations", "fixed_term_deposits_other"]


def load_panels() -> dict[str, pd.DataFrame]:
    out = {}
    for name in ("balance_sheet_monthly", "capital_quarterly", "leverage_quarterly"):
        f = PROCESSED_DIR / f"osfi_{name}.parquet"
        if not f.exists():
            raise FileNotFoundError(f"{f} missing - run `sysrisk data download` first")
        out[name] = pd.read_parquet(f)
    return out


def interbank_marginals(snap: pd.DataFrame, theta: float) -> tuple[np.ndarray, np.ndarray]:
    A = snap["interbank_assets_reported"].to_numpy(float)
    Lb = snap["interbank_liabilities_reported"].to_numpy(float)
    T = theta * min(A.sum(), Lb.sum())
    return T * Lb / Lb.sum(), T * A / A.sum()


def canadian_system(date: str | None = None, theta: float = 0.25, L: np.ndarray | None = None,
                    panels: dict[str, pd.DataFrame] | None = None) -> FinancialSystem:
    """Build the six-bank system at month-end ``date`` (default: latest common date)."""
    panels = panels or load_panels()
    bs = panels["balance_sheet_monthly"]
    d = pd.Timestamp(date) if date else osfi.latest_common_date(bs)
    snap = osfi.snapshot(bs, d)
    names = list(snap.index)
    r, c = interbank_marginals(snap, theta)
    l_source = "reconstructed (maximum entropy)" if L is None else "reconstructed (supplied ensemble member)"
    if L is None:
        L = max_entropy(r, c).L
    else:
        L = np.asarray(L, float)
        if not (np.allclose(L.sum(1), r, rtol=1e-6) and np.allclose(L.sum(0), c, rtol=1e-6)):
            raise ValueError("supplied L does not match the Canadian interbank marginals")
    K = len(DEFAULT_ASSET_CLASSES)
    H = np.zeros((6, K))
    cls = [a.name for a in DEFAULT_ASSET_CLASSES]
    for k, name in enumerate(cls):
        if name in CLASS_MAP:
            H[:, k] = snap[CLASS_MAP[name]].fillna(0).sum(axis=1).to_numpy()
    H[:, cls.index("repo_secured")] += snap["interbank_assets_reported"].to_numpy() - c  # outside-FI claims
    ext_total = snap["total_assets"].to_numpy() - c
    other = ext_total - H.sum(1)
    if np.any(other < -1e-6):
        raise ValueError("mapped asset classes exceed total external assets")
    H[:, cls.index("other")] = np.maximum(other, 0.0)
    E = snap["total_equity"].to_numpy()
    wholesale = snap[WHOLESALE_LINES].fillna(0).sum(axis=1).to_numpy() + (snap["interbank_liabilities_reported"].to_numpy() - r)
    ext = H.sum(1) + c - r - E
    ws = np.clip(wholesale / ext, 0.0, 1.0)
    cap = osfi.capital_snapshot(panels["capital_quarterly"], d)
    sys_ = build_system(names, L, H, E, wholesale_share=ws, rwa=cap["rwa_total"].to_numpy(),
                        cet1=cap["cet1_capital"].to_numpy(), label=f"Canadian Big Six, OSFI M4 {d.date()}")
    sys_.data_status = {
        "H": "observed (OSFI M4, mapped to classes)",
        "equity": "observed (OSFI M4 shareholders' equity incl. preferred & NCI)",
        "interbank_marginals": f"observed aggregates x calibrated within-network share theta={theta}",
        "L": l_source,
        "ext_liab": "derived from accounting identity",
        "rwa_cet1": f"observed (OSFI BCAR, quarter ending {cap['date'].max().date()})",
        "date": str(d.date()),
    }
    return sys_


def composition_table(sys_: FinancialSystem) -> pd.DataFrame:
    h = sys_.holdings_frame()
    return (h.T / h.sum(1)).T
