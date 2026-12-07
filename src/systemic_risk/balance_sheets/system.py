r"""Balance-sheet representation of a financial system.

Stylised balance sheet of institution :math:`i` (all amounts at initial prices):

.. math::

    \underbrace{\sum_k H_{ik}}_{\text{external assets}} + \underbrace{\sum_j L_{ji}}_{\text{interbank assets}}
    = \underbrace{\ell^{ext}_i}_{\text{external liabilities}} + \underbrace{\sum_j L_{ij}}_{\text{interbank liabilities}} + E_i

* ``L[i, j]`` is what ``i`` owes ``j`` (debtor -> creditor).
* ``H[i, k]`` is the CAD value of i's holding of external asset class ``k`` at
  the initial price :math:`P_k(0) = 1`; it therefore also equals the number of
  "units" held (a unit is CAD 1bn of the asset at its initial price).
* Equity ``E`` is not stored independently: it is DERIVED from the identity,
  which makes the accounting identity hold by construction. Construction
  helpers solve for the external liabilities that deliver a target equity
  and raise if that would require negative liabilities.

External liabilities are split into stable funding (retail deposits etc.)
and runnable wholesale funding; only the latter can be withdrawn in the
funding-run mechanism of :mod:`systemic_risk.fire_sales`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class AssetClass:
    """External asset class. ``marketable`` classes can be sold in fire sales."""

    name: str
    marketable: bool
    impact: float = 0.0  # price-impact coefficient lambda_k per CAD bn of cumulative sales
    liquidity_rank: int = 99  # lower = sold first under the pecking-order strategy
    description: str = ""


# Default asset-class taxonomy used for Canadian calibration and synthetic experiments.
# Price-impact coefficients are CALIBRATED ASSUMPTIONS (METHODOLOGY.md §7.2), not estimates.
# They are anchored on the price decline caused by CAD 100bn of cumulative sales
# (exponential law: lambda = -ln(1 - d) / 100): gov bonds d = 0.5%, corporate
# bonds d = 3%, equities d = 2%. Short-term secured claims (reverse repos, call
# loans, deposits at other FIs) are liquidated by NOT ROLLING THEM OVER: they
# return cash at par, so they carry no price impact (lambda = 0) but are a
# finite liquidity source.
def _lam(d: float) -> float:
    import math

    return -math.log(1 - d) / 100.0


DEFAULT_ASSET_CLASSES: tuple[AssetClass, ...] = (
    AssetClass("cash", True, 0.0, 0, "cash, central-bank reserves"),
    AssetClass("gov_bonds", True, _lam(0.005), 2, "Government of Canada / provincial / municipal securities"),
    AssetClass("repo_secured", True, 0.0, 1, "reverse repos, call loans, claims on FIs outside the network (run off at par)"),
    AssetClass("corp_bonds", True, _lam(0.03), 3, "corporate and other debt securities"),
    AssetClass("equities", True, _lam(0.02), 4, "equity securities"),
    AssetClass("res_mortgages", False, 0.0, 99, "residential mortgages (illiquid loan book)"),
    AssetClass("cre", False, 0.0, 99, "non-residential (commercial) mortgages"),
    AssetClass("corp_loans", False, 0.0, 99, "business and government loans"),
    AssetClass("consumer_loans", False, 0.0, 99, "non-mortgage loans to individuals"),
    AssetClass("other", False, 0.0, 99, "derivatives, goodwill and other assets (not shocked)"),
)


@dataclass
class FinancialSystem:
    names: list[str]
    L: np.ndarray  # (n, n) interbank nominal liabilities, L[i, j] = i owes j
    H: np.ndarray  # (n, K) external asset holdings, CAD at initial prices
    ext_liab_stable: np.ndarray  # (n,) stable external liabilities (deposits, etc.)
    ext_liab_wholesale: np.ndarray  # (n,) runnable wholesale external funding
    asset_classes: tuple[AssetClass, ...] = DEFAULT_ASSET_CLASSES
    rwa: np.ndarray | None = None  # (n,) risk-weighted assets, if observed
    cet1: np.ndarray | None = None  # (n,) CET1 capital, if observed
    data_status: dict[str, str] = field(default_factory=dict)  # field -> observed/reconstructed/...
    label: str = ""

    # ------------------------------------------------------------------ basics
    def __post_init__(self) -> None:
        self.L = np.asarray(self.L, dtype=float)
        self.H = np.asarray(self.H, dtype=float)
        self.ext_liab_stable = np.asarray(self.ext_liab_stable, dtype=float)
        self.ext_liab_wholesale = np.asarray(self.ext_liab_wholesale, dtype=float)
        n = len(self.names)
        if self.L.shape != (n, n):
            raise ValueError(f"L must be ({n},{n}), got {self.L.shape}")
        if self.H.shape != (n, len(self.asset_classes)):
            raise ValueError(f"H must be ({n},{len(self.asset_classes)}), got {self.H.shape}")

    @property
    def n(self) -> int:
        return len(self.names)

    @property
    def K(self) -> int:
        return len(self.asset_classes)

    @property
    def ext_liab(self) -> np.ndarray:
        return self.ext_liab_stable + self.ext_liab_wholesale

    @property
    def external_assets(self) -> np.ndarray:
        return self.H.sum(axis=1)

    @property
    def interbank_assets(self) -> np.ndarray:
        return self.L.sum(axis=0)

    @property
    def interbank_liabilities(self) -> np.ndarray:
        return self.L.sum(axis=1)

    @property
    def total_assets(self) -> np.ndarray:
        return self.external_assets + self.interbank_assets

    @property
    def total_liabilities(self) -> np.ndarray:
        return self.ext_liab + self.interbank_liabilities

    @property
    def equity(self) -> np.ndarray:
        return self.total_assets - self.total_liabilities

    @property
    def p_bar(self) -> np.ndarray:
        """Total nominal liabilities (interbank + external) - Eisenberg-Noe p-bar."""
        return self.total_liabilities

    @property
    def leverage(self) -> np.ndarray:
        """Total assets / equity (accounting leverage, NOT a regulatory ratio)."""
        return self.total_assets / self.equity

    @property
    def marketable_mask(self) -> np.ndarray:
        return np.array([a.marketable for a in self.asset_classes])

    @property
    def impact(self) -> np.ndarray:
        return np.array([a.impact for a in self.asset_classes])

    def class_index(self, name: str) -> int:
        return [a.name for a in self.asset_classes].index(name)

    # ------------------------------------------------------------- validation
    def validate(self, atol: float = 1e-8, require_positive_equity: bool = True) -> None:
        """Raise ``ValueError`` if the balance sheets are economically inconsistent."""
        problems = []
        if np.any(self.L < -atol):
            problems.append("negative interbank liabilities")
        if np.any(np.abs(np.diag(self.L)) > atol):
            problems.append("non-zero diagonal in L (self-lending)")
        if np.any(self.H < -atol):
            problems.append("negative external asset holdings")
        if np.any(self.ext_liab_stable < -atol) or np.any(self.ext_liab_wholesale < -atol):
            problems.append("negative external liabilities")
        if require_positive_equity and np.any(self.equity <= 0):
            problems.append(f"non-positive equity at {[self.names[i] for i in np.where(self.equity <= 0)[0]]}")
        gap = self.total_assets - (self.total_liabilities + self.equity)
        if np.max(np.abs(gap)) > atol * max(1.0, float(np.max(self.total_assets))):
            problems.append("accounting identity violated")
        if not np.all(np.isfinite(self.L)) or not np.all(np.isfinite(self.H)):
            problems.append("non-finite entries")
        if problems:
            raise ValueError("; ".join(problems))

    # ------------------------------------------------------------ transforms
    def copy(self, **changes) -> FinancialSystem:
        base = replace(self, L=self.L.copy(), H=self.H.copy(), ext_liab_stable=self.ext_liab_stable.copy(),
                       ext_liab_wholesale=self.ext_liab_wholesale.copy(), data_status=dict(self.data_status))
        return replace(base, **changes) if changes else base

    def with_capital_injection(self, c: np.ndarray) -> FinancialSystem:
        """Equity recapitalisation: injected capital is held as CASH and raises equity
        one-for-one (assets and equity both increase by ``c``; liabilities unchanged).

        This is a hypothetical injection, not a change in regulatory requirements
        (which could induce endogenous changes in lending/asset composition - see
        METHODOLOGY.md §11.1).
        """
        c = np.asarray(c, dtype=float)
        if c.shape != (self.n,) or np.any(c < -1e-12):
            raise ValueError("capital injection must be a non-negative vector of length n")
        H = self.H.copy()
        H[:, self.class_index("cash")] += c
        return self.copy(H=H)

    def with_liquidity_assistance(self, a: np.ndarray) -> FinancialSystem:
        """Emergency liquidity assistance: central bank LENDS cash ``a`` (assets +a,
        liabilities +a, equity unchanged). Contrast with :meth:`with_capital_injection`.
        Modelled as stable (non-runnable) external funding."""
        a = np.asarray(a, dtype=float)
        H = self.H.copy()
        H[:, self.class_index("cash")] += a
        return self.copy(H=H, ext_liab_stable=self.ext_liab_stable + a)

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "external_assets": self.external_assets,
                "interbank_assets": self.interbank_assets,
                "total_assets": self.total_assets,
                "interbank_liabilities": self.interbank_liabilities,
                "external_liabilities": self.ext_liab,
                "wholesale_funding": self.ext_liab_wholesale,
                "equity": self.equity,
                "equity_to_assets": self.equity / self.total_assets,
                "marketable_assets": self.H[:, self.marketable_mask].sum(axis=1),
            },
            index=self.names,
        )

    def holdings_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.H, index=self.names, columns=[a.name for a in self.asset_classes])


def build_system(
    names: list[str],
    L: np.ndarray,
    H: np.ndarray,
    equity: np.ndarray,
    wholesale_share: float | np.ndarray = 0.3,
    asset_classes: tuple[AssetClass, ...] = DEFAULT_ASSET_CLASSES,
    **kwargs,
) -> FinancialSystem:
    """Construct a consistent system by solving for external liabilities.

    ``ext_liab = external assets + interbank assets - interbank liabilities - equity``.
    Raises if the implied external liabilities are negative (the requested
    equity is infeasible given the assets and interbank liabilities).
    """
    L = np.asarray(L, float)
    H = np.asarray(H, float)
    equity = np.asarray(equity, float)
    ext = H.sum(1) + L.sum(0) - L.sum(1) - equity
    if np.any(ext < -1e-9):
        bad = [names[i] for i in np.where(ext < -1e-9)[0]]
        raise ValueError(f"infeasible balance sheets: negative external liabilities required for {bad}")
    ext = np.maximum(ext, 0.0)
    ws = np.broadcast_to(np.asarray(wholesale_share, float), ext.shape)
    sys_ = FinancialSystem(list(names), L, H, ext * (1 - ws), ext * ws, asset_classes, **kwargs)
    sys_.validate()
    return sys_
