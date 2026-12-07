r"""Joint Eisenberg-Noe/Rogers-Veraart clearing and fire-sale contagion engine.

The engine is vectorised over a batch of S scenarios. For each scenario the
state is

* ``U[s,i,k]``  units of external asset class k held by bank i
  (marketable classes trade at a common price; illiquid classes carry a
  bank-specific post-shock valuation),
* ``P[s,k]``    marketable prices (shock x price impact),
* ``ls, lw``    stable and wholesale external liabilities (nominal),
* ``L``         interbank nominal liabilities (fixed; never "executed" during
  the iterations - see below).

Round structure (METHODOLOGY.md §7.3):

1. value external assets ``x = sum_k U P`` at current marks;
2. compute the PROVISIONAL greatest clearing vector for the current state
   (clearing payments are an equilibrium valuation of interbank claims, they
   are recomputed every round and never executed as cash flows, so no
   obligation is settled twice);
3. compute equity and the trigger variables (equity / total assets);
4. determine cash needs: deleveraging to a target equity ratio
   (Cifuentes-Ferrucci-Shin threshold rule) and wholesale-funding run-off
   (runs on weak banks); defaulted banks are in resolution and liquidate a
   share of their marketable assets;
5. meet needs from cash above the cash buffer first, then sell marketable
   assets by the selected liquidation strategy (sales cannot exceed holdings);
6. aggregate sales move prices via the inverse demand function; sales
   EXECUTE at the round's post-impact price (conservative convention); the
   remaining holdings are marked at that same price, so execution and marks
   reconcile and each price decline is charged once, to the holdings
   outstanding at the start of the round;
7. proceeds repay wholesale (then stable) external debt at par - except for
   banks in resolution, whose proceeds stay in the estate as cash;
8. repeat until sales and the default set stop changing (or max rounds; a
   non-converged scenario is flagged, never silently treated as converged).

Loss accounting identity (verified in tests):

.. math::

    \underbrace{\sum_i (E^0_i - E^{fin,+}_i)}_{\text{equity destruction}} + \underbrace{L^{ext}}_{\text{external creditor loss}}
    = \underbrace{\text{shock loss}}_{\text{exogenous}} + \underbrace{\text{fire-sale loss}}_{\text{price impact}} + \underbrace{\text{default costs}}_{\text{deadweight}}

Interbank losses are transfers inside the system and net out of this
consolidated measure - avoiding double counting.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from systemic_risk.balance_sheets.system import FinancialSystem
from systemic_risk.clearing.eisenberg_noe import _inflow, clear
from systemic_risk.fire_sales.price_impact import price_factor


@dataclass
class EngineConfig:
    alpha: float = 0.9  # fraction of external assets realised by a defaulting bank (RV)
    beta: float = 0.95  # fraction of interbank receivables realised by a defaulting bank (RV)
    fire_sales: bool = True
    impact_kind: str = "exp"
    impact_scale: float = 1.0  # multiplies every asset's lambda (market illiquidity sensitivity)
    strategy: str = "pecking"  # pecking | proportional | least_impact | optimized
    deleverage_trigger: float = 0.040  # equity / total assets below which deleveraging is forced
    deleverage_target: float = 0.045  # ratio restored by deleveraging
    relative_thresholds: bool = False  # if True, thresholds are multiples of each bank's initial ratio
    run_trigger: float = 0.030  # equity ratio below which wholesale funding runs
    run_rate: float = 0.25  # share of remaining wholesale funding withdrawn per round when running
    resolution_sale_rate: float = 0.5  # share of marketable holdings sold per round by defaulted banks
    cash_buffer: float = 0.0  # cash kept as share of initial cash (not used to repay debt)
    cash_exempt_in_default: bool = False  # if True, cash is realised at 100% in default (alpha applies to non-cash only)
    max_rounds: int = 60
    tol: float = 1e-9  # convergence tolerance relative to aggregate initial total assets
    record_path: bool = False


@dataclass
class EngineResult:
    # final state per scenario (S, n)
    default: np.ndarray
    default_round: np.ndarray  # first round of default (-1 never)
    liquidity_failure: np.ndarray  # could not meet run-off/deleveraging needs
    equity0: np.ndarray
    equity_final: np.ndarray  # x + inflow - p_bar (negative for defaulted)
    equity_plus: np.ndarray
    payments: np.ndarray
    p_bar_final: np.ndarray
    total_assets_final: np.ndarray
    # aggregates per scenario (S,)
    shock_loss: np.ndarray
    shock_loss_bank: np.ndarray  # (S, n) direct exogenous loss of each bank
    fire_sale_loss: np.ndarray
    default_costs: np.ndarray
    external_creditor_loss: np.ndarray
    interbank_loss: np.ndarray  # losses on interbank claims (transfers; reported, not added)
    equity_destruction: np.ndarray
    total_sales: np.ndarray  # CAD value of fire sales executed
    rounds: np.ndarray
    converged: np.ndarray
    price_final: np.ndarray  # (S, K) marketable price multipliers
    path: dict = field(default_factory=dict)

    @property
    def n_defaults(self) -> np.ndarray:
        return self.default.sum(axis=1)

    @property
    def systemic_loss(self) -> np.ndarray:
        """Primary consolidated loss = equity destruction + external creditor loss."""
        return self.equity_destruction + self.external_creditor_loss

    @property
    def fundamental_default(self) -> np.ndarray:
        """Banks whose DIRECT shock loss alone exhausts initial equity (default in isolation)."""
        return self.shock_loss_bank >= self.equity0

    @property
    def contagion_default(self) -> np.ndarray:
        return self.default & ~self.fundamental_default

    @property
    def deadweight_loss(self) -> np.ndarray:
        return self.fire_sale_loss + self.default_costs

    def accounting_gap(self) -> np.ndarray:
        return self.systemic_loss - (self.shock_loss + self.fire_sale_loss + self.default_costs)


def _sell_plan(V: np.ndarray, R: np.ndarray, lam: np.ndarray, strategy: str, ranks: np.ndarray) -> np.ndarray:
    """Value to sell per marketable non-cash class. V (S,n,m) values available, R (S,n) target.
    Returns sales s (S,n,m) with 0 <= s <= V and sum_k s = min(R, sum V)."""
    R = np.minimum(R, V.sum(-1))
    if strategy == "proportional":
        tot = V.sum(-1)
        f = np.divide(R, tot, out=np.zeros_like(R), where=tot > 0)
        return V * f[..., None]
    if strategy in ("pecking", "least_impact"):
        if strategy == "pecking":
            order = np.broadcast_to(np.argsort(ranks, kind="stable"), V.shape)
        else:
            # own marginal MTM cost of selling one unit of k: lam_k * (own holdings of k)
            order = np.argsort(lam[None, None, :] * V, axis=-1, kind="stable")
        Vo = np.take_along_axis(V, order, -1)
        before = np.cumsum(Vo, -1) - Vo
        so = np.clip(R[..., None] - before, 0.0, Vo)
        s = np.empty_like(so)
        np.put_along_axis(s, order, so, -1)
        return s
    if strategy == "optimized":
        # min sum_k lam_k (V_k s_k + s_k^2 / 2) s.t. sum s = R, 0 <= s <= V  (convex; KKT water-filling)
        lam_ = np.maximum(lam, 1e-9)[None, None, :]  # zero-impact classes are (almost) free to sell
        lo = np.zeros_like(R)
        hi = np.max(lam_ * 2 * V, axis=-1) + 1e-9
        for _ in range(60):
            nu = 0.5 * (lo + hi)
            s = np.clip(nu[..., None] / lam_ - V, 0.0, V)
            over = s.sum(-1) > R
            hi = np.where(over, nu, hi)
            lo = np.where(over, lo, nu)
        s = np.clip(hi[..., None] / lam_ - V, 0.0, V)
        tot = s.sum(-1)
        return s * np.divide(R, tot, out=np.zeros_like(R), where=tot > 0)[..., None]
    raise ValueError(f"unknown liquidation strategy {strategy!r}")


def run_contagion(
    system: FinancialSystem,
    class_multiplier: np.ndarray,
    bank_multiplier: np.ndarray | None = None,
    cfg: EngineConfig | None = None,
    L: np.ndarray | None = None,
) -> EngineResult:
    """Run the joint clearing / fire-sale cascade for a batch of shocks.

    Parameters
    ----------
    class_multiplier : (S, K) gross return of each external asset class
        (marketable classes: common price shock; illiquid classes: common factor).
    bank_multiplier : (S, n) optional idiosyncratic multiplier applied to each
        bank's ILLIQUID classes only (keeps marketable prices common).
    L : optional interbank matrix overriding ``system.L`` (network ensembles).
    """
    cfg = cfg or EngineConfig()
    L = system.L if L is None else np.asarray(L, float)
    G = np.atleast_2d(np.asarray(class_multiplier, float))
    S, K = G.shape
    n = system.n
    if K != system.K:
        raise ValueError("class_multiplier has wrong number of asset classes")
    if np.any(G < 0):
        raise ValueError("gross returns must be non-negative")
    mk = system.marketable_mask
    cash_k = system.class_index("cash")
    sell_idx = np.where(mk & (np.arange(K) != cash_k))[0]
    lam = system.impact[sell_idx] * cfg.impact_scale
    ranks = np.array([system.asset_classes[k].liquidity_rank for k in sell_idx])

    # --- initial state
    H = system.H
    U = np.broadcast_to(H, (S, n, K)).copy()  # units (CAD bn at initial price)
    Pm0 = G[:, mk]  # post-shock marketable prices (S, m_all)
    Ps = np.ones((S, K))
    Ps[:, mk] = Pm0
    Ps[:, cash_k] = 1.0
    PR = np.broadcast_to(G[:, None, :], (S, n, K)).copy()
    if bank_multiplier is not None:
        B = np.atleast_2d(np.asarray(bank_multiplier, float))
        PR[:, :, ~mk] *= B[:, :, None]
    PR[:, :, cash_k] = 1.0
    shock_loss_bank = (H[None] * (1.0 - PR)).sum(axis=2)
    shock_loss = shock_loss_bank.sum(1)
    ls = np.broadcast_to(system.ext_liab_stable, (S, n)).copy()
    lw = np.broadcast_to(system.ext_liab_wholesale, (S, n)).copy()
    ext0 = (ls + lw).copy()
    E0 = np.broadcast_to(system.equity, (S, n)).copy()
    TA0 = system.total_assets
    ratio0 = system.equity / TA0
    trig = cfg.deleverage_trigger * (ratio0 if cfg.relative_thresholds else 1.0)
    targ = cfg.deleverage_target * (ratio0 if cfg.relative_thresholds else 1.0)
    run_trig = cfg.run_trigger * (ratio0 if cfg.relative_thresholds else 1.0)
    cash_floor = cfg.cash_buffer * H[:, cash_k]
    Lrow = L.sum(1)
    tol_abs = cfg.tol * float(TA0.sum())

    Q = np.zeros((S, len(sell_idx)))  # cumulative units sold per class
    repaid = np.zeros((S, n))
    fs_loss = np.zeros(S)
    total_sales = np.zeros(S)
    default_round = -np.ones((S, n), int)
    liq_fail = np.zeros((S, n), bool)
    active = np.ones(S, bool)
    rounds = np.zeros(S, int)
    prev_D = np.zeros((S, n), bool)
    path: dict[str, list] = {"x": [], "equity": [], "default": [], "prices": [], "sales": [], "payments": []}

    def _clear(idx):
        x = (U[idx] * PR[idx]).sum(-1)
        pb = Lrow[None] + ls[idx] + lw[idx]
        Pi = np.divide(L[None], pb[:, :, None], out=np.zeros((len(idx), n, n)), where=pb[:, :, None] > 0)
        res = clear(x, Pi, pb, _alpha_eff(idx), cfg.beta)
        inflow = _inflow(res.p, Pi)
        return x, pb, Pi, res, inflow

    def _alpha_eff(idx):
        """Scalar alpha, or bank-specific alpha such that alpha_eff * x = alpha * (x - cash) + cash."""
        if not cfg.cash_exempt_in_default:
            return cfg.alpha
        x = (U[idx] * PR[idx]).sum(-1)
        cash = U[idx][:, :, cash_k]
        return np.divide(cfg.alpha * (x - cash) + cash, x, out=np.ones_like(x), where=x > 0)

    for t in range(cfg.max_rounds):
        idx = np.where(active)[0]
        if idx.size == 0:
            break
        x, pb, Pi, res, inflow = _clear(idx)
        D = res.default | prev_D[idx]  # resolution is absorbing within the cascade
        newD = D & ~prev_D[idx]
        dr = default_round[idx]
        dr[newD] = t
        default_round[idx] = dr
        prev_D[idx] = D
        eq = x + inflow - pb
        TA = x + inflow
        ratio = np.divide(eq, TA, out=np.zeros_like(eq), where=TA > 0)
        if cfg.record_path:
            path["x"].append(x.copy())
            path["equity"].append(eq.copy())
            path["default"].append(D.copy())
            path["payments"].append(res.p.copy())
        if not cfg.fire_sales:
            rounds[idx] = t + 1
            active[idx] = False
            break
        # ---- cash needs (solvent banks): deleveraging + wholesale run-off
        solvent = ~D
        delever = np.where(solvent & (ratio < trig), np.maximum(TA - np.maximum(eq, 0) / targ, 0.0), 0.0)
        delever = np.minimum(delever, ls[idx] + lw[idx])  # cannot repay more debt than outstanding
        runoff = np.where(solvent & (ratio < run_trig), cfg.run_rate * lw[idx], 0.0)
        need = np.maximum(delever, runoff)  # run-off repayments also delever; avoid double counting
        cash = U[idx][:, :, cash_k]
        avail_cash = np.maximum(cash - cash_floor[None], 0.0)
        use_cash = np.minimum(avail_cash, need)
        to_raise = need - use_cash
        # ---- resolution sales of defaulted banks
        Ui = U[idx]
        Pcur = Ps[idx][:, sell_idx] * price_factor(Q[idx], lam, cfg.impact_kind)
        Vsell = Ui[:, :, sell_idx] * Pcur[:, None, :]
        res_sale = np.where(D, cfg.resolution_sale_rate * Vsell.sum(-1), 0.0)
        to_raise = np.where(D, res_sale, to_raise)
        plan = _sell_plan(Vsell, to_raise, lam, cfg.strategy, ranks)  # value at pre-impact price
        units_sold = np.divide(plan, Pcur[:, None, :], out=np.zeros_like(plan), where=Pcur[:, None, :] > 0)
        units_sold = np.minimum(units_sold, Ui[:, :, sell_idx])
        dQ = units_sold.sum(1)
        Qnew = Q[idx] + dQ
        Pnew = Ps[idx][:, sell_idx] * price_factor(Qnew, lam, cfg.impact_kind)
        # fire-sale MTM loss: price decline on all holdings outstanding at the start of the round
        fs_loss[idx] += (Ui[:, :, sell_idx] * (Pcur - Pnew)[:, None, :]).sum(axis=(1, 2))
        proceeds = (units_sold * Pnew[:, None, :]).sum(-1)  # executed at post-impact price
        total_sales[idx] += proceeds.sum(-1)
        Ui[:, :, sell_idx] -= units_sold
        Ui[:, :, cash_k] += proceeds
        # ---- repay external debt (solvent banks only), wholesale first
        pay = np.where(D, 0.0, np.minimum(need, np.maximum(Ui[:, :, cash_k] - cash_floor[None], 0.0)))
        liq_fail[idx] |= solvent & (need - pay > 1e-9 * np.maximum(1.0, need)) & (to_raise > Vsell.sum(-1) - 1e-12)
        Ui[:, :, cash_k] -= pay
        lw_i = lw[idx]
        ls_i = ls[idx]
        pw = np.minimum(pay, lw_i)
        lw_i -= pw
        ls_i -= pay - pw
        lw[idx] = lw_i
        ls[idx] = ls_i
        repaid[idx] += pay
        U[idx] = Ui
        Q[idx] = Qnew
        PRi = PR[idx]
        PRi[:, :, sell_idx] = Pnew[:, None, :]
        PR[idx] = PRi
        if cfg.record_path:
            path["prices"].append(Pnew.copy())
            path["sales"].append(proceeds.copy())
        rounds[idx] = t + 1
        done = (proceeds.sum(-1) + pay.sum(-1) < tol_abs) & ~newD.any(-1)
        active[idx[done]] = False

    converged = ~active
    # ---- final clearing on the terminal state
    allidx = np.arange(S)
    x, pb, Pi, res, inflow = _clear(allidx)
    # Final default set = defaults in the terminal clearing equilibrium. (Banks that were
    # in resolution earlier remain in default in practice because their asset values only
    # fall; using the terminal equilibrium keeps the loss identity exact.)
    D = res.default
    newD = D & (default_round < 0)
    default_round[newD] = rounds[np.where(newD)[0]]
    eq = x + inflow - pb
    eq_plus = np.where(D, 0.0, np.maximum(eq, 0.0))
    ext_share = np.divide(ls + lw, pb, out=np.zeros_like(pb), where=pb > 0)
    pay_ext = res.p * ext_share
    ext_loss = (ext0 - repaid - pay_ext).sum(-1)
    rec = np.divide(res.p, pb, out=np.ones_like(pb), where=pb > 0)
    ib_loss = ((1 - rec) @ L).sum(-1)
    realised_loss_ext = (1 - _alpha_eff(allidx)) * x
    dc = np.where(res.default, realised_loss_ext + (1 - cfg.beta) * inflow, 0.0).sum(-1)
    price_final = np.ones((S, K))
    price_final[:, mk] = Pm0
    price_final[:, sell_idx] = Ps[:, sell_idx] * price_factor(Q, lam, cfg.impact_kind)
    return EngineResult(
        default=D, default_round=default_round, liquidity_failure=liq_fail, equity0=E0, equity_final=eq,
        equity_plus=eq_plus, payments=res.p, p_bar_final=pb, total_assets_final=x + inflow,
        shock_loss=shock_loss, shock_loss_bank=shock_loss_bank, fire_sale_loss=fs_loss, default_costs=dc, external_creditor_loss=ext_loss,
        interbank_loss=ib_loss, equity_destruction=(E0 - eq_plus).sum(-1), total_sales=total_sales,
        rounds=rounds, converged=converged, price_final=price_final,
        path={k: v for k, v in path.items() if v} if cfg.record_path else {},
    )
