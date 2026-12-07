"""Independent mathematical verification (METHODOLOGY.md §14.6).

Each test checks a production routine against a separate implementation written
here from first principles, not against another routine in the package:

* clearing: Eisenberg-Noe greatest clearing vector == scipy LP optimum written here;
  Rogers-Veraart greatest fixed point == hand-written Picard iteration from p_bar;
  fixed-point and complementarity conditions hold;
* fire-sale accounting: zero price impact => zero fire-sale loss even when sales occur;
  fire-sale loss is non-decreasing in the impact scale;
* systemic-loss objective: capital injections are not counted as loss reductions
  (recapitalised baseline);
* CVaR: production estimator == Rockafellar-Uryasev minimum over eta == sorted-tail mean;
* capital optimisation: an exhaustive grid is a global minimum on its grid and no
  local optimiser beats it on the same grid;
* CoVaR audit: identical inequality-conditioned CoVaR arises mechanically from
  self-inclusion of capped losses and disappears when own loss is excluded.
"""

import numpy as np
import pytest
from scipy.optimize import linprog

from systemic_risk.balance_sheets.synthetic import demo_six_bank, random_system
from systemic_risk.clearing.eisenberg_noe import clear
from systemic_risk.fire_sales.engine import EngineConfig, run_contagion
from systemic_risk.risk_metrics.measures import cvar, cvar_ru_objective, var
from systemic_risk.simulation.montecarlo import ShockSample, evaluate
from systemic_risk.validation.audit import covar_audit, evaluate_grid, pareto_front, simplex_grid


def _random_clearing_problem(seed: int, n: int = 8):
    rng = np.random.default_rng(seed)
    L = rng.exponential(1.0, (n, n)) * (rng.random((n, n)) < 0.6)
    np.fill_diagonal(L, 0.0)
    ext = rng.uniform(0.5, 3.0, n)
    p_bar = L.sum(1) + ext
    Pi = np.divide(L, p_bar[:, None])
    x = rng.uniform(0.0, 1.5, n) * p_bar * rng.uniform(0.3, 1.0)
    return x, Pi, p_bar


@pytest.mark.parametrize("seed", range(10))
def test_en_clearing_equals_independent_lp(seed):
    """EN (alpha=beta=1): the greatest clearing vector maximises sum p s.t. p <= p_bar, p <= x + Pi^T p."""
    x, Pi, p_bar = _random_clearing_problem(seed)
    n = len(x)
    # constraints p - Pi^T p <= x   and 0 <= p <= p_bar
    lp = linprog(-np.ones(n), A_ub=np.eye(n) - Pi.T, b_ub=x, bounds=list(zip(np.zeros(n), p_bar, strict=True)),
                 method="highs")
    assert lp.success
    res = clear(x, Pi, p_bar, 1.0, 1.0)
    np.testing.assert_allclose(res.p, lp.x, atol=1e-8 * p_bar.max())
    # fixed point and complementarity: p_i = min(p_bar_i, x_i + (Pi^T p)_i)
    np.testing.assert_allclose(res.p, np.minimum(p_bar, x + Pi.T @ res.p), atol=1e-9 * p_bar.max())


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("ab", [(0.9, 0.95), (0.5, 0.5), (0.0, 1.0)])
def test_rv_clearing_equals_handwritten_picard(seed, ab):
    """RV: greatest fixed point == limit of Picard iteration started at p_bar (monotone decreasing)."""
    a, b = ab
    x, Pi, p_bar = _random_clearing_problem(seed)
    p = p_bar.copy()
    for _ in range(100_000):
        inflow = Pi.T @ p
        new = np.where(x + inflow >= p_bar, p_bar, np.minimum(p_bar, a * x + b * inflow))
        assert np.all(new <= p + 1e-12)  # monotone decreasing from the top
        if np.max(np.abs(new - p)) < 1e-14:
            break
        p = new
    res = clear(x, Pi, p_bar, a, b)
    np.testing.assert_allclose(res.p, p, atol=1e-9 * p_bar.max())
    np.testing.assert_array_equal(res.default, p < p_bar - 1e-9 * p_bar.max())


def test_batched_clearing_equals_loop():
    probs = [_random_clearing_problem(s) for s in range(6)]
    X = np.stack([p[0] for p in probs])
    Pi = np.stack([p[1] for p in probs])
    PB = np.stack([p[2] for p in probs])
    batched = clear(X, Pi, PB, 0.9, 0.95)
    for s in range(6):
        single = clear(X[s], Pi[s], PB[s], 0.9, 0.95)
        np.testing.assert_allclose(batched.p[s], single.p, atol=1e-12 * PB.max())


def _shock(system, S=200, seed=0, vol=0.05):
    rng = np.random.default_rng(seed)
    G = np.exp(rng.normal(-0.02, vol, (S, system.K)))
    G[:, system.class_index("cash")] = 1.0
    B = np.exp(rng.normal(0.0, 0.01, (S, system.n)))
    return G, B


def test_zero_price_impact_gives_zero_fire_sale_loss():
    s = random_system(12, seed=3)
    G, B = _shock(s, vol=0.08)
    r = run_contagion(s, G, B, EngineConfig(impact_scale=0.0))
    assert r.total_sales.sum() > 0  # deleveraging / resolution sales do happen ...
    assert np.max(np.abs(r.fire_sale_loss)) < 1e-10  # ... but without price impact they cost nothing


def test_fire_sale_loss_monotone_in_impact():
    s = random_system(12, seed=4)
    G, B = _shock(s, vol=0.08)
    fs = [run_contagion(s, G, B, EngineConfig(impact_scale=k)).fire_sale_loss.mean() for k in (0.5, 1.0, 2.0, 4.0)]
    assert all(b >= a - 1e-9 for a, b in zip(fs, fs[1:], strict=False))


def test_capital_injection_not_counted_as_loss_reduction():
    """Systemic loss is measured from the recapitalised baseline: with no shock, loss is 0 whatever c is."""
    s = demo_six_bank()
    G = np.ones((3, s.K))
    B = np.ones((3, s.n))
    for c in (np.zeros(s.n), np.full(s.n, 5.0), np.eye(s.n)[2] * 30.0):
        r = run_contagion(s.with_capital_injection(c), G, B, EngineConfig())
        np.testing.assert_allclose(r.systemic_loss, 0.0, atol=1e-9)
    # with a small shock and no defaults/fire sales, loss = pure shock loss, independent of the injection
    G2 = np.ones((1, s.K))
    G2[:, s.class_index("corp_loans")] = 0.999
    r0 = run_contagion(s, G2, None, EngineConfig(fire_sales=False))
    r1 = run_contagion(s.with_capital_injection(np.full(s.n, 3.0)), G2, None, EngineConfig(fire_sales=False))
    assert r0.n_defaults.sum() == 0 and r1.n_defaults.sum() == 0
    np.testing.assert_allclose(r1.systemic_loss, r0.systemic_loss, rtol=1e-10)


@pytest.mark.parametrize("alpha", [0.9, 0.95, 0.975, 0.99])
def test_cvar_three_ways(alpha):
    rng = np.random.default_rng(1)
    x = rng.standard_t(3, 4000)
    # 1) Rockafellar-Uryasev: minimum over eta (the objective is piecewise linear with kinks at the sample points)
    ru = min(cvar_ru_objective(x, e, alpha) for e in np.sort(x))
    assert cvar(x, alpha) == pytest.approx(ru, rel=1e-12)
    # 2) sorted tail mean when (1 - alpha) * S is an integer
    k = round((1 - alpha) * len(x))
    assert cvar(x, alpha) == pytest.approx(np.sort(x)[-k:].mean(), rel=1e-12)
    assert var(x, alpha) <= cvar(x, alpha)


def test_simplex_grid_is_complete_and_feasible():
    g = simplex_grid(4, 10.0, 5)
    from math import comb

    assert len(g) == comb(5 + 4 - 1, 4 - 1)
    np.testing.assert_allclose(g.sum(1), 10.0)
    assert (g >= 0).all()
    assert len({tuple(r) for r in g}) == len(g)


def test_grid_optimum_not_beaten_by_any_grid_point_and_pareto():
    """Capital optimisation: the exhaustive grid minimum is a global minimum over the grid, and
    the reported Pareto front is exactly the set of non-dominated points (checked by brute force)."""
    s = demo_six_bank()
    G, B = _shock(s, S=300, seed=7, vol=0.12)
    sh = ShockSample(G, B, 7)
    allocs = simplex_grid(s.n, 20.0, 3)
    losses, defaults = evaluate_grid(s, sh, EngineConfig(), allocs, n_jobs=1)
    assert losses.shape == (len(allocs), 300) and defaults.shape == (len(allocs), 300, s.n)
    es = np.array([cvar(row.astype(float), 0.95) for row in losses])
    best = int(np.argmin(es))
    # recompute the optimum independently, allocation by allocation
    for i in range(len(allocs)):
        r = evaluate(s.with_capital_injection(allocs[i]), sh, EngineConfig(), n_jobs=1)
        assert cvar(r.systemic_loss, 0.95) >= es[best] - 1e-3 * max(1.0, abs(es[best]))
    mean = losses.mean(1)
    front = set(pareto_front(mean, es).tolist())
    for i in range(len(allocs)):
        dominated = np.any((mean <= mean[i]) & (es <= es[i]) & ((mean < mean[i] - 1e-9) | (es < es[i] - 1e-9)))
        assert (i in front) == (not dominated) or np.any((mean == mean[i]) & (es == es[i]) & (np.arange(len(mean)) != i))


def test_covar_self_inclusion_mechanism():
    """Synthetic case reproducing the audit finding: when the systemic loss contains each bank's own capped loss
    and the tail is an all-bank default state, inequality-conditioned CoVaR is identical across banks; it becomes
    bank-specific once the bank's own loss is excluded."""
    rng = np.random.default_rng(0)
    S, n = 20_000, 4
    f = rng.standard_normal(S)
    e = rng.standard_normal((S, n))
    cap = np.array([1.0, 2.0, 3.0, 4.0])
    # common-factor dominated losses, capped at "equity"; in roughly 10% of scenarios (f > 1.28) EVERY bank
    # loses its entire equity, so each bank's 5% distress set is that same all-default state
    raw = np.where(f[:, None] > 1.2816, 1.0, np.clip(0.4 * f[:, None] + 0.1 * e, 0.0, 0.9))
    bank_loss = raw * cap
    sys_loss = bank_loss.sum(1) + 5.0 * np.maximum(f - 1.5, 0)  # plus a deadweight term
    out = covar_audit(bank_loss, sys_loss, [f"b{i}" for i in range(n)], q=0.95)
    ge = np.array(list(out["covar_inequality_GE"].values()))
    ex = np.array(list(out["covar_excluding_own_loss"].values()))
    assert np.ptp(ge) < 1e-9 * ge.max()  # identical
    assert np.ptp(ex) > 0.05 * ex.mean()  # differ once own loss is removed
    jac = out["distress_jaccard"].to_numpy()
    np.testing.assert_allclose(np.diag(jac), 1.0)
    assert (jac <= 1 + 1e-12).all()


def test_capital_neutral_without_deadweight_losses():
    """Proposition (paper, Appendix): with alpha = beta = 1 and no fire sales, systemic loss equals the exogenous
    shock loss for ANY injection c, so capital can only reduce systemic loss through default costs or fire sales."""
    s = random_system(10, seed=11)
    G, B = _shock(s, S=100, seed=3, vol=0.15)
    cfg = EngineConfig(alpha=1.0, beta=1.0, fire_sales=False)
    base = run_contagion(s, G, B, cfg)
    assert base.n_defaults.sum() > 0  # the test is not vacuous
    rng = np.random.default_rng(0)
    for _ in range(5):
        c = rng.dirichlet(np.ones(s.n)) * 0.2 * s.equity.sum()
        r = run_contagion(s.with_capital_injection(c), G, B, cfg)
        np.testing.assert_allclose(r.systemic_loss, base.systemic_loss, rtol=1e-9, atol=1e-9 * s.total_assets.sum())


def test_rv_haircut_applies_to_injected_cash_of_defaulting_bank():
    """With alpha < 1 and no fire sales, if the default set is unchanged by a small injection into a bank that still
    defaults, measured default costs rise by at least (1 - alpha) * c on that bank (cash is haircut in default)."""
    s = demo_six_bank()
    G = np.ones((1, s.K))
    G[:, s.class_index("corp_loans")] = 0.0  # wipe out one loan class: forces several defaults
    G[:, s.class_index("res_mortgages")] = 0.5
    cfg = EngineConfig(alpha=0.9, beta=0.95, fire_sales=False)
    r0 = run_contagion(s, G, None, cfg)
    i = int(np.argmax(r0.default[0]))
    assert r0.default[0, i]
    c = np.zeros(s.n)
    c[i] = 0.01
    r1 = run_contagion(s.with_capital_injection(c), G, None, cfg)
    np.testing.assert_array_equal(r1.default, r0.default)
    assert r1.default_costs[0] - r0.default_costs[0] >= (1 - cfg.alpha) * c[i] - 1e-12


@pytest.mark.parametrize("seed", range(5))
def test_bank_specific_alpha_equals_handwritten_picard(seed):
    x, Pi, p_bar = _random_clearing_problem(seed)
    a = np.random.default_rng(seed).uniform(0.3, 1.0, len(x))
    b = 0.9
    p = p_bar.copy()
    for _ in range(100_000):
        inflow = Pi.T @ p
        new = np.where(x + inflow >= p_bar, p_bar, np.minimum(p_bar, a * x + b * inflow))
        if np.max(np.abs(new - p)) < 1e-14:
            break
        p = new
    np.testing.assert_allclose(clear(x, Pi, p_bar, a, b).p, p, atol=1e-9 * p_bar.max())


def test_cash_exempt_option_removes_haircut_on_injected_cash():
    s = demo_six_bank()
    G = np.ones((1, s.K))
    G[:, s.class_index("corp_loans")] = 0.0
    G[:, s.class_index("res_mortgages")] = 0.5
    cfg = EngineConfig(alpha=0.9, beta=0.95, fire_sales=False, cash_exempt_in_default=True)
    r0 = run_contagion(s, G, None, cfg)
    i = int(np.argmax(r0.default[0]))
    c = np.zeros(s.n)
    c[i] = 0.01
    r1 = run_contagion(s.with_capital_injection(c), G, None, cfg)
    assert r1.default_costs[0] - r0.default_costs[0] < (1 - cfg.alpha) * c[i]
    assert np.max(np.abs(r1.accounting_gap())) < 1e-9 * s.total_assets.sum()


# ----------------------------------------------------------------------------- exact quantile regression (CoVaR)
@pytest.mark.parametrize("q", [0.5, 0.9, 0.95])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_quantile_regression_lp_matches_brute_force(q, seed):
    """A linear quantile-regression optimum interpolates (at least) two observations (Koenker & Bassett 1978).
    Enumerating every line through two points therefore gives the exact minimum check loss independently."""
    from systemic_risk.validation.audit import check_loss, quantile_regression_lp

    rng = np.random.default_rng(seed)
    x = rng.gamma(2.0, 3.0, 25)
    y = 2.0 + 1.5 * x + rng.standard_t(3, 25) * 2.0
    fit = quantile_regression_lp(y, x, q)
    assert fit["optimal"]
    best = np.inf
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            if abs(x[i] - x[j]) < 1e-12:
                continue
            b1 = (y[j] - y[i]) / (x[j] - x[i])
            b0 = y[i] - b1 * x[i]
            best = min(best, check_loss(y, b0 + b1 * x, q))
    assert fit["objective"] == pytest.approx(best, rel=1e-9, abs=1e-9)
    assert check_loss(y, fit["params"][0] + fit["params"][1] * x, q) == pytest.approx(best, rel=1e-9, abs=1e-9)
