import numpy as np
import pytest

from systemic_risk.fire_sales.engine import EngineConfig
from systemic_risk.optimization.capital import (
    Problem,
    greedy,
    heuristic_allocations,
    marginal_allocation,
    project_budget,
    slp,
)
from systemic_risk.risk_metrics.measures import (
    CrisisDefinition,
    conditional_default_matrix,
    cvar,
    cvar_ru_objective,
    var,
)
from systemic_risk.simulation.montecarlo import sample_shocks, simulate
from systemic_risk.stochastic.calibration import generic_shock_model, merton_asset_vol
from systemic_risk.stochastic.processes import is_psd, nearest_correlation, one_factor_corr


# ------------------------------------------------------------------ stochastic
@pytest.mark.parametrize("dist", ["gaussian", "student_t", "jump", "regime"])
def test_covariance_matched(dist):
    m = generic_shock_model(4, class_vol=0.05, rho=0.4, bank_vol=0.02, dist=dist, nu=5, jump_intensity=0.3)
    X = m.sample_log_returns(400_000, np.random.default_rng(0))
    C = np.cov(X.T)
    if dist == "regime":
        # regime mixture matches VARIANCES; correlations rise in the stress regime by design
        assert np.allclose(np.diag(C), np.diag(m.covariance()), rtol=0.03)
        assert np.all(C[np.triu_indices(4, 1)] >= m.covariance()[np.triu_indices(4, 1)] - 1e-4)
    else:
        assert np.allclose(C, m.covariance(), atol=6e-5 if dist == "gaussian" else 2.5e-4), dist
    assert np.allclose(X.mean(0), (m.drifts - 0.5 * m.vols**2) * m.horizon, atol=1e-3)


def test_heavy_tails_heavier():
    from scipy.stats import kurtosis

    g = generic_shock_model(2, dist="gaussian").sample_log_returns(200_000, np.random.default_rng(1))[:, 0]
    t = generic_shock_model(2, dist="student_t", nu=5).sample_log_returns(200_000, np.random.default_rng(1))[:, 0]
    assert kurtosis(t) > kurtosis(g) + 1


def test_reproducible_seeds(demo):
    m = generic_shock_model(demo.n)
    a = sample_shocks(m, 5000, 7, [x.name for x in demo.asset_classes], batch=1000)
    b = sample_shocks(m, 5000, 7, [x.name for x in demo.asset_classes], batch=1000)
    assert np.array_equal(a.G, b.G)
    r1, _ = simulate(demo, m, 3000, seed=9, batch=1000)
    r2, _ = simulate(demo, m, 3000, seed=9, batch=1000, n_jobs=2)
    assert np.array_equal(r1.systemic_loss, r2.systemic_loss)  # serial == parallel


def test_nearest_correlation():
    A = np.array([[1, 0.9, -0.9], [0.9, 1, 0.9], [-0.9, 0.9, 1]])
    assert not is_psd(A)
    C = nearest_correlation(A)
    assert is_psd(C, 1e-8) and np.allclose(np.diag(C), 1)
    assert is_psd(one_factor_corr(5, 0.3))


def test_merton_close_to_first_order():
    V, sv = merton_asset_vol(5.0, 0.25, 95.0)
    assert np.isclose(sv, 0.25 * 5 / 100, rtol=0.3)
    assert V > 95


# ------------------------------------------------------------------ risk metrics
def test_var_cvar_known():
    x = np.arange(1, 101, dtype=float)  # 1..100
    assert var(x, 0.95) == 95
    assert np.isclose(cvar(x, 0.95), np.mean([96, 97, 98, 99, 100]))
    assert cvar(x, 0.99) == 100


def test_cvar_ties_discrete():
    # 90% zeros, 10% loss 10: at alpha=0.95 the tail is half the atom at 10 -> CVaR = 10
    x = np.array([0.0] * 90 + [10.0] * 10)
    assert cvar(x, 0.95) == 10
    # alpha = 0.85: tail mass 0.15 = 0.10 at 10 + 0.05 at 0 -> CVaR = (1.0 + 0)/0.15 = 6.667
    assert np.isclose(cvar(x, 0.85), 10 * 0.10 / 0.15)


def test_cvar_is_ru_minimum(rng):
    x = rng.standard_t(3, 5000)
    grid = np.linspace(np.quantile(x, 0.9), np.quantile(x, 0.999), 4000)
    brute = min(cvar_ru_objective(x, e, 0.99) for e in grid)
    assert cvar(x, 0.99) <= brute + 1e-12
    assert np.isclose(cvar(x, 0.99), brute, rtol=1e-3)


def test_conditional_default_zero_denominator():
    D = np.array([[1, 0], [1, 0], [0, 0]], bool)
    C = conditional_default_matrix(D)
    assert np.isnan(C[0, 1]) and C[0, 0] == 1


# ------------------------------------------------------------------ optimisation
def test_projection():
    c = project_budget(np.array([5.0, -1.0, 3.0]), 4.0)
    assert np.all(c >= 0) and np.isclose(c.sum(), 4.0)
    c2 = project_budget(np.array([1.0, 1.0]), 4.0)
    assert np.allclose(c2, [1, 1])


@pytest.fixture
def small_problem(demo):
    m = generic_shock_model(demo.n, class_vol=0.12, rho=0.6)
    sh = sample_shocks(m, 600, 3, [a.name for a in demo.asset_classes])
    return Problem(demo, sh, [demo.L], budget=6.0, cfg=EngineConfig(), alpha=0.95)


def test_heuristics_respect_budget(demo):
    for name, c in heuristic_allocations(demo, 10.0).items():
        assert np.all(c >= 0), name
        assert c.sum() <= 10.0 + 1e-9, name


def test_optimizers_constraints(small_problem):
    for res in (greedy(small_problem, steps=4), slp(small_problem, iters=3)):
        assert np.all(res.c >= -1e-9)
        assert res.c.sum() <= small_problem.budget + 1e-6
        assert res.value <= small_problem.value(np.zeros(6)) + 1e-9 or res.method == "slp"
    c, g = marginal_allocation(small_problem)
    assert np.isclose(c.sum(), small_problem.budget) and np.all(c >= 0)


def test_crisis_definition(demo):
    from systemic_risk.fire_sales.engine import run_contagion

    G = np.ones((2, demo.K))
    G[1] *= 0.5
    G[:, 0] = 1
    r = run_contagion(demo, G)
    ind = CrisisDefinition(min_defaults=1).indicator(r, demo.total_assets)
    assert ind.tolist() == [False, True]
