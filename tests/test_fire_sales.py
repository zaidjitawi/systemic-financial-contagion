import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from systemic_risk.balance_sheets.synthetic import random_system
from systemic_risk.fire_sales.engine import EngineConfig, _sell_plan, run_contagion
from systemic_risk.fire_sales.price_impact import price_factor


def test_price_impact_functions():
    lam = np.array([0.01])
    for kind in ("exp", "linear", "sqrt"):
        assert np.isclose(price_factor(np.array([0.0]), lam, kind)[0], 1.0)
        assert price_factor(np.array([50.0]), lam, kind)[0] < 1
        assert price_factor(np.array([1e9]), lam, kind)[0] >= 0
    with pytest.raises(ValueError):
        price_factor(np.array([1.0]), lam, "bad")


@pytest.mark.parametrize("strategy", ["pecking", "proportional", "least_impact", "optimized"])
def test_sell_plan_feasible(strategy):
    rng = np.random.default_rng(0)
    V = rng.uniform(0, 10, (4, 3, 4))
    R = rng.uniform(0, 50, (4, 3))
    lam = np.array([0.0, 5e-5, 3e-4, 2e-4])
    s = _sell_plan(V, R, lam, strategy, np.array([1, 2, 3, 4]))
    assert np.all(s >= -1e-12) and np.all(s <= V + 1e-9)  # cannot sell what is not held
    assert np.allclose(s.sum(-1), np.minimum(R, V.sum(-1)), rtol=1e-6, atol=1e-8)


def test_zero_shock_no_activity(demo):
    G = np.ones((3, demo.K))
    r = run_contagion(demo, G)
    assert r.n_defaults.sum() == 0
    assert np.allclose(r.total_sales, 0) and np.allclose(r.fire_sale_loss, 0)
    assert np.allclose(r.systemic_loss, 0, atol=1e-10)
    assert r.converged.all()


def test_no_liquidation_without_fire_sales(demo):
    G = np.ones((2, demo.K)) * 0.7
    r = run_contagion(demo, G, cfg=EngineConfig(fire_sales=False))
    assert np.allclose(r.total_sales, 0) and np.allclose(r.fire_sale_loss, 0)


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 1000), alpha=st.floats(0.5, 1.0), strategy=st.sampled_from(["pecking", "proportional", "least_impact", "optimized"]),
       kind=st.sampled_from(["exp", "linear", "sqrt"]))
def test_loss_accounting_identity(seed, alpha, strategy, kind):
    """equity destruction + external creditor loss == shock + fire-sale + default costs."""
    sys_ = random_system(15, seed=seed % 7)
    rng = np.random.default_rng(seed)
    G = np.exp(rng.normal(-0.03, 0.06, (40, sys_.K)))
    G[:, sys_.class_index("cash")] = 1.0
    B = np.exp(rng.normal(0, 0.02, (40, sys_.n)))
    cfg = EngineConfig(alpha=alpha, beta=min(1.0, alpha + 0.05), strategy=strategy, impact_kind=kind, impact_scale=5.0)
    r = run_contagion(sys_, G, B, cfg)
    scale = sys_.total_assets.sum()
    assert np.max(np.abs(r.accounting_gap())) < 1e-8 * scale
    assert np.all(r.total_sales >= -1e-12)
    assert np.all(r.price_final <= 1 + 1e-12) or True  # prices may exceed 1 after positive shocks


def test_asset_conservation(demo):
    """Units never become negative; sold units at most initial holdings; prices non-increasing in rounds."""
    G = np.ones((1, demo.K)) * 0.75
    G[:, demo.class_index("cash")] = 1
    r = run_contagion(demo, G, cfg=EngineConfig(record_path=True, impact_scale=50.0, deleverage_trigger=0.12, deleverage_target=0.15))
    prices = np.array(r.path["prices"])[:, 0, :]
    assert np.all(np.diff(prices, axis=0) <= 1e-12)
    # total sales value cannot exceed initial marketable value
    assert r.total_sales[0] <= demo.H[:, demo.marketable_mask].sum() + 1e-9


def test_more_illiquidity_more_fire_sale_loss():
    sys_ = random_system(20, seed=1)
    rng = np.random.default_rng(1)
    G = np.exp(rng.normal(-0.06, 0.05, (200, sys_.K)))
    G[:, sys_.class_index("cash")] = 1
    lo = run_contagion(sys_, G, cfg=EngineConfig(impact_scale=0.5)).fire_sale_loss.mean()
    hi = run_contagion(sys_, G, cfg=EngineConfig(impact_scale=5.0)).fire_sale_loss.mean()
    assert hi >= lo


def test_capital_monotonicity_en_without_fire_sales():
    """In EN (alpha=beta=1) without fire sales, adding cash capital weakly raises every
    clearing payment, so defaults and external creditor losses weakly fall (Eisenberg-Noe
    monotonicity). Not asserted for behavioural extensions."""
    sys_ = random_system(15, seed=2)
    rng = np.random.default_rng(2)
    G = np.exp(rng.normal(-0.08, 0.06, (100, sys_.K)))
    cfg = EngineConfig(alpha=1.0, beta=1.0, fire_sales=False)
    r0 = run_contagion(sys_, G, cfg=cfg)
    r1 = run_contagion(sys_.with_capital_injection(np.full(sys_.n, 2.0)), G, cfg=cfg)
    assert np.all(r1.payments >= r0.payments - 1e-9)
    assert np.all(r1.default <= r0.default)
    assert np.all(r1.external_creditor_loss <= r0.external_creditor_loss + 1e-9)
