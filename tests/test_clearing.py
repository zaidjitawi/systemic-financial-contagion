import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from systemic_risk.clearing.eisenberg_noe import (
    clear,
    clear_lp,
    clear_picard,
    clearing_map,
    fixed_recovery_cascade,
    is_regular,
    outcome,
    relative_liabilities,
)


def _setup(L, ext):
    L = np.asarray(L, float)
    pb = L.sum(1) + np.asarray(ext, float)
    return L, pb, relative_liabilities(L, pb)


def test_two_bank_analytic():
    # A owes B 10, B owes A 0; A has outside liabilities 10, external assets 15.
    # p_bar_A = 20, Pi_AB = 0.5. A pays min(20, 15) = 15 -> B receives 7.5.
    L, pb, Pi = _setup([[0, 10], [0, 0]], [10, 5])
    x = np.array([15.0, 10.0])
    r = clear(x, Pi, pb)
    assert np.allclose(r.p, [15.0, 5.0])
    assert r.default.tolist() == [True, False]
    o = outcome(x, L, np.array([10, 5.0]), r)
    assert np.isclose(o.payments_to_external[0], 7.5)
    assert np.isclose(o.creditor_losses[1], 2.5)  # B loses 10 - 7.5


def test_three_bank_cycle_analytic():
    # cycle A->B->C->A each 10, outside liabilities 10 each, external assets: A=5, B=C=30.
    # Solution: B and C solvent pay 20; A receives 10, has 15 < 20 -> pays 15.
    # Check B: receives 0.5*15 = 7.5, has 37.5 >= 20 solvent. C receives 10, 40 >= 20.
    L, pb, Pi = _setup([[0, 10, 0], [0, 0, 10], [10, 0, 0]], [10, 10, 10])
    x = np.array([5.0, 30.0, 30.0])
    for f in (clear, clear_picard, clear_lp):
        r = f(x, Pi, pb)
        assert np.allclose(r.p, [15.0, 20.0, 20.0], atol=1e-8), f.__name__


def test_cascade_analytic_two_defaults():
    # A owes B 10 (A outside 0), B owes outside 10. x_A=4, x_B=5.
    # A pays 4 -> B has 9 < 10 -> B pays 9.
    L, pb, Pi = _setup([[0, 10], [0, 0]], [0, 10])
    r = clear(np.array([4.0, 5.0]), Pi, pb)
    assert np.allclose(r.p, [4.0, 9.0])
    assert r.default.all()


def test_zero_liability_bank():
    L, pb, Pi = _setup([[0, 0], [5, 0]], [0, 5])
    assert pb[0] == 0 and np.all(Pi[0] == 0)
    r = clear(np.array([1.0, 2.0]), Pi, pb)
    assert r.p[0] == 0 and not r.default[0]
    assert np.isclose(r.p[1], 2.0)


def test_zero_shock_no_defaults(demo):
    pb = demo.p_bar
    Pi = relative_liabilities(demo.L, pb)
    r = clear(demo.external_assets, Pi, pb, alpha=0.5, beta=0.5)
    assert not r.default.any()
    assert np.allclose(r.p, pb)


def test_disconnected_network():
    L, pb, Pi = _setup(np.zeros((3, 3)), [5, 5, 5])
    r = clear(np.array([1.0, 6.0, 5.0]), Pi, pb)
    assert np.allclose(r.p, [1.0, 5.0, 5.0])


def test_outside_creditor_reconciliation(demo):
    x = demo.external_assets * 0.7
    pb = demo.p_bar
    Pi = relative_liabilities(demo.L, pb)
    r = clear(x, Pi, pb)
    o = outcome(x, demo.L, demo.ext_liab, r)
    # every payment is split between interbank creditors and outside creditors
    assert np.isclose(r.p.sum(), o.interbank_inflow.sum() + o.payments_to_external.sum())
    # value conservation without default costs: sum x = equity+ + external payments
    assert np.isclose(x.sum(), o.equity_plus.sum() + o.payments_to_external.sum())


def test_rogers_veraart_default_costs():
    # single bank with outside liabilities 10, x = 8, alpha = 0.5 -> pays 4.
    L, pb, Pi = _setup([[0, 0], [0, 0]], [10, 1])
    r = clear(np.array([8.0, 2.0]), Pi, pb, alpha=0.5)
    assert np.isclose(r.p[0], 4.0)
    o = outcome(np.array([8.0, 2.0]), L, np.array([10.0, 1.0]), r, alpha=0.5)
    assert np.isclose(o.default_costs[0], 4.0)


def test_invalid_inputs():
    L, pb, Pi = _setup([[0, 1], [1, 0]], [1, 1])
    with pytest.raises(ValueError):
        clear(np.array([-1.0, 1.0]), Pi, pb)
    with pytest.raises(ValueError):
        clear(np.array([1.0, 1.0]), Pi, pb, alpha=1.5)


def test_regularity(demo):
    assert is_regular(demo.L, demo.ext_liab)
    assert not is_regular(np.array([[0, 1.0], [1.0, 0]]), np.zeros(2))  # closed cycle


@settings(max_examples=60, deadline=None)
@given(n=st.integers(2, 7), seed=st.integers(0, 10_000), alpha=st.floats(0.3, 1.0), beta=st.floats(0.3, 1.0))
def test_methods_agree_and_fixed_point(n, seed, alpha, beta):
    rng = np.random.default_rng(seed)
    L = rng.uniform(0, 10, (n, n)) * (rng.random((n, n)) < 0.6)
    np.fill_diagonal(L, 0)
    ext = rng.uniform(1, 10, n)
    pb = L.sum(1) + ext
    Pi = relative_liabilities(L, pb)
    x = rng.uniform(0, 20, n)
    r1 = clear(x, Pi, pb, alpha, beta)
    r2 = clear_picard(x, Pi, pb, alpha, beta, tol=1e-13)
    assert np.allclose(r1.p, r2.p, atol=1e-6)
    assert np.allclose(r1.p, clearing_map(r1.p, x, Pi, pb, alpha, beta), atol=1e-8)
    assert np.all(r1.p <= pb + 1e-12) and np.all(r1.p >= -1e-12)
    if alpha == 1.0 and beta == 1.0:
        assert np.allclose(r1.p, clear_lp(x, Pi, pb).p, atol=1e-6)


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000))
def test_en_lp_agreement(seed):
    rng = np.random.default_rng(seed)
    n = 5
    L = rng.uniform(0, 10, (n, n))
    np.fill_diagonal(L, 0)
    ext = rng.uniform(1, 5, n)
    pb = L.sum(1) + ext
    Pi = relative_liabilities(L, pb)
    x = rng.uniform(0, 15, n)
    assert np.allclose(clear(x, Pi, pb).p, clear_lp(x, Pi, pb).p, atol=1e-6)


def test_monotone_in_external_assets(demo):
    pb = demo.p_bar
    Pi = relative_liabilities(demo.L, pb)
    x = demo.external_assets * 0.6
    p1 = clear(x, Pi, pb).p
    p2 = clear(x + 1.0, Pi, pb).p
    assert np.all(p2 >= p1 - 1e-12)


def test_batched_equals_single(demo, rng):
    pb = demo.p_bar
    Pi = relative_liabilities(demo.L, pb)
    X = demo.external_assets * rng.uniform(0.4, 1.0, (50, 6))
    batch = clear(X, Pi, pb, 0.8, 0.9).p
    single = np.array([clear(x, Pi, pb, 0.8, 0.9).p for x in X])
    assert np.allclose(batch, single)


# ----- fixed-recovery cascade (educational)
def test_fixed_recovery_full_and_zero(demo):
    shock = np.array([15.0, 0, 0, 0, 0, 0])
    full = fixed_recovery_cascade(demo.L, demo.equity, shock, recovery=1.0)
    assert full.defaulted.tolist() == [True, False, False, False, False, False]
    zero = fixed_recovery_cascade(demo.L, demo.equity, shock, recovery=0.0)
    assert zero.defaulted.sum() >= full.defaulted.sum()


def test_appendix_c_cascade(demo):
    r = fixed_recovery_cascade(demo.L, demo.equity, np.array([15.0, 0, 0, 0, 0, 0]), recovery=0.2)
    # hand calculation (see documentation/LEARNING_GUIDE.md): all six fail in 4 rounds
    assert r.defaulted.all()
    assert r.default_round.tolist() == [0, 1, 2, 2, 3, 3]
    with pytest.raises(ValueError):
        fixed_recovery_cascade(demo.L, demo.equity, np.zeros(6), recovery=1.5)
