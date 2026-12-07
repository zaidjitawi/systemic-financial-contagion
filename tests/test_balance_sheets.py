import numpy as np
import pytest

from systemic_risk.balance_sheets.synthetic import DEMO_EDGES, DEMO_EQUITY, random_system
from systemic_risk.balance_sheets.system import FinancialSystem, build_system


def test_accounting_identity_demo(demo):
    demo.validate()
    assert np.allclose(demo.total_assets, demo.total_liabilities + demo.equity)
    assert np.allclose(demo.equity, list(DEMO_EQUITY.values()))


def test_orientation_debtor_to_creditor(demo):
    idx = {b: i for i, b in enumerate(demo.names)}
    for d, c, v in DEMO_EDGES:
        assert demo.L[idx[d], idx[c]] == v  # L[i, j] = i owes j
    # row sums = interbank liabilities, column sums = interbank assets
    assert demo.interbank_liabilities[idx["A"]] == 20
    assert demo.interbank_assets[idx["A"]] == 5


def test_capital_injection_accounting(demo):
    c = np.array([1.0, 0, 2.0, 0, 0, 0.5])
    s2 = demo.with_capital_injection(c)
    s2.validate()
    assert np.allclose(s2.equity - demo.equity, c)
    assert np.allclose(s2.total_assets - demo.total_assets, c)
    assert np.allclose(s2.total_liabilities, demo.total_liabilities)
    with pytest.raises(ValueError):
        demo.with_capital_injection(-c)


def test_liquidity_assistance_is_not_equity(demo):
    a = np.full(6, 3.0)
    s2 = demo.with_liquidity_assistance(a)
    assert np.allclose(s2.equity, demo.equity)
    assert np.allclose(s2.total_liabilities - demo.total_liabilities, a)


def test_validation_catches_errors(demo):
    L = demo.L.copy()
    L[0, 0] = 1.0
    with pytest.raises(ValueError, match="diagonal"):
        demo.copy(L=L).validate()
    L = demo.L.copy()
    L[0, 1] = -1.0
    with pytest.raises(ValueError, match="negative"):
        demo.copy(L=L).validate()


def test_build_system_infeasible_equity():
    H = np.zeros((2, 10))
    H[:, 0] = 1.0
    with pytest.raises(ValueError, match="infeasible"):
        build_system(["a", "b"], np.zeros((2, 2)), H, equity=np.array([5.0, 0.5]))


def test_shape_checks():
    with pytest.raises(ValueError):
        FinancialSystem(["a"], np.zeros((2, 2)), np.zeros((1, 10)), np.zeros(1), np.zeros(1))


@pytest.mark.parametrize("n", [20, 50])
def test_random_system_consistent(n):
    s = random_system(n, seed=3)
    s.validate()
    assert s.n == n
    assert np.all(np.diag(s.L) == 0)
