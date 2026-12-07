import numpy as np
import pytest

from systemic_risk.contagion.debtrank import debtrank_linear, debtrank_original
from systemic_risk.spectral.stability import (
    exposure_matrix,
    finite_difference_equity,
    linear_propagation,
    nonnormality,
    perron,
    sensitivity_to_equity,
    sensitivity_to_exposure,
    spectral_radius,
    transient_growth,
)


def test_known_eigenvalues():
    M = np.array([[0, 2.0], [0.5, 0]])  # eigenvalues +-1
    assert np.isclose(spectral_radius(M), 1.0)
    M = np.diag([0.3, -0.7, 0.5])
    assert np.isclose(spectral_radius(M), 0.7)


def test_exposure_matrix_orientation(demo):
    M = exposure_matrix(demo.L, demo.equity)
    i, j = demo.names.index("B"), demo.names.index("A")  # A owes B 12 -> B exposed to A
    assert np.isclose(M[i, j], 12 / demo.equity[i])
    with pytest.raises(ValueError):
        exposure_matrix(demo.L, -demo.equity)


def _strongly_connected(seed, n=6):
    rng = np.random.default_rng(seed)
    L = rng.uniform(1, 10, (n, n))
    np.fill_diagonal(L, 0)
    E = rng.uniform(5, 20, n)
    return L, E


@pytest.mark.parametrize("seed", range(5))
def test_equity_sensitivity_matches_finite_difference(seed):
    L, E = _strongly_connected(seed)
    analytic = sensitivity_to_equity(L, E)
    numeric = finite_difference_equity(L, E, h=1e-6)
    assert np.allclose(analytic, numeric, rtol=1e-4, atol=1e-8)
    assert np.all(analytic < 0)  # more capital lowers the spectral radius


@pytest.mark.parametrize("seed", range(3))
def test_exposure_sensitivity_matches_finite_difference(seed):
    L, E = _strongly_connected(seed)
    D = sensitivity_to_exposure(L, E)
    h = 1e-6
    for j, i in [(0, 1), (2, 3), (4, 0)]:
        Lp, Lm = L.copy(), L.copy()
        Lp[j, i] += h
        Lm[j, i] -= h
        fd = (spectral_radius(exposure_matrix(Lp, E)) - spectral_radius(exposure_matrix(Lm, E))) / (2 * h)
        assert np.isclose(D[j, i], fd, rtol=1e-4)


def test_perron_properties():
    L, E = _strongly_connected(1)
    pr = perron(exposure_matrix(L, E))
    assert pr.irreducible and pr.simple
    assert np.all(pr.right > 0) and np.all(pr.left > 0)


def test_linear_propagation_decay_and_growth():
    M = np.array([[0, 0.5], [0.5, 0]])
    path = linear_propagation(M, np.array([1.0, 0]), 60)
    assert np.abs(path[-1]).max() < 1e-15
    M2 = 2 * M * 1.5
    path2 = linear_propagation(M2, np.array([1.0, 0]), 10)
    assert np.abs(path2[-1]).max() > 10


def test_transient_amplification_nonnormal():
    M = np.array([[0.5, 10.0], [0.0, 0.5]])  # rho = 0.5 but highly non-normal
    tg = transient_growth(M, 20)
    assert tg["norm"].max() > 5  # transient growth despite rho < 1
    assert tg["norm"].iloc[-1] < tg["norm"].max()
    assert not nonnormality(M)["is_normal"]


def test_debtrank_isolated_node():
    L = np.zeros((3, 3))
    r = debtrank_original(L, np.ones(3), np.array([1.0, 0, 0]))
    assert r.debtrank == 0


def test_debtrank_caps_and_once():
    # B exposed to A by 2x its equity -> h_B capped at 1
    L = np.array([[0, 2.0, 0], [0, 0, 0.5], [0, 0, 0]])
    E = np.ones(3)
    r = debtrank_original(L, E, np.array([1.0, 0, 0]))
    assert np.isclose(r.h[1], 1.0)
    assert np.isclose(r.h[2], 0.5)
    assert np.all(r.h <= 1)


def test_linear_debtrank_equals_linear_model_when_uncapped():
    L, E = _strongly_connected(3)
    L = L * 0.01  # tiny exposures -> no cap binding
    h0 = np.full(6, 0.01)
    r = debtrank_linear(L, E, h0, max_rounds=500)
    M = exposure_matrix(L, E)
    # cumulative distress = sum_t M^t h0 = (I - M)^-1 h0 when rho < 1
    expected = np.linalg.solve(np.eye(6) - M, h0)
    assert np.allclose(r.h, expected, rtol=1e-6)
