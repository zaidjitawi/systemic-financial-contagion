import numpy as np
import pytest

from systemic_risk.networks.metrics import node_metrics, system_metrics
from systemic_risk.networks.topologies import TOPOLOGIES, matched_network
from systemic_risk.reconstruction.ensemble import generate_ensemble
from systemic_risk.reconstruction.maxent import (
    InfeasibleMarginals,
    entropy,
    feasibility,
    ipf,
    max_entropy,
    minimum_density,
)


@pytest.fixture
def marg():
    r = np.array([10.0, 20.0, 5.0, 15.0, 8.0, 12.0])
    c = np.array([12.0, 10.0, 18.0, 9.0, 11.0, 10.0])
    return r, c


def test_maxent_constraints(marg):
    r, c = marg
    res = max_entropy(r, c)
    res.check(r, c)
    assert res.converged
    assert np.all(np.diag(res.L) == 0)


def test_infeasible_totals():
    with pytest.raises(InfeasibleMarginals):
        max_entropy(np.array([1.0, 2.0]), np.array([1.0, 1.0]))


def test_infeasible_zero_diagonal():
    # bank 0 owes 10 but the only other bank has interbank assets of 1 -> infeasible
    ok, why = feasibility(np.array([10.0, 1.0]), np.array([10.0, 1.0]))
    assert not ok


def test_ensemble_members_satisfy_constraints(marg):
    r, c = marg
    ens = generate_ensemble(r, c, n_members=20, seed=1)
    assert ens[0].method == "maxent"
    assert len(ens) >= 15
    for m in ens:
        assert np.all(m.L >= 0)
        assert np.allclose(np.diag(m.L), 0)
        assert np.allclose(m.L.sum(1), r, rtol=1e-6)
        assert np.allclose(m.L.sum(0), c, rtol=1e-6)


def test_maxent_has_maximal_entropy(marg):
    # minimising KL to r c^T == maximising Shannon entropy given marginals
    r, c = marg
    ens = generate_ensemble(r, c, n_members=20, seed=2)
    h0 = entropy(ens[0].L)
    assert all(entropy(m.L) <= h0 + 1e-8 for m in ens[1:])


def test_min_density_sparse(marg):
    r, c = marg
    res = minimum_density(r, c)
    res.check(r, c)
    assert (res.L > 0).sum() <= 2 * len(r) - 1


def test_ipf_on_support(marg):
    r, c = marg
    mask = ~np.eye(6, dtype=bool)
    mask[0, 1] = False
    res = ipf(r, c, mask=mask)
    res.check(r, c)
    assert res.L[0, 1] == 0


@pytest.mark.parametrize("topo", TOPOLOGIES)
def test_topologies_matched_marginals(topo):
    rng = np.random.default_rng(0)
    n = 20
    r = rng.uniform(5, 50, n)
    c = rng.uniform(5, 50, n)
    c *= r.sum() / c.sum()
    L, info = matched_network(topo, r, c, rng, density=0.25)
    assert np.allclose(L.sum(1), r, rtol=1e-5), info
    assert np.allclose(L.sum(0), c, rtol=1e-5), info
    assert np.all(np.diag(L) == 0) and np.all(L >= 0)


def test_metrics_run(demo):
    nm = node_metrics(demo.L, demo.names, demo.total_assets, demo.equity)
    assert np.allclose(nm["interbank_liabilities"], demo.L.sum(1))
    assert np.allclose(nm["pagerank_exposure"].sum(), 1.0)
    sm = system_metrics(demo.L)
    assert 0 < sm["density"] <= 1
    assert sm["links"] == 9


def test_density_controlled_network_hits_target_and_marginals():
    from systemic_risk.balance_sheets.synthetic import random_balance_sheets
    from systemic_risk.networks.topologies import density_controlled_network

    marg = random_balance_sheets(30, np.random.default_rng(3))
    prev = 0.0
    for d in (0.1, 0.3, 0.6):
        L, info = density_controlled_network(marg["ib_liabilities"], marg["ib_assets"], np.random.default_rng(0), d)
        assert abs(info["density"] - d) < 2 / (30 * 29) + 1e-12
        assert info["density"] > prev
        prev = info["density"]
        np.testing.assert_allclose(L.sum(1), marg["ib_liabilities"], rtol=1e-6)
        np.testing.assert_allclose(L.sum(0), marg["ib_assets"], rtol=1e-6)
        assert np.all(np.diag(L) == 0)
