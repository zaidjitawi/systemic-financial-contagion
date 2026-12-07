"""Accelerated implementations must reproduce the reference numerics exactly (to round-off)."""

import numpy as np
import pytest

from systemic_risk.balance_sheets.synthetic import random_balance_sheets, system_from_marginals
from systemic_risk.clearing.eisenberg_noe import clear, clear_dense_reference, relative_liabilities
from systemic_risk.networks.topologies import matched_network
from systemic_risk.simulation.montecarlo import evaluate, sample_shocks
from systemic_risk.stochastic.calibration import generic_shock_model


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("ab", [(1.0, 1.0), (0.9, 0.95), (0.5, 0.7)])
def test_reduced_clearing_matches_dense_reference(batched, ab):
    rng = np.random.default_rng(42)
    for _ in range(10):
        n, S = int(rng.integers(2, 25)), 100
        L = rng.gamma(0.5, 10, (n, n)) * (rng.random((n, n)) < 0.5)
        np.fill_diagonal(L, 0)
        pb = L.sum(1) + rng.uniform(0, 40, n)
        x = rng.uniform(0, 1.2, (S, n)) * pb
        if batched:
            PB = pb[None] * rng.uniform(0.9, 1.1, (S, n))
            Pi = L[None] / PB[:, :, None]
        else:
            PB, Pi = pb, relative_liabilities(L, pb)
        a, b = ab
        r1, r2 = clear(x, Pi, PB, a, b), clear_dense_reference(x, Pi, PB, a, b)
        np.testing.assert_allclose(r1.p, r2.p, atol=1e-9)
        assert (r1.default == r2.default).all()


def _system():
    marg = random_balance_sheets(30, np.random.default_rng(1))
    L, _ = matched_network("erdos_renyi", marg["ib_liabilities"], marg["ib_assets"], np.random.default_rng(0), density=0.15)
    s = system_from_marginals(marg, L)
    m = generic_shock_model(30, class_vol=0.03, rho=0.5, bank_vol=0.015)
    return s, sample_shocks(m, 1200, 3, [a.name for a in s.asset_classes])


def test_engine_chunking_and_multiprocess_identical():
    s, sh = _system()
    ref = evaluate(s, sh, n_jobs=1)
    chunked = evaluate(s, sh, n_jobs=1, batch=97)  # serial, uneven chunks
    par = evaluate(s, sh, n_jobs=3)  # process pool
    for r in (chunked, par):
        for f in ("systemic_loss", "fire_sale_loss", "default_costs", "external_creditor_loss", "equity_plus"):
            np.testing.assert_allclose(getattr(r, f), getattr(ref, f), rtol=0, atol=1e-9)
        assert (r.default == ref.default).all()
        assert (r.rounds == ref.rounds).all()
