"""Regression snapshots: detect unintended numerical changes in the core pipeline.

Values were produced by this code base on 2026-12-06 and use SYNTHETIC systems only,
so they do not drift when public data are refreshed. A deliberate model change that
moves them should update the snapshot AND be noted in PROGRESS.md.
"""

import numpy as np
import pytest

from systemic_risk.balance_sheets.synthetic import demo_six_bank, random_balance_sheets, system_from_marginals
from systemic_risk.networks.topologies import matched_network
from systemic_risk.simulation.montecarlo import evaluate, sample_shocks
from systemic_risk.spectral.stability import exposure_matrix, spectral_radius
from systemic_risk.stochastic.calibration import generic_shock_model


def test_demo_spectral_radius_snapshot():
    s = demo_six_bank()
    assert spectral_radius(exposure_matrix(s.L, s.equity)) == pytest.approx(1.4301743826547488, rel=1e-10)


def test_demo_monte_carlo_snapshot():
    s = demo_six_bank()
    m = generic_shock_model(6, class_vol=0.05, rho=0.5, bank_vol=0.03)
    r = evaluate(s, sample_shocks(m, 2000, 123, [a.name for a in s.asset_classes]))
    assert float(r.systemic_loss.mean()) == pytest.approx(0.2706829095762241, rel=1e-8)
    assert float(np.quantile(r.systemic_loss, 0.99)) == pytest.approx(17.595998103503707, rel=1e-8)
    assert int(r.default.sum()) == 0


def test_synthetic_core_periphery_snapshot():
    marg = random_balance_sheets(20, np.random.default_rng(7))
    L, _ = matched_network("core_periphery", marg["ib_liabilities"], marg["ib_assets"], np.random.default_rng(7))
    s = system_from_marginals(marg, L)
    m = generic_shock_model(20, class_vol=0.03, rho=0.5, bank_vol=0.01)
    r = evaluate(s, sample_shocks(m, 1000, 5, [a.name for a in s.asset_classes]))
    assert float(r.systemic_loss.mean()) == pytest.approx(92.81669669988743, rel=1e-6)
    assert int(r.default.sum()) == 1400
