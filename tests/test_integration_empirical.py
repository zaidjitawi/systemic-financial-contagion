"""Integration tests on the processed empirical data (skipped if data are absent)."""

import numpy as np
import pandas as pd

from tests.conftest import needs_data


@needs_data
def test_osfi_accounting_checks():
    from systemic_risk.data import osfi

    bs = pd.read_parquet(osfi.PROCESSED_DIR / "osfi_balance_sheet_monthly.parquet")
    chk = osfi.validate(bs[bs.bank.isin(osfi.BIG_SIX)])
    assert chk["identity_ok"].all()
    assert chk["no_double_count_ok"].all()
    assert chk["equity_positive_ok"].all()


@needs_data
def test_canadian_system_consistent():
    from systemic_risk.balance_sheets.canadian import canadian_system
    from systemic_risk.data import osfi

    s = canadian_system()
    s.validate()
    assert s.names == osfi.BIG_SIX
    assert np.all(s.ext_liab_wholesale >= 0) and np.all(s.ext_liab_wholesale <= s.ext_liab + 1e-9)
    assert "reconstructed" in s.data_status["L"]


@needs_data
def test_end_to_end_mc_canada():
    from systemic_risk.balance_sheets.canadian import canadian_system
    from systemic_risk.risk_metrics.measures import summarize
    from systemic_risk.simulation.montecarlo import simulate
    from systemic_risk.stochastic.calibration import build_shock_model, calibrate, match_asset_vol

    s = canadian_system()
    est = calibrate(save=False)
    m, info = match_asset_vol(build_shock_model(est), s, est)
    assert abs(np.mean(info["model_vol_after"]) - info["target_mean"]) < 1e-6
    res, d = simulate(s, m, 2000, seed=0)
    out = summarize(res, s.total_assets, s.names)
    assert out["n_nonconverged"] == 0
    assert np.max(np.abs(res.accounting_gap())) < 1e-6
