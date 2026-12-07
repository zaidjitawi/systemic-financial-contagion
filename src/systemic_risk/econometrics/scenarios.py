"""Macroeconomic stress scenarios -> shock-model mean shifts and engine settings.

Every scenario has two clearly separated layers:

1. ``macro``: cumulative 4-quarter changes in macro variables. These are
   HYPOTHETICAL inputs (designed narratives), except ``var_severe``, which
   is a STATISTICALLY ESTIMATED tail path from the VAR.
2. The mapping from macro variables to asset-class log-return mean shifts:
   * ``estimated``: coefficients from the satellite / asset-class regressions
     (reduced-form associations, not causal);
   * ``overlay``: HYPOTHETICAL additional class-specific losses (e.g. a housing
     crash concentrated in mortgages) that historical Canadian data cannot
     identify because no such event occurred in-sample.
   Engine overrides (market illiquidity, run rates) are also hypothetical.

The decomposition is stored with every result so the dashboard and report
can show estimated vs. hypothetical components separately.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from systemic_risk.stochastic.calibration import LOAN_MULT, SHOCK_CLASSES


@dataclass
class Scenario:
    name: str
    description: str
    macro: dict[str, float]  # cumulative 4q changes; keys among MACRO_REGRESSORS
    overlay: dict[str, float] = field(default_factory=dict)  # hypothetical extra log-return shift per class
    engine: dict = field(default_factory=dict)  # EngineConfig overrides (hypothetical)
    vol_mult: float = 1.0
    kind: str = "hypothetical"  # hypothetical | estimated


SCENARIOS: dict[str, Scenario] = {
    "baseline": Scenario("baseline", "No macro shock: unconditional calibrated distribution", {}),
    "moderate_recession": Scenario(
        "moderate_recession", "Mild recession: GDP -2%, unemployment +2pp, house prices -5%, spreads +1pp",
        {"gdp_growth": -2.0, "unemp_change": 2.0, "policy_change": -1.0, "d_goc10": -0.5, "hpi_growth": -5.0,
         "d_credit_spread": 1.0, "d_vix": 10.0}, vol_mult=1.2),
    "severe_recession": Scenario(
        "severe_recession", "GFC-scale recession: GDP -5%, unemployment +4pp, house prices -15%, spreads +3pp",
        {"gdp_growth": -5.0, "unemp_change": 4.0, "policy_change": -2.0, "d_goc10": -1.0, "hpi_growth": -15.0,
         "d_credit_spread": 3.0, "d_vix": 30.0},
        overlay={"consumer_loans": -0.02, "corp_loans": -0.015}, vol_mult=1.5),
    "housing_crash": Scenario(
        "housing_crash", "House prices -30% with mortgage losses beyond the historical range",
        {"gdp_growth": -3.0, "unemp_change": 3.0, "policy_change": -1.5, "hpi_growth": -30.0, "d_credit_spread": 1.5,
         "d_vix": 15.0},
        overlay={"res_mortgages": -0.03, "consumer_loans": -0.03}, vol_mult=1.3),
    "cre_crisis": Scenario(
        "cre_crisis", "Commercial real estate crisis: CRE values -35%, office vacancies",
        {"gdp_growth": -1.5, "unemp_change": 1.0, "d_credit_spread": 1.5, "d_vix": 10.0},
        overlay={"cre": -0.12, "corp_loans": -0.01}, vol_mult=1.2),
    "rate_shock": Scenario(
        "rate_shock", "Rapid tightening: policy +3pp, 10y +2pp, mark-to-market losses on bonds",
        {"gdp_growth": -1.0, "unemp_change": 1.0, "policy_change": 3.0, "d_goc10": 2.0, "hpi_growth": -10.0,
         "d_credit_spread": 1.0, "d_vix": 8.0},
        overlay={"gov_bonds": -0.04, "corp_bonds": -0.05}, vol_mult=1.2),
    "credit_spread_shock": Scenario(
        "credit_spread_shock", "Credit spreads +4pp with corporate defaults",
        {"gdp_growth": -1.5, "unemp_change": 1.5, "d_credit_spread": 4.0, "d_vix": 20.0},
        overlay={"corp_bonds": -0.06, "corp_loans": -0.02}, vol_mult=1.3),
    "liquidity_crisis": Scenario(
        "liquidity_crisis", "Market liquidity crisis: 3x price impact, faster wholesale runs",
        {"d_credit_spread": 2.0, "d_vix": 25.0},
        engine={"impact_scale": 3.0, "run_rate": 0.5, "run_trigger": 0.04}, vol_mult=1.3),
    "multi_factor_crisis": Scenario(
        "multi_factor_crisis", "Correlated multi-factor crisis: severe recession + housing crash + illiquidity",
        {"gdp_growth": -6.0, "unemp_change": 5.0, "policy_change": -2.0, "d_goc10": -1.0, "hpi_growth": -25.0,
         "d_credit_spread": 4.0, "d_vix": 40.0},
        overlay={"res_mortgages": -0.02, "consumer_loans": -0.03, "cre": -0.08, "corp_loans": -0.02},
        engine={"impact_scale": 2.0, "run_rate": 0.4}, vol_mult=1.8),
}


@dataclass
class MacroMapping:
    """Estimated mapping macro -> annual mean log-return shift per shocked class.

    * Market classes: asset-class regressions of proxy returns on macro changes,
      scaled by the same exposure factors used in volatility calibration
      (``vol_scale`` for all, ``bond_vol_scale`` additionally for bonds).
    * Loan classes: standardised-shift consistency. Loan factor k has volatility
      loan_mult_k * vol_scale * sigma_bank, so it is shifted by the SAME number of
      standard deviations as the satellite-panel prediction for the deleveraged
      bank asset factor: shift_k = loan_mult_k * vol_scale * r_hat_bank.
      (An alternative - choosing loan shifts so the weighted average bank return
      matches r_hat exactly - was rejected because estimated equity-market losses
      alone exceed r_hat in recessions, which would force loan books to GAIN.
      The model-implied vs. predicted bank return is reported as a diagnostic.)
    """

    bank_coef: dict[str, float]  # satellite panel coefficients (deleveraged bank asset return, %)
    class_coef: dict[str, dict[str, float]]  # asset-class regression coefficients (% return)
    weights: dict[str, float]  # average share of each class in external assets
    loan_mult: dict[str, float] = field(default_factory=lambda: dict(LOAN_MULT))
    vol_scale: float = 1.0
    bond_vol_scale: float = 0.5

    def predicted_bank_return(self, macro: dict[str, float]) -> float:
        return sum(self.bank_coef.get(k, 0.0) * v for k, v in macro.items()) / 100.0

    def mean_shift(self, macro: dict[str, float]) -> dict[str, float]:
        """Quarterly linear coefficients applied to CUMULATIVE 4-quarter changes
        (linearity => sum of quarterly effects). Intercepts are excluded (shifts are
        relative to the unconditional calibrated distribution)."""
        out = dict.fromkeys(SHOCK_CLASSES, 0.0)
        for cls in ("gov_bonds", "corp_bonds", "equities"):
            coefs = self.class_coef.get(cls, {})
            r = sum(coefs.get(k, 0.0) * v for k, v in macro.items()) / 100.0
            out[cls] = r * self.vol_scale * (self.bond_vol_scale if cls != "equities" else 1.0)
        r_hat = self.predicted_bank_return(macro)
        for c in ("res_mortgages", "cre", "corp_loans", "consumer_loans"):
            out[c] = self.loan_mult[c] * self.vol_scale * r_hat
        return out

    def implied_bank_return(self, shift: dict[str, float]) -> float:
        """Composition-weighted average external-asset return implied by class shifts (diagnostic)."""
        return float(sum(self.weights.get(c, 0.0) * v for c, v in shift.items()))


def build_mapping(system, model, satellite: dict, class_regs: dict) -> MacroMapping:
    """Assemble the estimated mapping from fitted econometric models and the system."""
    ext = system.H.sum(1)
    cls = [a.name for a in system.asset_classes]
    w = {c: float((system.H[:, cls.index(c)] / ext).mean()) for c in SHOCK_CLASSES}
    return MacroMapping(
        bank_coef=satellite["table"]["coef"].to_dict(),
        class_coef={k: v["params"].drop("const").to_dict() for k, v in class_regs.items()},
        weights=w,
        vol_scale=float(model.meta.get("vol_scale", 1.0)),
        bond_vol_scale=float(model.meta.get("bond_vol_scale", 0.5)),
    )


def scenario_shift(scn: Scenario, mapping: MacroMapping | None) -> dict[str, dict[str, float]]:
    est = mapping.mean_shift(scn.macro) if (mapping and scn.macro) else dict.fromkeys(SHOCK_CLASSES, 0.0)
    ovl = {c: scn.overlay.get(c, 0.0) for c in SHOCK_CLASSES}
    tot = {c: est[c] + ovl[c] for c in SHOCK_CLASSES}
    return {"estimated": est, "overlay": ovl, "total": tot}


def apply_scenario(model, scn: Scenario, mapping: MacroMapping | None):
    """Return (shock model with mean shift & vol multiplier, engine overrides, decomposition)."""
    dec = scenario_shift(scn, mapping)
    shift = np.array([dec["total"][c] for c in model.class_names])
    m2 = model.with_(mean_shift=shift, sigma=model.sigma * scn.vol_mult)
    return m2, dict(scn.engine), dec
