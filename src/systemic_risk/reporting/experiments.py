"""Reproducible research experiments (E01-E17).

Run with ``sysrisk experiments run --mode fast|standard|full`` or
``python scripts/run_experiments.py --mode standard``. Every experiment writes
JSON/CSV results to ``results/<experiment>/``, figures to ``figures/``, and a
manifest entry (config, seed, runtime, outputs) to ``results/manifest.json``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
import pandas as pd
from scipy import stats

from systemic_risk.balance_sheets.canadian import (
    canadian_system,
    composition_table,
    interbank_marginals,
    load_panels,
)
from systemic_risk.balance_sheets.synthetic import (
    demo_six_bank,
    random_balance_sheets,
    system_from_marginals,
)
from systemic_risk.clearing.eisenberg_noe import clear, fixed_recovery_cascade, outcome, relative_liabilities
from systemic_risk.config import FIGURES_DIR, METADATA_DIR, RESULTS_DIR, get_logger, load_config
from systemic_risk.contagion.debtrank import debtrank_ranking
from systemic_risk.data import osfi
from systemic_risk.econometrics import models as econ
from systemic_risk.econometrics.scenarios import (
    SCENARIOS,
    Scenario,
    apply_scenario,
    build_mapping,
)
from systemic_risk.fire_sales.engine import EngineConfig, run_contagion
from systemic_risk.networks.metrics import node_metrics, system_metrics
from systemic_risk.networks.topologies import density_controlled_network, matched_network
from systemic_risk.optimization import capital as opt
from systemic_risk.reconstruction.ensemble import generate_ensemble
from systemic_risk.reporting.manifest import Manifest, write_json
from systemic_risk.risk_metrics.measures import (
    CrisisDefinition,
    bootstrap_ci,
    conditional_default_matrix,
    covar,
    cvar,
    marginal_expected_shortfall,
    summarize,
)
from systemic_risk.simulation.montecarlo import (
    benchmark,
    convergence_table,
    evaluate,
    sample_shocks,
    simulate,
)
from systemic_risk.spectral import stability as spec
from systemic_risk.stochastic.calibration import (
    build_shock_model,
    calibrate,
    generic_shock_model,
    match_asset_vol,
)
from systemic_risk.validation import analysis as val
from systemic_risk.visualization import figures as fig

log = get_logger("experiments")
SYN = "SYNTHETIC experiment (simulated institutions); not real banks."
HYP = "Stress scenario inputs are HYPOTHETICAL unless labelled 'estimated'."


@dataclass
class Ctx:
    mode: str
    cfg: dict

    @property
    def seed(self) -> int:
        return int(self.cfg["seed"])

    @cached_property
    def manifest(self) -> Manifest:
        return Manifest(self.mode, self.cfg)

    @cached_property
    def panels(self):
        return load_panels()

    @cached_property
    def system(self):
        c = self.cfg["canada"]
        return canadian_system(c["date"], c["theta"], panels=self.panels)

    @cached_property
    def marginals(self):
        snap = osfi.snapshot(self.panels["balance_sheet_monthly"], self.system.data_status["date"])
        return interbank_marginals(snap, self.cfg["canada"]["theta"])

    @cached_property
    def ensemble(self):
        r, c = self.marginals
        return generate_ensemble(r, c, n_members=self.cfg["ensemble"]["n_members"], seed=self.seed)

    @cached_property
    def est(self):
        return calibrate()

    def model(self, dist: str = "gaussian"):
        s = self.cfg["shock"]
        k = len(build_shock_model(self.est).mu)
        sig = build_shock_model(self.est).sigma
        extra = {}
        if dist == "jump":
            extra = {"jump_mean": -1.0 * sig, "jump_sd": 0.5 * sig, "jump_intensity": s["jump_intensity"]}
        m = build_shock_model(self.est, dist=dist, nu=s["nu"], regime_prob=s["regime_prob"],
                              regime_vol_mult=s["regime_vol_mult"], regime_corr_shift=s["regime_corr_shift"],
                              horizon=s["horizon"], **extra)
        m, _ = match_asset_vol(m, self.system, self.est)
        if dist == "jump":  # jump sizes are defined relative to the matched vols
            m = m.with_(jump_mean=-1.0 * m.sigma, jump_sd=0.5 * m.sigma)
        _ = k
        return m

    @cached_property
    def engine_cfg(self) -> EngineConfig:
        return EngineConfig(**self.cfg["engine"])

    @cached_property
    def crisis(self) -> CrisisDefinition:
        return CrisisDefinition(**self.cfg["crisis"])

    @cached_property
    def econ(self) -> dict:
        sat = econ.satellite_panel()
        regs = econ.asset_class_regressions()
        return {"satellite": sat, "class_regs": regs}

    @cached_property
    def mapping(self):
        return build_mapping(self.system, self.model("gaussian"), self.econ["satellite"], self.econ["class_regs"])

    def scenario_model(self, name: str, dist: str = "student_t"):
        scn = SCENARIOS[name]
        m, eng, dec = apply_scenario(self.model(dist), scn, self.mapping)
        return m, replace(self.engine_cfg, **eng), dec

    @property
    def classes(self):
        return [a.name for a in self.system.asset_classes]

    def out(self, exp: str):
        d = RESULTS_DIR / exp
        d.mkdir(parents=True, exist_ok=True)
        return d


def _bank_loss(res):
    return res.equity0 - res.equity_plus


# ============================================================================ E01
def e01_data(ctx: Ctx):
    ctx.manifest.start("e01_data")
    d = ctx.out("e01_data")
    s = ctx.system
    bs = ctx.panels["balance_sheet_monthly"]
    summ = s.summary()
    summ["rwa_bcar"] = s.rwa
    summ["cet1_bcar"] = s.cet1
    summ["cet1_ratio_bcar"] = s.cet1 / s.rwa
    summ.to_csv(d / "canadian_balance_sheets.csv")
    comp = composition_table(s)
    comp.to_csv(d / "asset_composition.csv")
    checks = osfi.validate(bs[bs.bank.isin(osfi.BIG_SIX)])
    cov = bs[bs.bank.isin(osfi.BIG_SIX)].groupby("bank").agg(start=("date", "min"), end=("date", "max"), months=("date", "nunique"))
    import json

    ver = json.loads((METADATA_DIR / "series_verification.json").read_text())
    res = {"date": s.data_status["date"], "data_status": s.data_status,
           "aggregate_total_assets_gross": float(s.total_assets.sum()),
           "aggregate_equity": float(s.equity.sum()), "aggregate_interbank_within": float(s.L.sum()),
           "accounting_checks_pass_rate": checks[["identity_ok", "no_double_count_ok", "equity_positive_ok"]].mean().to_dict(),
           "n_bank_months_checked": int(len(checks)), "coverage": cov.astype(str).to_dict(orient="index"),
           "series_verification": [{k: v.get(k) for k in ("key", "source", "code", "status", "start", "end", "n_obs")} for v in ver]}
    outs = [write_json(res, d / "summary.json"), d / "canadian_balance_sheets.csv", d / "asset_composition.csv"]
    ea = bs[bs.bank.isin(osfi.BIG_SIX)].pivot(index="date", columns="bank", values="equity_to_assets")[osfi.BIG_SIX] * 100
    ea = ea.loc["2005":].reset_index()
    outs += fig.line_chart(ea, "date", osfi.BIG_SIX, FIGURES_DIR / "f00_equity_to_assets_history",
                           "Book equity / total assets, Big Six (OSFI M4)", "", "%",
                           "Source: OSFI M4 consolidated balance sheets (OBSERVED). Equity includes preferred shares and NCI; not a regulatory ratio.",
                           markers=False)
    outs += fig.grouped_bars(comp * 100, FIGURES_DIR / "f00b_asset_composition", "External asset composition by class",
                             "% of external assets", "Source: OSFI M4 (OBSERVED), mapped to model classes; repo_secured includes claims on FIs outside the six-bank network.",
                             stacked=True)
    ctx.manifest.record("e01_data", outs, {"theta": ctx.cfg["canada"]["theta"]})
    return res


# ============================================================================ E02
def e02_network_spectral(ctx: Ctx):
    ctx.manifest.start("e02_network_spectral")
    d = ctx.out("e02_network_spectral")
    s = ctx.system
    nm = node_metrics(s.L, s.names, s.total_assets, s.equity)
    nm["debtrank"] = pd.Series(debtrank_ranking(s.L, s.equity, s.names))
    nm["debtrank_linear"] = pd.Series(debtrank_ranking(s.L, s.equity, s.names, variant="linear", shock=0.1))
    sr = spec.spectral_report(s.L, s.equity, s.names)
    nm = nm.join(sr)
    nm.to_csv(d / "node_metrics.csv")
    sysm = system_metrics(s.L)
    M = spec.exposure_matrix(s.L, s.equity)
    eigs = np.linalg.eigvals(M)
    nn = spec.nonnormality(M)
    pr = spec.perron(M)
    # spectral radius across theta and across ensemble members
    rows = []
    for th in ctx.cfg["canada"]["theta_grid"]:
        st = canadian_system(ctx.cfg["canada"]["date"], th, panels=ctx.panels)
        rows.append({"theta": th, "rho": spec.spectral_radius(spec.exposure_matrix(st.L, st.equity)),
                     "rho_R40": spec.spectral_radius(spec.exposure_matrix(st.L, st.equity, recovery=0.4))})
    rho_theta = pd.DataFrame(rows)
    rho_ens = pd.DataFrame([{"method": m.method, "density": m.density,
                             "rho": spec.spectral_radius(spec.exposure_matrix(m.L, s.equity))} for m in ctx.ensemble])
    rho_ens.to_csv(d / "rho_ensemble.csv")
    res = {"system_metrics": sysm, "spectral_radius": pr.rho, "perron_simple": pr.simple, "irreducible": pr.irreducible,
           "spectral_gap": pr.gap, "nonnormality": nn, "rho_by_theta": rho_theta,
           "rho_ensemble_range": [float(rho_ens.rho.min()), float(rho_ens.rho.max())],
           "rho_ensemble_by_method": rho_ens.groupby("method").rho.agg(["min", "max", "mean"]),
           "eigenvalues": [[float(e.real), float(e.imag)] for e in eigs]}
    outs = [write_json(res, d / "summary.json"), d / "node_metrics.csv"]
    outs += fig.network_graph(s.L, s.names, s.total_assets, FIGURES_DIR / "f01_network", "Reconstructed Big Six interbank network (max-entropy)")
    outs += fig.matrix_heatmap(s.L, s.names, s.names, FIGURES_DIR / "f02_liabilities_heatmap",
                               "Interbank liabilities L[i, j] (row i owes column j)", "CAD bn")
    H = s.H[:, s.marketable_mask & (np.arange(s.K) != s.class_index("cash"))]
    Hn = H / np.linalg.norm(H, axis=1, keepdims=True)
    outs += fig.matrix_heatmap(Hn @ Hn.T, s.names, s.names, FIGURES_DIR / "f03_asset_overlap",
                               "Portfolio overlap: cosine similarity of marketable holdings", "cosine similarity",
                               "Source: OSFI M4 holdings (OBSERVED). Overlap drives the common-asset (fire-sale) channel.", fmt="{:.2f}")
    outs += fig.eigen_spectrum(eigs, FIGURES_DIR / "f04_eigen_spectrum", "Spectrum of capital-adjusted exposure matrix M")
    outs += fig.line_chart(rho_theta, "theta", ["rho", "rho_R40"], FIGURES_DIR / "f05_spectral_radius_sensitivity",
                           "Spectral radius vs. assumed within-network interbank share θ", "θ (calibrated assumption)",
                           "ρ(M)", fig.RECON_NOTE, labels=["ρ(M), zero recovery", "ρ((1-R)M), R = 40%"], hline=(1.0, "ρ = 1"))
    tg = spec.transient_growth(M, 25)
    res["transient_growth"] = tg
    write_json(res, d / "summary.json")
    ctx.manifest.record("e02_network_spectral", outs)
    return res


# ============================================================================ E03
def e03_demo(ctx: Ctx):
    ctx.manifest.start("e03_demo")
    d = ctx.out("e03_demo")
    s = demo_six_bank()
    shock = np.array([15.0, 0, 0, 0, 0, 0])
    fr = fixed_recovery_cascade(s.L, s.equity, shock, 0.2)
    x = s.external_assets - shock
    Pi = relative_liabilities(s.L, s.p_bar)
    en = clear(x, Pi, s.p_bar)
    o = outcome(x, s.L, s.ext_liab, en)
    rv = clear(x, Pi, s.p_bar, 0.9, 0.95)
    rec_grid = np.linspace(0, 1, 11)
    fail = [fixed_recovery_cascade(s.L, s.equity, shock, R).defaulted.mean() for R in rec_grid]
    # full engine with the same shock applied to A's illiquid book (record contagion rounds)
    G = np.ones((1, s.K))
    ill = s.H[0, ~s.marketable_mask].sum()
    B = np.ones((1, 6))
    B[0, 0] = 1 - 15.0 / ill
    eng = run_contagion(s, G, B, replace(ctx.engine_cfg, record_path=True))
    res = {"label": "SYNTHETIC (Appendix C)", "balance_sheets": s.summary(),
           "fixed_recovery": {"defaulted": dict(zip(s.names, fr.defaulted.tolist(), strict=True)),
                              "default_round": dict(zip(s.names, fr.default_round.tolist(), strict=True)), "rounds": fr.rounds,
                              "system_failure_rate": float(fr.defaulted.mean()),
                              "equity_destroyed": float(s.equity.sum() - np.maximum(fr.equity_path[-1], 0).sum())},
           "eisenberg_noe": {"payments": dict(zip(s.names, en.p.round(4).tolist(), strict=True)),
                             "defaults": dict(zip(s.names, en.default.tolist(), strict=True)),
                             "recovery": dict(zip(s.names, o.recovery.round(4).tolist(), strict=True)),
                             "equity_after": dict(zip(s.names, o.equity.round(4).tolist(), strict=True))},
           "rogers_veraart_090_095": {"payments": rv.p.round(4).tolist(), "defaults": rv.default.tolist()},
           "failure_rate_by_recovery": dict(zip(rec_grid.round(2).tolist(), fail, strict=True)),
           "engine": {"defaults": eng.default[0].tolist(), "systemic_loss": float(eng.systemic_loss[0]),
                      "fire_sale_loss": float(eng.fire_sale_loss[0]), "default_costs": float(eng.default_costs[0])}}
    outs = [write_json(res, d / "summary.json")]
    outs += fig.contagion_timeline(np.array(fr.equity_path), s.names, fr.default_round, FIGURES_DIR / "f07_default_cascade",
                                   "Fixed-recovery cascade: CAD 15bn shock to A, 20% recovery",
                                   "SYNTHETIC Appendix C network (hypothetical CAD bn). Circles mark default rounds. Educational comparison only.")
    eqp = np.array(eng.path["equity"])[:, 0, :]
    outs += fig.contagion_timeline(eqp, s.names, eng.default_round[0], FIGURES_DIR / "f08_contagion_timeline",
                                   "Joint clearing / fire-sale engine: same shock, endogenous recovery",
                                   "SYNTHETIC Appendix C network. Equity = x + Πᵀp - p̄ per round (provisional clearing valuation).")
    fdf = pd.DataFrame({"recovery": rec_grid, "failure_rate": fail})
    outs += fig.line_chart(fdf, "recovery", ["failure_rate"], FIGURES_DIR / "f07b_failure_rate_by_recovery",
                           "System failure rate vs. fixed recovery rate (CAD 15bn shock to A)", "Recovery rate", "Share of banks failing",
                           "SYNTHETIC Appendix C network; fixed-recovery cascade (not an equilibrium model).")
    ctx.manifest.record("e03_demo", outs)
    return res


# ============================================================================ E04
def e04_monte_carlo(ctx: Ctx):
    ctx.manifest.start("e04_monte_carlo")
    d = ctx.out("e04_monte_carlo")
    s = ctx.system
    S = ctx.cfg["monte_carlo"]["S_baseline"]
    out, losses, res_t = {}, {}, None
    for dist in ("gaussian", "student_t", "jump", "regime"):
        r, diag = simulate(s, ctx.model(dist), S, seed=ctx.seed, cfg=ctx.engine_cfg)
        sm = summarize(r, s.total_assets, s.names, ctx.crisis)
        sm["runtime_s"] = diag["runtime_s"]
        sm["ci95_CVaR_99_bootstrap"] = bootstrap_ci(r.systemic_loss, lambda x: cvar(x, 0.99), 300, seed=1)
        bl = _bank_loss(r)
        sm["MES_95"] = dict(zip(s.names, marginal_expected_shortfall(bl, r.systemic_loss, 0.95).tolist(), strict=True))
        cv = covar(bl, r.systemic_loss, 0.95)
        cv.index = s.names
        sm["CoVaR"] = cv
        out[dist] = sm
        losses[dist] = r.systemic_loss
        if dist == "student_t":
            res_t = r
    # conditional default probabilities (Student-t)
    C = conditional_default_matrix(res_t.default)
    pd.DataFrame(C, index=s.names, columns=s.names).to_csv(d / "conditional_default_t.csv")
    # convergence (Student-t, large S)
    Sc = ctx.cfg["monte_carlo"]["S_convergence"]
    rc, diag_c = simulate(s, ctx.model("student_t"), Sc, seed=ctx.seed + 1, cfg=ctx.engine_cfg, n_jobs=4)
    conv = convergence_table(rc.systemic_loss)
    conv["CVaR_0.99_se"] = [_cvar_se(rc.systemic_loss[:k], 0.99) for k in conv.N]
    conv["lo"] = conv["CVaR_0.99"] - 1.96 * conv["CVaR_0.99_se"]
    conv["hi"] = conv["CVaR_0.99"] + 1.96 * conv["CVaR_0.99_se"]
    conv.to_csv(d / "convergence.csv")
    out["convergence_runtime_s"] = diag_c["runtime_s"]
    np.savez_compressed(d / "losses.npz", **losses)
    outs = [write_json(out, d / "summary.json"), d / "conditional_default_t.csv", d / "convergence.csv"]
    note = fig.RECON_NOTE + " Shocks: calibrated to 2007-2026 market data, unconditional (no stress)."
    outs += fig.loss_distribution(losses, FIGURES_DIR / "f09_loss_distribution", "One-year systemic loss distribution (tail, log scale)",
                                  note=note, tail=True)
    tail = pd.DataFrame({k: [out[k][f"VaR_{a}"] for a in ("95", "99", "99.5")] + [out[k][f"CVaR_{a}"] for a in ("95", "99", "99.5")]
                         for k in out if k in losses}, index=["VaR 95", "VaR 99", "VaR 99.5", "ES 95", "ES 99", "ES 99.5"])
    tail.to_csv(d / "tail_measures.csv")
    outs += fig.grouped_bars(tail, FIGURES_DIR / "f10_expected_shortfall", "VaR and Expected Shortfall by shock distribution",
                             "CAD bn", note + " Variance-matched distributions.")
    outs += fig.matrix_heatmap(C, s.names, s.names, FIGURES_DIR / "f11_conditional_default",
                               "P(row bank defaults | column bank defaults), Student-t shocks", "probability", fig.RECON_NOTE, fmt="{:.2f}")
    outs += fig.line_chart(conv, "N", ["CVaR_0.99"], FIGURES_DIR / "f09b_mc_convergence", "Monte Carlo convergence of ES 99%",
                           "Number of scenarios", "ES 99% (CAD bn)", note + " Band: ±1.96 asymptotic s.e.",
                           band={"CVaR_0.99": ("lo", "hi")}, logx=True)
    gt = pd.DataFrame({"metric": ["PD (mean)", "Crisis prob.", "ES 99", "ES 99.5"]})
    for k in losses:
        gt[k] = [np.mean(list(out[k]["pd"].values())), out[k]["crisis_prob"], out[k]["CVaR_99"], out[k]["CVaR_99.5"]]
    gt.to_csv(d / "gaussian_vs_heavy.csv", index=False)
    ratio = gt.set_index("metric").div(gt.set_index("metric")["gaussian"], axis=0)
    outs += fig.grouped_bars(ratio.drop(columns="gaussian"), FIGURES_DIR / "f16_gaussian_vs_heavy",
                             "Heavy-tailed vs. Gaussian shocks (ratio to Gaussian, equal variance)", "ratio to Gaussian", note)
    ctx.manifest.record("e04_monte_carlo", outs, {"S": S, "S_convergence": Sc}, seed=ctx.seed)
    return out


def _cvar_se(x, a):
    from systemic_risk.risk_metrics.measures import cvar_se

    return cvar_se(x, a)


# ============================================================================ E05
def e05_reconstruction(ctx: Ctx):
    ctx.manifest.start("e05_reconstruction")
    d = ctx.out("e05_reconstruction")
    s = ctx.system
    S = ctx.cfg["reconstruction_uncertainty"]["S"]
    rows = []
    for regime in ("baseline", "severe_recession"):
        m, eng, _ = ctx.scenario_model(regime)
        sh = sample_shocks(m, S, ctx.seed + 5, ctx.classes)
        for k, mem in enumerate(ctx.ensemble):
            r = evaluate(s, sh, eng, L=mem.L)
            pdv = r.default.mean(0)
            rows.append({"regime": regime, "member": k, "method": mem.method, "density": mem.density,
                         "rho": spec.spectral_radius(spec.exposure_matrix(mem.L, s.equity)),
                         "CVaR_99": cvar(r.systemic_loss, 0.99), "expected_loss": float(r.systemic_loss.mean()),
                         "crisis_prob": float(ctx.crisis.indicator(r, s.total_assets).mean()),
                         "expected_defaults": float(r.n_defaults.mean()), "fire_sale_loss": float(r.fire_sale_loss.mean()),
                         **{f"pd_{b}": float(p) for b, p in zip(s.names, pdv, strict=True)},
                         "most_vulnerable": s.names[int(np.argmax(pdv))]})
    df = pd.DataFrame(rows)
    df.to_csv(d / "ensemble_results.csv", index=False)
    summ = {}
    for regime, g in df.groupby("regime"):
        summ[regime] = {"CVaR_99_range": [g.CVaR_99.min(), g.CVaR_99.max()], "CVaR_99_q05_q95": g.CVaR_99.quantile([0.05, 0.95]).tolist(),
                        "crisis_prob_range": [g.crisis_prob.min(), g.crisis_prob.max()],
                        "maxent_CVaR_99": float(g[g.member == 0].CVaR_99.iloc[0]),
                        "most_vulnerable_counts": g.most_vulnerable.value_counts().to_dict(),
                        "by_method": g.groupby("method")[["CVaR_99", "crisis_prob", "density"]].mean()}
    # theta sensitivity (maxent)
    m, eng, _ = ctx.scenario_model("severe_recession")
    sh = sample_shocks(m, S, ctx.seed + 6, ctx.classes)
    trows = []
    for th in ctx.cfg["canada"]["theta_grid"]:
        st = canadian_system(ctx.cfg["canada"]["date"], th, panels=ctx.panels)
        r = evaluate(st, sh, eng)
        trows.append({"theta": th, "CVaR_99": cvar(r.systemic_loss, 0.99), "crisis_prob": float(ctx.crisis.indicator(r, st.total_assets).mean())})
    summ["theta_sensitivity_severe"] = pd.DataFrame(trows)
    summ["note"] = "Sensitivity ensemble with matched marginals and common shocks; NOT a posterior distribution over true exposures."
    outs = [write_json(summ, d / "summary.json"), d / "ensemble_results.csv"]
    sev = df[df.regime == "severe_recession"]
    outs += fig.box_by_group({m: g.CVaR_99.values for m, g in sev.groupby("method")}, FIGURES_DIR / "f20_reconstruction_uncertainty",
                             "ES 99% across reconstructed networks (severe recession, matched marginals)", "ES 99% (CAD bn)",
                             fig.RECON_NOTE + " " + HYP)
    ctx.manifest.record("e05_reconstruction", outs, {"S": S, "n_members": len(ctx.ensemble)}, seed=ctx.seed + 5)
    return summ


# ============================================================================ E06
def _importance_on(system, L, cfg, prop_shock, abs_shock):
    rows = []
    ill = system.H[:, ~system.marketable_mask].sum(1)
    G = np.ones((1, system.K))
    for kind, amount in (("proportional", prop_shock), ("absolute", abs_shock)):
        if amount <= 0:
            continue
        for i in range(system.n):
            B = np.ones((1, system.n))
            B[0, i] = 1 - (amount if kind == "proportional" else min(abs_shock / ill[i], 0.99))
            r = run_contagion(system, G, B, cfg, L=L)
            rows.append({"kind": kind, "bank": system.names[i], "systemic_loss": float(r.systemic_loss[0]),
                         "direct_shock": float(r.shock_loss[0]), "amplification": float(r.systemic_loss[0] / r.shock_loss[0]) if r.shock_loss[0] > 0 else float("nan"),
                         "secondary_defaults": int(r.default[0].sum() - r.default[0, i]),
                         "external_creditor_loss": float(r.external_creditor_loss[0]),
                         "fire_sale_loss": float(r.fire_sale_loss[0]), "default_costs": float(r.default_costs[0]),
                         "own_default": bool(r.default[0, i])})
    return pd.DataFrame(rows)


def e06_importance(ctx: Ctx):
    ctx.manifest.start("e06_importance")
    d = ctx.out("e06_importance")
    s = ctx.system
    ic = ctx.cfg["importance"]
    # stressed conditions: severe-recession mean shift applied to all classes plus the idiosyncratic shock
    allr = []
    for k, mem in enumerate(ctx.ensemble):
        df = _importance_on(s, mem.L, ctx.engine_cfg, ic["proportional_shock"], ic["absolute_shock"])
        df["member"] = k
        allr.append(df)
    imp = pd.concat(allr)
    imp.to_csv(d / "importance_all_members.csv", index=False)
    base = imp[(imp.member == 0) & (imp.kind == "proportional")].set_index("bank")
    nm = node_metrics(s.L, s.names, s.total_assets, s.equity)
    rank_vars = {"total_assets": s.total_assets, "equity": s.equity, "leverage": s.total_assets / s.equity,
                 "pagerank": nm["pagerank_exposure"].to_numpy(), "eigenvector": nm["eigenvector_exposure"].to_numpy(),
                 "debtrank": np.array(list(debtrank_ranking(s.L, s.equity, s.names).values())),
                 "spectral_sensitivity": -spec.sensitivity_to_equity(s.L, s.equity)}
    # MES from a stressed MC
    m, eng, _ = ctx.scenario_model("severe_recession")
    r, _ = simulate(s, m, ctx.cfg["reconstruction_uncertainty"]["S"], seed=ctx.seed + 7, cfg=eng)
    rank_vars["MES_95"] = marginal_expected_shortfall(_bank_loss(r), r.systemic_loss, 0.95)
    target = base.loc[s.names, "systemic_loss"].to_numpy()
    corr = {k: {"spearman": float(stats.spearmanr(v, target).statistic), "kendall": float(stats.kendalltau(v, target).statistic)}
            for k, v in rank_vars.items()}
    # rank stability across ensemble
    ranks = imp[imp.kind == "proportional"].pivot(index="member", columns="bank", values="systemic_loss")[s.names].rank(axis=1, ascending=False)
    # synthetic n=50: power to detect size vs. systemic impact relation
    syn = _importance_synthetic(ctx)
    res = {"ranking_proportional_maxent": base[["systemic_loss", "amplification", "secondary_defaults", "fire_sale_loss"]],
           "rank_correlations_with_simulated_impact": corr,
           "rank_distribution_across_ensemble": ranks.describe().loc[["mean", "min", "max"]],
           "synthetic_n50": syn,
           "caveat": "Six-bank rank correlations have very low power (n=6); rankings depend on reconstructed exposures and are not claims about the named banks."}
    outs = [write_json(res, d / "summary.json"), d / "importance_all_members.csv"]
    sl = imp[imp.kind == "proportional"].groupby("bank").systemic_loss
    outs += fig.bar_chart(sl.mean()[s.names], FIGURES_DIR / "f06_systemic_importance",
                          "Systemic loss when one bank's loan book loses 10% (mean over network ensemble)", "CAD bn",
                          fig.RECON_NOTE + " Error bars: ±1 s.d. across reconstructed networks.", err=sl.std()[s.names])
    outs += fig.scatter_xy(syn["table"]["total_assets"], syn["table"]["systemic_loss"], FIGURES_DIR / "f06b_size_vs_impact_synthetic",
                           "Size vs. simulated systemic impact (synthetic n = 50)", "Total assets (CAD bn)",
                           "Systemic loss from idiosyncratic shock (CAD bn)", SYN)
    ctx.manifest.record("e06_importance", outs, ic, seed=ctx.seed + 7)
    return res


def _importance_synthetic(ctx: Ctx):
    rng = np.random.default_rng(ctx.seed + 8)
    marg = random_balance_sheets(50, rng)
    L, _ = matched_network("core_periphery", marg["ib_liabilities"], marg["ib_assets"], rng)
    s = system_from_marginals(marg, L)
    df = _importance_on(s, s.L, ctx.engine_cfg, ctx.cfg["importance"]["proportional_shock"], 0)
    df = df[df.kind == "proportional"].set_index("bank")
    nm = node_metrics(s.L, s.names, s.total_assets, s.equity)
    df["total_assets"] = s.total_assets
    df["pagerank"] = nm["pagerank_exposure"].to_numpy()
    df["debtrank"] = list(debtrank_ranking(s.L, s.equity, s.names).values())
    try:
        df["spectral"] = -spec.sensitivity_to_equity(s.L, s.equity)
    except ValueError:
        df["spectral"] = np.nan
    df["impact_per_asset"] = df["systemic_loss"] / df["total_assets"]
    out = {"table": df}
    for c in ("total_assets", "pagerank", "debtrank", "spectral"):
        x = df[c].to_numpy()
        ok = np.isfinite(x)
        rho, p = stats.spearmanr(x[ok], df["systemic_loss"].to_numpy()[ok])
        out[f"spearman_{c}"] = {"rho": float(rho), "p": float(p)}
    small = df["total_assets"] <= df["total_assets"].quantile(0.5)
    out["small_banks_in_top10_impact"] = int(df[small].index.isin(df.systemic_loss.nlargest(10).index).sum())
    out["max_impact_per_asset_small_vs_large"] = [float(df[small].impact_per_asset.max()), float(df[~small].impact_per_asset.max())]
    return out


# ============================================================================ E07
def e07_scenarios(ctx: Ctx):
    ctx.manifest.start("e07_scenarios")
    d = ctx.out("e07_scenarios")
    s = ctx.system
    S = ctx.cfg["monte_carlo"]["S_scenario"]
    var_res, var_info = econ.fit_var()
    vpath = econ.var_scenario_quantile(var_res, q=0.01, n_sims=5000, seed=ctx.seed)
    macro = {"gdp_growth": float(vpath["gdp_growth"].sum()), "hpi_growth": float(vpath["hpi_growth"].sum()),
             "unemp_change": 0.0, "policy_change": float(vpath["policy_rate"].iloc[-1] - var_res.endog[-1][var_res.names.index("policy_rate")]),
             "d_credit_spread": float(vpath["credit_spread"].iloc[-1] - var_res.endog[-1][var_res.names.index("credit_spread")])}
    SCENARIOS["var_severe_estimated"] = Scenario("var_severe_estimated", "VAR 1%-quantile GDP path (statistically estimated)",
                                                 macro, kind="estimated")
    rows, dec_all = [], {}
    for name, scn in SCENARIOS.items():
        m, eng_over, dec = apply_scenario(ctx.model("student_t"), scn, ctx.mapping)
        r, _ = simulate(s, m, S, seed=ctx.seed + 11, cfg=replace(ctx.engine_cfg, **eng_over))
        sm = summarize(r, s.total_assets, s.names, ctx.crisis)
        rows.append({"scenario": name, "kind": scn.kind, "description": scn.description, "expected_loss": sm["expected_loss"],
                     "ES_99": sm["CVaR_99"], "ES_99_se": sm["CVaR_99_se"], "crisis_prob": sm["crisis_prob"],
                     "crisis_prob_se": sm["crisis_prob_se"], "expected_defaults": sm["expected_defaults"],
                     "fire_sale_loss": sm["expected_fire_sale_loss"], "external_loss": sm["expected_external_creditor_loss"],
                     "predicted_bank_return": ctx.mapping.predicted_bank_return(scn.macro),
                     "implied_bank_return": ctx.mapping.implied_bank_return(dec["total"])})
        dec_all[name] = {"macro": scn.macro, **dec, "engine_overrides": scn.engine, "vol_mult": scn.vol_mult}
    df = pd.DataFrame(rows).set_index("scenario")
    df.to_csv(d / "scenarios.csv")
    res = {"table": df, "decomposition": dec_all, "var_info": var_info, "var_path": vpath, "note": HYP}
    outs = [write_json(res, d / "summary.json"), d / "scenarios.csv"]
    outs += fig.bar_chart(df["crisis_prob"], FIGURES_DIR / "f21_stress_scenarios", "Systemic crisis probability by stress scenario",
                          "Probability", fig.RECON_NOTE + " " + HYP + " Error bars: MC s.e.", err=df["crisis_prob_se"],
                          highlight=["var_severe_estimated"])
    ctx.manifest.record("e07_scenarios", outs, {"S": S}, seed=ctx.seed + 11)
    return res


# ============================================================================ E08
def e08_historical(ctx: Ctx):
    ctx.manifest.start("e08_historical")
    d = ctx.out("e08_historical")
    panel = econ.load_panel()
    sat_pre = econ.satellite_panel(split="2019-12-31")
    sat_full = econ.satellite_panel(split="2026-12-31")
    regs_pre = econ.asset_class_regressions(split="2019-12-31")
    regs_full = econ.asset_class_regressions(split="2026-12-31")
    rows = []
    for name, (start, end, kind) in val.HISTORICAL_WINDOWS.items():
        sys_h = canadian_system(start, ctx.cfg["canada"]["theta"], panels=ctx.panels)
        sat, regs = (sat_pre, regs_pre) if kind == "pseudo_out_of_sample" else (sat_full, regs_full)
        est = calibrate(end=start, save=False) if pd.Timestamp(start) > pd.Timestamp("2012-01-01") else ctx.est
        m, _ = match_asset_vol(build_shock_model(est, dist="student_t", nu=4), sys_h, est)
        horizon = (pd.Timestamp(end) - pd.Timestamp(start)).days / 365.25
        m = m.with_(horizon=horizon)
        mp = build_mapping(sys_h, m, sat, regs)
        macro = val.realised_macro(panel, start, end, econ.MACRO_REGRESSORS)
        scn = Scenario(name, f"realised {start}..{end}", macro, kind=kind)
        mm, _eng, dec = apply_scenario(m, scn, mp)
        r, _ = simulate(sys_h, mm, ctx.cfg["monte_carlo"]["S_scenario"], seed=ctx.seed + 13, cfg=ctx.engine_cfg)
        eq_loss_pct = 100 * (_bank_loss(r) / r.equity0).mean(0)
        real = val.realised_outcomes(start, end)
        rows.append({"window": name, "kind": kind, "start": start, "end": end,
                     "predicted_bank_asset_return_pct": 100 * mp.predicted_bank_return(macro),
                     "realised_deleveraged_return_pct": real["mean_deleveraged_return_pct"],
                     "model_mean_equity_loss_pct": float(eq_loss_pct.mean()),
                     "realised_mean_equity_log_return_pct": real["mean_equity_log_return_pct"],
                     "model_prob_any_default": float((r.n_defaults > 0).mean()), "observed_defaults": 0,
                     "model_ES99": cvar(r.systemic_loss, 0.99)})
    df = pd.DataFrame(rows).set_index("window")
    df.to_csv(d / "historical.csv")
    res = {"table": df, "notes": val.__doc__}
    outs = [write_json(res, d / "summary.json"), d / "historical.csv"]
    comp = df[["predicted_bank_asset_return_pct", "realised_deleveraged_return_pct"]]
    comp.columns = ["model-predicted (satellite)", "realised (deleveraged equity)"]
    outs += fig.grouped_bars(comp, FIGURES_DIR / "f21b_historical_validation", "Historical windows: predicted vs. realised bank asset return",
                             "% over window", "GFC: in-sample reconstruction. COVID/2022-23/2023: pseudo-out-of-sample (mapping estimated 2005-2019). No Big Six default occurred in any window.")
    ctx.manifest.record("e08_historical", outs, seed=ctx.seed + 13)
    return res


# ============================================================================ E09
def e09_topology(ctx: Ctx):
    ctx.manifest.start("e09_topology")
    d = ctx.out("e09_topology")
    tc = ctx.cfg["topology"]
    n, S = tc["n"], tc["S"]
    topos = ["complete", "erdos_renyi", "scale_free", "small_world", "sparse_ring", "core_periphery", "modular", "hub_spoke"]
    base_model = generic_shock_model(n, class_vol=0.02, rho=0.5, bank_vol=0.01)
    cls = [a.name for a in demo_six_bank().asset_classes]
    ill = [c for c in ("res_mortgages", "cre", "corp_loans", "consumer_loans")]

    def shocks(mag, seed):
        shift = np.array([-mag if c in ill else (-mag / 2 if c in ("corp_bonds", "equities") else 0.0) for c in base_model.class_names])
        return sample_shocks(base_model.with_(mean_shift=shift), S, seed, cls)

    rows = []
    ib_shares = tc.get("interbank_shares", [0.08, 0.20])
    for sd, ibs in ((sd, ibs) for sd in range(tc["n_seeds"]) for ibs in ib_shares):
        rng = np.random.default_rng(ctx.seed + 100 + sd)
        marg = random_balance_sheets(n, rng, interbank_share=ibs)
        nets = {}
        for t in topos:
            L, info = matched_network(t, marg["ib_liabilities"], marg["ib_assets"], np.random.default_rng(sd), density=0.1)
            nets[t] = (system_from_marginals(marg, L), info)
        for mag in tc["shock_grid"]:
            sh = shocks(mag, ctx.seed + sd)
            for t, (s, info) in nets.items():
                r = evaluate(s, sh, ctx.engine_cfg)
                rows.append({"seed": sd, "interbank_share": ibs, "topology": t, "shock": mag, "density": info["density"],
                             "crisis_prob": float(ctx.crisis.indicator(r, s.total_assets).mean()),
                             "default_share": float(r.default.mean()), "ES_99": cvar(r.systemic_loss, 0.99),
                             "rho": spec.spectral_radius(spec.exposure_matrix(s.L, s.equity)),
                             "augmented_links": info["augmented_links"]})
    topo = pd.DataFrame(rows)
    topo.to_csv(d / "topology.csv", index=False)
    # density x shock phase diagram (Erdos-Renyi)
    prow = []
    for sd in range(tc["n_seeds"]):
        rng = np.random.default_rng(ctx.seed + 200 + sd)
        marg = random_balance_sheets(n, rng)
        for dens in tc["density_grid"]:
            L, info = density_controlled_network(marg["ib_liabilities"], marg["ib_assets"], np.random.default_rng(sd), density=dens)
            s = system_from_marginals(marg, L)
            for mag in tc["shock_grid"]:
                r = evaluate(s, shocks(mag, ctx.seed + sd), ctx.engine_cfg)
                prow.append({"seed": sd, "density": dens, "realised_density": info["density"], "shock": mag,
                             "default_share": float(r.default.mean()), "crisis_prob": float(ctx.crisis.indicator(r, s.total_assets).mean()),
                             "rho": spec.spectral_radius(spec.exposure_matrix(s.L, s.equity)), "ES_99": cvar(r.systemic_loss, 0.99)})
    dens_df = pd.DataFrame(prow)
    dens_df.to_csv(d / "density_phase.csv", index=False)
    # leverage x illiquidity phase diagram (core-periphery, medium shock)
    lrow = []
    mag = tc.get("leverage_shock", tc["shock_grid"][len(tc["shock_grid"]) // 2])
    for sd in range(tc["n_seeds"]):
        for lev in tc["leverage_grid"]:
            rng = np.random.default_rng(ctx.seed + 300 + sd)
            marg = random_balance_sheets(n, rng, mean_equity_ratio=lev)
            L, _ = matched_network("core_periphery", marg["ib_liabilities"], marg["ib_assets"], np.random.default_rng(sd))
            s = system_from_marginals(marg, L)
            sh = shocks(mag, ctx.seed + sd)
            for ill_s in tc["illiquidity_grid"]:
                r = evaluate(s, sh, replace(ctx.engine_cfg, impact_scale=ill_s))
                lrow.append({"seed": sd, "equity_ratio": lev, "impact_scale": ill_s, "default_share": float(r.default.mean()),
                             "crisis_prob": float(ctx.crisis.indicator(r, s.total_assets).mean()),
                             "fire_sale_loss_share": float(r.fire_sale_loss.mean() / s.equity.sum())})
    lev_df = pd.DataFrame(lrow)
    lev_df.to_csv(d / "leverage_illiquidity.csv", index=False)
    # nonmonotonicity test (robust-yet-fragile): does default share fall with density for small shocks and rise for large?
    trend = {}
    perm_rng = np.random.default_rng(ctx.seed + 400)
    for mag, g in dens_df.groupby("shock"):
        x, y = g["realised_density"].to_numpy(), g["default_share"].to_numpy()
        n_pts = len(g)
        if n_pts < 5 or np.ptp(x) == 0 or np.ptp(y) == 0:
            trend[str(mag)] = {"spearman_density_vs_default_share": None, "n_runs": n_pts,
                               "note": "too few points / no variation for a meaningful rank correlation"}
            continue
        rho = stats.spearmanr(x, y).statistic
        # permutation p-value (two-sided); runs are pooled over seeds, so this is descriptive, not a formal test
        perm = np.array([stats.spearmanr(x, perm_rng.permutation(y)).statistic for _ in range(2000)])
        p_perm = float((np.sum(np.abs(perm) >= abs(rho) - 1e-12) + 1) / (len(perm) + 1))
        per_density = g.groupby("density")["default_share"].mean()
        trend[str(mag)] = {"spearman_density_vs_default_share": float(rho), "permutation_p": p_perm, "n_runs": n_pts,
                           "mean_default_share_by_density": per_density.to_dict()}
    res = {"topology_mean": topo.groupby(["interbank_share", "topology", "shock"])[["crisis_prob", "default_share", "ES_99"]].mean(),
           "topology_spread_default_share": topo.groupby(["interbank_share", "shock", "topology"]).default_share.mean()
                                                .groupby(level=[0, 1]).agg(lambda x: x.max() - x.min()),
           "density_trend_by_shock": trend,
           "rho_vs_crisis": {"share_runs_rho_below_1_with_crisis": float(((dens_df.rho < 1) & (dens_df.crisis_prob > 0)).mean()),
                             "n_runs_rho_below_1": int((dens_df.rho < 1).sum())},
           "note": SYN + " Interbank marginals and balance sheets matched across topologies within each seed."}
    outs = [write_json(res, d / "summary.json"), d / "topology.csv", d / "density_phase.csv", d / "leverage_illiquidity.csv"]
    for ibs, suffix in zip(ib_shares, ["", "_high_interbank", "_ib3", "_ib4"], strict=False):
        tm = topo[topo.interbank_share == ibs].groupby(["shock", "topology"]).default_share.mean().unstack()[topos].reset_index()
        outs += fig.line_chart(tm, "shock", topos, FIGURES_DIR / f"f12b_topology_comparison{suffix}",
                               f"Default share by network topology (interbank = {ibs:.0%} of assets)",
                               "Common loan-book shock (log-return shift)", "Mean share of banks defaulting", SYN)
    dd = dens_df.groupby(["density", "shock"]).default_share.mean().unstack()
    outs += fig.phase_diagram(dd.to_numpy(), list(dd.columns), list(dd.index), FIGURES_DIR / "f15_phase_density_shock",
                              "Phase diagram: default share by connectivity and shock size", "Shock size", "Link density (sparse backbone + random links)",
                              "mean default share", SYN)
    dn = dens_df.groupby("density")[["default_share", "ES_99"]].mean().reset_index()
    outs += fig.line_chart(dn, "density", ["default_share"], FIGURES_DIR / "f12_density_vs_risk", "Network density vs. systemic risk",
                           "Link density", "Mean default share (avg. over shocks)", SYN)
    lv = lev_df.groupby(["equity_ratio", "impact_scale"]).default_share.mean().unstack()
    outs += fig.phase_diagram(lv.to_numpy(), list(lv.columns), list(lv.index), FIGURES_DIR / "f15b_phase_leverage_illiquidity",
                              "Phase diagram: default share by capitalisation and market illiquidity", "Price-impact multiplier",
                              "Mean equity / assets", "mean default share", SYN)
    lv2 = lev_df.groupby("equity_ratio").default_share.mean().reset_index()
    outs += fig.line_chart(lv2, "equity_ratio", ["default_share"], FIGURES_DIR / "f13_leverage_vs_risk", "Capitalisation vs. systemic risk",
                           "Mean equity / assets", "Mean default share", SYN)
    il = lev_df.groupby("impact_scale")[["fire_sale_loss_share"]].mean().reset_index()
    outs += fig.line_chart(il, "impact_scale", ["fire_sale_loss_share"], FIGURES_DIR / "f14_illiquidity_vs_contagion",
                           "Market illiquidity vs. fire-sale losses", "Price-impact multiplier", "Fire-sale loss / system equity", SYN, logx=True)
    outs += fig.scatter_xy(dens_df.rho, dens_df.default_share, FIGURES_DIR / "f05b_rho_vs_defaults",
                           "Spectral radius vs. simulated default share", "ρ(M)", "Default share", SYN,
                           groups=np.where(dens_df.shock >= np.median(tc["shock_grid"]), "large shocks", "small shocks"), vline=(1.0, "ρ = 1"))
    ctx.manifest.record("e09_topology", outs, tc, seed=ctx.seed + 100)
    return res


# ============================================================================ E10/E11
def e10_ablation(ctx: Ctx):
    ctx.manifest.start("e10_ablation")
    d = ctx.out("e10_ablation")
    S = ctx.cfg["monte_carlo"]["S_scenario"]
    mg, eng, _ = ctx.scenario_model("severe_recession", "gaussian")
    mt, _, _ = ctx.scenario_model("severe_recession", "student_t")
    shg = sample_shocks(mg, S, ctx.seed + 21, ctx.classes)
    sht = sample_shocks(mt, S, ctx.seed + 21, ctx.classes)
    df = val.ablation(ctx.system, shg, sht, eng, [m.L for m in ctx.ensemble[:10]], crisis=ctx.crisis)
    df.to_csv(d / "ablation.csv")
    outs = [write_json({"table": df, "scenario": "severe_recession", "note": HYP}, d / "summary.json"), d / "ablation.csv"]
    outs += fig.bar_chart(df["CVaR_0.99"], FIGURES_DIR / "f22_ablation", "Model ablation: ES 99% (severe recession)", "ES 99% (CAD bn)",
                          fig.RECON_NOTE + " " + HYP, horizontal=True, highlight=["combined_multilayer"])
    ctx.manifest.record("e10_ablation", outs, {"S": S}, seed=ctx.seed + 21)
    return df


def e11_sensitivity(ctx: Ctx):
    ctx.manifest.start("e11_sensitivity")
    d = ctx.out("e11_sensitivity")
    sc = ctx.cfg["sensitivity"]
    m, eng, _ = ctx.scenario_model("severe_recession")
    out = val.run_sensitivity(lambda th: canadian_system(ctx.cfg["canada"]["date"], th, panels=ctx.panels), m, eng, sc["S"],
                              ctx.seed + 31, method=sc["method"], n_traj=sc.get("n_traj", 10))
    for k in ("CVaR_0.99", "crisis_prob"):
        out[k].to_csv(d / f"sensitivity_{k}.csv")
    outs = [write_json(out, d / "summary.json")]
    col = "mu_star" if sc["method"] == "morris" else "ST"
    outs += fig.bar_chart(out["CVaR_0.99"][col], FIGURES_DIR / "f23_global_sensitivity",
                          f"Global sensitivity of ES 99% ({sc['method'].title()} {col})", col + " (CAD bn)" if col == "mu_star" else col,
                          fig.RECON_NOTE + " " + HYP, horizontal=True)
    ctx.manifest.record("e11_sensitivity", outs, sc, seed=ctx.seed + 31)
    return out


# ============================================================================ E12-E15
def _opt_setup(ctx: Ctx):
    oc = ctx.cfg["optimization"]
    m, eng, _ = ctx.scenario_model(oc["scenario"], oc["dist"])
    sh_opt = sample_shocks(m, oc["S_opt"], ctx.seed + 41, ctx.classes)
    sh_eval = sample_shocks(m, oc["S_eval"], ctx.seed + 42, ctx.classes)  # independent evaluation sample
    rng = np.random.default_rng(ctx.seed + 43)
    others = list(rng.permutation(np.arange(1, len(ctx.ensemble))))
    ntr, nte = oc["n_train_networks"], oc["n_test_networks"]
    train = [ctx.ensemble[0].L] + [ctx.ensemble[i].L for i in others[: ntr - 1]]
    test = [ctx.ensemble[i].L for i in others[ntr - 1: ntr - 1 + nte]]
    return oc, eng, sh_opt, sh_eval, train, test


def e12_optimization(ctx: Ctx):
    ctx.manifest.start("e12_optimization")
    d = ctx.out("e12_optimization")
    s = ctx.system
    oc, eng, sh_opt, sh_eval, train, test = _opt_setup(ctx)
    B, a = oc["budget"], oc["alpha"]
    allocs = opt.heuristic_allocations(s, B)
    single = opt.Problem(s, sh_opt, [s.L], B, eng, a)
    c_marg, grad = opt.marginal_allocation(single)
    allocs["marginal_systemic_risk"] = c_marg
    runs = {}
    g1 = opt.greedy(single, steps=oc["greedy_steps"])
    runs["cvar_single_greedy"] = g1
    s1 = opt.slp(single, c0=g1.c, iters=oc["slp_iters"])
    runs["cvar_single_slp_from_greedy"] = s1
    best_single = s1 if s1.value <= g1.value else g1
    allocs["cvar_optimized_single_network"] = best_single.c
    # robust: mixture over training networks, and worst case
    mix = opt.Problem(s, sh_opt, train, B, eng, a, aggregation="mixture")
    gm = opt.greedy(mix, steps=oc["greedy_steps"])
    runs["robust_mixture_greedy"] = gm
    allocs["robust_cvar_mixture"] = gm.c
    worst = opt.Problem(s, sh_opt, train, B, eng, a, aggregation="worst")
    gw = opt.greedy(worst, steps=oc["greedy_steps"])
    runs["robust_worstcase_greedy"] = gw
    allocs["robust_cvar_worstcase"] = gw.c
    # initialisation / method sensitivity on the single-network problem
    runs["slp_from_equal"] = opt.slp(single, c0=np.full(s.n, B / s.n), iters=oc["slp_iters"])
    runs["cobyla_from_equal"] = opt.cobyla(single, maxiter=60 if ctx.mode == "fast" else 150)
    if oc.get("run_de"):
        runs["differential_evolution"] = opt.differential_evolution(single, maxiter=15, popsize=6, seed=ctx.seed)
    # alternative objectives (single network)
    for obj, loss in (("crisis_prob", "systemic"), ("cvar", "external"), ("mean", "systemic"), ("defaults", "systemic")):
        p = opt.Problem(s, sh_opt, [s.L], B, eng, a, objective=obj, loss=loss)
        runs[f"alt_{obj}_{loss}"] = opt.greedy(p, steps=max(5, oc["greedy_steps"] // 2))
        allocs[f"alt_min_{obj}_{loss}"] = runs[f"alt_{obj}_{loss}"].c
    # out-of-sample evaluation: (i) maxent network, new shocks; (ii) held-out networks, new shocks
    oos_single = opt.compare_strategies(allocs, s, sh_eval, [s.L], eng, a)
    oos_heldout = opt.compare_strategies(allocs, s, sh_eval.subset(slice(0, oc["S_eval"] // 2)), test, eng, a)
    insample = {k: single.value(c) for k, c in allocs.items()}
    oos_single["in_sample_CVaR_single"] = pd.Series(insample)
    oos_single.to_csv(d / "strategies_oos_maxent.csv")
    oos_heldout.to_csv(d / "strategies_oos_heldout_networks.csv")
    # paired bootstrap CI for CVaR difference vs equal (CRN, maxent network)
    base_eq = evaluate(s.with_capital_injection(allocs["equal"]), sh_eval, eng).systemic_loss
    paired = {}
    for k in ("cvar_optimized_single_network", "robust_cvar_mixture", "robust_cvar_worstcase", "asset_size", "debtrank"):
        lk = evaluate(s.with_capital_injection(allocs[k]), sh_eval, eng).systemic_loss
        idx_rng = np.random.default_rng(1)
        diffs = []
        for _ in range(300):
            ii = idx_rng.integers(0, len(lk), len(lk))
            diffs.append(cvar(lk[ii], a) - cvar(base_eq[ii], a))
        paired[k] = {"diff_CVaR_vs_equal": cvar(lk, a) - cvar(base_eq, a), "ci95": np.quantile(diffs, [0.025, 0.975]).tolist()}
    res = {"budget": B, "alpha": a, "scenario": oc["scenario"], "dist": oc["dist"], "S_opt": oc["S_opt"], "S_eval": oc["S_eval"],
           "n_train_networks": len(train), "n_test_networks": len(test),
           "allocations": {k: dict(zip(s.names, np.round(v, 3).tolist(), strict=True)) for k, v in allocs.items()},
           "marginal_gradient_dCVaR_dc": dict(zip(s.names, grad.tolist(), strict=True)),
           "optimizer_runs": {k: {"value_in_sample": r.value, "c": r.c.round(3).tolist(), "n_evals": r.n_evals,
                                  "runtime_s": round(r.runtime_s, 2), "converged": r.converged, "notes": r.notes,
                                  "history": [float(h[1]) for h in r.history]} for k, r in runs.items()},
           "oos_maxent": oos_single, "oos_heldout": oos_heldout, "paired_vs_equal": paired,
           "unspent_budget": {k: float(B - v.sum()) for k, v in allocs.items() if k != "no_intervention"},
           "note": "Loss = consolidated systemic loss vs. recapitalised baseline (injection not counted as loss reduction). "
                   "No global optimality claimed; worst case is over the sampled training ensemble only. " + HYP}
    outs = [write_json(res, d / "summary.json"), d / "strategies_oos_maxent.csv", d / "strategies_oos_heldout_networks.csv"]
    main = ["no_intervention", "equal", "asset_size", "leverage", "centrality", "debtrank", "spectral", "marginal_systemic_risk",
            "cvar_optimized_single_network", "robust_cvar_mixture", "robust_cvar_worstcase"]
    ac = pd.DataFrame({k: allocs[k] for k in main[1:]}, index=s.names).T
    outs += fig.grouped_bars(ac, FIGURES_DIR / "f17_capital_allocation", f"Allocation of a CAD {B:.0f}bn capital budget by strategy",
                             "CAD bn", fig.RECON_NOTE + " " + HYP, stacked=True)
    cmp_ = pd.DataFrame({"maxent network (new shocks)": oos_single.loc[main, f"CVaR_{a}"],
                         "held-out networks (new shocks)": oos_heldout.loc[main, f"CVaR_{a}"]})
    outs += fig.grouped_bars(cmp_ - cmp_.loc["no_intervention"], FIGURES_DIR / "f17b_strategy_oos",
                             "Out-of-sample change in ES 99% vs. no intervention", "Δ ES 99% (CAD bn)",
                             fig.RECON_NOTE + " Evaluation scenarios and held-out networks were not used for optimisation. " + HYP)
    ctx.manifest.record("e12_optimization", outs, oc, seed=ctx.seed + 41)
    return res


def e13_frontier(ctx: Ctx):
    ctx.manifest.start("e13_frontier")
    d = ctx.out("e13_frontier")
    s = ctx.system
    oc, eng, sh_opt, sh_eval, train, test = _opt_setup(ctx)
    a = oc["alpha"]
    rows = []
    for B in oc["frontier_budgets"]:
        if B == 0:
            al = {"optimized_robust": np.zeros(s.n), "equal": np.zeros(s.n), "asset_size": np.zeros(s.n)}
        else:
            mix = opt.Problem(s, sh_opt, train, B, eng, a)
            g = opt.greedy(mix, steps=max(4, min(oc["greedy_steps"], int(B / 5))))
            al = {"optimized_robust": g.c, "equal": np.full(s.n, B / s.n), "asset_size": opt.weights_to_allocation(s.total_assets, B)}
        for k, c in al.items():
            r = opt.evaluate_allocation(s, c, sh_eval.subset(slice(0, oc["S_eval"] // 2)), test, eng, a, ctx.crisis)
            rows.append({"budget": B, "strategy": k, **r, **{f"c_{b}": v for b, v in zip(s.names, c, strict=True)}})
    df = pd.DataFrame(rows)
    df.to_csv(d / "frontier.csv", index=False)
    piv = df.pivot(index="budget", columns="strategy", values=f"CVaR_{a}")
    marg = (-piv.diff().div(piv.index.to_series().diff(), axis=0)).rename(columns=lambda c: c + "_marginal")
    res = {"frontier": df, "marginal_reduction_per_cad": marg}
    base = piv.loc[0, "optimized_robust"]
    for tgt in (0.05, 0.10, 0.20):
        ok = piv[piv["optimized_robust"] <= (1 - tgt) * base]
        res[f"capital_for_{int(tgt * 100)}pct_ES_reduction"] = float(ok.index.min()) if len(ok) else None
    outs = [write_json(res, d / "summary.json"), d / "frontier.csv"]
    pv = piv.reset_index()
    outs += fig.line_chart(pv, "budget", ["optimized_robust", "equal", "asset_size"], FIGURES_DIR / "f18_efficient_frontier",
                           "Capital-risk frontier: ES 99% vs. capital budget (held-out networks)", "Capital budget (CAD bn)",
                           "ES 99% (CAD bn)", fig.RECON_NOTE + " " + HYP, labels=["robust CVaR-optimised", "equal", "asset-size"])
    cp = df.pivot(index="budget", columns="strategy", values="crisis_prob").reset_index()
    outs += fig.line_chart(cp, "budget", ["optimized_robust", "equal", "asset_size"], FIGURES_DIR / "f18b_frontier_crisis_prob",
                           "Crisis probability vs. capital budget", "Capital budget (CAD bn)", "Crisis probability",
                           fig.RECON_NOTE + " " + HYP, labels=["robust CVaR-optimised", "equal", "asset-size"])
    mg = marg.dropna().reset_index()
    # same series order (and therefore colours) as f18: robust, equal, asset-size
    outs += fig.line_chart(mg, "budget", ["optimized_robust_marginal", "equal_marginal", "asset_size_marginal"],
                           FIGURES_DIR / "f19_marginal_capital",
                           "Marginal ES reduction per CAD of capital", "Capital budget (CAD bn)", "−ΔES / ΔB",
                           fig.RECON_NOTE + " " + HYP, labels=["robust CVaR-optimised", "equal", "asset-size"])
    ctx.manifest.record("e13_frontier", outs, {"budgets": oc["frontier_budgets"]}, seed=ctx.seed + 41)
    return res


def e14_policy(ctx: Ctx):
    ctx.manifest.start("e14_policy")
    d = ctx.out("e14_policy")
    s = ctx.system
    oc, eng, sh_opt, sh_eval, train, test = _opt_setup(ctx)
    a = oc["alpha"]
    sh = sh_eval.subset(slice(0, oc["S_eval"] // 2))
    budget = float(0.01 * s.rwa.sum())  # +1pp of RWA across the system
    mix = opt.Problem(s, sh_opt, train, budget, eng, a)
    c_opt = opt.greedy(mix, steps=10).c
    ta = s.total_assets
    # exposure limit: bilateral claim <= frac x creditor equity; the excess is re-routed outside the network
    # (creditor holds it as secured repo, debtor owes it to wholesale funders). Applied to EACH evaluation
    # network - a structural policy must transform the network it is evaluated on.
    def limited(frac, L):
        Lcap = np.minimum(L, frac * s.equity[None, :])
        excess = L - Lcap
        H2 = s.H.copy()
        H2[:, s.class_index("repo_secured")] += excess.sum(0)
        return s.copy(L=Lcap, H=H2, ext_liab_wholesale=s.ext_liab_wholesale + excess.sum(1)), float(excess.sum())

    binding = {f"{int(fr * 100)}pct": {"rerouted_cad_bn_mean_over_test_networks": float(np.mean([limited(fr, L)[1] for L in test])),
                                       "max_exposure_to_equity_mean": float(np.mean([(L / s.equity[None, :]).max() for L in test]))}
               for fr in (0.25, 0.05)}
    # liquidity requirement: shift 2% of total assets from corporate bonds/equities into cash (same size, same equity)
    H3 = s.H.copy()
    shift = np.minimum(0.02 * ta, H3[:, s.class_index("corp_bonds")] + H3[:, s.class_index("equities")])
    fr_cb = H3[:, s.class_index("corp_bonds")] / (H3[:, s.class_index("corp_bonds")] + H3[:, s.class_index("equities")])
    H3[:, s.class_index("corp_bonds")] -= shift * fr_cb
    H3[:, s.class_index("equities")] -= shift * (1 - fr_cb)
    H3[:, s.class_index("cash")] += shift
    s_liq = s.copy(H=H3)
    policies = {
        "baseline": (s, eng, 0.0, "none"),
        "uniform_capital_+1pp_RWA": (s.with_capital_injection(0.01 * s.rwa), eng, budget, "equity"),
        "dsib_surcharge_size_weighted": (s.with_capital_injection(opt.weights_to_allocation(ta, budget)), eng, budget, "equity"),
        "cvar_optimized_capital": (s.with_capital_injection(c_opt), eng, budget, "equity"),
        "exposure_limit_25pct_equity": (0.25, eng, 0.0, "structure"),
        "exposure_limit_5pct_equity_hypothetical": (0.05, eng, 0.0, "structure"),
        "liquidity_requirement_2pct_TA": (s_liq, eng, 0.0, "composition"),
        "emergency_liquidity_assistance": (s.with_liquidity_assistance(np.full(s.n, budget / s.n)), eng, budget, "loan (liability)"),
        "countercyclical_buffer_release": (s, replace(eng, deleverage_trigger=eng.deleverage_trigger - 0.01,
                                                      deleverage_target=eng.deleverage_target - 0.01), 0.0, "rule"),
        "market_stabilisation_purchases": (s, replace(eng, impact_scale=eng.impact_scale * 0.5), 0.0, "market"),
    }
    rows = []
    for name, (sp, e, cost, kind) in policies.items():
        if kind == "structure":
            rs = [evaluate(limited(sp, L)[0], sh, e) for L in test]
            sp = s
        else:
            rs = [evaluate(sp, sh, e, L=L) for L in test]
        Ls = np.concatenate([r.systemic_loss for r in rs])
        rows.append({"policy": name, "instrument": kind, "resources_cad_bn": cost, f"ES_{a}": cvar(Ls, a),
                     "expected_loss": float(Ls.mean()),
                     "crisis_prob": float(np.mean([ctx.crisis.indicator(r, sp.total_assets).mean() for r in rs])),
                     "expected_defaults": float(np.mean([r.n_defaults.mean() for r in rs])),
                     "external_creditor_loss": float(np.mean([r.external_creditor_loss.mean() for r in rs])),
                     "fire_sale_loss": float(np.mean([r.fire_sale_loss.mean() for r in rs])),
                     "default_costs": float(np.mean([r.default_costs.mean() for r in rs]))})
    df = pd.DataFrame(rows).set_index("policy")
    df["ES_reduction"] = df.loc["baseline", f"ES_{a}"] - df[f"ES_{a}"]
    df["ES_reduction_per_cad"] = np.where(df.resources_cad_bn > 0, df.ES_reduction / df.resources_cad_bn.replace(0, np.nan), np.nan)
    df.to_csv(d / "policy.csv")
    res = {"table": df, "budget_equivalent_cad_bn": budget, "exposure_limit_binding": binding,
           "note": "Capital injections raise equity (cash); ELA is a loan (cash and liabilities both rise; equity unchanged). "
                   "Policy effects on lending, profitability and incentives are NOT modelled. " + HYP}
    outs = [write_json(res, d / "summary.json"), d / "policy.csv"]
    outs += fig.bar_chart(df["ES_reduction"].drop("baseline"), FIGURES_DIR / "f24_policy_comparison",
                          "Reduction in ES 99% by policy (identical shocks, held-out networks)", "CAD bn",
                          fig.RECON_NOTE + " " + HYP, horizontal=True)
    ctx.manifest.record("e14_policy", outs, {"budget": budget}, seed=ctx.seed + 42)
    return res


def e15_demo_allocation(ctx: Ctx):
    ctx.manifest.start("e15_demo_allocation")
    d = ctx.out("e15_demo_allocation")
    s = demo_six_bank()
    B = 10.0
    m = generic_shock_model(6, class_vol=0.10, rho=0.6, bank_vol=0.05)
    m = m.with_(mean_shift=np.where(np.isin(m.class_names, ["res_mortgages", "corp_loans"]), -0.08, -0.02))
    cls = [a.name for a in s.asset_classes]
    sh_o, sh_e = sample_shocks(m, 3000, ctx.seed + 51, cls), sample_shocks(m, 20000, ctx.seed + 52, cls)
    h = opt.heuristic_allocations(s, B)
    p = opt.Problem(s, sh_o, [s.L], B, ctx.engine_cfg, 0.99)
    allocs = {k: h[k] for k in ("no_intervention", "equal", "asset_size", "centrality")}
    allocs["cvar_optimized"] = opt.greedy(p, steps=20).c
    allocs["min_crisis_prob"] = opt.greedy(opt.Problem(s, sh_o, [s.L], B, ctx.engine_cfg, 0.99, objective="crisis_prob"), steps=10).c
    df = opt.compare_strategies(allocs, s, sh_e, [s.L], ctx.engine_cfg, 0.99)
    df.to_csv(d / "demo_strategies.csv")
    outs = [write_json({"table": df, "label": "SYNTHETIC Appendix C network, hypothetical CAD 10bn budget"}, d / "summary.json"),
            d / "demo_strategies.csv"]
    ctx.manifest.record("e15_demo_allocation", outs, {"budget": B}, seed=ctx.seed + 51)
    return df


# ============================================================================ E16/E17
def e16_benchmark(ctx: Ctx):
    ctx.manifest.start("e16_benchmark")
    d = ctx.out("e16_benchmark")
    rows = [benchmark(ctx.system, ctx.model("student_t"), ctx.cfg["benchmark"]["sizes"], ctx.engine_cfg, n_jobs=j).assign(system="Big Six")
            for j in (1, 4)]
    syn = system_from_marginals(*_syn50(ctx))
    m50 = generic_shock_model(50, class_vol=0.03, rho=0.5)
    rows.append(benchmark(syn, m50, [x for x in ctx.cfg["benchmark"]["sizes"] if x <= 10000], ctx.engine_cfg, n_jobs=4).assign(system="synthetic n=50"))
    df = pd.concat(rows)
    df.to_csv(d / "benchmark.csv", index=False)
    # scaling in the number of institutions (synthetic core-periphery systems, S = 1000, single process)
    import time as _time

    from systemic_risk.balance_sheets.synthetic import random_system

    scal = []
    for n_inst in (20, 50, 100, 250):
        sysn = random_system(n_inst, seed=ctx.seed + n_inst, topology="core_periphery")
        shn = sample_shocks(generic_shock_model(n_inst, class_vol=0.03, rho=0.5), 1000, ctx.seed + 7, [a.name for a in sysn.asset_classes])
        t0 = _time.perf_counter()
        rn = evaluate(sysn, shn, ctx.engine_cfg, n_jobs=1)
        scal.append({"n_institutions": n_inst, "S": 1000, "runtime_s": _time.perf_counter() - t0,
                     "mean_defaults": float(rn.n_defaults.mean()), "share_converged": float(rn.converged.mean()),
                     "max_rounds": int(rn.rounds.max()), "accounting_gap_max": float(np.abs(rn.accounting_gap()).max())})
    scal = pd.DataFrame(scal)
    scal.to_csv(d / "scaling_n.csv", index=False)
    # reference check: optimised default-set solver vs Picard on a batch
    from systemic_risk.clearing.eisenberg_noe import clear_picard

    s = ctx.system
    X = s.external_assets * np.exp(np.random.default_rng(0).normal(-0.03, 0.03, (2000, s.n)))
    Pi = relative_liabilities(s.L, s.p_bar)
    import time

    t0 = time.perf_counter()
    a = clear(X, Pi, s.p_bar, 0.9, 0.95).p
    t1 = time.perf_counter()
    b = clear_picard(X, Pi, s.p_bar, 0.9, 0.95).p
    t2 = time.perf_counter()
    res = {"benchmark": df, "scaling_n": scal, "solver_check": {"max_abs_diff": float(np.abs(a - b).max()), "default_set_s": t1 - t0, "picard_s": t2 - t1}}
    outs = [write_json(res, d / "summary.json"), d / "benchmark.csv", d / "scaling_n.csv"]
    ctx.manifest.record("e16_benchmark", outs)
    return res


def _syn50(ctx):
    rng = np.random.default_rng(ctx.seed + 400)
    marg = random_balance_sheets(50, rng)
    L, _ = matched_network("core_periphery", marg["ib_liabilities"], marg["ib_assets"], rng)
    return marg, L


def e17_econometrics(ctx: Ctx):
    ctx.manifest.start("e17_econometrics")
    d = ctx.out("e17_econometrics")
    p = econ.load_panel()
    st = econ.stationarity_table(p[econ.MACRO_REGRESSORS + ["credit_spread", "policy_rate", "inflation_yoy", "term_spread", "unemployment"]])
    st.to_csv(d / "stationarity.csv")
    sat = ctx.econ["satellite"]
    sat["table"].to_csv(d / "satellite_panel.csv")
    regs = ctx.econ["class_regs"]
    var_res, var_info = econ.fit_var()
    irf = var_res.irf(8)
    names = var_res.names
    pi = names.index("policy_rate")
    irf_df = pd.DataFrame({v: irf.orth_irfs[:, names.index(v), pi] for v in ("gdp_growth", "unemp_change", "credit_spread", "hpi_growth")})
    irf_df.index.name = "quarter"
    irf_df.to_csv(d / "var_irf_policy_shock.csv")
    res = {"stationarity": st, "satellite": {k: v for k, v in sat.items() if k not in ("params",)},
           "asset_class_regressions": {k: {kk: vv for kk, vv in v.items()} for k, v in regs.items()},
           "var": var_info, "irf_policy_shock_orthogonalised": irf_df,
           "identification": "Recursive ordering " + " > ".join(names) + " (assumption)."}
    outs = [write_json(res, d / "summary.json"), d / "stationarity.csv", d / "satellite_panel.csv", d / "var_irf_policy_shock.csv"]
    outs += fig.line_chart(irf_df.reset_index(), "quarter", list(irf_df.columns), FIGURES_DIR / "f25_var_irf_policy",
                           "VAR: orthogonalised responses to a policy-rate shock", "Quarters after shock", "Response (pp)",
                           "Data: StatCan, BoC Valet, BIS/FRED (OBSERVED). Recursive identification is an assumption; responses are not proven causal effects.")
    ctx.manifest.record("e17_econometrics", outs)
    return res


EXPERIMENTS = {
    "e01_data": e01_data, "e02_network_spectral": e02_network_spectral, "e03_demo": e03_demo,
    "e17_econometrics": e17_econometrics, "e04_monte_carlo": e04_monte_carlo, "e05_reconstruction": e05_reconstruction,
    "e06_importance": e06_importance, "e07_scenarios": e07_scenarios, "e08_historical": e08_historical,
    "e09_topology": e09_topology, "e10_ablation": e10_ablation, "e11_sensitivity": e11_sensitivity,
    "e12_optimization": e12_optimization, "e13_frontier": e13_frontier, "e14_policy": e14_policy,
    "e15_demo_allocation": e15_demo_allocation, "e16_benchmark": e16_benchmark,
}


def _e18(ctx):
    from systemic_risk.reporting.audit_experiments import e18_audit

    return e18_audit(ctx)


EXPERIMENTS["e18_audit"] = _e18


def _e19(ctx):
    from systemic_risk.reporting.audit_experiments import e19_audit_supplement

    return e19_audit_supplement(ctx)


EXPERIMENTS["e19_audit_supplement"] = _e19


def run(mode: str = "standard", only: list[str] | None = None) -> dict:
    ctx = Ctx(mode, load_config(mode))
    out = {}
    for name, f in EXPERIMENTS.items():
        if only and name not in only:
            continue
        log.info("=== %s (%s) ===", name, mode)
        out[name] = f(ctx)
    return out

