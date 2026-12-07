"""E18: methodological audit experiments (see validation/audit.py and METHODOLOGY.md §14)."""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import pandas as pd

from systemic_risk.balance_sheets.canadian import canadian_system
from systemic_risk.config import FIGURES_DIR, RESULTS_DIR
from systemic_risk.econometrics import models as econ
from systemic_risk.econometrics.scenarios import SCENARIOS, Scenario, apply_scenario, build_mapping
from systemic_risk.optimization import capital as opt
from systemic_risk.reporting.manifest import write_json
from systemic_risk.risk_metrics.measures import cvar
from systemic_risk.simulation.montecarlo import evaluate, sample_shocks, simulate
from systemic_risk.stochastic.calibration import build_shock_model, calibrate, match_asset_vol
from systemic_risk.validation import analysis as val
from systemic_risk.validation import audit as au
from systemic_risk.visualization import figures as fig

HYP = "Stress scenario inputs are HYPOTHETICAL unless labelled 'estimated'."
RECON = "Balance sheets: OSFI M4 (observed). Bilateral exposures: RECONSTRUCTED. Model outputs conditional on documented assumptions."


def _paired_ci(la, lb, a, n_boot=400, seed=1):
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        ii = rng.integers(0, len(la), len(la))
        diffs.append(cvar(la[ii], a) - cvar(lb[ii], a))
    return float(cvar(la, a) - cvar(lb, a)), np.quantile(diffs, [0.025, 0.975]).tolist()


# ============================================================================ A/B: allocation audit
def audit_allocation(ctx, d, ac):
    from systemic_risk.reporting.experiments import _opt_setup

    s = ctx.system
    oc, eng, sh_opt, sh_eval, train, test = _opt_setup(ctx)
    B = oc["budget"]
    names = s.names
    sh_g = sh_opt.subset(slice(0, ac["S_grid"]))
    out = {"budget": B, "scenario": oc["scenario"], "dist": oc["dist"], "S_grid": sh_g.S, "grid_units": ac["grid_units"],
           "coarse_units": ac["coarse_units"]}

    # --- exhaustive grid (global search on the discrete simplex) on the maxent network
    t0 = time.perf_counter()
    allocs = au.simplex_grid(s.n, B, ac["grid_units"])
    allocs = np.vstack([np.zeros(s.n), allocs])  # row 0: no intervention
    losses, defaults = au.evaluate_grid(s, sh_g, eng, allocs)
    gm = au.grid_metrics(losses)
    gm["mean_defaults"] = defaults.sum(2).mean(1)
    for k, b in enumerate(names):
        gm[f"c_{b}"] = allocs[:, k]
    gm.to_csv(d / "grid_metrics.csv", index=False)
    out["grid_runtime_s"] = time.perf_counter() - t0
    out["n_grid_points"] = int(len(allocs))

    def alloc_of(i):
        return dict(zip(names, allocs[i].round(2).tolist(), strict=True))

    # argmin by confidence level
    by_alpha = {}
    for a in (0.95, 0.975, 0.99, 0.995):
        col = f"ES_{a}"
        i = int(gm[col].iloc[1:].idxmin())
        eq = int(np.argmin(np.abs(allocs - B / s.n).sum(1)))  # closest grid point to equal
        by_alpha[str(a)] = {"argmin_allocation": alloc_of(i), "ES_at_argmin": float(gm[col][i]),
                            "ES_no_intervention": float(gm[col][0]), "ES_near_equal_grid_point": float(gm[col][eq]),
                            "near_equal_point": alloc_of(eq), "mean_at_argmin": float(gm["mean"][i]),
                            "top5": [alloc_of(j) | {"ES": float(gm[col][j])} for j in gm[col].iloc[1:].nsmallest(5).index]}
        # sampling precision of the ranking: paired bootstrap of ES(runner-up) - ES(argmin) on the same scenarios
        j2 = int(gm[col].iloc[1:].nsmallest(2).index[1])
        dlt, ci = _paired_ci(losses[j2].astype(float), losses[i].astype(float), a, n_boot=500, seed=ctx.seed)
        by_alpha[str(a)]["runner_up_gap_paired_ci95"] = ci
    out["argmin_by_alpha"] = by_alpha

    # same-sample local optimisers for comparison (alpha = 0.99)
    prob = opt.Problem(s, sh_g, [s.L], B, eng, 0.99)
    meth = {}
    for name, fn in (("greedy_20", lambda: opt.greedy(prob, steps=20)),
                     ("greedy_10", lambda: opt.greedy(prob, steps=10)),
                     ("slp_from_equal", lambda: opt.slp(prob, iters=10)),
                     ("cobyla_from_equal", lambda: opt.cobyla(prob, maxiter=120)),
                     ("differential_evolution", lambda: opt.differential_evolution(prob, maxiter=ac["de_iters"], popsize=6, seed=ctx.seed))):
        r = fn()
        meth[name] = {"value": float(r.value), "allocation": dict(zip(names, np.round(r.c, 2).tolist(), strict=True)),
                      "n_evals": r.n_evals, "runtime_s": round(r.runtime_s, 1), "notes": r.notes}
    meth["grid_global_on_grid"] = {"value": by_alpha["0.99"]["ES_at_argmin"], "allocation": by_alpha["0.99"]["argmin_allocation"]}
    out["methods_same_sample"] = meth

    # --- robustness of the argmin: independent shock seeds and individual networks (coarse grid)
    coarse = np.vstack([au.simplex_grid(s.n, B, ac["coarse_units"])])
    m_scn, _eng2, _ = ctx.scenario_model(oc["scenario"], oc["dist"])
    seeds = {}
    for k in range(ac["n_seed_checks"]):
        sd = ctx.seed + 9000 + k
        shk = sample_shocks(m_scn, ac["S_grid"], sd, ctx.classes)
        lk, _ = au.evaluate_grid(s, shk, eng, coarse)
        es = np.array([cvar(x.astype(float), 0.99) for x in lk])
        i = int(np.argmin(es))
        seeds[str(sd)] = {"argmin": dict(zip(names, coarse[i].round(1).tolist(), strict=True)), "ES": float(es[i]),
                          "runner_up_gap": float(np.sort(es)[1] - es[i])}
    out["argmin_by_seed_coarse"] = seeds
    nets = {}
    for k, L in enumerate(test[: ac["n_network_checks"]]):
        lk, _ = au.evaluate_grid(s, sh_g, eng, coarse, L=L)
        es = np.array([cvar(x.astype(float), 0.99) for x in lk])
        i = int(np.argmin(es))
        nets[f"heldout_{k}"] = {"argmin": dict(zip(names, coarse[i].round(1).tolist(), strict=True)), "ES": float(es[i]),
                                "density": float((L > 0).mean())}
    out["argmin_by_network_coarse"] = nets
    # --- mechanism check: is the corner solution an artefact of haircutting injected cash in default?
    # (coarse grid, same scenarios, engine with cash realised at 100% in default)
    eng_cx = replace(eng, cash_exempt_in_default=True)
    lk, dk = au.evaluate_grid(s, sh_g, eng_cx, np.vstack([np.zeros(s.n), coarse]))
    cx = {}
    for a in (0.95, 0.99):
        es = np.array([cvar(x.astype(float), a) for x in lk])
        i = int(np.argmin(es[1:])) + 1
        cx[str(a)] = {"argmin": dict(zip(names, coarse[i - 1].round(1).tolist(), strict=True)), "ES": float(es[i]),
                      "ES_no_intervention": float(es[0]), "mean_at_argmin": float(lk[i].mean())}
    eq_i = int(np.argmin(np.abs(coarse - B / s.n).sum(1))) + 1
    cx["near_equal"] = {"allocation": dict(zip(names, coarse[eq_i - 1].round(1).tolist(), strict=True)),
                        "ES_0.99": float(cvar(lk[eq_i].astype(float), 0.99)), "mean": float(lk[eq_i].mean())}
    out["cash_exempt_in_default_coarse"] = cx

    # --- Pareto frontier (mean vs ES99) and blended objectives, on the grid
    pf = au.pareto_front(gm["mean"].to_numpy(), gm["ES_0.99"].to_numpy())
    front = gm.iloc[pf].sort_values("mean")
    front.to_csv(d / "pareto_front.csv", index=False)
    blended = {}
    for w in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
        obj = w * gm["mean"] + (1 - w) * gm["ES_0.99"]
        i = int(obj.iloc[1:].idxmin())
        blended[str(w)] = {"weight_on_mean": w, "allocation": alloc_of(i), "mean": float(gm["mean"][i]), "ES_0.99": float(gm["ES_0.99"][i])}
    out["blended_objective"] = blended
    caps = {}
    for cap in (1.0, 0.6, 0.4, 0.3, 0.2):
        i = au.capped_optimum(gm["ES_0.99"].to_numpy(), allocs, B, cap)
        caps[str(cap)] = {"max_share": cap, "allocation": alloc_of(i), "ES_0.99": float(gm["ES_0.99"][i]), "mean": float(gm["mean"][i])}
    out["capped_optima"] = caps

    # --- out-of-sample evaluation of candidate allocations (new shocks; held-out networks)
    cand = {"no_intervention": np.zeros(s.n), "equal": np.full(s.n, B / s.n),
            "grid_argmin_ES99": allocs[int(gm["ES_0.99"].iloc[1:].idxmin())],
            "grid_argmin_mean": allocs[int(gm["mean"].iloc[1:].idxmin())],
            "blend_w0.5": allocs[int((0.5 * gm["mean"] + 0.5 * gm["ES_0.99"]).iloc[1:].idxmin())],
            "cap_40pct": allocs[au.capped_optimum(gm["ES_0.99"].to_numpy(), allocs, B, 0.4)],
            "cap_20pct": allocs[au.capped_optimum(gm["ES_0.99"].to_numpy(), allocs, B, 0.2)]}
    oos_rows, base_eq = [], {}
    for nm_, L in [("maxent", s.L)] + [(f"heldout_{k}", L) for k, L in enumerate(test[: ac["n_oos_networks"]])]:
        res = {k: evaluate(s.with_capital_injection(c), sh_eval, eng, L=L).systemic_loss for k, c in cand.items()}
        base_eq[nm_] = res["equal"]
        for k, lk in res.items():
            row = {"network": nm_, "allocation": k, "mean": float(lk.mean())}
            for a in (0.95, 0.975, 0.99, 0.995):
                row[f"ES_{a}"] = cvar(lk, a)
            dlt, ci = _paired_ci(lk, res["equal"], 0.99)
            row.update({"dES99_vs_equal": dlt, "ci_lo": ci[0], "ci_hi": ci[1]})
            oos_rows.append(row)
    oos = pd.DataFrame(oos_rows)
    oos.to_csv(d / "candidates_out_of_sample.csv", index=False)
    out["candidates"] = {k: dict(zip(names, v.round(2).tolist(), strict=True)) for k, v in cand.items()}

    # --- mechanism: why the tail optimum concentrates
    mech_df, mech = au.tail_mechanism(s, sh_eval, eng, cand["grid_argmin_ES99"], 0.99)
    mech_eq_df, mech_eq = au.tail_mechanism(s, sh_eval, eng, cand["equal"], 0.99)
    mech_df.to_csv(d / "mechanism_argmin.csv")
    out["mechanism_argmin"] = mech
    out["mechanism_equal"] = mech_eq
    out["mechanism_table_argmin"] = mech_df
    out["mechanism_table_equal"] = mech_eq_df

    # figures
    figs = []
    fdf = gm[["mean", "ES_0.99"]].copy()
    figs += fig.scatter_xy(fdf["mean"].iloc[1:].to_numpy(), fdf["ES_0.99"].iloc[1:].to_numpy(), FIGURES_DIR / "f26_pareto_mean_vs_tail",
                           "Expected loss vs. ES 99% for every grid allocation (Pareto front highlighted)",
                           "Expected systemic loss (CAD bn)", "ES 99% (CAD bn)", RECON + " " + HYP,
                           highlight=front[["mean", "ES_0.99"]])
    cap_df = pd.DataFrame({k: v["allocation"] for k, v in caps.items()}).T
    cap_df.index = [f"max {float(k):.0%}" for k in cap_df.index]
    figs += fig.grouped_bars(cap_df, FIGURES_DIR / "f27_capped_allocations", "ES-optimal allocation under per-bank caps (grid search)",
                             "CAD bn", RECON + " " + HYP, stacked=True)
    return out, figs, oos


# ============================================================================ C: CoVaR audit
def audit_covar(ctx, d, ac):
    from systemic_risk.reporting.experiments import _bank_loss

    s = ctx.system
    out = {}
    base = ctx.model("gaussian")
    k = len(base.class_names)
    variants = {"gaussian_baseline": base}
    variants["idiosyncratic_vol_x3"] = base.with_(bank_sigma=base.bank_sigma * 3.0)
    # Bank-specific shocks are independent of the asset-class factors by construction (zero off-diagonal
    # block), so weakening THAT block is a no-op. Instead weaken the common factor itself: shrink the
    # asset-class correlation block halfway to the identity (a convex combination, so it stays PSD).
    C = base.corr.copy()
    C[:k, :k] = 0.5 * C[:k, :k] + 0.5 * np.eye(k)
    variants["common_factor_corr_halved"] = base.with_(corr=C)
    variants["idio_x3_and_common_corr_halved"] = base.with_(corr=C, bank_sigma=base.bank_sigma * 3.0)
    out["notes"] = {"bank_factor_block_max_abs_corr": float(np.abs(base.corr[k:, :k]).max()),
                    "bank_sigma": dict(zip(s.names, base.bank_sigma.tolist(), strict=True))}
    for name, m in variants.items():
        try:
            r, _ = simulate(s, m, ac["S_covar"], seed=ctx.seed + 3)
        except Exception as e:  # noqa: BLE001  (e.g. non-PD correlation after editing)
            out[name] = {"error": repr(e)}
            continue
        bl = _bank_loss(r)
        res = au.covar_audit(bl, r.systemic_loss, s.names, 0.95)
        res["pd"] = dict(zip(s.names, r.default.mean(0).tolist(), strict=True))
        out[name] = res
    return out


# ============================================================================ D: liquidity / ELA audit
def audit_liquidity(ctx, d, ac):
    s = ctx.system
    eng0 = ctx.engine_cfg
    budget = float(0.01 * s.rwa.sum())
    rows = []
    cases = {
        "severe_recession (solvency stress)": ctx.scenario_model("severe_recession", "student_t"),
        "liquidity_crisis (hypothetical)": ctx.scenario_model("liquidity_crisis", "student_t"),
    }
    # pure funding stress: runs on every bank from round 0, no change in asset means
    base_m = ctx.model("student_t")
    cases["pure_funding_run (hypothetical)"] = (base_m, replace(eng0, run_trigger=0.07, run_rate=0.5), {})
    for cname, (m, eng, _dec) in cases.items():
        sh = sample_shocks(m, ac["S_liquidity"], ctx.seed + 21, ctx.classes)
        variants = {"baseline": (s, eng),
                    "ELA (cash + liability)": (s.with_liquidity_assistance(np.full(s.n, budget / s.n)), eng),
                    "capital (cash + equity)": (s.with_capital_injection(np.full(s.n, budget / s.n)), eng),
                    "ELA, deleveraging off": (s.with_liquidity_assistance(np.full(s.n, budget / s.n)),
                                              replace(eng, deleverage_trigger=0.0, deleverage_target=0.001)),
                    "baseline, deleveraging off": (s, replace(eng, deleverage_trigger=0.0, deleverage_target=0.001))}
        for vname, (sv, ev) in variants.items():
            r = evaluate(sv, sh, ev)
            # first-order (no re-clearing, no cascade) effect of treating a liquidity failure in a solvent bank
            # as a default: add its remaining equity plus default costs of at most (1-alpha) * total assets
            lf = r.liquidity_failure & ~r.default
            extra = np.where(lf, r.equity_plus + (1 - ev.alpha) * r.total_assets_final, 0.0).sum(1)
            rows.append({"case": cname, "variant": vname, "ES_0.99": cvar(r.systemic_loss, 0.99),
                         "expected_loss": float(r.systemic_loss.mean()), "fire_sale_loss": float(r.fire_sale_loss.mean()),
                         "total_sales": float(r.total_sales.mean()), "expected_defaults": float(r.n_defaults.mean()),
                         "share_scen_liquidity_failure": float(r.liquidity_failure.any(1).mean()),
                         "share_scen_liq_fail_but_solvent": float(lf.any(1).mean()),
                         "mean_liq_failed_solvent_banks": float(lf.sum(1).mean()),
                         "ES_0.99_liq_fail_as_default_first_order": cvar(r.systemic_loss + extra, 0.99),
                         "expected_loss_liq_fail_as_default_first_order": float((r.systemic_loss + extra).mean())})
    df = pd.DataFrame(rows)
    df.to_csv(d / "liquidity_audit.csv", index=False)
    return {"table": df, "budget": budget,
            "engine_facts": {
                "liquidity_failure_consequence": "flag only: a solvent bank that cannot meet run-off keeps the unpaid wholesale "
                                                 "liability; it is NOT declared in default (no liquidity-driven insolvency)",
                "cash_first": "cash above the buffer is used before any asset sale",
                "deleveraging_absorbs_ELA": "ELA raises total assets; the leverage-target rule then requires repaying the same "
                                            "amount, so ELA cash is used to repay debt rather than to avoid sales",
                "liq_fail_as_default_first_order": "columns *_first_order add, for each solvent bank flagged with a liquidity "
                                                    "failure, its remaining equity plus (1-alpha) x its total assets; no re-clearing "
                                                    "or cascade - an indicative magnitude, not a model result",
                "runs": "wholesale run-off only below the run trigger (3% equity/TA), i.e. runs follow solvency deterioration"}}


# ============================================================================ E: historical diagnosis
def audit_historical(ctx, d, ac):
    from systemic_risk.reporting.experiments import _bank_loss

    panel = econ.load_panel()
    sat_pre = econ.satellite_panel(split="2019-12-31")
    sat_full = econ.satellite_panel(split="2026-12-31")
    regs_pre = econ.asset_class_regressions(split="2019-12-31")
    regs_full = econ.asset_class_regressions(split="2026-12-31")
    rows, contrib = [], {}
    S = ac["S_hist"]
    for name, (start, end, kind) in val.HISTORICAL_WINDOWS.items():
        sys_h = canadian_system(start, ctx.cfg["canada"]["theta"], panels=ctx.panels)
        sat, regs = (sat_pre, regs_pre) if kind == "pseudo_out_of_sample" else (sat_full, regs_full)
        est = calibrate(end=start, save=False) if pd.Timestamp(start) > pd.Timestamp("2012-01-01") else ctx.est
        m, info = match_asset_vol(build_shock_model(est, dist="student_t", nu=4), sys_h, est)
        horizon = (pd.Timestamp(end) - pd.Timestamp(start)).days / 365.25
        m = m.with_(horizon=horizon)
        mp = build_mapping(sys_h, m, sat, regs)
        macro = val.realised_macro(panel, start, end, econ.MACRO_REGRESSORS)
        real = val.realised_outcomes(start, end)
        pred = mp.predicted_bank_return(macro)
        realised_r = real["mean_deleveraged_return_pct"] / 100
        contrib[name] = {k: mp.bank_coef.get(k, 0.0) * v / 100 * 100 for k, v in macro.items()}  # pct points
        mm, _, dec = apply_scenario(m, Scenario(name, "", macro, kind=kind), mp)
        tiny = m.sigma * 1e-9
        det = mm.with_(sigma=tiny)
        # oracle: rescale all mean shifts so that the implied bank asset return equals the realised one
        implied = mp.implied_bank_return(dec["total"])
        scale = realised_r / implied if abs(implied) > 1e-9 else np.nan
        orc = mm.with_(mean_shift=mm.mean_shift * scale) if np.isfinite(scale) else mm
        eng = ctx.engine_cfg
        nofs = replace(eng, fire_sales=False)

        def eq_loss(model, cfg, n, sys_h=sys_h):
            r, _ = simulate(sys_h, model, n, seed=ctx.seed + 13, cfg=cfg)
            return float(100 * (_bank_loss(r) / r.equity0).mean()), float((r.n_defaults > 0).mean())

        row = {"window": name, "kind": kind, "horizon_years": horizon,
               "realised_deleveraged_return_pct": 100 * realised_r, "predicted_bank_return_pct": 100 * pred,
               "implied_by_class_shifts_pct": 100 * implied,
               "book_equity_ratio_mean": float((sys_h.equity / sys_h.total_assets).mean()),
               "naive_equity_loss_from_realised_pct": float(-100 * realised_r / (sys_h.equity / sys_h.total_assets).mean()),
               "realised_equity_log_return_pct": real["mean_equity_log_return_pct"],
               "asset_vol_target": float(np.mean(info["model_vol_after"]))}
        row["model_stochastic_pct"], row["model_P_any_default"] = eq_loss(mm, eng, S)
        row["model_deterministic_pct"], _ = eq_loss(det, eng, 4)
        row["model_deterministic_no_fire_sales_pct"], _ = eq_loss(det, nofs, 4)
        row["oracle_stochastic_pct"], row["oracle_P_any_default"] = eq_loss(orc, eng, S)
        row["oracle_deterministic_pct"], _ = eq_loss(orc.with_(sigma=tiny), eng, 4)
        row["oracle_deterministic_no_fire_sales_pct"], _ = eq_loss(orc.with_(sigma=tiny), nofs, 4)
        rows.append(row)
    df = pd.DataFrame(rows).set_index("window")
    df.to_csv(d / "historical_diagnosis.csv")
    cdf = pd.DataFrame(contrib).T
    cdf.to_csv(d / "historical_prediction_contributions_pp.csv")
    figs = fig.grouped_bars(cdf, FIGURES_DIR / "f28_historical_contributions",
                            "Contribution of each macro variable to the predicted bank asset return",
                            "percentage points", "Satellite coefficients x realised macro changes. GFC: in-sample; others pseudo-OOS (2005-2019 fit).")
    return {"table": df, "contributions_pp": cdf}, figs


# ============================================================================ F: uncertainty decomposition
def audit_uncertainty(ctx, d, ac):
    from systemic_risk.stochastic.processes import shrink_correlation

    s = ctx.system
    m0, eng0, _ = ctx.scenario_model("severe_recession", "student_t")
    # stratified by reconstruction method: the ensemble is ordered by method (maxent first, then 7 dense random,
    # ...), so taking the first members would cover dense networks only and understate reconstruction uncertainty
    ens = ctx.ensemble
    by_method: dict[str, list[int]] = {}
    for i, mem in enumerate(ens):
        by_method.setdefault(mem.method, []).append(i)
    order, depth = [], 0
    while len(order) < min(ac["n_networks"], len(ens)):
        for idx in by_method.values():
            if depth < len(idx) and len(order) < ac["n_networks"]:
                order.append(idx[depth])
        depth += 1
    nets = [ens[i].L for i in order]
    net_kind = [ens[i].method for i in order]
    ranges = {k: v for k, v in val.SENS_PARAMS.items() if k != "theta"}
    P = au.sampled_parameters(ac["n_params"], ctx.seed + 77, ranges)
    k_cls = len(m0.class_names)
    rows = []
    for pi, p in P.iterrows():
        C = m0.corr.copy()
        C[:k_cls, :k_cls] = shrink_correlation(C[:k_cls, :k_cls], p["class_corr_shift"])
        mp_ = m0.with_(sigma=m0.sigma * p["vol_mult"], corr=C)
        cfg = replace(eng0, alpha=p["alpha"], beta=p["beta"], impact_scale=p["impact_scale"],
                      deleverage_trigger=p["deleverage_trigger"], deleverage_target=p["deleverage_trigger"] + 0.005,
                      run_rate=p["run_rate"])
        for mc in range(ac["n_mc"]):
            sh = sample_shocks(mp_, ac["S_unc"], ctx.seed + 500 + mc, ctx.classes)
            for ni, L in enumerate(nets):
                r = evaluate(s, sh, cfg, L=L)
                rows.append({"param_draw": pi, "mc_rep": mc, "network": ni, "network_method": net_kind[ni],
                             "ES_0.99": cvar(r.systemic_loss, 0.99), "expected_loss": float(r.systemic_loss.mean()),
                             "crisis_prob": float(ctx.crisis.indicator(r, s.total_assets).mean())})
    df = pd.DataFrame(rows)
    df.to_csv(d / "uncertainty_factorial.csv", index=False)
    P.to_csv(d / "uncertainty_parameter_draws.csv")
    dec = {v: au.variance_decomposition(df, v, ["network", "param_draw", "mc_rep"]) for v in ("ES_0.99", "expected_loss", "crisis_prob")}
    # within-parameter-draw spread across networks (reconstruction uncertainty conditional on parameters)
    spread = df.groupby(["param_draw", "mc_rep"])["ES_0.99"].agg(lambda x: x.max() - x.min())
    dec["ES_0.99"]["max_network_range_given_params"] = float(spread.max())
    dec["ES_0.99"]["median_network_range_given_params"] = float(spread.median())
    pr = df.groupby(["network", "mc_rep"])["ES_0.99"].agg(lambda x: x.max() - x.min())
    dec["ES_0.99"]["median_parameter_range_given_network"] = float(pr.median())
    dec["networks_used"] = net_kind
    return dec


# ============================================================================ entry point
def e18_audit(ctx):
    ctx.manifest.start("e18_audit")
    d = ctx.out("e18_audit")
    ac = ctx.cfg["audit"]
    res, outs = {}, []
    t = {}
    t0 = time.perf_counter()
    res["allocation"], figs, oos = audit_allocation(ctx, d, ac)
    outs += figs
    t["allocation"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    res["covar"] = audit_covar(ctx, d, ac)
    t["covar"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    res["liquidity"] = audit_liquidity(ctx, d, ac)
    t["liquidity"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    res["historical"], figs = audit_historical(ctx, d, ac)
    outs += figs
    t["historical"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    res["uncertainty"] = audit_uncertainty(ctx, d, ac)
    t["uncertainty"] = time.perf_counter() - t0
    res["runtime_s"] = t
    res["note"] = ("Audit of headline results. Grid search is a global search on a discrete grid (step = budget/units), "
                   "not a proof of global optimality on the continuum. " + HYP)
    outs = [write_json(res, d / "summary.json"), d / "grid_metrics.csv", d / "pareto_front.csv",
            d / "candidates_out_of_sample.csv", d / "liquidity_audit.csv", d / "historical_diagnosis.csv",
            d / "uncertainty_factorial.csv"] + outs
    ctx.manifest.record("e18_audit", outs, ac, seed=ctx.seed)
    return res


_ = SCENARIOS


# ============================================================================ E19: audit supplement
def _covar_qr_crosscheck(bank_loss, sys_loss, names, q=0.95):
    """Compare the exact-LP quantile regression with statsmodels' iterative solver (check-loss and slope)."""
    import warnings

    import statsmodels.api as sm

    rows = {}
    for i, b in enumerate(names):
        x = bank_loss[:, i]
        lp = au.quantile_regression_lp(sys_loss, x, q)
        X = sm.add_constant(x)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            fit = sm.QuantReg(sys_loss, X).fit(q=q, max_iter=1000)
        sm_warn = [str(m.message) for m in w if "iteration" in str(m.message).lower()]
        rows[b] = {"lp_optimal": lp["optimal"], "lp_slope": float(lp["params"][1]), "lp_check_loss": lp["objective"],
                   "statsmodels_slope": float(fit.params[1]), "statsmodels_check_loss": au.check_loss(sys_loss, X @ fit.params, q),
                   "statsmodels_iteration_warning": bool(sm_warn)}
        rows[b]["check_loss_gap_statsmodels_minus_lp"] = rows[b]["statsmodels_check_loss"] - rows[b]["lp_check_loss"]
    return rows


def audit_covar_exact(ctx, ac):
    """Re-run the CoVaR audit (same seeds and variants as e18) with the exact-LP quantile regression."""
    from systemic_risk.reporting.experiments import _bank_loss

    s = ctx.system
    base = ctx.model("gaussian")
    k = len(base.class_names)
    C = base.corr.copy()
    C[:k, :k] = 0.5 * C[:k, :k] + 0.5 * np.eye(k)
    variants = {"gaussian_baseline": base,
                "idiosyncratic_vol_x3": base.with_(bank_sigma=base.bank_sigma * 3.0),
                "common_factor_corr_halved": base.with_(corr=C),
                "idio_x3_and_common_corr_halved": base.with_(corr=C, bank_sigma=base.bank_sigma * 3.0)}
    out = {}
    for name, m in variants.items():
        r, _ = simulate(s, m, ac["S_covar"], seed=ctx.seed + 3)  # identical seed to e18 -> identical scenarios
        bl = _bank_loss(r)
        res = au.covar_audit(bl, r.systemic_loss, s.names, 0.95)
        res["pd"] = dict(zip(s.names, r.default.mean(0).tolist(), strict=True))
        res["qr_crosscheck"] = _covar_qr_crosscheck(bl, r.systemic_loss, s.names, 0.95)
        out[name] = res
    return out


def audit_blend_robustness(ctx, d, ac, sc):
    """Is the blended (mean + tail) allocation stable across confidence levels and independent shock samples?

    Sample 0 is the e18 optimisation sample (grid metrics read from e18, not recomputed). Samples 1..K are NEW
    independent shock draws (seeds never used elsewhere) on which the full fine grid is re-evaluated. For each
    sample, confidence level a and weight w we record the grid minimiser of w*E[L] + (1-w)*ES_a, and we evaluate
    the reference allocations chosen on sample 0 (blend w=0.5 at 99%, the ES99 corner, the mean optimum) against
    exact equal allocation on every new sample (paired bootstrap CIs).
    """
    from systemic_risk.reporting.experiments import _opt_setup

    s = ctx.system
    oc, eng, sh_opt, _sh_eval, _train, _test = _opt_setup(ctx)
    B = oc["budget"]
    names = s.names
    alphas = (0.95, 0.975, 0.99, 0.995)
    weights = sc["blend_weights"]
    grid = au.simplex_grid(s.n, B, sc["grid_units"])
    allocs = np.vstack([np.zeros(s.n), grid, np.full(s.n, B / s.n)])  # row 0: none, last row: exact equal
    i_eq = len(allocs) - 1

    gm0_path = RESULTS_DIR / "e18_audit" / "grid_metrics.csv"
    gm0 = pd.read_csv(gm0_path) if gm0_path.exists() else None
    if gm0 is not None and len(gm0) != len(grid) + 1:
        gm0 = None  # grid mismatch (e.g. different mode): recompute below

    def alloc_of(c):
        return dict(zip(names, np.round(c, 2).tolist(), strict=True))

    def blend_argmins(gm):
        res = {}
        for a in alphas:
            for w in weights:
                obj = w * gm["mean"].to_numpy() + (1 - w) * gm[f"ES_{a}"].to_numpy()
                j = int(np.argmin(obj[1 : len(grid) + 1])) + 1  # grid points only
                res[(a, w)] = j
        return res

    samples, metrics, losses_by_sample = {}, {}, {}
    if gm0 is None:
        sh0 = sh_opt.subset(slice(0, sc["S"]))
        l0, _ = au.evaluate_grid(s, sh0, eng, allocs)
        metrics[0] = au.grid_metrics(l0)
        losses_by_sample[0] = l0
    else:
        metrics[0] = pd.concat([gm0[["mean", "ES_0.95", "ES_0.975", "ES_0.99", "ES_0.995"]],
                                pd.DataFrame([dict.fromkeys(["mean", "ES_0.95", "ES_0.975", "ES_0.99", "ES_0.995"], np.nan)])],
                               ignore_index=True)
    samples[0] = {"source": "e18 optimisation sample (grid metrics reused)" if gm0 is not None else "recomputed",
                  "seed": int(ctx.seed), "S": int(sc["S"])}
    m_scn, _e, _ = ctx.scenario_model(oc["scenario"], oc["dist"])
    t0 = time.perf_counter()
    for k in range(1, sc["n_samples"] + 1):
        sd = ctx.seed + 9100 + k  # disjoint from e18 seeds (ctx.seed + 9000 + k)
        shk = sample_shocks(m_scn, sc["S"], sd, ctx.classes)
        lk, _ = au.evaluate_grid(s, shk, eng, allocs)
        metrics[k] = au.grid_metrics(lk)
        losses_by_sample[k] = lk
        samples[k] = {"source": "new independent shock sample", "seed": int(sd), "S": int(sc["S"])}
    runtime = time.perf_counter() - t0

    am = {k: blend_argmins(gm) for k, gm in metrics.items()}
    ref = am[0][(0.99, 0.5)]
    i_corner = int(np.argmin(metrics[0]["ES_0.99"].to_numpy()[1 : len(grid) + 1])) + 1
    i_mean = int(np.argmin(metrics[0]["mean"].to_numpy()[1 : len(grid) + 1])) + 1
    refs = {"blend_w0.5_ES99_sample0": ref, "corner_ES99_sample0": i_corner, "mean_opt_sample0": i_mean}

    # --- table 1: blend minimisers by sample, alpha and weight
    rows = []
    for k, d_ in am.items():
        for (a, w), j in d_.items():
            c = allocs[j]
            rows.append({"sample": k, "alpha": a, "w_mean": w, **{f"c_{b}": c[i] for i, b in enumerate(names)},
                         "n_banks_funded": int((c > 1e-9).sum()), "max_share": float(c.max() / B),
                         "L1_share_vs_ref": float(np.abs(c - allocs[ref]).sum() / (2 * B)),
                         "mean": float(metrics[k]["mean"][j]), "ES": float(metrics[k][f"ES_{a}"][j])})
    tab = pd.DataFrame(rows)
    tab.to_csv(d / "blend_argmins.csv", index=False)

    # --- table 2: reference allocations evaluated on every NEW sample: regret and dominance vs exact equal
    rows2 = []
    for k in range(1, sc["n_samples"] + 1):
        gm, lk = metrics[k], losses_by_sample[k]
        for a in alphas:
            for w in weights:
                obj = w * gm["mean"].to_numpy() + (1 - w) * gm[f"ES_{a}"].to_numpy()
                best = float(np.min(obj[1 : len(grid) + 1]))
                for rname, j in refs.items():
                    rows2.append({"sample": k, "alpha": a, "w_mean": w, "reference": rname,
                                  "regret": float(obj[j] - best), "regret_pct": float(100 * (obj[j] - best) / best),
                                  "rank": int((obj[1 : len(grid) + 1] < obj[j] - 1e-9).sum() + 1)})
    reg = pd.DataFrame(rows2)
    reg.to_csv(d / "blend_regret.csv", index=False)

    rows3 = []
    for k in range(1, sc["n_samples"] + 1):
        lk = losses_by_sample[k]
        leq = lk[i_eq].astype(float)
        for rname, j in refs.items():
            lj = lk[j].astype(float)
            row = {"sample": k, "reference": rname, "allocation": alloc_of(allocs[j]).__repr__(),
                   "mean": float(lj.mean()), "mean_equal": float(leq.mean())}
            # paired bootstrap of the mean difference
            rng = np.random.default_rng(int(ctx.seed) + k)
            idx = rng.integers(0, len(lj), (400, len(lj)))
            dm = (lj[idx] - leq[idx]).mean(1)
            row.update({"d_mean": float(lj.mean() - leq.mean()), "d_mean_lo": float(np.quantile(dm, 0.025)),
                        "d_mean_hi": float(np.quantile(dm, 0.975))})
            for a in alphas:
                dlt, ci = _paired_ci(lj, leq, a, n_boot=400, seed=int(ctx.seed) + k)
                row.update({f"d_ES_{a}": dlt, f"d_ES_{a}_lo": ci[0], f"d_ES_{a}_hi": ci[1]})
            row["dominates_equal_all_alpha"] = bool(row["d_mean"] < 0 and all(row[f"d_ES_{a}"] < 0 for a in alphas))
            row["dominates_equal_all_alpha_ci"] = bool(row["d_mean_hi"] < 0 and all(row[f"d_ES_{a}_hi"] < 0 for a in alphas))
            rows3.append(row)
    dom = pd.DataFrame(rows3)
    dom.to_csv(d / "blend_vs_equal_new_samples.csv", index=False)

    # --- summary
    t99 = tab[(tab.alpha == 0.99) & (tab.w_mean == 0.5)]
    summ = {
        "samples": samples, "alphas": list(alphas), "weights": list(weights), "grid_points": int(len(grid)),
        "runtime_new_samples_s": runtime,
        "reference_allocations": {r: alloc_of(allocs[j]) for r, j in refs.items()},
        "blend_w0.5_ES99_argmin_by_sample": {int(r["sample"]): alloc_of([r[f"c_{b}"] for b in names]) for _, r in t99.iterrows()},
        "blend_L1_share_vs_ref": {
            "w0.5_all_alpha_all_samples_max": float(tab[tab.w_mean == 0.5]["L1_share_vs_ref"].max()),
            "w0.5_all_alpha_all_samples_median": float(tab[tab.w_mean == 0.5]["L1_share_vs_ref"].median()),
            "corner_solutions_share_w0.5": float((tab[tab.w_mean == 0.5]["n_banks_funded"] == 1).mean()),
            "min_banks_funded_w0.5": int(tab[tab.w_mean == 0.5]["n_banks_funded"].min()),
            "max_share_w0.5_max": float(tab[tab.w_mean == 0.5]["max_share"].max()),
            "nbc_funded_share_w0.5": float((tab[tab.w_mean == 0.5]["c_NBC"] > 0).mean()) if "c_NBC" in tab else None,
        },
        "regret_pct_blend_ref": {
            f"w{w}": {"median": float(reg[(reg.reference == "blend_w0.5_ES99_sample0") & (reg.w_mean == w)]["regret_pct"].median()),
                      "max": float(reg[(reg.reference == "blend_w0.5_ES99_sample0") & (reg.w_mean == w)]["regret_pct"].max())}
            for w in weights},
        "regret_pct_corner_ref": {
            f"w{w}": {"median": float(reg[(reg.reference == "corner_ES99_sample0") & (reg.w_mean == w)]["regret_pct"].median()),
                      "max": float(reg[(reg.reference == "corner_ES99_sample0") & (reg.w_mean == w)]["regret_pct"].max())}
            for w in weights},
        "dominance_vs_equal": {r: {"point_all_samples": bool(dom[dom.reference == r]["dominates_equal_all_alpha"].all()),
                                   "ci_all_samples": bool(dom[dom.reference == r]["dominates_equal_all_alpha_ci"].all()),
                                   "n_samples_point": int(dom[dom.reference == r]["dominates_equal_all_alpha"].sum()),
                                   "n_samples_ci": int(dom[dom.reference == r]["dominates_equal_all_alpha_ci"].sum())}
                               for r in refs},
    }
    return summ


def e19_audit_supplement(ctx):
    ctx.manifest.start("e19_audit_supplement")
    d = ctx.out("e19_audit_supplement")
    ac, sc = ctx.cfg["audit"], ctx.cfg["audit_supplement"]
    res, t = {}, {}
    t0 = time.perf_counter()
    res["covar_exact"] = audit_covar_exact(ctx, ac)
    t["covar_exact"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    res["blend_robustness"] = audit_blend_robustness(ctx, d, ac, sc)
    t["blend_robustness"] = time.perf_counter() - t0
    res["runtime_s"] = t
    res["note"] = ("Supplement to e18: exact-LP quantile-regression CoVaR (replaces an uncertified iterative fit) and "
                   "robustness of the blended mean-tail allocation across confidence levels and NEW shock samples. " + HYP)
    outs = [write_json(res, d / "summary.json"), d / "blend_argmins.csv", d / "blend_regret.csv",
            d / "blend_vs_equal_new_samples.csv"]
    ctx.manifest.record("e19_audit_supplement", outs, sc, seed=ctx.seed)
    return res
