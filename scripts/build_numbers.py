"""Generate LaTeX macros and a headline-numbers JSON from results/ (single source of truth).

Every number quoted in the paper, consulting report and slides is read from
``reports/paper/numbers.tex`` / ``results/headline_numbers.json`` produced here,
never typed by hand. Run after the experiment pipeline:

    python scripts/build_numbers.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RES = ROOT / "results"


def j(rel):
    return json.loads((RES / rel).read_text())


def macro_name(key: str) -> str:
    # LaTeX macro names: letters only
    parts = re.split(r"[^A-Za-z0-9]+", key)
    digits = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven",
              "8": "eight", "9": "nine"}
    out = ""
    for p in parts:
        p = "".join(digits[c] if c.isdigit() else c for c in p)
        out += p[:1].upper() + p[1:]
    return "N" + out


def main() -> None:
    N: dict[str, str] = {}
    raw: dict[str, float | str | None] = {}

    def put(key, val, fmt="{:,.0f}"):
        raw[key] = val
        N[key] = "n/a" if val is None else (fmt.format(val) if not isinstance(val, str) else val)

    man = j("manifest.json")
    put("mode", man["mode"])
    d1 = j("e01_data/summary.json")
    put("date", d1["date"][:10])
    put("totalAssets", d1["aggregate_total_assets_gross"])
    put("equity", d1["aggregate_equity"])
    put("interbankWithin", d1["aggregate_interbank_within"], "{:,.1f}")
    put("bankMonthsChecked", d1["n_bank_months_checked"], "{:,d}")

    sp = j("e02_network_spectral/summary.json")
    put("rho", sp["spectral_radius"], "{:.3f}")
    lo, hi = sp["rho_ensemble_range"]
    put("rhoEnsLo", lo, "{:.3f}")
    put("rhoEnsHi", hi, "{:.3f}")

    mc = j("e04_monte_carlo/summary.json")
    for dist in ("gaussian", "student_t", "jump", "regime"):
        m = mc[dist]
        tag = dist.replace("_", "")
        put(f"{tag}ES99", m["CVaR_99"])
        put(f"{tag}ES99se", m["CVaR_99_se"], "{:,.1f}")
        put(f"{tag}VaR99", m["VaR_99"])
        put(f"{tag}ES95", m["CVaR_95"])
        put(f"{tag}EL", m["expected_loss"], "{:,.1f}")
        put(f"{tag}Crisis", 100 * m["crisis_prob"], "{:.2f}")
        put(f"{tag}PDmin", 100 * min(m["pd"].values()), "{:.2f}")
        put(f"{tag}PDmax", 100 * max(m["pd"].values()), "{:.2f}")
        put(f"{tag}Amp", m["tail_amplification_ratio_95"], "{:.2f}")
        put(f"{tag}N", m["n_scenarios"], "{:,d}")

    rec = j("e05_reconstruction/summary.json")
    a, b = rec["severe_recession"]["CVaR_99_range"]
    put("reconSevereLo", a)
    put("reconSevereHi", b)

    sc = {r["scenario"]: r for r in j("e07_scenarios/summary.json")["table"]}
    for name, r in sc.items():
        tag = name.replace("_", "")
        put(f"sc{tag}ES", r["ES_99"])
        put(f"sc{tag}Crisis", 100 * r["crisis_prob"], "{:.1f}")
        put(f"sc{tag}Def", r["expected_defaults"], "{:.2f}")

    ab = {r["variant"].split(" ")[0]: r for r in j("e10_ablation/summary.json")["table"]}
    for k, r in ab.items():
        tag = k.replace("_", "")
        put(f"ab{tag}EL", r["expected_loss"])
        put(f"ab{tag}ES", r["CVaR_0.99"])

    op = j("e12_optimization/summary.json")
    put("budget", op["budget"])
    oos = {r["strategy"]: r for r in op["oos_maxent"]}
    ho = {r["strategy"]: r for r in op["oos_heldout"]}
    for k in ("no_intervention", "equal", "asset_size", "debtrank", "cvar_optimized_single_network", "robust_cvar_mixture",
              "robust_cvar_worstcase", "alt_min_mean_systemic"):
        tag = k.replace("_", "")
        put(f"opt{tag}ES", oos[k]["CVaR_0.99"])
        put(f"opt{tag}EL", oos[k]["expected_systemic_loss"])
        put(f"opt{tag}HoES", ho[k]["CVaR_0.99"])
    pv = op["paired_vs_equal"]["robust_cvar_mixture"]
    put("optDiffVsEqual", pv["diff_CVaR_vs_equal"], "{:,.1f}")
    put("optGainVsEqual", -pv["diff_CVaR_vs_equal"], "{:,.1f}")
    put("optGainLo", -pv["ci95"][1], "{:,.1f}")
    put("optGainHi", -pv["ci95"][0], "{:,.1f}")
    put("optDiffLo", pv["ci95"][0], "{:,.1f}")
    put("optDiffHi", pv["ci95"][1], "{:,.1f}")
    alloc = op["allocations"]["robust_cvar_mixture"]
    top = max(alloc, key=alloc.get)
    put("optTopBank", top)
    put("optTopShare", 100 * alloc[top] / op["budget"], "{:.0f}")

    fr = j("e13_frontier/summary.json")
    for t in (5, 10, 20):
        v = fr.get(f"capital_for_{t}pct_ES_reduction")
        put(f"frontierFor{t}", v if v is not None else f"not reached within CAD {max(r['budget'] for r in fr['frontier']):,.0f} bn")

    pol = {r["policy"]: r for r in j("e14_policy/summary.json")["table"]}
    for k, r in pol.items():
        tag = k.replace("_", "").replace("+", "plus")
        put(f"pol{tag}Red", r["ES_reduction"], "{:,.1f}")
        put(f"pol{tag}EL", r["expected_loss"])

    hist = {r["window"]: r for r in j("e08_historical/summary.json")["table"]}
    for k, r in hist.items():
        tag = re.sub(r"[^A-Za-z]", "", k)
        put(f"hist{tag}Pred", r["predicted_bank_asset_return_pct"], "{:.2f}")
        put(f"hist{tag}Real", r["realised_deleveraged_return_pct"], "{:.2f}")
        put(f"hist{tag}PD", 100 * r["model_prob_any_default"], "{:.1f}")
        put(f"hist{tag}EqLoss", r["model_mean_equity_loss_pct"], "{:.1f}")
        put(f"hist{tag}EqReal", r["realised_mean_equity_log_return_pct"], "{:.1f}")

    ec = j("e17_econometrics/summary.json")
    sat = {r["index"]: r for r in ec["satellite"]["table"]}
    for k, r in sat.items():
        tag = k.replace("_", "")
        put(f"sat{tag}Coef", r["coef"], "{:.3f}")
        raw[f"sat{tag}P"] = r["p_value"]
        N[f"sat{tag}P"] = "$<$0.001" if r["p_value"] < 0.001 else f"{r['p_value']:.3f}"
    for k in ("oos_rmse", "oos_rmse_benchmark", "r2_within_like", "n_train", "n_test"):
        if k in ec["satellite"]:
            put(f"sat{k.replace('_', '')}", ec["satellite"][k], "{:.3f}" if ("rmse" in k or "r2" in k) else "{:,d}")

    bm = j("e16_benchmark/summary.json")["benchmark"]
    big = max(bm, key=lambda r: r["scenarios"])
    put("benchScen", big["scenarios"], "{:,d}")
    put("benchRate", big["scenarios_per_s"], "{:,.0f}")

    topology_numbers(put)

    if (RES / "e18_audit/summary.json").exists():
        audit_numbers(put)
    if (RES / "e19_audit_supplement/summary.json").exists():
        supplement_numbers(put)

    tex = ["% AUTO-GENERATED by scripts/build_numbers.py from results/ - do not edit by hand.",
           f"% results mode: {raw['mode']}"]
    for k, v in N.items():
        tex.append(f"\\newcommand{{\\{macro_name(k)}}}{{{v}}}")
    out = ROOT / "reports" / "paper" / "numbers.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(tex) + "\n")
    (RES / "headline_numbers.json").write_text(json.dumps({"formatted": N, "raw": raw}, indent=2, default=str))
    print(f"wrote {out} ({len(N)} macros) and results/headline_numbers.json")


def alloc_str(a: dict, budget: float | None = None) -> str:
    """'BNS 50' or 'BMO 12.5, CIBC 37.5' (non-zero entries only)."""
    parts = [f"{k} {v:g}" for k, v in a.items() if abs(v) > 1e-9]
    return ", ".join(parts) if parts else "none"


def top_bank(a: dict) -> str:
    return max(a, key=a.get)


def topology_numbers(put) -> None:
    """Macros for the synthetic topology / phase experiments (e09) and the scaling benchmark (e16)."""
    import pandas as pd

    t = j("e09_topology/summary.json")
    tm = pd.DataFrame(t["topology_mean"])
    put("topoNTop", tm["topology"].nunique(), "{:d}")
    put("topoShockMin", 100 * tm["shock"].min(), "{:g}")
    put("topoShockMax", 100 * tm["shock"].max(), "{:g}")
    g = tm.groupby(["interbank_share", "shock"])["default_share"].agg(["min", "max", "mean"])
    g["spread"] = g["max"] - g["min"]
    for share, sub in g.groupby(level=0):
        tag = f"{round(100 * share)}"
        put(f"topoSpreadMax{tag}", 100 * sub["spread"].max(), "{:.1f}")
        put(f"topoDefSmall{tag}", 100 * sub["mean"].iloc[0], "{:.0f}")
        put(f"topoDefLarge{tag}", 100 * sub["mean"].iloc[-1], "{:.0f}")
    cp = tm.groupby(["interbank_share", "shock"])["crisis_prob"].agg(["min", "max"])
    put("topoCrisisSpreadMax", 100 * (cp["max"] - cp["min"]).max(), "{:.1f}")
    put("topoCrisisSmall", 100 * tm[tm["shock"] == tm["shock"].min()]["crisis_prob"].min(), "{:.0f}")
    tr = t["density_trend_by_shock"]
    rho = [v["spearman_density_vs_default_share"] for v in tr.values()]
    pv = [v["permutation_p"] for v in tr.values()]
    put("topoDensRhoLo", min(rho), "{:.2f}")
    put("topoDensRhoHi", max(rho), "{:.2f}")
    put("topoDensPMin", min(pv), "{:.2f}")
    put("topoDensNRuns", min(v["n_runs"] for v in tr.values()), "{:d}")
    put("topoRhoBelowOneRuns", t["rho_vs_crisis"]["n_runs_rho_below_1"], "{:d}")
    dp = pd.read_csv(RES / "e09_topology/density_phase.csv")
    put("topoSpecRadMin", dp["rho"].min(), "{:.2f}")
    lv = pd.read_csv(RES / "e09_topology/leverage_illiquidity.csv").groupby(["equity_ratio", "impact_scale"])["default_share"].mean()
    for (er, im), v in lv.items():
        put(f"topoLev{round(1000 * er)}Imp{str(im).replace('.', 'p')}", 100 * v, "{:.0f}")
    sc = pd.read_csv(RES / "e16_benchmark/scaling_n.csv")
    for _, r in sc.iterrows():
        n = int(r["n_institutions"])
        put(f"scaleRuntime{n}", r["runtime_s"], "{:.2f}")
        put(f"scaleDefaults{n}", r["mean_defaults"], "{:.1f}")
        put(f"scaleRounds{n}", int(r["max_rounds"]), "{:d}")
    put("scaleS", int(sc["S"].iloc[0]), "{:,d}")
    put("scaleGapMax", float(sc["accounting_gap_max"].max()), "{:.0e}")
    put("scaleConverged", 100 * float(sc["share_converged"].min()), "{:.0f}")
    bm = pd.read_csv(RES / "e16_benchmark/benchmark.csv")
    b6 = bm[(bm["system"] == "Big Six") & (bm["scenarios"] == bm["scenarios"].max())].set_index("n_jobs")["runtime_s"]
    put("benchBigSerial", b6.get(1, float("nan")), "{:.2f}")
    put("benchBigPool", b6.drop(1, errors="ignore").iloc[0] if len(b6) > 1 else float("nan"), "{:.2f}")
    put("benchBigPoolJobs", int(b6.index.drop(1)[0]) if len(b6) > 1 else 0, "{:d}")


def supplement_numbers(put) -> None:
    """Macros for e19 (exact-LP QR-CoVaR, blended-allocation robustness)."""
    import pandas as pd

    sp = j("e19_audit_supplement/summary.json")
    cx = sp["covar_exact"]
    for var_, v in cx.items():
        tag = var_.replace("_", "")
        vals = [x for x in v["delta_covar_quantile_regression"].values() if x == x]
        if vals:
            put(f"supCv{tag}QRLo", min(vals))
            put(f"supCv{tag}QRHi", max(vals))
        st = v["quantile_regression_solver"]
        put(f"supCv{tag}QRAllOptimal", "yes" if all(x["optimal"] for x in st.values()) else "no")
        xc = v["qr_crosscheck"]
        put(f"supCv{tag}SMwarn", sum(bool(x["statsmodels_iteration_warning"]) for x in xc.values()), "{:d}")
        put(f"supCv{tag}SMgapMax", max(x["check_loss_gap_statsmodels_minus_lp"] for x in xc.values()), "{:.1e}")
        put(f"supCv{tag}SlopeDiffMax", max(abs(x["lp_slope"] - x["statsmodels_slope"]) for x in xc.values()), "{:.1e}")
        # same-seed reproducibility of the e18 estimators
        e18 = j("e18_audit/summary.json")["covar"].get(var_, {})
        if "covar_inequality_GE" in e18:
            d = max(abs(e18["covar_inequality_GE"][b] - v["covar_inequality_GE"][b]) for b in v["covar_inequality_GE"])
            put(f"supCv{tag}GEreproDiff", d, "{:.1e}")
    br = sp["blend_robustness"]
    put("supNSamples", len([k for k in br["samples"] if k != "0"]), "{:d}")
    s_new = [v["S"] for k, v in br["samples"].items() if k != "0"]
    put("supS", s_new[0], "{:,d}")
    put("supTailNinetynine", round(0.01 * s_new[0]), "{:,d}")
    put("supTailNinetyninefive", round(0.005 * s_new[0]), "{:,d}")
    put("supSeeds", ", ".join(str(v["seed"]) for k, v in br["samples"].items() if k != "0"))
    put("supRef", alloc_str(br["reference_allocations"]["blend_w0.5_ES99_sample0"]))
    put("supBlendArgmins", "; ".join(alloc_str(v) for k, v in br["blend_w0.5_ES99_argmin_by_sample"].items() if str(k) != "0"))
    l1 = br["blend_L1_share_vs_ref"]
    put("supLOneMax", 100 * l1["w0.5_all_alpha_all_samples_max"], "{:.0f}")
    put("supLOneMed", 100 * l1["w0.5_all_alpha_all_samples_median"], "{:.0f}")
    put("supCornerShare", 100 * l1["corner_solutions_share_w0.5"], "{:.0f}")
    put("supMinBanks", l1["min_banks_funded_w0.5"], "{:d}")
    put("supMaxShare", 100 * l1["max_share_w0.5_max"], "{:.0f}")
    put("supNBCShare", 100 * (l1["nbc_funded_share_w0.5"] or 0), "{:.0f}")
    for ref, key in (("Blend", "regret_pct_blend_ref"), ("Corner", "regret_pct_corner_ref")):
        for w, v in br[key].items():
            tag = w.replace("w", "").replace(".", "p")
            put(f"supRegret{ref}{tag}Med", v["median"], "{:.1f}")
            put(f"supRegret{ref}{tag}Max", v["max"], "{:.1f}")
    for r, v in br["dominance_vs_equal"].items():
        tag = {"blend_w0.5_ES99_sample0": "Blend", "corner_ES99_sample0": "Corner", "mean_opt_sample0": "MeanOpt"}[r]
        put(f"supDom{tag}Point", v["n_samples_point"], "{:d}")
        put(f"supDom{tag}CI", v["n_samples_ci"], "{:d}")
    dom = pd.read_csv(RES / "e19_audit_supplement/blend_vs_equal_new_samples.csv")
    for ref, tag in (("blend_w0.5_ES99_sample0", "Blend"), ("corner_ES99_sample0", "Corner"), ("mean_opt_sample0", "MeanOpt")):
        sub = dom[dom["reference"] == ref]
        put(f"sup{tag}dMeanLo", sub["d_mean"].min(), "{:,.1f}")
        put(f"sup{tag}dMeanHi", sub["d_mean"].max(), "{:,.1f}")
        for a in ("0.95", "0.99", "0.995"):
            at = a.replace("0.", "")
            put(f"sup{tag}dES{at}Lo", sub[f"d_ES_{a}"].min(), "{:,.1f}")
            put(f"sup{tag}dES{at}Hi", sub[f"d_ES_{a}"].max(), "{:,.1f}")
            put(f"sup{tag}dES{at}CIHiMax", sub[f"d_ES_{a}_hi"].max(), "{:,.1f}")
        put(f"sup{tag}dMeanCIHiMax", sub["d_mean_hi"].max(), "{:,.1f}")


def audit_numbers(put) -> None:
    """Macros for the methodological audit (e18; METHODOLOGY.md section 14)."""
    au = j("e18_audit/summary.json")
    al = au["allocation"]
    put("audGridN", al["n_grid_points"], "{:,d}")
    put("audGridStep", al["budget"] / al["grid_units"], "{:g}")
    put("audSGrid", al["S_grid"], "{:,d}")
    # tail scenarios behind the grid's ES estimates (reliability threshold elsewhere: 50)
    put("audGridTailNinetyfive", round(0.05 * al["S_grid"]), "{:,d}")
    put("audGridTailNinetynine", round(0.01 * al["S_grid"]), "{:,d}")
    put("audGridTailNinetyninefive", round(0.005 * al["S_grid"]), "{:,d}")
    put("audSEval", j("e12_optimization/summary.json")["S_eval"], "{:,d}")
    for a, v in al["argmin_by_alpha"].items():
        tag = a.replace("0.", "")
        put(f"audArgmin{tag}", alloc_str(v["argmin_allocation"]))
        put(f"audArgmin{tag}ES", v["ES_at_argmin"])
        put(f"audArgmin{tag}ESnone", v["ES_no_intervention"])
        put(f"audArgmin{tag}ESeq", v["ES_near_equal_grid_point"])
        put(f"audArgmin{tag}Mean", v["mean_at_argmin"])
        put(f"audArgmin{tag}RunnerUp", alloc_str({k: x for k, x in v["top5"][1].items() if k != "ES"}))
        put(f"audArgmin{tag}RunnerUpGap", v["top5"][1]["ES"] - v["ES_at_argmin"], "{:,.1f}")
        if "runner_up_gap_paired_ci95" in v:
            put(f"audArgmin{tag}GapLo", v["runner_up_gap_paired_ci95"][0], "{:,.1f}")
            put(f"audArgmin{tag}GapHi", v["runner_up_gap_paired_ci95"][1], "{:,.1f}")
    for m, v in al["methods_same_sample"].items():
        tag = m.replace("_", "")
        put(f"audMeth{tag}", alloc_str(v["allocation"]))
        put(f"audMeth{tag}ES", v["value"])
    put("audSeedArgmins", "; ".join(alloc_str(v["argmin"]) for v in al["argmin_by_seed_coarse"].values()))
    put("audNetArgmins", "; ".join(alloc_str(v["argmin"]) for v in al["argmin_by_network_coarse"].values()))
    put("audNSeeds", len(al["argmin_by_seed_coarse"]), "{:d}")
    put("audNNets", len(al["argmin_by_network_coarse"]), "{:d}")
    if "cash_exempt_in_default_coarse" in al:
        cx = al["cash_exempt_in_default_coarse"]
        put("audCashExArgmin", alloc_str(cx["0.99"]["argmin"]))
        put("audCashExArgminNineFive", alloc_str(cx["0.95"]["argmin"]))
    for w, v in al["blended_objective"].items():
        tag = w.replace(".", "p")
        put(f"audBlend{tag}", alloc_str(v["allocation"]))
        put(f"audBlend{tag}ES", v["ES_0.99"])
        put(f"audBlend{tag}Mean", v["mean"])
    for c, v in al["capped_optima"].items():
        tag = c.replace(".", "p")
        put(f"audCap{tag}", alloc_str(v["allocation"]))
        put(f"audCap{tag}ES", v["ES_0.99"])
        put(f"audCap{tag}Mean", v["mean"])
    import pandas as pd

    oos = pd.read_csv(RES / "e18_audit/candidates_out_of_sample.csv")
    for _, r in oos.iterrows():
        tag = f"{r['network']}{r['allocation']}".replace("_", "").replace(".", "p")
        put(f"audOos{tag}ES", r["ES_0.99"])
        put(f"audOos{tag}Mean", r["mean"])
        put(f"audOos{tag}dES", r["dES99_vs_equal"], "{:,.1f}")
        put(f"audOos{tag}Lo", r["ci_lo"], "{:,.1f}")
        put(f"audOos{tag}Hi", r["ci_hi"], "{:,.1f}")
    mech = al["mechanism_argmin"]
    for k in ("tail_default_costs_base", "tail_default_costs_alloc", "tail_fire_sale_base", "tail_fire_sale_alloc",
              "tail_mean_loss_base", "tail_mean_loss_alloc", "mean_loss_base", "mean_loss_alloc"):
        put("audMech" + k.replace("_", ""), mech[k])
    put("audMechEqualMean", al["mechanism_equal"]["mean_loss_alloc"])
    put("audMechEqualTail", al["mechanism_equal"]["tail_mean_loss_alloc"])
    for k in ("tail_default_costs_alloc", "tail_fire_sale_alloc"):
        put("audMechEqual" + k.replace("_", ""), al["mechanism_equal"][k])
    put("audMechTailN", mech["tail_n"], "{:d}")
    # per-bank view for the bank that receives most capital at the 99% argmin
    mt = pd.DataFrame(al["mechanism_table_argmin"]).set_index("index")
    me = pd.DataFrame(al["mechanism_table_equal"]).set_index("index")
    top = mt["capital_injected"].idxmax()
    put("audMechBank", top)
    put("audMechBankPDbase", 100 * mt.loc[top, "PD_all_scen_base"], "{:.1f}")
    put("audMechBankPDalloc", 100 * mt.loc[top, "PD_all_scen_alloc"], "{:.1f}")
    put("audMechBankTailSurv", 100 * (1 - mt.loc[top, "default_freq_tail_alloc"]), "{:.0f}")
    put("audMechBankEqRatio", 100 * mt.loc[top, "equity_ratio"], "{:.2f}")
    put("audMechBankTA", mt.loc[top, "total_assets"], "{:,.0f}")
    put("audMechBankCapPctTA", 100 * mt.loc[top, "capital_injected"] / mt.loc[top, "total_assets"], "{:.1f}")
    others = mt.drop(index=top)
    put("audMechOthersTailDefMin", 100 * others["default_freq_tail_alloc"].min(), "{:.0f}")
    put("audMechPDbaseMin", 100 * mt["PD_all_scen_base"].min(), "{:.1f}")
    put("audMechPDbaseMax", 100 * mt["PD_all_scen_base"].max(), "{:.1f}")
    put("audMechEqualTailDefMin", 100 * me["default_freq_tail_alloc"].min(), "{:.1f}")
    for b in mt.index:
        put(f"audMechPDbase{b}", 100 * mt.loc[b, "PD_all_scen_base"], "{:.1f}")
        put(f"audMechEqRatio{b}", 100 * mt.loc[b, "equity_ratio"], "{:.2f}")
        put(f"audMechTA{b}", mt.loc[b, "total_assets"], "{:,.0f}")
    pf = pd.read_csv(RES / "e18_audit/pareto_front.csv")
    put("audParetoN", len(pf), "{:d}")

    cv = au["covar"]
    for var_, v in cv.items():
        if var_ == "notes" or "error" in v:
            continue
        tag = var_.replace("_", "")
        for k, short in (("covar_inequality_GE", "GE"), ("covar_excluding_own_loss", "Ex"), ("delta_covar_quantile_regression", "QR")):
            vals = list(v[k].values())
            put(f"audCv{tag}{short}Lo", min(vals))
            put(f"audCv{tag}{short}Hi", max(vals))
        put(f"audCv{tag}Sets", v["n_distinct_distress_sets"], "{:d}")
        jac = pd.DataFrame(v["distress_jaccard"]).set_index("index").to_numpy(float)
        off = jac[~np.eye(len(jac), dtype=bool)]
        put(f"audCv{tag}JacLo", float(off.min()), "{:.2f}")
        put(f"audCv{tag}JacHi", float(off.max()), "{:.2f}")
        put(f"audCv{tag}CapShareMin", 100 * min(v["share_distress_scen_at_max_loss"].values()), "{:.0f}")
    liq = pd.read_csv(RES / "e18_audit/liquidity_audit.csv")
    for _, r in liq.iterrows():
        tag = (r["case"].split(" ")[0] + r["variant"]).replace("_", "")
        tag = re.sub(r"[^A-Za-z]", "", tag)
        put(f"audLiq{tag}ES", r["ES_0.99"])
        put(f"audLiq{tag}EL", r["expected_loss"])
        put(f"audLiq{tag}LiqFailSolv", 100 * r["share_scen_liq_fail_but_solvent"], "{:.0f}")
        put(f"audLiq{tag}ESfo", r["ES_0.99_liq_fail_as_default_first_order"])
        put(f"audLiq{tag}ELfo", r["expected_loss_liq_fail_as_default_first_order"])
    put("audLiqBudget", au["liquidity"]["budget"], "{:,.1f}")

    hd = pd.read_csv(RES / "e18_audit/historical_diagnosis.csv").set_index("window")
    for w, r in hd.iterrows():
        tag = re.sub(r"[^A-Za-z]", "", w)
        for k in ("model_stochastic_pct", "model_deterministic_pct", "model_deterministic_no_fire_sales_pct",
                  "oracle_stochastic_pct", "oracle_deterministic_pct", "oracle_deterministic_no_fire_sales_pct",
                  "realised_equity_log_return_pct", "naive_equity_loss_from_realised_pct", "predicted_bank_return_pct",
                  "realised_deleveraged_return_pct", "implied_by_class_shifts_pct"):
            if k in r and pd.notna(r[k]):
                put(f"audHist{tag}" + re.sub(r"[^A-Za-z]", "", k.title()), r[k], "{:.1f}")
    un = {k: v for k, v in au["uncertainty"].items() if isinstance(v, dict)}
    if "networks_used" in au["uncertainty"]:
        put("audUncNetworks", ", ".join(dict.fromkeys(au["uncertainty"]["networks_used"])).replace("_", " "))
        put("audUncNNetworks", len(au["uncertainty"]["networks_used"]), "{:d}")
    for m, v in un.items():
        tag = re.sub(r"[^A-Za-z0-9]", "", m)
        for k in ("share_network", "share_param_draw", "share_mc_rep", "share_interaction_residual"):
            if k in v and v[k] is not None:
                put(f"audUnc{tag}" + k.replace("share_", "").replace("_", ""), 100 * v[k], "{:.1f}")
        for k in ("median_network_range_given_params", "median_parameter_range_given_network", "max_network_range_given_params"):
            if k in v:
                put(f"audUnc{tag}" + k.replace("_", ""), v[k])


# ----------------------------------------------------------------------------- tables
def _tex_escape(s: str) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def write_table(df, path: Path, caption: str, label: str, fmt: dict | None = None, note: str = "") -> None:
    import pandas as pd

    fmt = fmt or {}
    df = df.copy()
    for c in df.columns:
        f = fmt.get(c)
        if f is not None:
            df[c] = df[c].map(lambda v, f=f: "--" if pd.isna(v) else f.format(v))
    cols = [_tex_escape(c) for c in df.columns]
    lines = [r"\begin{table}[htbp]\centering\small", rf"\caption{{{caption}}}\label{{{label}}}",
             r"\begin{adjustbox}{max width=\linewidth}", r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule", " & ".join([""] + cols) + r" \\", r"\midrule"]
    for idx, row in df.iterrows():
        lines.append(" & ".join([_tex_escape(idx)] + [_tex_escape(v) if isinstance(v, str) else str(v) for v in row]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}"]
    if note:
        lines.append(rf"\par\smallskip\parbox{{0.95\linewidth}}{{\footnotesize {note}}}")
    lines.append(r"\end{table}")
    path.write_text("\n".join(lines) + "\n")


def tables() -> None:
    import pandas as pd

    out = ROOT / "reports" / "paper" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    f0, f1, f2, f3, pct = "{:,.0f}", "{:,.1f}", "{:.2f}", "{:.3f}", "{:.1%}"

    bs = pd.read_csv(RES / "e01_data/canadian_balance_sheets.csv", index_col=0)
    t = bs[["total_assets", "equity", "equity_to_assets", "interbank_assets", "interbank_liabilities", "wholesale_funding", "cet1_ratio_bcar"]]
    t.columns = ["Total assets", "Equity", "E/TA", "IB assets", "IB liab.", "Wholesale", "CET1 ratio"]
    write_table(t, out / "balance_sheets.tex", "Big Six balance sheets (CAD bn), OSFI returns", "tab:bs",
                {"Total assets": f0, "Equity": f1, "E/TA": pct, "IB assets": f1, "IB liab.": f1, "Wholesale": f0, "CET1 ratio": pct},
                "Observed: total assets, equity, CET1 (OSFI M4/BCAR). Within-network interbank positions = calibrated share "
                "$\\theta=0.25$ of reported positions with all regulated deposit-taking institutions. Wholesale split: modelling choice.")

    gh = pd.read_csv(RES / "e04_monte_carlo/tail_measures.csv", index_col=0)
    write_table(gh, out / "tail_measures.tex", "One-year systemic loss tail measures by shock distribution (CAD bn, simulated)",
                "tab:tail", {c: f0 for c in gh.columns}, "Systemic loss = equity destruction + external creditor loss. "
                "Reconstructed interbank exposures; calibrated shocks. Model outputs, not forecasts.")

    sc = pd.read_csv(RES / "e07_scenarios/scenarios.csv", index_col=0)
    t = sc[["kind", "ES_99", "crisis_prob", "expected_defaults", "fire_sale_loss", "external_loss"]].copy()
    t.columns = ["Kind", "ES 99%", "P(crisis)", "E[defaults]", "Fire-sale loss", "Ext. creditor loss"]
    write_table(t, out / "scenarios.tex", "Stress scenarios (Student-t shocks, one year)", "tab:scen",
                {"ES 99%": f0, "P(crisis)": pct, "E[defaults]": f2, "Fire-sale loss": f0, "Ext. creditor loss": f0},
                "All scenarios are HYPOTHETICAL except var\\_severe\\_estimated (VAR 1\\% quantile path). Losses in CAD bn.")

    ab = pd.read_csv(RES / "e10_ablation/ablation.csv", index_col=0)
    t = ab[["expected_loss", "CVaR_0.99", "crisis_prob", "expected_defaults", "fire_sale_loss", "default_costs"]].copy()
    t.columns = ["E[loss]", "ES 99%", "P(crisis)", "E[defaults]", "Fire-sale", "Default costs"]
    write_table(t, out / "ablation.tex", "Channel ablation under the severe-recession scenario", "tab:abl",
                {"E[loss]": f0, "ES 99%": f0, "P(crisis)": pct, "E[defaults]": f2, "Fire-sale": f0, "Default costs": f0},
                "Identical shocks across variants (common random numbers). CAD bn.")

    st = pd.read_csv(RES / "e12_optimization/strategies_oos_maxent.csv", index_col=0)
    ho = pd.read_csv(RES / "e12_optimization/strategies_oos_heldout_networks.csv", index_col=0)
    t = pd.DataFrame({"In-sample ES": st["in_sample_CVaR_single"], "OOS ES (maxent)": st["CVaR_0.99"],
                      "OOS ES (held-out nets)": ho["CVaR_0.99"], "E[loss]": st["expected_systemic_loss"],
                      "P(crisis)": st["crisis_prob"], "E[defaults]": st["expected_defaults"]})
    write_table(t, out / "strategies.tex", "Capital allocation strategies: in-sample and out-of-sample evaluation", "tab:strat",
                {"In-sample ES": f0, "OOS ES (maxent)": f0, "OOS ES (held-out nets)": f0, "E[loss]": f0, "P(crisis)": pct,
                 "E[defaults]": f2},
                "Hypothetical budget; ES 99\\% of systemic loss (CAD bn) measured against the recapitalised baseline. "
                "OOS = new shock draws; held-out networks were never used in optimisation.")

    po = pd.read_csv(RES / "e14_policy/policy.csv", index_col=0)
    t = po[["instrument", "resources_cad_bn", "ES_0.99", "ES_reduction", "expected_loss", "crisis_prob", "expected_defaults"]].copy()
    t.columns = ["Instrument", "Resources", "ES 99%", "$\\Delta$ES", "E[loss]", "P(crisis)", "E[defaults]"]
    write_table(t, out / "policy.tex", "Stylised policy comparison (identical shocks, held-out networks)", "tab:pol",
                {"Resources": f1, "ES 99%": f0, "$\\Delta$ES": f1, "E[loss]": f0, "P(crisis)": pct, "E[defaults]": f2},
                "Hypothetical, stylised policies. Lending, profitability and incentive effects not modelled.")

    sat = pd.read_csv(RES / "e17_econometrics/satellite_panel.csv", index_col=0)
    sat.columns = ["Coef.", "DK s.e.", "p-value"]
    write_table(sat, out / "satellite.tex", "Satellite panel: deleveraged bank asset returns on macro variables", "tab:sat",
                {"Coef.": f3, "DK s.e.": f3, "p-value": f3},
                "Bank fixed effects; Driscoll--Kraay standard errors; estimation sample to 2019. Reduced-form associations, not causal effects.")

    hi = pd.read_csv(RES / "e08_historical/historical.csv", index_col=0)
    t = pd.DataFrame({
        "Window": hi.index.str.replace("_", " "), "Type": hi["kind"].map({"historical_reconstruction": "in-sample",
                                                                         "pseudo_out_of_sample": "pseudo-OOS"}),
        "Pred. asset ret. (%)": hi["predicted_bank_asset_return_pct"].map(f2.format),
        "Real. asset ret. (%)": hi["realised_deleveraged_return_pct"].map(f2.format),
        "Model equity loss (%)": hi["model_mean_equity_loss_pct"].map(f1.format),
        "Real. equity log-ret. (%)": hi["realised_mean_equity_log_return_pct"].map(f1.format),
        "P(any default)": hi["model_prob_any_default"].map(pct.format),
        "Obs. defaults": hi["observed_defaults"].astype(int).astype(str)}).set_index("Window")
    write_table(t, out / "historical.tex", "Historical windows: model vs. realised outcomes", "tab:hist", None,
                "Asset returns are deleveraged bank returns, $(E/A)\\,r^E$. A positive model equity loss is a loss and a negative one is a gain; "
                "the realised column is a market equity log return, so a negative value is a loss. GFC lies in the estimation "
                "sample; other windows use econometrics estimated to 2019.")
    if (RES / "e18_audit/summary.json").exists():
        audit_tables(out)
    print(f"wrote tables to {out}")


def audit_tables(out: Path) -> None:
    import pandas as pd

    f0, f1, pct = "{:,.0f}", "{:,.1f}", "{:.0%}"
    au = j("e18_audit/summary.json")
    al = au["allocation"]
    rows = []
    for a, v in al["argmin_by_alpha"].items():
        rows.append({"Check": f"Grid argmin, ES at {float(a):.1%}", "Allocation (CAD bn)": alloc_str(v["argmin_allocation"]),
                     "Objective": v["ES_at_argmin"]})
    labels = {"greedy_20": "Greedy, 20 steps", "greedy_10": "Greedy, 10 steps", "slp_from_equal": "SLP from equal",
              "cobyla_from_equal": "COBYLA from equal", "differential_evolution": "Differential evolution"}
    for m, v in al["methods_same_sample"].items():
        if m in labels:
            rows.append({"Check": labels[m] + " (ES 99%)", "Allocation (CAD bn)": alloc_str(v["allocation"]), "Objective": v["value"]})
    for k_sd, (sd, v) in enumerate(al["argmin_by_seed_coarse"].items(), start=1):
        rows.append({"Check": f"New shock sample {k_sd} (seed {sd}, coarse grid)", "Allocation (CAD bn)": alloc_str(v["argmin"]), "Objective": v["ES"]})
    for nw, v in al["argmin_by_network_coarse"].items():
        rows.append({"Check": f"Held-out network {int(nw.split('_')[-1]) + 1} (coarse grid)", "Allocation (CAD bn)": alloc_str(v["argmin"]),
                     "Objective": v["ES"]})
    if "cash_exempt_in_default_coarse" in al:
        rows.append({"Check": "Cash exempt from default haircut (coarse)",
                     "Allocation (CAD bn)": alloc_str(al["cash_exempt_in_default_coarse"]["0.99"]["argmin"]),
                     "Objective": al["cash_exempt_in_default_coarse"]["0.99"]["ES"]})
    t = pd.DataFrame(rows).set_index("Check")
    write_table(t, out / "audit_argmin.tex", "Where does the tail-optimal allocation go? Robustness of the ES-minimising allocation",
                "tab:audargmin", {"Objective": f0},
                f"Budget CAD {al['budget']:g} bn, severe recession, Student-$t$ shocks. Fine grid: {al['n_grid_points']:,} allocations "
                f"(step CAD {al['budget'] / al['grid_units']:g} bn), $S={al['S_grid']:,}$ common-random-number scenarios; coarse grid: "
                f"step CAD {al['budget'] / al.get('coarse_units', 5):g} bn. Objective = ES of systemic loss at the stated level (ES 99\\% unless stated). "
                "Objective values from different shock samples or networks are not comparable with each other.")
    cap = pd.DataFrame([{"Max share per bank": f"{float(k):.0%}", "Allocation (CAD bn)": alloc_str(v["allocation"]),
                         "ES 99%": v["ES_0.99"], "E[loss]": v["mean"]} for k, v in al["capped_optima"].items()]).set_index("Max share per bank")
    blend = pd.DataFrame([{"Max share per bank": f"blend w={float(k):g}", "Allocation (CAD bn)": alloc_str(v["allocation"]),
                           "ES 99%": v["ES_0.99"], "E[loss]": v["mean"]} for k, v in al["blended_objective"].items()]
                         ).set_index("Max share per bank")
    t = pd.concat([cap, blend])
    t.index.name = None
    write_table(t, out / "audit_caps.tex", "Per-institution caps and blended objectives $w\\,E[L]+(1-w)\\,\\mathrm{ES}_{99}$ (grid search)",
                "tab:audcaps", {"ES 99%": f0, "E[loss]": f0}, "Same grid and scenarios as Table~\\ref{tab:audargmin}. CAD bn.")
    oos = pd.read_csv(RES / "e18_audit/candidates_out_of_sample.csv")
    oos["Network"] = oos["network"].str.replace("_", " ")
    oos["Candidate"] = oos["allocation"].str.replace("_", " ")
    t = oos.set_index(["Network", "Candidate"])[["mean", "ES_0.99", "dES99_vs_equal", "ci_lo", "ci_hi"]]
    t.columns = ["E[loss]", "ES 99%", "dES vs equal", "CI lo", "CI hi"]
    t.index = [f"{a}: {b}" for a, b in t.index]
    write_table(t, out / "audit_oos.tex", "Candidate allocations out of sample (new shocks; held-out networks)", "tab:audoos",
                {c: f0 if c in ("E[loss]", "ES 99%") else f1 for c in t.columns},
                "dES vs equal $>0$ means a higher (worse) ES than equal allocation; paired bootstrap 95\\% CI.")
    liq = pd.read_csv(RES / "e18_audit/liquidity_audit.csv")
    liq["Case"] = liq["case"].str.split(" ").str[0].str.replace("_", " ")
    t = liq.set_index(["Case", "variant"])[["ES_0.99", "expected_loss", "fire_sale_loss", "share_scen_liq_fail_but_solvent",
                                             "ES_0.99_liq_fail_as_default_first_order"]]
    t.columns = ["ES 99%", "E[loss]", "Fire-sale", "P(liq. fail, solvent)", "ES 99% if liq. fail = default"]
    t.index = [f"{a}: {b}" for a, b in t.index]
    write_table(t, out / "audit_liquidity.tex", "Liquidity and emergency liquidity assistance (ELA) audit", "tab:audliq",
                {"ES 99%": f0, "E[loss]": f0, "Fire-sale": f0, "P(liq. fail, solvent)": pct, "ES 99% if liq. fail = default": f0},
                f"Resources CAD {au['liquidity']['budget']:,.1f} bn (1\\% of RWA), spread equally. Last column: first-order estimate "
                "(remaining equity plus $(1-\\alpha)\\times$ assets of liquidity-failed solvent banks added; no re-clearing). "
                "Liquidity crisis and pure funding run are HYPOTHETICAL.")
    hd = pd.read_csv(RES / "e18_audit/historical_diagnosis.csv").set_index("window")
    cols = {"predicted_bank_return_pct": "Predicted asset ret. (%)", "realised_deleveraged_return_pct": "Realised asset ret. (%)",
            "model_stochastic_pct": "Model", "model_deterministic_no_fire_sales_pct": "Model, no fire sales",
            "oracle_stochastic_pct": "Oracle", "oracle_deterministic_no_fire_sales_pct": "Oracle, no fire sales",
            "naive_equity_loss_from_realised_pct": "Naive (E/A) loss", "realised_equity_log_return_pct": "Realised equity log-ret."}
    t = hd[[c for c in cols if c in hd.columns]].rename(columns=cols)
    t.index = t.index.str.replace("_", " ")
    write_table(t, out / "audit_historical.tex", "Decomposing the historical errors: mean bank equity loss (\\%)", "tab:audhist",
                {c: "{:.1f}" for c in t.columns},
                "Model = macro mapping from realised macro changes. Oracle = realised deleveraged bank asset return imposed "
                "directly (a diagnostic, not a forecast). Naive = realised asset return divided by the book equity ratio. "
                "Realised equity log return: negative = loss.")
    un = {k: v for k, v in au["uncertainty"].items() if isinstance(v, dict)}
    rows = []
    for m, v in un.items():
        rows.append({"Metric": m.replace("_", " "), "Network": v.get("share_network"), "Parameters": v.get("share_param_draw"),
                     "Monte Carlo": v.get("share_mc_rep"), "Interaction/resid.": v.get("share_interaction_residual")})
    t = pd.DataFrame(rows).set_index("Metric")
    write_table(t, out / "audit_uncertainty.tex", "Variance decomposition: network reconstruction vs parameters vs Monte Carlo",
                "tab:audunc", {c: "{:.1%}" for c in t.columns},
                "Main-effect shares over a full factorial of reconstructed networks $\\times$ parameter draws $\\times$ "
                "Monte Carlo repetitions (stratified uniform draws over the sensitivity ranges).")


def update_readme() -> None:
    """Regenerate the results block of README.md (between the RESULTS markers) from headline_numbers.json."""
    readme = ROOT / "README.md"
    if not readme.exists():
        return
    N = json.loads((RES / "headline_numbers.json").read_text())["formatted"]
    g = N.get
    rows = [
        ("Spectral radius ρ(M), max-entropy network (ensemble range)", f"{g('rho')} ({g('rhoEnsLo')}–{g('rhoEnsHi')})", "RECONSTRUCTED network"),
        ("ES 99% of one-year systemic loss: Gaussian / Student-t (CAD bn)", f"{g('gaussianES99')} / {g('studenttES99')}", "SIMULATED, calibrated shocks"),
        ("Bank default probabilities, Gaussian (%)", f"{g('gaussianPDmin')}–{g('gaussianPDmax')}", "SIMULATED"),
        ("Severe recession expected loss: full model / no fire sales / interbank only (CAD bn)",
         f"{g('abcombinedmultilayerEL')} / {g('abnocontagionEL')} / {g('abdirectinterbankonlyEL')}", "HYPOTHETICAL scenario"),
        ("ES 99% range across 30 reconstructed networks, severe recession (CAD bn)", f"{g('reconSevereLo')}–{g('reconSevereHi')}", "RECONSTRUCTED"),
        (f"Robust CVaR allocation of CAD {g('budget')} bn: out-of-sample ES gain vs equal (95% CI)",
         f"{g('optGainVsEqual')} ({g('optGainLo')}–{g('optGainHi')})", "HYPOTHETICAL budget"),
        ("Expected loss: robust CVaR / equal / mean-optimal allocation (CAD bn)",
         f"{g('optrobustcvarmixtureEL')} / {g('optequalEL')} / {g('optaltminmeansystemicEL')}", "trade-off"),
    ]
    if g("audArgmin99"):
        rows += [
            (f"Exhaustive-grid ES99 argmin ({g('audGridN')} allocations): α = 0.95 / 0.99 / 0.995",
             f"{g('audArgmin95')} / {g('audArgmin99')} / {g('audArgmin995')}", "audit: corner, not stable"),
            ("ES 99% variance share: parameters / network / Monte Carlo (%)",
             f"{g('audUncES099paramdraw')} / {g('audUncES099network')} / {g('audUncES099mcrep')}", "audit"),
            ("Girardi–Ergün CoVaR (all banks) vs ex-own-loss CoVaR range (CAD bn)",
             f"{g('audCvgaussianbaselineGELo')} vs {g('audCvgaussianbaselineExLo')}–{g('audCvgaussianbaselineExHi')}", "audit: artefact explained"),
        ]
    rows += [
        ("GFC window: model equity loss vs realised equity log-return (%)", f"{g('histGFCEqLoss')} vs {g('histGFCEqReal')}", "in-sample"),
        ("COVID window: model vs realised (%)", f"{g('histCOVIDEqLoss')} vs {g('histCOVIDEqReal')}", "pseudo-out-of-sample"),
    ]
    block = ["<!-- RESULTS:START (generated by scripts/build_numbers.py - do not edit by hand) -->",
             f"Results mode: **{g('mode')}** · data as of {g('date')}.", "",
             "| Quantity | Value | Status |", "|---|---|---|"]
    block += [f"| {a} | {b} | {c} |" for a, b, c in rows]
    block += ["<!-- RESULTS:END -->"]
    txt = readme.read_text()
    a, b = txt.find("<!-- RESULTS:START"), txt.find("<!-- RESULTS:END -->")
    if a < 0 or b < 0:
        return
    readme.write_text(txt[:a] + "\n".join(block) + txt[b + len("<!-- RESULTS:END -->"):])
    print("updated README.md results block")


if __name__ == "__main__":
    main()
    tables()
    update_readme()
