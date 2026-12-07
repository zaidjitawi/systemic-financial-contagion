"""Independent numerical checks for the Version 1 final audit (VERSION_1_FINAL_AUDIT.md).

Each check re-derives a quantity from first principles (own code, not the package's helpers)
and compares it with the package output or the stored result in ``results/``. Nothing here
writes to ``results/``. Runtime: about a minute (one 20,000-scenario re-simulation per shock model).

Usage:  .venv/bin/python scripts/final_audit_checks.py [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from systemic_risk.clearing.eisenberg_noe import clear, relative_liabilities  # noqa: E402
from systemic_risk.config import load_config  # noqa: E402
from systemic_risk.contagion.debtrank import debtrank_original  # noqa: E402
from systemic_risk.data import osfi  # noqa: E402
from systemic_risk.fire_sales.engine import run_contagion  # noqa: E402
from systemic_risk.reporting.experiments import Ctx  # noqa: E402
from systemic_risk.risk_metrics.measures import cvar, var  # noqa: E402
from systemic_risk.simulation.montecarlo import simulate  # noqa: E402
from systemic_risk.spectral import stability as spec  # noqa: E402

RES = ROOT / "results"
CHECKS: list[dict] = []


def check(area: str, name: str, value: float, tol: float, detail: str = "") -> None:
    ok = bool(np.isfinite(value) and abs(value) <= tol)
    CHECKS.append(
        {"area": area, "check": name, "max_abs_diff": float(value), "tol": tol, "pass": ok, "detail": detail}
    )
    print(f"{'PASS' if ok else 'FAIL'}  {area:<14} {name:<62} {value:.3e} (tol {tol:.0e}) {detail}")


def js(rel):
    return json.loads((RES / rel).read_text())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()

    ctx = Ctx("standard", load_config("standard"))
    s = ctx.system
    L, E, n = s.L, s.equity, s.n
    snap = osfi.snapshot(ctx.panels["balance_sheet_monthly"], s.data_status["date"])

    # ---------------------------------------------------------------- accounting
    check(
        "accounting",
        "total assets = OSFI reported total assets (CAD bn)",
        np.max(np.abs(s.total_assets - snap["total_assets"].to_numpy())),
        1e-6,
    )
    check(
        "accounting",
        "equity = OSFI reported shareholders' equity",
        np.max(np.abs(E - snap["total_equity"].to_numpy())),
        1e-6,
    )
    check(
        "accounting",
        "A - (liabilities + equity)",
        np.max(np.abs(s.total_assets - s.total_liabilities - E)),
        1e-9,
    )
    check(
        "accounting",
        "no negative L, H, external liabilities",
        max(0.0, -min(L.min(), s.H.min(), s.ext_liab_stable.min(), s.ext_liab_wholesale.min())),
        0.0,
    )
    check("accounting", "zero diagonal of L", np.max(np.abs(np.diag(L))), 0.0)

    # ---------------------------------------------------------------- orientation / reconstruction
    r, c = ctx.marginals
    rep_A = snap["interbank_assets_reported"].to_numpy()
    rep_L = snap["interbank_liabilities_reported"].to_numpy()
    check(
        "orientation",
        "row sums of L = scaled reported interbank LIABILITIES",
        np.max(np.abs(L.sum(1) - r)),
        1e-6,
    )
    check(
        "orientation", "col sums of L = scaled reported interbank ASSETS", np.max(np.abs(L.sum(0) - c)), 1e-6
    )
    check(
        "orientation",
        "row shares proportional to reported liabilities",
        np.max(np.abs(r / r.sum() - rep_L / rep_L.sum())),
        1e-12,
    )
    check(
        "orientation",
        "col shares proportional to reported assets",
        np.max(np.abs(c / c.sum() - rep_A / rep_A.sum())),
        1e-12,
    )
    theta = ctx.cfg["canada"]["theta"]
    check(
        "orientation",
        f"network total = theta x min(assets, liabilities), theta={theta}",
        abs(L.sum() - theta * min(rep_A.sum(), rep_L.sum())),
        1e-6,
    )
    # Max entropy with a zero diagonal: off-diagonal L_ij = x_i y_j  <=>  all 2x2 cross ratios = 1
    off = [(i, j) for i in range(n) for j in range(n) if i != j]
    worst = 0.0
    for i, j in off:
        for k, m in off:
            if len({i, j, k, m}) == 4:
                worst = max(worst, abs(np.log(L[i, j] * L[k, m] / (L[i, m] * L[k, j]))))
    check(
        "reconstruction", "max-entropy KKT: L_ij = x_i y_j off-diagonal (max |log cross-ratio|)", worst, 1e-6
    )

    # ---------------------------------------------------------------- spectral
    M_own = np.array([[L[j, i] / E[i] for j in range(n)] for i in range(n)])  # i's claim on j / E_i
    check(
        "spectral",
        "M = L^T / E, M[i,j] = L[j,i]/E[i]",
        np.max(np.abs(spec.exposure_matrix(L, E) - M_own)),
        1e-14,
    )
    ev = np.linalg.eigvals(M_own)
    rho = float(np.max(np.abs(ev)))
    check(
        "spectral",
        "rho(M) recomputed vs results/e02 summary",
        abs(rho - js("e02_network_spectral/summary.json")["spectral_radius"]),
        1e-12,
    )
    v = np.ones(n)
    for _ in range(5000):  # power iteration (M >= 0, irreducible)
        v = M_own @ v
        v /= np.linalg.norm(v)
    check("spectral", "rho via power iteration", abs(v @ M_own @ v / (v @ v) - rho), 1e-10)
    h = 1e-6
    fd = np.zeros(n)
    for k in range(n):
        Ep, Em = E.copy(), E.copy()
        Ep[k] += h
        Em[k] -= h
        fd[k] = (
            np.max(np.abs(np.linalg.eigvals(L.T / Ep[:, None])))
            - np.max(np.abs(np.linalg.eigvals(L.T / Em[:, None])))
        ) / (2 * h)
    check(
        "spectral",
        "d rho / d E_k analytic vs own central difference",
        np.max(np.abs(spec.sensitivity_to_equity(L, E) - fd)) / np.max(np.abs(fd)),
        1e-5,
        "(relative)",
    )

    # ---------------------------------------------------------------- clearing
    rng = np.random.default_rng(7)
    pbar = s.p_bar
    Pi = relative_liabilities(L, pbar)
    x0 = s.external_assets
    S = 400
    X = x0 * rng.uniform(0.85, 1.02, size=(S, n))  # includes scenarios with several defaults
    worst_fp = worst_diff = 0.0
    ndef = 0
    for a_, b_ in [(1.0, 1.0), (0.9, 0.95)]:
        res = clear(X, Pi, pbar, a_, b_)
        for t in range(S):
            p = pbar.copy()  # own Picard from p_bar (greatest fixed point by monotonicity)
            for _ in range(100_000):
                inflow = Pi.T @ p
                solv = X[t] + inflow >= pbar
                p_new = np.where(solv, pbar, np.clip(a_ * X[t] + b_ * inflow, 0, pbar))
                if np.max(np.abs(p_new - p)) < 1e-13:
                    p = p_new
                    break
                p = p_new
            worst_diff = max(worst_diff, np.max(np.abs(res.p[t] - p)))
            inflow = Pi.T @ res.p[t]
            phi = np.where(X[t] + inflow >= pbar, pbar, np.clip(a_ * X[t] + b_ * inflow, 0, pbar))
            worst_fp = max(worst_fp, np.max(np.abs(phi - res.p[t])))
            ndef += int((res.p[t] < pbar - 1e-9).sum())
    check(
        "clearing",
        "default-set algorithm vs own Picard (EN and RV a=0.9,b=0.95)",
        worst_diff,
        1e-7,
        f"({2 * S} scenarios, {ndef} bank defaults)",
    )
    check("clearing", "fixed-point residual |Phi(p) - p|", worst_fp, 1e-7)

    # ---------------------------------------------------------------- DebtRank (own implementation)
    worst_dr = 0.0
    for seed in range(20):
        g = np.random.default_rng(seed)
        m = 8
        Lr = g.uniform(0, 1, (m, m)) * (g.uniform(size=(m, m)) < 0.5)
        np.fill_diagonal(Lr, 0)
        Er = g.uniform(0.5, 3, m)
        h0 = np.zeros(m)
        h0[g.integers(m)] = g.uniform(0.2, 1)
        W = np.minimum(1, Lr.T / Er[:, None])
        hh, st = h0.copy(), (h0 > 0).astype(int)
        while (st == 1).any():
            D = st == 1
            hn = np.minimum(1, hh + W[:, D] @ hh[D])
            st[D] = 2
            st[(hn > 0) & (st == 0)] = 1
            hh = hn
        worst_dr = max(worst_dr, np.max(np.abs(debtrank_original(Lr, Er, h0).h - hh)))
    check("debtrank", "Battiston (2012) DebtRank vs own implementation (20 networks)", worst_dr, 1e-12)

    # ---------------------------------------------------------------- fire-sale engine accounting
    sh = ctx.model("student_t")
    from systemic_risk.simulation.montecarlo import sample_shocks

    smp = sample_shocks(sh, 3000, 99, [ac.name for ac in s.asset_classes])
    er = run_contagion(s, smp.G, smp.B, ctx.engine_cfg)
    check(
        "fire sales",
        "systemic loss = shock + fire-sale + default costs (3,000 t-scenarios)",
        np.max(np.abs(er.accounting_gap())),
        1e-8,
        f"({int(er.default.any(1).sum())} scenarios with defaults)",
    )
    check(
        "fire sales",
        "fire-sale loss >= 0, default costs >= 0",
        max(0.0, -er.fire_sale_loss.min(), -er.default_costs.min()),
        1e-9,
    )
    mk = s.marketable_mask.copy()
    mk[s.class_index("cash")] = False
    check(
        "fire sales",
        "fire-sale impact never raises a price above its shocked level",
        max(0.0, float((er.price_final[:, mk] - smp.G[:, mk]).max())),
        1e-12,
    )
    check("fire sales", "all scenarios converged", float((~er.converged).sum()), 0)
    K = s.K
    z = run_contagion(s, np.ones((1, K)), None, ctx.engine_cfg)
    check(
        "fire sales",
        "zero shock -> zero systemic loss, no defaults",
        abs(z.systemic_loss[0]) + z.default.sum(),
        1e-9,
    )
    s_cap = s.with_capital_injection(np.full(n, 5.0))
    zc = run_contagion(s_cap, np.ones((1, K)), None, ctx.engine_cfg)
    check(
        "fire sales",
        "capital injection with zero shock -> zero loss (neutrality)",
        abs(zc.systemic_loss[0]),
        1e-9,
    )

    # ---------------------------------------------------------------- Monte Carlo reproducibility + VaR / ES
    z4 = np.load(RES / "e04_monte_carlo/losses.npz")
    e04 = js("e04_monte_carlo/summary.json")
    for dist in ("gaussian", "student_t"):
        rr, _ = simulate(
            s, ctx.model(dist), int(ctx.cfg["monte_carlo"]["S_baseline"]), seed=ctx.seed, cfg=ctx.engine_cfg
        )
        check(
            "reproducibility",
            f"re-simulated e04 {dist} losses vs stored losses.npz",
            np.max(np.abs(rr.systemic_loss - z4[dist])),
            1e-9,
            f"(not bitwise: {int((rr.systemic_loss != z4[dist]).sum())} of {len(z4[dist])} differ in the last bits)",
        )
        x = np.sort(z4[dist])[::-1]
        N = len(x)
        for al in (0.95, 0.99, 0.995):
            k = (1 - al) * N  # integer for N = 20,000
            kf = int(np.floor(k + 1e-9))
            es = (x[:kf].sum() + (k - kf) * x[kf]) / k  # Acerbi-Tasche
            vr = np.sort(z4[dist])[int(np.ceil(al * N - 1e-9)) - 1]
            check(
                "VaR/ES",
                f"{dist} VaR {al} own quantile vs summary",
                abs(vr - e04[dist][f"VaR_{al * 100:g}"]),
                1e-9,
            )
            check(
                "VaR/ES",
                f"{dist} ES {al} Acerbi-Tasche vs summary",
                abs(es - e04[dist][f"CVaR_{al * 100:g}"]),
                1e-9,
            )
            check(
                "VaR/ES",
                f"{dist} ES {al} package cvar() vs Acerbi-Tasche",
                abs(cvar(z4[dist], al) - es),
                1e-9,
            )
        check(
            "VaR/ES",
            f"{dist} expected loss vs summary",
            abs(z4[dist].mean() - e04[dist]["expected_loss"]),
            1e-9,
        )
        _ = var

    # MES definition on the stored Student-t run is checked in the dashboard tests; CoVaR is diagnostic.

    # ---------------------------------------------------------------- optimisation constraints
    B = float(ctx.cfg.get("optimization", {}).get("budget", 50.0))
    worst_c = 0.0
    for f in ["e19_audit_supplement/blend_argmins.csv"]:
        df = pd.read_csv(RES / f)
        cols = [c_ for c_ in df.columns if c_ in s.names]
        if cols:
            alloc = df[cols].to_numpy(float)
            worst_c = max(worst_c, max(0.0, -alloc.min()), max(0.0, (alloc.sum(1) - B).max()))
    check("optimisation", "e19 allocations: c >= 0 and sum(c) <= budget", worst_c, 1e-9, f"(budget {B:g})")
    e12 = js("e12_optimization/summary.json")
    worst12 = 0.0
    for v_ in e12["allocations"].values():
        al = np.array([v_[k_] for k_ in s.names], float)
        worst12 = max(worst12, max(0.0, -al.min()), max(0.0, al.sum() - B))
    check(
        "optimisation",
        "e12 allocations: c >= 0 and sum(c) <= budget",
        worst12,
        6 * 5e-4,
        "(allocations stored to 3 dp)",
    )

    # ---------------------------------------------------------------- e19 summary re-derived from CSV
    e19 = js("e19_audit_supplement/summary.json")
    reg = pd.read_csv(RES / "e19_audit_supplement/blend_regret.csv")
    br = e19["blend_robustness"]
    g = reg.groupby(["reference", "w_mean"]).regret_pct.max()
    for w in (0.25, 0.5, 0.75):
        check(
            "e19",
            f"max regret, blend reference, w={w}: CSV vs summary",
            abs(g[("blend_w0.5_ES99_sample0", w)] - br["regret_pct_blend_ref"][f"w{w}"]["max"]),
            1e-9,
        )
        check(
            "e19",
            f"max regret, tail corner, w={w}: CSV vs summary",
            abs(g[("corner_ES99_sample0", w)] - br["regret_pct_corner_ref"][f"w{w}"]["max"]),
            1e-9,
        )
    am = pd.read_csv(RES / "e19_audit_supplement/blend_argmins.csv")
    ref = np.array(
        [
            br["reference_allocations"]["blend_w0.5_ES99_sample0"][k_]
            for k_ in ["RBC", "TD", "BMO", "BNS", "CIBC", "NBC"]
        ]
    )
    C5 = am[am.w_mean == 0.5][[f"c_{k_}" for k_ in ["RBC", "TD", "BMO", "BNS", "CIBC", "NBC"]]].to_numpy()
    l1 = np.abs(C5 - ref).sum(1) / (2 * B)
    check(
        "e19",
        "L1 budget share moved (w=0.5), own computation vs summary",
        abs(l1.max() - br["blend_L1_share_vs_ref"]["w0.5_all_alpha_all_samples_max"]),
        1e-9,
        f"(max {l1.max():.2f})",
    )
    bve = pd.read_csv(RES / "e19_audit_supplement/blend_vs_equal_new_samples.csv")
    bl = bve[bve.reference == "blend_w0.5_ES99_sample0"]
    dcols = ["d_mean"] + [f"d_ES_{x_}" for x_ in (0.95, 0.975, 0.99, 0.995)]
    pt = int((bl[dcols] < 0).all(1).sum())
    ci = int((bl[[c_ + "_hi" for c_ in dcols]] < 0).all(1).sum())
    check(
        "e19",
        "blend dominates equal: point 3/3, CI 2/3 (own count)",
        abs(pt - 3) + abs(ci - 2),
        0,
        f"(point {pt}, CI {ci})",
    )

    ok = all(c_["pass"] for c_ in CHECKS)
    print(f"\n{sum(c_['pass'] for c_ in CHECKS)}/{len(CHECKS)} checks passed")
    if a.json:
        a.json.write_text(json.dumps({"checks": CHECKS, "e19_keys": list(e19)}, indent=1))
    return 0 if ok else 1


def _walk(o):
    yield o
    if isinstance(o, dict):
        for v in o.values():
            yield from _walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v)


if __name__ == "__main__":
    raise SystemExit(main())
