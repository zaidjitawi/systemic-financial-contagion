"""Cached access to pre-computed results (the single source of every number shown on the site).

Nothing here computes a research result. Loaders read ``results/``; :func:`system` rebuilds the Canadian system from
the public data (or from the small exported snapshot ``results/dashboard/canadian_system.npz`` when the raw data
are absent, e.g. on a fresh clone) so the interactive pages can run the validated engine.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
RES = ROOT / "results"
SNAPSHOT = RES / "dashboard" / "canadian_system.npz"
BANKS = ["RBC", "TD", "BMO", "BNS", "CIBC", "NBC"]


@st.cache_data(show_spinner=False)
def js(rel: str) -> dict | None:
    p = RES / rel
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data(show_spinner=False)
def csv(rel: str, **kw) -> pd.DataFrame | None:
    p = RES / rel
    return pd.read_csv(p, **kw) if p.exists() else None


@st.cache_data(show_spinner=False)
def npz(rel: str) -> dict[str, np.ndarray] | None:
    p = RES / rel
    if not p.exists():
        return None
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def manifest() -> dict:
    return js("manifest.json") or {}


def headline() -> dict[str, str]:
    """Formatted macros shared with the paper (reports/paper/numbers.tex) - identical numbers on site and in print."""
    h = js("headline_numbers.json")
    return h["formatted"] if h else {}


def headline_raw() -> dict:
    h = js("headline_numbers.json")
    return h["raw"] if h else {}


# --------------------------------------------------------------------------------------------- systems
@st.cache_resource(show_spinner="Loading the reconstructed Canadian system…")
def system(kind: str = "canadian"):
    """FinancialSystem for the interactive pages. kind: 'canadian' | 'demo'."""
    if kind == "demo":
        from systemic_risk.balance_sheets.synthetic import demo_six_bank

        return demo_six_bank()
    try:
        from systemic_risk.balance_sheets.canadian import canadian_system

        return canadian_system()
    except Exception:  # raw data absent: fall back to the exported snapshot of the same object
        return load_snapshot()


def export_snapshot(path: Path = SNAPSHOT) -> Path:
    from systemic_risk.balance_sheets.canadian import canadian_system

    s = canadian_system()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, L=s.L, H=s.H, ext_liab_stable=s.ext_liab_stable, ext_liab_wholesale=s.ext_liab_wholesale,
                        rwa=s.rwa, cet1=s.cet1, names=np.array(s.names), asset_classes=np.array([a.name for a in s.asset_classes]),
                        meta=np.array(json.dumps({"label": s.label, "data_status": s.data_status})))
    return path


def load_snapshot():
    from systemic_risk.balance_sheets.system import DEFAULT_ASSET_CLASSES, FinancialSystem

    with np.load(SNAPSHOT, allow_pickle=False) as z:
        if [a.name for a in DEFAULT_ASSET_CLASSES] != list(z["asset_classes"]):
            raise RuntimeError("snapshot asset classes differ from the current model; re-export the snapshot")
        meta = json.loads(str(z["meta"]))
        return FinancialSystem(names=list(z["names"]), L=z["L"], H=z["H"], ext_liab_stable=z["ext_liab_stable"],
                               ext_liab_wholesale=z["ext_liab_wholesale"], rwa=z["rwa"], cet1=z["cet1"],
                               data_status=meta["data_status"], label=meta["label"] + " (snapshot)")


@st.cache_data(show_spinner=False)
def scenario_presets() -> dict[str, dict]:
    """Mean asset-class log-return shifts of the e07 scenarios (as used in the experiments) + their descriptions."""
    s = js("e07_scenarios/summary.json")
    if not s:
        return {}
    desc = {r["scenario"]: (r.get("description", ""), r.get("kind", "")) for r in s["table"]}
    out = {}
    for name, dec in s["decomposition"].items():
        out[name] = {"shift": dec["total"], "vol_mult": dec.get("vol_mult", 1.0), "engine_overrides": dec.get("engine_overrides", {}),
                     "description": desc.get(name, ("", ""))[0], "kind": desc.get(name, ("", ""))[1]}
    return out


def file_info(rel: str) -> dict | None:
    p = ROOT / rel
    if not p.exists():
        return None
    import datetime as dt

    return {"path": p, "bytes": p.stat().st_size, "modified": dt.datetime.fromtimestamp(p.stat().st_mtime)}


@st.cache_data(show_spinner=False)
def file_bytes(rel: str) -> bytes:
    return (ROOT / rel).read_bytes()


def results_newest_mtime() -> float:
    return max((p.stat().st_mtime for p in RES.glob("e*/summary.json")), default=0.0)


# --------------------------------------------------------------------------------------------- live illustration
QUICK_MC_SIZES = (1_000, 2_000, 5_000, 10_000)  # UI cap: about 0.1 s and < 50 MB at the largest size


@st.cache_data(show_spinner="Running the illustrative Monte Carlo…", max_entries=24)
def quick_monte_carlo(dist: str, n: int, seed: int) -> dict:
    """Small live Monte Carlo on the Canadian system with the research calibration (ILLUSTRATIVE).

    Uses exactly the e04 ingredients: the standard config, the saved calibration
    (results/calibration/shock_model_estimates.json), the volatility match to the system, the research engine
    configuration and crisis definition. With n = 20,000 and the research seed it reproduces the stored e04
    numbers exactly (tests/test_deployment.py); the UI only offers QUICK_MC_SIZES.
    """
    from systemic_risk.config import load_config
    from systemic_risk.fire_sales.engine import EngineConfig
    from systemic_risk.risk_metrics.measures import CrisisDefinition, cvar, cvar_se, var
    from systemic_risk.simulation.montecarlo import simulate
    from systemic_risk.stochastic.calibration import build_shock_model, match_asset_vol

    if dist not in ("gaussian", "student_t"):
        raise ValueError("dist must be 'gaussian' or 'student_t'")
    cfg = load_config("standard")
    est = js("calibration/shock_model_estimates.json")
    if est is None:
        raise FileNotFoundError("results/calibration/shock_model_estimates.json")
    s = system("canadian")
    sh = cfg["shock"]
    model = build_shock_model(est, dist=dist, nu=sh["nu"], regime_prob=sh["regime_prob"],
                              regime_vol_mult=sh["regime_vol_mult"], regime_corr_shift=sh["regime_corr_shift"],
                              horizon=sh["horizon"])
    model, _ = match_asset_vol(model, s, est)
    r, diag = simulate(s, model, int(n), seed=int(seed), cfg=EngineConfig(**cfg["engine"]), n_jobs=1)
    loss = r.systemic_loss
    crisis = CrisisDefinition(**cfg["crisis"]).indicator(r, s.total_assets)
    out = {"n": int(n), "seed": int(seed), "dist": dist, "runtime_s": float(diag["runtime_s"]),
           "expected_loss": float(loss.mean()), "expected_loss_se": float(loss.std(ddof=1) / np.sqrt(len(loss))),
           "crisis_prob": float(crisis.mean()), "prob_any_default": float((r.n_defaults > 0).mean()),
           "losses": loss.astype(np.float32)}
    for a in (0.95, 0.99):
        out[f"VaR_{a}"] = var(loss, a)
        out[f"ES_{a}"] = cvar(loss, a)
        out[f"ES_{a}_se"] = cvar_se(loss, a)
        out[f"tail_obs_{a}"] = int(round((1 - a) * len(loss)))
    return out
