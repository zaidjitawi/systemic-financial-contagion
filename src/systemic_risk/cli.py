"""Command-line interface: ``sysrisk --help``.

Every command is a thin wrapper around library functions; heavy results are
written to ``results/`` and ``figures/`` exactly as by ``scripts/run_experiments.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import typer

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="Systemic financial contagion research engine (independent research; not affiliated with any bank or regulator).")
data_app = typer.Typer(no_args_is_help=True, help="Download, process and validate public data.")
app.add_typer(data_app, name="data")


def _echo_json(obj) -> None:
    from systemic_risk.reporting.manifest import to_jsonable

    typer.echo(json.dumps(to_jsonable(obj), indent=2))


def _system(source: str, date: str | None, theta: float):
    if source == "canada":
        from systemic_risk.balance_sheets.canadian import canadian_system

        return canadian_system(date=date, theta=theta)
    if source == "demo":
        from systemic_risk.balance_sheets.synthetic import demo_six_bank

        return demo_six_bank()
    raise typer.BadParameter("source must be 'canada' or 'demo'")


# ----------------------------------------------------------------------------- data
@data_app.command("download")
def data_download(max_age_days: float = typer.Option(30, help="Re-use cached files younger than this.")):
    """Download OSFI returns and market/macro series (cached, SHA-256 provenance)."""
    from systemic_risk.data import market, osfi

    osfi.download(max_age_days=max_age_days)
    market.download_all(max_age_days=max_age_days)
    typer.echo("Downloaded. Provenance records: data/metadata/provenance/")


@data_app.command("process")
def data_process():
    """Build processed parquet panels from raw files."""
    from systemic_risk.data import market, osfi

    out = osfi.process()
    market.build_macro_panel()
    typer.echo({k: v.shape for k, v in out.items()})


@data_app.command("validate")
def data_validate():
    """Accounting checks on the processed OSFI balance-sheet panel."""
    import pandas as pd

    from systemic_risk.data import osfi

    bs = pd.read_parquet(osfi.PROCESSED_DIR / "osfi_balance_sheet_monthly.parquet")
    chk = osfi.validate(bs[bs.bank.isin(osfi.BIG_SIX)])
    ok_cols = [c for c in chk.columns if c.endswith("_ok")]
    typer.echo(chk[ok_cols].all().to_string())
    if not chk[ok_cols].all().all():
        raise typer.Exit(code=1)


# ----------------------------------------------------------------------------- analysis
@app.command()
def system(source: str = "canada", date: str | None = None, theta: float = 0.25):
    """Print the balance-sheet summary of the Canadian (reconstructed) or demo system."""
    s = _system(source, date, theta)
    s.validate()
    typer.echo(s.summary().round(2).to_string())
    _echo_json(s.data_status)


@app.command()
def synthetic(n: int = 20, seed: int = 0, topology: str = "core_periphery", out: Path = Path("results/synthetic_system.json")):
    """Generate a synthetic system with exact interbank marginals on a given topology."""
    from systemic_risk.balance_sheets.synthetic import random_balance_sheets, system_from_marginals
    from systemic_risk.networks.topologies import matched_network
    from systemic_risk.reporting.manifest import write_json

    rng = np.random.default_rng(seed)
    m = random_balance_sheets(n, rng)
    L, info = matched_network(topology, m["ib_liabilities"], m["ib_assets"], rng)
    s = system_from_marginals(m, L)
    s.validate()
    write_json({"names": s.names, "L": L, "equity": s.equity, "total_assets": s.total_assets, "info": info,
                "data_status": "SYNTHETIC"}, out)
    typer.echo(f"wrote {out}")


@app.command()
def reconstruct(method: str = typer.Option("maxent", help="maxent | minimum_density"), theta: float = 0.25):
    """Reconstruct the Canadian interbank matrix from published marginals."""
    from systemic_risk.balance_sheets.canadian import canadian_system
    from systemic_risk.reconstruction.maxent import max_entropy, minimum_density

    s = canadian_system(theta=theta)
    r, c = s.L.sum(1), s.L.sum(0)
    res = max_entropy(r, c) if method == "maxent" else minimum_density(r, c, np.random.default_rng(0))
    import pandas as pd

    typer.echo("RECONSTRUCTED (not observed) interbank matrix, CAD bn, L[i,j] = i owes j")
    typer.echo(pd.DataFrame(res.L, index=s.names, columns=s.names).round(2).to_string())


@app.command()
def metrics(source: str = "canada"):
    """Network and spectral metrics (Perron root of M[i,j] = L[j,i]/E[i])."""
    from systemic_risk.networks.metrics import node_metrics, system_metrics
    from systemic_risk.spectral.stability import spectral_report

    s = _system(source, None, 0.25)
    typer.echo(node_metrics(s.L, s.names, s.total_assets, s.equity).round(4).to_string())
    typer.echo(spectral_report(s.L, s.equity, s.names).round(5).to_string())
    _echo_json({"system": system_metrics(s.L), "data_status": s.data_status})


@app.command()
def clearing(source: str = "demo", shock: float = typer.Option(0.0, help="Proportional shock to external assets.")):
    """Eisenberg-Noe clearing (default-set algorithm), cross-checked with Picard and LP."""
    from systemic_risk.clearing.eisenberg_noe import clear, clear_lp, clear_picard, relative_liabilities

    s = _system(source, None, 0.25)
    x = s.external_assets * (1 - shock)
    Pi = relative_liabilities(s.L, s.p_bar)
    a = clear(x, Pi, s.p_bar)
    b = clear_picard(x, Pi, s.p_bar)
    c = clear_lp(x, Pi, s.p_bar)
    _echo_json({"p_default_set": a.p, "p_picard": b.p, "p_lp": c.p, "defaulted": a.default,
                "max_abs_diff": float(max(np.abs(a.p - b.p).max(), np.abs(a.p - c.p).max()))})


def _ctx(mode: str = "standard"):
    from systemic_risk.config import load_config
    from systemic_risk.reporting.experiments import Ctx

    return Ctx(mode, load_config(mode))


@app.command()
def stress(scenario: str = "severe_recession", S: int = 20000, dist: str = "student_t", seed: int | None = None):
    """Monte Carlo stress test of the Canadian system under a named macro scenario (HYPOTHETICAL, not a forecast)."""
    from systemic_risk.econometrics.scenarios import SCENARIOS
    from systemic_risk.risk_metrics.measures import summarize
    from systemic_risk.simulation.montecarlo import simulate

    if scenario not in SCENARIOS:
        raise typer.BadParameter(f"unknown scenario; choose from {sorted(SCENARIOS)}")
    ctx = _ctx()
    s = ctx.system
    model, eng, dec = ctx.scenario_model(scenario, dist)
    res, _ = simulate(s, model, S, seed=ctx.seed if seed is None else seed, cfg=eng)
    _echo_json({"scenario": scenario, "dist": dist, "S": S, "summary": summarize(res, s.total_assets, s.names, ctx.crisis),
                "status": "HYPOTHETICAL stress scenario on reconstructed interbank exposures - not a forecast"})


@app.command()
def montecarlo(S: int = 10000, dist: str = "gaussian", seed: int | None = None):
    """Unconditional one-year Monte Carlo (calibrated shocks) with risk metrics."""
    from systemic_risk.risk_metrics.measures import summarize
    from systemic_risk.simulation.montecarlo import simulate

    ctx = _ctx()
    s = ctx.system
    res, diag = simulate(s, ctx.model(dist), S, seed=ctx.seed if seed is None else seed, cfg=ctx.engine_cfg)
    _echo_json({"summary": summarize(res, s.total_assets, s.names, ctx.crisis), "diagnostics": diag})


@app.command()
def run(mode: str = typer.Option("standard", help="fast | standard | full"),
        only: list[str] = typer.Option(None, help="Run only these experiments (repeatable).")):
    """Run the experiment pipeline (results/, figures/, results/manifest.json)."""
    from systemic_risk.reporting.experiments import run as run_all

    run_all(mode, only or None)


@app.command()
def optimize(mode: str = "standard"):
    """Robust CVaR capital allocation + held-out evaluation (experiment e12)."""
    run(mode=mode, only=["e12_optimization"])


@app.command()
def validate(mode: str = "standard"):
    """Historical validation, ablations and sensitivity analysis (e08, e10, e11)."""
    run(mode=mode, only=["e08_historical", "e10_ablation", "e11_sensitivity"])


@app.command()
def audit(mode: str = "standard"):
    """Methodological audit of the headline results (experiment e18; METHODOLOGY.md section 14)."""
    run(mode=mode, only=["e18_audit"])


@app.command()
def figures(mode: str = "standard", only: list[str] = typer.Option(None, help="Experiments whose figures to regenerate.")):
    """Regenerate figures. Figures are produced by the experiments themselves (so every figure is tied to the
    results it shows); this re-runs the requested experiments (default: all) and lists the figure files."""
    from systemic_risk.config import FIGURES_DIR

    run(mode=mode, only=only)
    for f in sorted(FIGURES_DIR.glob("f*.png")):
        typer.echo(f.name)


@app.command()
def report(compile_pdf: bool = typer.Option(True, help="Compile LaTeX with tectonic if it is installed.")):
    """Rebuild generated numbers/tables, the slide deck and (optionally) the paper and consulting PDFs from results/."""
    import shutil
    import subprocess
    import sys

    from systemic_risk.config import PROJECT_ROOT

    for script in ("build_numbers.py", "build_slides.py"):
        subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / script)], check=True, cwd=PROJECT_ROOT)
    if compile_pdf:
        tect = shutil.which("tectonic")
        if tect is None:
            typer.echo("tectonic not found: LaTeX sources are up to date; compile reports/paper/main.tex manually.")
            return
        for d, tex in (
            ("reports/paper", "main.tex"),
            ("reports/consulting", "report.tex"),
            ("reports/executive_summary", "executive_summary.tex"),
        ):
            subprocess.run([tect, "-X", "compile", tex], check=True, cwd=PROJECT_ROOT / d)


@app.command()
def dashboard():
    """Launch the Streamlit dashboard (reads pre-computed results)."""
    import subprocess
    import sys

    from systemic_risk.config import PROJECT_ROOT

    subprocess.run([sys.executable, "-m", "streamlit", "run", str(PROJECT_ROOT / "dashboard" / "app.py")], check=False)


if __name__ == "__main__":
    app()
