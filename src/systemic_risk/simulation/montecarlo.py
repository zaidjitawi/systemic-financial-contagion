"""Monte Carlo systemic risk engine.

Pipeline per scenario (brief §15): select network -> correlated shocks ->
revalue external assets -> clearing + fire sales + funding runs (joint
engine) -> losses, defaults, breaches, cascade duration, channels.

Reproducibility: scenario shocks are generated batch-by-batch from
independent child streams of ``np.random.SeedSequence(seed)``; batch b always
uses child b, so results are identical whether batches run serially or in a
process pool, and identical for any ``n_jobs``.

Common random numbers (CRN): :func:`sample_shocks` materialises the shocks so
that competing capital allocations / policies are evaluated on IDENTICAL
scenarios, which removes sampling noise from pairwise comparisons.
"""

from __future__ import annotations

import atexit
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, fields

import numpy as np
import pandas as pd

from systemic_risk.balance_sheets.system import FinancialSystem
from systemic_risk.fire_sales.engine import EngineConfig, EngineResult, run_contagion
from systemic_risk.risk_metrics.measures import cvar, var
from systemic_risk.stochastic.processes import ShockModel


@dataclass
class ShockSample:
    G: np.ndarray  # (S, K) class multipliers
    B: np.ndarray  # (S, n) bank multipliers
    seed: int

    @property
    def S(self) -> int:
        return len(self.G)

    def subset(self, idx) -> ShockSample:
        return ShockSample(self.G[idx], self.B[idx], self.seed)


def sample_shocks(model: ShockModel, S: int, seed: int, classes: list[str], batch: int = 20_000) -> ShockSample:
    ss = np.random.SeedSequence(seed)
    nb = int(np.ceil(S / batch))
    children = ss.spawn(nb)
    Gs, Bs = [], []
    for b in range(nb):
        m = min(batch, S - b * batch)
        G, B = model.sample(m, np.random.default_rng(children[b]), classes)
        Gs.append(G)
        Bs.append(B)
    return ShockSample(np.vstack(Gs), np.vstack(Bs), seed)


def concat_results(parts: list[EngineResult]) -> EngineResult:
    kw = {}
    for f in fields(EngineResult):
        if f.name == "path":
            kw["path"] = {}
            continue
        kw[f.name] = np.concatenate([getattr(p, f.name) for p in parts], axis=0)
    return EngineResult(**kw)


_POOL: ProcessPoolExecutor | None = None
_POOL_SIZE = 0
MIN_CHUNK = 250  # below this, process overhead outweighs the gain


def default_jobs() -> int:
    """Worker processes for :func:`evaluate`: env SYSRISK_JOBS (default 1 = serial)."""
    return max(1, int(os.environ.get("SYSRISK_JOBS", "1")))


def _get_pool(n_jobs: int) -> ProcessPoolExecutor:
    global _POOL, _POOL_SIZE
    if _POOL is None or _POOL_SIZE != n_jobs:
        if _POOL is not None:
            _POOL.shutdown(wait=False, cancel_futures=True)
        # one BLAS thread per worker: avoids oversubscription (n_jobs x BLAS threads)
        for var_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ.setdefault(var_, "1")
        _POOL = ProcessPoolExecutor(max_workers=n_jobs, mp_context=mp.get_context("spawn"))
        _POOL_SIZE = n_jobs
        atexit.register(_POOL.shutdown, wait=False, cancel_futures=True)
    return _POOL


def _eval_chunk(args):
    system, G, B, cfg, L = args
    return run_contagion(system, G, B, cfg, L=L)


def evaluate(system: FinancialSystem, shocks: ShockSample, cfg: EngineConfig | None = None, L: np.ndarray | None = None,
             batch: int = 20_000, n_jobs: int | None = None) -> EngineResult:
    """Run the contagion engine on pre-sampled shocks (CRN).

    Scenarios are independent in the engine (convergence is tracked per scenario),
    so splitting them into chunks - serially or across a process pool - gives
    results identical to a single call (verified in tests/test_performance_equivalence.py).
    """
    n_jobs = default_jobs() if n_jobs is None else max(1, n_jobs)
    S = shocks.S
    if n_jobs > 1 and S >= 2 * MIN_CHUNK:
        k = int(min(n_jobs * 2, max(1, S // MIN_CHUNK)))
        edges = np.linspace(0, S, k + 1).astype(int)
        jobs = [(system, shocks.G[a:b], shocks.B[a:b], cfg, L) for a, b in zip(edges[:-1], edges[1:], strict=True) if b > a]
        parts = list(_get_pool(n_jobs).map(_eval_chunk, jobs))
        return concat_results(parts)
    parts = []
    for s0 in range(0, S, batch):
        sl = slice(s0, s0 + batch)
        parts.append(run_contagion(system, shocks.G[sl], shocks.B[sl], cfg, L=L))
    return parts[0] if len(parts) == 1 else concat_results(parts)


def _worker(args):
    system, model, m, child, cfg, L = args
    G, B = model.sample(m, np.random.default_rng(child), [a.name for a in system.asset_classes])
    return run_contagion(system, G, B, cfg, L=L)


def simulate(system: FinancialSystem, model: ShockModel, S: int, seed: int = 0, cfg: EngineConfig | None = None,
             L: np.ndarray | None = None, batch: int = 20_000, n_jobs: int = 1) -> tuple[EngineResult, dict]:
    """Simulate S scenarios. Returns (result, diagnostics incl. runtime)."""
    t0 = time.perf_counter()
    nb = int(np.ceil(S / batch))
    children = np.random.SeedSequence(seed).spawn(nb)
    jobs = [(system, model, min(batch, S - b * batch), children[b], cfg, L) for b in range(nb)]
    if n_jobs > 1 and nb > 1:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            parts = list(ex.map(_worker, jobs))
    else:
        parts = [_worker(j) for j in jobs]
    res = parts[0] if len(parts) == 1 else concat_results(parts)
    diag = {"S": S, "seed": seed, "batches": nb, "n_jobs": n_jobs, "runtime_s": time.perf_counter() - t0,
            "nonconverged": int((~res.converged).sum()), "max_rounds_used": int(res.rounds.max())}
    return res, diag


def simulate_ensemble(system: FinancialSystem, networks: list[np.ndarray], shocks: ShockSample,
                      cfg: EngineConfig | None = None) -> list[EngineResult]:
    """Same shocks (CRN) across every network member -> isolates reconstruction uncertainty."""
    return [evaluate(system, shocks, cfg, L=L) for L in networks]


def convergence_table(losses: np.ndarray, alphas=(0.95, 0.99), checkpoints=None) -> pd.DataFrame:
    """Running estimates of mean, VaR and CVaR as the number of scenarios grows."""
    N = len(losses)
    checkpoints = checkpoints or sorted({int(x) for x in np.unique(np.geomspace(500, N, 12).astype(int))} | {N})
    rows = []
    for k in checkpoints:
        x = losses[:k]
        r = {"N": k, "mean": float(x.mean()), "mean_se": float(x.std(ddof=1) / np.sqrt(k))}
        for a in alphas:
            r[f"VaR_{a}"] = var(x, a)
            r[f"CVaR_{a}"] = cvar(x, a)
        rows.append(r)
    return pd.DataFrame(rows)


def benchmark(system: FinancialSystem, model: ShockModel, sizes=(1_000, 10_000, 100_000), cfg: EngineConfig | None = None,
              n_jobs: int = 1) -> pd.DataFrame:
    rows = []
    for S in sizes:
        _, d = simulate(system, model, S, seed=123, cfg=cfg, n_jobs=n_jobs)
        rows.append({"scenarios": S, "n_banks": system.n, "runtime_s": d["runtime_s"],
                     "scenarios_per_s": S / d["runtime_s"], "n_jobs": n_jobs, "nonconverged": d["nonconverged"]})
    return pd.DataFrame(rows)
