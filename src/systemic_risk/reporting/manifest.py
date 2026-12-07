"""Experiment manifest: links every published figure / table to data, code and configuration."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from systemic_risk.config import PROJECT_ROOT, RESULTS_DIR, environment_info
from systemic_risk.data.provenance import all_records


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if not np.isfinite(f) else f
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.DataFrame):
        return to_jsonable(o.reset_index().to_dict(orient="records"))
    if isinstance(o, pd.Series):
        return to_jsonable(o.to_dict())
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    return o


class Manifest:
    def __init__(self, mode: str, config: dict, out_dir: Path = RESULTS_DIR):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.out_dir / "manifest.json"
        old = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.data = {
            "mode": mode,
            "started_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "environment": environment_info(),
            "config": config,
            "data_provenance": [{k: r[k] for k in ("source", "url", "retrieved_utc", "sha256", "n_bytes")} for r in all_records()],
            "experiments": old.get("experiments", {}) if old.get("mode") == mode else {},
        }
        self._t = {}

    def start(self, name: str) -> None:
        self._t[name] = time.perf_counter()

    def record(self, name: str, outputs: list, params: dict | None = None, seed: int | None = None, notes: str = "") -> None:
        self.data["experiments"][name] = {
            "completed_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "runtime_s": round(time.perf_counter() - self._t.get(name, time.perf_counter()), 2),
            "seed": seed,
            "params": to_jsonable(params or {}),
            "outputs": [str(Path(p).relative_to(PROJECT_ROOT)) if Path(p).is_absolute() else str(p) for p in outputs],
            "notes": notes,
        }
        self.save()

    def save(self) -> None:
        self.path.write_text(json.dumps(to_jsonable(self.data), indent=2))


def write_json(obj, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(obj), indent=2))
    return path
