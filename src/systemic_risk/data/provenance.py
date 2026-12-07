"""Cached downloads with provenance metadata.

Every raw file fetched by the pipeline gets a sidecar JSON record in
``data/metadata/provenance/`` containing the URL, retrieval timestamp (UTC),
byte size, SHA-256 checksum and the classification of the data
(observed / estimated / calibrated / synthetic). The provenance log is the
basis of the experiment manifest (Appendix A of the research brief).
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import requests

from systemic_risk.config import METADATA_DIR, PROJECT_ROOT, RAW_DIR, get_logger

log = get_logger(__name__)
PROV_DIR = METADATA_DIR / "provenance"
PROV_DIR.mkdir(parents=True, exist_ok=True)
USER_AGENT = "systemic-risk-research/0.1 (open-source academic research client)"

DATA_CLASSES = (
    "observed",  # published empirical data, not transformed beyond units
    "reconstructed",  # network exposures inferred from aggregate constraints
    "estimated",  # statistically estimated parameters
    "calibrated",  # documented modelling assumptions
    "synthetic",  # generated experimental data
    "hypothetical",  # hypothetical scenario inputs or outputs
)


@dataclass
class ProvenanceRecord:
    source: str
    url: str
    local_path: str
    retrieved_utc: str
    sha256: str
    n_bytes: int
    data_class: str = "observed"
    description: str = ""
    licence_note: str = ""
    extra: dict = field(default_factory=dict)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(chunk):
            h.update(b)
    return h.hexdigest()


def _record_path(local: Path) -> Path:
    rel = local.relative_to(RAW_DIR) if local.is_relative_to(RAW_DIR) else Path(local.name)
    return PROV_DIR / (str(rel).replace("/", "__") + ".json")


def portable_path(local: Path) -> str:
    """Path relative to the project root when possible (records must not leak the user's home directory)."""
    local = Path(local)
    return str(local.relative_to(PROJECT_ROOT)) if local.is_absolute() and local.is_relative_to(PROJECT_ROOT) else str(local)


def write_record(rec: ProvenanceRecord) -> None:
    local = Path(rec.local_path)
    if not local.is_absolute():
        local = PROJECT_ROOT / local
    rec.local_path = portable_path(local)
    with open(_record_path(local), "w") as fh:
        json.dump(asdict(rec), fh, indent=2)


def read_record(local: Path) -> ProvenanceRecord | None:
    p = _record_path(local)
    if not p.exists():
        return None
    return ProvenanceRecord(**json.loads(p.read_text()))


def fetch(
    url: str,
    local: Path,
    *,
    source: str,
    description: str = "",
    licence_note: str = "",
    max_age_days: float | None = 30.0,
    method: str = "GET",
    json_body: object | None = None,
    timeout: float = 600.0,
    retries: int = 3,
    headers: dict | None = None,
) -> Path:
    """Download ``url`` to ``local`` unless a fresh cached copy exists.

    Parameters
    ----------
    max_age_days:
        Re-download when the cached copy is older than this. ``None`` never refreshes.
    """
    local = Path(local)
    local.parent.mkdir(parents=True, exist_ok=True)
    rec = read_record(local)
    if local.exists() and rec is not None:
        age = (datetime.now(UTC) - datetime.fromisoformat(rec.retrieved_utc)).days
        if max_age_days is None or age <= max_age_days:
            log.debug("cache hit %s (age %sd)", local.name, age)
            return local
    hdrs = {"User-Agent": USER_AGENT}
    hdrs.update(headers or {})
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            log.info("downloading %s -> %s (attempt %d)", url[:120], local.name, attempt)
            tmp = local.with_suffix(local.suffix + ".part")
            with requests.request(method, url, json=json_body, headers=hdrs, timeout=timeout, stream=True) as r:
                r.raise_for_status()
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            tmp.replace(local)
            break
        except Exception as e:  # network errors are retried, then re-raised
            last_err = e
            time.sleep(2 * attempt)
    else:
        raise RuntimeError(f"failed to download {url}: {last_err}")
    write_record(
        ProvenanceRecord(
            source=source,
            url=url,
            local_path=str(local),
            retrieved_utc=datetime.now(UTC).isoformat(timespec="seconds"),
            sha256=sha256_file(local),
            n_bytes=local.stat().st_size,
            description=description,
            licence_note=licence_note,
        )
    )
    return local


def all_records() -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(PROV_DIR.glob("*.json"))]
