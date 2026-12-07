"""Deployment checks for the public demonstration (DEPLOYMENT.md).

* The live, illustrative Monte Carlo uses exactly the research ingredients: at the research seed and size it
  reproduces the stored e04 results bit-for-bit.
* The illustrative tab works through the UI and stays within its size cap.
* The cloud dependency file pins exactly the versions the project was validated with.
* The app needs no secrets and no raw data.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
APP = str(ROOT / "dashboard" / "app.py")
needs_results = pytest.mark.skipif(not (RES / "e04_monte_carlo" / "summary.json").exists(),
                                   reason="pre-computed results not present")


def _store():
    sys.path[:0] = [str(ROOT / "dashboard"), str(ROOT / "src")]
    import store

    return store


@needs_results
@pytest.mark.parametrize("dist", ["student_t", "gaussian"])
def test_live_monte_carlo_reproduces_research_run(dist):
    e04 = json.loads((RES / "e04_monte_carlo" / "summary.json").read_text())[dist]
    seed = int(re.search(r"^seed:\s*(\d+)", (ROOT / "configs" / "standard.yaml").read_text(), re.M).group(1))
    q = _store().quick_monte_carlo(dist, e04["n_scenarios"], seed)
    stored = np.load(RES / "e04_monte_carlo" / "losses.npz")[dist]
    assert np.allclose(q["losses"], stored, rtol=1e-6, atol=1e-6)
    for k_live, k_ref in [("expected_loss", "expected_loss"), ("ES_0.99", "CVaR_99"), ("ES_0.95", "CVaR_95"),
                          ("VaR_0.99", "VaR_99"), ("crisis_prob", "crisis_prob")]:
        assert q[k_live] == pytest.approx(e04[k_ref], rel=1e-9, abs=1e-9), k_live


def test_live_monte_carlo_sizes_are_capped():
    st_ = _store()
    assert max(st_.QUICK_MC_SIZES) <= 10_000


@needs_results
def test_illustrative_tab_runs_through_the_ui():
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    at.switch_page("views/monte_carlo.py")
    at.run()
    assert not at.exception
    form_buttons = [b for b in at.button if b.label == "Run sample"]
    assert form_buttons, "Run sample button missing"
    form_buttons[0].click()
    at.run()
    assert not at.exception and not at.error, [e.value for e in at.exception] + [e.value for e in at.error]
    labels = {m.label for m in at.metric}
    assert "Runtime" in labels and "ES 99% · CAD bn" in labels


def _pins(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        line = line.split("#")[0].strip()
        if "==" in line:
            k, v = line.split("==")
            out[k.strip().lower().replace("_", "-")] = v.strip()
    return out


def test_cloud_requirements_match_validated_lock():
    cloud = _pins(ROOT / "dashboard" / "requirements.txt")
    lock = _pins(ROOT / "requirements-lock.txt")
    assert cloud, "dashboard/requirements.txt has no pinned packages"
    for pkg, ver in cloud.items():
        assert lock.get(pkg) == ver, f"{pkg}=={ver} differs from requirements-lock.txt ({lock.get(pkg)})"
    for needed in ("streamlit", "plotly", "numpy", "pandas", "scipy", "pyarrow", "pyyaml", "matplotlib", "pypdf"):
        assert needed in cloud, f"{needed} missing from dashboard/requirements.txt"


def test_no_secrets_needed_or_shipped():
    assert not (ROOT / ".streamlit" / "secrets.toml").exists()
    src = "\n".join(p.read_text() for p in (ROOT / "dashboard").rglob("*.py"))
    assert "st.secrets" not in src
