"""Headless smoke test of every dashboard page (streamlit.testing.AppTest), driven through the router.

    python scripts/smoke_dashboard.py

Runs dashboard/app.py, switches to each page in dashboard/views/ and reports exceptions, errors and warnings shown
on the page, plus counts of charts, tables and KPI cards. Also presses "Run contagion" on the simulator with a
stress preset. Exit code 1 if any page fails.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "dashboard" / "app.py")
views = sorted(p.stem for p in (ROOT / "dashboard" / "views").glob("*.py"))
failed = 0


def report(name: str, at: AppTest, dt: float) -> None:
    global failed
    exc = [e.value for e in at.exception]
    err = [e.value for e in at.error]
    warn = [w.value for w in at.warning]
    status = "FAIL" if exc or err else "ok"
    failed += status == "FAIL"
    print(f"{status:4s} {name:34s} {dt:5.1f}s charts={len(at.get('plotly_chart'))} tables={len(at.dataframe)} "
          f"metrics={len(at.metric)} warnings={len(warn)}")
    for m in exc + err + warn:
        print("     ", str(m)[:300])


at = AppTest.from_file(APP, default_timeout=300)
for v in views:
    t = time.perf_counter()
    at.switch_page(f"views/{v}.py")
    at.run()
    report(v, at, time.perf_counter() - t)

# interaction: simulator with a hypothetical stress preset
t = time.perf_counter()
at.switch_page("views/contagion_simulator.py")
at.run()
at.selectbox(key="preset").select("liquidity_crisis").run()
next(b for b in at.button if "Run contagion" in b.label).click().run()
report("contagion_simulator [run preset]", at, time.perf_counter() - t)
sys.exit(1 if failed else 0)
