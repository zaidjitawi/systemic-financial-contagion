"""Capture screenshots of the running dashboard with headless Chrome (DevTools protocol).

    .venv/bin/python -m streamlit run dashboard/app.py --server.headless true --server.port 8599 &
    .venv/bin/python scripts/dashboard_screenshots.py --port 8599 [--only overview,monte_carlo]

Writes documentation/screenshots/*.png. Uses the `websockets` package (installed with Streamlit) to speak CDP.
Pages show genuine pre-computed results; the only interactions are clicks on tabs or buttons (listed below),
e.g. pressing "Run contagion" with the default shock. Nothing is mocked.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import websockets

ROOT = Path(__file__).resolve().parents[1]
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
# name -> (url path, list of (kind, text) clicks executed in order, viewport height)
SHOTS = {
    "01_overview": ("", [], 1500),
    "02_guided_tour": ("guided_tour", [("button", "Next →"), ("button", "Next →"), ("button", "Next →")], 1100),
    "03_bank_inspector": ("data_balance_sheets", [], 1450),
    "04_network": ("network_spectral", [], 1250),
    "05_spectral_stability": ("network_spectral", [("tab", "Spectral stability")], 1300),
    "06_exposure_heatmap": ("network_spectral", [("tab", "Exposure & overlap heatmaps")], 1100),
    "07_contagion_cascade": ("contagion_simulator", [], 1500),
    "08_monte_carlo": ("monte_carlo", [], 1250),
    "08b_live_monte_carlo": ("monte_carlo", [("tab", "Run a small sample (illustrative)"), ("button", "Run sample")], 1500),
    "09_stress_testing": ("stress_testing", [], 1250),
    "10_capital_frontier": ("capital_allocation", [("tab", "Efficient frontiers")], 1500),
    "11_blend_robustness": ("capital_allocation", [("tab", "Robustness of the blend (new samples)")], 1600),
    "12_validation_scorecard": ("validation_audit", [], 1250),
    "13_methodology": ("methodology", [], 1250),
    "14_reports": ("reports", [], 1000),
}

CLICK_JS = """
(() => {{
  const kind = {kind!r}, text = {text!r};
  const sel = kind === 'tab' ? '[role="tab"]' : 'button';
  const el = [...document.querySelectorAll(sel)].find(e => e.innerText.trim() === text || e.innerText.includes(text));
  if (el) {{ el.click(); return true; }}
  return false;
}})()
"""


async def capture(ws_url: str, url: str, out: Path, wait: float, width: int, height: int, clicks: list,
                  mobile: bool = False) -> None:
    async with websockets.connect(ws_url, max_size=200 * 1024 * 1024) as ws:
        msg_id = 0

        async def call(method, **params):
            nonlocal msg_id
            msg_id += 1
            await ws.send(json.dumps({"id": msg_id, "method": method, "params": params}))
            while True:
                reply = json.loads(await ws.recv())
                if reply.get("id") == msg_id:
                    return reply.get("result", {})

        await call("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=2 if mobile else 1,
                   mobile=mobile)
        await call("Page.enable")
        await call("Page.navigate", url=url)
        await asyncio.sleep(wait)  # real time: let the Streamlit websocket render the page
        for kind, text in clicks:
            res = await call("Runtime.evaluate", expression=CLICK_JS.format(kind=kind, text=text), returnByValue=True)
            if not res.get("result", {}).get("value"):
                print(f"   warning: could not click {kind} '{text}'")
            await asyncio.sleep(4.0)
        await call("Runtime.evaluate", expression="document.querySelectorAll('[data-testid=\"stMain\"], section.main, "
                   "[data-testid=\"stAppViewContainer\"]').forEach(e => e.scrollTo(0, 0)); window.scrollTo(0, 0)")
        await asyncio.sleep(1.0)
        res = await call("Page.captureScreenshot", format="png", captureBeyondViewport=False)
        out.write_bytes(base64.b64decode(res["data"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8599)
    ap.add_argument("--wait", type=float, default=10.0)
    ap.add_argument("--width", type=int, default=1440)
    ap.add_argument("--only", default="", help="comma-separated shot names (prefix match)")
    ap.add_argument("--outdir", type=Path, default=ROOT / "documentation" / "screenshots")
    ap.add_argument("--mobile", action="store_true", help="phone emulation (use with --width 390)")
    args = ap.parse_args()
    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    only = [s for s in args.only.split(",") if s]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as prof:
        chrome = subprocess.Popen([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--remote-debugging-port=9333",
                                   f"--user-data-dir={prof}", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(50):
                try:
                    tabs = json.loads(urllib.request.urlopen("http://127.0.0.1:9333/json").read())
                    break
                except OSError:
                    time.sleep(0.2)
            ws_url = next(t["webSocketDebuggerUrl"] for t in tabs if t.get("type") == "page")
            for name, (path, clicks, height) in SHOTS.items():
                if only and not any(name.startswith(o) or o in name for o in only):
                    continue
                out = outdir / f"{name}.png"
                t0 = time.perf_counter()
                asyncio.run(capture(ws_url, f"http://localhost:{args.port}/{path}", out, args.wait, args.width, height, clicks,
                                    args.mobile))
                print("wrote", out, f"({time.perf_counter() - t0:.1f} s incl. {args.wait:g} s settle wait)")
        finally:
            chrome.terminate()
            chrome.wait(timeout=10)


if __name__ == "__main__":
    main()
