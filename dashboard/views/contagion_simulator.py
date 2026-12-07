"""Interactive contagion simulator: user-chosen hypothetical shock, validated engine, animated cascade replay."""

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import charts as C  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import store as S  # noqa: E402
import streamlit as st  # noqa: E402
import ui  # noqa: E402

from systemic_risk.fire_sales.engine import EngineConfig, run_contagion  # noqa: E402

ui.page("Contagion simulator",
        "Apply a hypothetical shock and watch the validated engine clear it: Eisenberg–Noe payments with Rogers–Veraart "
        "default costs, fire sales with price impact, deleveraging and wholesale runs. One deterministic scenario; not a "
        "probability statement.",
        ["ILLUSTRATIVE", "HYPOTHETICAL", "RECONSTRUCTED", "CALIBRATED", "SIMULATED"], eyebrow="Contagion & risk")
ui.illustrative_note("One deterministic scenario that you choose. On first visit the page replays the severe-recession "
                     "mean shift (a single deterministic run, about 0.3 s).")

SYSTEMS = {"Canadian Big Six (reconstructed exposures)": "canadian", "Six-bank demo system (synthetic)": "demo"}
base = EngineConfig()
presets = S.scenario_presets()


@st.cache_data(show_spinner=False, max_entries=64)
def simulate(kind: str, shocks: tuple, idio: str, idio_size: float, impact: float, alpha: float, beta: float,
             fire: bool, run: bool, trigger: float, run_trigger: float, run_rate: float):
    s = S.system(kind)
    cfg = replace(base, impact_scale=impact if fire else 0.0, alpha=alpha, beta=beta, fire_sales=fire,
                  run_rate=run_rate if run else 0.0, deleverage_trigger=trigger,
                  deleverage_target=max(trigger + 0.005, base.deleverage_target), run_trigger=run_trigger, record_path=True)
    sh = dict(shocks)
    G = np.exp(np.array([[sh.get(a.name, 0.0) for a in s.asset_classes]]))
    B = np.ones((1, s.n))
    if idio != "none":
        B[0, s.names.index(idio)] = np.exp(idio_size)
    r = run_contagion(s, G, B, cfg)
    eq_path = np.vstack([np.atleast_2d(r.equity0)[0]] + [e[0] for e in r.path["equity"]])
    d_path = np.vstack([np.zeros(s.n, bool)] + [d[0] for d in r.path["default"]])
    # trim rounds after the cascade has stopped changing (display only)
    last = 1
    for t in range(1, eq_path.shape[0]):
        if np.abs(eq_path[t] - eq_path[t - 1]).max() > 1e-6 or (d_path[t] != d_path[t - 1]).any():
            last = t
    keep = min(last + 1, eq_path.shape[0])
    prices = np.vstack([np.ones(len(r.path["prices"][0][0]))] + [p[0] for p in r.path["prices"]])[: keep]
    return dict(
        names=s.names, total_assets=s.H.sum(1) + s.L.sum(0), L=s.L, eq_path=eq_path[:keep], d_path=d_path[:keep],
        prices=prices, marketable=[a.name for a in s.asset_classes if a.marketable and a.name != "cash"],
        systemic_loss=float(r.systemic_loss[0]), shock_loss=float(r.shock_loss[0]), fire_sale_loss=float(r.fire_sale_loss[0]),
        default_costs=float(r.default_costs[0]), external_creditor_loss=float(r.external_creditor_loss[0]),
        equity_destruction=float(r.equity_destruction[0]), n_defaults=int(r.default[0].sum()),
        fundamental=r.fundamental_default[0].tolist(), contagion=r.contagion_default[0].tolist(),
        default_round=r.default_round[0].tolist(), liquidity_failure=r.liquidity_failure[0].tolist(),
        equity0=np.atleast_2d(r.equity0)[0].tolist(), equity_final=r.equity_plus[0].tolist(),
        rounds=int(r.rounds[0]), converged=bool(r.converged[0]), gap=float(np.abs(r.accounting_gap()).max()),
        total_sales=float(r.total_sales[0]), trigger=trigger)


# ------------------------------------------------------------------------------------------------ controls
def _apply_preset():
    p = st.session_state.get("preset")
    sev = st.session_state.get("severity", 1.0)
    if p in presets:
        for k, v in presets[p]["shift"].items():
            st.session_state[f"shock_{k}"] = float(np.clip(round(v * sev, 3), -0.40, 0.05))
        ov = presets[p]["engine_overrides"]
        st.session_state["impact"] = float(ov.get("impact_scale", base.impact_scale))
        st.session_state["run_rate"] = float(ov.get("run_rate", base.run_rate))
        st.session_state["run_trigger"] = float(ov.get("run_trigger", base.run_trigger))


DEFAULTS = {"impact": float(base.impact_scale), "alpha": float(base.alpha), "beta": float(base.beta),
            "trigger": float(base.deleverage_trigger), "run_trigger": float(base.run_trigger), "run_rate": float(base.run_rate),
            "idio_size": -0.03, "severity": 1.0}
for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(_k, _v)
FIRST_VISIT = "preset" not in st.session_state
if FIRST_VISIT and "severe_recession" in presets:  # open on a documented scenario rather than an arbitrary shock
    st.session_state["preset"] = "severe_recession"
    st.session_state["severity"] = 1.0
    _apply_preset()

left, right = st.columns([1, 2.6], gap="large")
with left:
    kind_label = st.selectbox("System", list(SYSTEMS), key="sys_kind")
    kind = SYSTEMS[kind_label]
    s = S.system(kind)
    shockable = [a.name for a in s.asset_classes if a.name not in ("cash", "other")]
    if kind == "canadian" and presets:
        st.selectbox("Start from a scenario (mean asset-class shift)", ["(custom)"] + list(presets), key="preset",
                     on_change=_apply_preset, format_func=lambda x: x.replace("_", " "),
                     help="Loads the scenario's annual mean log-return shift per asset class, as used in the stress "
                          "experiments, plus its mechanism overrides. The experiments add volatility around this mean; "
                          "here the mean is applied as one deterministic shock.")
        st.slider("Severity multiplier (hypothetical)", 1.0, 5.0, step=0.5, key="severity", on_change=_apply_preset,
                  help="Scales the loaded scenario shift. Use it to explore beyond the scenario mean.")
    with st.form("sim"):
        st.markdown("**Asset-class shock** (log-return)")
        shocks = {}
        for a in shockable:
            key = f"shock_{a}"
            if key not in st.session_state:
                st.session_state[key] = -0.05 if a in ("cre", "corp_loans") else 0.0
            shocks[a] = st.slider(a.replace("_", " "), -0.40, 0.05, step=0.005, key=key)
        st.markdown("**Idiosyncratic shock**")
        idio = st.selectbox("Bank", ["none"] + s.names, key="idio")
        idio_size = st.slider("Log-return on its external assets", -0.20, 0.0, step=0.005, key="idio_size")
        with st.expander("Mechanisms & calibrated parameters"):
            fire = st.toggle("Fire sales and deleveraging", True, key="fire")
            run = st.toggle("Wholesale funding runs", True, key="run")
            impact = st.slider("Price-impact scale", 0.0, 8.0, step=0.25, key="impact")
            alpha = st.slider("α: recovery on external assets in default", 0.5, 1.0, step=0.05, key="alpha")
            beta = st.slider("β: recovery on interbank claims in default", 0.5, 1.0, step=0.05, key="beta")
            trigger = st.slider("Deleveraging trigger (equity / assets)", 0.02, 0.07, step=0.005,
                                key="trigger")
            run_trigger = st.slider("Run trigger (equity / assets)", 0.01, 0.07, step=0.005,
                                    key="run_trigger")
            run_rate = st.slider("Run rate (share of wholesale withdrawn per round)", 0.0, 0.8, step=0.05,
                                 key="run_rate")
        submitted = st.form_submit_button("Run contagion", type="primary", width="stretch")
    if submitted or (FIRST_VISIT and kind == "canadian" and "sim_result" not in st.session_state):
        st.session_state["sim_result"] = simulate(kind, tuple(sorted(shocks.items())), idio, idio_size, impact, alpha, beta,
                                                  fire, run, trigger, run_trigger, run_rate)

with right:
    r = st.session_state.get("sim_result")
    if r is None:
        ui.callout("How to use",
                   "<ul><li>Pick a system and optionally a stress scenario on the left.</li>"
                   "<li>Adjust the asset-class shocks, then press <b>Run contagion</b>.</li>"
                   "<li>The cascade replays round by round. Green, orange and blue nodes are solvent; an orange diamond "
                   "marks a bank below the deleveraging trigger; a red ✕ marks a default.</li>"
                   "<li>The engine is the same code used for every experiment. Results are cached for identical "
                   "inputs.</li></ul>", kind="method")
        ui.chart(C.network_figure(s.L, s.names, s.H.sum(1) + s.L.sum(0), s.H.sum(1) + s.L.sum(0) - s.L.sum(1) - s.ext_liab,
                                  title=f"{s.label}: interbank network before the shock"))
    else:
        names = r["names"]
        nf = sum(r["fundamental"])
        ui.kpis([
            ("Systemic loss · bn", ui.bn(r["systemic_loss"], 1), "Equity destruction + losses of outside creditors (CAD bn)."),
            ("Defaults", f"{r['n_defaults']} ({nf} + {r['n_defaults'] - nf})",
             "Fundamental: the direct shock alone exhausts equity. Contagion: defaults that need the cascade."),
            ("Fire-sale loss · bn", ui.bn(r["fire_sale_loss"], 1), "Mark-to-market losses from price impact (CAD bn)."),
            ("Rounds", f"{r['rounds']}" + ("" if r["converged"] else " (not converged)"),
             "Engine rounds until sales and the default set stop changing (convergence tolerance). The replay below drops trailing rounds in which no bank's equity moves by more than 1e-6 bn."),
        ])
        ui.chart(C.cascade_animation(names, np.asarray(r["total_assets"]), r["eq_path"], r["d_path"], r["L"], r["trigger"],
                                     title="Cascade replay: press ▶ Play or drag the slider"), key="cascade")
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure(go.Waterfall(
                x=["direct shock", "fire-sale losses", "default costs", "systemic loss"],
                y=[r["shock_loss"], r["fire_sale_loss"], r["default_costs"], 0], measure=["relative", "relative", "relative", "total"],
                connector=dict(line=dict(color="#c4c9d1")), increasing=dict(marker=dict(color=C.CATEGORICAL[0])),
                decreasing=dict(marker=dict(color=C.CATEGORICAL[2])), totals=dict(marker=dict(color="#0f1e33")),
                text=[f"{v:,.1f}" for v in (r["shock_loss"], r["fire_sale_loss"], r["default_costs"], r["systemic_loss"])],
                textposition="outside", hovertemplate="%{x}<extra></extra>"))
            fig.update_layout(title="Loss decomposition (CAD bn)", yaxis_title="CAD bn", height=380, showlegend=False)
            ui.chart(fig)
            st.caption(f"Identity: systemic loss = shock + fire-sale + default costs; gap {r['gap']:.1e} bn. "
                       f"Outside-creditor loss {r['external_creditor_loss']:,.1f} bn; fire sales executed "
                       f"{r['total_sales']:,.1f} bn.")
        with c2:
            ep = pd.DataFrame(r["eq_path"], columns=names)
            fig = go.Figure()
            for k, b in enumerate(names):
                fig.add_trace(go.Scatter(x=list(range(len(ep))), y=ep[b], mode="lines+markers", name=b,
                                         line=dict(color=C.bank_color(b, k), width=2), marker=dict(size=7)))
            fig.add_hline(y=0, line=dict(color=C.STATUS["critical"], dash="dash"), annotation_text="insolvency",
                          annotation_position="bottom left")
            fig.update_layout(title="Equity by round (CAD bn)", xaxis_title="round (0 = before the shock)", yaxis_title="CAD bn",
                              height=380)
            ui.chart(fig)
        if r["prices"].shape[1] == len(r["marketable"]) and r["prices"].shape[0] > 1 and abs(r["prices"] - 1).max() > 1e-9:
            pp = pd.DataFrame(100 * (r["prices"] - 1), columns=r["marketable"])
            fig = go.Figure()
            for k, a in enumerate(pp.columns):
                fig.add_trace(go.Scatter(x=list(range(len(pp))), y=pp[a], mode="lines+markers", name=a.replace("_", " "),
                                         line=dict(color=C.CATEGORICAL[(k + 4) % 8])))
            fig.update_layout(title="Fire-sale price impact by marketable class (% change)", xaxis_title="round",
                              yaxis_title="% price change", height=320)
            ui.chart(fig)
        out = pd.DataFrame({"equity before": r["equity0"], "equity after": r["equity_final"],
                            "defaulted": [d >= 0 for d in r["default_round"]],
                            "default round": [d if d >= 0 else None for d in r["default_round"]],
                            "fundamental": r["fundamental"], "contagion": r["contagion"],
                            "liquidity shortfall": r["liquidity_failure"]}, index=names)
        st.dataframe(out, width="stretch", column_config={
            "equity before": st.column_config.NumberColumn(format="%.1f"), "equity after": st.column_config.NumberColumn(format="%.1f")})
        st.caption("Liquidity shortfall flags a bank that could not meet run-offs from liquid assets. The flag does not "
                   "cause default in this engine (see Validation → liquidity audit).")
ui.footer()
