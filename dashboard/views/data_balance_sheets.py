"""Data & balance sheets: bank inspector, peer comparison, asset composition, provenance."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import charts as C  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import store as S  # noqa: E402
import streamlit as st  # noqa: E402
import ui  # noqa: E402

ui.page("Data & balance sheets",
        "Public OSFI regulatory returns for the Big Six, mapped to the model's asset classes. Every downloaded file has a "
        "provenance record (URL, retrieval time, SHA-256).",
        ["OBSERVED", "RECONSTRUCTED"], eyebrow="Data & network")

bs = S.csv("e01_data/canadian_balance_sheets.csv", index_col=0)
comp = S.csv("e01_data/asset_composition.csv", index_col=0)
meta = S.js("e01_data/summary.json")
if bs is None or meta is None:
    ui.missing("e01_data")
    st.stop()
sysc = S.system("canadian")
nm = S.csv("e02_network_spectral/node_metrics.csv", index_col=0)
mc = S.js("e04_monte_carlo/summary.json")
imp = S.js("e06_importance/summary.json")

ui.kpis([
    ("Snapshot (month-end)", meta["date"], "OSFI M4 balance-sheet return; BCAR capital from the latest quarter."),
    ("Aggregate total assets · CAD bn", ui.bn(meta["aggregate_total_assets_gross"]), "OBSERVED"),
    ("Aggregate equity · CAD bn", ui.bn(meta["aggregate_equity"]), "OBSERVED"),
    ("Accounting checks passed", ui.pct(min(meta["accounting_checks_pass_rate"].values()), 0),
     f"Balance-sheet identity, no double counting and positive equity, on {meta['n_bank_months_checked']:,} bank-months."),
])

tab_bank, tab_peer, tab_comp, tab_prov = st.tabs(["Bank inspector", "Peer comparison", "Asset composition",
                                                   "Provenance & verification"])

with tab_bank:
    bank = st.segmented_control("Bank", sysc.names, default=sysc.names[0], key="inspect_bank") or sysc.names[0]
    k = sysc.names.index(bank)
    st.markdown(f"#### {ui.BANK_LONG.get(bank, bank)}")
    ta = float(bs.loc[bank, "total_assets"])
    items = [
        ("Total assets · CAD bn", ui.bn(ta), "OBSERVED (OSFI M4)."),
        ("Equity / total assets", ui.pct(bs.loc[bank, "equity_to_assets"], 2), "OBSERVED. Accounting (unweighted) equity ratio."),
        ("CET1 ratio (BCAR)", ui.pct(bs.loc[bank, "cet1_ratio_bcar"], 2), "OBSERVED. CET1 capital / risk-weighted assets."),
        ("Interbank claims / equity", ui.pct(bs.loc[bank, "interbank_assets_to_equity"] if "interbank_assets_to_equity" in bs
                                             else nm.loc[bank, "interbank_assets_to_equity"], 1),
         "RECONSTRUCTED. Claims on the other five banks as a share of own equity."),
    ]
    ui.kpis(items)
    model = []
    if mc:
        t = mc["student_t"]
        model.append(("PD · 1 year · Student-t", ui.pct(t["pd"][bank], 2),
                      f"SIMULATED. Share of {t['n_scenarios']:,} scenarios in which {bank} defaults (unconditional calibrated "
                      f"shocks)."))
        model.append(("MES 95% · CAD bn", ui.bn(t["MES_95"][bank], 1),
                      "SIMULATED. Expected loss of this bank's equity in the system's worst 5% of scenarios."))
    if nm is not None:
        model.append(("DebtRank", f"{nm.loc[bank, 'debtrank']:.3f}",
                      "RECONSTRUCTED. Share of system equity lost through the network if this bank fails (linear "
                      "distress propagation, each path counted once)."))
    if imp:
        r = {x["bank"]: x for x in imp["ranking_proportional_maxent"]}.get(bank)
        if r:
            model.append(("Loss if this bank fails · bn", ui.bn(r["systemic_loss"]),
                          "SIMULATED. Loss to the system when this bank alone suffers a proportional asset shock that "
                          "exhausts its equity (maxent network)."))
    if model:
        ui.kpis(model)

    names = [a.name for a in sysc.asset_classes]
    H = sysc.H[k]
    ib_claims = sysc.L[:, k].sum()
    ib_owed = sysc.L[k].sum()
    E = H.sum() + ib_claims - ib_owed - sysc.ext_liab_stable[k] - sysc.ext_liab_wholesale[k]
    fig = go.Figure()
    seq = ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#b6d5f8", "#cce3fd", "#dfe9f6", "#eef3fa"]
    order = sorted(range(len(names)), key=lambda i: -H[i])
    for rank, i in enumerate(order):
        fig.add_trace(go.Bar(x=["Assets"], y=[H[i]], name=names[i].replace("_", " "), marker=dict(color=seq[rank % len(seq)],
                             line=dict(color="white", width=1)), hovertemplate=f"{names[i]}: %{{y:,.1f}} bn (observed, mapped)<extra></extra>",
                             legendgroup="a", text=[names[i].replace("_", " ") if H[i] > 0.045 * H.sum() else ""],
                             textposition="inside", insidetextanchor="middle",
                             textfont=dict(color="white" if rank < 6 else "#0f1e33", size=11)))
    fig.add_trace(go.Bar(x=["Assets"], y=[ib_claims], name="interbank claims (reconstructed)",
                         marker=dict(color="#5b45b0", pattern=dict(shape="/", fgcolor="white")),
                         hovertemplate="interbank claims: %{y:,.1f} bn (reconstructed split)<extra></extra>"))
    liab = [("stable external funding (derived)", sysc.ext_liab_stable[k], "#c4c9d1"),
            ("wholesale funding (runnable)", sysc.ext_liab_wholesale[k], "#8a93a1"),
            ("interbank owed (reconstructed)", ib_owed, "#5b45b0"),
            ("equity (observed)", E, "#0f1e33")]
    for lab, v, col in liab:
        fig.add_trace(go.Bar(x=["Liabilities & equity"], y=[v], name=lab, marker=dict(color=col, line=dict(color="white", width=1)),
                             hovertemplate=f"{lab}: %{{y:,.1f}} bn<extra></extra>", text=[lab.split(" (")[0] if v > 0.045 * (H.sum() + ib_claims) else ""],
                             textposition="inside", insidetextanchor="middle",
                             textfont=dict(color="white" if col in ("#0f1e33", "#8a93a1", "#5b45b0") else "#0f1e33", size=11)))
    fig.update_layout(barmode="stack", title=f"{bank}: model balance sheet (CAD bn)", yaxis_title="CAD bn", height=560,
                      legend=dict(orientation="v", x=1.02, y=1, yanchor="top"), margin=dict(r=220))
    c1, c2 = st.columns([3, 2])
    with c1:
        ui.chart(fig)
    with c2:
        ui.callout("How this balance sheet is built",
                   "<ul><li><b>Assets by class</b>: OSFI M4 lines mapped to ten model classes (mapping in "
                   "DATA_DICTIONARY.md).</li>"
                   "<li><b>Interbank claims and debts</b>: observed interbank totals × θ = 0.25 within the Big Six, "
                   "split bilaterally by maximum entropy, so the split is reconstructed.</li>"
                   "<li><b>External liabilities</b> follow from the accounting identity; the wholesale share is from "
                   "reported funding lines.</li></ul>", kind="method")
        ui.callout("Accounting identity", f"Assets {H.sum() + ib_claims:,.1f} = liabilities "
                   f"{sysc.ext_liab_stable[k] + sysc.ext_liab_wholesale[k] + ib_owed:,.1f} + equity {E:,.1f} (CAD bn). "
                   f"Reported equity: {bs.loc[bank, 'equity']:,.1f}.", kind="method")

with tab_peer:
    metric = st.selectbox("Metric", ["equity_to_assets", "cet1_ratio_bcar", "total_assets", "equity", "interbank_assets",
                                     "interbank_liabilities", "wholesale_funding", "marketable_assets"],
                          format_func=lambda s: s.replace("_", " "))
    pct_metric = metric in ("equity_to_assets", "cet1_ratio_bcar")
    fig = go.Figure(go.Bar(x=bs.index, y=bs[metric] * (100 if pct_metric else 1),
                           marker=dict(color=[C.bank_color(b) for b in bs.index], line=dict(color="white", width=1.5)),
                           text=[f"{v * (100 if pct_metric else 1):,.{2 if pct_metric else 0}f}" for v in bs[metric]],
                           textposition="outside", hovertemplate="%{x}: %{y:,.2f}<extra></extra>"))
    fig.update_layout(title=metric.replace("_", " ") + (" (%)" if pct_metric else " (CAD bn)"), showlegend=False, height=420)
    ui.chart(fig)
    st.caption("Interbank figures are within-Big-Six amounts (observed totals × θ). Everything else is observed.")
    st.dataframe(bs, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.3f") for c in bs.columns})

with tab_comp:
    if comp is not None:
        long = comp.reset_index().melt(id_vars=comp.index.name or "index", var_name="asset class", value_name="share")
        long.columns = ["bank", "asset class", "share"]
        fig = go.Figure()
        for i, a in enumerate(comp.columns):
            d = long[long["asset class"] == a]
            fig.add_trace(go.Bar(y=d["bank"], x=100 * d["share"], name=a.replace("_", " "), orientation="h",
                                 marker=dict(color=C.CATEGORICAL[i % 8] if i < 8 else ["#8a93a1", "#c4c9d1"][i - 8],
                                             line=dict(color="white", width=1)),
                                 hovertemplate="%{y} · " + a + ": %{x:.1f}%<extra></extra>"))
        fig.update_layout(barmode="stack", title="External asset composition (% of external assets)", xaxis_title="%",
                          yaxis=dict(autorange="reversed"), height=420, legend=dict(orientation="h", y=-0.2))
        ui.chart(fig)
        st.caption("OBSERVED holdings mapped to model classes. Fire-sale overlap between banks is shown on Network → "
                   "Exposure & overlap.")

with tab_prov:
    prov_dir = S.ROOT / "data" / "metadata" / "provenance"
    rows = []
    for f in sorted(prov_dir.glob("*.json")):
        try:
            d = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        rows.append({"source": d.get("source"), "description": d.get("description"), "class": d.get("data_class"),
                     "retrieved (UTC)": (d.get("retrieved_utc") or "")[:16].replace("T", " "),
                     "SHA-256": (d.get("sha256") or "")[:12] + "…", "url": d.get("url")})
    if rows:
        st.markdown(f"**{len(rows)} downloaded source files** with provenance records:")
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True,
                     column_config={"url": st.column_config.LinkColumn("URL", display_text="open")})
    else:
        st.info("No provenance records found (run `sysrisk data download`).")
    sv = pd.DataFrame(meta.get("series_verification", []))
    if not sv.empty:
        ok = (sv["status"] == "ok").sum()
        st.markdown(f"**Macro-financial series verification**: {ok}/{len(sv)} series downloaded and verified.")
        st.dataframe(sv, width="stretch", hide_index=True)
    cov = pd.DataFrame(meta.get("coverage", {})).T
    if not cov.empty:
        st.markdown("**OSFI balance-sheet coverage**")
        st.dataframe(cov, width="stretch")
    ui.raw(meta.get("data_status", {}), "Raw data-status record (JSON)")
ui.footer()
