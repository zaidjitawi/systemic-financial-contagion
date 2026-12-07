"""Network & spectral stability: interactive directed network, exposure / overlap heatmaps, eigen-spectrum."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import charts as C  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import store as S  # noqa: E402
import streamlit as st  # noqa: E402
import ui  # noqa: E402

ui.page("Network & spectral stability",
        "Who owes whom inside the Big Six, how much of each bank's equity that represents, and whether direct exposures "
        "can amplify a loss: the spectral radius of the exposure matrix.",
        ["RECONSTRUCTED", "OBSERVED"], eyebrow="Data & network")

sp = S.js("e02_network_spectral/summary.json")
nm = S.csv("e02_network_spectral/node_metrics.csv", index_col=0)
if sp is None or nm is None:
    ui.missing("e02_network_spectral")
    st.stop()
sysc = S.system("canadian")
names = sysc.names
L = sysc.L
TA = nm["total_assets"].to_numpy()
sm = sp["system_metrics"]

ui.kpis([
    ("Spectral radius ρ(M)", f"{sp['spectral_radius']:.3f}",
     "Largest |eigenvalue| of M = Lᵀ/E. Below 1: a small equity loss is not amplified by direct exposures alone."),
    (f"ρ(M) range · {len(sp['rho_ensemble_by_method'])} methods", f"{sp['rho_ensemble_range'][0]:.3f}–{sp['rho_ensemble_range'][1]:.3f}",
     "RECONSTRUCTED ensemble with identical observed marginals (maxent, sparse, core-periphery, fitness, …)."),
    ("Interbank exposures · CAD bn", ui.bn(sm["total_exposure"], 1),
     "Observed interbank totals × θ = 0.25 (calibrated)."),
    ("Exposure concentration · HHI", f"{sm['exposure_hhi']:.3f}",
     f"Herfindahl index of bilateral exposures. 1/{sm['links']} ≈ {1 / sm['links']:.3f} would be perfectly even across the {sm['links']} links."),
])

tab_net, tab_mat, tab_spec, tab_ens = st.tabs(["Interactive network", "Exposure & overlap heatmaps", "Spectral stability",
                                               "Reconstruction ensemble"])

with tab_net:
    c1, c2 = st.columns([3, 1])
    with c2:
        focus = st.selectbox("Highlight a bank", ["(none)"] + names, index=0)
        thr = st.slider("Hide links below this share of the largest link", 0.0, 0.8, 0.0, 0.05,
                        help="Visual filter only. The model always uses every link.")
        st.markdown("**How to read it**\n\n"
                    "- An arrow **i → j** means bank *i* owes bank *j* (*j* has the claim).\n"
                    "- Arrow width is proportional to the amount.\n"
                    "- Node size grows with total assets.\n"
                    "- Hover over a node or a link midpoint for amounts.")
        st.caption("The bilateral split is RECONSTRUCTED: observed totals are allocated by maximum entropy. "
                   "No bilateral exposure is observed.")
    with c1:
        ui.chart(C.network_figure(L, names, TA, nm["equity"].to_numpy(), focus=None if focus == "(none)" else focus,
                                  min_share=thr, title="Directed interbank network (maximum-entropy reconstruction)"))
    edges = pd.DataFrame([{"debtor": names[i], "creditor": names[j], "amount (CAD bn)": L[i, j],
                           "% of creditor equity": 100 * L[i, j] / nm["equity"].iloc[j]}
                          for i in range(len(names)) for j in range(len(names)) if i != j])
    with st.expander(f"Link table ({len(edges)} directed links)"):
        st.dataframe(edges.sort_values("amount (CAD bn)", ascending=False), hide_index=True, width="stretch",
                     column_config={"amount (CAD bn)": st.column_config.NumberColumn(format="%.2f"),
                                    "% of creditor equity": st.column_config.NumberColumn(format="%.2f")})

with tab_mat:
    view = st.segmented_control("Matrix", ["Exposures L (CAD bn)", "Exposure / creditor equity (M, %)",
                                           "Portfolio overlap (fire-sale channel)"],
                                default="Exposures L (CAD bn)") or "Exposures L (CAD bn)"
    if view.startswith("Exposures"):
        ui.chart(C.heatmap(L, names, names, "L[i, j]: amount bank i (row) owes bank j (column), CAD bn", ".2f", "CAD bn",
                           hover="%{y} owes %{x}: %{z:.2f} bn"), height=470)
        st.caption("RECONSTRUCTED. Row sums = observed interbank liabilities × θ; column sums = interbank assets × θ.")
    elif view.startswith("Exposure /"):
        M = (L.T / nm["equity"].to_numpy()[:, None]) * 100
        ui.chart(C.heatmap(M, names, names, "M[i, j]: bank i's claim on bank j as % of i's equity", ".2f", "% equity",
                           hover="%{y}'s claim on %{x}: %{z:.2f}% of equity"), height=470)
        st.caption("This is the matrix whose spectral radius is ρ(M). A row is one bank's exposure to each counterparty "
                   "relative to its own loss-absorbing capital.")
    else:
        mk = st.toggle("Marketable (fire-saleable) classes only", value=True)
        cls = [a for a in sysc.asset_classes if (a.marketable or not mk) and a.name != "cash"]
        idx = [sysc.asset_classes.index(a) for a in cls]
        W = sysc.H[:, idx]
        W = W / np.linalg.norm(W, axis=1, keepdims=True)
        overlap = W @ W.T
        ui.chart(C.heatmap(overlap, names, names, "Portfolio overlap: cosine similarity of holdings "
                           + ("(marketable classes)" if mk else "(all non-cash classes)"), ".2f", "cosine",
                           hover="%{y} vs %{x}: %{z:.3f}"), height=470)
        st.caption(f"Derived from OBSERVED holdings mapped to model classes ({', '.join(a.name for a in cls)}). High overlap "
                   "means one bank's fire sales depress the prices of the others' assets. This channel, not direct "
                   "exposures, dominates simulated losses (see Policy & sensitivity → ablation).")

with tab_spec:
    rho = sp["spectral_radius"]
    c1, c2 = st.columns(2)
    with c1:
        ui.chart(C.eigen_spectrum(sp["eigenvalues"], rho, "Eigenvalues of M in the complex plane"))
    with c2:
        ui.chart(C.spectrum_zoom(sp["eigenvalues"], rho))
    st.markdown(r"""
**Why the spectrum matters.** Under zero recovery, a vector $x$ of equity losses propagates through direct exposures as
$x_{t+1} = M x_t$, with $M_{ij} = L_{ji}/E_i$. If $\rho(M) < 1$, first-order losses die out geometrically. If
$\rho(M) > 1$, there is a direction in which losses grow. The Canadian $\rho(M)$ is far below 1, so direct exposures
cannot be the amplifier. Amplification in the simulations comes from fire sales, default costs and funding runs, which
$M$ does not capture.""")
    tg = pd.DataFrame(sp["transient_growth"])
    nn = sp["nonnormality"]
    c3, c4 = st.columns(2)
    with c3:
        fig = go.Figure([go.Scatter(x=tg.t, y=tg.norm, mode="lines+markers", name="‖Mᵗ‖₂ (actual)", line=dict(color=C.CATEGORICAL[0])),
                         go.Scatter(x=tg.t, y=tg.rho_t, mode="lines", name="ρ(M)ᵗ (eigenvalue bound)",
                                    line=dict(color=C.TEXT_2, dash="dash"))])
        fig.update_layout(title="Transient growth: ‖Mᵗ‖ vs ρ(M)ᵗ", yaxis=dict(type="log", title="norm", exponentformat="power"), xaxis_title="t (rounds)",
                          height=380)
        ui.chart(fig)
        st.caption(f"M is non-normal (Henrici departure {nn['henrici_departure']:.2f}), but max ‖Mᵗ‖ = "
                   f"{nn['max_transient_norm']:.2f} at t = {nn['argmax_transient_t']}: no transient amplification.")
    with c4:
        rt = pd.DataFrame(sp["rho_by_theta"])
        fig = go.Figure([go.Scatter(x=rt.theta, y=rt.rho, mode="lines+markers", name="ρ(M), zero recovery",
                                    line=dict(color=C.CATEGORICAL[0])),
                         go.Scatter(x=rt.theta, y=rt.rho_R40, mode="lines+markers", name="ρ with 40% recovery",
                                    line=dict(color=C.CATEGORICAL[1]))])
        fig.add_hline(y=1, line=dict(color=C.STATUS["critical"], dash="dash"), annotation_text="ρ = 1",
                      annotation_position="top left")
        fig.update_layout(title="ρ(M) vs within-network share θ (calibration assumption)", xaxis_title="θ",
                          yaxis=dict(title="ρ", range=[0, 1.1]), height=380)
        ui.chart(fig)
        st.caption("CALIBRATED θ = 0.25. Even at θ = 0.5 (half of all reported interbank exposures inside the Big Six), "
                   f"ρ stays at {rt.rho.max():.2f}.")
    sens = nm[["d_rho_per_cad_bn"]].reset_index()
    sens.columns = ["bank", "v"]
    fig = go.Figure(go.Bar(x=sens.bank, y=sens.v, marker=dict(color=[C.bank_color(b) for b in sens.bank]),
                           hovertemplate="%{x}: %{y:.2e} per CAD bn<extra></extra>"))
    fig.update_layout(title="Spectral sensitivity: −∂ρ/∂Eₖ per CAD bn of added equity", yaxis_title="−∂ρ/∂E (per CAD bn)",
                      height=340, showlegend=False)
    ui.chart(fig)
    tbl = pd.DataFrame({k: [v] for k, v in nn.items() if isinstance(v, (int, float, bool))}).T.rename(columns={0: "value"})
    with st.expander("Spectral and non-normality diagnostics (table)"):
        st.dataframe(tbl, width="stretch")
        st.caption(f"Perron root simple: {sp['perron_simple']} · irreducible: {sp['irreducible']} · spectral gap "
                   f"{sp['spectral_gap']:.3f}")
    ui.raw(sp, "Raw spectral output (JSON)")

with tab_ens:
    ens = S.csv("e02_network_spectral/rho_ensemble.csv", index_col=0)
    er = S.csv("e05_reconstruction/ensemble_results.csv")
    c1, c2 = st.columns(2)
    if ens is not None:
        with c1:
            fig = go.Figure()
            for i, (m, d) in enumerate(ens.groupby("method")):
                fig.add_trace(go.Box(y=d.rho, name=m.replace("_", " "), boxpoints="all", jitter=0.4, pointpos=0,
                                     marker=dict(color=C.CATEGORICAL[i % 8], size=6), line=dict(color=C.CATEGORICAL[i % 8])))
            fig.update_layout(title="ρ(M) by reconstruction method", yaxis_title="ρ(M)", showlegend=False, height=400)
            ui.chart(fig)
    if er is not None:
        with c2:
            fig = go.Figure()
            for i, (reg, d) in enumerate(er.groupby("regime")):
                fig.add_trace(go.Box(x=d.method, y=d.CVaR_99, name=reg.replace("_", " "), boxpoints="all",
                                     marker=dict(color=C.CATEGORICAL[i], size=5)))
            fig.update_layout(title="ES 99% (CAD bn) by reconstruction method", yaxis_title="ES 99%", boxmode="group",
                              height=400)
            ui.chart(fig)
        e5 = S.js("e05_reconstruction/summary.json")
        if e5:
            b, s = e5["baseline"]["CVaR_99_range"], e5["severe_recession"]["CVaR_99_range"]
            ui.callout("Network uncertainty is small for tail loss",
                       f"Across all reconstructed networks, ES 99% ranges over {b[0]:,.0f}–{b[1]:,.0f} bn (baseline) and "
                       f"{s[0]:,.0f}–{s[1]:,.0f} bn (severe recession). These are sensitivity ensembles with identical "
                       "marginals, not a posterior over the true network.")
ui.footer()
