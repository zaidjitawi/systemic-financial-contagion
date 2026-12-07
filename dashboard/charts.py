"""Plotly figure builders shared by the pages and the guided tour.

Colour rules (validated palette, src/systemic_risk/visualization/style.py): banks keep a FIXED categorical colour
everywhere; magnitude uses the single-hue blue ramp; signed quantities use the blue-gray-red diverging ramp; status
colours (warning / critical) are reserved for distress and default and always come with a symbol and a text label.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from ui import SEQ_SCALE, SEQ_SCALE_0

from systemic_risk.visualization.style import (
    BANK_COLORS,
    CATEGORICAL,
    DIVERGING_NEG,
    DIVERGING_POS,
    NEUTRAL_MID,
    SEQUENTIAL,
    STATUS,
    TEXT,
    TEXT_2,
)

# palette constants re-exported for the views (C.CATEGORICAL, C.SEQUENTIAL, ...)
__all__ = ["BANK_COLORS", "CATEGORICAL", "DIVERGING_NEG", "DIVERGING_POS", "NEUTRAL_MID", "SEQUENTIAL", "STATUS", "TEXT", "TEXT_2",
           "DIV_SCALE", "bank_color", "network_figure", "cascade_animation", "heatmap", "eigen_spectrum", "spectrum_zoom",
           "loss_histogram", "errorbar_h", "allocation_bars"]
DIV_SCALE = [[0, DIVERGING_NEG], [0.5, NEUTRAL_MID], [1, DIVERGING_POS]]
EDGE = "#9aa3b0"


def bank_color(b: str, k: int = 0) -> str:
    return BANK_COLORS.get(b, CATEGORICAL[k % len(CATEGORICAL)])


# --------------------------------------------------------------------------------------------- network
def _circle(n: int, r: float = 1.0) -> np.ndarray:
    ang = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    return np.c_[r * np.cos(ang), r * np.sin(ang)]


def _node_px(total_assets: np.ndarray) -> np.ndarray:
    s = np.sqrt(np.asarray(total_assets, float))
    return 34 + 44 * (s - s.min()) / max(s.max() - s.min(), 1e-12)


def network_figure(L: np.ndarray, names: list[str], total_assets: np.ndarray, equity: np.ndarray,
                   focus: str | None = None, min_share: float = 0.0, title: str = "") -> go.Figure:
    """Directed interbank network. Arrow i -> j: bank i owes bank j L[i, j] (CAD bn). Width ~ amount."""
    n = len(names)
    pos = _circle(n)
    px_size = _node_px(total_assets)
    fig = go.Figure()
    lmax = L.max() if L.max() > 0 else 1.0
    mids_x, mids_y, mids_txt = [], [], []
    for i in range(n):
        for j in range(n):
            if i == j or L[i, j] <= min_share * lmax:
                continue
            p0, p1 = pos[i], pos[j]
            d = p1 - p0
            nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
            off = 0.035 * nrm  # separates the two directions of a reciprocal pair
            a, b = p0 + off, p1 + off
            touches = focus in (names[i], names[j])
            col = bank_color(focus) if (focus and touches) else EDGE
            op = 0.95 if (focus is None or touches) else 0.18
            w = 0.6 + 5.5 * L[i, j] / lmax
            fig.add_annotation(x=b[0], y=b[1], ax=a[0], ay=a[1], xref="x", yref="y", axref="x", ayref="y",
                               showarrow=True, arrowhead=2, arrowsize=0.9, arrowwidth=w, arrowcolor=col, opacity=op,
                               standoff=px_size[j] / 2 + 2, startstandoff=px_size[i] / 2 + 2, text="")
            m = a + 0.5 * (b - a)
            mids_x.append(m[0])
            mids_y.append(m[1])
            mids_txt.append(f"<b>{names[i]} owes {names[j]}</b><br>CAD {L[i, j]:.2f} bn (reconstructed)"
                            f"<br>= {100 * L[i, j] / equity[j]:.2f}% of {names[j]} equity")
    fig.add_trace(go.Scatter(x=mids_x, y=mids_y, mode="markers", marker=dict(size=14, color="rgba(0,0,0,0)"),
                             hovertext=mids_txt, hoverinfo="text", showlegend=False))
    hover = [f"<b>{b}</b><br>Total assets CAD {ta:,.0f} bn (observed)<br>Equity CAD {e:,.1f} bn (observed)"
             f"<br>Interbank owed to others CAD {L[k].sum():.1f} bn<br>Interbank claims on others CAD {L[:, k].sum():.1f} bn"
             for k, (b, ta, e) in enumerate(zip(names, total_assets, equity))]
    fig.add_trace(go.Scatter(x=pos[:, 0], y=pos[:, 1], mode="markers+text", text=names, textposition="middle center",
                             textfont=dict(color="#0f1e33", size=12, family="Inter, Helvetica Neue, Arial"),
                             marker=dict(size=px_size, color=[bank_color(b, k) for k, b in enumerate(names)],
                                         line=dict(color="white", width=2)),
                             hovertext=hover, hoverinfo="text", showlegend=False))
    fig.update_layout(title=title, xaxis=dict(visible=False, range=[-1.45, 1.45]),
                      yaxis=dict(visible=False, range=[-1.3, 1.3], scaleanchor="x"), height=520,
                      margin=dict(l=0, r=0, t=40 if title else 10, b=0), dragmode=False)
    return fig


def cascade_animation(names: list[str], total_assets: np.ndarray, equity_path: np.ndarray, default_path: np.ndarray,
                      L: np.ndarray, distress_ratio: float, title: str = "") -> go.Figure:
    """Animated replay of a single deterministic cascade. equity_path: (T+1, n) with row 0 = pre-shock equity."""
    n = len(names)
    pos = _circle(n)
    px_size = _node_px(total_assets)
    base = network_figure(L, names, total_assets, np.maximum(equity_path[0], 1e-9), title=title)
    node_idx = len(base.data) - 1

    def state(t):
        eq, dft = equity_path[t], default_path[t]
        ratio = eq / total_assets
        cols, syms, txt, hov = [], [], [], []
        for k, b in enumerate(names):
            if dft[k]:
                cols.append(STATUS["critical"])
                syms.append("x")
                txt.append(f"{b}<br>DEFAULT")
            elif ratio[k] < distress_ratio:
                cols.append(STATUS["warning"])
                syms.append("diamond")
                txt.append(f"{b}<br>{100 * ratio[k]:.1f}%")
            else:
                cols.append(bank_color(b, k))
                syms.append("circle")
                txt.append(f"{b}<br>{100 * ratio[k]:.1f}%")
            hov.append(f"<b>{b}</b> after round {t}<br>Equity CAD {eq[k]:,.1f} bn<br>Equity / initial assets "
                       f"{100 * ratio[k]:.2f}%<br>{'DEFAULTED' if dft[k] else ('distressed' if ratio[k] < distress_ratio else 'solvent')}")
        return go.Scatter(x=pos[:, 0], y=pos[:, 1], mode="markers+text", text=txt, textposition="middle center",
                          textfont=dict(color="#0f1e33", size=11), marker=dict(size=px_size, color=cols, symbol=syms,
                                                                            line=dict(color="white", width=2)),
                          hovertext=hov, hoverinfo="text", showlegend=False)

    T = equity_path.shape[0]
    base.data[node_idx].update(state(0))
    labels = ["pre-shock"] + [f"round {t}" for t in range(1, T)]
    base.frames = [go.Frame(data=[state(t)], traces=[node_idx], name=labels[t]) for t in range(T)]
    base.update_layout(
        height=560,
        updatemenus=[dict(type="buttons", showactive=False, x=0.0, y=-0.02, xanchor="left", yanchor="top", direction="left",
                          buttons=[dict(label="▶ Play", method="animate",
                                        args=[None, dict(frame=dict(duration=900, redraw=True), transition=dict(duration=250),
                                                         fromcurrent=True)]),
                                   dict(label="❚❚ Pause", method="animate",
                                        args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
        sliders=[dict(active=0, x=0.18, len=0.8, y=-0.02, currentvalue=dict(prefix="State: ", font=dict(size=12)),
                      steps=[dict(label=lab, method="animate",
                                  args=[[lab], dict(mode="immediate", frame=dict(duration=0, redraw=True))]) for lab in labels])])
    return base


# --------------------------------------------------------------------------------------------- matrices
def heatmap(M: np.ndarray | pd.DataFrame, x: list[str], y: list[str], title: str, fmt: str = ".1f", zlabel: str = "",
            diverging: bool = False, zero_floor: bool = True, hover: str = "%{y} → %{x}: %{z}") -> go.Figure:
    Z = np.asarray(M, float)
    if diverging:
        m = np.nanmax(np.abs(Z)) or 1.0
        kw = dict(colorscale=DIV_SCALE, zmin=-m, zmax=m)
    else:
        kw = dict(colorscale=SEQ_SCALE_0 if zero_floor else SEQ_SCALE, zmin=0 if zero_floor else None)
    fig = go.Figure(go.Heatmap(z=Z, x=x, y=y, texttemplate="%{z:" + fmt + "}", textfont=dict(size=11),
                               hovertemplate=hover + "<extra></extra>", xgap=2, ygap=2, colorbar=dict(title=zlabel), **kw))
    fig.update_layout(title=title, yaxis=dict(autorange="reversed", showgrid=False), xaxis=dict(showgrid=False, side="bottom"))
    return fig


# --------------------------------------------------------------------------------------------- spectrum
def eigen_spectrum(eigs: list[list[float]], rho: float, title: str = "") -> go.Figure:
    ev = np.array(eigs, float)
    t = np.linspace(0, 2 * np.pi, 400)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.cos(t), y=np.sin(t), mode="lines", line=dict(color="#c4c9d1", width=1.5, dash="dot"),
                             name="unit circle |λ| = 1 (stability boundary)", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=rho * np.cos(t), y=rho * np.sin(t), mode="lines", line=dict(color=CATEGORICAL[0], width=1.5),
                             name=f"spectral radius ρ(M) = {rho:.3f}", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=ev[:, 0], y=ev[:, 1], mode="markers", marker=dict(size=11, color=TEXT, line=dict(color="white", width=2)),
                             name="eigenvalues of M", hovertemplate="λ = %{x:.4f} %{y:+.4f}i<extra></extra>"))
    fig.update_layout(title=title, xaxis=dict(title="Re λ", range=[-1.15, 1.15], zeroline=True, zerolinecolor="#dfe3ea"),
                      yaxis=dict(title="Im λ", range=[-1.15, 1.15], scaleanchor="x", zeroline=True, zerolinecolor="#dfe3ea"),
                      height=440)
    return fig


def spectrum_zoom(eigs: list[list[float]], rho: float) -> go.Figure:
    ev = np.array(eigs, float)
    order = np.argsort(-np.abs(ev[:, 0] + 1j * ev[:, 1]))
    mod = np.abs(ev[order, 0] + 1j * ev[order, 1])
    fig = go.Figure(go.Bar(x=[f"λ{k + 1}" for k in range(len(mod))], y=mod, marker=dict(color=CATEGORICAL[0]),
                           hovertemplate="|%{x}| = %{y:.4f}<extra></extra>"))
    fig.add_hline(y=1.0, line=dict(color=STATUS["critical"], dash="dash", width=1.5),
                  annotation_text="|λ| = 1: direct-exposure amplification threshold", annotation_position="top left")
    fig.update_layout(title="Eigenvalue moduli |λ| (sorted)", yaxis=dict(title="|λ|", range=[0, 1.12]), height=440)
    return fig


# --------------------------------------------------------------------------------------------- risk
def loss_histogram(losses: np.ndarray, var: float, es: float, alpha: float, label: str, color: str) -> go.Figure:
    fig = go.Figure(go.Histogram(x=losses, nbinsx=90, marker=dict(color=color, line=dict(color="white", width=0.5)),
                                 name=label, hovertemplate="loss %{x} bn<br>%{y} scenarios<extra></extra>"))
    fig.add_vline(x=var, line=dict(color=TEXT, width=1.5, dash="dash"))
    fig.add_vline(x=es, line=dict(color=STATUS["critical"], width=2))
    fig.add_annotation(x=var, y=1, yref="paper", text=f"VaR {alpha:.1%} = {var:,.0f}", showarrow=False, xanchor="right",
                       yanchor="top", font=dict(size=11, color=TEXT), bgcolor="rgba(255,255,255,0.85)")
    fig.add_annotation(x=es, y=0.9, yref="paper", text=f"ES {alpha:.1%} = {es:,.0f}", showarrow=False, xanchor="left",
                       yanchor="top", font=dict(size=11, color=STATUS["critical"]), bgcolor="rgba(255,255,255,0.85)")
    fig.update_layout(yaxis=dict(type="log", title="Number of scenarios (log scale)", tickvals=[1, 10, 100, 1000, 10000],
                                 ticktext=["1", "10", "100", "1,000", "10,000"]),
                      xaxis=dict(title="One-year systemic loss (CAD bn)"), bargap=0.02, showlegend=False)
    return fig


def errorbar_h(df: pd.DataFrame, x: str, lo: str, hi: str, y: str, title: str, xlabel: str, color_by: str | None = None,
               zero_line: bool = True) -> go.Figure:
    fig = go.Figure()
    groups = [(None, df)] if color_by is None else list(df.groupby(color_by, sort=False))
    for k, (g, d) in enumerate(groups):
        fig.add_trace(go.Scatter(x=d[x], y=d[y], mode="markers", name=str(g) if g is not None else x,
                                 marker=dict(size=10, color=CATEGORICAL[k % len(CATEGORICAL)], line=dict(color="white", width=1.5)),
                                 error_x=dict(type="data", symmetric=False, array=d[hi] - d[x], arrayminus=d[x] - d[lo],
                                              thickness=2, width=5, color=CATEGORICAL[k % len(CATEGORICAL)]),
                                 hovertemplate="%{y}<br>estimate %{x:.1f}<extra></extra>", showlegend=color_by is not None))
    if zero_line:
        fig.add_vline(x=0, line=dict(color=TEXT_2, width=1, dash="dot"))
    fig.update_layout(title=title, xaxis_title=xlabel, yaxis=dict(autorange="reversed", title=""))
    return fig


def allocation_bars(alloc: pd.DataFrame, title: str, xlabel: str = "CAD bn") -> go.Figure:
    """alloc: rows = strategies, columns = banks."""
    fig = go.Figure()
    for k, b in enumerate([c for c in alloc.columns]):
        fig.add_trace(go.Bar(y=alloc.index, x=alloc[b], name=b, orientation="h", marker=dict(color=bank_color(b, k),
                             line=dict(color="white", width=1.5)),
                             hovertemplate="%{y}<br>" + b + ": %{x:.1f} bn<extra></extra>"))
    fig.update_layout(barmode="stack", title=title, xaxis_title=xlabel, yaxis=dict(autorange="reversed", title=""),
                      legend=dict(orientation="h", y=-0.08, yanchor="top", x=0, traceorder="normal"),
                      height=max(280, 34 * len(alloc) + 150))
    return fig
