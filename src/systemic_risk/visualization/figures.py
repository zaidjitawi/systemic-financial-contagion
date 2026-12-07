"""Publication figures. Every function takes COMPUTED results and never invents data.

Footnotes state the data status (observed / reconstructed / synthetic /
hypothetical) so that no figure can be mistaken for an empirical finding it
is not.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from systemic_risk.visualization import style
from systemic_risk.visualization.style import CATEGORICAL, DIV_CMAP, SEQ_CMAP, TEXT_2, save

style.apply()
RECON_NOTE = ("Balance sheets: OSFI M4 (observed). Bilateral exposures: RECONSTRUCTED (max-entropy / ensemble), "
              "not observed. Results are model outputs conditional on documented assumptions.")


def network_graph(L, names, node_value, path, title, value_label="Total assets (CAD bn)", note=RECON_NOTE):
    G = nx.DiGraph()
    n = len(names)
    for i in range(n):
        G.add_node(names[i])
    for i, j in zip(*np.nonzero(L), strict=True):
        G.add_edge(names[i], names[j], w=L[i, j])
    pos = nx.circular_layout(G) if n <= 12 else nx.spring_layout(G, seed=1, weight="w")
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    w = np.array([d["w"] for *_, d in G.edges(data=True)])
    if len(w):
        nx.draw_networkx_edges(G, pos, ax=ax, width=0.4 + 5 * w / w.max(), edge_color="#9c9c9c", alpha=0.7,
                               arrows=True, arrowsize=10, connectionstyle="arc3,rad=0.12", node_size=900)
    v = np.asarray(node_value, float)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=300 + 2200 * v / v.max(), node_color=CATEGORICAL[0],
                           edgecolors="white", linewidths=2)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=8, font_color="white", font_weight="bold")
    ax.set_title(title)
    ax.axis("off")
    ax.text(0.0, -0.02, f"Edge i→j: i owes j (width ∝ exposure). Node size ∝ {value_label}.",
            transform=ax.transAxes, fontsize=7.5, color=TEXT_2)
    return save(fig, path, note)


def matrix_heatmap(M, rows, cols, path, title, cbar_label, note=RECON_NOTE, cmap=SEQ_CMAP, fmt="{:.1f}", diverging=False):
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    M = np.asarray(M, float)
    if diverging:
        lim = np.nanmax(np.abs(M))
        im = ax.imshow(M, cmap=DIV_CMAP, vmin=-lim, vmax=lim)
    else:
        im = ax.imshow(M, cmap=cmap)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    ax.grid(False)
    if M.shape[0] <= 12 and M.shape[1] <= 12:
        thr = np.nanmax(M) * 0.6
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=7.5,
                            color="white" if M[i, j] > thr else "#191919")
    fig.colorbar(im, ax=ax, label=cbar_label, shrink=0.8)
    ax.set_title(title)
    return save(fig, path, note)


def eigen_spectrum(eigs, path, title, note=RECON_NOTE):
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(t), np.sin(t), color="#9c9c9c", lw=1, ls="--", label="unit circle (ρ = 1)")
    rho = np.max(np.abs(eigs))
    ax.plot(rho * np.cos(t), rho * np.sin(t), color=CATEGORICAL[1], lw=1.2, label=f"spectral radius ρ = {rho:.3f}")
    ax.scatter(np.real(eigs), np.imag(eigs), s=40, color=CATEGORICAL[0], edgecolor="white", zorder=3, label="eigenvalues of M")
    ax.set_aspect("equal")
    ax.set_xlabel("Re(λ)")
    ax.set_ylabel("Im(λ)")
    ax.legend(loc="upper right")
    ax.set_title(title)
    return save(fig, path, note)


def line_chart(df: pd.DataFrame, x: str, ys: list[str], path, title, xlabel, ylabel, note, labels=None, band=None,
               logx=False, hline=None, markers=True):
    """``band``: dict y -> (lo_col, hi_col) for uncertainty bands."""
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for k, y in enumerate(ys):
        lab = labels[k] if labels else y
        ax.plot(df[x], df[y], color=CATEGORICAL[k], marker="o" if markers else None, ms=4, label=lab)
        if band and y in band:
            lo, hi = band[y]
            ax.fill_between(df[x], df[lo], df[hi], color=CATEGORICAL[k], alpha=0.15, lw=0)
    if hline is not None:
        ax.axhline(hline[0], color="#9c9c9c", ls="--", lw=1)
        ax.text(df[x].min(), hline[0], " " + hline[1], va="bottom", fontsize=7.5, color=TEXT_2)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if len(ys) > 1:
        ax.legend()
    ax.set_title(title)
    return save(fig, path, note)


def bar_chart(series: pd.Series, path, title, ylabel, note, err: pd.Series | None = None, highlight: list[str] | None = None,
              horizontal=False):
    fig, ax = plt.subplots(figsize=(6.6, 4.0 if not horizontal else 0.35 * len(series) + 1.5))
    cols = [CATEGORICAL[1] if highlight and k in highlight else CATEGORICAL[0] for k in series.index]
    if horizontal:
        ax.barh(series.index, series.values, color=cols, xerr=None if err is None else err.values, height=0.6,
                error_kw={"elinewidth": 1, "ecolor": TEXT_2})
        ax.invert_yaxis()
        ax.set_xlabel(ylabel)
        ax.grid(axis="y", visible=False)
    else:
        ax.bar(series.index, series.values, color=cols, yerr=None if err is None else err.values, width=0.6,
               error_kw={"elinewidth": 1, "ecolor": TEXT_2})
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.set_title(title)
    return save(fig, path, note)


def loss_distribution(losses: dict[str, np.ndarray], path, title, alpha=0.99, note="", tail=False):
    from systemic_risk.risk_metrics.measures import cvar, var

    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    allx = np.concatenate(list(losses.values()))
    lo = np.quantile(allx, 0.90) if tail else np.quantile(allx, 0.001)
    bins = np.linspace(lo, allx.max(), 70)
    for k, (name, x) in enumerate(losses.items()):
        sel = x[x >= lo]
        ax.hist(sel, bins=bins, weights=np.full(len(sel), 1 / len(x)), histtype="step", lw=1.8, color=CATEGORICAL[k],
                label=f"{name}: VaR{alpha:.0%}={var(x, alpha):,.0f}, ES={cvar(x, alpha):,.0f}")
        ax.axvline(cvar(x, alpha), color=CATEGORICAL[k], ls="--", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("Systemic loss (CAD bn)")
    ax.set_ylabel("Probability per bin (log scale)")
    ax.legend(fontsize=7.5)
    ax.set_title(title)
    return save(fig, path, note)


def phase_diagram(Z, xs, ys, path, title, xlabel, ylabel, cbar_label, note, fmt="{:.2f}"):
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    im = ax.imshow(Z, origin="lower", aspect="auto", cmap=SEQ_CMAP, vmin=0, vmax=max(1e-9, np.nanmax(Z)))
    ax.set_xticks(range(len(xs)), [f"{x:g}" for x in xs])
    ax.set_yticks(range(len(ys)), [f"{y:g}" for y in ys])
    ax.grid(False)
    thr = np.nanmax(Z) * 0.6
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            ax.text(j, i, fmt.format(Z[i, j]), ha="center", va="center", fontsize=7,
                    color="white" if Z[i, j] > thr else "#191919")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.colorbar(im, ax=ax, label=cbar_label, shrink=0.85)
    ax.set_title(title)
    return save(fig, path, note)


def contagion_timeline(equity_path: np.ndarray, names, default_round, path, title, note):
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    T = equity_path.shape[0]
    for k, nm in enumerate(names):
        ax.plot(range(T), equity_path[:, k], color=CATEGORICAL[k % 8], marker="o", ms=4, label=nm)
        if default_round[k] >= 0:
            ax.scatter([default_round[k]], [equity_path[default_round[k], k]], s=70, facecolor="none",
                       edgecolor=CATEGORICAL[k % 8], lw=1.5, zorder=4)
    ax.axhline(0, color="#191919", lw=0.8)
    ax.set_xlabel("Contagion round")
    ax.set_ylabel("Equity (CAD bn)")
    ax.legend(ncol=3, fontsize=7.5)
    ax.set_title(title)
    return save(fig, path, note)


def scatter_xy(x, y, path, title, xlabel, ylabel, note, labels=None, groups=None, vline=None, highlight=None):
    """``highlight``: DataFrame of points (same two columns) drawn on top and connected (e.g. a Pareto front)."""
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    if highlight is not None:
        ax.scatter(x, y, s=10, color="#c8c8c8", edgecolor="none", label="grid allocations")
        h = highlight.to_numpy()
        ax.plot(h[:, 0], h[:, 1], "-o", color=CATEGORICAL[1], ms=5, lw=1.6, label="Pareto front")
        ax.legend(fontsize=7.5)
    elif groups is None:
        ax.scatter(x, y, s=36, color=CATEGORICAL[0], edgecolor="white", lw=0.8)
    else:
        for k, g in enumerate(pd.unique(groups)):
            m = np.asarray(groups) == g
            ax.scatter(np.asarray(x)[m], np.asarray(y)[m], s=36, color=CATEGORICAL[k % 3], edgecolor="white", lw=0.8, label=str(g))
        ax.legend(fontsize=7.5)
    if labels is not None:
        for xi, yi, lab in zip(x, y, labels, strict=True):
            ax.annotate(lab, (xi, yi), xytext=(4, 3), textcoords="offset points", fontsize=7.5, color=TEXT_2)
    if vline is not None:
        ax.axvline(vline[0], color="#9c9c9c", ls="--", lw=1)
        ax.text(vline[0], ax.get_ylim()[1], " " + vline[1], va="top", fontsize=7.5, color=TEXT_2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    return save(fig, path, note)


def grouped_bars(df: pd.DataFrame, path, title, ylabel, note, stacked=False):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    k = len(df.columns)
    x = np.arange(len(df.index))
    if stacked:
        bottom = np.zeros(len(df))
        for j, c in enumerate(df.columns):
            ax.bar(x, df[c].values, bottom=bottom, color=CATEGORICAL[j % 8], width=0.65, label=c, edgecolor="white", lw=1)
            bottom += df[c].values
    else:
        w = 0.8 / k
        for j, c in enumerate(df.columns):
            ax.bar(x + (j - (k - 1) / 2) * w, df[c].values, width=w * 0.92, color=CATEGORICAL[j % 8], label=c)
    ax.set_xticks(x, df.index, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7.5, ncol=min(k, 3))
    ax.set_title(title)
    return save(fig, path, note)


def box_by_group(data: dict[str, np.ndarray], path, title, ylabel, note):
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    keys = list(data)
    bp = ax.boxplot([data[k] for k in keys], tick_labels=keys, patch_artist=True, widths=0.55,
                    medianprops={"color": "#191919"}, flierprops={"markersize": 3})
    for patch in bp["boxes"]:
        patch.set_facecolor(CATEGORICAL[0])
        patch.set_alpha(0.35)
        patch.set_edgecolor(CATEGORICAL[0])
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    return save(fig, path, note)
