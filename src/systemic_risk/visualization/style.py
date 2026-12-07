"""Shared figure style (matplotlib + plotly).

Palette: the validated reference palette of the project's data-viz method
(categorical slots in FIXED order - never cycled or re-ordered by rank;
single-hue sequential blue; blue <-> red diverging with gray midpoint).
Every figure carries a footnote stating its data status and source.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQUENTIAL = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd",
              "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
DIVERGING_NEG = "#257de0"
DIVERGING_POS = "#ec4647"
NEUTRAL_MID = "#efefef"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
STATUS = {"good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d"}

SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQUENTIAL)
DIV_CMAP = LinearSegmentedColormap.from_list("div_blue_red", [DIVERGING_NEG, NEUTRAL_MID, DIVERGING_POS])

BANK_COLORS = {b: CATEGORICAL[i] for i, b in enumerate(["RBC", "TD", "BMO", "BNS", "CIBC", "NBC"])}


def apply() -> None:
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.labelcolor": TEXT_2,
        "axes.edgecolor": "#bdbdbd",
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "lines.linewidth": 2.0,
        "lines.markersize": 5,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "axes.prop_cycle": mpl.cycler(color=CATEGORICAL),
        "text.color": TEXT,
    })


def footnote(fig, text: str) -> None:
    fig.text(0.01, 0.005, text, fontsize=7, color=TEXT_2, ha="left", va="bottom", wrap=True)


def save(fig, path: Path, note: str | None = None, formats=("png", "pdf")) -> list[Path]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if note:
            footnote(fig, note)
            fig.tight_layout(rect=(0, 0.04, 1, 1))
        else:
            fig.tight_layout()
    out = []
    for fmt in formats:
        p = path.with_suffix("." + fmt)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fig.savefig(p, bbox_inches="tight")
        out.append(p)
    plt.close(fig)
    return out
