"""Static charts for reports and papers. Skipped, with a message, without matplotlib."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional, Sequence

logger = logging.getLogger(__name__)

# Fixed order: a series keeps its colour whichever others are shown.
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600")
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def pyplot() -> Optional[Any]:
    try:
        import matplotlib
    except ImportError:
        logger.warning('no charts: matplotlib is not installed (pip install "schain[analysis]")')
        return None
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "svg.hashsalt": "schain", "savefig.dpi": 200,
    })
    return plt


def _save(plt: Any, figure: Any, path: Path) -> list[Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    written = [path.with_suffix(".png"), path.with_suffix(".svg")]
    for target in written:
        figure.savefig(target, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return written


def lines(
    series: dict[str, tuple[Sequence[Any], Sequence[float]]], path: Path, *, title: str,
    x_label: str, y_label: str, percent_x: bool = False, percent_y: bool = False,
    band: Optional[tuple[str, Sequence[float], Sequence[float]]] = None,
) -> list[Path]:
    """One line per series on one axis, starting at zero. ``band`` shades one series' range."""
    plt = pyplot()
    if plt is None:
        return []
    if len(series) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} series fit in one chart")
    figure, axis = plt.subplots(figsize=(5.2, 3.1))
    for colour, (name, (x, y)) in zip(SERIES, series.items()):
        axis.plot(x, y, color=colour, linewidth=2, marker="o", markersize=4.5,
                  markeredgecolor="white", markeredgewidth=0.8, label=name)
        if band and band[0] == name:
            axis.fill_between(x, band[1], band[2], color=colour, alpha=0.15, linewidth=0)
    axis.set(xlabel=x_label, ylabel=y_label)
    axis.set_ylim(bottom=0)
    axis.set_title(title, loc="left", fontsize=10, color=INK)
    from matplotlib.ticker import PercentFormatter
    if percent_x:
        axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    if percent_y:
        axis.set_ylim(top=1.02)
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.grid(axis="x", visible=False)
    if len(series) > 1:
        axis.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=len(series))
    return _save(plt, figure, path)


def bars(
    names: Sequence[str], values: Sequence[float], path: Path, *, title: str, x_label: str,
    percent: bool = False,
) -> list[Path]:
    """Horizontal bars with the value written at each end, in the given order."""
    plt = pyplot()
    if plt is None or not len(names):
        return []
    figure, axis = plt.subplots(figsize=(5.2, 0.6 + 0.3 * len(names)))
    axis.barh(range(len(names)), values, color=SERIES[0], height=0.62)
    axis.set_yticks(range(len(names)), names)
    axis.invert_yaxis()
    axis.grid(visible=False)
    axis.set_xticks([])
    axis.spines["bottom"].set_visible(False)
    for row, value in enumerate(values):
        axis.annotate(f"{value:.1%}" if percent else f"{value:,.4g}", (value, row), xytext=(4, 0),
                      textcoords="offset points", va="center", fontsize=8, color=INK)
    axis.set_xlabel(x_label)
    axis.set_title(title, loc="left", fontsize=10, color=INK)
    return _save(plt, figure, path)
