"""Static figures (PNG) for the report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
SERIES = {"treated": "#2a78d6", "control": "#eb6834"}


def _axes(title: str, ylabel: str):
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    ax.set_xlabel("Weeks relative to ban (29 Jun 2020)", color=INK_2, fontsize=9)
    ax.axvline(-0.5, color=INK_2, linestyle="--", linewidth=1)
    return fig, ax


def event_study_plot(tab: pd.DataFrame, title: str, ylabel: str, path: Path, pretrend_p: float | None = None) -> None:
    fig, ax = _axes(title, ylabel)
    ax.axhline(0, color=INK_2, linewidth=0.8)
    c = SERIES["treated"]
    ax.fill_between(tab.rel_week, tab.ci_low, tab.ci_high, color=c, alpha=0.18, linewidth=0)
    ax.plot(tab.rel_week, tab.coef, color=c, linewidth=2, marker="o", markersize=4)
    if pretrend_p is not None:
        ax.text(0.01, 0.97, f"Joint pre-trend test p = {pretrend_p:.3f}", transform=ax.transAxes,
                va="top", fontsize=9, color=INK_2)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def raw_trends_plot(panel: pd.DataFrame, y: str, title: str, ylabel: str, path: Path) -> None:
    fig, ax = _axes(title, ylabel)
    means = panel.groupby(["rel_week", "treated"])[y].mean().unstack("treated")
    for flag, name, label in ((1, "treated", "Banned-community users"), (0, "control", "Matched controls")):
        if flag in means:
            ax.plot(means.index, means[flag], color=SERIES[name], linewidth=2, label=label)
            ax.annotate(label, (means.index[-1], means[flag].iloc[-1]), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=8, color=INK_2)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_2, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
