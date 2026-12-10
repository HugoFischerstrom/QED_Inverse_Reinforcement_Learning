"""Static figures for experiment outputs (PNG).

Colours follow a fixed categorical order (never cycled); text uses neutral inks,
never series colours; lines are thin and the grid is recessive.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .analysis.kramers import potential  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def _style(ax, title: str | None = None, xlabel: str | None = None, ylabel: str | None = None):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT_2, fontsize=8)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT_2, fontsize=8)


def plot_potentials(table: pd.DataFrame, assets: Sequence[str] | None = None, max_panels: int = 6):
    """Small multiples of V(y) per asset, marking the well, the barrier and today's level."""
    if assets is None:
        ranked = table.dropna(subset=["y_barrier"]).sort_values("rate", ascending=False)
        assets = list((ranked if len(ranked) else table).index[:max_panels])
    n = len(assets)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 2.8 * rows), squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax, asset in zip(axes.flat, assets):
        r = table.loc[asset]
        pts = [v for v in (r.y_min, r.y_barrier, r.y_last) if np.isfinite(v)]
        lo, hi = min(pts) - 1.0, max(pts) + 1.0
        y = np.linspace(lo, hi, 400)
        ax.plot(y, potential(y, r.A, r.kappa, r.g), color=SERIES[0], linewidth=1.6)
        for val, label, height in ((r.y_min, "well", 1.0), (r.y_barrier, "barrier", 1.0), (r.y_last, "today", 0.9)):
            if np.isfinite(val):
                ax.axvline(val, color=TEXT_2, linewidth=0.8, linestyle=":")
                ax.annotate(label, (val, height), xycoords=("data", "axes fraction"), color=TEXT_2, fontsize=7,
                            ha="left", va="bottom", xytext=(2, 0), textcoords="offset points",
                            bbox={"boxstyle": "square,pad=0.1", "fc": "white", "ec": "none"})
        sub = f"rate={r.rate:.2g}" if np.isfinite(r.rate) else "no barrier"
        _style(ax, f"{asset}  ({sub})", "y = log scaled level", "V(y)")
    fig.tight_layout()
    return fig


def plot_equity_curves(curves: Mapping[str, pd.Series], title: str = "Cumulative growth of $1"):
    if len(curves) > len(SERIES):
        raise ValueError("too many series for one panel; facet instead")
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (name, eq) in enumerate(curves.items()):
        ax.plot(eq.index, eq.values, color=SERIES[i], linewidth=1.6, label=name)
        if len(curves) <= 4:
            ax.annotate(f" {name}", (eq.index[-1], eq.values[-1]), color=TEXT, fontsize=8, va="center")
    if len(curves) >= 2:
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper left")
    _style(ax, title, None, "equity")
    fig.tight_layout()
    return fig


def plot_param_by_asset(params: pd.DataFrame, name: str):
    """Horizontal bars of a per-asset parameter (from ``FitResult.param_table()``), sorted, with SE whiskers."""
    d = params[params["param"] == name].sort_values("value")
    if d.empty:
        raise ValueError(f"no parameter {name!r}")
    fig, ax = plt.subplots(figsize=(6, max(2.5, 0.22 * len(d))))
    ax.barh(d["asset"], d["value"], color=SERIES[0], height=0.7,
            xerr=d["std_error"].fillna(0).values * 1.96, error_kw={"ecolor": TEXT_2, "elinewidth": 0.8})
    ax.axvline(0, color=TEXT_2, linewidth=0.8)
    _style(ax, f"{name} by asset (±1.96 SE)")
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    return fig


def plot_rate_series(dates, rates: np.ndarray, assets: Sequence[str], top: int = 4):
    """Kramers default intensity through time for the ``top`` riskiest assets."""
    finite = np.isfinite(rates)
    mean = np.where(finite.any(axis=0), np.where(finite, rates, 0.0).sum(axis=0) / np.maximum(finite.sum(axis=0), 1), np.nan)
    order = [i for i in np.argsort(-np.nan_to_num(mean, nan=-np.inf)) if np.isfinite(mean[i])][:top]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for c, i in enumerate(order):
        ax.plot(dates, rates[:, i], color=SERIES[c], linewidth=1.4, label=assets[i])
        last = np.where(np.isfinite(rates[:, i]))[0]
        if len(last):
            ax.annotate(f" {assets[i]}", (dates[last[-1]], rates[last[-1], i]), color=TEXT, fontsize=8, va="center")
    if len(order) >= 2:
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper left")
    ax.set_yscale("log")
    _style(ax, "Market-implied Kramers default intensity", None, "rate per unit time (log scale)")
    fig.tight_layout()
    return fig
