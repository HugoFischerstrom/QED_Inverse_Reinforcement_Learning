"""Vectorised close-to-close backtest with linear transaction costs.

Turnover is measured against the previous *target* weights, ignoring the drift of
weights between rebalances, a standard approximation for daily rebalancing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    returns: pd.Series      # net simple return per period
    turnover: pd.Series
    metrics: dict[str, float]

    @property
    def equity(self) -> pd.Series:
        return (1.0 + self.returns).cumprod()


def performance_metrics(r: np.ndarray, periods_per_year: float) -> dict[str, float]:
    r = np.asarray(r, dtype=float)
    equity = np.cumprod(1.0 + r)
    years = len(r) / periods_per_year
    ann_ret = equity[-1] ** (1.0 / years) - 1.0 if years > 0 and equity[-1] > 0 else np.nan
    vol = r.std(ddof=1) * np.sqrt(periods_per_year) if len(r) > 1 else np.nan
    sharpe = r.mean() / r.std(ddof=1) * np.sqrt(periods_per_year) if len(r) > 1 and r.std() > 0 else np.nan
    peak = np.maximum.accumulate(np.concatenate([[1.0], equity]))[1:]
    return {
        "ann_return": float(ann_ret),
        "ann_vol": float(vol),
        "sharpe": float(sharpe),
        "max_drawdown": float(np.min(equity / peak - 1.0)),
        "hit_rate": float(np.mean(r > 0)),
        "total_return": float(equity[-1] - 1.0),
    }


def run_backtest(weights: np.ndarray, dy: np.ndarray, dates, cost_bps: float = 0.0,
                 periods_per_year: float = 252.0) -> BacktestResult:
    """``weights[t]`` (set at date t) earns the simple return exp(dy[t]) - 1 from t to t+1;
    ``dates`` are the T+1 observation dates and returns are stamped at t+1."""
    weights, dy = np.asarray(weights, float), np.asarray(dy, float)
    if weights.shape != dy.shape:
        raise ValueError(f"weights {weights.shape} and returns {dy.shape} differ")
    simple = np.expm1(dy)
    prev = np.vstack([np.zeros((1, weights.shape[1])), weights[:-1]])
    turnover = np.abs(weights - prev).sum(axis=1)
    net = (weights * simple).sum(axis=1) - cost_bps * 1e-4 * turnover
    idx = pd.DatetimeIndex(dates)[1:]
    metrics = performance_metrics(net, periods_per_year)
    metrics["avg_turnover"] = float(turnover[1:].mean()) if len(turnover) > 1 else float(turnover.mean())
    return BacktestResult(pd.Series(net, index=idx, name="return"), pd.Series(turnover, index=idx, name="turnover"), metrics)
