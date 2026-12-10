"""Aligned panels of log-levels and signals, ready for estimation.

Conventions used throughout the package:

* x_t  (T+1, N)     levels (market caps or prices) divided by ``scale``
* y_t  (T+1, N)     log x_t, the model's state
* z_t  (T+1, N, K)  signals known at t
* dt                length of one step in model time units (1/252: rates per year)

``Transitions`` holds the (y_t, y_{t+1} - y_t, z_t) triples that the
likelihood is built from.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Sequence

import numpy as np
import pandas as pd

from .signals import SignalSpec, compute_signals

MISSING_POLICIES = ("drop_rows", "drop_assets", "ffill")


@dataclass
class Transitions:
    y: np.ndarray        # (T, N) state at t
    dy: np.ndarray       # (T, N) y_{t+1} - y_t
    z: np.ndarray        # (T, N, K) signals at t
    dt: float

    @property
    def n_steps(self) -> int:
        return self.y.shape[0]

    @property
    def n_assets(self) -> int:
        return self.y.shape[1]

    @property
    def n_obs(self) -> int:
        return self.y.size

    @cached_property
    def z_mean(self) -> np.ndarray:
        """(N, K) time-average of each signal per asset."""
        return self.z.mean(axis=0)


@dataclass(frozen=True)
class PanelDataset:
    dates: pd.DatetimeIndex
    assets: tuple[str, ...]
    y: np.ndarray
    z: np.ndarray
    signal_names: tuple[str, ...]
    dt: float
    scale: np.ndarray

    def __post_init__(self) -> None:
        t1, n = self.y.shape
        if self.z.shape != (t1, n, len(self.signal_names)):
            raise ValueError(f"z has shape {self.z.shape}, expected {(t1, n, len(self.signal_names))}")
        if len(self.dates) != t1 or len(self.assets) != n:
            raise ValueError("dates/assets do not match the y panel")

    @property
    def n_steps(self) -> int:
        return self.y.shape[0] - 1

    def transitions(self) -> Transitions:
        return Transitions(self.y[:-1], np.diff(self.y, axis=0), self.z[:-1], self.dt)

    def levels(self) -> pd.DataFrame:
        """Original (unscaled) levels."""
        return pd.DataFrame(np.exp(self.y) * self.scale, index=self.dates, columns=list(self.assets))

    def signal_frame(self, name: str) -> pd.DataFrame:
        k = self.signal_names.index(name)
        return pd.DataFrame(self.z[:, :, k], index=self.dates, columns=list(self.assets))

    def _rows(self, sl: slice) -> "PanelDataset":
        return replace(self, dates=self.dates[sl], y=self.y[sl], z=self.z[sl])

    def split(self, at: float | str | pd.Timestamp) -> tuple["PanelDataset", "PanelDataset"]:
        """Split into train / test, either at a fraction of the transitions or at a date
        (the last training observation). The boundary observation belongs to both, so
        no transition is lost."""
        if isinstance(at, (float, int)) and not isinstance(at, bool):
            if not 0 < at < 1:
                raise ValueError("a fractional split must be in (0, 1)")
            k = int(round(at * self.n_steps))
        else:
            k = int(self.dates.searchsorted(pd.Timestamp(at), side="right")) - 1
        if k < 1 or k > self.n_steps - 1:
            raise ValueError(f"split {at!r} leaves an empty train or test set ({self.dates[0]} .. {self.dates[-1]})")
        return self._rows(slice(0, k + 1)), self._rows(slice(k, None))

    def standardized(self, stats: tuple[np.ndarray, np.ndarray] | None = None):
        """z-score each signal (pooled over assets and dates). Pass the training
        ``stats`` when transforming the test set so no test data leaks in."""
        if not self.signal_names:
            return self, (np.zeros(0), np.ones(0))
        if stats is None:
            flat = self.z.reshape(-1, self.z.shape[-1])
            stats = (flat.mean(axis=0), flat.std(axis=0))
            if np.any(stats[1] == 0):
                raise ValueError("a signal is constant and cannot be standardised")
        mean, std = stats
        return replace(self, z=(self.z - mean) / std), stats


def _resolve_scale(levels: pd.DataFrame, scale) -> np.ndarray:
    n = levels.shape[1]
    if scale is None or scale == "none":
        return np.ones(n)
    if scale == "initial":
        return levels.iloc[0].to_numpy(dtype=float)
    if scale == "mean":
        return levels.mean().to_numpy(dtype=float)
    try:
        return np.full(n, float(scale))
    except (TypeError, ValueError):
        raise ValueError(f"scale must be a number, 'none', 'initial' or 'mean'; got {scale!r}") from None


def _handle_missing(levels: pd.DataFrame, policy: str) -> pd.DataFrame:
    if policy not in MISSING_POLICIES:
        raise ValueError(f"missing must be one of {MISSING_POLICIES}")
    bad = levels.isna() | (levels <= 0)
    if not bad.to_numpy().any():
        return levels
    levels = levels.mask(bad)
    if policy == "drop_rows":
        out = levels.dropna(axis=0, how="any")
        dropped = len(levels) - len(out)
        if dropped > 0.05 * len(levels):
            warnings.warn(f"missing='drop_rows' removed {dropped} of {len(levels)} dates; consider 'drop_assets'")
        return out
    if policy == "drop_assets":
        keep = ~levels.isna().any()
        if (~keep).any():
            warnings.warn(f"dropping {int((~keep).sum())} assets with missing values: {list(levels.columns[~keep])[:10]}...")
        return levels.loc[:, keep]
    return levels.ffill().dropna(axis=0, how="any")


def build_dataset(
    levels: pd.DataFrame,
    signals: Sequence[SignalSpec] = (),
    periods_per_year: float = 252.0,
    scale="none",
    start: str | None = None,
    end: str | None = None,
    missing: str = "drop_rows",
) -> PanelDataset:
    """Turn a level panel into a ``PanelDataset``.

    Signals are computed on the history up to ``end``, *before* trimming to
    ``start``, so the moving-average warm-up uses data before ``start`` when it
    exists. Dates still inside the warm-up are dropped.
    """
    levels = _handle_missing(levels.sort_index().loc[:end], missing)
    window = levels.loc[start:]
    if len(window) < 3:
        raise ValueError("fewer than 3 dates left after slicing/cleaning")
    s = _resolve_scale(window, scale)
    x = levels / s

    sig = compute_signals(x, signals)
    names = tuple(spec.name for spec in signals)
    x = x.loc[window.index]
    z = np.stack([sig[n].loc[window.index].to_numpy(dtype=float) for n in names], axis=-1) if names else \
        np.zeros((len(x), x.shape[1], 0))

    ok = np.isfinite(z).all(axis=(1, 2))
    if not ok.any():
        raise ValueError("no date has all signals defined; are the windows longer than the sample?")
    first = int(np.argmax(ok))
    if not ok[first:].all():
        bad_dates = x.index[first:][~ok[first:]]
        raise ValueError(f"signals are NaN/inf after the warm-up, e.g. at {list(bad_dates[:3])}")
    x, z = x.iloc[first:], z[first:]

    return PanelDataset(
        dates=pd.DatetimeIndex(x.index),
        assets=tuple(str(c) for c in x.columns),
        y=np.log(x.to_numpy(dtype=float)),
        z=z,
        signal_names=names,
        dt=1.0 / float(periods_per_year),
        scale=s,
    )
