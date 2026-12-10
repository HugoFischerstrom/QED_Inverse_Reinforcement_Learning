"""Predictive signals z_t computed from the (scaled) level panel x.

Every signal maps a (dates x assets) DataFrame of levels to a DataFrame of the
same shape. The value at date t uses only data up to and including t, so it can
predict the move from t to t+1.

To add a signal, decorate a factory with ``@register("kind")``. Its keyword
arguments become the YAML parameters:

    signals:
      - {name: gap20, kind: sma_gap, window: 20}
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

SignalFn = Callable[[pd.DataFrame], pd.DataFrame]
_REGISTRY: dict[str, Callable[..., SignalFn]] = {}


def register(kind: str):
    def deco(factory: Callable[..., SignalFn]):
        _REGISTRY[kind] = factory
        return factory
    return deco


def available_signals() -> list[str]:
    return sorted(_REGISTRY)


# --- level-type signals (as in the Coursera notebooks) -------------------------------

@register("log_sma")
def log_sma(window: int) -> SignalFn:
    """log of the simple moving average of the level."""
    return lambda x: np.log(x.rolling(window).mean())


@register("log_ema")
def log_ema(span: int) -> SignalFn:
    """log of the exponential moving average of the level."""
    return lambda x: np.log(x.ewm(span=span, adjust=False, min_periods=span).mean())


@register("level_volatility")
def level_volatility(window: int) -> SignalFn:
    """log rolling std of the *level* (the Coursera notebook's volatility signal)."""
    return lambda x: np.log(x.rolling(window).std())


# --- stationary signals (usually better conditioned) ---------------------------------

@register("sma_gap")
def sma_gap(window: int) -> SignalFn:
    """log x - log SMA(x): positive when the asset trades above its moving average."""
    return lambda x: np.log(x) - np.log(x.rolling(window).mean())


@register("momentum")
def momentum(window: int, skip: int = 0) -> SignalFn:
    """Log return from t-window to t-skip (skip=0: up to today)."""
    return lambda x: np.log(x).shift(skip) - np.log(x).shift(window)


@register("ma_crossover")
def ma_crossover(short: int, long: int) -> SignalFn:
    """log SMA(short) - log SMA(long)."""
    if short >= long:
        raise ValueError("ma_crossover needs short < long")
    return lambda x: np.log(x.rolling(short).mean()) - np.log(x.rolling(long).mean())


@register("log_volatility")
def log_volatility(window: int) -> SignalFn:
    """log of the rolling std of daily log returns."""
    return lambda x: np.log(np.log(x).diff().rolling(window).std())


@register("market_momentum")
def market_momentum(window: int) -> SignalFn:
    """Cross-sectional mean log return over ``window``, the same value for every asset."""
    def fn(x: pd.DataFrame) -> pd.DataFrame:
        m = (np.log(x) - np.log(x).shift(window)).mean(axis=1)
        return pd.DataFrame(np.repeat(m.to_numpy()[:, None], x.shape[1], axis=1), index=x.index, columns=x.columns)
    return fn


@register("relative_momentum")
def relative_momentum(window: int) -> SignalFn:
    """Asset momentum minus the cross-sectional mean (relative strength)."""
    def fn(x: pd.DataFrame) -> pd.DataFrame:
        mom = np.log(x) - np.log(x).shift(window)
        return mom.sub(mom.mean(axis=1), axis=0)
    return fn


# --- specification -----------------------------------------------------------------

_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class SignalSpec:
    name: str
    kind: str
    params: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not _NAME_RE.match(self.name):
            raise ValueError(f"signal name {self.name!r} must be a valid identifier (it names the weight w_{self.name})")
        if self.kind not in _REGISTRY:
            raise ValueError(f"Unknown signal kind {self.kind!r}; available: {available_signals()}")

    @classmethod
    def from_dict(cls, d: Mapping) -> "SignalSpec":
        d = dict(d)
        try:
            name, kind = d.pop("name"), d.pop("kind")
        except KeyError as exc:
            raise ValueError(f"signal entry {d} needs 'name' and 'kind'") from exc
        return cls(name, kind, d)

    def build(self) -> SignalFn:
        return _REGISTRY[self.kind](**self.params)


def compute_signals(x: pd.DataFrame, specs: Sequence[SignalSpec]) -> dict[str, pd.DataFrame]:
    names = [s.name for s in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate signal names: {names}")
    return {s.name: s.build()(x) for s in specs}
