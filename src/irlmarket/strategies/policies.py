"""Portfolio policies that turn the model's drift forecast into target weights.

The weight at date t is set at t's close using only information up to t, and
earns the return from t to t+1.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from ..data.dataset import Transitions
from ..estimation.covariance import FittedCovariance
from ..models.base import DriftModel

Policy = Callable[[np.ndarray, FittedCovariance], np.ndarray]
_POLICIES: dict[str, Policy] = {}


def _register(name):
    def deco(fn):
        _POLICIES[name] = fn
        return fn
    return deco


def _gross_one(w: np.ndarray) -> np.ndarray:
    gross = np.abs(w).sum(axis=1, keepdims=True)
    return np.divide(w, gross, out=np.zeros_like(w), where=gross > 0)


@_register("equal_weight")
def equal_weight(mu, cov):
    """Benchmark: 1/N in every asset (ignores the forecast)."""
    return np.full_like(mu, 1.0 / mu.shape[1])


@_register("long_short")
def long_short(mu, cov):
    """Dollar-neutral: weights proportional to the cross-sectionally demeaned forecast; gross exposure 1."""
    return _gross_one(mu - mu.mean(axis=1, keepdims=True))


@_register("long_only")
def long_only(mu, cov):
    """Long the assets with a positive excess forecast, in proportion; equal weight if none."""
    w = np.clip(mu - mu.mean(axis=1, keepdims=True), 0.0, None)
    s = w.sum(axis=1, keepdims=True)
    return np.where(s > 0, w / np.where(s > 0, s, 1.0), 1.0 / mu.shape[1])


@_register("mean_variance")
def mean_variance(mu, cov):
    """Maximum-Sharpe dollar-neutral portfolio, scaled to gross exposure 1:

        w = Sigma^-1 mu - (1' Sigma^-1 mu / 1' Sigma^-1 1) Sigma^-1 1,   so 1'w = 0.

    Under isotropic or equicorrelation covariance this equals ``long_short``; it
    differs only with 'diagonal' or 'full'."""
    a = cov.solve_right(mu)
    b = cov.solve_right(np.ones((1, mu.shape[1])))
    return _gross_one(a - (a.sum(axis=1, keepdims=True) / b.sum()) * b)


def available_policies() -> list[str]:
    return sorted(_POLICIES)


def target_weights(policy: str, model: DriftModel, params, data: Transitions, cov: FittedCovariance) -> np.ndarray:
    try:
        fn = _POLICIES[policy]
    except KeyError:
        raise ValueError(f"Unknown policy {policy!r}; choose from {available_policies()}") from None
    return fn(model.drift(params, data.y, data.z), cov)
