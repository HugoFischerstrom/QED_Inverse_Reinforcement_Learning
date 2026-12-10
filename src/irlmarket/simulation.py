"""Euler-Maruyama simulation of any drift model. It is used to make synthetic data
for tests and parameter-recovery checks, and to check that a fitted model
reproduces what it was fitted to."""

from __future__ import annotations

import numpy as np

from .data.dataset import Transitions
from .models.base import DriftModel


def ar1_signals(n_steps: int, n_assets: int, n_signals: int, phi: float = 0.95, rng=None) -> np.ndarray:
    """Exogenous, persistent, unit-variance AR(1) signals of shape (n_steps, N, K)."""
    rng = np.random.default_rng(rng)
    z = np.empty((n_steps, n_assets, n_signals))
    z[0] = rng.standard_normal((n_assets, n_signals))
    s = np.sqrt(1 - phi**2)
    for t in range(1, n_steps):
        z[t] = phi * z[t - 1] + s * rng.standard_normal((n_assets, n_signals))
    return z


def simulate(model: DriftModel, params, sigma: np.ndarray, y0: np.ndarray, z: np.ndarray, dt: float,
             rng=None) -> Transitions:
    """Simulate ``len(z)`` steps with exogenous signals ``z`` (T, N, K) and per-unit-time
    covariance ``sigma`` (N, N). Returns the transitions, ready for ``fit``."""
    rng = np.random.default_rng(rng)
    n_steps, n_assets, _ = z.shape
    chol = np.linalg.cholesky(np.asarray(sigma, dtype=float) * dt)
    y = np.empty((n_steps + 1, n_assets))
    y[0] = y0
    for t in range(n_steps):
        mu = model.drift(params, y[t][None, :], z[t][None, :, :])[0]
        y[t + 1] = y[t] + mu * dt + chol @ rng.standard_normal(n_assets)
    return Transitions(y[:-1], np.diff(y, axis=0), z, dt)


def equicorrelated(n_assets: int, vol: float, rho: float) -> np.ndarray:
    return vol**2 * ((1 - rho) * np.eye(n_assets) + rho * np.ones((n_assets, n_assets)))
