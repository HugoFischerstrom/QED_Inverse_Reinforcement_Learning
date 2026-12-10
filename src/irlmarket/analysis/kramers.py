"""Metastability and Kramers escape ("default") rates for potential models.

For dy = -V'(y) dt + sigma dW with V(y) = -A y + kappa e^y + (g/2) e^{2y}:

    V'(y)  = -A + kappa x + g x^2          (x = e^y)
    V''(y) = kappa x + 2 g x^2

Stationary points solve g x^2 + kappa x - A = 0. A metastable well at y = a
(V'' > 0) next to a barrier at y = b (V'' < 0) needs two positive roots. With
g > 0 (confining at large x) this means kappa < 0 and A < 0. Then V -> -infinity
as y -> -infinity, so x -> 0 (default) is where a path ends up once it crosses
the barrier.

Kramers' formula (van Kampen) gives the escape rate over the barrier:

    r = sqrt(V''(a) |V''(b)|) / (2 pi) * exp(-2 (V(b) - V(a)) / sigma^2),

which is accurate when the barrier is high: dV >> sigma^2 / 2.
Rates are per unit of model time, so per year when dt = 1/252.

All functions are vectorised and return NaN where there is no well.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.dataset import Transitions


def potential(y, A, kappa, g):
    x = np.exp(y)
    return -A * y + kappa * x + 0.5 * g * x * x


def potential_curvature(y, A, kappa, g):
    x = np.exp(y)
    return kappa * x + 2.0 * g * x * x


def critical_points(A, kappa, g) -> tuple[np.ndarray, np.ndarray]:
    """(y_min, y_barrier) of the metastable well, NaN where none exists."""
    A, kappa, g = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (A, kappa, g)))
    nan = np.full(A.shape, np.nan)
    disc = kappa * kappa + 4.0 * g * A
    has_two = (g != 0) & (disc > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        sq = np.sqrt(np.where(has_two, disc, 0.0))
        x1 = np.where(has_two, (-kappa + sq) / (2.0 * g), np.nan)
        x2 = np.where(has_two, (-kappa - sq) / (2.0 * g), np.nan)
        ok = has_two & (x1 > 0) & (x2 > 0)
        y1, y2 = np.log(np.where(ok, x1, np.nan)), np.log(np.where(ok, x2, np.nan))
    c1 = potential_curvature(y1, A, kappa, g)
    y_min = np.where(ok, np.where(c1 > 0, y1, y2), nan)
    y_bar = np.where(ok, np.where(c1 > 0, y2, y1), nan)
    return y_min, y_bar


def escape_rate(A, kappa, g, sigma2) -> dict[str, np.ndarray]:
    """Kramers rate and its ingredients. ``sigma2`` is the variance of dy per unit time."""
    y_min, y_bar = critical_points(A, kappa, g)
    dv = potential(y_bar, A, kappa, g) - potential(y_min, A, kappa, g)
    pref = np.sqrt(potential_curvature(y_min, A, kappa, g) * np.abs(potential_curvature(y_bar, A, kappa, g))) / (2 * np.pi)
    rate = pref * np.exp(-2.0 * dv / sigma2)
    return {
        "y_min": y_min,
        "y_barrier": y_bar,
        "barrier_height": dv,
        "barrier_over_noise": dv / (0.5 * np.asarray(sigma2)),
        "rate": rate,
    }


def kramers_table(model, params, data: Transitions, sigma2: np.ndarray, assets, horizon: float = 1.0) -> pd.DataFrame:
    """Per-asset default analysis with signals at their time-average.

    ``sigma2`` is the per-asset variance per unit time (diag(Sigma) / dt).
    ``horizon`` (model time units) turns the rate into a default probability
    1 - exp(-rate * horizon), which is meaningful only when ``barrier_over_noise`` is large.
    """
    A, kappa, g = model.potential_coefficients(params, data.z_mean)
    A, kappa, g = np.broadcast_arrays(A, kappa, g)
    out = escape_rate(A, kappa, g, sigma2)
    df = pd.DataFrame({"A": A, "kappa": kappa, "g": g, "sigma2": sigma2, **out}, index=list(assets))
    df["theta"] = A + 0.5 * sigma2   # theta + w.z_bar: undoes the Ito shift a = theta - sigma^2/2
    df["y_last"] = data.y[-1]
    df["distance_to_barrier"] = df["y_last"] - df["y_barrier"]
    df["kramers_valid"] = df["barrier_over_noise"] > 5.0
    df[f"default_prob_{horizon:g}"] = 1.0 - np.exp(-df["rate"] * horizon)
    df.index.name = "asset"
    return df


def rate_time_series(model, params, data: Transitions, sigma2: np.ndarray) -> np.ndarray:
    """(T, N) Kramers rate using each date's signals: a market-implied default intensity."""
    A, kappa, g = model.potential_coefficients(params, data.z)
    A, kappa, g = np.broadcast_arrays(A, kappa, g)
    return escape_rate(A, kappa, g, sigma2)["rate"]
