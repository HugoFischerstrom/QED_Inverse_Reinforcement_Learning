"""Optional penalties added to the negative log-likelihood (in total-NLL units).

    estimation:
      penalties:
        - {kind: ridge, weight: 10.0}                         # shrink signal weights
        - {kind: kramers_rate, target: 0.01, weight: 50.0}   # match a default rate

``kramers_rate`` is the regulariser the Course 4 project suggests. It pulls the
model's Kramers escape rate towards a market-implied default intensity (from CDS
spreads or ratings, per unit model time). Assets without a metastable well pay
``missing_cost`` each. This penalty is not smooth, so its gradient is computed
by finite differences.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from ..analysis.kramers import escape_rate
from ..data.dataset import Transitions
from ..models.base import DriftModel, PotentialModel
from .covariance import FittedCovariance


class Penalty:
    smooth: bool = False

    def __call__(self, model: DriftModel, params, data: Transitions, cov: FittedCovariance) -> float:
        raise NotImplementedError


@dataclass
class RidgePenalty(Penalty):
    weight: float
    names: Sequence[str] | None = None   # default: all signal weights

    def __call__(self, model, params, data, cov):
        names = self.names if self.names is not None else [model.weight_name(s) for s in model.signal_names]
        return self.weight * float(sum(np.sum(np.square(params[n])) for n in names))


@dataclass
class KramersRatePenalty(Penalty):
    """weight * sum_i (log r_i - log target_i)^2 over assets whose observed levels
    sit in a metastable well.

    An asset pays ``missing_cost`` plus hinges instead when
      * it has no well: hinge on the distance from the well conditions (A < 0,
        kappa < 0, g > 0, kappa^2 + 4 g A > 0), in units of sigma^2; or
      * its average log-level lies below the barrier (outside the basin): hinge on
        that distance. Otherwise the optimiser can place a well far from the data.
    Without the hinges the penalty would be flat there and could not pull the
    fit towards a barrier. They assume levels of order 1 (``scale: initial``)."""

    target: float | Sequence[float]
    weight: float
    missing_cost: float = 25.0

    def __call__(self, model, params, data, cov):
        if not isinstance(model, PotentialModel):
            raise TypeError(f"kramers_rate penalty needs a potential model, not {model.name}")
        sigma2 = cov.diag() / data.dt
        A, kappa, g = np.broadcast_arrays(*model.potential_coefficients(params, data.z_mean), sigma2)[:3]
        out = escape_rate(A, kappa, g, sigma2)
        rate = out["rate"]
        target = np.broadcast_to(np.asarray(self.target, dtype=float), rate.shape)
        with np.errstate(divide="ignore", invalid="ignore"):
            dev = np.log(rate) - np.log(target)
        relu = lambda v: np.maximum(v, 0.0)  # noqa: E731
        no_well = (relu(A) + relu(kappa) + relu(-g)) / sigma2 + relu(-(kappa * kappa + 4 * g * A)) / sigma2**2
        y_bar = data.y.mean(axis=0)
        outside = relu(np.nan_to_num(out["y_barrier"] - y_bar, nan=0.0))
        in_basin = np.isfinite(dev) & (outside == 0)
        cost = np.where(in_basin, dev * dev, self.missing_cost + no_well + outside)
        return self.weight * float(np.sum(cost))


PENALTIES = {"ridge": RidgePenalty, "kramers_rate": KramersRatePenalty}


def build_penalties(entries: Sequence[Mapping] | None) -> list[Penalty]:
    out = []
    for entry in entries or []:
        entry = dict(entry)
        kind = entry.pop("kind", None)
        if kind not in PENALTIES:
            raise ValueError(f"Unknown penalty kind {kind!r}; choose from {sorted(PENALTIES)}")
        out.append(PENALTIES[kind](**entry))
    return out
