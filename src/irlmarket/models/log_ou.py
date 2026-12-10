"""Linear mean reversion in log-levels (an Ornstein-Uhlenbeck process for y = log x):

    dy = kappa (m + w.z - y) dt + sigma dW

This is the specification the Course 3 notebook fitted in practice (with dt = 1 day).
It is a useful baseline: it differs from the IRL models only in how the drift
depends on the level (linear in y rather than in e^y). It has no potential barrier,
so the Kramers analysis does not apply.
"""

from __future__ import annotations

import numpy as np

from ..data.dataset import Transitions
from ..params import ParamSpec
from .base import DriftModel


class LogOUModel(DriftModel):
    name = "log_ou"

    def core_specs(self) -> list[ParamSpec]:
        return [
            ParamSpec("kappa", 1.0, lower=0.0, description="mean-reversion speed (per unit time)"),
            ParamSpec("m", 0.0, description="constant in the target log-level"),
        ]

    def suggest_init(self, data: Transitions) -> dict[str, float]:
        # 0.5% of the gap closed per step: a slow, well-conditioned start whatever dt is
        return {"kappa": 0.005 / data.dt, "m": float(np.mean(data.y))}

    def target(self, params, z):
        return params["m"] + self.signal_term(params, z)

    def drift(self, params, y, z):
        return params["kappa"] * (self.target(params, z) - y)

    def drift_jacobian(self, params, y, z):
        kappa = params["kappa"]
        return {
            "kappa": self.target(params, z) - y,
            "m": np.broadcast_to(kappa, y.shape).astype(float),
            **self._signal_jacobian(z, factor=kappa),
        }
