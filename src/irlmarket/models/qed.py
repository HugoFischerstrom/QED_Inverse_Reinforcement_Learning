"""The IRL market models: QED and its g = 0 limit, Geometric Mean Reversion (GMR).

Course 4 ("QED") model for the level x:

    dx = kappa x (theta/kappa - x - (g/kappa) x^2) dt + x (w.z dt + sigma dW)

Ito's lemma for y = log x gives

    dy = [a + w.z - kappa e^y - g e^{2y}] dt + sigma dW,      a = theta - sigma^2 / 2
       = -V'(y) dt + sigma dW,   V(y) = -(a + w.z) y + kappa e^y + (g/2) e^{2y}.

The intercept ``a`` absorbs the Ito term, so it is estimated directly;
theta = a + sigma_i^2/2 is recovered afterwards (``analysis.kramers``).

* Course 3 (GMR / "market-optimal IRL portfolio"): g = 0, kappa > 0, so the
  mean reversion is quadratic in x.
* A metastable well with a default barrier towards x -> 0 needs g > 0,
  kappa < 0 and A = a + w.z < 0 (see docs/theory.md).

Because e^y enters the drift, parameter values depend on ``data.scale``.
"""

from __future__ import annotations

import numpy as np

from ..data.dataset import Transitions
from ..params import ParamSpec
from .base import Params, PotentialModel


class QEDModel(PotentialModel):
    name = "qed"

    def core_specs(self) -> list[ParamSpec]:
        return [
            ParamSpec("a", 0.0, description="drift intercept theta - sigma^2/2 (per unit time)"),
            ParamSpec("kappa", 0.0, description="linear-in-x mean-reversion coefficient"),
            ParamSpec("g", 0.0, description="quadratic-in-x (QED) coefficient"),
        ]

    def suggest_init(self, data: Transitions) -> dict[str, float]:
        return {"a": float(np.mean(data.dy) / data.dt)}

    def potential_coefficients(self, params: Params, z: np.ndarray):
        a = params["a"] + self.signal_term(params, z)
        return np.asarray(a, dtype=float), np.asarray(params["kappa"], dtype=float), np.asarray(params["g"], dtype=float)

    def drift(self, params, y, z):
        x = np.exp(y)
        return params["a"] + self.signal_term(params, z) - params["kappa"] * x - params["g"] * x * x

    def drift_jacobian(self, params, y, z):
        x = np.exp(y)
        return {"a": np.ones_like(y), "kappa": -x, "g": -x * x, **self._signal_jacobian(z)}


class GMRModel(QEDModel):
    """QED with g fixed at 0: the Course 3 IRL market model (Geometric Mean Reversion)."""

    name = "gmr"

    def core_specs(self) -> list[ParamSpec]:
        specs = super().core_specs()
        return [ParamSpec("g", fixed=0.0, description="fixed at 0 in GMR") if s.name == "g" else s for s in specs]
