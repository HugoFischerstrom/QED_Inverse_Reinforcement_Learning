"""Model interface.

Every model is a diffusion for the log-level y = log x of N assets:

    dy_t = mu(y_t, z_t; params) dt + dW_t,     dW_t ~ N(0, Sigma dt),

estimated from its Euler discretisation  dy = mu dt + eps,  eps ~ N(0, Sigma dt).

A model provides
  * ``core_specs``      its own parameters (signal weights w_<name> are added here)
  * ``drift``           mu as a (T, N) array
  * ``drift_jacobian``  d mu / d param for every parameter, each broadcastable to (T, N)

Models whose drift is the negative gradient of a potential (mu = -V'(y), the IRL
models) also derive from ``PotentialModel``, which unlocks the Kramers / default-rate
analysis.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar, Mapping, Sequence

import numpy as np

from ..data.dataset import Transitions
from ..params import ParamSpec

Params = Mapping[str, float | np.ndarray]


class DriftModel(ABC):
    name: ClassVar[str]

    def __init__(self, signal_names: Sequence[str] = ()):
        self.signal_names = tuple(signal_names)

    @property
    def n_signals(self) -> int:
        return len(self.signal_names)

    def weight_name(self, signal: str) -> str:
        return f"w_{signal}"

    @abstractmethod
    def core_specs(self) -> list[ParamSpec]: ...

    def param_specs(self) -> list[ParamSpec]:
        return self.core_specs() + [
            ParamSpec(self.weight_name(s), 0.0, description=f"loading on signal {s}") for s in self.signal_names
        ]

    def suggest_init(self, data: Transitions) -> dict[str, float]:
        """Data-driven starting values (used for parameters the config does not set)."""
        return {}

    def signal_term(self, params: Params, z: np.ndarray) -> np.ndarray | float:
        """sum_k w_k z_k for z with signals on the last axis."""
        if not self.signal_names:
            return 0.0
        return sum(params[self.weight_name(s)] * z[..., k] for k, s in enumerate(self.signal_names))

    @abstractmethod
    def drift(self, params: Params, y: np.ndarray, z: np.ndarray) -> np.ndarray: ...

    @abstractmethod
    def drift_jacobian(self, params: Params, y: np.ndarray, z: np.ndarray) -> dict[str, np.ndarray]: ...

    def _signal_jacobian(self, z: np.ndarray, factor=1.0) -> dict[str, np.ndarray]:
        return {self.weight_name(s): factor * z[..., k] for k, s in enumerate(self.signal_names)}

    def __repr__(self) -> str:
        return f"{type(self).__name__}(signals={list(self.signal_names)})"


class PotentialModel(DriftModel):
    """mu(y) = -dV/dy with V(y) = -A y + kappa e^y + g/2 e^{2y}, where A may depend on the signals."""

    @abstractmethod
    def potential_coefficients(self, params: Params, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(A, kappa, g) for signals ``z`` with signals on the last axis."""
