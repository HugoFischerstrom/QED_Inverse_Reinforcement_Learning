"""Named model parameters and their packing into the optimiser's flat vector.

Every model declares its parameters as ``ParamSpec`` objects. A config can then,
per parameter, change the starting value or bounds, fix it to a constant, or
let it vary by asset (``sharing: per_asset``) instead of being one value shared
by all assets (``sharing: global``, the Coursera setting).

Unpacked values are a ``float`` for global parameters and an ``(N,)`` array for
per-asset ones, so both broadcast against ``(T, N)`` panels.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping, Sequence

import numpy as np

SHARING = ("global", "per_asset")
_OVERRIDE_KEYS = {"init", "lower", "upper", "bounds", "sharing", "fixed"}


@dataclass(frozen=True)
class ParamSpec:
    name: str
    init: float = 0.0
    lower: float | None = None
    upper: float | None = None
    sharing: str = "global"
    fixed: float | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if self.sharing not in SHARING:
            raise ValueError(f"{self.name}: sharing must be one of {SHARING}, got {self.sharing!r}")
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            raise ValueError(f"{self.name}: lower bound {self.lower} > upper bound {self.upper}")

    @property
    def is_free(self) -> bool:
        return self.fixed is None

    def size(self, n_assets: int) -> int:
        return n_assets if self.sharing == "per_asset" else 1


def apply_overrides(specs: Sequence[ParamSpec], overrides: Mapping[str, Mapping] | None) -> list[ParamSpec]:
    """Return ``specs`` with config overrides applied, e.g. ``{"g": {"fixed": 0.0}}``."""
    overrides = dict(overrides or {})
    by_name = {s.name: s for s in specs}
    unknown = set(overrides) - set(by_name)
    if unknown:
        raise ValueError(f"Unknown parameters {sorted(unknown)}; this model has {sorted(by_name)}")
    out = []
    for spec in specs:
        ov = dict(overrides.get(spec.name) or {})
        bad = set(ov) - _OVERRIDE_KEYS
        if bad:
            raise ValueError(f"{spec.name}: unknown override keys {sorted(bad)}; allowed {sorted(_OVERRIDE_KEYS)}")
        if "bounds" in ov:
            ov["lower"], ov["upper"] = ov.pop("bounds")
        out.append(replace(spec, **ov) if ov else spec)
    return out


class ParameterSpace:
    """Maps between ``{name: value}`` and the flat vector of free parameters."""

    def __init__(self, specs: Sequence[ParamSpec], n_assets: int):
        names = [s.name for s in specs]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate parameter names in {names}")
        self.specs = list(specs)
        self.n_assets = n_assets
        self._slices: dict[str, slice] = {}
        offset = 0
        for s in self.specs:
            if s.is_free:
                k = s.size(n_assets)
                self._slices[s.name] = slice(offset, offset + k)
                offset += k
        self.n_free = offset

    @property
    def names(self) -> list[str]:
        return [s.name for s in self.specs]

    def unpack(self, theta: np.ndarray) -> dict[str, float | np.ndarray]:
        theta = np.asarray(theta, dtype=float)
        out: dict[str, float | np.ndarray] = {}
        for s in self.specs:
            if s.is_free:
                val = theta[self._slices[s.name]]
            else:
                val = np.full(s.size(self.n_assets), float(s.fixed))
            out[s.name] = val.copy() if s.sharing == "per_asset" else float(val[0])
        return out

    def pack(self, values: Mapping[str, float | np.ndarray] | None = None) -> np.ndarray:
        """Flat vector from named values; parameters not given start at ``spec.init``."""
        values = values or {}
        theta = np.empty(self.n_free)
        for s in self.specs:
            if s.is_free:
                v = values.get(s.name, s.init)
                theta[self._slices[s.name]] = np.broadcast_to(np.asarray(v, dtype=float), (s.size(self.n_assets),))
        return theta

    def bounds(self) -> list[tuple[float | None, float | None]]:
        out = []
        for s in self.specs:
            if s.is_free:
                out.extend([(s.lower, s.upper)] * s.size(self.n_assets))
        return out

    def labels(self, assets: Sequence[str] | None = None) -> list[str]:
        assets = list(assets) if assets is not None else [str(i) for i in range(self.n_assets)]
        out = []
        for s in self.specs:
            if s.is_free:
                out.extend([f"{s.name}[{a}]" for a in assets] if s.sharing == "per_asset" else [s.name])
        return out

    def gradient(self, weights: np.ndarray, jacobian: Mapping[str, np.ndarray]) -> np.ndarray:
        """Chain rule: d(objective)/d(theta) given ``weights`` = d(objective)/d(mu) on the (T, N) panel
        and ``jacobian[name]`` = d(mu)/d(param), also (T, N)."""
        grad = np.zeros(self.n_free)
        for s in self.specs:
            if not s.is_free:
                continue
            contrib = weights * np.broadcast_to(jacobian[s.name], weights.shape)
            grad[self._slices[s.name]] = contrib.sum(axis=0) if s.sharing == "per_asset" else contrib.sum()
        return grad
