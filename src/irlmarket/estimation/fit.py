"""Maximum-likelihood estimation of a drift model with a profiled covariance.

The objective is the profile NLL: for given drift parameters, Sigma is set to its
closed-form MLE within the chosen structure (``covariance.py``). Its exact
gradient is

    d NLL / d theta = sum_{t,i} G_{t,i} * d mu_{t,i} / d theta,     G = -dt * e Sigma^-1,

so fits with per-asset parameters (hundreds of free parameters) stay fast.
The optimiser minimises NLL per observation, which keeps L-BFGS-B's stopping
tolerances independent of the sample size.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ..data.dataset import Transitions
from ..models import DriftModel, make_model
from ..params import ParameterSpace, ParamSpec, apply_overrides
from .covariance import FittedCovariance, covariance_from_dict
from .likelihood import gaussian_nll, profile_nll
from .penalties import Penalty

_BAD = 1e20


class Objective:
    """Penalised profile NLL and its gradient as a function of the free-parameter vector."""

    def __init__(self, model: DriftModel, space: ParameterSpace, data: Transitions, covariance: str,
                 penalties: Sequence[Penalty] = ()):
        self.model, self.space, self.data = model, space, data
        self.covariance = covariance
        self.penalties = list(penalties)

    def residuals(self, params) -> np.ndarray:
        d = self.data
        return d.dy - self.model.drift(params, d.y, d.z) * d.dt

    def nll(self, theta: np.ndarray) -> tuple[float, FittedCovariance]:
        return profile_nll(self.residuals(self.space.unpack(theta)), self.covariance)

    def penalty(self, theta: np.ndarray, cov: FittedCovariance) -> float:
        params = self.space.unpack(theta)
        return float(sum(p(self.model, params, self.data, cov) for p in self.penalties))

    def value_and_grad(self, theta: np.ndarray, include_penalty: bool = True) -> tuple[float, np.ndarray]:
        d = self.data
        params = self.space.unpack(theta)
        e = d.dy - self.model.drift(params, d.y, d.z) * d.dt
        try:
            nll, cov = profile_nll(e, self.covariance)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            return _BAD, np.zeros_like(theta)
        if not np.isfinite(nll):
            return _BAD, np.zeros_like(theta)
        weights = -d.dt * cov.solve_right(e)
        grad = self.space.gradient(weights, self.model.drift_jacobian(params, d.y, d.z))
        if include_penalty and self.penalties:
            nll += self.penalty(theta, cov)
            grad = grad + self._penalty_grad(theta, cov)
        return nll, grad

    def _penalty_grad(self, theta, cov) -> np.ndarray:
        """Central differences of the penalty, holding Sigma at its current estimate."""
        g = np.zeros_like(theta)
        for j in range(len(theta)):
            h = 1e-6 * max(1.0, abs(theta[j]))
            tp, tm = theta.copy(), theta.copy()
            tp[j] += h
            tm[j] -= h
            g[j] = (self.penalty(tp, cov) - self.penalty(tm, cov)) / (2 * h)
        return g

    def hessian(self, theta: np.ndarray, include_penalty: bool = False) -> np.ndarray:
        """Hessian of the total NLL (optionally penalised) by central differences of the gradient."""
        n = len(theta)
        hess = np.empty((n, n))
        for j in range(n):
            h = 1e-6 * max(abs(theta[j]), 1e-2)
            tp, tm = theta.copy(), theta.copy()
            tp[j] += h
            tm[j] -= h
            gp = self.value_and_grad(tp, include_penalty)[1]
            gm = self.value_and_grad(tm, include_penalty)[1]
            hess[:, j] = (gp - gm) / (2 * h)
        return 0.5 * (hess + hess.T)


def _bound_arrays(space: ParameterSpace) -> tuple[np.ndarray, np.ndarray]:
    b = space.bounds()
    return (np.array([-np.inf if lo is None else lo for lo, _ in b]),
            np.array([np.inf if hi is None else hi for _, hi in b]))


def _newton_polish(obj: Objective, theta: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                   max_iter: int = 30) -> tuple[np.ndarray, int, bool]:
    """Damped, bound-aware Newton steps with Armijo backtracking.

    L-BFGS-B can stall on the long, narrow valleys these likelihoods have when
    signals are nearly collinear with the state (e.g. log-SMAs vs log-level).
    For the QED/GMR models the drift is linear in the parameters and the profile
    NLL is close to quadratic, so a few Newton steps reach the optimum.

    Returns (theta, steps taken, converged). Converged means the Newton model
    predicts less than 1e-6 log-likelihood units of further improvement
    (relative 1e-12 for large samples) at a point with positive-definite curvature."""
    f, g = obj.value_and_grad(theta)
    steps = 0
    tol = max(1e-6, 1e-12 * abs(f))
    for _ in range(max_iter):
        at_lo = (theta <= lo + 1e-14) & (g > 0)
        at_hi = (theta >= hi - 1e-14) & (g < 0)
        free = ~(at_lo | at_hi)
        if not free.any():
            return theta, steps, True
        H = obj.hessian(theta, include_penalty=True)[np.ix_(free, free)]
        gf = g[free]
        pd_curvature = bool(np.all(np.linalg.eigvalsh(H) > 0)) if np.all(np.isfinite(H)) else False
        # Levenberg damping until the step is a descent direction
        scale = np.abs(np.diag(H)).max() or 1.0
        for lam in (0.0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0):
            try:
                d_f = np.linalg.solve(H + lam * scale * np.eye(len(gf)), -gf)
            except np.linalg.LinAlgError:
                continue
            if np.all(np.isfinite(d_f)) and gf @ d_f < 0:
                break
        else:
            return theta, steps, False
        d = np.zeros_like(theta)
        d[free] = d_f
        slope = float(g @ d)
        if -0.5 * slope < tol:                    # predicted improvement negligible
            return theta, steps, pd_curvature
        alpha, accepted = 1.0, False
        for _ in range(40):
            cand = np.clip(theta + alpha * d, lo, hi)
            fc, gc = obj.value_and_grad(cand)
            if fc <= f + 1e-4 * alpha * slope:
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            return theta, steps, False
        theta, f, g = cand, fc, gc
        steps += 1
    return theta, steps, False


@dataclass
class FitResult:
    model: str
    signal_names: tuple[str, ...]
    assets: tuple[str, ...]
    covariance_structure: str
    dt: float
    specs: list[ParamSpec]
    params: dict[str, float | np.ndarray]
    std_errors: dict[str, float | np.ndarray] | None
    cov: FittedCovariance
    nll: float
    penalty: float
    n_obs: int
    n_steps: int
    n_free: int
    success: bool
    message: str
    n_iter: int
    meta: dict = field(default_factory=dict)

    # --- information criteria (drift params + covariance params) ---
    @property
    def n_params_total(self) -> int:
        return self.n_free + self.cov.n_params()

    @property
    def aic(self) -> float:
        return 2 * self.nll + 2 * self.n_params_total

    @property
    def bic(self) -> float:
        return 2 * self.nll + np.log(self.n_obs) * self.n_params_total

    @property
    def nll_per_obs(self) -> float:
        return self.nll / self.n_obs

    def build_model(self) -> DriftModel:
        return make_model(self.model, self.signal_names)

    @property
    def sigma2(self) -> np.ndarray:
        """Per-asset variance of dy per unit time."""
        return self.cov.diag() / self.dt

    def param_table(self) -> pd.DataFrame:
        rows = []
        for s in self.specs:
            val = self.params[s.name]
            se = None if self.std_errors is None else self.std_errors.get(s.name)
            if s.sharing == "per_asset":
                for i, a in enumerate(self.assets):
                    rows.append((s.name, a, float(val[i]), np.nan if se is None else float(se[i]), not s.is_free))
            else:
                rows.append((s.name, "all", float(val), np.nan if se is None else float(se), not s.is_free))
        df = pd.DataFrame(rows, columns=["param", "asset", "value", "std_error", "fixed"])
        df["t_stat"] = df["value"] / df["std_error"]
        return df

    def summary(self) -> str:
        tab = self.param_table()
        if (tab["asset"] != "all").any():   # per-asset params: show cross-sectional summary
            tab = tab.groupby("param", sort=False).agg(value=("value", "median"), std_error=("std_error", "median"),
                                                     n=("value", "size")).reset_index()
            head = "  (per-asset parameters shown as cross-sectional medians)\n"
        else:
            tab = tab.drop(columns=["asset"])
            head = ""
        cov_desc = self.cov.structure
        if hasattr(self.cov, "rho"):
            cov_desc += f", vol={np.sqrt(self.sigma2.mean()):.3f}, rho={self.cov.rho:.3f}"
        else:
            cov_desc += f", mean vol={np.sqrt(self.sigma2).mean():.3f}"
        lines = [
            f"model={self.model}  signals={list(self.signal_names)}  N={len(self.assets)}  T={self.n_steps}  dt={self.dt:.6g}",
            f"covariance: {cov_desc}  (vol per sqrt unit time)",
            f"converged={self.success} ({self.message}), iterations={self.n_iter}",
            f"NLL={self.nll:.2f}  NLL/obs={self.nll_per_obs:.5f}  AIC={self.aic:.1f}  BIC={self.bic:.1f}"
            + (f"  penalty={self.penalty:.3g}" if self.penalty else ""),
            head + tab.to_string(index=False, float_format=lambda v: f"{v:.6g}"),
        ]
        return "\n".join(lines)

    # --- persistence ---
    def to_dict(self) -> dict:
        def enc(v):
            return v.tolist() if isinstance(v, np.ndarray) else v
        return {
            "model": self.model, "signal_names": list(self.signal_names), "assets": list(self.assets),
            "covariance_structure": self.covariance_structure, "dt": self.dt,
            "specs": [s.__dict__ for s in self.specs],
            "params": {k: enc(v) for k, v in self.params.items()},
            "std_errors": None if self.std_errors is None else {k: enc(v) for k, v in self.std_errors.items()},
            "cov": self.cov.to_dict(), "nll": self.nll, "penalty": self.penalty, "n_obs": self.n_obs,
            "n_steps": self.n_steps, "n_free": self.n_free, "success": self.success, "message": self.message,
            "n_iter": self.n_iter, "aic": self.aic, "bic": self.bic, "meta": self.meta,
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, default=float))

    @classmethod
    def load(cls, path: str | Path) -> "FitResult":
        d = json.loads(Path(path).read_text())
        specs = [ParamSpec(**s) for s in d["specs"]]
        per_asset = {s.name for s in specs if s.sharing == "per_asset"}

        def dec(m):
            return None if m is None else {k: np.asarray(v) if k in per_asset else float(v) for k, v in m.items()}
        return cls(
            model=d["model"], signal_names=tuple(d["signal_names"]), assets=tuple(d["assets"]),
            covariance_structure=d["covariance_structure"], dt=d["dt"], specs=specs,
            params=dec(d["params"]), std_errors=dec(d["std_errors"]), cov=covariance_from_dict(d["cov"]),
            nll=d["nll"], penalty=d["penalty"], n_obs=d["n_obs"], n_steps=d["n_steps"], n_free=d["n_free"],
            success=d["success"], message=d["message"], n_iter=d["n_iter"], meta=d.get("meta", {}),
        )


def fit(
    model: DriftModel,
    data: Transitions,
    covariance: str = "equicorrelation",
    overrides: Mapping[str, Mapping] | None = None,
    penalties: Sequence[Penalty] = (),
    init: Mapping[str, float | np.ndarray] | None = None,
    assets: Sequence[str] | None = None,
    maxiter: int = 5000,
    std_errors: bool | str = "auto",
    max_se_params: int = 200,
) -> FitResult:
    """Fit ``model`` to ``data`` by (penalised) profile maximum likelihood.

    ``overrides`` adjusts parameter specs (see ``params.apply_overrides``).
    Starting values, from lowest to highest priority: spec defaults, then
    ``model.suggest_init``, then an explicit ``init`` in ``overrides``, then ``init``.
    """
    if data.z.shape[-1] != model.n_signals:
        raise ValueError(f"data has {data.z.shape[-1]} signals but the model expects {model.n_signals}")
    assets = tuple(assets) if assets is not None else tuple(str(i) for i in range(data.n_assets))
    specs = apply_overrides(model.param_specs(), overrides)
    space = ParameterSpace(specs, data.n_assets)
    obj = Objective(model, space, data, covariance, penalties)

    start = dict(model.suggest_init(data))
    start.update({k: v["init"] for k, v in (overrides or {}).items() if v and "init" in v})
    start.update(init or {})
    lo, hi = _bound_arrays(space)
    theta0 = np.clip(space.pack(start), lo, hi)

    if space.n_free:
        small = space.n_free <= max_se_params
        # diagonal preconditioning: optimise u = theta / s with unit curvature per coordinate
        s = np.ones(space.n_free)
        if small:
            d = np.diag(obj.hessian(theta0, include_penalty=True))
            s = np.where(np.isfinite(d) & (d > 0), 1.0 / np.sqrt(np.where(d > 0, d, 1.0)), 1.0)

        def f(u):
            v, g = obj.value_and_grad(u * s)
            return v, g * s

        u_bounds = [(None if not np.isfinite(a) else a / sj, None if not np.isfinite(b) else b / sj)
                    for a, b, sj in zip(lo, hi, s)]
        res = minimize(f, theta0 / s, jac=True, method="L-BFGS-B", bounds=u_bounds,
                       options={"maxiter": maxiter, "maxfun": 4 * maxiter, "ftol": 1e-15, "gtol": 1e-8})
        theta, success, message, nit = np.clip(res.x * s, lo, hi), bool(res.success), str(res.message), int(res.nit)
        if small:
            theta, newton_steps, optimal = _newton_polish(obj, theta, lo, hi)
            message = f"L-BFGS-B: {message.strip()}; Newton polish: {newton_steps} steps, " + \
                ("optimality verified" if optimal else "optimality NOT verified")
            success = optimal
    else:
        theta, success, message, nit = theta0, True, "no free parameters", 0

    params = space.unpack(theta)
    nll, cov = obj.nll(theta)
    pen = obj.penalty(theta, cov) if penalties else 0.0

    se = None
    do_se = (std_errors is True) or (std_errors == "auto" and 0 < space.n_free <= max_se_params)
    if do_se:
        se = _standard_errors(obj, space, theta)

    return FitResult(
        model=model.name, signal_names=model.signal_names, assets=assets, covariance_structure=covariance,
        dt=data.dt, specs=specs, params=params, std_errors=se, cov=cov, nll=float(nll), penalty=pen,
        n_obs=data.n_obs, n_steps=data.n_steps, n_free=space.n_free, success=success, message=message, n_iter=nit,
    )


def _standard_errors(obj: Objective, space: ParameterSpace, theta: np.ndarray):
    """Inverse observed information of the profile likelihood. NaN where the Hessian
    is not positive definite (weak identification) or the parameter sits on a bound."""
    hess = obj.hessian(theta)
    try:
        eig = np.linalg.eigvalsh(hess)
        if eig.min() <= 0:
            raise np.linalg.LinAlgError
        var = np.diag(np.linalg.inv(hess))
    except np.linalg.LinAlgError:
        var = np.full(len(theta), np.nan)
    lo, hi = _bound_arrays(space)
    on_bound = (theta <= lo + 1e-12) | (theta >= hi - 1e-12)
    se_flat = np.where(on_bound, np.nan, np.sqrt(np.maximum(var, 0.0)))
    # reuse unpack to shape the flat vector; fixed parameters get SE 0 -> mark NaN
    se = space.unpack(se_flat)
    for s in space.specs:
        if not s.is_free:
            se[s.name] = np.full(s.size(space.n_assets), np.nan) if s.sharing == "per_asset" else np.nan
    return se


def evaluate(result: FitResult, data: Transitions, model: DriftModel | None = None) -> dict[str, float]:
    """Out-of-sample NLL with the *fitted* covariance held fixed (no re-estimation on ``data``)."""
    model = model or result.build_model()
    e = data.dy - model.drift(result.params, data.y, data.z) * data.dt
    nll = gaussian_nll(e, result.cov)
    zero = gaussian_nll(data.dy, result.cov)   # no-drift benchmark under the same covariance
    return {"nll": nll, "nll_per_obs": nll / data.n_obs, "nll_per_obs_zero_drift": zero / data.n_obs,
            "loglik_gain_per_obs": (zero - nll) / data.n_obs}
