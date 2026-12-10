"""Structured covariance matrices for the one-step residuals, and their exact MLEs.

Given residuals ``e`` of shape (T, N) that should have mean zero, each structure
has a closed-form maximum-likelihood estimate built from the *uncentred* second
moment S = e'e / T:

    isotropic        Sigma = s2 * I                     s2 = tr(S) / N
    diagonal         Sigma = diag(d)                    d  = diag(S)
    equicorrelation  Sigma = v [(1 - rho) I + rho 11']  eigenvalues on 1/sqrt(N) and its complement
    full             Sigma = S

Because each estimate is the exact MLE within its family, the profile likelihood
satisfies sum_t e_t' Sigma^-1 e_t = T * N, and its gradient in ``e`` is e Sigma^-1
(envelope theorem). ``estimation.fit`` relies on both facts.

(The Coursera notebooks matched mean-diagonal and mean-off-diagonal moments of
``np.cov``. For the equicorrelation family on uncentred moments that is exactly
this MLE.)

All quantities are per time step (variance = Sigma * dt); divide by dt for rates.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
from scipy.linalg import cho_solve, cholesky


class FittedCovariance(ABC):
    structure: ClassVar[str]
    n: int

    @abstractmethod
    def logdet(self) -> float: ...

    @abstractmethod
    def solve_right(self, e: np.ndarray) -> np.ndarray:
        """Rows of ``e`` times Sigma^-1."""

    @abstractmethod
    def matrix(self) -> np.ndarray: ...

    @abstractmethod
    def diag(self) -> np.ndarray: ...

    @abstractmethod
    def n_params(self) -> int: ...

    @abstractmethod
    def to_dict(self) -> dict: ...

    @classmethod
    @abstractmethod
    def fit(cls, e: np.ndarray) -> "FittedCovariance": ...

    def quad(self, e: np.ndarray) -> float:
        """sum_t e_t' Sigma^-1 e_t."""
        return float(np.sum(self.solve_right(e) * e))

    def correlation(self) -> np.ndarray:
        m = self.matrix()
        s = np.sqrt(np.diag(m))
        return m / np.outer(s, s)


def _check_positive(*vals: float) -> None:
    if not all(np.isfinite(v) and v > 0 for v in vals):
        raise np.linalg.LinAlgError("covariance estimate is not positive definite")


@dataclass
class IsotropicCov(FittedCovariance):
    structure: ClassVar[str] = "isotropic"
    s2: float
    n: int

    @classmethod
    def fit(cls, e):
        s2 = float(np.mean(e**2))
        _check_positive(s2)
        return cls(s2, e.shape[1])

    def logdet(self):
        return self.n * np.log(self.s2)

    def solve_right(self, e):
        return e / self.s2

    def matrix(self):
        return self.s2 * np.eye(self.n)

    def diag(self):
        return np.full(self.n, self.s2)

    def n_params(self):
        return 1

    def to_dict(self):
        return {"structure": self.structure, "s2": self.s2, "n": self.n}


@dataclass
class DiagonalCov(FittedCovariance):
    structure: ClassVar[str] = "diagonal"
    d: np.ndarray

    @property
    def n(self):
        return len(self.d)

    @classmethod
    def fit(cls, e):
        d = np.mean(e**2, axis=0)
        _check_positive(*d)
        return cls(d)

    def logdet(self):
        return float(np.sum(np.log(self.d)))

    def solve_right(self, e):
        return e / self.d

    def matrix(self):
        return np.diag(self.d)

    def diag(self):
        return self.d.copy()

    def n_params(self):
        return self.n

    def to_dict(self):
        return {"structure": self.structure, "d": self.d.tolist()}


@dataclass
class EquicorrelationCov(FittedCovariance):
    """Sigma = lam2 * I + (lam1 - lam2)/N * 11'. lam1 is the variance of the equal-weight
    ("market") direction and lam2 the variance of every direction orthogonal to it."""

    structure: ClassVar[str] = "equicorrelation"
    lam1: float
    lam2: float
    n: int

    @classmethod
    def fit(cls, e):
        t, n = e.shape
        if n == 1:
            raise ValueError("equicorrelation needs at least 2 assets; use 'isotropic'")
        f = e.sum(axis=1) / np.sqrt(n)              # projection on u = 1/sqrt(N)
        lam1 = float(np.mean(f**2))
        tr_s = float(np.sum(e**2) / t)
        lam2 = (tr_s - lam1) / (n - 1)
        _check_positive(lam1, lam2)
        return cls(lam1, lam2, n)

    @property
    def variance(self) -> float:
        return self.lam2 + (self.lam1 - self.lam2) / self.n

    @property
    def covariance(self) -> float:
        return (self.lam1 - self.lam2) / self.n

    @property
    def rho(self) -> float:
        return self.covariance / self.variance

    def logdet(self):
        return float(np.log(self.lam1) + (self.n - 1) * np.log(self.lam2))

    def solve_right(self, e):
        m = e.mean(axis=1, keepdims=True)
        return (e - m) / self.lam2 + m / self.lam1

    def matrix(self):
        return self.lam2 * np.eye(self.n) + (self.lam1 - self.lam2) / self.n * np.ones((self.n, self.n))

    def diag(self):
        return np.full(self.n, self.variance)

    def n_params(self):
        return 2

    def to_dict(self):
        return {"structure": self.structure, "lam1": self.lam1, "lam2": self.lam2, "n": self.n}


@dataclass
class FullCov(FittedCovariance):
    structure: ClassVar[str] = "full"
    s: np.ndarray
    _chol: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        try:
            self._chol = cholesky(self.s, lower=True)
        except np.linalg.LinAlgError as exc:
            raise np.linalg.LinAlgError("covariance estimate is not positive definite") from exc

    @property
    def n(self):
        return self.s.shape[0]

    @classmethod
    def fit(cls, e):
        t, n = e.shape
        if t <= n:
            raise ValueError(f"full covariance needs more time steps than assets (T={t}, N={n})")
        return cls(e.T @ e / t)

    def logdet(self):
        return float(2.0 * np.sum(np.log(np.diag(self._chol))))

    def solve_right(self, e):
        return cho_solve((self._chol, True), e.T).T

    def matrix(self):
        return self.s.copy()

    def diag(self):
        return np.diag(self.s).copy()

    def n_params(self):
        return self.n * (self.n + 1) // 2

    def to_dict(self):
        return {"structure": self.structure, "s": self.s.tolist()}


COVARIANCES: dict[str, type[FittedCovariance]] = {
    c.structure: c for c in (IsotropicCov, DiagonalCov, EquicorrelationCov, FullCov)
}


def fit_covariance(e: np.ndarray, structure: str) -> FittedCovariance:
    try:
        cls = COVARIANCES[structure]
    except KeyError:
        raise ValueError(f"Unknown covariance structure {structure!r}; choose from {sorted(COVARIANCES)}") from None
    return cls.fit(e)


def covariance_from_dict(d: dict) -> FittedCovariance:
    d = dict(d)
    structure = d.pop("structure")
    if structure == "diagonal":
        return DiagonalCov(np.asarray(d["d"]))
    if structure == "full":
        return FullCov(np.asarray(d["s"]))
    return COVARIANCES[structure](**d)
