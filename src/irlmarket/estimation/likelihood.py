"""Gaussian negative log-likelihood of one-step residuals."""

from __future__ import annotations

import numpy as np

from .covariance import FittedCovariance, fit_covariance

LOG_2PI = float(np.log(2.0 * np.pi))


def gaussian_nll(e: np.ndarray, cov: FittedCovariance) -> float:
    """-log prod_t N(e_t | 0, Sigma), with ``cov`` held fixed (e.g. out-of-sample)."""
    t, n = e.shape
    return 0.5 * (t * n * LOG_2PI + t * cov.logdet() + cov.quad(e))


def profile_nll(e: np.ndarray, structure: str) -> tuple[float, FittedCovariance]:
    """NLL with Sigma replaced by its MLE within ``structure`` (the profile likelihood)."""
    cov = fit_covariance(e, structure)
    return gaussian_nll(e, cov), cov
