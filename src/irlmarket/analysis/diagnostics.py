"""Residual diagnostics and predictive power of the fitted drift."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..data.dataset import Transitions
from ..models.base import DriftModel


def residuals(model: DriftModel, params, data: Transitions) -> np.ndarray:
    return data.dy - model.drift(params, data.y, data.z) * data.dt


def residual_table(model: DriftModel, params, data: Transitions, assets) -> pd.DataFrame:
    """Per-asset residual statistics. The Gaussian model assumes skew ~ 0, excess kurtosis ~ 0, acf1 ~ 0."""
    e = residuals(model, params, data)
    ec = e - e.mean(axis=0)
    acf1 = np.sum(ec[1:] * ec[:-1], axis=0) / np.sum(ec * ec, axis=0)
    jb = np.array([stats.jarque_bera(e[:, i]).pvalue for i in range(e.shape[1])])
    return pd.DataFrame({
        "mean_ann": e.mean(axis=0) / data.dt,
        "vol_ann": e.std(axis=0) / np.sqrt(data.dt),
        "skew": stats.skew(e, axis=0),
        "excess_kurtosis": stats.kurtosis(e, axis=0),
        "acf1": acf1,
        "acf1_sq": _acf1(e**2),
        "jarque_bera_p": jb,
    }, index=pd.Index(list(assets), name="asset"))


def _acf1(a: np.ndarray) -> np.ndarray:
    ac = a - a.mean(axis=0)
    return np.sum(ac[1:] * ac[:-1], axis=0) / np.sum(ac * ac, axis=0)


def predictive_metrics(model: DriftModel, params, data: Transitions) -> dict[str, float]:
    """How well does the drift forecast next-step moves?

    * r2_vs_zero: 1 - SSE(model) / SSE(zero drift), pooled over all observations
    * ic_mean / ic_tstat: average cross-sectional Spearman correlation between the forecast
      mu_t and the realised dy_t (the usual "information coefficient" in cross-sectional trading)
    * hit_rate: share of observations where sign(forecast, demeaned cross-sectionally)
      matches sign(dy, demeaned cross-sectionally)
    """
    mu = model.drift(params, data.y, data.z) * data.dt
    e = data.dy - mu
    r2 = 1.0 - np.sum(e * e) / np.sum(data.dy**2)

    mu_c = mu - mu.mean(axis=1, keepdims=True)
    dy_c = data.dy - data.dy.mean(axis=1, keepdims=True)
    if data.n_assets > 2:
        ranks_mu = stats.rankdata(mu, axis=1)
        ranks_dy = stats.rankdata(data.dy, axis=1)
        rm = ranks_mu - ranks_mu.mean(axis=1, keepdims=True)
        rd = ranks_dy - ranks_dy.mean(axis=1, keepdims=True)
        denom = np.sqrt(np.sum(rm * rm, axis=1) * np.sum(rd * rd, axis=1))
        ic = np.where(denom > 0, np.sum(rm * rd, axis=1) / np.where(denom > 0, denom, 1.0), np.nan)
        ic = ic[np.isfinite(ic)]
        ic_mean = float(ic.mean()) if ic.size else np.nan
        ic_t = float(ic_mean / (ic.std(ddof=1) / np.sqrt(ic.size))) if ic.size > 1 and ic.std() > 0 else np.nan
    else:
        ic_mean = ic_t = np.nan
    hit = float(np.mean(np.sign(mu_c) == np.sign(dy_c)))
    return {"r2_vs_zero": float(r2), "ic_mean": ic_mean, "ic_tstat": ic_t, "hit_rate": hit}
