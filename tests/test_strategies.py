import numpy as np
import pandas as pd
import pytest

from irlmarket.estimation.covariance import fit_covariance
from irlmarket.strategies import performance_metrics, run_backtest
from irlmarket.strategies.policies import _POLICIES


@pytest.mark.parametrize("policy", sorted(_POLICIES))
def test_policy_shapes_and_exposure(policy, rng):
    mu = rng.standard_normal((50, 6))
    cov = fit_covariance(rng.standard_normal((200, 6)), "full")
    w = _POLICIES[policy](mu, cov)
    assert w.shape == mu.shape and np.all(np.isfinite(w))
    if policy in ("long_short", "mean_variance"):
        np.testing.assert_allclose(w.sum(axis=1), 0, atol=1e-12)
        np.testing.assert_allclose(np.abs(w).sum(axis=1), 1)
    else:
        np.testing.assert_allclose(w.sum(axis=1), 1)


def test_backtest_returns_and_costs():
    dates = pd.bdate_range("2020-01-01", periods=4)
    dy = np.log1p(np.array([[0.01, -0.02], [0.03, 0.0], [0.0, 0.01]]))
    w = np.array([[1.0, 0.0], [0.5, 0.5], [0.5, 0.5]])
    res = run_backtest(w, dy, dates, cost_bps=10)
    gross = np.array([0.01, 0.015, 0.005])
    turnover = np.array([1.0, 1.0, 0.0])
    np.testing.assert_allclose(res.returns.to_numpy(), gross - 1e-3 * turnover)
    assert res.returns.index[0] == dates[1]
    assert res.equity.iloc[-1] == pytest.approx(np.prod(1 + res.returns.to_numpy()))


def test_metrics():
    r = np.array([0.1, -0.05, 0.02])
    m = performance_metrics(r, periods_per_year=3)
    assert m["total_return"] == pytest.approx(1.1 * 0.95 * 1.02 - 1)
    assert m["ann_return"] == pytest.approx(m["total_return"])      # exactly one "year"
    assert m["max_drawdown"] == pytest.approx(-0.05)


def test_mean_variance_equals_long_short_under_equicorrelation(rng):
    from irlmarket.simulation import equicorrelated
    mu = rng.standard_normal((20, 5))
    cov = fit_covariance(rng.multivariate_normal(np.zeros(5), equicorrelated(5, 0.2, 0.4), 300), "equicorrelation")
    np.testing.assert_allclose(_POLICIES["mean_variance"](mu, cov), _POLICIES["long_short"](mu, cov), atol=1e-12)
