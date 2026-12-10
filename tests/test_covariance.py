import numpy as np
import pytest
from scipy.optimize import minimize

from irlmarket.estimation.covariance import COVARIANCES, covariance_from_dict, fit_covariance
from irlmarket.estimation.likelihood import gaussian_nll
from irlmarket.simulation import equicorrelated


@pytest.fixture
def resid(rng):
    sigma = equicorrelated(6, 0.02, 0.4) + np.diag(np.linspace(0, 1e-4, 6))
    return rng.multivariate_normal(np.zeros(6), sigma, size=500)


@pytest.mark.parametrize("structure", sorted(COVARIANCES))
def test_structure_consistency(resid, structure):
    cov = fit_covariance(resid, structure)
    m = cov.matrix()
    assert cov.logdet() == pytest.approx(np.linalg.slogdet(m)[1], rel=1e-10)
    np.testing.assert_allclose(cov.solve_right(resid), resid @ np.linalg.inv(m), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(cov.diag(), np.diag(m))
    # exact MLE within the family => sum_t e' Sigma^-1 e = T * N
    assert cov.quad(resid) == pytest.approx(resid.size, rel=1e-8)
    again = covariance_from_dict(cov.to_dict())
    np.testing.assert_allclose(again.matrix(), m)


def test_equicorrelation_is_the_mle(resid):
    """Closed form vs direct numerical maximisation over (variance, rho)."""
    cov = fit_covariance(resid, "equicorrelation")
    n = resid.shape[1]

    def nll(p):
        v, r = np.exp(p[0]), np.tanh(p[1])
        m = v * ((1 - r) * np.eye(n) + r * np.ones((n, n)))
        s, ld = np.linalg.slogdet(m)
        return 0.5 * (len(resid) * ld + np.sum((resid @ np.linalg.inv(m)) * resid))

    best = minimize(nll, [np.log(resid.var()), 0.1], method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-10})
    assert cov.variance == pytest.approx(np.exp(best.x[0]), rel=1e-4)
    assert cov.rho == pytest.approx(np.tanh(best.x[1]), abs=1e-4)
    # and it equals the notebook's moment matching on *uncentred* moments
    s = resid.T @ resid / len(resid)
    assert cov.variance == pytest.approx(np.mean(np.diag(s)))
    assert cov.covariance == pytest.approx(np.mean(s[~np.eye(n, dtype=bool)]))


def test_gaussian_nll_matches_scipy(resid):
    from scipy.stats import multivariate_normal
    cov = fit_covariance(resid, "full")
    expected = -multivariate_normal(np.zeros(6), cov.matrix()).logpdf(resid).sum()
    assert gaussian_nll(resid, cov) == pytest.approx(expected, rel=1e-10)


def test_full_needs_more_steps_than_assets(rng):
    with pytest.raises(ValueError):
        fit_covariance(rng.standard_normal((5, 10)), "full")
