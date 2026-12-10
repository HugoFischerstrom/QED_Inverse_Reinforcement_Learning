import numpy as np
import pytest
from scipy.integrate import quad

from irlmarket.analysis.kramers import critical_points, escape_rate, potential, potential_curvature

# A metastable QED potential: g > 0, kappa < 0, A < 0
A, KAPPA, G = -0.5, -3.0, 1.0


def dV(y, A, kappa, g):
    x = np.exp(y)
    return -A + kappa * x + g * x * x


def test_critical_points():
    y_min, y_bar = critical_points(A, KAPPA, G)
    assert dV(y_min, A, KAPPA, G) == pytest.approx(0, abs=1e-12)
    assert dV(y_bar, A, KAPPA, G) == pytest.approx(0, abs=1e-12)
    assert potential_curvature(y_min, A, KAPPA, G) > 0 > potential_curvature(y_bar, A, KAPPA, G)
    assert y_bar < y_min      # the barrier sits between the well and default (x -> 0)


@pytest.mark.parametrize("params", [(0.5, 0.3, 0.0), (0.5, 0.3, 0.1), (-0.5, 3.0, 1.0), (-0.5, -0.1, 1.0)])
def test_no_well(params):
    """GMR (g = 0), the positive-A confining case and a complex-root case have no barrier."""
    y_min, y_bar = critical_points(*params)
    assert np.isnan(y_min) and np.isnan(y_bar)
    assert np.isnan(escape_rate(*params, sigma2=0.04)["rate"])


def test_vectorised():
    out = escape_rate(np.array([A, 0.5]), KAPPA, G, np.array([0.04, 0.04]))
    assert np.isfinite(out["rate"][0]) and np.isnan(out["rate"][1])


def test_kramers_matches_exact_mean_first_passage_time():
    """1/rate should match the exact mean first-passage time from the well to below the
    barrier, for dy = -V' dt + sigma dW (accurate when the barrier >> sigma^2/2)."""
    sigma2 = 0.05
    y_min, y_bar = critical_points(A, KAPPA, G)
    out = escape_rate(A, KAPPA, G, sigma2)
    assert out["barrier_over_noise"] > 10
    D = sigma2 / 2
    V = lambda y: potential(y, A, KAPPA, G) / D  # noqa: E731
    v_ref = V(y_min)
    upper = y_min + 3.0

    def inner(y):
        return quad(lambda u: np.exp(-(V(u) - v_ref)), y, upper, limit=200)[0]

    target = y_bar - 0.5   # well past the barrier: return is negligible
    tau = quad(lambda y: np.exp(V(y) - v_ref) * inner(y), target, y_min, limit=200, points=[y_bar])[0] / D
    assert 1.0 / out["rate"] == pytest.approx(tau, rel=0.1)
