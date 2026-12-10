import numpy as np
import pandas as pd
import pytest

from irlmarket.models import make_model
from irlmarket.simulation import ar1_signals, equicorrelated, simulate


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def small_panel(rng):
    """Synthetic GBM-like level panel: 300 business days x 5 assets, no date column needed."""
    n_days, n_assets = 300, 5
    dy = 0.0003 + 0.01 * rng.standard_normal((n_days, n_assets))
    levels = 1e10 * np.exp(np.cumsum(dy, axis=0))
    return pd.DataFrame(levels, index=pd.bdate_range("2012-01-02", periods=n_days),
                        columns=[f"S{i}" for i in range(n_assets)])


def simulate_model(name, params, n_steps=4000, n_assets=6, n_signals=2, vol=0.25, rho=0.3, dt=1 / 252, y0=0.0, seed=1):
    model = make_model(name, [f"s{k}" for k in range(n_signals)])
    z = ar1_signals(n_steps, n_assets, n_signals, phi=0.9, rng=seed)
    data = simulate(model, params, equicorrelated(n_assets, vol, rho), np.full(n_assets, y0), z, dt, rng=seed + 1)
    return model, data
