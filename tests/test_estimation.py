import numpy as np
import pytest

from conftest import simulate_model
from irlmarket.estimation import Objective, fit
from irlmarket.estimation.covariance import COVARIANCES
from irlmarket.estimation.fit import FitResult, evaluate
from irlmarket.estimation.penalties import KramersRatePenalty, RidgePenalty
from irlmarket.models import MODELS, make_model
from irlmarket.params import ParameterSpace, apply_overrides
from irlmarket.simulation import ar1_signals

TRUE = {
    "qed": {"a": 0.05, "kappa": 0.3, "g": 0.1, "w_s0": 0.4, "w_s1": -0.3},
    "gmr": {"a": 0.08, "kappa": 0.2, "g": 0.0, "w_s0": 0.4, "w_s1": -0.3},
    "log_ou": {"kappa": 2.0, "m": 0.1, "w_s0": 0.2, "w_s1": -0.1},
}


@pytest.mark.parametrize("model_name", sorted(MODELS))
@pytest.mark.parametrize("structure", sorted(COVARIANCES))
def test_analytic_gradient_matches_finite_differences(model_name, structure, rng):
    model = make_model(model_name, ["s0", "s1"])
    n = 4
    y = 0.3 * rng.standard_normal((200, n))
    data_z = ar1_signals(200, n, 2, rng=3)
    from irlmarket.data.dataset import Transitions
    data = Transitions(y, 0.01 * rng.standard_normal((200, n)), data_z, 1 / 252)
    overrides = {"kappa": {"sharing": "per_asset"}}
    space = ParameterSpace(apply_overrides(model.param_specs(), overrides), n)
    obj = Objective(model, space, data, structure)
    theta = space.pack(TRUE[model_name]) + 0.05 * rng.standard_normal(space.n_free)
    theta = np.clip(theta, 1e-3, None) if model_name == "log_ou" else theta
    _, grad = obj.value_and_grad(theta)
    num = np.empty_like(theta)
    for j in range(len(theta)):
        h = 1e-6
        tp, tm = theta.copy(), theta.copy()
        tp[j] += h
        tm[j] -= h
        num[j] = (obj.value_and_grad(tp)[0] - obj.value_and_grad(tm)[0]) / (2 * h)
    np.testing.assert_allclose(grad, num, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("model_name", ["gmr", "log_ou"])
def test_parameter_recovery(model_name):
    true = TRUE[model_name]
    model, data = simulate_model(model_name, true, n_steps=6000)
    res = fit(model, data)
    assert res.success, res.message
    for k, v in true.items():
        if k == "g":
            continue
        se = res.std_errors[k]
        assert abs(res.params[k] - v) < 4 * se + 1e-9, f"{k}: {res.params[k]} vs {v} (se {se})"
    assert res.cov.rho == pytest.approx(0.3, abs=0.05)
    assert np.sqrt(res.sigma2.mean()) == pytest.approx(0.25, rel=0.05)


def test_qed_recovery_signal_weights():
    """In QED the level coefficients are weakly identified over a short sample, but the
    signal loadings are sharp and the fit must reach a verified optimum."""
    true = TRUE["qed"]
    model, data = simulate_model("qed", true, n_steps=6000)
    res = fit(model, data)
    assert res.success, res.message
    for k in ("w_s0", "w_s1"):
        assert abs(res.params[k] - true[k]) < 4 * res.std_errors[k]
    # fit should not be worse than the truth
    space = ParameterSpace(res.specs, data.n_assets)
    obj = Objective(model, space, data, "equicorrelation")
    assert res.nll <= obj.nll(space.pack(true))[0] + 1e-6


def test_fixed_and_per_asset_parameters():
    model, data = simulate_model("gmr", TRUE["gmr"], n_steps=3000)
    res = fit(model, data, overrides={"a": {"sharing": "per_asset"}, "w_s1": {"fixed": -0.3}})
    assert res.params["a"].shape == (data.n_assets,)
    assert res.params["w_s1"] == -0.3
    assert res.n_free == data.n_assets + 2      # a[N], kappa, w_s0


def test_save_load_roundtrip(tmp_path):
    model, data = simulate_model("qed", TRUE["qed"], n_steps=500)
    res = fit(model, data, overrides={"kappa": {"sharing": "per_asset"}})
    res.save(tmp_path / "fit.json")
    back = FitResult.load(tmp_path / "fit.json")
    np.testing.assert_allclose(back.params["kappa"], res.params["kappa"])
    assert back.aic == pytest.approx(res.aic)
    np.testing.assert_allclose(back.cov.matrix(), res.cov.matrix())
    assert evaluate(back, data)["nll"] == pytest.approx(res.nll, rel=1e-10)


def test_out_of_sample_gain_is_positive_for_true_signal():
    model, data = simulate_model("gmr", TRUE["gmr"], n_steps=4000)
    res = fit(model, data)
    _, test = simulate_model("gmr", TRUE["gmr"], n_steps=2000, seed=11)
    assert evaluate(res, test)["loglik_gain_per_obs"] > 0


def test_penalties_shift_estimates():
    model, data = simulate_model("gmr", TRUE["gmr"], n_steps=2000)
    free = fit(model, data)
    ridge = fit(model, data, penalties=[RidgePenalty(weight=1e5)])
    assert abs(ridge.params["w_s0"]) < abs(free.params["w_s0"])
    with pytest.raises(TypeError):
        fit(make_model("log_ou", ["s0", "s1"]), data, penalties=[KramersRatePenalty(target=0.01, weight=1.0)])


def test_kramers_penalty_hinge_and_basin():
    """No well -> cost decreases as coefficients approach the well conditions; a well whose
    basin does not contain the data is not rewarded like a proper one."""
    from irlmarket.data.dataset import Transitions
    from irlmarket.estimation.covariance import IsotropicCov
    model = make_model("qed")
    n = 3
    data = Transitions(np.zeros((10, n)), np.zeros((10, n)), np.zeros((10, n, 0)), 1 / 252)
    cov = IsotropicCov(0.04 / 252, n)
    pen = KramersRatePenalty(target=0.01, weight=1.0)
    far = pen(model, {"a": 0.5, "kappa": 1.0, "g": -1.0}, data, cov)
    nearer = pen(model, {"a": 0.1, "kappa": 0.2, "g": -0.1}, data, cov)
    assert far > nearer > n * pen.missing_cost
    # metastable potential with the data (y = 0) inside the basin: y_barrier = log 0.177 < 0
    inside = pen(model, {"a": -0.5, "kappa": -3.0, "g": 1.0}, data, cov)
    shifted = Transitions(np.full((10, n), -3.0), data.dy, data.z, data.dt)   # data below the barrier
    outside = pen(model, {"a": -0.5, "kappa": -3.0, "g": 1.0}, shifted, cov)
    assert outside > n * pen.missing_cost and np.isfinite(inside)
