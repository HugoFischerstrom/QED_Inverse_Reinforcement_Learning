import numpy as np
import pytest

from irlmarket.params import ParameterSpace, ParamSpec, apply_overrides


def specs():
    return [ParamSpec("a", 1.0), ParamSpec("k", 2.0, lower=0.0, sharing="per_asset"), ParamSpec("g", fixed=0.5)]


def test_pack_unpack_roundtrip():
    sp = ParameterSpace(specs(), n_assets=3)
    assert sp.n_free == 4
    theta = np.array([0.1, 1.0, 2.0, 3.0])
    p = sp.unpack(theta)
    assert p["a"] == pytest.approx(0.1)
    np.testing.assert_allclose(p["k"], [1, 2, 3])
    assert p["g"] == 0.5                       # fixed: not in the free vector
    np.testing.assert_allclose(sp.pack(p), theta)


def test_defaults_bounds_labels():
    sp = ParameterSpace(specs(), n_assets=2)
    np.testing.assert_allclose(sp.pack(), [1.0, 2.0, 2.0])
    assert sp.bounds() == [(None, None), (0.0, None), (0.0, None)]
    assert sp.labels(["X", "Y"]) == ["a", "k[X]", "k[Y]"]


def test_gradient_reduction():
    sp = ParameterSpace(specs(), n_assets=2)
    w = np.ones((4, 2))
    jac = {"a": np.full((4, 2), 2.0), "k": np.arange(8.0).reshape(4, 2)}
    np.testing.assert_allclose(sp.gradient(w, jac), [16.0, 0 + 2 + 4 + 6, 1 + 3 + 5 + 7])


def test_overrides():
    out = apply_overrides(specs(), {"a": {"bounds": [-1, 1], "sharing": "per_asset"}, "g": {"fixed": None}})
    a, _, g = out
    assert (a.lower, a.upper, a.sharing) == (-1, 1, "per_asset")
    assert g.is_free
    with pytest.raises(ValueError, match="Unknown parameters"):
        apply_overrides(specs(), {"nope": {}})
    with pytest.raises(ValueError, match="unknown override keys"):
        apply_overrides(specs(), {"a": {"bogus": 1}})
