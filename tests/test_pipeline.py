import json

import pytest

from irlmarket.config import Config
from irlmarket.estimation.fit import FitResult
from irlmarket.pipeline import run


@pytest.fixture
def csv_without_dates(tmp_path, small_panel):
    path = tmp_path / "caps.csv"
    small_panel.to_csv(path, index=False)     # same layout as dja_cap.csv
    return path


def make_config(path, model="qed", **extra):
    raw = {
        "name": "t",
        "data": {"path": str(path), "start_date": "2012-01-02", "scale": "initial"},
        "signals": [{"name": "gap", "kind": "sma_gap", "window": 10},
                    {"name": "rel", "kind": "relative_momentum", "window": 10}],
        "standardize_signals": True,
        "model": {"name": model},
        "split": {"train_fraction": 0.7},
        "backtest": {"policies": ["long_short", "equal_weight"], "cost_bps": 5},
        **extra,
    }
    return Config.from_dict(raw)


@pytest.mark.parametrize("model", ["log_ou", "gmr", "qed"])
def test_end_to_end(tmp_path, csv_without_dates, model):
    out = tmp_path / "out"
    res = run(make_config(csv_without_dates, model), out_dir=out, plots=True, verbose=False)
    for f in ["config.yaml", "fit.json", "params.csv", "metrics.json", "residuals.csv", "backtest.csv", "equity.png"]:
        assert (out / f).exists(), f
    metrics = json.loads((out / "metrics.json").read_text())
    assert {"train", "test", "backtest"} <= set(metrics)
    assert metrics["backtest"]["sample"] == "test"
    assert (out / "kramers.csv").exists() == (model != "log_ou")
    assert FitResult.load(out / "fit.json").model == model
    assert res.residuals.shape[0] == 5


def test_config_validation(csv_without_dates):
    with pytest.raises(ValueError, match="Unknown top-level"):
        make_config(csv_without_dates, typo=1)
    with pytest.raises(ValueError, match="Unknown keys for SplitConfig"):
        make_config(csv_without_dates, split={"train_ende": "2012-06-01"})


def test_repo_configs_parse():
    from pathlib import Path
    for path in sorted((Path(__file__).resolve().parents[1] / "configs").glob("*.yaml")):
        Config.from_yaml(path)
