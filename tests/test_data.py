import numpy as np
import pandas as pd
import pytest

from irlmarket.data import SignalSpec, build_dataset, compute_signals, load_wide_csv
from irlmarket.data.signals import available_signals

ALL_SIGNALS = [
    SignalSpec("sma", "log_sma", {"window": 5}),
    SignalSpec("ema", "log_ema", {"span": 5}),
    SignalSpec("lvol", "level_volatility", {"window": 5}),
    SignalSpec("gap", "sma_gap", {"window": 5}),
    SignalSpec("mom", "momentum", {"window": 5, "skip": 1}),
    SignalSpec("xo", "ma_crossover", {"short": 3, "long": 8}),
    SignalSpec("vol", "log_volatility", {"window": 5}),
    SignalSpec("mkt", "market_momentum", {"window": 5}),
    SignalSpec("rel", "relative_momentum", {"window": 5}),
]


def test_every_registered_signal_is_covered():
    assert {s.kind for s in ALL_SIGNALS} == set(available_signals())


def test_signals_have_no_look_ahead(small_panel):
    """Changing prices after date t must not change any signal at or before t."""
    t = 150
    base = compute_signals(small_panel, ALL_SIGNALS)
    shocked = small_panel.copy()
    shocked.iloc[t + 1:] *= 1.7
    after = compute_signals(shocked, ALL_SIGNALS)
    for name in base:
        pd.testing.assert_frame_equal(base[name].iloc[: t + 1], after[name].iloc[: t + 1], obj=name)


def test_signal_values():
    x = pd.DataFrame({"A": np.exp(np.arange(10.0)), "B": np.ones(10)})
    s = compute_signals(x, [SignalSpec("gap", "sma_gap", {"window": 1}), SignalSpec("mom", "momentum", {"window": 2}),
                            SignalSpec("rel", "relative_momentum", {"window": 2})])
    assert np.allclose(s["gap"].dropna(), 0)
    assert s["mom"]["A"].iloc[5] == pytest.approx(2.0)
    assert s["rel"].iloc[5].tolist() == pytest.approx([1.0, -1.0])


def test_bad_specs():
    with pytest.raises(ValueError, match="Unknown signal kind"):
        SignalSpec("x", "nope")
    with pytest.raises(ValueError, match="identifier"):
        SignalSpec("bad name", "log_sma", {"window": 3})


def test_build_dataset_warmup_scale_and_split(small_panel):
    ds = build_dataset(small_panel, [SignalSpec("sma", "log_sma", {"window": 20})], scale="initial")
    assert ds.n_steps == len(small_panel) - 20
    assert np.allclose(ds.levels().to_numpy(), small_panel.iloc[19:].to_numpy())
    tr = ds.transitions()
    assert tr.y.shape == tr.dy.shape == (ds.n_steps, 5) and tr.z.shape == (ds.n_steps, 5, 1)

    train, test = ds.split(0.75)
    assert train.dates[-1] == test.dates[0]          # boundary shared, no transition lost
    assert train.n_steps + test.n_steps == ds.n_steps
    train2, _ = ds.split(str(train.dates[-1].date()))
    assert train2.dates[-1] == train.dates[-1]

    std_train, stats = train.standardized()
    std_test, _ = test.standardized(stats)
    assert std_train.z.mean() == pytest.approx(0, abs=1e-10)
    np.testing.assert_allclose(std_test.z, (test.z - stats[0]) / stats[1])


def test_signals_warm_up_before_start(small_panel):
    """With a start date, the moving averages use history before it, so no rows are lost."""
    start = small_panel.index[50]
    ds = build_dataset(small_panel, [SignalSpec("sma", "log_sma", {"window": 20})], start=str(start.date()))
    assert ds.dates[0] == start


def test_missing_policies(small_panel):
    p = small_panel.copy()
    p.iloc[10, :] = np.nan        # market closed
    p.iloc[20:, 2] = np.nan       # asset delisted
    rows = build_dataset(p.iloc[:, [0, 1, 3, 4]].assign(), missing="drop_rows")
    assert len(rows.dates) == len(p) - 1
    assets = build_dataset(p.iloc[11:], missing="drop_assets")
    assert "S2" not in assets.assets


def test_load_wide_csv_variants(tmp_path, small_panel):
    no_dates = tmp_path / "nodates.csv"
    small_panel.to_csv(no_dates, index=False)
    df = load_wide_csv(no_dates, start_date="2012-01-02")      # NYSE holiday (New Year observed)
    assert df.index[0] == pd.Timestamp("2012-01-03") and df.shape == small_panel.shape
    assert pd.Timestamp("2012-01-16") not in df.index          # MLK day skipped
    biz = load_wide_csv(no_dates, start_date="2012-01-02", calendar="business")
    assert biz.index[0] == pd.Timestamp("2012-01-02")

    with_dates = tmp_path / "dates.csv"
    small_panel.assign(IDX=1.0).to_csv(with_dates)
    df2 = load_wide_csv(with_dates, drop_columns=["IDX"])
    pd.testing.assert_frame_equal(df2, small_panel, check_freq=False, check_names=False)

    with pytest.raises(ValueError, match="not a date"):
        load_wide_csv(no_dates)
