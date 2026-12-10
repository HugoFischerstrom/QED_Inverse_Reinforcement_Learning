"""End-to-end experiment: data -> signals -> fit -> diagnostics -> default rates -> backtest.

Everything a run produces goes to ``results/<name>/``:

    config.yaml       the exact config used
    fit.json          FitResult (reload with FitResult.load)
    params.csv        parameter table with standard errors
    metrics.json      in-/out-of-sample likelihood, predictive and backtest metrics
    residuals.csv     per-asset residual diagnostics (training sample)
    kramers.csv       per-asset metastability / default analysis (potential models)
    backtest.csv      daily returns of each policy (test sample)
    *.png             figures
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .analysis.diagnostics import predictive_metrics, residual_table
from .analysis.kramers import kramers_table, rate_time_series
from .config import Config, DataConfig
from .data.dataset import PanelDataset, build_dataset
from .data.loaders import load_wide_csv, load_yfinance
from .estimation.fit import FitResult, evaluate, fit
from .estimation.penalties import build_penalties
from .models import PotentialModel, make_model
from .strategies.backtest import BacktestResult, run_backtest
from .strategies.policies import target_weights

ROOT = Path(__file__).resolve().parents[2]


def load_levels(cfg: DataConfig, root: Path = ROOT) -> pd.DataFrame:
    if cfg.source == "yfinance":
        return load_yfinance(cfg.tickers, start=cfg.start, end=cfg.end)
    path = Path(cfg.path)
    if not path.is_absolute():
        path = root / path
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; put the data file in data/raw/ (see README)")
    return load_wide_csv(path, date_column=cfg.date_column, start_date=cfg.start_date,
                         calendar=cfg.calendar, drop_columns=cfg.drop_columns)


def prepare_data(cfg: Config, levels: pd.DataFrame | None = None, root: Path = ROOT):
    """Build the panel and split it into train/test (test is None without a split)."""
    levels = load_levels(cfg.data, root) if levels is None else levels
    ds = build_dataset(levels, cfg.signals, periods_per_year=cfg.data.periods_per_year, scale=cfg.data.scale,
                       start=cfg.data.start, end=cfg.data.end, missing=cfg.data.missing)
    train, test = ds.split(cfg.split.at) if cfg.split.at is not None else (ds, None)
    if cfg.standardize_signals:
        train, stats = train.standardized()
        if test is not None:
            test, _ = test.standardized(stats)
    return train, test


@dataclass
class RunOutput:
    config: Config
    fit: FitResult
    train: PanelDataset
    test: PanelDataset | None
    metrics: dict
    residuals: pd.DataFrame
    kramers: pd.DataFrame | None = None
    backtests: dict[str, BacktestResult] = field(default_factory=dict)


def fit_config(cfg: Config, train: PanelDataset) -> FitResult:
    model = make_model(cfg.model.name, train.signal_names)
    result = fit(model, train.transitions(), covariance=cfg.estimation.covariance, overrides=cfg.model.params,
                 penalties=build_penalties(cfg.estimation.penalties), assets=train.assets,
                 maxiter=cfg.estimation.maxiter, std_errors=cfg.estimation.std_errors)
    result.meta.update({"name": cfg.name, "train_start": str(train.dates[0].date()),
                        "train_end": str(train.dates[-1].date()), "scale": train.scale.tolist()})
    return result


def run(cfg: Config, out_dir: Path | None = None, levels: pd.DataFrame | None = None, plots: bool = True,
        root: Path = ROOT, verbose: bool = True) -> RunOutput:
    train, test = prepare_data(cfg, levels, root)
    if verbose:
        span = f"{train.dates[0].date()}..{train.dates[-1].date()}"
        tspan = f", test {test.dates[0].date()}..{test.dates[-1].date()}" if test is not None else ""
        print(f"[{cfg.name}] {len(train.assets)} assets, train {span} ({train.n_steps} steps){tspan}")

    result = fit_config(cfg, train)
    model = result.build_model()
    tr = train.transitions()

    metrics: dict = {"train": {**evaluate(result, tr, model), **predictive_metrics(model, result.params, tr)},
                     "aic": result.aic, "bic": result.bic, "converged": result.success}
    if test is not None:
        te = test.transitions()
        metrics["test"] = {**evaluate(result, te, model), **predictive_metrics(model, result.params, te)}

    resid = residual_table(model, result.params, tr, train.assets)
    kr = kramers_table(model, result.params, tr, result.sigma2, train.assets) if isinstance(model, PotentialModel) else None
    if kr is not None:
        metrics["kramers"] = {"n_assets_with_barrier": int(kr["y_barrier"].notna().sum()),
                              "median_rate": float(kr["rate"].median()) if kr["rate"].notna().any() else None}

    bt_data = test if test is not None else train
    bt = {}
    for policy in cfg.backtest.policies:
        w = target_weights(policy, model, result.params, bt_data.transitions(), result.cov)
        bt[policy] = run_backtest(w, bt_data.transitions().dy, bt_data.dates, cfg.backtest.cost_bps,
                                  cfg.backtest.periods_per_year)
    metrics["backtest"] = {"sample": "test" if test is not None else "train (in-sample!)",
                           **{k: v.metrics for k, v in bt.items()}}

    out = RunOutput(cfg, result, train, test, metrics, resid, kr, bt)
    if verbose:
        print(result.summary())
        _print_metrics(metrics)
    if out_dir is not None:
        save(out, Path(out_dir), plots=plots)
        if verbose:
            print(f"[{cfg.name}] outputs written to {out_dir}")
    return out


def _print_metrics(m: dict) -> None:
    for split in ("train", "test"):
        if split in m:
            s = m[split]
            print(f"  {split:5s}: loglik gain/obs vs zero drift={s['loglik_gain_per_obs']:+.2e}  "
                  f"R2={s['r2_vs_zero']:+.4f}  IC={s['ic_mean']:+.4f} (t={s['ic_tstat']:.2f})  hit={s['hit_rate']:.3f}")
    for k, v in m["backtest"].items():
        if isinstance(v, dict):
            print(f"  backtest[{m['backtest']['sample']}] {k:14s} sharpe={v['sharpe']:+.2f}  "
                  f"ann_ret={v['ann_return']:+.2%}  maxDD={v['max_drawdown']:.1%}  turnover={v['avg_turnover']:.2f}")


def save(out: RunOutput, out_dir: Path, plots: bool = True) -> None:
    from . import plotting

    out_dir.mkdir(parents=True, exist_ok=True)
    # remove this pipeline's artifacts from a previous run so nothing stale survives
    for pattern in ("config.yaml", "fit.json", "params.csv", "metrics.json", "residuals.csv", "kramers.csv",
                    "backtest.csv", "equity.png", "param_*.png", "potentials.png", "default_intensity.png"):
        for old in out_dir.glob(pattern):
            old.unlink()
    (out_dir / "config.yaml").write_text(yaml.safe_dump(out.config.raw, sort_keys=False))
    out.fit.save(out_dir / "fit.json")
    out.fit.param_table().to_csv(out_dir / "params.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(out.metrics, indent=2, default=_json_default))
    out.residuals.to_csv(out_dir / "residuals.csv")
    if out.kramers is not None:
        out.kramers.to_csv(out_dir / "kramers.csv")
    if out.backtests:
        pd.DataFrame({k: v.returns for k, v in out.backtests.items()}).to_csv(out_dir / "backtest.csv")

    if not plots:
        return
    figs = {"equity.png": plotting.plot_equity_curves({k: v.equity for k, v in out.backtests.items()})}
    params = out.fit.param_table()
    for s in out.fit.specs:
        if s.sharing == "per_asset" and s.is_free:
            figs[f"param_{s.name}.png"] = plotting.plot_param_by_asset(params, s.name)
    if out.kramers is not None and out.kramers["y_barrier"].notna().any():
        figs["potentials.png"] = plotting.plot_potentials(out.kramers)
        model = out.fit.build_model()
        rates = rate_time_series(model, out.fit.params, out.train.transitions(), out.fit.sigma2)
        if np.isfinite(rates).any():
            figs["default_intensity.png"] = plotting.plot_rate_series(out.train.dates[:-1], rates, out.train.assets)
    for name, fig in figs.items():
        fig.savefig(out_dir / name, dpi=140)
        plotting.plt.close(fig)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
