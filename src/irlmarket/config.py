"""Typed experiment configuration, loadable from YAML (see configs/ for examples)."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from .data.signals import SignalSpec


@dataclass(frozen=True)
class DataConfig:
    source: str = "csv"                  # csv | yfinance
    path: str | None = None              # csv: relative to the repo root or absolute
    date_column: str | None = None
    start_date: str | None = None        # csv without dates: trading date of the first row
    calendar: str = "nyse"               # with start_date: nyse (skip exchange holidays) | business
    drop_columns: tuple[str, ...] = ()
    tickers: tuple[str, ...] = ()        # yfinance
    start: str | None = None             # sample start (also yfinance download start)
    end: str | None = None
    scale: Any = "none"                  # float | none | initial | mean
    periods_per_year: float = 252.0      # dt = 1 / periods_per_year
    missing: str = "drop_rows"           # drop_rows | drop_assets | ffill

    def __post_init__(self) -> None:
        if self.source not in ("csv", "yfinance"):
            raise ValueError(f"data.source must be 'csv' or 'yfinance', got {self.source!r}")
        if self.source == "csv" and not self.path:
            raise ValueError("data.path is required for csv data")
        if self.source == "yfinance" and not (self.tickers and self.start):
            raise ValueError("yfinance data needs data.tickers and data.start")


@dataclass(frozen=True)
class ModelConfig:
    name: str = "qed"
    params: dict = field(default_factory=dict)   # per-parameter overrides, see params.apply_overrides


@dataclass(frozen=True)
class EstimationConfig:
    covariance: str = "equicorrelation"
    maxiter: int = 5000
    std_errors: Any = "auto"
    penalties: tuple[dict, ...] = ()


@dataclass(frozen=True)
class SplitConfig:
    train_end: str | None = None         # last training date ...
    train_fraction: float | None = None  # ... or fraction of transitions

    def __post_init__(self) -> None:
        if self.train_end is not None and self.train_fraction is not None:
            raise ValueError("set split.train_end or split.train_fraction, not both")

    @property
    def at(self):
        return self.train_end if self.train_end is not None else self.train_fraction


@dataclass(frozen=True)
class BacktestConfig:
    policies: tuple[str, ...] = ("long_short", "equal_weight")
    cost_bps: float = 0.0
    periods_per_year: float = 252.0      # trading calendar for annualising (independent of the model's dt)


@dataclass(frozen=True)
class Config:
    name: str
    data: DataConfig
    signals: tuple[SignalSpec, ...] = ()
    standardize_signals: bool = False
    model: ModelConfig = field(default_factory=ModelConfig)
    estimation: EstimationConfig = field(default_factory=EstimationConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    raw: dict = field(default_factory=dict, compare=False, repr=False)

    @classmethod
    def from_dict(cls, raw: dict, default_name: str = "experiment") -> "Config":
        raw = dict(raw)
        known = {f.name for f in fields(cls)} - {"raw"}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Unknown top-level config keys: {sorted(unknown)}")
        return cls(
            name=str(raw.get("name", default_name)),
            data=_build(DataConfig, raw.get("data", {}), tuples=("drop_columns", "tickers")),
            signals=tuple(SignalSpec.from_dict(s) for s in raw.get("signals") or []),
            standardize_signals=bool(raw.get("standardize_signals", False)),
            model=_build(ModelConfig, raw.get("model", {})),
            estimation=_build(EstimationConfig, raw.get("estimation", {}), tuples=("penalties",)),
            split=_build(SplitConfig, raw.get("split", {})),
            backtest=_build(BacktestConfig, raw.get("backtest", {}), tuples=("policies",)),
            raw=raw,
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        path = Path(path)
        return cls.from_dict(yaml.safe_load(path.read_text()) or {}, default_name=path.stem)


def _build(dc, values: dict | None, tuples: tuple[str, ...] = ()):
    values = dict(values or {})
    allowed = {f.name for f in fields(dc)}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown keys for {dc.__name__}: {sorted(unknown)}; allowed {sorted(allowed)}")
    for k in tuples:
        if k in values and values[k] is not None:
            values[k] = tuple(values[k])
    for k, v in list(values.items()):
        if hasattr(v, "isoformat"):   # YAML parses bare dates into datetime.date
            values[k] = v.isoformat()
    return dc(**values)
