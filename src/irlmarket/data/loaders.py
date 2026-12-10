"""Load wide price / market-cap panels (rows = dates, columns = assets)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd

from .calendar import nyse_trading_days


def load_wide_csv(
    path: str | Path,
    date_column: str | None = None,
    start_date: str | None = None,
    calendar: str = "nyse",
    drop_columns: Sequence[str] = (),
) -> pd.DataFrame:
    """Read a CSV with one column per asset.

    Dates come from ``date_column`` if given. Otherwise, if ``start_date`` is
    given, trading dates are generated from it for files without a date column:
    ``calendar="nyse"`` (exchange holidays skipped) or ``"business"`` (every
    weekday, which drifts ~9 days/year). Otherwise the first column is parsed as dates.
    """
    df = pd.read_csv(path)
    if date_column is not None:
        df[date_column] = pd.to_datetime(df[date_column])
        df = df.set_index(date_column)
    elif start_date is not None:
        if calendar == "nyse":
            df.index = nyse_trading_days(start_date, periods=len(df))
        elif calendar == "business":
            df.index = pd.bdate_range(start=start_date, periods=len(df))
        else:
            raise ValueError(f"calendar must be 'nyse' or 'business', got {calendar!r}")
    else:
        first = df.columns[0]
        err = f"{path}: first column {first!r} is not a date; set data.date_column or data.start_date"
        if pd.api.types.is_numeric_dtype(df[first]):   # would silently parse as epoch nanoseconds
            raise ValueError(err)
        try:
            df[first] = pd.to_datetime(df[first], format="mixed")
        except (ValueError, TypeError) as exc:
            raise ValueError(err) from exc
        df = df.set_index(first)
    df.index.name = "date"
    missing = set(drop_columns) - set(df.columns)
    if missing:
        raise ValueError(f"drop_columns not in {path}: {sorted(missing)}")
    df = df.drop(columns=list(drop_columns)).apply(pd.to_numeric, errors="coerce")
    return df.sort_index()


def load_yfinance(tickers: Sequence[str], start: str, end: str | None = None, field: str = "Close") -> pd.DataFrame:
    """Download adjusted daily prices with yfinance (``pip install -e .[data]``).

    Yahoo only gives today's share count, not its history, so this returns
    prices, not market caps. The models are written for caps, but they apply
    to prices as long as the number of shares does not change.
    """
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("yfinance is not installed: pip install -e '.[data]'") from exc
    raw = yf.download(list(tickers), start=start, end=end, auto_adjust=True, progress=False)
    prices = raw[field] if isinstance(raw.columns, pd.MultiIndex) else raw[[field]].rename(columns={field: tickers[0]})
    prices.index.name = "date"
    return prices.sort_index()
