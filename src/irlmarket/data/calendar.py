"""NYSE trading calendar (regular holidays + unscheduled closures), 2000 onwards.

Used to give real dates to files that have none, such as ``dja_cap.csv``. A plain
business-day range ignores exchange holidays and drifts about 9 days a year.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
from dateutil.easter import easter

# Unscheduled full-day closures
SPECIAL_CLOSURES = [
    "2001-09-11", "2001-09-12", "2001-09-13", "2001-09-14",   # 9/11
    "2004-06-11",                                             # President Reagan's funeral
    "2007-01-02",                                             # President Ford's day of mourning
    "2012-10-29", "2012-10-30",                               # Hurricane Sandy
    "2018-12-05",                                             # President G.H.W. Bush's day of mourning
    "2025-01-09",                                             # President Carter's day of mourning
]

FIRST_SUPPORTED_YEAR = 2000


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:
    """n-th (1-based) ``weekday`` (Mon=0) of the month; n = -1 for the last one."""
    if n > 0:
        first = dt.date(year, month, 1)
        return first + dt.timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))
    nxt = dt.date(year + (month == 12), month % 12 + 1, 1)
    last = nxt - dt.timedelta(days=1)
    return last - dt.timedelta(days=(last.weekday() - weekday) % 7)


def _observed(day: dt.date) -> dt.date:
    """Saturday holidays are observed the Friday before, Sunday holidays the Monday after."""
    if day.weekday() == 5:
        return day - dt.timedelta(days=1)
    if day.weekday() == 6:
        return day + dt.timedelta(days=1)
    return day


def nyse_holidays(year: int) -> list[dt.date]:
    if year < FIRST_SUPPORTED_YEAR:
        raise ValueError(f"NYSE calendar is only implemented from {FIRST_SUPPORTED_YEAR}")
    days = []
    new_year = dt.date(year, 1, 1)
    if new_year.weekday() != 5:   # NYSE does not close on Friday Dec 31 for a Saturday New Year
        days.append(_observed(new_year))
    days += [
        _nth_weekday(year, 1, 0, 3),                       # Martin Luther King Jr. Day
        _nth_weekday(year, 2, 0, 3),                       # Washington's Birthday
        easter(year) - dt.timedelta(days=2),               # Good Friday
        _nth_weekday(year, 5, 0, -1),                      # Memorial Day
        _observed(dt.date(year, 7, 4)),                    # Independence Day
        _nth_weekday(year, 9, 0, 1),                       # Labor Day
        _nth_weekday(year, 11, 3, 4),                      # Thanksgiving
        _observed(dt.date(year, 12, 25)),                  # Christmas
    ]
    if year >= 2022:
        days.append(_observed(dt.date(year, 6, 19)))       # Juneteenth
    days += [d for d in (dt.date.fromisoformat(s) for s in SPECIAL_CLOSURES) if d.year == year]
    return sorted(days)


def nyse_trading_days(start, end=None, periods: int | None = None) -> pd.DatetimeIndex:
    """NYSE trading days from ``start``: up to ``end`` or exactly ``periods`` days."""
    if (end is None) == (periods is None):
        raise ValueError("give exactly one of end or periods")
    start = pd.Timestamp(start)
    stop = pd.Timestamp(end) if end is not None else start + pd.Timedelta(days=int(periods * 1.6) + 30)
    hol = {pd.Timestamp(d) for y in range(start.year, stop.year + 1) for d in nyse_holidays(y)}
    days = pd.bdate_range(start, stop)
    days = days[~days.isin(list(hol))]
    if periods is not None:
        if len(days) < periods:
            raise RuntimeError("internal: date range too short")
        days = days[:periods]
    return pd.DatetimeIndex(days, name="date")
