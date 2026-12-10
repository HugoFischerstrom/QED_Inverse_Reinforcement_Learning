import datetime as dt

import pandas as pd
import pytest

from irlmarket.data.calendar import nyse_holidays, nyse_trading_days

D = dt.date


def test_2010_holidays():
    assert nyse_holidays(2010) == [D(2010, 1, 1), D(2010, 1, 18), D(2010, 2, 15), D(2010, 4, 2), D(2010, 5, 31),
                                   D(2010, 7, 5), D(2010, 9, 6), D(2010, 11, 25), D(2010, 12, 24)]


@pytest.mark.parametrize("day, closed", [
    (D(2010, 12, 31), False),   # New Year 2011 on a Saturday: NYSE stays open on Dec 31
    (D(2015, 7, 3), True),      # July 4 on a Saturday -> Friday
    (D(2017, 1, 2), True),      # New Year on a Sunday -> Monday
    (D(2016, 3, 25), True),     # Good Friday
    (D(2012, 10, 29), True),    # Hurricane Sandy
    (D(2012, 10, 30), True),
    (D(2018, 12, 5), True),     # Bush day of mourning
    (D(2021, 6, 18), False),    # Juneteenth only from 2022
    (D(2022, 6, 20), True),     # Juneteenth 2022 (Sunday -> Monday)
])
def test_observance_rules(day, closed):
    assert (day in nyse_holidays(day.year)) is closed


@pytest.mark.parametrize("year, n", [(2010, 252), (2011, 252), (2012, 250), (2013, 252), (2017, 251)])
def test_trading_days_per_year(year, n):
    assert len(nyse_trading_days(f"{year}-01-01", f"{year}-12-31")) == n


def test_periods_and_errors():
    days = nyse_trading_days("2010-01-04", periods=2080)
    assert len(days) == 2080 and days[0] == pd.Timestamp("2010-01-04") and days[-1] == pd.Timestamp("2018-04-09")
    with pytest.raises(ValueError):
        nyse_trading_days("2010-01-04")
    with pytest.raises(ValueError):
        nyse_holidays(1999)
