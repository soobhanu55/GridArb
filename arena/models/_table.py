"""Shared by the machine-learning contestants: one row per day and quarter hour, built only from earlier days."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.holiday import AbstractHolidayCalendar, EasterMonday, GoodFriday, Holiday
from pandas.tseries.offsets import Day, Easter


class Germany(AbstractHolidayCalendar):
    rules = [Holiday("New Year", month=1, day=1), GoodFriday, EasterMonday, Holiday("Labour Day", month=5, day=1),
             Holiday("Ascension", month=1, day=1, offset=[Easter(), Day(39)]), Holiday("Whit Monday", month=1, day=1, offset=[Easter(), Day(50)]),
             Holiday("Unity Day", month=10, day=3), Holiday("Christmas", month=12, day=25), Holiday("Second Christmas Day", month=12, day=26)]


def slot_of_day(idx: pd.DatetimeIndex) -> np.ndarray:
    return idx.hour * 4 + idx.minute // 15


def day_grid(history: pd.Series) -> pd.DataFrame:
    """Days x 96 local quarter hours. The repeated autumn hour is averaged, the missing spring hour is interpolated."""
    g = history.groupby([pd.DatetimeIndex(history.index.date), slot_of_day(history.index)]).mean().unstack()
    return g.reindex(columns=range(96)).interpolate(axis=1, limit_direction="both")


def features(grid: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    full = grid.reindex(pd.date_range(grid.index[0], days[-1]))
    lag = {k: full.shift(k).loc[days] for k in (1, 2, 3, 7, 14)}
    week = full.shift(1).rolling(7).mean().loc[days]
    holidays = Germany().holidays(days[0], days[-1])
    q = np.arange(96)
    per_day = pd.DataFrame({
        "dow": days.day_of_week, "off": ((days.day_of_week == 6) | days.isin(holidays)).astype(int),
        "season_s": np.sin(2 * np.pi * days.day_of_year / 365.25), "season_c": np.cos(2 * np.pi * days.day_of_year / 365.25),
        "y_mean": lag[1].mean(axis=1).values, "y_min": lag[1].min(axis=1).values, "y_max": lag[1].max(axis=1).values,
        "y_last": lag[1][95].values, "w_mean": week.mean(axis=1).values}, index=days)
    out = per_day.loc[per_day.index.repeat(96)].reset_index(drop=True)
    out["slot"], out["slot_s"], out["slot_c"] = np.tile(q, len(days)), np.tile(np.sin(2 * np.pi * q / 96), len(days)), np.tile(np.cos(2 * np.pi * q / 96), len(days))
    for k, v in lag.items():
        out[f"lag{k}"] = v.to_numpy().ravel()
    out["week_slot"] = week.to_numpy().ravel()
    return out


def fit_predict(estimator, history: pd.Series, slots: pd.DatetimeIndex, train_days: int = 365) -> np.ndarray:
    grid = day_grid(history)
    target = pd.DatetimeIndex([pd.Timestamp(slots[0].date())])
    days = grid.index[14:][-train_days:]
    estimator.fit(features(grid, days), grid.loc[days].to_numpy().ravel())
    return estimator.predict(features(grid, target))[slot_of_day(slots)]
