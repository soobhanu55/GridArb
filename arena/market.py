"""Quarter-hourly day-ahead prices for Germany/Luxembourg from SMARD (Bundesnetzagentur, CC BY 4.0).

A delivery day is a Berlin calendar day, as in the real auction. It has 96 quarter hours, 92 or 100 on clock-change days.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta

import pandas as pd
import requests

TZ = "Europe/Berlin"
GATE_HOUR = 12  # bids for the next delivery day must be in by noon
FIRST_QUARTER_HOUR_DAY = date(2025, 10, 1)  # before this day the auction was hourly
URL = "https://www.smard.de/app/chart_data/4169/DE-LU/"


def _get(path: str) -> dict:
    for attempt in range(4):
        try:
            r = requests.get(URL + path, timeout=30)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def fetch_prices(since: date = FIRST_QUARTER_HOUR_DAY) -> pd.Series:
    """EUR/MWh per quarter hour, indexed by Berlin time, from `since` to the latest published day."""
    start_ms = pd.Timestamp(since, tz=TZ).timestamp() * 1000
    weeks = [w for w in _get("index_quarterhour.json")["timestamps"] if w > start_ms - 8 * 86_400_000]
    with ThreadPoolExecutor(4) as pool:
        parts = pool.map(lambda w: _get(f"4169_DE-LU_quarterhour_{w}.json")["series"], weeks)
    rows = {ms: price for part in parts for ms, price in part if price is not None and ms >= start_ms}
    s = pd.Series(rows, dtype=float).sort_index()
    s.index = pd.to_datetime(s.index, unit="ms", utc=True).tz_convert(TZ)
    return s


def slots(day: date) -> pd.DatetimeIndex:
    start = pd.Timestamp(day, tz=TZ)
    return pd.date_range(start, pd.Timestamp(day + timedelta(days=1), tz=TZ), freq="15min", inclusive="left")


def gate_closure(day: date) -> pd.Timestamp:
    return pd.Timestamp(datetime(day.year, day.month, day.day, GATE_HOUR), tz=TZ) - pd.DateOffset(days=1)


def known_before(prices: pd.Series, day: date) -> pd.Series:
    """What a trader knows on the morning before `day`: every price up to the end of the previous delivery day."""
    return prices[prices.index < pd.Timestamp(day, tz=TZ)]


def actual(prices: pd.Series, day: date) -> pd.Series | None:
    """The auction result for `day`, or None while it is not fully published."""
    s = prices.reindex(slots(day))
    return None if s.isna().any() else s
