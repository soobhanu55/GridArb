"""PySpark version of the calendar, lag and rolling features in src/features.py, for many price series at once.

On one machine pandas is faster at every size measured (docs/spark_benchmark.md), so the forecasting pipeline keeps using
pandas. This version is for data that no longer fits on one machine. Every window is partitioned by zone, so one
zone's prices never reach another zone's features, and the 24 h day-ahead cutoff is the same as in the pandas version.
tests/test_features_spark.py checks both versions against each other, value by value.
"""
from __future__ import annotations

import math

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from src.features import GERMAN_HOLIDAYS

CUTOFF_H = 24


def _rolling(col: str, hours: int, zone: str, agg=F.avg):
    """Aggregate of the `hours` values that end at t-24h; null until the window is full, as in pandas."""
    w = Window.partitionBy(zone).orderBy("timestamp").rowsBetween(-(CUTOFF_H + hours - 1), -CUTOFF_H)
    return F.when(F.count(col).over(w) == hours, agg(col).over(w))


def _cyclic(col: str, period: int):
    angle = F.col(col) * (2 * math.pi / period)
    return F.sin(angle), F.cos(angle)


def build_feature_frame(raw: DataFrame, zone: str = "zone") -> DataFrame:
    """raw: zone, timestamp, price_eur_mwh, load_mw. One row per zone and hour without gaps; the session time zone must be UTC."""
    if raw.sparkSession.conf.get("spark.sql.session.timeZone") != "UTC":
        raise ValueError("set spark.sql.session.timeZone to UTC: calendar features are defined on UTC hours")
    by_time = Window.partitionBy(zone).orderBy("timestamp")
    ts = F.col("timestamp")
    df = raw.withColumns({c: F.when(~F.isnan(c), F.col(c)) for c in ("price_eur_mwh", "load_mw")})  # NaN is missing, not a number
    df = df.withColumns({
        "hour": F.hour(ts), "dayofweek": F.weekday(ts), "month": F.month(ts),
        "is_weekend": (F.weekday(ts) >= 5).cast("int"),
        "is_holiday": F.to_date(ts).isin([d.isoformat() for d in GERMAN_HOLIDAYS]).cast("int"),
        **{f"price_lag_{h}h": F.lag("price_eur_mwh", h).over(by_time) for h in (24, 48, 168)},
        "price_roll_mean_24h": _rolling("price_eur_mwh", 24, zone),
        "price_roll_std_24h": _rolling("price_eur_mwh", 24, zone, F.stddev_samp),
        "price_roll_mean_168h": _rolling("price_eur_mwh", 168, zone),
        "load_lag_24h": F.lag("load_mw", 24).over(by_time),
        "load_roll_mean_168h": _rolling("load_mw", 168, zone),
    })
    cyclic = {}
    for name, col, period in (("hour", "hour", 24), ("dow", "dayofweek", 7), ("month", "month", 12)):
        cyclic[f"{name}_sin"], cyclic[f"{name}_cos"] = _cyclic(col, period)
    df = df.withColumns(cyclic)
    return df.dropna(subset=[c for c in df.columns if c not in (zone, "timestamp", "load_mw")])
