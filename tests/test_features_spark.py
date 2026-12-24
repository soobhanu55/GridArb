import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyspark")
if not shutil.which("java"):
    pytest.skip("Spark needs Java", allow_module_level=True)

from pyspark.sql import SparkSession

from src.features import FEATURE_COLUMNS, build_feature_frame
from src.features_spark import build_feature_frame as build_spark


@pytest.fixture(scope="module")
def spark():
    s = (SparkSession.builder.master("local[2]").config("spark.sql.session.timeZone", "UTC")
         .config("spark.sql.shuffle.partitions", "2").config("spark.ui.enabled", "false").getOrCreate())
    yield s
    s.stop()


def series(seed: int, hours: int = 24 * 40, start: str = "2024-12-10") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=hours, freq="h", tz="UTC", name="timestamp")
    return pd.DataFrame({"price_eur_mwh": rng.normal(80, 40, hours), "load_mw": rng.normal(55_000, 8_000, hours)}, index=idx)


def to_spark(spark, zones: dict[str, pd.DataFrame]):
    long = pd.concat([df.reset_index().assign(zone=z) for z, df in zones.items()])
    return spark.createDataFrame(long.sample(frac=1, random_state=0))  # row order must not matter


def collect(df, zone: str) -> pd.DataFrame:
    out = df.where(df.zone == zone).toPandas()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    return out.set_index("timestamp").sort_index()


def test_matches_pandas_value_by_value_in_every_zone(spark):
    zones = {"DE-LU": series(1), "FR": series(2)}
    result = build_spark(to_spark(spark, zones)).cache()
    for zone, raw in zones.items():
        want, got = build_feature_frame(raw), collect(result, zone)
        assert len(want) > 500 and want["is_holiday"].any() and want["is_weekend"].any()
        assert list(got.index) == list(want.index)
        np.testing.assert_allclose(got[FEATURE_COLUMNS].to_numpy(float), want[FEATURE_COLUMNS].to_numpy(float), rtol=1e-9, atol=1e-9)


def test_missing_values_drop_the_same_rows_as_pandas(spark):
    raw = series(3)
    raw.iloc[400, 0] = np.nan
    raw.iloc[500, 1] = np.nan
    want = build_feature_frame(raw)
    assert list(collect(build_spark(to_spark(spark, {"DE-LU": raw})), "DE-LU").index) == list(want.index)


def test_changing_the_last_24_hours_does_not_change_the_last_row(spark):
    raw = series(4)
    changed = raw.copy()
    changed.iloc[-24:, :] += 1_000
    a, b = (collect(build_spark(to_spark(spark, {"DE-LU": d})), "DE-LU")[FEATURE_COLUMNS].iloc[-1] for d in (raw, changed))
    np.testing.assert_allclose(a.to_numpy(float), b.to_numpy(float), rtol=1e-12)


def test_refuses_a_session_that_is_not_utc(spark):
    df = to_spark(spark, {"DE-LU": series(5, 48)})
    spark.conf.set("spark.sql.session.timeZone", "Europe/Berlin")
    try:
        with pytest.raises(ValueError, match="UTC"):
            build_spark(df)
    finally:
        spark.conf.set("spark.sql.session.timeZone", "UTC")
