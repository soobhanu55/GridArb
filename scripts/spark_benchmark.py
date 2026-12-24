"""Does Spark pay off on one machine? Times the same features in pandas and PySpark for a growing number of series.

Synthetic prices: only the size matters here. Both read the same Parquet files, compute every feature and drop the
warm-up rows. Best of two runs, Spark already started.

    pip install -r requirements-spark.txt pyarrow && python scripts/spark_benchmark.py --zones 1 7 100 300
"""
import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features import build_feature_frame
from src.features_spark import build_feature_frame as build_spark

HOURS = 156 * 7 * 24  # three years, the length of the real series


def write_zones(folder: Path, zones: int) -> None:
    idx = pd.date_range("2023-10-02", periods=HOURS, freq="h", tz="UTC").as_unit("us")
    rng = np.random.default_rng(0)
    for z in range(zones):
        pd.DataFrame({"zone": f"Z{z:04d}", "timestamp": idx, "price_eur_mwh": rng.normal(80, 40, HOURS),
                      "load_mw": rng.normal(55_000, 8_000, HOURS)}).to_parquet(folder / f"{z:04d}.parquet", index=False)


def run_pandas(folder: Path) -> int:
    raw = pd.read_parquet(folder)
    return sum(len(build_feature_frame(g.set_index("timestamp")[["price_eur_mwh", "load_mw"]].sort_index()))
               for _, g in raw.groupby("zone", observed=True))


def run_spark(spark, folder: Path) -> None:
    build_spark(spark.read.parquet(str(folder))).write.format("noop").mode("overwrite").save()


def best_of_two(fn, *args) -> float:
    times = []
    for _ in range(2):
        t = time.perf_counter()
        fn(*args)
        times.append(time.perf_counter() - t)
    return min(times)


def main() -> None:
    from pyspark.sql import SparkSession

    ap = argparse.ArgumentParser()
    ap.add_argument("--zones", type=int, nargs="+", default=[1, 7, 100, 300])
    ap.add_argument("--cores", type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args()
    spark = (SparkSession.builder.master(f"local[{args.cores}]").config("spark.sql.session.timeZone", "UTC")
             .config("spark.driver.memory", "3g").config("spark.ui.enabled", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    print(f"| Series | Rows | pandas (s) | PySpark, {args.cores} cores (s) |\n|---|---|---|---|")
    for zones in args.zones:
        with tempfile.TemporaryDirectory() as tmp:
            write_zones(Path(tmp), zones)
            print(f"| {zones} | {zones * HOURS:,} | {best_of_two(run_pandas, Path(tmp)):.2f} | "
                  f"{best_of_two(run_spark, spark, Path(tmp)):.2f} |", flush=True)


if __name__ == "__main__":
    main()
