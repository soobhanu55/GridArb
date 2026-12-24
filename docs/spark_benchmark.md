# PySpark against pandas for the feature step

`src/features_spark.py` computes the same calendar, lag and rolling features as `src/features.py` for many price series at once. The tests compare both
versions value by value (relative tolerance 1e-9), including missing values and the 24-hour cutoff.

| Series | Rows | pandas (s) | PySpark, 8 cores (s) |
|---|---|---|---|
| 1 | 26,208 | 0.03 | 0.93 |
| 7 | 183,456 | 0.15 | 1.24 |
| 100 | 2,620,800 | 1.37 | 5.76 |
| 300 | 7,862,400 | 4.53 | 17.58 |

**On one machine pandas wins at every size tested**, by about 4x at 7.9 million rows, so the forecasting pipeline stays on pandas. Spark has to shuffle
and sort the rows by zone, and pandas does this work in memory. Spark becomes the right tool when the data no longer fits on one machine. That case is not
measured here: there was no multi-node run.

Method: synthetic prices of the real length (three years, hourly), Parquet input, best of two runs, Spark session already started, 3 GB driver memory, in a
Docker container with 8 GB on a 16-thread laptop. Repeat it with `python scripts/spark_benchmark.py`.
