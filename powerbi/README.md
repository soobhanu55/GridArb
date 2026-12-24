# Power BI report: GridArb model comparison

[`GridArb.pbix`](GridArb.pbix) opens in Power BI Desktop (free, no account needed). It holds the data, so nothing has to be loaded. To refresh it, point the
five queries at your own copy of `powerbi/data` (Transform data > Data source settings).

![Page 1: forecast error, battery profit and both ranks for 12 models](../docs/powerbi_1.jpg)
![Page 2: profit compared with the naive baseline](../docs/powerbi_2.jpg)

The rest of this page describes the data model and measures behind it.

```bash
python scripts/export_powerbi.py      # results.json + cached forecasts -> powerbi/data/*.csv (committed sample from the real run)
```

## Data model (star schema)

| Table | Grain | Key columns |
|---|---|---|
| `dim_model` | one row per forecasting model | `model_key`, `model`, `family`, `is_neural` |
| `dim_date` | one row per test day (179) | `date_key` (yyyymmdd), `date`, `month_name`, `weekday`, `is_weekend` |
| `fact_model_summary` | one row per model, whole 180-day window | `mae`, `rmse`, `r2`, `total_profit_eur`, `pct_of_perfect` |
| `fact_model_day` | model x day (2,148) | `profit_eur`, `perfect_profit_eur`, `mae`, `bias`, `pct_of_perfect_day` |
| `fact_hourly_tail` | model x hour, last 14 days | `timestamp`, `predicted`, `actual` |

Relationships (all many-to-one, single direction): each fact's `model_key` to `dim_model`; `fact_model_day[date_key]` to `dim_date`. Mark `dim_date` as the date table.

## Steps

1. **Get data**: Home > Get data > Text/CSV, load the five files from `powerbi/data` (or one Folder query), set `date_key`/`model_key` to whole numbers.
2. **Relationships**: Model view, drag the keys as above. Sort `dim_date[month_name]` by `month` and `weekday` by `weekday_number`.
3. **Measures**: paste `measures.dax` into a new `_Measures` table (the file explains each one).
4. **Pages**
   - *Which model wins*: bars of `MAE EUR/MWh` and `Profit EUR` by model, a table with `Rank By MAE`, `Rank By Profit` and `Rank Shift`, and a filter on `dim_model[family]`.
   - *Value over the baseline*: bars of `Profit vs Naive EUR`, and a table with `Pct Of Perfect` and `Days Beating Naive`.

`measures.dax` has more measures than the two pages use, for example daily error over time and actual against predicted prices for the last 14 days.

## What the numbers say (from the committed sample)

Random Forest has the lowest error (MAE 28.2 EUR/MWh) and the highest profit (95.1% of perfect foresight); the naive "same hour last week" baseline reaches 94.3% with an MAE of 41.1, and every neural model earns less than the naive baseline although four of the five have a lower error. The report is built to make that visible in one glance.

## Limits

The sample is one 180-day window of one market and one battery size; per-day errors for models whose cached forecasts are missing are blank. Daily profit is in EUR for a 1 MW / 4 MWh battery.
