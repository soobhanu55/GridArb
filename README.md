# GridArb: can you out-trade the AI?

Every morning, seven models forecast tomorrow's German power prices **before the auction closes**. Each one then plans a battery on its own forecast, and the real prices decide who earned the most. You can play against them.

**[Play and see the standings](https://gridarb.z1.web.core.windows.net)**

![The game: plan a battery day on real prices](docs/arena.png)

## Standings

180 days (29 June to 25 December 2026), replayed with only the prices known on each morning. The live count starts with the first deployment; the site shows both.

| | Model | Profit | Share of a perfect plan | Average error |
|---|---|---|---|---|
| 1 | **Chronos-2** (Amazon, pretrained, never trained on this market here) | **€97,403** | 92.5% | 29.6 €/MWh |
| 2 | TimesFM 2.5 (Google, pretrained) | €96,234 | 91.4% | 32.0 |
| 3 | XGBoost, retrained daily | €96,121 | 91.3% | 34.1 |
| 4 | Random forest, retrained daily | €95,693 | 90.9% | 34.0 |
| 5 | Linear regression, retrained daily | €95,525 | 90.7% | 33.1 |
| 6 | Copy last week | €94,291 | 89.6% | 61.3 |
| 7 | Copy yesterday | €89,390 | 84.9% | 41.9 |

- **A pretrained model wins without any training on this market.** Chronos-2 earned €3,112 more than copying last week (95% interval €2,208 to €4,467, weekly block bootstrap) and €1,282 more than XGBoost (€326 to €2,204).
- **Second place is a tie.** TimesFM and XGBoost are €113 apart, with an interval from −€692 to €762.
- **Simple is hard to beat.** Copying last week has almost twice the error of the other models and still earns 89.6% of the maximum. A battery only needs to know which hours are cheap and which are expensive.

## Enter your model

One file in `arena/models/`, one function. It is picked up automatically.

```python
# arena/models/my_model.py
NAME, KIND = "My model", "rule"          # or "machine learning", "pretrained AI"
ABOUT = "Average of the last seven days."

def forecast(history, slots):            # every price known that morning; the quarter hours to forecast
    week = history[-7 * 96:]
    by_time = week.groupby(week.index.time).mean()
    return by_time.reindex(slots.time).to_numpy()
```

```bash
pip install -r requirements-arena.txt
python -m arena.backtest web --only my_model      # replays 180 days, real prices, no account needed
python -m http.server --directory web             # see yourself on the board at localhost:8000
```

Then open a pull request. Ideas nobody has entered yet: wind and solar forecasts as inputs, a mix of the best models, a model that optimises profit instead of error.

## How it works

```
SMARD prices ──> daily job ──────────────> results as JSON ──> static website
                 (Azure Container Apps,     (Azure Storage,     (no framework, no build
                  scale to zero)             public website)     step, no cookies)
```

- **No hindsight.** A model only receives prices up to the end of the previous delivery day. Tests replace all later prices and check that no forecast moves. On live days a forecast is saved once, before 12:00 in Berlin, and the job never overwrites it.
- **The real product.** 15-minute prices on Berlin calendar days, including the 92 and 100 quarter-hour days when the clocks change.
- **A battery that could exist.** 1 MW, 4 MWh, 90% round trip. It cannot charge and discharge at once, a rule that matters as soon as prices go negative.
- **One failing model does not stop the others**, and a day with incomplete prices is skipped instead of guessed.
- **Azure without keys or servers** (`deploy/`, Terraform): the job signs in with a managed identity, runs a few minutes a day and is sized to stay in the free monthly allowance.

Not included: grid fees, taxes, battery wear and the effect of your own trades on the price. This is a forecasting contest, not trading advice. Prices: [Bundesnetzagentur | SMARD.de](https://www.smard.de), CC BY 4.0.

---

# The original study: 12 models on hourly prices

The arena grew out of this comparison. It uses hourly prices, UTC days and weekly retraining, so its numbers are not comparable with the standings above.

Real German day-ahead electricity prices, forecast with **12 models** (naive baseline, Holt-Winters, SARIMA, linear, Random Forest, XGBoost, MLP, 1D-CNN, LSTM, CNN-LSTM, Transformer), then traded through a linear-programming battery dispatch. Walk-forward validated end to end, every run tracked in **MLflow**, the best model explained with **SHAP**. Nothing mocked.

![Dashboard walkthrough](docs/demo_ui.gif)

**Why now.** Since 1 October 2025 the European day-ahead auction clears in 15-minute products instead of hourly ones ([SDAC go-live notice](https://markt.apg.at/en/news-press/sdac-go-live-of-15-minute-market-time-unit-in-day-ahead-market-coupling-successful-as-of-september-30-2025/)), and battery operators in Germany bid against those prices. This project asks the question that decides whether a forecast is worth having: does a more accurate price forecast earn more with a battery? (Here it does not, reliably.) This study still works on hourly prices; the arena above uses the 15-minute ones.

```bash
pip install -r requirements.txt
pytest -q                                # 73 tests
python scripts/precompute_results.py     # ~3-year fetch, 12 models x 180-day walk-forward, backtest, MLflow, SHAP
streamlit run app.py                     # dashboard at localhost:8501
mlflow ui --backend-store-uri sqlite:///mlflow.db   # experiment tracking at localhost:5000
```

## Results

180-day walk-forward test (weekly retrain), DE-LU day-ahead prices up to Oct 2026, 4 MWh / 1 MW battery, 179 tradeable days:

| Model | Family | MAE (€/MWh) | R² | Total P&L | % of perfect-foresight ceiling |
|---|---|---|---|---|---|
| **Random Forest** | tree | **28.23** | **0.656** | **€107,093** | 95.1% |
| XGBoost | tree | 29.87 | 0.644 | €107,040 | 95.0% |
| XGBoost + wavelet feature | tree | 29.94 | 0.644 | €106,980 | 95.0% |
| Linear Regression | baseline | 30.74 | 0.631 | €106,540 | 94.6% |
| LSTM | neural | 32.96 | 0.551 | €101,565 | 90.2% |
| CNN-LSTM | neural | 33.33 | 0.554 | €101,401 | 90.0% |
| Transformer (from scratch) | neural | 33.50 | 0.566 | €102,909 | 91.4% |
| MLP | neural | 35.06 | 0.534 | €103,726 | 92.1% |
| SARIMA | classical | 40.36 | 0.406 | €102,756 | 91.2% |
| Naive (same hour, last week) | baseline | 41.07 | 0.253 | €106,156 | 94.3% |
| 1D-CNN | neural | 47.58 | 0.273 | €97,782 | 86.8% |
| Holt-Winters | classical | 66.38 | -0.379 | €104,792 | 93.0% |
| *Perfect foresight (ceiling)* | | | | *€112,628* | *100%* |

## What the results actually say

- **Tabular tree models win, deep nets do not.** Random Forest and XGBoost beat every neural network on error *and* on profit. Five neural architectures (MLP, CNN, LSTM, CNN-LSTM, a from-scratch Transformer), all reading the same raw price window with the same no-leakage rule, land at R² 0.27 to 0.55. With ~25k hourly rows and strong lag structure, engineered lag features beat learned ones.
- **Better forecast does not mean better trading.** SARIMA, MLP, CNN, LSTM, CNN-LSTM and the Transformer all beat the naive baseline on R², yet all six made *less* money than it. The battery only needs the cheap vs. expensive hours ranked correctly within each day, not low average error.
- **The upside over a naive baseline is small.** The best model beats "same hour last week" by about €940 over 179 days (under 1% of P&L). Even the worst forecaster here (Holt-Winters, R² -0.38) still captures 93% of the ceiling, because a battery profits from the daily price shape alone. Forecast quality matters less for this strategy than it first appears.
- **A wavelet-denoised feature adds nothing.** An ablation of a causal wavelet feature against plain XGBoost: MAE 29.94 vs 29.87, P&L within €60. Reported as a null result; it stays in the repo because the ablation is the evidence.
- **SHAP:** yesterday's price at the same hour (`price_lag_24h`) drives the XGBoost forecast, about 3.5x the next feature (mean |SHAP| 34.0 vs 9.6 €/MWh).

![SHAP summary](docs/shap_summary.png)

## Engineering

- **Leak-free by construction:** every feature is built from data available at the day-ahead cutoff (t-24h and earlier), with tests that change future prices and assert features do not move. The wavelet feature denoises only a trailing window ending at t-24h.
- **One harness for all models** (`src/walk_forward.py`): tabular, sequence and classical models share the same retrain-and-predict loop. The four neural nets share one `SequenceModel` base, so windowing and scaling are identical.
- **Experiment tracking:** each model is an MLflow child run (params, MAE/RMSE/R², P&L, % of ceiling, runtime, predictions artifact) under one parent run.
- **Reproducible and fast:** seeded training, GPU if available (the LSTM walk-forward dropped from 30 min on CPU to ~70 s), CPU in CI, per-model result cache so an interrupted run resumes.
- **73 Python + 29 C++ tests + CI** (GitHub Actions): battery LP hand-calculated cases, feature causality, metrics, backtest logic, model shapes, SHAP additivity.

## Transformer and graph network, written from scratch

- **Transformer** (`src/transformer.py`): scaled dot-product attention, multi-head projections, pre-LayerNorm residual blocks and sinusoidal positions in plain PyTorch (no `nn.MultiheadAttention`), reading the 144-hour price window as 24 six-hour patches. The tests check the attention and the multi-head layer against PyTorch's own implementations with copied weights. Result in the table above: it lands with the LSTM family (MAE 33.5, 91.4% of the perfect-foresight profit), behind Random Forest and XGBoost, so on 3 years of one hourly series the extra machinery buys nothing.
- **Graph network over bidding zones** (`src/zone_gnn.py`, `scripts/gnn_study.py`, `docs/gnn_study.md`): a two-layer graph convolution over DE-LU and six neighbouring zones, written from scratch, compared with the same inputs without the graph, with the graph's edges removed, and with DE-LU alone, 5 seeds each. **Negative result:** the DE-LU-only model is the most accurate (MAE 26.4) and the graph is not reliably better than the same inputs without it (intervals include zero); coupled neighbours add little beyond DE-LU's own history. The report also states that the zone models see the full previous day, so they are only comparable with each other.

## Power BI

`powerbi/` exports the real results as a star schema (`scripts/export_powerbi.py`, tested; models, days, per-model per-day error and profit, the last 14 days of forecasts), with DAX measures (MAE, profit, percent of perfect foresight, rank by error versus rank by profit, days beating the naive baseline) and a build guide for a four-page report that makes the project's finding visible: the most accurate model is not the most profitable. A `.pbix` file cannot be generated outside Power BI Desktop, so the report is built from the guide in about 30 minutes; see [`powerbi/README.md`](powerbi/README.md).

## Warehouse (dbt + DuckDB)

`warehouse/` is an analytics-engineering layer over the star schema: staging views, three marts (a model leaderboard with both rankings and their gap, every model-day against the naive baseline, monthly profit) and 26 dbt tests on DuckDB, built in CI. Four of the tests check the numbers rather than the keys, and one of them found something real: a model can earn more than the perfect-foresight strategy on a single day, because the battery state of charge carries over between days, so only totals are bounded (details in [`warehouse/README.md`](warehouse/README.md)). The Prefect flow can run it as its last step (`with_warehouse=True`) and fails the run if a test fails.

## PySpark feature step

`src/features_spark.py` is a PySpark version of the lag, rolling and calendar features, partitioned by bidding zone, with the same 24-hour cutoff. Its tests
match it against the pandas version value by value. Measured on one machine, pandas is faster at every size up to 7.9 million rows (4.5 s against 17.6 s), so
the pipeline stays on pandas; numbers and method in [`docs/spark_benchmark.md`](docs/spark_benchmark.md).

```bash
pip install -r requirements-spark.txt      # needs Java 17 or 21
pytest -q tests/test_features_spark.py
```

## Orchestration (Prefect)

`flows/gridarb_flow.py` runs the same pipeline as `scripts/precompute_results.py` as a **Prefect flow**: the SMARD data fetch is a task with retries and backoff,
every model is its own task with a timeout and one retry, one failing model is recorded in `failed_models` without discarding the others, and each run is
logged with its parameters and timings. `python flows/gridarb_flow.py` runs it once on a local ephemeral Prefect (no server, no account); `--serve` keeps it
running on a weekly cron; `prefect server start` gives the UI. Both entry points call the shared `src/pipeline.py`, and the flow's `results.json` is
identical to the script's (checked on the real cached run). 8 flow tests run in CI (a synthetic series; retry, failure isolation, parity with the plain
pipeline). Prefect needs a newer Starlette than some other projects pin, so it lives in `requirements-orchestration.txt` and the dashboard and tests of
everything else do not depend on it.

## Spread trading study and order-book simulator

Two extensions, each with its own tests (the C++ suite has 29 tests).

- **Cross-zone spread study** (`src/spread_trading.py`, `scripts/spread_study.py`, `docs/spread_study.md`): Engle-Granger cointegration screening, OLS hedge ratio, mean-reversion half-life, z-score entry/exit, a cost-aware backtest in EUR (prices go negative, so no percentage returns), and walk-forward validation (pair re-chosen on 180 days, traded on the next 30), run on real day-ahead prices of DE-LU and six neighbouring zones. It is a methodology study: market coupling makes every spread mean-reverting and no instrument lets you trade it, so the high paper Sharpe is not an edge. The report says so, and shows walk-forward against a look-ahead run and three cost levels with block-bootstrap intervals.
- **Intraday order-book simulator** (`intraday_lob/`, C++20, CMake, GoogleTest): a price-time-priority limit order book with integer tick prices, an inventory-aware market maker and a synthetic order-flow simulator (continuous intraday power trading is an order book), with 29 tests and latency benchmarks. It is generic and synthetic, not calibrated to EPEX data. CI builds and tests it on Linux.

## Two real bugs, caught by testing

1. **LSTM training bug:** full-batch gradient descent converged so poorly it scored R² = -0.26 and took 830 s for two retrain cycles. Mini-batch training fixed both.
2. **Battery "free energy" bug:** the backtest reset battery charge to a fixed value every day instead of carrying it over, letting the optimizer "discharge for free" each morning. Caught by a flat-price-day test expecting zero profit; the buggy version returned €47 of phantom profit.

## Known simplifications

- Day boundaries are UTC days, not the CET/CEST days the real auction runs on.
- Weekly retraining, not daily. Hyperparameters are sensible defaults, not tuned; the neural nets might close some of the gap with tuning, so "deep nets lose" is a result for these settings.
- SARIMA models the daily season only; Holt-Winters uses a weekly season and no regressors.
- One 180-day window on one market and one battery. This is not a claim about live trading returns.

## Stack

Python · pandas · scikit-learn · XGBoost · PyTorch · statsmodels · PyWavelets · SHAP · MLflow · SciPy (`linprog`) · Streamlit · Plotly · pytest · GitHub Actions. Data via [SMARD](https://www.smard.de) (Bundesnetzagentur).

Design decisions, data details and the full model list in [`docs/DETAILS.md`](docs/DETAILS.md).

## Test coverage

73 Python tests, **86% line coverage** of `src/` and `flows/` (CI fails below 75%), plus 29 C++ tests for the order-book simulator. The scripts under `scripts/` and the Streamlit app are not unit-tested.
