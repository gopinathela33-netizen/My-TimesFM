# CSV Forecasting with My-TimesFM

This guide uses the existing TimesFM 2.5 integration in this repository. It does not create a separate forecasting engine.

## 1. Prepare your data

Create a CSV with one row per equally spaced observation. Example:

```csv
Date,Close
2026-12-10,4320.50
2026-12-11,4335.20
2026-12-12,4341.80
2026-12-15,4350.10
2026-12-16,4362.40
```

The example has only five observations and intentionally triggers a warning. It demonstrates the input format, not a reliable market forecast. For real evaluation, collect a longer, consistently sampled history (ideally at least 30 observations, preferably hundreds where available). Do not mix daily, weekly, and intraday observations in one series.

For market data, use a consistent source and consistent price definition (for example, the same exchange/contract and same close convention). Record currency and units in the dataset notes.

## 2. Install dependencies

From the repository root, with your virtual environment active:

```bash
python -m pip install -e ".[torch]"
python -m pip install pandas
```

The first forecast downloads Google's TimesFM 2.5 pretrained checkpoint from Hugging Face. The checkpoint is large; allow time and disk space for the download.

## 3. Run a one-step gold-price example

```bash
python timesfm-forecasting/scripts/timesfm_forecasting_csv.py data/gold_prices_example.csv \
  --date-col Date \
  --value-cols Close \
  --freq B \
  --horizon 1 \
  --output outputs/gold_next_session.csv
```

Use `--freq B` when each row represents a business/trading session. Use `--freq D` for calendar-day observations. The next business date is generated from the last date in the CSV; holidays are not automatically excluded.

To skip only the optional machine preflight after checking your environment yourself, add `--skip-check`.

## 4. Forecast multiple columns

```bash
python timesfm-forecasting/scripts/timesfm_forecasting_csv.py data/market.csv \
  --date-col Date --value-cols Close,Volume --freq B --horizon 5 \
  --output outputs/market_forecast.csv
```

Each selected column is forecast as its own univariate series. This is not the same as joint multivariate forecasting or using external drivers.

## 5. Output

The CSV contains the point forecast, median and prediction quantiles (80% and 90% central intervals), forecast step, generated date, and last observed date. These intervals describe model uncertainty; they are not guarantees and do not represent all market risks.

## 6. Evaluate before using

A forecast should be tested on historical holdout windows: hide the last several known observations, forecast them using only earlier data, and compare predictions with actuals using MAE, RMSE, and MAPE (when values are non-zero). Repeat across multiple cutoffs. Never judge a forecasting model from one successful-looking example.

## Model and licensing note

This workflow uses TimesFM 2.5 weights. Google's current open-source repository lists TimesFM 3.0 as the newest model, but the downloaded/self-hosted 3.0 weights have a non-commercial license. The 2.5 checkpoint is Apache-2.0. Before changing model versions or using a model in a commercial product, re-check the upstream license and terms.
