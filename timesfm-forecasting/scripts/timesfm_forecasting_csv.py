#!/usr/bin/env python3
"""Forecast one or more CSV time series with Google's TimesFM 2.5.

Example:
  python timesfm-forecasting/scripts/timesfm_forecasting_csv.py data/gold_prices_example.csv \
      --date-col Date --value-cols Close --freq B --horizon 1 \
      --output outputs/gold_next_session.csv

The first run downloads the pretrained TimesFM 2.5 checkpoint from Hugging Face.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MODEL_NAME = "google/timesfm-2.5-200m-pytorch"
MAX_HORIZON = 256
MIN_RECOMMENDED_OBSERVATIONS = 30


def load_csv(
    path: str | Path,
    date_col: str | None = None,
    value_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str], str | None]:
    """Read and validate a time-series CSV without silently shifting its time grid."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError("The input CSV has a header but no data rows.")

    if date_col:
        if date_col not in df.columns:
            raise ValueError(
                f"Date column {date_col!r} not found. Available columns: {list(df.columns)}"
            )
        parsed = pd.to_datetime(df[date_col], errors="coerce")
        if parsed.isna().any():
            bad_rows = (parsed[parsed.isna()].index + 2).tolist()[:5]
            raise ValueError(f"Invalid/missing dates in CSV row(s): {bad_rows}")
        df[date_col] = parsed
        if df[date_col].duplicated().any():
            duplicates = df.loc[df[date_col].duplicated(), date_col].astype(str).tolist()[:5]
            raise ValueError(f"Duplicate dates found: {duplicates}")
        df = df.sort_values(date_col).reset_index(drop=True)

    if value_cols is None:
        value_cols = [
            col for col in df.columns
            if col != date_col and pd.api.types.is_numeric_dtype(df[col])
        ]
    if not value_cols:
        raise ValueError("No value columns selected. Use --value-cols COLUMN[,COLUMN].")

    missing = [col for col in value_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Value column(s) not found: {missing}. Available: {list(df.columns)}")

    for col in value_cols:
        original = df[col]
        numeric = pd.to_numeric(original, errors="coerce")
        invalid = original.notna() & numeric.isna()
        if invalid.any():
            rows = (df.index[invalid] + 2).tolist()[:5]
            raise ValueError(f"Non-numeric values in {col!r}, CSV row(s): {rows}")
        values = numeric.to_numpy(dtype=np.float64)
        if np.isinf(values).any():
            raise ValueError(f"Infinite values are not allowed in column {col!r}.")
        if np.isnan(values).all():
            raise ValueError(f"Column {col!r} has no observed numeric values.")
        df[col] = numeric.astype(float)

    if len(df) < MIN_RECOMMENDED_OBSERVATIONS:
        print(
            f"WARNING: only {len(df)} observations supplied. "
            f"Forecasts can run, but {MIN_RECOMMENDED_OBSERVATIONS}+ "
            "well-spaced observations are recommended for a more meaningful evaluation."
        )
    return df, value_cols, date_col


def make_future_dates(
    df: pd.DataFrame,
    date_col: str | None,
    horizon: int,
    freq: str | None = None,
) -> list[pd.Timestamp] | list[int]:
    """Generate future timestamps; require an explicit frequency when it is ambiguous."""
    if not date_col:
        return list(range(1, horizon + 1))

    dates = pd.DatetimeIndex(df[date_col])
    chosen_freq = freq or pd.infer_freq(dates)
    if not chosen_freq:
        raise ValueError(
            "Could not infer the date frequency from this CSV. "
            "Pass --freq D (calendar day), B (business day), W, or an appropriate "
            "pandas frequency such as 'B' for trading sessions."
        )
    return list(pd.date_range(start=dates[-1], periods=horizon + 1, freq=chosen_freq)[1:])


def load_model(batch_size: int = 1):
    """Load the Apache-2.0-weight TimesFM 2.5 PyTorch checkpoint."""
    import torch
    import timesfm

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    print(f"Loading {MODEL_NAME} (the first run downloads the checkpoint)...")
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(MODEL_NAME)
    model.compile(
        timesfm.ForecastConfig(
            max_context=1024,
            max_horizon=MAX_HORIZON,
            normalize_inputs=True,
            per_core_batch_size=batch_size,
            use_continuous_quantile_head=True,
            force_flip_invariance=True,
            infer_is_positive=False,
            fix_quantile_crossing=True,
        )
    )
    return model


def forecast_series(
    model: Any, df: pd.DataFrame, value_cols: list[str], horizon: int
) -> dict[str, dict[str, list[float]]]:
    inputs = []
    for col in value_cols:
        values = df[col].to_numpy(dtype=np.float32)
        if values.size == 0 or not np.isfinite(values).any():
            raise ValueError(f"Column {col!r} has no usable observations.")
        inputs.append(values)

    point, quantiles = model.forecast(horizon=horizon, inputs=inputs)
    results: dict[str, dict[str, list[float]]] = {}
    for i, col in enumerate(value_cols):
        results[col] = {
            "forecast": point[i].astype(float).tolist(),
            "lower_90": quantiles[i, :, 1].astype(float).tolist(),
            "lower_80": quantiles[i, :, 2].astype(float).tolist(),
            "median": quantiles[i, :, 5].astype(float).tolist(),
            "upper_80": quantiles[i, :, 8].astype(float).tolist(),
            "upper_90": quantiles[i, :, 9].astype(float).tolist(),
        }
    return results


def write_csv_output(
    results: dict[str, dict[str, list[float]]],
    output_path: str | Path,
    future_dates: list[pd.Timestamp] | list[int],
    last_observed_date: str | None,
) -> None:
    rows = []
    for col, values in results.items():
        for i, prediction in enumerate(values["forecast"]):
            row = {
                "series": col,
                "step": i + 1,
                "forecast": prediction,
                "lower_90": values["lower_90"][i],
                "lower_80": values["lower_80"][i],
                "median": values["median"][i],
                "upper_80": values["upper_80"][i],
                "upper_90": values["upper_90"][i],
            }
            if future_dates and isinstance(future_dates[i], pd.Timestamp):
                row["date"] = future_dates[i].date().isoformat()
            else:
                row["date"] = ""
            row["last_observed_date"] = last_observed_date or ""
            rows.append(row)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(destination, index=False)
    print(f"Saved {len(rows)} forecast row(s) to {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Forecast CSV time series with Google's TimesFM 2.5."
    )
    parser.add_argument("input", help="Input CSV path")
    parser.add_argument("--horizon", type=int, required=True, help=f"Steps to forecast (1-{MAX_HORIZON})")
    parser.add_argument("--date-col", help="Date column, e.g. Date")
    parser.add_argument("--value-cols", help="Comma-separated numeric columns, e.g. Close,Volume")
    parser.add_argument("--freq", help="Future date frequency: B=business day, D=calendar day, W=week")
    parser.add_argument("--output", default="outputs/forecasts.csv", help="Output CSV or JSON path")
    parser.add_argument("--format", choices=["csv", "json"], help="Output format (default: infer from extension)")
    parser.add_argument("--batch-size", type=int, default=1, help="Inference batch size (default: 1 for modest RAM)")
    parser.add_argument("--skip-check", action="store_true", help="Skip optional system preflight")
    args = parser.parse_args()

    if not 1 <= args.horizon <= MAX_HORIZON:
        parser.error(f"--horizon must be between 1 and {MAX_HORIZON}.")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1.")

    value_cols = [part.strip() for part in args.value_cols.split(",") if part.strip()] if args.value_cols else None
    df, cols, date_col = load_csv(args.input, args.date_col, value_cols)
    future_dates = make_future_dates(df, date_col, args.horizon, args.freq)
    last_date = str(df[date_col].iloc[-1].date()) if date_col else None

    if not args.skip_check:
        try:
            script_dir = Path(__file__).resolve().parent
            sys.path.insert(0, str(script_dir))
            from check_system import run_checks
            report = run_checks("v2.5")
            print(report.verdict_detail)
            if not report.passed:
                raise RuntimeError("System preflight failed. Review the report or use --skip-check only if you understand the limitation.")
        except ImportError as exc:
            raise RuntimeError("Could not load check_system.py. Use --skip-check to bypass the optional preflight.") from exc

    model = load_model(args.batch_size)
    results = forecast_series(model, df, cols, args.horizon)
    output_format = args.format or ("json" if str(args.output).lower().endswith(".json") else "csv")
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if output_format == "json":
        payload = {
            "model": MODEL_NAME,
            "input": str(args.input),
            "last_observed_date": last_date,
            "horizon": args.horizon,
            "warning": "Forecasts are model estimates, not guaranteed outcomes.",
            "results": results,
        }
        destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved forecast JSON to {destination}")
    else:
        write_csv_output(results, destination, future_dates, last_date)
    print("Forecast completed. Compare predictions with actual future values before relying on them.")


if __name__ == "__main__":
    main()
