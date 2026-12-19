from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "timesfm-forecasting" / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))
from timesfm_forecasting_csv import (
    forecast_series,
    load_csv,
    make_future_dates,
    write_csv_output,
)


class CsvForecastInputTests(unittest.TestCase):
    def write_csv(self, content: str) -> Path:
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, encoding="utf-8")
        tmp.write(content)
        tmp.close()
        self.addCleanup(Path(tmp.name).unlink, missing_ok=True)
        return Path(tmp.name)

    def test_loads_and_sorts_dates(self):
        path = self.write_csv("Date,Close\n2026-12-11,10\n2026-12-10,9\n")
        df, cols, date_col = load_csv(path, "Date", ["Close"])
        self.assertEqual(cols, ["Close"])
        self.assertEqual(date_col, "Date")
        self.assertEqual(df["Close"].tolist(), [9.0, 10.0])

    def test_rejects_duplicate_dates(self):
        path = self.write_csv("Date,Close\n2026-12-10,10\n2026-12-10,11\n")
        with self.assertRaisesRegex(ValueError, "Duplicate dates"):
            load_csv(path, "Date", ["Close"])

    def test_future_business_date(self):
        df = pd.DataFrame({"Date": pd.to_datetime(["2026-12-15", "2026-12-16"]), "Close": [1, 2]})
        future = make_future_dates(df, "Date", 1, "B")
        self.assertEqual(future[0].date().isoformat(), "2026-12-17")

    def test_requires_frequency_when_dates_are_irregular(self):
        df = pd.DataFrame({"Date": pd.to_datetime(["2026-12-10", "2026-12-11", "2026-12-15", "2026-12-16"]), "Close": [1, 2, 3, 4]})
        with self.assertRaisesRegex(ValueError, "Could not infer"):
            make_future_dates(df, "Date", 1)

    def test_forecast_series_maps_point_and_quantiles(self):
        class FakeModel:
            def forecast(self, horizon, inputs):
                self.seen_horizon = horizon
                self.seen_inputs = inputs
                point = np.array([[11.0, 12.0]], dtype=np.float32)
                quantiles = np.tile(
                    np.arange(10, dtype=np.float32)[None, None, :],
                    (1, horizon, 1),
                )
                return point, quantiles

        model = FakeModel()
        frame = pd.DataFrame({"Close": [9.0, 10.0]})
        result = forecast_series(model, frame, ["Close"], 2)

        self.assertEqual(model.seen_horizon, 2)
        self.assertEqual(model.seen_inputs[0].tolist(), [9.0, 10.0])
        self.assertEqual(result["Close"]["forecast"], [11.0, 12.0])
        self.assertEqual(result["Close"]["lower_90"], [1.0, 1.0])
        self.assertEqual(result["Close"]["median"], [5.0, 5.0])
        self.assertEqual(result["Close"]["upper_90"], [9.0, 9.0])

    def test_writes_forecast_csv_with_dates_and_intervals(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "nested" / "forecast.csv"
            result = {
                "Close": {
                    "forecast": [12.0],
                    "lower_90": [10.0],
                    "lower_80": [10.5],
                    "median": [12.0],
                    "upper_80": [13.5],
                    "upper_90": [14.0],
                }
            }
            write_csv_output(
                result,
                output,
                [pd.Timestamp("2026-12-17")],
                "2026-12-16",
            )
            saved = pd.read_csv(output)
            self.assertEqual(saved.loc[0, "date"], "2026-12-17")
            self.assertEqual(saved.loc[0, "last_observed_date"], "2026-12-16")
            self.assertEqual(saved.loc[0, "forecast"], 12.0)
            self.assertEqual(saved.loc[0, "lower_90"], 10.0)

    def test_rejects_non_numeric_values(self):
        path = self.write_csv("Date,Close\\n2026-12-10,10\\n2026-12-11,not-a-number\\n")
        with self.assertRaisesRegex(ValueError, "Non-numeric values"):
            load_csv(path, "Date", ["Close"])


if __name__ == "__main__":
    unittest.main()
