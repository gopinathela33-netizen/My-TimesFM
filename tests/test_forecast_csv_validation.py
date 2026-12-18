from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "timesfm-forecasting" / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))
from timesfm_forecasting_csv import load_csv, make_future_dates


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


if __name__ == "__main__":
    unittest.main()
