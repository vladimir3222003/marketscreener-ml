import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow.parquet as pq

from src.data.canonical import CanonicalDataError, build_canonical_data

BASE_TIMESTAMP = 1790812800000


class CanonicalDataTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_dir = TemporaryDirectory()
        self.addCleanup(self.temporary_dir.cleanup)
        self.root = Path(self.temporary_dir.name)
        self.raw_dir = self.root / "raw/marketscreener"
        self.output_dir = self.root / "processed/canonical"
        self.manifest_path = self.root / "manifests/canonical-data-manifest.json"
        self.report_path = self.root / "reports/canonical-data-report.md"

    @staticmethod
    def _row(timestamp: int, symbol: str = "AAA", **overrides: object) -> dict[str, object]:
        row = {
            "timestamp": timestamp,
            "symbol": symbol,
            "rd_value": "-0.35013926",
            "open": "1.01",
            "high": "1.02",
            "low": "1.00",
            "close": "1.015",
            "volume": "100.5",
        }
        row.update(overrides)
        return row

    def _write_csv(self, relative_path: str, rows: list[dict[str, object]]) -> None:
        path = self.raw_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def _build(self) -> dict:
        return build_canonical_data(
            raw_dir=self.raw_dir,
            output_dir=self.output_dir,
            manifest_path=self.manifest_path,
            report_path=self.report_path,
        )

    def _read_date(self, date: str = "2026-10-01") -> pd.DataFrame:
        return pd.read_parquet(self.output_dir / f"{date}.parquet")

    def _assert_no_results(self) -> None:
        self.assertFalse(self.output_dir.exists())
        self.assertFalse(self.manifest_path.exists())
        self.assertFalse(self.report_path.exists())

    def test_timestamp_utc_conversion(self) -> None:
        self._write_csv("2026-10-01/AAA.csv", [self._row(BASE_TIMESTAMP)])
        self._build()

        result = self._read_date()

        self.assertEqual(result.loc[0, "timestamp_utc"], pd.Timestamp("2026-10-01T00:00:00Z"))
        self.assertEqual(str(result["timestamp_utc"].dt.tz), "UTC")

    def test_original_timestamp_preserved(self) -> None:
        timestamp = BASE_TIMESTAMP + 60_000
        self._write_csv("2026-10-01/AAA.csv", [self._row(timestamp)])
        self._build()

        result = self._read_date()

        self.assertEqual(result.loc[0, "timestamp"], timestamp)
        self.assertEqual(result["timestamp"].dtype, "int64")

    def test_sorts_by_symbol_and_timestamp(self) -> None:
        self._write_csv(
            "2026-10-01/AAA.csv",
            [self._row(BASE_TIMESTAMP + 120_000), self._row(BASE_TIMESTAMP)],
        )
        self._write_csv("2026-10-01/BBB.csv", [self._row(BASE_TIMESTAMP + 60_000, symbol="BBB")])
        self._build()

        result = self._read_date()

        self.assertEqual(result["symbol"].tolist(), ["AAA", "AAA", "BBB"])
        self.assertEqual(
            result["timestamp"].tolist(),
            [BASE_TIMESTAMP, BASE_TIMESTAMP + 120_000, BASE_TIMESTAMP + 60_000],
        )

    def test_preserves_time_gaps_without_filling(self) -> None:
        timestamps = [BASE_TIMESTAMP, BASE_TIMESTAMP + 120_000]
        self._write_csv("2026-10-01/AAA.csv", [self._row(timestamp) for timestamp in timestamps])
        self._build()

        result = self._read_date()

        self.assertEqual(result["timestamp"].tolist(), timestamps)
        self.assertNotIn(BASE_TIMESTAMP + 60_000, result["timestamp"].tolist())
        self.assertEqual(len(result), 2)

    def test_preserves_total_row_count(self) -> None:
        self._write_csv(
            "2026-10-01/AAA.csv",
            [self._row(BASE_TIMESTAMP), self._row(BASE_TIMESTAMP + 60_000)],
        )
        self._write_csv("2026-10-02/AAA.csv", [self._row(BASE_TIMESTAMP + 86_400_000)])

        manifest = self._build()

        self.assertEqual(manifest["input_row_count"], 3)
        self.assertEqual(manifest["output_row_count"], 3)
        self.assertTrue(manifest["row_count_matches"])
        self.assertEqual(len(self._read_date("2026-10-01")) + len(self._read_date("2026-10-02")), 3)

    def test_duplicate_symbol_timestamp_raises_without_publishing(self) -> None:
        self._write_csv("2026-10-01/AAA.csv", [self._row(BASE_TIMESTAMP)])
        self._write_csv("2026-10-02/AAA.csv", [self._row(BASE_TIMESTAMP)])

        with self.assertRaisesRegex(CanonicalDataError, r"дубликаты symbol \+ timestamp"):
            self._build()

        self._assert_no_results()

    def test_optional_fields_are_preserved_without_filtering(self) -> None:
        rows = [
            self._row(BASE_TIMESTAMP, signal_barrier=-1, custom_label="unconfirmed"),
            self._row(BASE_TIMESTAMP + 60_000, signal_barrier=1, custom_label="keep-raw"),
        ]
        self._write_csv("2026-10-01/AAA.csv", rows)
        manifest = self._build()

        result = self._read_date()

        self.assertEqual(result["signal_barrier"].tolist(), ["-1", "1"])
        self.assertEqual(result["custom_label"].tolist(), ["unconfirmed", "keep-raw"])
        self.assertEqual(len(result), 2)
        self.assertEqual(manifest["input_row_count"], manifest["output_row_count"])

    def test_optional_columns_have_identical_schema_across_dates(self) -> None:
        self._write_csv(
            "2026-10-01/AAA.csv",
            [self._row(BASE_TIMESTAMP, signal_barrier=-1)],
        )
        self._write_csv(
            "2026-10-02/AAA.csv",
            [self._row(BASE_TIMESTAMP + 86_400_000, custom_label="raw-value")],
        )
        self._write_csv(
            "2026-10-03/AAA.csv",
            [self._row(BASE_TIMESTAMP + 2 * 86_400_000)],
        )

        self._build()

        schemas = [
            pq.read_schema(self.output_dir / f"{date}.parquet").remove_metadata()
            for date in ("2026-10-01", "2026-10-02", "2026-10-03")
        ]
        self.assertTrue(all(schema == schemas[0] for schema in schemas[1:]))
        self.assertEqual(
            schemas[0].names,
            [
                "timestamp",
                "timestamp_utc",
                "symbol",
                "rd_value",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "signal_barrier",
                "custom_label",
            ],
        )

        first = self._read_date("2026-10-01")
        second = self._read_date("2026-10-02")
        third = self._read_date("2026-10-03")
        self.assertEqual(first["signal_barrier"].tolist(), ["-1"])
        self.assertTrue(first["custom_label"].isna().all())
        self.assertTrue(second["signal_barrier"].isna().all())
        self.assertEqual(second["custom_label"].tolist(), ["raw-value"])
        self.assertTrue(third[["signal_barrier", "custom_label"]].isna().all().all())

    def test_unknown_column_raises_without_publishing(self) -> None:
        row = self._row(BASE_TIMESTAMP)
        row["unknown_field"] = "value"
        self._write_csv("2026-10-01/AAA.csv", [row])

        with self.assertRaisesRegex(CanonicalDataError, "unknown_field"):
            self._build()

        self._assert_no_results()

    def test_symbol_must_match_filename(self) -> None:
        self._write_csv("2026-10-01/AAA.csv", [self._row(BASE_TIMESTAMP, symbol="BBB")])

        with self.assertRaisesRegex(CanonicalDataError, "Symbol"):
            self._build()

        self._assert_no_results()

    def test_existing_results_are_not_overwritten(self) -> None:
        self.output_dir.mkdir(parents=True)
        sentinel = self.output_dir / "existing.txt"
        sentinel.write_text("keep", encoding="utf-8")
        self._write_csv("2026-10-01/AAA.csv", [self._row(BASE_TIMESTAMP)])

        with self.assertRaises(FileExistsError):
            self._build()

        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")


if __name__ == "__main__":
    unittest.main()
