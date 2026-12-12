import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.data.validation import run_data_validation

MINUTE_MS = 60_000
DAY_MS = 86_400_000
BASE_TIMESTAMP = 1790812800000
NUMERIC_COLUMNS = ("rd_value", "open", "high", "low", "close", "volume")
SCHEMA = pa.schema(
    [
        pa.field("timestamp", pa.int64()),
        pa.field("timestamp_utc", pa.timestamp("us", tz="UTC")),
        pa.field("symbol", pa.string()),
        *(pa.field(column, pa.float64()) for column in NUMERIC_COLUMNS),
        pa.field("signal_barrier", pa.string()),
        pa.field("custom_label", pa.string()),
    ]
)
SCHEMA_MANIFEST = [
    {
        "name": field.name,
        "parquet_type": str(field.type),
        "pandas_dtype": "datetime64[ns, UTC]" if field.name == "timestamp_utc" else "string",
    }
    for field in SCHEMA
]


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class DataValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_dir = TemporaryDirectory()
        self.addCleanup(self.temporary_dir.cleanup)
        self.root = Path(self.temporary_dir.name)
        self.canonical_dir = self.root / "data/processed/canonical"
        self.canonical_manifest_path = self.root / "data/manifests/canonical-data-manifest.json"
        self.canonical_report_path = self.root / "data/reports/canonical-data-report.md"
        self.validation_manifest_path = self.root / "data/manifests/data-validation-manifest.json"
        self.validation_report_path = self.root / "data/reports/data-validation-report.md"
        self.canonical_manifest_path.parent.mkdir(parents=True)
        self.canonical_report_path.parent.mkdir(parents=True)
        self.canonical_dir.mkdir(parents=True)
        self.canonical_report_path.write_text("# Canonical Data\n", encoding="utf-8")

    @staticmethod
    def _row(timestamp: int, symbol: str = "AAA", **overrides: object) -> dict[str, object]:
        row = {
            "timestamp": timestamp,
            "timestamp_utc": pd.Timestamp(timestamp, unit="ms", tz="UTC"),
            "symbol": symbol,
            "rd_value": 0.1,
            "open": 10.0,
            "high": 12.0,
            "low": 9.0,
            "close": 11.0,
            "volume": 100.0,
            "signal_barrier": None,
            "custom_label": None,
        }
        row.update(overrides)
        return row

    def _save_canonical_manifest(self, manifest: dict) -> None:
        self.canonical_manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def _write_dataset(self, files: dict[str, list[dict[str, object]]]) -> dict:
        outputs = []
        for date, rows in sorted(files.items()):
            columns = {
                field.name: [row[field.name] for row in rows]
                for field in SCHEMA
            }
            arrays = [
                pa.array(columns[field.name], type=field.type, from_pandas=False)
                for field in SCHEMA
            ]
            table = pa.Table.from_arrays(arrays, schema=SCHEMA)
            path = self.canonical_dir / f"{date}.parquet"
            pq.write_table(table, path)
            outputs.append(
                {
                    "date": date,
                    "path": path.relative_to(self.root).as_posix(),
                    "row_count": len(rows),
                    "sha256": file_sha256(path),
                    "schema": SCHEMA_MANIFEST,
                }
            )
        manifest = {
            "status": "passed",
            "output_parquet_count": len(outputs),
            "output_row_count": sum(output["row_count"] for output in outputs),
            "schema": SCHEMA_MANIFEST,
            "outputs": outputs,
        }
        self._save_canonical_manifest(manifest)
        return manifest

    def _run(self) -> dict:
        return run_data_validation(
            canonical_manifest_path=self.canonical_manifest_path,
            validation_manifest_path=self.validation_manifest_path,
            report_path=self.validation_report_path,
            canonical_report_path=self.canonical_report_path,
            base_dir=self.root,
        )

    def test_correct_schema_and_sha256_pass(self) -> None:
        self._write_dataset(
            {"2026-10-01": [self._row(BASE_TIMESTAMP), self._row(BASE_TIMESTAMP + MINUTE_MS)]}
        )

        result = self._run()

        self.assertEqual(result["status"], "passed")
        self.assertTrue(result["checks"]["schemas_match_manifest"]["passed"])
        self.assertTrue(result["checks"]["schemas_identical"]["passed"])
        self.assertTrue(result["checks"]["sha256"]["passed"])
        self.assertEqual(
            result["files"]["records"][0]["actual_sha256"],
            file_sha256(self.canonical_dir / "2026-10-01.parquet"),
        )
        self.assertTrue(self.validation_report_path.is_file())

    def test_row_count_and_sha256_mismatch_fail(self) -> None:
        manifest = self._write_dataset({"2026-10-01": [self._row(BASE_TIMESTAMP)]})
        manifest["outputs"][0]["row_count"] += 1
        manifest["outputs"][0]["sha256"] = "0" * 64
        manifest["output_row_count"] += 1
        self._save_canonical_manifest(manifest)

        result = self._run()

        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["checks"]["row_counts"]["passed"])
        self.assertFalse(result["checks"]["sha256"]["passed"])

    def test_duplicate_symbol_timestamp_across_files_fails(self) -> None:
        self._write_dataset(
            {
                "2026-10-01": [self._row(BASE_TIMESTAMP)],
                "2026-10-02": [self._row(BASE_TIMESTAMP)],
            }
        )

        result = self._run()

        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["checks"]["duplicates"]["passed"])
        self.assertEqual(result["checks"]["duplicates"]["cross_file_duplicate_rows"], 1)

    def test_time_gap_and_potential_missing_minutes(self) -> None:
        self._write_dataset(
            {"2026-10-01": [self._row(BASE_TIMESTAMP), self._row(BASE_TIMESTAMP + 2 * MINUTE_MS)]}
        )

        result = self._run()
        symbol = result["temporal"]["symbols"]["AAA"]

        self.assertEqual(result["status"], "passed_with_warnings")
        self.assertEqual(symbol["gap_count"], 1)
        self.assertEqual(symbol["potential_missing_minutes"], 1)
        self.assertEqual(symbol["irregular_interval_count"], 0)
        self.assertEqual(symbol["max_gap_ms"], 2 * MINUTE_MS)

    def test_irregular_interval_is_not_quantified_as_missing_minutes(self) -> None:
        self._write_dataset(
            {"2026-10-01": [self._row(BASE_TIMESTAMP), self._row(BASE_TIMESTAMP + 90_000)]}
        )

        result = self._run()
        symbol = result["temporal"]["symbols"]["AAA"]

        self.assertEqual(symbol["gap_count"], 1)
        self.assertEqual(symbol["irregular_interval_count"], 1)
        self.assertEqual(symbol["unquantifiable_gap_count"], 1)
        self.assertEqual(symbol["potential_missing_minutes"], 0)

    def test_ohlc_logic_violations(self) -> None:
        self._write_dataset(
            {"2026-10-01": [self._row(BASE_TIMESTAMP, open=10.0, high=8.0, low=11.0, close=9.0)]}
        )

        result = self._run()

        self.assertEqual(result["ohlc_checks"]["high_below_low"], 1)
        self.assertEqual(result["ohlc_checks"]["high_below_max_open_close"], 1)
        self.assertEqual(result["ohlc_checks"]["low_above_min_open_close"], 1)
        self.assertEqual(result["ohlc_checks"]["invalid_ohlc_rows"], 1)
        self.assertEqual(result["status"], "passed_with_warnings")

    def test_null_nan_and_infinities_are_counted_separately(self) -> None:
        values = [None, np.nan, np.inf, -np.inf, 1.0]
        rows = [
            self._row(BASE_TIMESTAMP + index * MINUTE_MS, rd_value=value)
            for index, value in enumerate(values)
        ]
        self._write_dataset({"2026-10-01": rows})

        result = self._run()
        stats = result["numeric_stats"]["rd_value"]

        self.assertEqual(stats["count"], 5)
        self.assertEqual(stats["null_count"], 1)
        self.assertEqual(stats["nan_count"], 1)
        self.assertEqual(stats["positive_infinite_count"], 1)
        self.assertEqual(stats["negative_infinite_count"], 1)
        self.assertEqual(stats["finite_count"], 1)
        self.assertEqual(stats["min"], 1.0)
        self.assertEqual(stats["max"], 1.0)
        self.assertEqual(stats["mean"], 1.0)

    def test_potential_64_bar_windows(self) -> None:
        rows = [
            self._row(BASE_TIMESTAMP + index * MINUTE_MS, symbol="AAA")
            for index in range(65)
        ]
        rows.extend(
            self._row(BASE_TIMESTAMP + index * MINUTE_MS, symbol="BBB")
            for index in range(63)
        )
        self._write_dataset({"2026-10-01": rows})

        result = self._run()

        self.assertEqual(result["potential_windows"]["by_symbol"]["AAA"], 2)
        self.assertEqual(result["potential_windows"]["by_symbol"]["BBB"], 0)
        self.assertEqual(result["potential_windows"]["total_count"], 2)

    def test_time_gap_breaks_window_sequence(self) -> None:
        timestamps = [BASE_TIMESTAMP + index * MINUTE_MS for index in range(64)]
        timestamps.extend(BASE_TIMESTAMP + index * MINUTE_MS for index in range(65, 129))
        self._write_dataset({"2026-10-01": [self._row(timestamp) for timestamp in timestamps]})

        result = self._run()

        self.assertEqual(result["potential_windows"]["total_count"], 2)

    def test_window_continues_across_daily_files(self) -> None:
        first_day = [
            self._row(BASE_TIMESTAMP + (23 * 60 + index) * MINUTE_MS)
            for index in range(60)
        ]
        second_day = [self._row(BASE_TIMESTAMP + DAY_MS + index * MINUTE_MS) for index in range(4)]
        self._write_dataset({"2026-10-01": first_day, "2026-10-02": second_day})

        result = self._run()
        symbol = result["temporal"]["symbols"]["AAA"]

        self.assertEqual(result["potential_windows"]["total_count"], 1)
        self.assertEqual(symbol["available_date_count"], 2)
        self.assertEqual(symbol["gap_count"], 0)

    def test_input_files_remain_unchanged(self) -> None:
        self._write_dataset({"2026-10-01": [self._row(BASE_TIMESTAMP)]})
        inputs = [
            self.canonical_manifest_path,
            self.canonical_report_path,
            self.canonical_dir / "2026-10-01.parquet",
        ]
        before = {path: file_sha256(path) for path in inputs}

        self._run()

        after = {path: file_sha256(path) for path in inputs}
        self.assertEqual(after, before)

    def test_unsorted_file_fails(self) -> None:
        self._write_dataset(
            {"2026-10-01": [self._row(BASE_TIMESTAMP + MINUTE_MS), self._row(BASE_TIMESTAMP)]}
        )

        result = self._run()

        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["checks"]["sorted_by_symbol_timestamp"]["passed"])

    def test_unsorted_rows_use_sorted_copy_for_temporal_diagnostics(self) -> None:
        rows = [
            self._row(BASE_TIMESTAMP + index * MINUTE_MS)
            for index in reversed(range(64))
        ]
        self._write_dataset({"2026-10-01": rows})

        result = self._run()
        symbol = result["temporal"]["symbols"]["AAA"]

        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["checks"]["sorted_by_symbol_timestamp"]["passed"])
        self.assertEqual(symbol["gap_count"], 0)
        self.assertEqual(symbol["irregular_interval_count"], 0)
        self.assertEqual(symbol["out_of_order_transition_count"], 0)
        self.assertEqual(symbol["potential_window_count"], 1)

    def test_cross_file_out_of_order_is_separate_from_internal_sorting(self) -> None:
        self._write_dataset(
            {
                "2026-10-01": [self._row(BASE_TIMESTAMP + DAY_MS)],
                "2026-10-02": [self._row(BASE_TIMESTAMP)],
            }
        )

        result = self._run()
        symbol = result["temporal"]["symbols"]["AAA"]

        self.assertEqual(result["status"], "failed")
        self.assertEqual(symbol["out_of_order_transition_count"], 1)
        self.assertEqual(result["checks"]["sorted_by_symbol_timestamp"]["unsorted_files"], [])
        self.assertEqual(result["checks"]["sorted_by_symbol_timestamp"]["cross_file_out_of_order_transitions"], 1)

    def test_missing_expected_process_column_fails_processing_completeness(self) -> None:
        manifest = self._write_dataset({"2026-10-01": [self._row(BASE_TIMESTAMP)]})
        manifest["schema"] = [column for column in manifest["schema"] if column["name"] != "volume"]
        self._save_canonical_manifest(manifest)

        result = self._run()

        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["checks"]["processing_schema"]["passed"])
        self.assertEqual(result["checks"]["processing_schema"]["missing_columns"], ["volume"])
        self.assertFalse(result["checks"]["processing_files_complete"]["passed"])
        self.assertFalse(result["checks"]["processing_rows_complete"]["passed"])
        self.assertEqual(result["files"]["processed_file_count"], 0)
        self.assertEqual(result["files"]["present_file_count"], 1)
        self.assertEqual(result["files"]["processed_row_count"], 0)
        self.assertEqual(result["files"]["parquet_row_count"], 1)

    def test_actual_processing_schema_mismatch_fails_processing_completeness(self) -> None:
        manifest = self._write_dataset({"2026-10-01": [self._row(BASE_TIMESTAMP)]})
        path = self.canonical_dir / "2026-10-01.parquet"
        table = pq.read_table(path)
        volume_index = table.schema.get_field_index("volume")
        table = table.set_column(volume_index, "volume", pa.array([100], type=pa.int64()))
        pq.write_table(table, path)
        manifest["outputs"][0]["sha256"] = file_sha256(path)
        self._save_canonical_manifest(manifest)

        result = self._run()

        self.assertEqual(result["status"], "failed")
        self.assertTrue(result["checks"]["processing_schema"]["passed"])
        self.assertFalse(result["checks"]["processing_files_complete"]["passed"])
        self.assertFalse(result["checks"]["processing_rows_complete"]["passed"])
        self.assertEqual(result["files"]["records"][0]["error"], "processing_schema_mismatch")
        self.assertEqual(
            result["checks"]["processing_files_complete"]["unprocessed_files"][0]["reason"],
            "processing_schema_mismatch",
        )
        self.assertIn("processing_schema_mismatch", self.validation_report_path.read_text(encoding="utf-8"))

    def test_markdown_contains_temporal_totals(self) -> None:
        self._write_dataset(
            {"2026-10-01": [self._row(BASE_TIMESTAMP), self._row(BASE_TIMESTAMP + 2 * MINUTE_MS)]}
        )

        self._run()
        report = self.validation_report_path.read_text(encoding="utf-8")

        self.assertIn("### Сводка временных интервалов", report)
        self.assertIn("| gap_count | 1 |", report)
        self.assertIn("| potential_missing_minutes | 1 |", report)
        self.assertIn("| irregular_interval_count | 0 |", report)
        self.assertIn("| unquantifiable_gap_count | 0 |", report)
        self.assertIn("| max_gap_ms | 120000 |", report)

    def test_empty_dataset_fails(self) -> None:
        self._save_canonical_manifest(
            {
                "output_parquet_count": 0,
                "output_row_count": 0,
                "schema": SCHEMA_MANIFEST,
                "outputs": [],
            }
        )

        result = self._run()

        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["checks"]["dataset_not_empty"]["passed"])
        self.assertEqual(result["files"]["processed_row_count"], 0)

    def test_duplicate_timestamp_does_not_create_window(self) -> None:
        rows = [self._row(BASE_TIMESTAMP + index * MINUTE_MS) for index in range(64)]
        rows.append(self._row(BASE_TIMESTAMP + 63 * MINUTE_MS))
        self._write_dataset({"2026-10-01": rows})

        result = self._run()

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["checks"]["duplicates"]["duplicate_row_count"], 1)
        self.assertEqual(result["potential_windows"]["total_count"], 0)

    def test_timestamp_utc_mismatch_fails(self) -> None:
        row = self._row(
            BASE_TIMESTAMP,
            timestamp_utc=pd.Timestamp(BASE_TIMESTAMP + MINUTE_MS, unit="ms", tz="UTC"),
        )
        self._write_dataset({"2026-10-01": [row]})

        result = self._run()

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["checks"]["timestamp_utc"]["mismatch_count"], 1)


if __name__ == "__main__":
    unittest.main()
