from __future__ import annotations

import json
import platform
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.data.audit import MINUTE_MS, NUMERIC_COLUMNS, OPTIONAL_COLUMNS, PRICE_COLUMNS, _sha256

WINDOW_SIZE = 64
PROCESS_COLUMNS = ("timestamp", "timestamp_utc", "symbol", *NUMERIC_COLUMNS)
LIMITATIONS = (
    "Без подтверждённого расписания торгов временные разрывы не являются гарантированной потерей рыночных свечей.",
    "Отсутствие календарной даты не интерпретируется автоматически как повреждение данных.",
    "Соответствие UTC-даты timestamp дате каталога не проверяется до подтверждения семантики каталога.",
    "Количество 64-барных окон является технической оценкой полноты входных последовательностей, а не числом обучающих примеров.",
    "Повторные метки symbol + timestamp исключаются из диагностических окон; сама ошибка дубликата сохраняется.",
    "Момент доступности RD для прогноза не оценивается; экстремальные RD не считаются ошибками автоматически.",
    "signal_barrier и custom_label проверяются только по наличию в схеме; их значения не читаются и не используются в расчётах.",
    "Проверяются только статические исторические Parquet; production API не используется.",
)


@dataclass
class NumericAccumulator:
    count: int = 0
    null_count: int = 0
    nan_count: int = 0
    positive_infinite_count: int = 0
    negative_infinite_count: int = 0
    finite_count: int = 0
    minimum: float | None = None
    maximum: float | None = None
    mean: float = 0.0
    m2: float = 0.0
    zero_count: int = 0
    negative_count: int = 0

    def update(self, values: np.ndarray, null_count: int) -> None:
        self.count += len(values)
        self.null_count += int(null_count)
        self.nan_count += max(0, int(np.isnan(values).sum()) - int(null_count))
        self.positive_infinite_count += int(np.isposinf(values).sum())
        self.negative_infinite_count += int(np.isneginf(values).sum())
        finite = values[np.isfinite(values)]
        self.zero_count += int((finite == 0).sum())
        self.negative_count += int((finite < 0).sum())
        if not finite.size:
            return
        batch_count = int(finite.size)
        batch_mean = float(finite.mean())
        batch_m2 = float(np.square(finite - batch_mean).sum())
        batch_minimum = float(finite.min())
        batch_maximum = float(finite.max())
        self.minimum = batch_minimum if self.minimum is None else min(self.minimum, batch_minimum)
        self.maximum = batch_maximum if self.maximum is None else max(self.maximum, batch_maximum)
        if self.finite_count == 0:
            self.finite_count = batch_count
            self.mean = batch_mean
            self.m2 = batch_m2
            return
        combined_count = self.finite_count + batch_count
        delta = batch_mean - self.mean
        self.m2 += batch_m2 + delta * delta * self.finite_count * batch_count / combined_count
        self.mean += delta * batch_count / combined_count
        self.finite_count = combined_count

    def as_dict(self) -> dict[str, Any]:
        std = None
        if self.finite_count > 1:
            std = float(np.sqrt(self.m2 / (self.finite_count - 1)))
        return {
            "count": self.count, "non_null_count": self.count - self.null_count,
            "null_count": self.null_count, "nan_count": self.nan_count,
            "positive_infinite_count": self.positive_infinite_count,
            "negative_infinite_count": self.negative_infinite_count, "finite_count": self.finite_count,
            "min": self.minimum, "max": self.maximum,
            "mean": self.mean if self.finite_count else None, "std": std, "std_ddof": 1,
            "zero_count": self.zero_count, "negative_count": self.negative_count,
        }


@dataclass
class SymbolState:
    row_count: int = 0
    start_timestamp: int | None = None
    end_timestamp: int | None = None
    dates: set[str] = field(default_factory=set)
    last_timestamp: int | None = None
    trailing_segment_length: int = 0
    completed_window_count: int = 0
    gap_count: int = 0
    irregular_interval_count: int = 0
    unquantifiable_gap_count: int = 0
    potential_missing_minutes: int = 0
    max_gap_ms: int = 0
    out_of_order_transition_count: int = 0

    @property
    def window_count(self) -> int:
        trailing_windows = max(0, self.trailing_segment_length - (WINDOW_SIZE - 1))
        return self.completed_window_count + trailing_windows

    def as_dict(self) -> dict[str, Any]:
        return {
            "row_count": self.row_count,
            "start_timestamp": self.start_timestamp, "end_timestamp": self.end_timestamp,
            "start_timestamp_utc": _iso_ms(self.start_timestamp), "end_timestamp_utc": _iso_ms(self.end_timestamp),
            "available_date_count": len(self.dates), "available_dates": sorted(self.dates),
            "gap_count": self.gap_count, "irregular_interval_count": self.irregular_interval_count,
            "unquantifiable_gap_count": self.unquantifiable_gap_count,
            "potential_missing_minutes": self.potential_missing_minutes, "max_gap_ms": self.max_gap_ms,
            "out_of_order_transition_count": self.out_of_order_transition_count,
            "potential_window_count": self.window_count,
        }


def _iso_ms(value: int | None) -> str | None:
    if value is None:
        return None
    return pd.Timestamp(value, unit="ms", tz="UTC").isoformat()


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _schema_signature(schema: list[dict[str, Any]]) -> list[tuple[str, str]]:
    return [(item["name"], item["parquet_type"]) for item in schema]


def _record_intervals(state: SymbolState, deltas: np.ndarray) -> None:
    if not deltas.size:
        return
    state.out_of_order_transition_count += int((deltas < 0).sum())
    gaps = deltas > MINUTE_MS
    state.gap_count += int(gaps.sum())
    if gaps.any():
        state.max_gap_ms = max(state.max_gap_ms, int(deltas[gaps].max()))
    exact_gaps = gaps & (deltas % MINUTE_MS == 0)
    state.potential_missing_minutes += int((deltas[exact_gaps] // MINUTE_MS - 1).sum())
    unquantifiable = gaps & ~exact_gaps
    state.unquantifiable_gap_count += int(unquantifiable.sum())
    irregular = ((deltas > 0) & (deltas < MINUTE_MS)) | unquantifiable
    state.irregular_interval_count += int(irregular.sum())


def _segment_lengths(timestamps: np.ndarray, finite: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    breaks = np.ones(len(timestamps), dtype=bool)
    if len(timestamps) > 1:
        breaks[1:] = (np.diff(timestamps) != MINUTE_MS) | ~finite[:-1] | ~finite[1:]
    starts = np.flatnonzero(breaks)
    lengths = np.diff(np.append(starts, len(timestamps)))
    return lengths, finite[starts]


def _update_windows(state: SymbolState, timestamps: np.ndarray, finite: np.ndarray) -> None:
    previous_timestamp = state.last_timestamp
    lengths, valid_segments = _segment_lengths(timestamps, finite)
    if state.trailing_segment_length:
        continuous = (
            previous_timestamp is not None
            and valid_segments[0]
            and timestamps[0] - previous_timestamp == MINUTE_MS
        )
        if continuous:
            lengths[0] += state.trailing_segment_length
        else:
            state.completed_window_count += max(0, state.trailing_segment_length - (WINDOW_SIZE - 1))
    for length, valid in zip(lengths[:-1], valid_segments[:-1], strict=True):
        if valid:
            state.completed_window_count += max(0, int(length) - (WINDOW_SIZE - 1))
    state.trailing_segment_length = int(lengths[-1]) if valid_segments[-1] else 0


def _update_symbol(state: SymbolState, timestamps: np.ndarray, finite: np.ndarray) -> None:
    if state.last_timestamp is not None:
        boundary_delta = np.asarray([timestamps[0] - state.last_timestamp], dtype=np.int64)
        _record_intervals(state, boundary_delta)
    _record_intervals(state, np.diff(timestamps))
    _update_windows(state, timestamps, finite)

    state.row_count += len(timestamps)
    group_minimum = int(timestamps.min())
    group_maximum = int(timestamps.max())
    if state.start_timestamp is None:
        state.start_timestamp = group_minimum
    else:
        state.start_timestamp = min(state.start_timestamp, group_minimum)
    if state.end_timestamp is None:
        state.end_timestamp = group_maximum
    else:
        state.end_timestamp = max(state.end_timestamp, group_maximum)
    dates = pd.to_datetime(timestamps, unit="ms", utc=True).strftime("%Y-%m-%d")
    state.dates.update(dates.tolist())
    state.last_timestamp = int(timestamps[-1])


def _cross_file_duplicates(symbol: str, timestamps: np.ndarray, seen: dict[str, np.ndarray]) -> int:
    current = np.unique(timestamps)
    previous = seen.get(symbol)
    if previous is None:
        seen[symbol] = current
        return 0
    duplicates = np.intersect1d(previous, current, assume_unique=True).size
    seen[symbol] = np.union1d(previous, current)
    return int(duplicates)

# Функция для накопления скачков RD в разные временные категории (полночь, каждые 4 часа, обычные минуты)
# По замечаниям заказчика от 16.12.2026
def _accumulate_rd_jumps(
    timestamps: np.ndarray,
    rd_values: np.ndarray,
    rd_jumps: dict[str, list[float]],
) -> None:
    if len(timestamps) < 2:
        return
    step_is_1m = np.diff(timestamps) == MINUTE_MS
    finite_pair = np.isfinite(rd_values[:-1]) & np.isfinite(rd_values[1:])
    valid = step_is_1m & finite_pair
    if not valid.any():
        return

    abs_diff = np.abs(np.diff(rd_values))[valid]
    target_ts = timestamps[1:][valid]
    # Минута от начала суток UTC: (ts // 60000) % 1440
    minute_of_day = (target_ts // MINUTE_MS) % 1440

    midnight_mask = minute_of_day == 0
    four_hour_mask = (minute_of_day % 240 == 0) & ~midnight_mask
    regular_mask = minute_of_day % 240 != 0

    for key, mask in (
        ("midnight_utc", midnight_mask),
        ("four_hour_boundary_utc", four_hour_mask),
        ("regular_minutes", regular_mask),
    ):
        if mask.any():
            rd_jumps[key]["sum"] += float(abs_diff[mask].sum())
            rd_jumps[key]["count"] += int(mask.sum())

def _read_parquet(
    output: dict[str, Any], base_dir: Path, expected_schema: list[tuple[str, str]],
    missing_process_columns: list[str],
) -> tuple[dict[str, Any], pa.Table | None, pd.DataFrame | None]:
    path = Path(output["path"])
    if not path.is_absolute():
        path = base_dir / path
    record = {
        "path": output["path"],
        "resolved_path": _display_path(path),
        "present": path.is_file(),
        "expected_sha256": output.get("sha256"), "actual_sha256": None, "sha256_matches": False,
        "expected_row_count": output.get("row_count"), "actual_row_count": None, "data_row_count": None,
        "schema_matches": False, "actual_schema": [], "processed": False, "error": None,
    }
    if not path.is_file():
        record["error"] = "file_not_found"
        return record, None, None

    record["actual_sha256"] = _sha256(path)
    record["sha256_matches"] = record["actual_sha256"] == record["expected_sha256"]
    try:
        metadata = pq.read_metadata(path)
        schema = pq.read_schema(path)
        signature = [(field.name, str(field.type)) for field in schema]
        output_schema = _schema_signature(output["schema"]) if "schema" in output else expected_schema
        record["actual_row_count"] = int(metadata.num_rows)
        record["actual_schema"] = [{"name": name, "parquet_type": kind} for name, kind in signature]
        record["schema_matches"] = signature == expected_schema == output_schema
    except (OSError, ValueError, pa.ArrowException) as error:
        record["error"] = str(error)
        return record, None, None

    actual_types = dict(signature)
    expected_types = dict(expected_schema)
    can_process = not missing_process_columns
    for column in PROCESS_COLUMNS:
        if column not in actual_types or actual_types[column] != expected_types.get(column):
            can_process = False
            break
    if not can_process:
        record["error"] = "processing_schema_mismatch"
        return record, None, None

    try:
        table = pq.read_table(path, columns=list(PROCESS_COLUMNS))
        frame = table.to_pandas()
    except (OSError, ValueError, pa.ArrowException) as error:
        record["error"] = str(error)
        return record, None, None
    record["processed"] = True
    record["data_row_count"] = len(frame)
    return record, table, frame



def _analyze_frame(
    table: pa.Table, frame: pd.DataFrame, numeric: dict[str, NumericAccumulator],
    ohlc: dict[str, int], symbol_states: dict[str, SymbolState],
    seen_timestamps: dict[str, np.ndarray], results: dict[str, Any],
) -> None:
    arrays = {}
    finite_rows = np.ones(len(frame), dtype=bool)
    for column in NUMERIC_COLUMNS:
        values = frame[column].to_numpy(dtype="float64", na_value=np.nan)
        arrays[column] = values
        numeric[column].update(values, table[column].null_count)
        finite_rows &= np.isfinite(values)

    high_below_low = arrays["high"] < arrays["low"]
    high_below_max = arrays["high"] < np.maximum(arrays["open"], arrays["close"])
    low_above_min = arrays["low"] > np.minimum(arrays["open"], arrays["close"])
    ohlc["high_below_low"] += int(high_below_low.sum())
    ohlc["high_below_max_open_close"] += int(high_below_max.sum())
    ohlc["low_above_min_open_close"] += int(low_above_min.sum())
    ohlc["invalid_ohlc_rows"] += int((high_below_low | high_below_max | low_above_min).sum())

    timestamp_numbers = pd.to_numeric(frame["timestamp"], errors="coerce")
    expected_utc = pd.to_datetime(timestamp_numbers, unit="ms", utc=True, errors="coerce")
    numeric_timestamps = timestamp_numbers.to_numpy(dtype="float64", na_value=np.nan)
    valid_timestamps = (
        timestamp_numbers.notna()
        & np.isfinite(numeric_timestamps)
        & timestamp_numbers.mod(1).eq(0)
        & expected_utc.notna()
    )
    results["invalid_timestamp_count"] += int((~valid_timestamps).sum())
    timestamp_mismatch = valid_timestamps & frame["timestamp_utc"].ne(expected_utc)
    results["timestamp_utc_mismatch_count"] += int(timestamp_mismatch.sum())
    valid_symbols = frame["symbol"].notna()
    results["null_symbol_count"] += int((~valid_symbols).sum())
    valid_keys = valid_timestamps & valid_symbols

    analysis = frame.loc[valid_keys, ["symbol"]].copy()
    analysis["timestamp"] = timestamp_numbers.loc[valid_keys].astype("int64")
    analysis["rd_value"] = arrays["rd_value"][valid_keys.to_numpy()]  # <-- добавили rd_value
    analysis["finite"] = finite_rows[valid_keys.to_numpy()]
    original_keys = analysis[["symbol", "timestamp"]].reset_index(drop=True)
    diagnostic = analysis.sort_values(["symbol", "timestamp"], kind="mergesort").reset_index(drop=True)
    if not original_keys.equals(diagnostic[["symbol", "timestamp"]]):
        results["unsorted_files"].append(frame.attrs["path"])

    duplicate_mask = analysis.duplicated(["symbol", "timestamp"], keep="first")
    results["within_file_duplicate_rows"] += int(duplicate_mask.sum())
    if duplicate_mask.any():
        all_duplicates = analysis.duplicated(["symbol", "timestamp"], keep=False)
        examples = analysis.loc[all_duplicates, ["symbol", "timestamp"]]
        results["duplicate_examples"].extend(examples.head(5).to_dict("records"))

    # Повторная метка не должна создавать окно: одна диагностическая строка остаётся неконечной.
    all_duplicates = diagnostic.duplicated(["symbol", "timestamp"], keep=False)
    diagnostic.loc[all_duplicates, "finite"] = False
    diagnostic = diagnostic.drop_duplicates(["symbol", "timestamp"], keep="first")
    for symbol, group in diagnostic.groupby("symbol", sort=True):
        symbol_name = str(symbol)
        timestamps = group["timestamp"].to_numpy(dtype=np.int64)
        rd_vals = group["rd_value"].to_numpy(dtype="float64")  # <-- извлекли массив rd_value
        finite = group["finite"].to_numpy(dtype=bool)
        results["cross_file_duplicate_rows"] += _cross_file_duplicates(
            symbol_name, timestamps, seen_timestamps            
        )
        _accumulate_rd_jumps(timestamps, rd_vals, results["rd_jumps"])  # <-- накопили статистику скачков
        state = symbol_states.setdefault(symbol_name, SymbolState())
        _update_symbol(state, timestamps, finite)


def _build_file_checks(
    canonical: dict[str, Any], records: list[dict[str, Any]], missing_process_columns: list[str],
    results: dict[str, Any], symbol_states: dict[str, SymbolState],
) -> tuple[dict[str, Any], dict[str, Any]]:
    present = [record for record in records if record["present"]]
    processed = [record for record in records if record["processed"]]
    parquet_rows = sum(record["actual_row_count"] or 0 for record in records)
    processed_rows = sum(record["data_row_count"] or 0 for record in records)
    expected_files = int(canonical.get("output_parquet_count", len(records)))
    expected_rows = int(
        canonical.get("output_row_count", sum(record["expected_row_count"] or 0 for record in records))
    )
    files = {
        "manifest_file_count": len(records), "present_file_count": len(present),
        "processed_file_count": len(processed), "manifest_row_count": expected_rows,
        "parquet_row_count": parquet_rows, "processed_row_count": processed_rows, "records": records,
    }

    missing = [record["path"] for record in records if not record["present"]]
    sha_mismatches = [record["path"] for record in present if not record["sha256_matches"]]
    schema_mismatches = [
        record["path"] for record in present if record["actual_schema"] and not record["schema_matches"]
    ]
    read_errors = [
        record["path"]
        for record in present
        if record["error"] and record["error"] != "processing_schema_mismatch"
    ]
    row_mismatches = []
    for record in present:
        if record["actual_row_count"] != record["expected_row_count"]:
            row_mismatches.append(record["path"])
        if record["processed"] and record["data_row_count"] != record["actual_row_count"]:
            row_mismatches.append(record["path"] + ":data_rows")
    schemas = {
        tuple((column["name"], column["parquet_type"]) for column in record["actual_schema"])
        for record in present
        if record["actual_schema"]
    }
    unprocessed = [
        {"path": record["path"], "reason": record["error"] or "not_processed"}
        for record in present
        if not record["processed"]
    ]
    duplicate_count = results["within_file_duplicate_rows"] + results["cross_file_duplicate_rows"]
    out_of_order = sum(state.out_of_order_transition_count for state in symbol_states.values())

    checks = {
        "file_count": {
            "passed": expected_files == len(records) == len(present), "expected": expected_files,
            "listed": len(records), "present": len(present),
        },
        "files_present": {"passed": not missing, "missing_files": missing},
        "sha256": {"passed": not sha_mismatches, "mismatches": sha_mismatches},
        "row_counts": {
            "passed": not row_mismatches and parquet_rows == expected_rows, "mismatches": row_mismatches,
            "expected_total": expected_rows, "actual_total": parquet_rows,
        },
        "schemas_match_manifest": {"passed": not schema_mismatches, "mismatches": schema_mismatches},
        "schemas_identical": {"passed": len(schemas) <= 1, "distinct_schema_count": len(schemas)},
        "parquet_readable": {"passed": not read_errors, "errors": read_errors},
        "processing_schema": {
            "passed": not missing_process_columns, "missing_columns": missing_process_columns,
            "message": f"В ожидаемой схеме отсутствуют PROCESS_COLUMNS: {missing_process_columns}",
        },
        "processing_files_complete": {
            "passed": len(processed) == len(present) == len(records), "expected": len(records),
            "present": len(present), "processed": len(processed), "unprocessed_files": unprocessed,
            "message": f"Обработано {len(processed)} из {len(records)} файлов; присутствует {len(present)}",
        },
        "processing_rows_complete": {
            "passed": processed_rows == parquet_rows == expected_rows, "expected": expected_rows,
            "parquet_rows": parquet_rows, "processed_rows": processed_rows,
            "message": f"Обработано {processed_rows} из {parquet_rows} строк Parquet; ожидалось {expected_rows}",
        },
        "dataset_not_empty": {
            "passed": bool(records) and processed_rows > 0, "processed_row_count": processed_rows,
            "message": "Датасет пуст или не содержит обработанных строк",
        },
        "timestamp_utc": {
            "passed": results["timestamp_utc_mismatch_count"] == 0 and results["invalid_timestamp_count"] == 0,
            "mismatch_count": results["timestamp_utc_mismatch_count"], "invalid_timestamp_count": results["invalid_timestamp_count"],
        },
        "symbol_not_null": {"passed": results["null_symbol_count"] == 0, "null_count": results["null_symbol_count"]},
        "duplicates": {
            "passed": duplicate_count == 0, "duplicate_row_count": duplicate_count,
            "within_file_duplicate_rows": results["within_file_duplicate_rows"],
            "cross_file_duplicate_rows": results["cross_file_duplicate_rows"],
            "examples": results["duplicate_examples"][:20],
        },
        "sorted_by_symbol_timestamp": {
            "passed": not results["unsorted_files"] and out_of_order == 0,
            "unsorted_files": results["unsorted_files"], "cross_file_out_of_order_transitions": out_of_order,
        },
    }
    return files, checks


def _summarise_temporal(symbol_states: dict[str, SymbolState]) -> dict[str, Any]:
    symbols = {symbol: state.as_dict() for symbol, state in sorted(symbol_states.items())}
    observed_dates = set()
    for state in symbol_states.values():
        observed_dates.update(state.dates)
    start = min((state.start_timestamp for state in symbol_states.values() if state.start_timestamp is not None), default=None)
    end = max((state.end_timestamp for state in symbol_states.values() if state.end_timestamp is not None), default=None)
    missing_dates = []
    if start is not None and end is not None:
        start_date = pd.Timestamp(start, unit="ms", tz="UTC").date()
        end_date = pd.Timestamp(end, unit="ms", tz="UTC").date()
        dates = pd.date_range(start_date, end_date, freq="D")
        missing_dates = sorted(set(dates.strftime("%Y-%m-%d")) - observed_dates)
    totals = {
        key: int(sum(getattr(state, key) for state in symbol_states.values()))
        for key in ("gap_count", "irregular_interval_count", "unquantifiable_gap_count", "potential_missing_minutes")
    }
    totals["max_gap_ms"] = max((state.max_gap_ms for state in symbol_states.values()), default=0)
    return {
        "start_timestamp": start, "end_timestamp": end,
        "start_timestamp_utc": _iso_ms(start), "end_timestamp_utc": _iso_ms(end),
        "observed_date_count": len(observed_dates), "missing_calendar_dates": missing_dates,
        "totals": totals, "symbols": symbols,
    }


def _build_issues(
    checks: dict[str, Any], canonical_report_present: bool, temporal: dict[str, Any],
    numeric: dict[str, Any], ohlc: dict[str, int],
) -> list[dict[str, str]]:
    issues = []

    def add(severity: str, code: str, message: str) -> None:
        issues.append({"severity": severity, "code": code, "message": message})

    for name, check in checks.items():
        if not check["passed"]:
            add("error", name, check.get("message", "Контрольная проверка не пройдена."))
    if not canonical_report_present:
        add("warning", "canonical_report_missing", "Отчёт Canonical Data не найден.")

    totals = temporal["totals"]
    warnings = [
        (totals["gap_count"], "time_gaps", f"Обнаружены временные разрывы: {totals['gap_count']}; они не заполнялись."),
        (totals["irregular_interval_count"], "irregular_intervals", f"Нерегулярные интервалы: {totals['irregular_interval_count']}."),
        (temporal["missing_calendar_dates"], "missing_calendar_dates", f"Отсутствующие календарные даты: {', '.join(temporal['missing_calendar_dates'])}."),
        (ohlc["invalid_ohlc_rows"], "ohlc_logic", f"Строки с нарушениями логики OHLC: {ohlc['invalid_ohlc_rows']}."),
    ]
    for condition, code, message in warnings:
        if condition:
            add("warning", code, message)

    for column, stats in numeric.items():
        nonfinite = sum(stats[key] for key in ("null_count", "nan_count", "positive_infinite_count", "negative_infinite_count"))
        if nonfinite:
            add("warning", f"nonfinite_{column}", f"Неконечные или отсутствующие значения: {nonfinite}.")
    for column in (*PRICE_COLUMNS, "volume"):
        stats = numeric[column]
        if stats["zero_count"] or stats["negative_count"]:
            message = (
                f"Нули: {stats['zero_count']}, отрицательные: {stats['negative_count']}; "
                "требуется учёт типа инструмента."
            )
            add("warning", f"zero_negative_{column}", message)
    return issues


def _format_number(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return lines


def _markdown_section(title: str, headers: list[str], rows: list[list[Any]]) -> list[str]:
    return [title, "", *_markdown_table(headers, rows), ""]


def _to_markdown(manifest: dict[str, Any]) -> str:
    files = manifest["files"]
    temporal = manifest["temporal"]
    lines = [
        "# Data Validation", "",
        f"- Общий статус: **{manifest['status']}**",
        f"- Запуск UTC: `{manifest['run_at_utc']}`",
        f"- Parquet в манифесте: **{files['manifest_file_count']}**",
        f"- Обработано Parquet: **{files['processed_file_count']}**",
        f"- Строк в метаданных: **{files['parquet_row_count']}**",
        f"- Инструментов с временными наблюдениями: **{len(temporal['symbols'])}**",
        f"- Потенциальных 64-барных окон: **{manifest['potential_windows']['total_count']}**", "",
    ]
    rows = [[name, "passed" if check["passed"] else "failed"] for name, check in manifest["checks"].items()]
    lines.extend(_markdown_section("## Структура и целостность", ["Проверка", "Статус"], rows))

    file_rows = []
    for record in files["records"]:
        processing = "OK" if record["processed"] else record["error"] or "not_processed"
        file_rows.append([
            record["path"], record["expected_row_count"], record["actual_row_count"],
            "OK" if record["sha256_matches"] else "FAIL",
            "OK" if record["schema_matches"] else "FAIL", processing,
        ])
    lines.extend(_markdown_section("### Файлы", ["Файл", "Строк ожидалось", "Строк фактически", "SHA-256", "Схема", "Обработка"], file_rows))
    lines.extend([
        "## Временное покрытие", "",
        f"- Начало: `{temporal['start_timestamp_utc']}`",
        f"- Конец: `{temporal['end_timestamp_utc']}`",
        f"- Наблюдаемых календарных дат: **{temporal['observed_date_count']}**",
        f"- Отсутствующие даты: {', '.join(temporal['missing_calendar_dates']) or '—'}", "",
    ])
    lines.extend(_markdown_section("### Сводка временных интервалов", ["Показатель", "Значение"], [[name, value] for name, value in temporal["totals"].items()]))

    numeric_rows = []
    for column, stats in manifest["numeric_stats"].items():
        numeric_rows.append([
            column, stats["count"], stats["null_count"], stats["nan_count"],
            stats["positive_infinite_count"], stats["negative_infinite_count"],
            *[_format_number(stats[key]) for key in ("min", "max", "mean", "std")],
        ])
    lines.extend(_markdown_section("## Статистика OHLCV и RD", ["Поле", "Значений", "Null", "NaN", "+inf", "-inf", "Min", "Max", "Mean", "Std"], numeric_rows))
    lines.extend(["Минимум, максимум, среднее и std рассчитаны по конечным значениям; std использует ddof=1.", ""])
    sign_rows = [
        [column, manifest["numeric_stats"][column]["zero_count"], manifest["numeric_stats"][column]["negative_count"]]
        for column in (*PRICE_COLUMNS, "volume")
    ]
    lines.extend(_markdown_section("### Нулевые и отрицательные цены и объёмы", ["Поле", "Нули", "Отрицательные"], sign_rows))
    lines.extend([
        "Эти значения не классифицированы автоматически как ошибки.", "",
    ])

    rd_diag = manifest.get("rd_boundary_diagnostics", {})
    rd_rows = [
        [
            label,
            rd_diag.get(key, {}).get("transition_count", 0),
            _format_number(rd_diag.get(key, {}).get("mean_abs_delta")),
        ]
        for label, key in (
            ("Полночь (00:00 UTC)", "midnight_utc"),
            ("4-часовые границы (04:00, 08:00, 12:00, 16:00, 20:00 UTC)", "four_hour_boundary_utc"),
            ("Обычные минуты внутри интервала", "regular_minutes"),
        )
    ]
    ratio_str = _format_number(rd_diag.get("midnight_to_regular_ratio"))
    lines.extend(_markdown_section(
        "### RD и скачки на границах интервалов",
        ["Сегмент времени (UTC)", "Переходов 1m", "Средний |ΔRD|"],
        rd_rows,
    ))
    lines.extend([
        f"- Отношение среднего `|ΔRD|` в полночь к обычным минутам: **{ratio_str}**.",
        "- Экстремальные RD на границах 4h/12h/24h не являются автоматически ошибками записи.",
        "- Момент доступности RD и риск пересчёта проверяются отдельно.",
        "",
    ])
    lines.extend(_markdown_section("## Логические проверки OHLC", ["Проверка", "Нарушений"], [[name, count] for name, count in manifest["ohlc_checks"].items()]))

    symbol_rows = []
    for symbol, stats in temporal["symbols"].items():
        symbol_rows.append([
            symbol, stats["start_timestamp_utc"], stats["end_timestamp_utc"], stats["available_date_count"],
            stats["gap_count"], stats["irregular_interval_count"], stats["potential_missing_minutes"],
            stats["max_gap_ms"], stats["potential_window_count"],
        ])
    lines.extend(_markdown_section(
        "## Временная структура и потенциальные окна",
        ["Symbol", "Начало", "Конец", "Дат", "Разрывы", "Нерегулярные", "Потенциально отсутствующие минуты", "Max gap, мс", "Окна"],
        symbol_rows,
    ))
    lines.extend([
        "Окно требует 64 последовательных минутных наблюдения с конечными значениями шести каналов.",
        "Это техническая оценка, а не окончательное количество обучающих примеров.", "",
        "## Проблемы и предупреждения", "",
    ])
    if not manifest["issues"]:
        lines.append("Проблемы и предупреждения не обнаружены.")
    for issue in manifest["issues"]:
        lines.append(f"- **{issue['severity']} / {issue['code']}**: {issue['message']}")
    lines.extend(["", "## Ограничения", ""])
    lines.extend(f"- {limitation}" for limitation in manifest["limitations"])
    lines.append(f"- Поля {', '.join(OPTIONAL_COLUMNS)} проверены только в схеме; значения не анализировались.")
    return "\n".join(lines) + "\n"


def _write_outputs(manifest: dict[str, Any], manifest_path: Path, report_path: Path) -> None:
    for target in (manifest_path, report_path):
        if target.exists():
            raise FileExistsError(f"Результат Data Validation уже существует: {target}")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".data-validation-", dir=manifest_path.parent) as temporary_dir:
        staging = Path(temporary_dir)
        staged_manifest = staging / "manifest.json"
        staged_report = staging / "report.md"
        staged_manifest.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        staged_report.write_text(_to_markdown(manifest), encoding="utf-8")
        staged_manifest.replace(manifest_path)
        try:
            staged_report.replace(report_path)
        except BaseException:
            manifest_path.unlink(missing_ok=True)
            raise


def run_data_validation(
    canonical_manifest_path: str | Path = "data/manifests/canonical-data-manifest.json",
    validation_manifest_path: str | Path = "data/manifests/data-validation-manifest.json",
    report_path: str | Path = "data/reports/data-validation-report.md",
    canonical_report_path: str | Path = "data/reports/canonical-data-report.md",
    base_dir: str | Path = ".", progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    canonical_manifest_path = Path(canonical_manifest_path)
    validation_manifest_path = Path(validation_manifest_path)
    report_path = Path(report_path)
    canonical_report_path = Path(canonical_report_path)
    base_dir = Path(base_dir)
    canonical_manifest_sha256 = _sha256(canonical_manifest_path)
    canonical = json.loads(canonical_manifest_path.read_text(encoding="utf-8"))
    canonical_report_sha256 = _sha256(canonical_report_path) if canonical_report_path.is_file() else None
    outputs = sorted(canonical.get("outputs", []), key=lambda item: (item.get("date", ""), item["path"]))
    expected_schema = _schema_signature(canonical.get("schema", []))
    missing_process_columns = [column for column in PROCESS_COLUMNS if column not in dict(expected_schema)]

    numeric = {column: NumericAccumulator() for column in NUMERIC_COLUMNS}
    ohlc = dict.fromkeys(("high_below_low", "high_below_max_open_close", "low_above_min_open_close", "invalid_ohlc_rows"), 0)
    symbol_states: dict[str, SymbolState] = {}
    seen_timestamps: dict[str, np.ndarray] = {}
    results: dict[str, Any] = {
        "within_file_duplicate_rows": 0, "cross_file_duplicate_rows": 0,
        "timestamp_utc_mismatch_count": 0, "invalid_timestamp_count": 0, "null_symbol_count": 0,
        "unsorted_files": [], "duplicate_examples": [],
        "rd_jumps": {  # <-- добавили структуру для накопления
            "midnight_utc": {"sum": 0.0, "count": 0},
            "four_hour_boundary_utc": {"sum": 0.0, "count": 0},
            "regular_minutes": {"sum": 0.0, "count": 0},
        },
    }
    file_records = []

    for index, output in enumerate(outputs, start=1):
        if progress:
            progress(f"Проверка {index}/{len(outputs)}: {output['path']}")
        record, table, frame = _read_parquet(output, base_dir, expected_schema, missing_process_columns)
        file_records.append(record)
        if frame is None or table is None:
            continue
        frame.attrs["path"] = output["path"]
        _analyze_frame(table, frame, numeric, ohlc, symbol_states, seen_timestamps, results)

    files, checks = _build_file_checks(canonical, file_records, missing_process_columns, results, symbol_states)
    temporal = _summarise_temporal(symbol_states)
    numeric_results = {column: stats.as_dict() for column, stats in numeric.items()}
    issues = _build_issues(checks, canonical_report_sha256 is not None, temporal, numeric_results, ohlc)
    structural_failed = any(not check["passed"] for check in checks.values())
    status = "failed" if structural_failed else ("passed_with_warnings" if issues else "passed")
    total_windows = sum(state.window_count for state in symbol_states.values())

    rd_diagnostics: dict[str, Any] = {}
    for bucket, acc in results["rd_jumps"].items():
        cnt = int(acc["count"])
        rd_diagnostics[bucket] = {
            "transition_count": cnt,
            "mean_abs_delta": float(acc["sum"] / cnt) if cnt > 0 else None,
        }
    reg_mean = rd_diagnostics["regular_minutes"]["mean_abs_delta"]
    mid_mean = rd_diagnostics["midnight_utc"]["mean_abs_delta"]
    rd_diagnostics["midnight_to_regular_ratio"] = (
        float(mid_mean / reg_mean) if (reg_mean and mid_mean is not None) else None
    )

    manifest = {
        "status": status, "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "canonical_manifest": {"path": _display_path(canonical_manifest_path), "sha256": canonical_manifest_sha256},
        "canonical_report": {
            "path": _display_path(canonical_report_path),
            "present": canonical_report_sha256 is not None, "sha256": canonical_report_sha256,
        },
        "validation_module": {"path": _display_path(Path(__file__)), "sha256": _sha256(Path(__file__))},
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "pyarrow": pa.__version__},
        "parameters": {
            "expected_interval_ms": MINUTE_MS, "window_size": WINDOW_SIZE, "numeric_columns": list(NUMERIC_COLUMNS),
            "timestamp_unit": "Unix milliseconds", "timezone": "UTC", "std_ddof": 1, "directory_date_validation": False,
        },
        "files": files, "checks": checks, "numeric_stats": numeric_results,
        "ohlc_checks": ohlc, "temporal": temporal,
        "potential_windows": {
            "window_size": WINDOW_SIZE, "total_count": int(total_windows),
            "by_symbol": {symbol: stats["potential_window_count"] for symbol, stats in temporal["symbols"].items()},
            "interpretation": "technical_input_window_completeness_estimate",
        },
        "rd_boundary_diagnostics": rd_diagnostics,
        "issues": issues, "limitations": list(LIMITATIONS),
    }
    _write_outputs(manifest, validation_manifest_path, report_path)
    if progress:
        progress(f"Data Validation завершён со статусом {status}")
    return manifest
