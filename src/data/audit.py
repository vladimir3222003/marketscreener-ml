"""
В рамках данного шага мы предусмотрели следующие проверки для датасета:
1. Схема данных — наличие обязательных колонок и обнаружение неожиданных
2. Пропуски — количество отсутствующих значений
3. Типы данных — возможность преобразования значений в числовые типы
4. Числовые значения — обнаружение NaN, inf и некорректных значений
5. Временные метки — корректность timestamps, порядок, дубликаты и минутные интервалы
6. Разрез по инструментам — проверка каждого symbol, периода и покрытия данными
7. OHLCV — логическая согласованность цен открытия, максимума, минимума, закрытия и объёма
8. rd_value — проверка наличия и корректности значений
9. signal_barrier и custom_label — фиксация их наличия и ограничений на использование
"""


from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_object_dtype, is_string_dtype

REQUIRED_COLUMNS = (
    "timestamp",
    "symbol",
    "rd_value",
    "open",
    "high",
    "low",
    "close",
    "volume",
)
OPTIONAL_COLUMNS = ("signal_barrier", "custom_label")
PRICE_COLUMNS = ("open", "high", "low", "close")
NUMERIC_COLUMNS = ("rd_value", *PRICE_COLUMNS, "volume")
MINUTE_MS = 60_000
MINUTE = pd.Timedelta(minutes=1)


def _missing_mask(series: pd.Series) -> pd.Series:
    missing = series.isna()
    if is_object_dtype(series.dtype) or is_string_dtype(series.dtype):
        missing |= series.astype("string").str.strip().eq("").fillna(False)
    return missing.fillna(False).astype(bool)


def _numeric(series: pd.Series) -> pd.Series:
    boolean_mask = series.map(lambda value: isinstance(value, (bool, np.bool_)))

    cleaned = series.mask(boolean_mask)

    return pd.to_numeric(
        cleaned,
        errors="coerce",
    ).astype("float64")

def _finite_mask(numeric: pd.Series) -> pd.Series:
    return numeric.notna() & pd.Series(np.isfinite(numeric.to_numpy()), index=numeric.index)


def _iso_timestamp(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    return pd.Timestamp(value).isoformat().replace("+00:00", "Z")


def _audit(dataframe: pd.DataFrame) -> dict[str, Any]:
    errors: dict[str, int] = {}

    def add_error(code: str, count: int) -> None:
        if count:
            errors[code] = int(count)

    # 2. Проверка схемы: обязательные поля и допустимые дополнительные столбцы.
    row_count = len(dataframe)
    known_columns = {*REQUIRED_COLUMNS, *OPTIONAL_COLUMNS}
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in dataframe]
    unexpected_columns = [str(column) for column in dataframe.columns if column not in known_columns]
    add_error("unexpected_columns", len(unexpected_columns))
    add_error("empty_dataset", int(row_count == 0))
    add_error("missing_required_columns", len(missing_columns))

    # 3. Проверка значений: пропуски, числовые типы, Boolean и бесконечности.
    missing: dict[str, pd.Series] = {}
    columns: dict[str, dict[str, Any]] = {}
    for column in dataframe.columns:
        missing[column] = _missing_mask(dataframe[column])
        columns[column] = {
            "dtype": str(dataframe[column].dtype),
            "missing_count": int(missing[column].sum()),
        }
        if column in REQUIRED_COLUMNS:
            add_error(f"missing_{column}", columns[column]["missing_count"])

    symbols = pd.Series(pd.NA, index=dataframe.index, dtype="string")

    if "symbol" in dataframe:
        raw_symbols = dataframe["symbol"].astype("string")

        whitespace_mask = (
        ~missing["symbol"]
        & raw_symbols.ne(raw_symbols.str.strip()).fillna(False))

        add_error("symbol_surrounding_whitespace", int(whitespace_mask.sum()))

        symbols = raw_symbols.mask(missing["symbol"])

    numeric: dict[str, pd.Series] = {}
    finite: dict[str, pd.Series] = {}
    for column in NUMERIC_COLUMNS:
        if column not in dataframe:
            continue
        numeric[column] = _numeric(dataframe[column])
        finite[column] = _finite_mask(numeric[column])
        invalid = ~missing[column] & numeric[column].isna()
        infinite = numeric[column].notna() & ~finite[column]
        columns[column].update(
            {
                "numeric_conversion_errors": int(invalid.sum()),
                "infinite_values": int(infinite.sum()),
            }
        )
        add_error(f"invalid_numeric_{column}", int(invalid.sum()))
        add_error(f"infinite_{column}", int(infinite.sum()))

    if "rd_value" in numeric:
        rd_values = numeric["rd_value"].loc[finite["rd_value"]]
        columns["rd_value"]["value_range"] = {
            "min": float(rd_values.min()) if not rd_values.empty else None,
            "max": float(rd_values.max()) if not rd_values.empty else None,
        }

    # 4. Анализ времени: Unix ms, порядок, дубликаты, gaps и покрытие по инструментам.
    timestamps = pd.Series(pd.NaT, index=dataframe.index, dtype="datetime64[ns, UTC]")
    timestamp_details: dict[str, Any] = {
        "expected_unit": "Unix milliseconds",
        "expected_timezone": "UTC",
        "missing_count": 0,
        "invalid_count": 0,
        "valid_count": 0,
        "not_aligned_to_minute": 0,
        "start_timestamp": None,
        "end_timestamp": None,
    }
    if "timestamp" in dataframe:
        timestamp_numbers = _numeric(dataframe["timestamp"])
        timestamp_finite = _finite_mask(timestamp_numbers)
        whole_milliseconds = timestamp_finite & timestamp_numbers.mod(1).eq(0)
        candidates = timestamp_numbers.where(whole_milliseconds)
        timestamps = pd.to_datetime(candidates, unit="ms", utc=True, errors="coerce")
        invalid_timestamps = ~missing["timestamp"] & timestamps.isna()
        valid_timestamps = ~missing["timestamp"] & timestamps.notna()
        unaligned = valid_timestamps & timestamp_numbers.mod(MINUTE_MS).ne(0)
        valid_values = timestamps.loc[valid_timestamps]
        timestamp_details.update(
            {
                "missing_count": int(missing["timestamp"].sum()),
                "invalid_count": int(invalid_timestamps.sum()),
                "valid_count": int(valid_timestamps.sum()),
                "not_aligned_to_minute": int(unaligned.sum()),
                "start_timestamp": _iso_timestamp(valid_values.min()) if not valid_values.empty else None,
                "end_timestamp": _iso_timestamp(valid_values.max()) if not valid_values.empty else None,
            }
        )
        columns["timestamp"].update(
            {
                "numeric_conversion_errors": int((~missing["timestamp"] & timestamp_numbers.isna()).sum()),
                "infinite_values": int((timestamp_numbers.notna() & ~timestamp_finite).sum()),
            }
        )
        add_error("invalid_timestamp", timestamp_details["invalid_count"])
        add_error("timestamp_not_aligned_to_minute", timestamp_details["not_aligned_to_minute"])

    temporal = pd.DataFrame({"symbol": symbols, "timestamp": timestamps})
    valid_times = temporal["timestamp"].dropna()
    global_differences = valid_times.diff()
    timestamp_details.update(
        {
            "global_monotonic": bool(valid_times.is_monotonic_increasing),
            "global_out_of_order_rows": int(global_differences.lt(pd.Timedelta(0)).sum()),
            "out_of_order_rows_within_symbols": 0,
            "unsorted_symbols": [],
        }
    )

    keys = temporal.dropna()
    duplicate_rows = keys.duplicated(["symbol", "timestamp"], keep=False)
    duplicates = {
        "extra_rows": int(keys.duplicated(["symbol", "timestamp"], keep="first").sum()),
        "groups": int(keys.loc[duplicate_rows].groupby(["symbol", "timestamp"]).ngroups),
    }
    add_error("duplicate_symbol_timestamp", duplicates["extra_rows"])

    gaps = {
        "gap_count": 0,
        "estimated_missing_rows": 0,
        "unquantifiable_gaps": 0,
        "irregular_interval_count": 0,
    }
    coverage: list[dict[str, Any]] = []
    unsorted_symbols: list[str] = []

    for symbol, group in temporal.loc[temporal["symbol"].notna()].groupby("symbol", sort=True):
        valid_group = group.loc[group["timestamp"].notna()]
        times = valid_group["timestamp"]
        out_of_order = int(times.diff().lt(pd.Timedelta(0)).sum())
        if out_of_order:
            unsorted_symbols.append(str(symbol))

        ordered = times.sort_values().drop_duplicates()
        differences = ordered.diff()
        gap_mask = differences.gt(MINUTE)
        exact_gap_mask = gap_mask & differences.mod(MINUTE).eq(pd.Timedelta(0))
        missing_counts = (differences.loc[exact_gap_mask] / MINUTE).astype("int64") - 1
        estimated_missing = int(missing_counts.sum())
        gap_count = int(gap_mask.sum())
        unquantifiable = int((gap_mask & ~exact_gap_mask).sum())
        irregular = int((differences.notna() & differences.ne(MINUTE)).sum())

        coverage.append(
            {
                "symbol": str(symbol),
                "row_count": int(len(group)),
                "valid_timestamp_count": int(len(valid_group)),
                "start_timestamp": _iso_timestamp(times.min()) if not times.empty else None,
                "end_timestamp": _iso_timestamp(times.max()) if not times.empty else None,
                "duplicate_rows": int(times.duplicated().sum()),
                "out_of_order_rows": out_of_order,
                "gap_count": gap_count,
                "estimated_missing_rows": estimated_missing,
                "unquantifiable_gaps": unquantifiable,
            }
        )
        gaps["gap_count"] += gap_count
        gaps["estimated_missing_rows"] += estimated_missing
        gaps["unquantifiable_gaps"] += unquantifiable
        gaps["irregular_interval_count"] += irregular
        timestamp_details["out_of_order_rows_within_symbols"] += out_of_order

    timestamp_details["unsorted_symbols"] = unsorted_symbols
    add_error("timestamp_not_sorted_within_symbol", timestamp_details["out_of_order_rows_within_symbols"])
    add_error("time_gaps", gaps["gap_count"])
    add_error("irregular_time_intervals", gaps["irregular_interval_count"] - gaps["gap_count"])

    # 5. Проверка OHLCV: положительность цен, согласованность свечей и корректность объёма.
    violations = {
        "high_below_open": 0,
        "high_below_close": 0,
        "high_below_low": 0,
        "low_above_open": 0,
        "low_above_close": 0,
    }
    invalid_candles = 0

    # Независимо проверяем каждую доступную цену
    for column in PRICE_COLUMNS:
        if column not in numeric:
            continue

        nonpositive = finite[column] & numeric[column].le(0)

        columns[column]["nonpositive_values"] = int(nonpositive.sum())

        add_error(
            f"nonpositive_{column}",
            int(nonpositive.sum()),
        )

    # Совместная проверка свечи возможна только при наличии всех OHLC.
    ohlc_checked = all(column in numeric for column in PRICE_COLUMNS)

    if ohlc_checked:
        comparable = pd.Series(True, index=dataframe.index)

        for column in PRICE_COLUMNS:
            comparable &= finite[column]

        masks = {
            "high_below_open": comparable & numeric["high"].lt(numeric["open"]),
            "high_below_close": comparable & numeric["high"].lt(numeric["close"]),
            "high_below_low": comparable & numeric["high"].lt(numeric["low"]),
            "low_above_open": comparable & numeric["low"].gt(numeric["open"]),
            "low_above_close": comparable & numeric["low"].gt(numeric["close"]),
        }

        invalid_mask = pd.Series(False, index=dataframe.index)

        for code, mask in masks.items():
            violations[code] = int(mask.sum())
            invalid_mask |= mask

        invalid_candles = int(invalid_mask.sum())
        add_error("invalid_ohlc_candles", invalid_candles)

    if "volume" in numeric:
        negative = finite["volume"] & numeric["volume"].lt(0)
        zero = finite["volume"] & numeric["volume"].eq(0)
        columns["volume"]["negative_values"] = int(negative.sum())
        columns["volume"]["zero_values"] = int(zero.sum())
        add_error("negative_volume", int(negative.sum()))

    # 6. Контроль происхождения: фиксируем нерешённые вопросы без назначения ML-ролей.
    provenance = {
        "rd_value": {
            "origin": "requires_confirmation",
            "available_at_inference": "requires_confirmation",
        },
        "signal_barrier": {
            "present": "signal_barrier" in dataframe,
            "missing_count": columns.get("signal_barrier", {}).get("missing_count"),
            "origin": "requires_confirmation",
            "ml_usage": "forbidden",
        },
        "custom_label": {
            "present": "custom_label" in dataframe,
            "role": "requires_confirmation",
        },
    }
    notes = ["Подтвердить происхождение rd_value и его доступность на момент inference."]
    if "signal_barrier" in dataframe:
        notes.append("Подтвердить происхождение signal_barrier; использовать поле в ML запрещено.")
    if "custom_label" in dataframe:
        notes.append("Подтвердить роль custom_label, его происхождение и момент доступности.")

    # 7. Формирование результатов: статус и данные для Markdown-отчёта и manifest.
    return {
        "status": "failed" if errors else "passed",
        "summary": {
            "row_count": row_count,
            "column_count": len(dataframe.columns),
            "start_timestamp": timestamp_details["start_timestamp"],
            "end_timestamp": timestamp_details["end_timestamp"],
            "unique_symbols": int(symbols.nunique(dropna=True)),
            "missing_cells": int(sum(item["missing_count"] for item in columns.values())),
        },
        "schema": {
            "required_columns": list(REQUIRED_COLUMNS),
            "optional_columns": list(OPTIONAL_COLUMNS),
            "missing_columns": missing_columns,
            "unexpected_columns": unexpected_columns,
            "columns": columns,
        },
        "timestamp": timestamp_details,
        "duplicates": duplicates,
        "time_gaps": gaps,
        "symbols": {"coverage": coverage},
        "ohlc": {
            "checked": ohlc_checked,
            "invalid_candles": invalid_candles,
            "violations": violations},
        "provenance": provenance,
        "errors": errors,
        "notes": notes,
    }


def _to_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    source = report["source"]
    lines = [
        "# Data Audit",
        "",
        f"- Статус технических проверок: **{report['status']}**",
        f"- Источник: `{source['file_name']}`",
        f"- Размер: {source['size_bytes']} байт",
        f"- SHA-256: `{source['sha256']}`",
        "",
        "## Сводка",
        "",
        "| Метрика | Значение |",
        "|---|---:|",
    ]
    for label, key in (
        ("Строк", "row_count"),
        ("Столбцов", "column_count"),
        ("Начало периода", "start_timestamp"),
        ("Конец периода", "end_timestamp"),
        ("Уникальных инструментов", "unique_symbols"),
        ("Пропущенных ячеек", "missing_cells"),
    ):
        lines.append(f"| {label} | {summary[key] if summary[key] is not None else '—'} |")

    lines.extend(
        [
            f"| Дубликаты symbol + timestamp | {report['duplicates']['extra_rows']} |",
            f"| Временные разрывы | {report['time_gaps']['gap_count']} |",
            f"| Оценка пропущенных баров | {report['time_gaps']['estimated_missing_rows']} |",
            f"| Разрывы без точной оценки | {report['time_gaps']['unquantifiable_gaps']} |",
            f"| Некорректные OHLC-свечи | "
            f"{report['ohlc']['invalid_candles'] if report['ohlc']['checked'] else 'не проверено'} |",
            "",
            "## Схема и пропуски",
            "",
            "| Столбец | dtype | Пропуски | Нечисловые | Бесконечные |",
            "|---|---|---:|---:|---:|"
        ]
    )
    for name, details in report["schema"]["columns"].items():
        lines.append(
            f"| {name} | {details['dtype']} | {details['missing_count']} | "
            f"{details.get('numeric_conversion_errors', '—')} | {details.get('infinite_values', '—')} |"
        )

    if report["schema"]["missing_columns"]:
        lines.append(f"\nОтсутствуют столбцы: {', '.join(report['schema']['missing_columns'])}.")
    if report["schema"]["unexpected_columns"]:
        lines.append(f"\nДополнительные столбцы: {', '.join(report['schema']['unexpected_columns'])}.")

    lines.extend(
        [
            "",
            "## Покрытие по инструментам",
            "",
            "| symbol | Строк | Начало | Конец | Дубликаты | Нарушения порядка | Разрывы |",
            "|---|---:|---|---|---:|---:|---:|",
        ]
    )
    for item in report["symbols"]["coverage"]:
        lines.append(
            f"| {item['symbol']} | {item['row_count']} | {item['start_timestamp'] or '—'} | "
            f"{item['end_timestamp'] or '—'} | {item['duplicate_rows']} | "
            f"{item['out_of_order_rows']} | {item['gap_count']} |"
        )

    lines.extend(["", "## OHLCV", "", "| Проверка | Количество |", "|---|---:|"])
    lines.append(
    f"| Полнота проверки OHLC | "
    f"{'выполнена' if report['ohlc']['checked'] else 'не выполнена: отсутствуют ценовые столбцы'} |")
    for code, count in report["ohlc"]["violations"].items():
        lines.append(f"| {code} | {count} |")
    for column in PRICE_COLUMNS:
        details = report["schema"]["columns"].get(column, {})
        lines.append(f"| {column} <= 0 | {details.get('nonpositive_values', '—')} |")
    volume = report["schema"]["columns"].get("volume", {})
    lines.append(f"| volume < 0 | {volume.get('negative_values', '—')} |")
    lines.append(f"| volume == 0 | {volume.get('zero_values', '—')} |")

    lines.extend(["", "## Выявленные проблемы", ""])
    if report["errors"]:
        for code, count in report["errors"].items():
            lines.append(f"- `{code}`: {count}")
    else:
        lines.append("Проблем не обнаружено.")

    lines.extend(["", "## Требует подтверждения", ""])
    lines.extend(f"- {note}" for note in report["notes"])
    return "\n".join(lines) + "\n"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def audit_csv(csv_path: str | Path, output_dir: str | Path = ".") -> dict[str, Any]:
    """Аудирует минутный CSV и сохраняет data-audit.md и dataset-manifest.json."""
    # 1. Загрузка CSV: фиксируем размер и SHA-256 исходного файла.
    path = Path(csv_path)
    source = {
        "file_name": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }
    try:
        dataframe = pd.read_csv(path, low_memory=False, dtype={"symbol": "string"})
    except pd.errors.EmptyDataError as error:
        raise ValueError("CSV не содержит строку заголовка") from error

    report = _audit(dataframe)
    report["source"] = source
    manifest = {
        **source,
        "row_count": report["summary"]["row_count"],
        "column_count": report["summary"]["column_count"],
        "schema": [
            {"name": column, "dtype": str(dataframe[column].dtype)} for column in dataframe.columns
        ],
        "time_range": {
            "start": report["summary"]["start_timestamp"],
            "end": report["summary"]["end_timestamp"],
            "unit": "Unix milliseconds",
            "timezone": "UTC",
        },
        "unique_symbols": report["summary"]["unique_symbols"],
    }

    root = Path(output_dir)
    report_path = root / "reports" / "data-audit.md"
    manifest_path = root / "manifests" / "dataset-manifest.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(_to_markdown(report), encoding="utf-8")
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Аудит минутного OHLCV CSV")
    parser.add_argument("csv_path", help="Путь к исходному CSV")
    parser.add_argument("--output-dir", default=".", help="Корень для reports/ и manifests/")
    args = parser.parse_args()
    try:
        report = audit_csv(args.csv_path, args.output_dir)
    except (OSError, ValueError, pd.errors.ParserError) as error:
        parser.exit(2, f"Не удалось выполнить аудит: {error}\n")

    print(f"Статус: {report['status']}")
    print(f"Отчёт: {Path(args.output_dir) / 'reports' / 'data-audit.md'}")
    print(f"Манифест: {Path(args.output_dir) / 'manifests' / 'dataset-manifest.json'}")
    return int(report["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
