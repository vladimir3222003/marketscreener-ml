from __future__ import annotations

import json
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError as error:
    raise ImportError("Для построения Canonical Data требуется pyarrow.") from error

from src.data.audit import NUMERIC_COLUMNS, OPTIONAL_COLUMNS, REQUIRED_COLUMNS, _sha256

CANONICAL_COLUMNS = ("timestamp", "timestamp_utc", *REQUIRED_COLUMNS[1:], *OPTIONAL_COLUMNS)
PANDAS_DTYPES = {
    "timestamp": "int64",
    "timestamp_utc": "datetime64[ns, UTC]",
    "symbol": "string",
    **{column: "float64" for column in NUMERIC_COLUMNS},
    **{column: "string" for column in OPTIONAL_COLUMNS},
}
ARROW_TYPES = {
    "timestamp": pa.int64(),
    "timestamp_utc": pa.timestamp("us", tz="UTC"),
    "symbol": pa.string(),
    **{column: pa.float64() for column in NUMERIC_COLUMNS},
    **{column: pa.string() for column in OPTIONAL_COLUMNS},
}
PARQUET_DTYPES = {column: str(data_type) for column, data_type in ARROW_TYPES.items()}
CANONICALIZATION_RULES = (
    "Все исходные CSV обрабатываются рекурсивно в детерминированном порядке.",
    "Создаётся один Parquet-файл на исходную дату.",
    "Исходный timestamp сохраняется в int64 без округления и сдвигов; timestamp_utc добавляется отдельно.",
    "OHLCV и rd_value преобразуются только к float64 без экономических преобразований.",
    "Данные сортируются по symbol и timestamp; строки не удаляются и не заполняются.",
    "Временные разрывы сохраняются без заполнения и интерполяции.",
    "signal_barrier и custom_label сохраняются как nullable-строки без интерпретации и использования.",
    "Неизвестные колонки, несоответствие symbol имени файла и дубликаты symbol + timestamp останавливают сборку.",
    "Результаты публикуются только после успешной обработки и проверки всех исходных файлов.",
)


class CanonicalDataError(ValueError):
    pass


def discover_csv_files(raw_dir: str | Path) -> list[Path]:
    root = Path(raw_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Каталог с исходными данными не найден: {root}")
    files = sorted(
        (path for path in root.rglob("*.csv") if path.is_file()),
        key=lambda path: path.relative_to(root).as_posix(),
    )
    if not files:
        raise FileNotFoundError(f"CSV-файлы не найдены: {root}")
    return files


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _timestamp_int64(series: pd.Series, source: Path) -> pd.Series:
    if pd.api.types.is_bool_dtype(series.dtype):
        raise CanonicalDataError(f"Некорректный Boolean timestamp: {source}")
    try:
        numeric = pd.to_numeric(series, errors="raise")
    except (TypeError, ValueError) as error:
        raise CanonicalDataError(f"Timestamp содержит нечисловые значения: {source}") from error
    if numeric.isna().any():
        raise CanonicalDataError(f"Timestamp содержит пропущенные значения: {source}")
    if pd.api.types.is_float_dtype(numeric.dtype) and not np.isfinite(numeric.to_numpy()).all():
        raise CanonicalDataError(f"Timestamp содержит бесконечные значения: {source}")
    if numeric.mod(1).ne(0).any():
        raise CanonicalDataError(f"Timestamp содержит дробные миллисекунды: {source}")
    limits = np.iinfo(np.int64)
    if numeric.lt(limits.min).any() or numeric.gt(limits.max).any():
        raise CanonicalDataError(f"Timestamp выходит за пределы int64: {source}")
    try:
        return numeric.astype("int64")
    except (OverflowError, TypeError, ValueError) as error:
        raise CanonicalDataError(f"Не удалось преобразовать timestamp к int64: {source}") from error


def _numeric_float64(series: pd.Series, column: str, source: Path) -> pd.Series:
    if pd.api.types.is_bool_dtype(series.dtype):
        raise CanonicalDataError(f"Колонка {column} содержит Boolean: {source}")
    try:
        numeric = pd.to_numeric(series, errors="raise")
        return numeric.astype("float64")
    except (OverflowError, TypeError, ValueError) as error:
        raise CanonicalDataError(f"Колонка {column} содержит некорректные числа: {source}") from error


def _source_date(source: Path) -> str:
    name = source.parent.name
    try:
        parsed = datetime.strptime(name, "%Y-%m-%d")
    except ValueError as error:
        raise CanonicalDataError(f"Ожидался каталог YYYY-MM-DD: {source.parent}") from error
    if parsed.strftime("%Y-%m-%d") != name:
        raise CanonicalDataError(f"Ожидался каталог YYYY-MM-DD: {source.parent}")
    return name


def _canonicalize_file(source: Path, raw_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    try:
        frame = pd.read_csv(
            source,
            low_memory=False,
            dtype={"symbol": "string", **{column: "string" for column in OPTIONAL_COLUMNS}},
        )
    except pd.errors.EmptyDataError as error:
        raise CanonicalDataError(f"CSV не содержит заголовок: {source}") from error

    known_columns = {*REQUIRED_COLUMNS, *OPTIONAL_COLUMNS}
    unknown = [str(column) for column in frame.columns if column not in known_columns]
    if unknown:
        raise CanonicalDataError(f"Неизвестные колонки {unknown} в {source}; правила сохранения не определены")
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise CanonicalDataError(f"Отсутствуют обязательные колонки {missing}: {source}")

    symbols = frame["symbol"].astype("string")
    symbol_mismatch = symbols.ne(source.stem).fillna(True)
    if symbol_mismatch.any():
        examples = symbols.loc[symbol_mismatch].drop_duplicates().head(5).tolist()
        raise CanonicalDataError(
            f"Symbol не совпадает с именем файла {source.name}: "
            f"{int(symbol_mismatch.sum())} строк, значения {examples}"
        )

    canonical = pd.DataFrame(index=frame.index)
    canonical["timestamp"] = _timestamp_int64(frame["timestamp"], source)
    try:
        canonical["timestamp_utc"] = pd.to_datetime(
            canonical["timestamp"], unit="ms", utc=True, errors="raise"
        )
    except (OverflowError, TypeError, ValueError) as error:
        raise CanonicalDataError(f"Timestamp вне поддерживаемого диапазона UTC: {source}") from error
    canonical["symbol"] = symbols
    for column in NUMERIC_COLUMNS:
        canonical[column] = _numeric_float64(frame[column], column, source)
    for column in OPTIONAL_COLUMNS:
        if column in frame.columns:
            canonical[column] = frame[column].astype("string")
        else:
            canonical[column] = pd.Series(pd.NA, index=frame.index, dtype="string")

    canonical = canonical.loc[:, [column for column in CANONICAL_COLUMNS if column in canonical]]
    if len(canonical) != len(frame):
        raise CanonicalDataError(f"Изменилось число строк при преобразовании: {source}")

    source_record = {
        "path": source.relative_to(raw_dir).as_posix(),
        "row_count": int(len(frame)),
        "sha256": _sha256(source),
    }
    return canonical, source_record


def _validate_date_duplicates(frame: pd.DataFrame, date: str) -> None:
    duplicate_mask = frame.duplicated(["symbol", "timestamp"], keep=False)
    if not duplicate_mask.any():
        return
    examples = frame.loc[duplicate_mask, ["symbol", "timestamp"]].head(10).to_dict("records")
    raise CanonicalDataError(
        f"Обнаружены дубликаты symbol + timestamp за {date}: "
        f"{int(duplicate_mask.sum())} строк, примеры {examples}. Строки не удалены"
    )


def _merge_symbol_timestamps(
    source: Path,
    frame: pd.DataFrame,
    seen_timestamps: dict[str, np.ndarray],
) -> None:
    if frame.empty:
        return
    symbol = str(frame["symbol"].iloc[0])
    current = frame["timestamp"].to_numpy(dtype=np.int64)
    previous = seen_timestamps.get(symbol)
    if previous is not None and previous.size:
        positions = np.searchsorted(previous, current)
        in_bounds = positions < previous.size
        matches = np.zeros(len(current), dtype=bool)
        matches[in_bounds] = previous[positions[in_bounds]] == current[in_bounds]
        if matches.any():
            duplicates = np.unique(current[matches]).tolist()
            raise CanonicalDataError(
                f"Обнаружены дубликаты symbol + timestamp между датами для {symbol} "
                f"в {source}: {duplicates[:10]}. Строки не удалены"
            )
        current = np.concatenate((previous, current))
    seen_timestamps[symbol] = np.sort(current)


def _validate_parquet_schema(table: pa.Table) -> list[dict[str, str]]:
    schema = []
    for field in table.schema:
        expected = PARQUET_DTYPES[field.name]
        actual = str(field.type)
        if actual != expected:
            raise CanonicalDataError(
                f"Некорректный Parquet-тип {field.name}: ожидался {expected}, получен {actual}"
            )
        schema.append({"name": field.name, "pandas_dtype": PANDAS_DTYPES[field.name], "parquet_type": actual})
    return schema


def _publish(staged_targets: list[tuple[Path, Path]]) -> None:
    committed: list[Path] = []
    try:
        for staged, target in staged_targets:
            if target.exists():
                raise FileExistsError(f"Результат уже существует: {target}")
            staged.replace(target)
            committed.append(target)
    except BaseException:
        for target in reversed(committed):
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            else:
                target.unlink(missing_ok=True)
        raise


def _to_markdown(manifest: dict[str, Any]) -> str:
    time_range = manifest["time_range"]
    lines = [
        "# Canonical Data",
        "",
        f"- Статус: **{manifest['status']}**",
        f"- Исходных CSV: **{manifest['source_csv_count']}**",
        f"- Итоговых Parquet: **{manifest['output_parquet_count']}**",
        f"- Строк на входе: **{manifest['input_row_count']}**",
        f"- Строк на выходе: **{manifest['output_row_count']}**",
        f"- Уникальных инструментов: **{manifest['unique_symbols']}**",
        f"- Дат: **{manifest['date_count']}**",
        "",
        "## Временной диапазон",
        "",
        f"- Начало: `{time_range['start_timestamp_utc']}` ({time_range['start_timestamp']} ms)",
        f"- Конец: `{time_range['end_timestamp_utc']}` ({time_range['end_timestamp']} ms)",
        "",
        "## Схема",
        "",
        "| Колонка | Pandas | Parquet |",
        "|---|---|---|",
    ]
    for column in manifest["schema"]:
        lines.append(
            f"| {column['name']} | {column['pandas_dtype']} | {column['parquet_type']} |"
        )
    lines.extend(["", "## Правила канонизации", ""])
    lines.extend(f"- {rule}" for rule in manifest["canonicalization_rules"])
    lines.extend(["", "## Проблемы и предупреждения", ""])
    issues = manifest["issues"]
    warnings = manifest["warnings"]
    if not issues and not warnings:
        lines.append("Проблемы и предупреждения не обнаружены.")
    for issue in issues:
        lines.append(f"- Проблема: {issue}")
    for warning in warnings:
        lines.append(f"- Предупреждение: {warning}")
    lines.extend(
        [
            "",
            "## Итоговые файлы",
            "",
            "| Дата | Строк | Исходных CSV | SHA-256 |",
            "|---|---:|---:|---|",
        ]
    )
    for output in manifest["outputs"]:
        lines.append(
            f"| {output['date']} | {output['row_count']} | "
            f"{len(output['source_files'])} | {output['sha256']} |"
        )
    lines.extend(["", "## Происхождение данных", ""])
    for output in manifest["outputs"]:
        lines.extend(
            [
                f"### {output['date']}.parquet",
                "",
                f"- Путь: `{output['path']}`",
                f"- Строк: {output['row_count']}",
                f"- SHA-256: `{output['sha256']}`",
                "",
            ]
        )
        for source in output["source_files"]:
            lines.append(
                f"- `{source['path']}` — строк: {source['row_count']}, SHA-256: `{source['sha256']}`"
            )
        lines.append("")
    return "\n".join(lines)


def build_canonical_data(
    raw_dir: str | Path = "data/raw/marketscreener",
    output_dir: str | Path = "data/processed/canonical",
    manifest_path: str | Path = "data/manifests/canonical-data-manifest.json",
    report_path: str | Path = "data/reports/canonical-data-report.md",
) -> dict[str, Any]:
    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)
    manifest_path = Path(manifest_path)
    report_path = Path(report_path)
    final_targets = (output_dir, manifest_path, report_path)

    for target in final_targets:
        if target.exists():
            raise FileExistsError(f"Результат уже существует; перезапись запрещена: {target}")
        if target.resolve().is_relative_to(raw_dir.resolve()):
            raise CanonicalDataError(f"Нельзя записывать результаты в исходный каталог: {target}")

    source_files = discover_csv_files(raw_dir)
    files_by_date: dict[str, list[Path]] = defaultdict(list)
    for source in source_files:
        files_by_date[_source_date(source)].append(source)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=".canonical-build-", dir=output_dir.parent) as temporary_dir:
        staging = Path(temporary_dir)
        staged_output_dir = staging / "canonical"
        staged_output_dir.mkdir()
        staged_manifest = staging / "canonical-data-manifest.json"
        staged_report = staging / "canonical-data-report.md"

        input_row_count = 0
        output_row_count = 0
        minimum_timestamp: int | None = None
        maximum_timestamp: int | None = None
        present_columns: set[str] = set()
        seen_timestamps: dict[str, np.ndarray] = {}
        outputs = []

        for date in sorted(files_by_date):
            dated_frames: list[tuple[Path, pd.DataFrame]] = []
            source_records = []
            for source in files_by_date[date]:
                frame, source_record = _canonicalize_file(source, raw_dir)
                dated_frames.append((source, frame))
                source_records.append(source_record)
                input_row_count += len(frame)

            date_frame = pd.concat((frame for _, frame in dated_frames), ignore_index=True)
            _validate_date_duplicates(date_frame, date)
            for source, frame in dated_frames:
                _merge_symbol_timestamps(source, frame, seen_timestamps)

            date_frame = date_frame.sort_values(["symbol", "timestamp"], kind="mergesort")
            date_frame = date_frame.reset_index(drop=True)
            present_columns.update(date_frame.columns)
            if not date_frame.empty:
                date_minimum = int(date_frame["timestamp"].min())
                date_maximum = int(date_frame["timestamp"].max())
                minimum_timestamp = date_minimum if minimum_timestamp is None else min(minimum_timestamp, date_minimum)
                maximum_timestamp = date_maximum if maximum_timestamp is None else max(maximum_timestamp, date_maximum)

            arrow_schema = pa.schema(
                [pa.field(column, ARROW_TYPES[column]) for column in date_frame.columns]
            )
            table = pa.Table.from_pandas(date_frame, schema=arrow_schema, preserve_index=False)
            schema = _validate_parquet_schema(table)
            staged_file = staged_output_dir / f"{date}.parquet"
            pq.write_table(table, staged_file, compression="snappy")
            written_rows = pq.read_metadata(staged_file).num_rows
            if written_rows != len(date_frame):
                raise CanonicalDataError(
                    f"Потеря строк за {date}: до записи {len(date_frame)}, после записи {written_rows}"
                )
            output_row_count += written_rows
            outputs.append(
                {
                    "date": date,
                    "path": _display_path(output_dir / f"{date}.parquet"),
                    "row_count": int(written_rows),
                    "sha256": _sha256(staged_file),
                    "schema": schema,
                    "source_files": source_records,
                }
            )

        if input_row_count != output_row_count:
            raise CanonicalDataError(
                f"Общее число строк не совпадает: вход {input_row_count}, выход {output_row_count}"
            )

        manifest = {
            "status": "passed",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_directory": _display_path(raw_dir),
            "output_directory": _display_path(output_dir),
            "source_csv_count": len(source_files),
            "output_parquet_count": len(outputs),
            "input_row_count": int(input_row_count),
            "output_row_count": int(output_row_count),
            "row_count_matches": True,
            "unique_symbols": len(seen_timestamps),
            "date_count": len(files_by_date),
            "time_range": {
                "start_timestamp": minimum_timestamp,
                "end_timestamp": maximum_timestamp,
                "start_timestamp_utc": (
                    pd.Timestamp(minimum_timestamp, unit="ms", tz="UTC").isoformat()
                    if minimum_timestamp is not None
                    else None
                ),
                "end_timestamp_utc": (
                    pd.Timestamp(maximum_timestamp, unit="ms", tz="UTC").isoformat()
                    if maximum_timestamp is not None
                    else None
                ),
                "unit": "Unix milliseconds",
                "timezone": "UTC",
            },
            "schema": [
                {
                    "name": column,
                    "pandas_dtype": PANDAS_DTYPES[column],
                    "parquet_type": PARQUET_DTYPES[column],
                }
                for column in CANONICAL_COLUMNS
                if column in present_columns
            ],
            "outputs": outputs,
            "issues": [],
            "warnings": [],
            "canonicalization_rules": list(CANONICALIZATION_RULES),
            "dependencies": {
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "pyarrow": pa.__version__,
            },
        }
        staged_manifest.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        staged_report.write_text(_to_markdown(manifest), encoding="utf-8")
        _publish(
            [
                (staged_output_dir, output_dir),
                (staged_manifest, manifest_path),
                (staged_report, report_path),
            ]
        )

    return manifest
