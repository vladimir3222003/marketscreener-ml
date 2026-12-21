"""Контракт обучающего датасета для src/models (T-08 / T-09).

Модуль моделей не строит метки, признаки и сплиты сам: он получает
готовую таблицу от src/labels (T-06), src/features (T-07) и сплиттера (T-05).

Обязательные колонки:
    timestamp  int64, Unix ms UTC, время минутного бара (как в canonical parquet)
    symbol     str
    close      float, нужна только rule-based бейзлайну
    label      -1 / 0 / 1 или NA (NA = метка не определена, строка не оценивается)
    split      "train" / "val" / "test"; любое другое значение (например "purge")
               исключается из обучения и оценки
    <features> числовые колонки из feature-schema.json (NaN допустим в warmup)

Запрещено: signal_barrier в любом виде (feature, target, weight, фильтр).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

CLASSES: tuple[int, int, int] = (-1, 0, 1)
CLASS_NAMES: dict[int, str] = {-1: "SELL_HOLD", 0: "NEUTRAL", 1: "BUY_HOLD"}
SPLITS: tuple[str, str, str] = ("train", "val", "test")
REQUIRED_COLUMNS: tuple[str, ...] = ("timestamp", "symbol", "close", "label", "split")
FORBIDDEN_SUBSTRINGS: tuple[str, ...] = ("signal_barrier", "custom_label", "diag_")
# Выходные колонки генератора меток (src/labels, T-06): содержат будущее или
# производны от метки, поэтому никогда не используются как признаки.
LABEL_OUTPUT_COLUMNS: frozenset[str] = frozenset({
    "label_name", "label_available_timestamp", "is_valid_label", "exclude_reason",
    "state_reason", "deadband_used", "diag_forward_return",
})
SERVICE_COLUMNS: frozenset[str] = frozenset(REQUIRED_COLUMNS) | LABEL_OUTPUT_COLUMNS
MINUTE_MS = 60_000


class DatasetContractError(ValueError):
    """Датасет не соответствует контракту src/models."""


def assert_no_forbidden(feature_names: Sequence[str]) -> None:
    bad = [
        name for name in feature_names
        if any(token in name.lower() for token in FORBIDDEN_SUBSTRINGS)
    ]
    if bad:
        raise DatasetContractError(f"Forbidden columns used as features: {bad}")


def infer_feature_names(data: pd.DataFrame) -> list[str]:
    """Все числовые колонки, кроме служебных и запрещённых."""
    names = [
        column for column in data.columns
        if column not in SERVICE_COLUMNS
        and pd.api.types.is_numeric_dtype(data[column])
        and not any(token in column.lower() for token in FORBIDDEN_SUBSTRINGS)
    ]
    if not names:
        raise DatasetContractError("No feature columns found")
    return names


def feature_ready_mask(data: pd.DataFrame, feature_names: Sequence[str]) -> np.ndarray:
    """Возвращает READY по конечности фактического feature vector модели."""
    matrix = data.loc[:, list(feature_names)].to_numpy(dtype="float64", na_value=np.nan)
    return np.isfinite(matrix).all(axis=1)


def validate_dataset(data: pd.DataFrame, feature_names: Sequence[str]) -> pd.DataFrame:
    """Проверяет контракт и возвращает копию, отсортированную по symbol, timestamp."""
    missing = [c for c in (*REQUIRED_COLUMNS, *feature_names) if c not in data.columns]
    if missing:
        raise DatasetContractError(f"Missing columns: {missing}")

    assert_no_forbidden(feature_names)
    overlap = set(feature_names) & SERVICE_COLUMNS
    if overlap:
        raise DatasetContractError(f"Service columns used as features: {sorted(overlap)}")

    result = data.copy()
    result["timestamp"] = pd.to_numeric(result["timestamp"], errors="raise").astype("int64")
    result["symbol"] = result["symbol"].astype(str)

    labels = pd.to_numeric(result["label"], errors="coerce")
    present = labels.dropna()
    if not present.isin(CLASSES).all():
        raise DatasetContractError(f"Labels outside {CLASSES}: {sorted(present.unique())[:10]}")
    result["label"] = labels.astype("Int8")

    for name in feature_names:
        if not pd.api.types.is_numeric_dtype(result[name]):
            raise DatasetContractError(f"Feature {name!r} is not numeric")
        if np.isinf(result[name].to_numpy(dtype="float64", na_value=np.nan)).any():
            raise DatasetContractError(f"Feature {name!r} contains inf")

    result = result.sort_values(["symbol", "timestamp"], kind="stable").reset_index(drop=True)
    if result.duplicated(["symbol", "timestamp"]).any():
        raise DatasetContractError("Duplicate (symbol, timestamp) rows")

    result["split"] = result["split"].astype(str)
    used = result.loc[result["split"].isin(SPLITS)]
    for split in ("train", "val"):
        if used.loc[used["split"] == split, "label"].notna().sum() == 0:
            raise DatasetContractError(f"Split {split!r} has no labelled rows")

    _assert_time_ordered_splits(used)
    return result


def _assert_time_ordered_splits(data: pd.DataFrame) -> None:
    """train < val < test по времени (глобально, а не внутри инструмента)."""
    bounds = data.groupby("split")["timestamp"].agg(["min", "max"])
    order = [s for s in SPLITS if s in bounds.index]
    for left, right in zip(order, order[1:]):
        if bounds.loc[left, "max"] >= bounds.loc[right, "min"]:
            raise DatasetContractError(
                f"Splits overlap in time: {left}.max >= {right}.min"
            )
        # Метка строки из left не должна быть известна позже начала right
        # (иначе purge/embargo меньше горизонта разметки).
        if "label_available_timestamp" in data.columns:
            left_rows = data.loc[(data["split"] == left) & data["label"].notna()]
            available = pd.to_numeric(left_rows["label_available_timestamp"], errors="coerce").max()
            if pd.notna(available) and available > bounds.loc[right, "min"]:
                raise DatasetContractError(
                    f"Purge too short: labels of {left} become available after {right} starts"
                )

def segment_ids(symbols: np.ndarray, timestamps: np.ndarray, step_ms: int = MINUTE_MS) -> np.ndarray:
    """Номер непрерывного отрезка: новый отрезок при смене symbol или gap != step_ms."""
    new = np.ones(len(timestamps), dtype=bool)
    if len(timestamps) > 1:
        same_symbol = symbols[1:] == symbols[:-1]
        consecutive = np.diff(timestamps) == step_ms
        new[1:] = ~(same_symbol & consecutive)
    return np.cumsum(new)
