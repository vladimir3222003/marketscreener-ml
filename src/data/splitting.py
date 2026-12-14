
import numpy as np
import pandas as pd


MINUTE_MS = 60_000


def create_temporal_split(
    data: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    purge_minutes: int = 10,
    embargo_minutes: int = 10
) -> pd.DataFrame:
    # Проверяем входные данные
    required_columns = {"timestamp", "symbol"}

    if not required_columns.issubset(data.columns):
        raise ValueError("В данных отсутствуют timestamp или symbol")

    if data.empty:
        raise ValueError("Датасет пуст")

    if data[["timestamp", "symbol"]].isna().any().any():
        raise ValueError("В timestamp или symbol есть пропуски")

    if data.duplicated(["symbol", "timestamp"]).any():
        raise ValueError("Обнаружены дубликаты symbol + timestamp")

    if not pd.api.types.is_integer_dtype(data["timestamp"]):
        raise ValueError("Timestamp должен иметь целочисленный тип")

    if not (0 < train_ratio < 1 and 0 < val_ratio < 1 and train_ratio + val_ratio < 1):
        raise ValueError("Некорректные пропорции выборок")

    if purge_minutes < 10 or embargo_minutes < 10:
        raise ValueError("Purge и embargo должны быть не меньше 10 минут")

    # Определяем общие временные границы
    timestamps = data["timestamp"].to_numpy()
    unique_timestamps = np.sort(np.unique(timestamps))

    train_idx = int(len(unique_timestamps) * train_ratio)
    val_idx = int(len(unique_timestamps) * (train_ratio + val_ratio))

    if train_idx == 0 or val_idx <= train_idx or val_idx >= len(unique_timestamps):
        raise ValueError("Недостаточно временных меток для разделения")

    val_start = unique_timestamps[train_idx]
    test_start = unique_timestamps[val_idx]

    # Переводим защитные интервалы в миллисекунды
    purge = purge_minutes * MINUTE_MS
    embargo = embargo_minutes * MINUTE_MS

    # Распределяем наблюдения по выборкам
    train_mask = timestamps < val_start - purge

    val_mask = ((timestamps >= val_start + embargo) & (timestamps < test_start - purge))

    test_mask = timestamps >= test_start + embargo

    # Формируем результат, исключённые строки помечаем как purged
    split = np.full(len(data), "purged", dtype=object)
    split[train_mask] = "train"
    split[val_mask] = "val"
    split[test_mask] = "test"

    result = data[["symbol", "timestamp"]].copy()
    result["split"] = split

    return result.sort_values(["symbol", "timestamp"]).reset_index(drop=True)
