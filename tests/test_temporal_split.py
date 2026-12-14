import pandas as pd
import pytest

from src.data.splitting import create_temporal_split


MINUTE_MS = 60_000


def create_test_data():
    "Тут создаём небольшой искусственный датасет для проверки"

    rows = []

    for symbol in ["BTC", "ETH", "SOL"]:
        for minute in range(1000):
            rows.append({
                "symbol": symbol,
                "timestamp": minute * MINUTE_MS,
                "close": 100.0 + minute,
                "signal_barrier": 1
            })

    return pd.DataFrame(rows)


def test_split_contains_all_groups():
    "Проверяем, что создаются все три выборки"

    data = create_test_data()
    result = create_temporal_split(data)

    assert {"train", "val", "test"}.issubset(set(result["split"]))


def test_split_respects_temporal_boundaries():
    "Проверяем хронологию и защитные интервалы"

    data = create_test_data()

    result = create_temporal_split(
        data,
        train_ratio=0.6,
        val_ratio=0.2,
        purge_minutes=10,
        embargo_minutes=10
    )

    val_start = 600 * MINUTE_MS
    test_start = 800 * MINUTE_MS

    train = result[result["split"] == "train"]
    val = result[result["split"] == "val"]
    test = result[result["split"] == "test"]

    # Train заканчивается до защитного интервала
    assert train["timestamp"].max() < val_start - 10 * MINUTE_MS

    # Validation начинается после защитного интервала
    assert val["timestamp"].min() >= val_start + 10 * MINUTE_MS

    # Validation заканчивается до следующей границы
    assert val["timestamp"].max() < test_start - 10 * MINUTE_MS

    # Test начинается после защитного интервала
    assert test["timestamp"].min() >= test_start + 10 * MINUTE_MS


def test_all_symbols_use_same_split():
    "Проверяем единые временные границы для инструментов"

    data = create_test_data()
    result = create_temporal_split(data)

    splits_per_timestamp = result.groupby("timestamp")["split"].nunique()

    assert splits_per_timestamp.max() == 1


def test_signal_barrier_is_not_in_result():
    "Проверяем, что signal_barrier не попадает в результат"

    data = create_test_data()
    result = create_temporal_split(data)

    assert "signal_barrier" not in result.columns


def test_duplicate_rows_raise_error():
    "Проверяем обработку дубликатов"

    data = create_test_data()

    data = pd.concat([data, data.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="дубликаты"):
        create_temporal_split(data)


def test_missing_columns_raise_error():
    "Проверяем обработку отсутствующих колонок"

    data = create_test_data()
    data = data.drop(columns=["timestamp"])

    with pytest.raises(ValueError):
        create_temporal_split(data)