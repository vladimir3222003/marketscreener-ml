from pathlib import Path

import pandas as pd
import pytest

from src.data.splitting import create_temporal_split


def test_split_on_real_data():
    files = sorted(Path("data/processed/canonical").glob("*.parquet"))

    if not files:
        pytest.skip("Parquet-файлы не найдены")

    data = pd.concat([pd.read_parquet(file, columns=["symbol", "timestamp"]) for file in files],
        ignore_index=True)

    result = create_temporal_split(data)

    # Проверяем наличие всех 3 выборок
    assert {"train", "val", "test"}.issubset(set(result["split"]))

    # Проверяем, что временные метки не попадают в разные выборки
    assert result.groupby("timestamp")["split"].nunique().max() == 1

    # Проверяем хронологический порядок
    bounds = result.groupby("split")["timestamp"].agg(["min", "max"])

    train_max = int(bounds.loc["train", "max"])
    val_min = int(bounds.loc["val", "min"])
    val_max = int(bounds.loc["val", "max"])
    test_min = int(bounds.loc["test", "min"])

    assert train_max < val_min
    assert val_max < test_min

    print("\nРаспределение:")
    print(result["split"].value_counts())

    print("\nДоли в процентах:")
    print((result["split"].value_counts(normalize=True) * 100).round(2))
