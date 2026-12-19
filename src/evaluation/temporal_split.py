from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import load_yaml

MINUTE_MS = 60_000


def assign_chronological_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    purge_bars: int = 11,
    embargo_bars: int = 5,
    bar_duration_ms: int = MINUTE_MS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Назначает глобальные хронологические сплиты train / purge / val / test без утечек."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Сумма train_ratio + val_ratio + test_ratio должна быть равна 1.0")
    if purge_bars < 1 or embargo_bars < 0:
        raise ValueError("purge_bars должен быть >= 1, embargo_bars >= 0")

    unique_ts = np.sort(df["timestamp"].unique())
    n_ts = len(unique_ts)
    if n_ts < 100:
        raise ValueError(f"Слишком мало уникальных временных меток для разбиения: {n_ts}")

    val_start_idx = int(n_ts * train_ratio)
    test_start_idx = int(n_ts * (train_ratio + val_ratio))

    val_start_ts = int(unique_ts[val_start_idx])
    test_start_ts = int(unique_ts[test_start_idx])

    purge_ms = purge_bars * bar_duration_ms
    embargo_ms = embargo_bars * bar_duration_ms

    train_end_ts = val_start_ts - purge_ms
    val_effective_start_ts = val_start_ts + embargo_ms
    val_end_ts = test_start_ts - purge_ms
    test_effective_start_ts = test_start_ts + embargo_ms

    ts = df["timestamp"].to_numpy(dtype=np.int64)
    split = np.full(len(df), "purge", dtype=object)

    train_mask = ts < train_end_ts
    val_mask = (ts >= val_effective_start_ts) & (ts < val_end_ts)
    test_mask = ts >= test_effective_start_ts

    # Дополнительная страховка: если в таблице есть label_available_timestamp,
    # любая строка, чья метка станет известна после начала следующего сплита, уходит в purge.
    if "label_available_timestamp" in df.columns:
        avail = pd.to_numeric(df["label_available_timestamp"], errors="coerce").to_numpy()
        has_avail = np.isfinite(avail)
        train_mask &= ~(has_avail & (avail > val_effective_start_ts))
        val_mask &= ~(has_avail & (avail > test_effective_start_ts))

    split[train_mask] = "train"
    split[val_mask] = "val"
    split[test_mask] = "test"

    result = df.copy()
    result["split"] = pd.Series(split, index=df.index, dtype="string")

    summary = {
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "purge_bars": purge_bars,
        "embargo_bars": embargo_bars,
        "boundaries_utc": {
            "train_end": pd.Timestamp(train_end_ts, unit="ms", tz="UTC").isoformat(),
            "val_start": pd.Timestamp(val_effective_start_ts, unit="ms", tz="UTC").isoformat(),
            "val_end": pd.Timestamp(val_end_ts, unit="ms", tz="UTC").isoformat(),
            "test_start": pd.Timestamp(test_effective_start_ts, unit="ms", tz="UTC").isoformat(),
        },
        "counts": result["split"].value_counts().to_dict(),
    }
    return result, summary


def split_from_config(
    df: pd.DataFrame,
    config_path: str = "configs/validation.yaml",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    cfg = load_yaml(config_path)
    splits = cfg["splits"]
    return assign_chronological_splits(
        df=df,
        train_ratio=float(splits["train_ratio"]),
        val_ratio=float(splits["val_ratio"]),
        test_ratio=float(splits["test_ratio"]),
        purge_bars=int(cfg["purge_bars"]),
        embargo_bars=int(cfg["embargo_bars"]),
    )
