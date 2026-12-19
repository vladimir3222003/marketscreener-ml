from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import load_yaml, validate_ml_columns

MINUTE_MS = 60_000
REQUIRED_1M_COLS = ["symbol", "timestamp", "rd_value", "open", "high", "low", "close", "volume"]


def aggregate_1m_to_tf(
    df_1m: pd.DataFrame,
    bar_duration_ms: int,
    min_completeness_ratio: float = 0.80,
) -> pd.DataFrame:
    """Каузально агрегирует 1m бары в старший таймфрейм по UTC-границам.

    Правила:
    - timestamp старшего бара = время открытия интервала (floor к bar_duration_ms UTC).
    - open = first, high = max, low = min, close = last, volume = sum, rd_value = last.
    - Пустые интервалы не заполняются искусственными свечами.
    - Бары с долей 1m-свечей ниже min_completeness_ratio исключаются (или помечаются).
    """
    if bar_duration_ms <= MINUTE_MS or bar_duration_ms % MINUTE_MS != 0:
        raise ValueError(f"bar_duration_ms должен быть кратен 60_000 и > 60_000, получено: {bar_duration_ms}")

    validate_ml_columns(df_1m.columns)
    missing = [c for c in REQUIRED_1M_COLS if c not in df_1m.columns]
    if missing:
        raise ValueError(f"Отсутствуют колонки для агрегации: {missing}")

    work = df_1m[REQUIRED_1M_COLS].copy()
    work["symbol"] = work["symbol"].astype(str)
    work["timestamp"] = pd.to_numeric(work["timestamp"], errors="raise").astype("int64")
    work = work.sort_values(["symbol", "timestamp"], kind="mergesort").reset_index(drop=True)

    if work.duplicated(["symbol", "timestamp"]).any():
        raise ValueError("Обнаружены дубликаты (symbol, timestamp) перед агрегацией")

    expected_bars = bar_duration_ms // MINUTE_MS
    min_bars_required = max(1, int(np.ceil(expected_bars * min_completeness_ratio)))

    work["bucket_ts"] = (work["timestamp"] // bar_duration_ms) * bar_duration_ms

    agg_df = (
        work.groupby(["symbol", "bucket_ts"], sort=True, as_index=False)
        .agg(
            rd_value=("rd_value", "last"),
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            source_bar_count=("timestamp", "count"),
        )
        .rename(columns={"bucket_ts": "timestamp"})
    )

    # Отсеиваем неполные старшие бары (например, обрезанные началом/концом файла или большим разрывом)
    complete_mask = agg_df["source_bar_count"] >= min_bars_required
    agg_df = agg_df.loc[complete_mask].reset_index(drop=True)
    agg_df["timestamp_utc"] = pd.to_datetime(agg_df["timestamp"], unit="ms", utc=True)

    return agg_df


def aggregate_from_config(df_1m: pd.DataFrame, timeframe: str, config_path: str = "configs/timeframes.yaml") -> pd.DataFrame:
    cfg = load_yaml(config_path)
    tfs = cfg.get("timeframes", {})
    if timeframe not in tfs:
        raise ValueError(f"Неизвестный таймфрейм {timeframe!r}. Доступны: {list(tfs.keys())}")
    tf_cfg = tfs[timeframe]
    return aggregate_1m_to_tf(
        df_1m=df_1m,
        bar_duration_ms=int(tf_cfg["bar_duration_ms"]),
        min_completeness_ratio=float(tf_cfg.get("min_completeness_ratio", 0.80)),
    )
