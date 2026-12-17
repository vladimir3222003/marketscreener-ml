"""T-07. Только закрытые минутные бары. Время в Unix ms UTC."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

VERSION = "1.0.0"
INPUT = ["rd_value", "open", "high", "low", "close", "volume"]
KEY = ["symbol", "timestamp"]
LAGS = (1, 5, 10, 30, 63)
FEATURES = [f"ret_{k}" for k in LAGS] + [
    "body", "spread", "volatility_10", "volatility_30",
    "position_64", "log_volume", "volume_change_5",
]


def _calculate(bars):
    """Один инструмент в порядке времени. Разрывы маскируются в build_offline."""
    x = bars[INPUT].astype("float64")
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Non-finite input")
    _, o, h, low, c, v = (x[col] for col in INPUT)
    if ((low <= 0) | (low > o) | (low > c) | (h < o) | (h < c) | (v < 0)).any():
        raise ValueError("Invalid OHLCV")
    values = {f"ret_{k}": c / c.shift(k) - 1 for k in LAGS}
    values["body"] = c / o - 1
    values["spread"] = (h - low) / o
    for k in (10, 30):
        # Одинаковая редукция каждого окна даже после длинной истории.
        std = np.full(len(c), np.nan)
        if len(c) >= k:
            windows = np.lib.stride_tricks.sliding_window_view(values["ret_1"].to_numpy(), k)
            std[k-1:] = windows.std(axis=1)
        values[f"volatility_{k}"] = std
    floor = low.rolling(64).min()
    width = h.rolling(64).max() - floor
    values["position_64"] = (c - floor) / width.replace(0, np.nan)
    values["position_64"] = values["position_64"].mask(width == 0, 0.5)
    values["log_volume"] = np.log1p(v)
    values["volume_change_5"] = values["log_volume"].diff(5)
    return pd.DataFrame(values, index=bars.index)[FEATURES]


def build_offline(frame):
    """Возвращает только ключи и сырые признаки. Первые 63 строки сегмента — NaN."""
    data = frame[KEY + INPUT].sort_values(KEY).reset_index(drop=True)
    if data.empty or data[KEY].isna().any().any() or data.duplicated(KEY).any():
        raise ValueError("Missing or duplicate keys")
    if not pd.api.types.is_integer_dtype(data.timestamp) or (data.timestamp % 60000 != 0).any():
        raise ValueError("Expected integer minute timestamps in ms")
    def calculate_one(group):
        features = _calculate(group)
        ready = group.timestamp.diff().eq(60000).rolling(63).sum().eq(63)
        features.loc[~ready] = np.nan
        if not np.isfinite(features.loc[ready].to_numpy()).all():
            raise ValueError("Invalid derived features")
        return features
    blocks = [calculate_one(g) for _, g in data.groupby("symbol", sort=False, observed=True)]
    return pd.concat([data[KEY], pd.concat(blocks)], axis=1)


def fit_scaler(raw):
    """raw содержит split, присоединённый по KEY из T-05."""
    train = raw.loc[raw["split"].eq("train"), FEATURES].dropna()
    if train.empty:
        raise ValueError("No READY train rows")
    scaler = StandardScaler().fit(train)
    scaler.schema_version = VERSION
    return scaler


def transform(raw, scaler):
    if scaler.schema_version != VERSION or list(scaler.feature_names_in_) != FEATURES:
        raise ValueError("Incompatible scaler")
    result = raw.copy()
    result[FEATURES] = scaler.transform(raw[FEATURES])
    return result


def build_online(window, scaler, *, columns=INPUT):
    """Сервис передаёт features одного проверенного READY-окна. Выход (1, 12)."""
    matrix = np.asarray(window)
    if matrix.shape != (64, 6) or list(columns) != INPUT or matrix.dtype.kind not in "iuf":
        raise ValueError("Expected numeric [64][6] in contract order")
    last = _calculate(pd.DataFrame(matrix, columns=INPUT)).tail(1).reset_index(drop=True)
    if not np.isfinite(last.to_numpy()).all():
        raise ValueError("Invalid derived features")
    return transform(last, scaler)
