"""T-07. Только закрытые минутные бары. Время в Unix ms UTC."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import validate_ml_columns

VERSION = "1.0.0"
VERSION_WITH_RD = "1.1.0"
INPUT = ["rd_value", "open", "high", "low", "close", "volume"]
KEY = ["symbol", "timestamp"]
LAGS = (1, 5, 10, 30, 63)

# Признаки по rd_value включаются в FEATURES только если include_rd = True
BASE_FEATURES = [f"ret_{k}" for k in LAGS] + [
    "body", "spread", "volatility_10", "volatility_30",
    "position_64", "log_volume", "volume_change_5",
]
RD_FEATURES = ["rd_value", "rd_diff_1", "rd_diff_5", "rd_mean_10"]
FEATURES = BASE_FEATURES

def get_feature_names(include_rd: bool = False) -> list[str]:
    names = BASE_FEATURES + RD_FEATURES if include_rd else list(BASE_FEATURES)
    validate_ml_columns(names)
    return names

def get_schema_version(include_rd: bool = False) -> str:
    return VERSION_WITH_RD if include_rd else VERSION

def _calculate(bars, *, include_rd: bool = False, lookback_steps: int = 64):
    """Один инструмент в порядке времени. Разрывы маскируются в build_offline."""
    x = bars[INPUT].astype("float64")
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Non-finite input")
    rd, o, h, low, c, v = (x[col] for col in INPUT)
    if ((low <= 0) | (low > o) | (low > c) | (h < o) | (h < c) | (v < 0)).any():
        raise ValueError("Invalid OHLCV")

    lags, (vol_short, vol_long), range_win = _resolve_lags_and_windows(lookback_steps)
    # Имена признаков фиксированы (ret_lag0..ret_lag4, volatility_short, volatility_long, position_range),
    # но для lookback_steps == 64 сохраняем точные исторические имена 1m для обратной совместимости:
    if lookback_steps >= 64:
        lag_names = [f"ret_{k}" for k in lags]
        vol_names = ("volatility_10", "volatility_30")
        pos_name = "position_64"
    else:
        lag_names = [f"ret_l{idx}" for idx in range(len(lags))]
        vol_names = ("volatility_short", "volatility_long")
        pos_name = "position_range"

    values = {name: c / c.shift(k) - 1 for name, k in zip(lag_names, lags)}
    values["body"] = c / o - 1
    values["spread"] = (h - low) / o

    ret_1 = c / c.shift(1) - 1
    for name, k in zip(vol_names, (vol_short, vol_long)):
        std = np.full(len(c), np.nan)
        if len(c) >= k:
            windows = np.lib.stride_tricks.sliding_window_view(ret_1.to_numpy(), k)
            std[k - 1:] = windows.std(axis=1)
        values[name] = std

    floor = low.rolling(range_win).min()
    width = h.rolling(range_win).max() - floor
    values[pos_name] = (c - floor) / width.replace(0, np.nan)
    values[pos_name] = values[pos_name].mask(width == 0, 0.5)
    values["log_volume"] = np.log1p(v)
    vol_chg_lag = 5 if lookback_steps >= 16 else 2
    values["volume_change_5"] = values["log_volume"].diff(vol_chg_lag)

    if include_rd:
        rd_win = 10 if lookback_steps >= 16 else max(3, lookback_steps - 1)
        rd_diff_lag = 5 if lookback_steps >= 16 else 2
        values["rd_value"] = rd
        values["rd_diff_1"] = rd.diff(1)
        values["rd_diff_5"] = rd.diff(rd_diff_lag)
        values["rd_mean_10"] = rd.rolling(rd_win).mean()

    ordered_cols = lag_names + ["body", "spread", *vol_names, pos_name, "log_volume", "volume_change_5"]
    if include_rd:
        ordered_cols += RD_FEATURES
    validate_ml_columns(ordered_cols)
    return pd.DataFrame(values, index=bars.index)[ordered_cols]

def build_offline(
    frame,
    *,
    include_rd: bool = False,
    bar_duration_ms: int = 60_000,
    lookback_steps: int = 64,
):
    """Возвращает только ключи и сырые признаки. Первые (lookback_steps - 1) строк сегмента — NaN."""
    validate_ml_columns(frame.columns)
    data = frame[KEY + INPUT].sort_values(KEY).reset_index(drop=True)
    if data.empty or data[KEY].isna().any().any() or data.duplicated(KEY).any():
        raise ValueError("Missing or duplicate keys")
    if not pd.api.types.is_integer_dtype(data.timestamp) or (data.timestamp % bar_duration_ms != 0).any():
        raise ValueError(f"Expected integer timestamps aligned to {bar_duration_ms} ms")

    warmup = lookback_steps - 1

    def calculate_one(group):
        features = _calculate(group, include_rd=include_rd, lookback_steps=lookback_steps)
        ready = group.timestamp.diff().eq(bar_duration_ms).rolling(warmup).sum().eq(warmup)
        features.loc[~ready] = np.nan
        if not np.isfinite(features.loc[ready].to_numpy()).all():
            raise ValueError("Invalid derived features")
        return features

    blocks = [calculate_one(g) for _, g in data.groupby("symbol", sort=False, observed=True)]
    return pd.concat([data[KEY], pd.concat(blocks)], axis=1)


def fit_scaler(raw, *, include_rd: bool = False):
    """raw содержит split, присоединённый по KEY из T-05."""
    feature_names = get_feature_names(include_rd=include_rd)
    train = raw.loc[raw["split"].eq("train"), feature_names].dropna()
    if train.empty:
        raise ValueError("No READY train rows")
    scaler = StandardScaler().fit(train)
    scaler.schema_version = get_schema_version(include_rd=include_rd)
    scaler.include_rd = include_rd
    return scaler


def transform(raw, scaler, *, include_rd: bool | None = None):
    use_rd = getattr(scaler, "include_rd", False) if include_rd is None else include_rd
    expected_version = get_schema_version(include_rd=use_rd)
    feature_names = get_feature_names(include_rd=use_rd)
    if scaler.schema_version != expected_version or list(scaler.feature_names_in_) != feature_names:
        raise ValueError("Incompatible scaler")
    result = raw.copy()
    result[feature_names] = scaler.transform(raw[feature_names])
    return result


def build_online(
    window,
    scaler=None,
    *,
    columns=INPUT,
    include_rd: bool | None = None,
    lookback_steps: int = 64,
):
    """Сервис передаёт features одного проверенного READY-окна [lookback_steps][6]."""
    use_rd = getattr(scaler, "include_rd", False) if (scaler is not None and include_rd is None) else bool(include_rd)
    matrix = np.asarray(window)
    if matrix.shape != (lookback_steps, 6) or list(columns) != INPUT or matrix.dtype.kind not in "iuf":
        raise ValueError(f"Expected numeric [{lookback_steps}][6] in contract order")
    last = _calculate(
        pd.DataFrame(matrix, columns=INPUT),
        include_rd=use_rd,
        lookback_steps=lookback_steps,
    ).tail(1).reset_index(drop=True)
    if not np.isfinite(last.to_numpy()).all():
        raise ValueError("Invalid derived features")
    if scaler is None:
        return last
    return transform(last, scaler, include_rd=use_rd)


def _resolve_lags_and_windows(lookback_steps: int) -> tuple[tuple[int, ...], tuple[int, int], int]:
    """Возвращает (lags, (vol_short, vol_long), range_window) для заданного lookback_steps."""
    if lookback_steps >= 64:
        return (1, 5, 10, 30, 63), (10, 30), 64
    if lookback_steps >= 32:
        return (1, 3, 6, 15, 31), (6, 16), 32
    if lookback_steps >= 16:
        return (1, 2, 4, 8, 15), (4, 10), 16
    if lookback_steps >= 5:
        return (1, 2, 3, 4), (3, 4), 5
    raise ValueError(f"lookback_steps должен быть >= 5, получено: {lookback_steps}")


