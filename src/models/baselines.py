import numpy as np
import pandas as pd


MINUTE_MS = 60_000


def predict_direction_baseline(
    data: pd.DataFrame,
    horizon: int = 10,
    volatility_window: int = 30,
    threshold: float = 1.0,
) -> pd.DataFrame:
    """
    Бейзлайн для прогнозирования направления движения на минутном таймфрейме

    Предсказания:
    -1: SELL_HOLD
     0: NEUTRAL
     1: BUY_HOLD

    Использует только исторические цены закрытия.
    """

    required = {"timestamp", "symbol", "close"}
    missing = required - set(data.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if horizon < 1 or volatility_window < 2 or threshold <= 0:
        raise ValueError("Invalid baseline parameters")

    result = data.copy()

    timestamps = pd.to_numeric(result["timestamp"], errors="coerce")
    close = pd.to_numeric(result["close"], errors="coerce")

    if timestamps.isna().any() or (timestamps % 1 != 0).any():
        raise ValueError("Invalid timestamps")

    if result["symbol"].isna().any():
        raise ValueError("Missing symbol values")

    if (
        close.isna().any()
        or not np.isfinite(close.to_numpy()).all()
        or (close <= 0).any()
    ):
        raise ValueError("Close prices must be finite and positive")

    result["timestamp"] = timestamps.astype("int64")
    result["close"] = close

    result = (result.sort_values(["symbol", "timestamp"]).reset_index(drop=True))

    if result.duplicated(["symbol", "timestamp"]).any():
        raise ValueError("Duplicate timestamps found")

    scores = np.full(len(result), np.nan)
    predictions = np.full(len(result), np.nan)

    for _, group in result.groupby("symbol", sort=False):

        positions = group.index.to_numpy()
        timestamps = group["timestamp"].to_numpy()
        prices = group["close"].to_numpy()

        # Разбиваем историю на непрерывные минутные отрезки
        breaks = np.flatnonzero(np.diff(timestamps) != MINUTE_MS) + 1

        boundaries = np.r_[0, breaks, len(group)]

        for start, stop in zip(boundaries[:-1], boundaries[1:]):

            segment_positions = positions[start:stop]
            close_series = pd.Series(prices[start:stop])

            # Доходности за одну минуту
            returns = np.log(close_series).diff()

            # Историческая волатильность
            volatility = returns.rolling(
                window=volatility_window,
                min_periods=volatility_window
            ).std()

            # Движение цены за последние horizon минут
            momentum = np.log(close_series / close_series.shift(horizon))

            # Нормализация движения на волатильность
            scale = volatility * np.sqrt(horizon)
            score = momentum / scale.where(scale > 0)

            # Если цена не двигалась, считаем состояние нейтральным
            score.loc[(scale == 0) & (momentum == 0)] = 0.0

            segment_scores = score.to_numpy()
            valid = np.isfinite(segment_scores)

            scores[segment_positions[valid]] = segment_scores[valid]

            predictions[segment_positions[valid]] = np.select(
                [segment_scores[valid] >= threshold, segment_scores[valid] <= -threshold],
                [1, -1],
                default=0
            )

    result["momentum_score"] = scores
    result["baseline_prediction"] = pd.array(
        predictions,
        dtype="Int8"
    )

    return result