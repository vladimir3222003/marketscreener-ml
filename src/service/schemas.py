from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

INPUT_COLUMNS = ("rd_value", "open", "high", "low", "close", "volume")
MINUTE_MS = 60_000
MAX_STALENESS_MS = 900_000  # 15 минут в v1 API

class ValidationRejectError(ValueError):
    """Диагностический отказ при невалидном, неполном, незакрытом или устаревшем окне."""

    def __init__(self, code: str, message: str, http_status: int = 422):
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status

@dataclass(frozen=True)
class PredictRequest:
    symbol: str
    tf: str
    window: np.ndarray  # shape (lookback_steps, 6), float64
    window_end_timestamp: int | None
    received_at_ms: int
    schema_version: str | None

def _parse_timestamp_ms(raw_ts: Any) -> int | None:
    if raw_ts is None:
        return None
    if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool):
        val = int(raw_ts)
        if val <= 0:
            raise ValidationRejectError("INVALID_TIMESTAMP", "windowEndTimestamp должен быть > 0")
        return val
    if isinstance(raw_ts, str):
        text = raw_ts.strip()
        if text.isdigit():
            return int(text)
        parsed = pd.to_datetime(text, utc=True, errors="coerce")
        if pd.isna(parsed):
            raise ValidationRejectError("INVALID_TIMESTAMP", f"Некорректный формат времени: {raw_ts!r}")
        return int(parsed.value // 1_000_000)
    raise ValidationRejectError("INVALID_TIMESTAMP", f"Неподдерживаемый тип времени: {type(raw_ts).__name__}")

def parse_predict_request(
    payload: dict[str, Any],
    received_at_ms: int,
    expected_lookback: int = 64,
    expected_bar_ms: int = MINUTE_MS,
) -> PredictRequest:
    if not isinstance(payload, dict):
        raise ValidationRejectError("INVALID_PAYLOAD", "Ожидался JSON-объект")

    symbol = payload.get("symbol")
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValidationRejectError("MISSING_SYMBOL", "Поле 'symbol' обязательно и не должно быть пустым")
    symbol = symbol.strip()

    tf = str(payload.get("tf") or payload.get("timeframe") or "1m").strip()

    raw_ts = payload.get("windowEndTimestamp")
    if raw_ts is None:
        raw_ts = payload.get("window_close_time")
    window_end_ts = _parse_timestamp_ms(raw_ts)

    if window_end_ts is not None:
        age_from_open_ms = received_at_ms - window_end_ts
        age_from_close_ms = age_from_open_ms - expected_bar_ms
        if age_from_close_ms < 0:
            raise ValidationRejectError(
                "UNCLOSED_CANDLE",
                f"Последний бар (open={window_end_ts}) ещё не закрылся (age_from_close={age_from_close_ms} ms)",
            )
        # Для 1m действует строгий допуск 15 минут; для старших ТФ допускается age_from_close <= MAX_STALENESS_MS
        staleness_limit = MAX_STALENESS_MS if expected_bar_ms == MINUTE_MS else (expected_bar_ms + MAX_STALENESS_MS)
        if age_from_open_ms > staleness_limit:
            raise ValidationRejectError(
                "STALE_WINDOW",
                f"Окно устарело: прошло {age_from_open_ms} ms > {staleness_limit} ms",
            )

    raw_window = payload.get("window")
    if not isinstance(raw_window, list) or len(raw_window) != expected_lookback:
        actual = len(raw_window) if isinstance(raw_window, list) else 0
        raise ValidationRejectError(
            "WARMUP_OR_INCOMPLETE_WINDOW",
            f"Для {tf} требуется ровно {expected_lookback} закрытых баров, получено: {actual}",
        )

    for idx, row in enumerate(raw_window):
        if not isinstance(row, (list, tuple)) or len(row) != len(INPUT_COLUMNS):
            raise ValidationRejectError(
                "INVALID_WINDOW_ROW",
                f"Строка {idx} должна содержать {len(INPUT_COLUMNS)} значений {list(INPUT_COLUMNS)}",
            )
        if any(v is None or isinstance(v, bool) for v in row):
            raise ValidationRejectError("NON_FINITE_VALUE", f"Строка {idx} содержит null/bool")

    try:
        matrix = np.asarray(raw_window, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationRejectError("NON_NUMERIC_WINDOW", f"Нечисловые значения в окне: {exc}") from exc

    if matrix.shape != (expected_lookback, len(INPUT_COLUMNS)) or not np.isfinite(matrix).all():
        raise ValidationRejectError("NON_FINITE_VALUE", "Окно содержит NaN или Inf")

    o, h, low, c, v = matrix[:, 1], matrix[:, 2], matrix[:, 3], matrix[:, 4], matrix[:, 5]
    if (low <= 0).any() or (o <= 0).any() or (h <= 0).any() or (c <= 0).any():
        raise ValidationRejectError("INVALID_OHLCV", "Цены OHLC должны быть строго положительными")
    if (h < np.maximum(o, c)).any() or (low > np.minimum(o, c)).any() or (h < low).any():
        raise ValidationRejectError("INVALID_OHLCV", "Нарушена логика свечи: high >= max(open, close) >= min(open, close) >= low")
    if (v < 0).any():
        raise ValidationRejectError("INVALID_OHLCV", "Объём (volume) не может быть отрицательным")

    schema_ver = payload.get("schema_version") or payload.get("feature_schema_version")
    if schema_ver is not None:
        schema_ver = str(schema_ver)

    return PredictRequest(
        symbol=symbol,
        tf=tf,
        window=matrix,
        window_end_timestamp=window_end_ts,
        received_at_ms=received_at_ms,
        schema_version=schema_ver,
    )

def parse_batch_payload(
    payload: dict[str, Any],
    received_at_ms: int,
) -> tuple[str, str | None, int | None, list[dict[str, Any]]]:
    """Валидирует конверт батча и возвращает (timeframe, generatedAt, lookbackSteps, items)."""
    if not isinstance(payload, dict):
        raise ValidationRejectError("INVALID_PAYLOAD", "Ожидался JSON-объект")

    tf = str(payload.get("timeframe") or payload.get("tf") or "1m").strip()

    contract_ver = payload.get("contractVersion")
    if contract_ver is not None and not str(contract_ver).startswith("model-window-"):
        raise ValidationRejectError(
            "CONTRACT_VERSION_MISMATCH",
            f"Неподдерживаемый contractVersion: {contract_ver!r}",
        )

    lookback = int(payload["lookbackSteps"]) if payload.get("lookbackSteps") is not None else None

    cols = payload.get("featureColumns")
    if cols is not None and list(cols) != list(INPUT_COLUMNS):
        raise ValidationRejectError(
            "FEATURE_COLUMNS_MISMATCH",
            f"Ожидался порядок колонок {list(INPUT_COLUMNS)}, получено: {cols}",
        )

    items = payload.get("items")
    if not isinstance(items, list):
        raise ValidationRejectError("INVALID_ITEMS", "Поле 'items' должно быть списком")

    return tf, payload.get("generatedAt"), lookback, items


def normalize_batch_item(item: Any, timeframe: str) -> dict[str, Any]:
    return {
        "symbol": item.get("symbol") if isinstance(item, dict) else None,
        "tf": timeframe,
        "windowEndTimestamp": item.get("windowEndTimestamp") if isinstance(item, dict) else None,
        "schema_version": item.get("schema_version") if isinstance(item, dict) else None,
        "window": (item.get("features") if item.get("features") is not None else item.get("window"))
        if isinstance(item, dict)
        else None,
    }
