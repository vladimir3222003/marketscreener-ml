"""Каузальная постобработка против частых переключений (chattering).

Один и тот же шаг `step()` используется offline (по всей истории) и online
(сервис хранит SmootherState между вызовами), поэтому поведение идентично.

Правила для бара t (используется только proba[t] и состояние после t-1):
1. Низкая уверенность: max(proba) < min_confidence  -> цель NEUTRAL.
2. Гистерезис: войти в BUY/SELL можно при p >= enter_threshold,
   удерживать состояние, пока p >= exit_threshold (exit <= enter).
3. Подтверждение: новое состояние принимается, только если цель держится
   confirm_bars баров подряд. Это добавляет задержку не больше
   confirm_bars - 1 баров, она измеряется в метриках lag.
4. Разрыв (gap) или смена инструмента: состояние сбрасывается в NEUTRAL,
   история через пропуск не переносится.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from src.models.contract import MINUTE_MS, segment_ids

SELL, NEUTRAL, BUY = -1, 0, 1


@dataclass(frozen=True)
class SmoothingParams:
    enter_threshold: float = 0.5
    exit_threshold: float = 0.4
    confirm_bars: int = 1
    min_confidence: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.exit_threshold <= self.enter_threshold <= 1.0:
            raise ValueError("Need 0 <= exit_threshold <= enter_threshold <= 1")
        if self.confirm_bars < 1:
            raise ValueError("confirm_bars must be >= 1")
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0, 1]")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def identity(cls) -> "SmoothingParams":
        """Без сглаживания: для one-hot входа выход равен входу."""
        return cls(enter_threshold=0.5, exit_threshold=0.5, confirm_bars=1, min_confidence=0.0)


@dataclass
class SmootherState:
    state: int = NEUTRAL
    candidate: int = NEUTRAL
    count: int = 0
    last_timestamp: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "SmootherState":
        return cls(**payload)


def _target(p_sell: float, p_neutral: float, p_buy: float, current: int,
            params: SmoothingParams) -> int:
    if max(p_sell, p_neutral, p_buy) < params.min_confidence:
        return NEUTRAL
    # Удержание текущего направления (гистерезис)
    if current == BUY and p_buy >= params.exit_threshold and p_buy >= p_sell:
        return BUY
    if current == SELL and p_sell >= params.exit_threshold and p_sell >= p_buy:
        return SELL
    # Вход в направление
    if p_buy >= params.enter_threshold and p_buy > p_sell and p_buy >= p_neutral:
        return BUY
    if p_sell >= params.enter_threshold and p_sell > p_buy and p_sell >= p_neutral:
        return SELL
    return NEUTRAL


def step(memory: SmootherState, proba: np.ndarray, timestamp: int,
         params: SmoothingParams) -> tuple[SmootherState, int, bool]:
    """Один причинный шаг. Возвращает (новое состояние, выход, low_confidence)."""
    if memory.last_timestamp is not None and timestamp - memory.last_timestamp != MINUTE_MS:
        memory = SmootherState()  # gap или неупорядоченный вход: сброс

    p_sell, p_neutral, p_buy = (float(x) for x in proba)
    low_confidence = max(p_sell, p_neutral, p_buy) < params.min_confidence
    target = _target(p_sell, p_neutral, p_buy, memory.state, params)

    state, candidate, count = memory.state, memory.candidate, memory.count
    if target == state:
        candidate, count = state, 0
    else:
        count = count + 1 if target == candidate else 1
        candidate = target
        if count >= params.confirm_bars:
            state, count = target, 0

    return SmootherState(state, candidate, count, int(timestamp)), state, low_confidence


def smooth_probabilities(proba: np.ndarray, symbols: np.ndarray, timestamps: np.ndarray,
                         params: SmoothingParams, step_ms: int = MINUTE_MS) -> tuple[np.ndarray, np.ndarray]:
    """Offline-прогон step() по отсортированной (symbol, timestamp) истории.

    proba: (n, 3), столбцы в порядке (-1, 0, 1). Строки с NaN в proba
    (модель не дала ответа) получают NEUTRAL и сбрасывают состояние.
    """
    proba = np.asarray(proba, dtype="float64")
    n = len(proba)
    out = np.zeros(n, dtype=np.int8)
    low = np.zeros(n, dtype=bool)
    segments = segment_ids(np.asarray(symbols), np.asarray(timestamps, dtype="int64"))
    valid = np.isfinite(proba).all(axis=1)

    segments = segment_ids(np.asarray(symbols), np.asarray(timestamps, dtype="int64"), step_ms=step_ms)

    # Быстрая версия step() без создания объектов; эквивалентность с step()
    # проверяется тестом test_offline_matches_online_steps.
    rows = proba.tolist()
    seg = segments.tolist()
    ok = valid.tolist()
    min_conf, confirm = params.min_confidence, params.confirm_bars
    state = candidate = NEUTRAL
    count = 0
    previous_segment = None
    for i in range(n):
        if seg[i] != previous_segment or not ok[i]:
            state = candidate = NEUTRAL
            count = 0
            previous_segment = seg[i]
        if not ok[i]:
            continue
        p_sell, p_neutral, p_buy = rows[i]
        low[i] = max(p_sell, p_neutral, p_buy) < min_conf
        target = _target(p_sell, p_neutral, p_buy, state, params)
        if target == state:
            candidate, count = state, 0
        else:
            count = count + 1 if target == candidate else 1
            candidate = target
            if count >= confirm:
                state, count = target, 0
        out[i] = state
    return out, low


def one_hot(labels: np.ndarray) -> np.ndarray:
    """Жёсткие метки (-1/0/1, NaN) -> proba для прогона через тот же smoother."""
    labels = np.asarray(labels, dtype="float64")
    proba = np.full((len(labels), 3), np.nan)
    ok = np.isfinite(labels)
    proba[ok] = 0.0
    proba[ok, (labels[ok] + 1).astype(int)] = 1.0
    return proba
