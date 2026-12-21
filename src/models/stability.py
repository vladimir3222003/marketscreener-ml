"""Метрики качества и стабильности direction-state.

Используются моделью при подборе гиперпараметров и сглаживания на val.
Сводный отчёт T-10 (src/evaluation) может переиспользовать эти функции.

Все функции ожидают строки, отсортированные по (symbol, timestamp).
Отрезок (segment) = непрерывная история баров одного инструмента с шагом step_ms;
переключения и серии через gap не считаются.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.models.contract import CLASS_NAMES, CLASSES, MINUTE_MS, segment_ids


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    names = [CLASS_NAMES[c] for c in CLASSES]
    report = classification_report(
        y_true, y_pred, labels=list(CLASSES), target_names=names,
        output_dict=True, zero_division=0,
    )
    return {
        "n": int(len(y_true)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(CLASSES),
                                   average="macro", zero_division=0)),
        "accuracy": float(report["accuracy"]),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "per_class": {name: {k: float(v) for k, v in report[name].items()} for name in names},
        "confusion_matrix": {
            "labels": names,
            "rows_true_cols_pred": confusion_matrix(
                y_true, y_pred, labels=list(CLASSES)).tolist(),
        },
        "pred_distribution": _distribution(y_pred),
        "true_distribution": _distribution(y_true),
    }


def _distribution(values: np.ndarray) -> dict:
    shares = {CLASS_NAMES[c]: float(np.mean(values == c)) if len(values) else 0.0
              for c in CLASSES}
    return shares | {"n": int(len(values))}


def runs(values: np.ndarray, segments: np.ndarray) -> pd.DataFrame:
    """Серии одинаковых значений внутри отрезков: start, length, value."""
    values = np.asarray(values)
    if len(values) == 0:
        return pd.DataFrame({"start": [], "length": [], "value": []}, dtype="int64")
    change = np.ones(len(values), dtype=bool)
    change[1:] = (values[1:] != values[:-1]) | (segments[1:] != segments[:-1])
    starts = np.flatnonzero(change)
    lengths = np.diff(np.r_[starts, len(values)])
    return pd.DataFrame({"start": starts, "length": lengths, "value": values[starts]})


def stability_metrics(y_pred: np.ndarray, segments: np.ndarray,
                      y_true: np.ndarray | None = None,
                      short_run_bars: int = 3) -> dict:
    """Переключения, длительность состояний, «дребезг», ложные входы и задержка."""
    y_pred = np.asarray(y_pred, dtype=int)
    segments = np.asarray(segments)
    n = len(y_pred)
    same_segment = segments[1:] == segments[:-1]
    switches = int(((y_pred[1:] != y_pred[:-1]) & same_segment).sum()) if n > 1 else 0

    pred_runs = runs(y_pred, segments)
    directional = pred_runs[pred_runs["value"] != 0]
    result = {
        "n": int(n),
        "switches": switches,
        "switches_per_1000_bars": float(switches / n * 1000) if n else 0.0,
        "mean_run_length": {
            CLASS_NAMES[c]: _mean(pred_runs.loc[pred_runs["value"] == c, "length"])
            for c in CLASSES
        },
        "short_run_bars": short_run_bars,
        "short_directional_run_share": _mean(directional["length"] < short_run_bars),
    }

    if y_true is not None:
        y_true = np.asarray(y_true, dtype=int)
        true_switches = int(((y_true[1:] != y_true[:-1]) & same_segment).sum()) if n > 1 else 0
        result["true_switches_per_1000_bars"] = float(true_switches / n * 1000) if n else 0.0
        result["switch_ratio_vs_labels"] = (
            float(switches / true_switches) if true_switches else None
        )
        result["true_mean_run_length"] = {
            CLASS_NAMES[c]: _mean(runs(y_true, segments).query("value == @c")["length"])
            for c in CLASSES
        }
        # Ложный вход: начало предсказанной BUY/SELL серии там, где метка другая
        entries = directional["start"].to_numpy()
        wrong = y_true[entries] != y_pred[entries]
        result["directional_entries"] = int(len(entries))
        result["false_entry_rate"] = float(wrong.mean()) if len(entries) else None
        result["lag"] = _lag(y_pred, y_true, segments)
    return result


def _lag(y_pred: np.ndarray, y_true: np.ndarray, segments: np.ndarray) -> dict:
    """Для каждой истинной BUY/SELL серии: через сколько баров модель её «увидела»."""
    true_runs = runs(y_true, segments)
    true_runs = true_runs[true_runs["value"] != 0]
    if true_runs.empty:
        return {"events": 0, "detected_share": None, "mean": None, "median": None, "p90": None}
    hits = np.flatnonzero((y_pred == y_true) & (y_true != 0))
    starts = true_runs["start"].to_numpy()
    if len(hits) == 0:  # модель ни разу не угадала направление (например, majority)
        return {"events": int(len(starts)), "detected_share": 0.0,
                "mean": None, "median": None, "p90": None}
    ends = starts + true_runs["length"].to_numpy()
    first = np.searchsorted(hits, starts)
    found = first < len(hits)
    hit_pos = np.where(found, hits[np.minimum(first, len(hits) - 1)], -1)
    detected = found & (hit_pos < ends)
    lags = (hit_pos - starts)[detected]
    return {
        "events": int(len(starts)),
        "detected_share": float(detected.mean()),
        "mean": float(lags.mean()) if len(lags) else None,
        "median": float(np.median(lags)) if len(lags) else None,
        "p90": float(np.percentile(lags, 90)) if len(lags) else None,
    }


def _mean(values) -> float | None:
    values = np.asarray(values, dtype="float64")
    return float(values.mean()) if len(values) else None


def per_period_metrics(timestamps: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray,
                       freq: str = "D") -> list[dict]:
    """Macro F1 и распределение по календарным периодам UTC."""
    frame = pd.DataFrame({
        "period": pd.to_datetime(np.asarray(timestamps), unit="ms", utc=True).floor(freq),
        "y": np.asarray(y_true, dtype=int),
        "p": np.asarray(y_pred, dtype=int),
    })
    rows = []
    for period, part in frame.groupby("period", sort=True):
        rows.append({
            "period": period.isoformat(),
            "n": int(len(part)),
            "macro_f1": float(f1_score(part["y"], part["p"], labels=list(CLASSES),
                                       average="macro", zero_division=0)),
            "pred_directional_share": float((part["p"] != 0).mean()),
            "true_directional_share": float((part["y"] != 0).mean()),
        })
    return rows


def evaluate_predictions(frame: pd.DataFrame, pred_column: str,
                         short_run_bars: int = 3, period_freq: str = "D",
                         step_ms: int = MINUTE_MS) -> dict:
    """Полный набор метрик по строкам frame с известной меткой.

    frame: symbol, timestamp, label, <pred_column>; отсортирован по symbol, timestamp.
    Стабильность считается по строкам с меткой; пропуски меток рвут отрезки.
    Новый отрезок начинается при смене symbol или шаге timestamp, отличном от step_ms.
    """
    part = frame.loc[frame["label"].notna()]
    y_true = part["label"].to_numpy(dtype=int)
    y_pred = part[pred_column].to_numpy(dtype=int)
    segments = segment_ids(
        part["symbol"].to_numpy(),
        part["timestamp"].to_numpy(dtype="int64"),
        step_ms=step_ms,
    )
    return {
        "classification": classification_metrics(y_true, y_pred),
        "stability": stability_metrics(y_pred, segments, y_true, short_run_bars),
        "per_period": per_period_metrics(part["timestamp"].to_numpy(), y_true, y_pred,
                                         period_freq),
    }
