import numpy as np
import pandas as pd
import pytest

from src.config import load_timeframe_bar_duration_ms
from src.models.contract import segment_ids
from src.models.stability import classification_metrics, evaluate_predictions, stability_metrics
from src.models.train import objective


def test_switches_not_counted_across_segments():
    pred = np.array([0, 1, 1, -1, -1, 0])
    seg = np.array([1, 1, 1, 2, 2, 2])
    m = stability_metrics(pred, seg)
    assert m["switches"] == 2  # 0->1 и -1->0; 1->-1 на границе отрезков не считается
    assert m["mean_run_length"]["BUY_HOLD"] == 2.0


def test_lag_and_false_entries():
    y_true = np.array([0, 1, 1, 1, 1, 0, 0, -1, -1, 0])
    y_pred = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 0])
    m = stability_metrics(y_pred, np.ones(10, dtype=int), y_true)
    assert m["lag"]["events"] == 2
    assert m["lag"]["detected_share"] == 0.5
    assert m["lag"]["median"] == 2.0
    assert m["directional_entries"] == 1
    assert m["false_entry_rate"] == 0.0


def test_classification_metrics_shape():
    m = classification_metrics(np.array([-1, 0, 1, 1]), np.array([-1, 0, 0, 1]))
    assert m["confusion_matrix"]["rows_true_cols_pred"] == [[1, 0, 0], [0, 1, 0], [0, 1, 1]]
    assert set(m["per_class"]) == {"SELL_HOLD", "NEUTRAL", "BUY_HOLD"}
    assert 0 < m["macro_f1"] <= 1


def test_lag_when_model_never_predicts_direction():
    y_true = np.array([0, 1, 1, 0, -1])
    m = stability_metrics(np.zeros(5, dtype=int), np.ones(5, dtype=int), y_true)
    assert m["lag"]["events"] == 2 and m["lag"]["detected_share"] == 0.0
    assert m["false_entry_rate"] is None


def _stability_frame(step_ms):
    timestamps = np.array([0, 1, 2, 3, 5, 6, 7, 8], dtype=np.int64) * step_ms
    return pd.DataFrame({
        "symbol": "A",
        "timestamp": timestamps,
        "label": np.array([0, 0, 1, 1, -1, -1, -1, -1]),
        "pred": np.array([0, 0, 1, 1, -1, -1, 1, 1]),
    })


@pytest.mark.parametrize(("timeframe", "step_ms"), [
    ("1m", 60_000),
    ("5m", 300_000),
    ("15m", 900_000),
    ("1h", 3_600_000),
    ("4h", 14_400_000),
    ("1D", 86_400_000),
])
def test_segment_ids_uses_timeframe_step(timeframe, step_ms):
    assert load_timeframe_bar_duration_ms(timeframe) == step_ms
    timestamps = np.array([0, 1, 2, 4, 5], dtype=np.int64) * step_ms
    segments = segment_ids(np.array(["A"] * 5), timestamps, step_ms=step_ms)
    assert segments.tolist() == [1, 1, 1, 2, 2]


@pytest.mark.parametrize("step_ms", [
    60_000,
    300_000,
    900_000,
    3_600_000,
    14_400_000,
    86_400_000,
])
def test_evaluate_predictions_uses_timeframe_step(step_ms):
    continuous = pd.DataFrame({
        "symbol": ["A", "A", "A", "B", "C"],
        "timestamp": np.array([0, 1, 2, 0, 0], dtype=np.int64) * step_ms,
        "label": np.array([1, 1, 1, 0, -1]),
        "pred": np.array([1, 1, 1, 0, -1]),
    })
    continuous_metrics = evaluate_predictions(continuous, "pred", step_ms=step_ms)["stability"]
    assert continuous_metrics["switches"] == 0
    assert continuous_metrics["mean_run_length"]["BUY_HOLD"] == 3.0

    gap_frame = pd.DataFrame({
        "symbol": ["A", "A", "A", "A", "B", "C"],
        "timestamp": np.array([0, 1, 3, 4, 0, 0], dtype=np.int64) * step_ms,
        "label": np.array([1, 1, 1, 1, 0, -1]),
        "pred": np.array([1, 1, 1, 1, 0, -1]),
    })
    gap_metrics = evaluate_predictions(gap_frame, "pred", step_ms=step_ms)["stability"]
    assert gap_metrics["switches"] == 0
    assert gap_metrics["mean_run_length"]["BUY_HOLD"] == 2.0

    frame = _stability_frame(step_ms)
    result = evaluate_predictions(frame, "pred", step_ms=step_ms)
    stability = result["stability"]
    assert stability["switches"] == 2
    assert stability["switches_per_1000_bars"] == 250.0
    assert stability["true_switches_per_1000_bars"] == 125.0
    assert stability["switch_ratio_vs_labels"] == 2.0
    assert stability["mean_run_length"] == {
        "SELL_HOLD": 2.0,
        "NEUTRAL": 2.0,
        "BUY_HOLD": 2.0,
    }
    assert result["classification"] == classification_metrics(
        frame["label"].to_numpy(), frame["pred"].to_numpy()
    )


def test_default_step_preserves_1m_metrics():
    frame = _stability_frame(60_000)
    assert evaluate_predictions(frame, "pred") == evaluate_predictions(
        frame, "pred", step_ms=60_000
    )
    assert objective(frame, frame["pred"].to_numpy(), 0.05) == objective(
        frame, frame["pred"].to_numpy(), 0.05, step_ms=60_000
    )


def test_objective_uses_timeframe_step_for_switch_penalty():
    frame = _stability_frame(300_000)
    result = objective(
        frame,
        frame["pred"].to_numpy(),
        switch_penalty=0.05,
        step_ms=300_000,
    )
    assert result["switch_ratio"] == 2.0
    assert result["score"] == pytest.approx(result["macro_f1"] - 0.05)


def test_symbol_change_and_processing_order_do_not_connect_runs():
    frame = pd.DataFrame({
        "symbol": ["A", "A", "B", "B"],
        "timestamp": np.array([0, 300_000, 0, 300_000], dtype=np.int64),
        "label": np.array([1, 1, -1, -1]),
        "pred": np.array([1, 1, -1, -1]),
    })
    forward = evaluate_predictions(frame, "pred", step_ms=300_000)
    reverse = evaluate_predictions(frame.iloc[[2, 3, 0, 1]].reset_index(drop=True), "pred", step_ms=300_000)
    assert forward["stability"]["switches"] == 0
    assert forward["stability"]["mean_run_length"]["BUY_HOLD"] == 2.0
    assert forward["stability"]["mean_run_length"]["SELL_HOLD"] == 2.0
    assert forward["stability"] == reverse["stability"]
