import numpy as np

from src.models.stability import classification_metrics, stability_metrics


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
