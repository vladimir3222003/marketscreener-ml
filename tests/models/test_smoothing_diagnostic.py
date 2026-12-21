import numpy as np
import pandas as pd
import pytest

from scripts.diagnose_smoothing import delay_row, episode_delays, stability_row
from src.models.contract import MINUTE_MS, segment_ids


def diagnostic_frame():
    return pd.DataFrame({
        "symbol": ["A"] * 5 + ["B"] * 2,
        "timestamp": np.array([0, 1, 2, 5, 6, 0, 1], dtype=np.int64) * MINUTE_MS,
        "label": [1, 1, 1, 1, 1, -1, -1],
        "pred_raw": [0, 1, 1, 0, 0, 0, -1],
        "pred_smoothed": [0, 0, 1, 0, 0, 0, 0],
    })


def test_stability_resets_runs_at_gaps_and_symbol_changes():
    frame = diagnostic_frame()
    segments = segment_ids(
        frame["symbol"].to_numpy(), frame["timestamp"].to_numpy(dtype="int64")
    )
    result = stability_row(frame["pred_raw"].to_numpy(), segments)
    assert result["switches"] == 2
    assert result["switches_per_1000_ready"] == pytest.approx(2000 / 7)
    assert result["mean_run_length"] == pytest.approx(7 / 5)
    assert result["median_run_length"] == 1.0


def test_directional_delay_does_not_cross_gaps_or_symbols():
    frame = diagnostic_frame()
    segments = segment_ids(
        frame["symbol"].to_numpy(), frame["timestamp"].to_numpy(dtype="int64")
    )
    episodes = episode_delays(frame, segments)
    assert len(episodes) == 3
    assert episodes["raw_detected"].tolist() == [True, False, True]
    assert episodes["raw_delay_bars"].iloc[[0, 2]].tolist() == [1.0, 1.0]
    assert episodes["smoothed_detected"].tolist() == [True, False, False]
    assert episodes["smoothed_delay_bars"].iloc[0] == 2.0
    missed = delay_row(episodes.iloc[[1]], "smoothed")
    assert missed["missed_share"] == 1.0
    assert missed["mean_delay_bars"] is None


def test_stability_and_delay_allow_empty_input():
    empty = stability_row(np.array([], dtype=int), np.array([], dtype=int))
    assert empty["n"] == 0
    assert empty["switches_per_1000_ready"] == 0.0
    assert empty["mean_run_length"] is None
    frame = diagnostic_frame().iloc[0:0]
    episodes = episode_delays(frame, np.array([], dtype=int))
    assert episodes.empty
    assert delay_row(episodes, "raw")["detected_share"] is None
