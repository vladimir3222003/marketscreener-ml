import numpy as np
import pandas as pd
import pytest

from scripts.analyze_smoothing_episodes import (
    add_confidence,
    category_table,
    confidence_row,
    detection_category,
    duration_table,
    length_group,
)
from src.models.smoothing import NEUTRAL, SmoothingParams, _target


def confidence_fixture():
    frame = pd.DataFrame({
        "proba_SELL_HOLD": [0.0, 0.2, 0.1],
        "proba_NEUTRAL": [0.8, 0.15, 0.31],
        "proba_BUY_HOLD": [0.2, 0.65, 0.59],
    })
    episodes = pd.DataFrame({
        "true_class": [1, 1],
        "episode_length": [2, 1],
        "start_pos": [0, 2],
        "end_pos": [2, 3],
        "raw_detected": [True, False],
        "smoothed_detected": [True, False],
        "raw_delay_bars": [1.0, np.nan],
        "smoothed_delay_bars": [1.0, np.nan],
    })
    return frame, episodes


def test_length_groups_cover_all_requested_ranges():
    lengths = pd.Series([1, 2, 3, 4, 5, 6, 10, 11, 100])
    assert length_group(lengths).tolist() == ["1", "2", "3", "4-5", "4-5", "6-10", "6-10", ">10", ">10"]


def test_confidence_uses_full_entry_condition():
    frame, episodes = confidence_fixture()
    params = SmoothingParams(enter_threshold=0.6, exit_threshold=0.4)
    enriched = add_confidence(episodes, frame, params)
    first = enriched.iloc[0]
    assert first["first_true_proba"] == pytest.approx(0.2)
    assert first["max_true_proba"] == pytest.approx(0.65)
    assert first["mean_true_proba"] == pytest.approx(0.425)
    assert first["max_true_minus_opposite"] == pytest.approx(0.45)
    assert first["enter_threshold_bar_share"] == pytest.approx(0.5)
    assert first["entry_eligible_bar_share"] == pytest.approx(0.5)
    assert enriched.iloc[1]["entry_eligible_bars"] == 0


def test_neutral_can_block_entry_even_when_threshold_is_reached():
    params = SmoothingParams(enter_threshold=0.6, exit_threshold=0.4)
    target = _target(0.1, 0.7, 0.65, NEUTRAL, params)
    assert target == NEUTRAL
    frame = pd.DataFrame({
        "proba_SELL_HOLD": [0.1],
        "proba_NEUTRAL": [0.7],
        "proba_BUY_HOLD": [0.65],
    })
    episodes = pd.DataFrame({"true_class": [1], "start_pos": [0], "end_pos": [1]})
    enriched = add_confidence(episodes, frame, params)
    assert enriched.loc[0, "enter_threshold_bars"] == 1
    assert enriched.loc[0, "entry_eligible_bars"] == 0
    assert enriched.loc[0, "threshold_blocked_by_neutral_bars"] == 1


def test_duration_categories_and_empty_confidence_group():
    episodes = pd.DataFrame({
        "true_class": [1, 1, -1],
        "episode_length": [1, 2, 12],
        "raw_detected": [True, True, False],
        "smoothed_detected": [False, True, False],
        "raw_delay_bars": [0.0, 0.0, np.nan],
        "smoothed_delay_bars": [np.nan, 0.0, np.nan],
    })
    episodes["length_group"] = length_group(episodes["episode_length"])
    episodes["detection_category"] = detection_category(episodes)
    durations = duration_table(episodes)
    one = durations[(durations["scope"] == "ALL") & (durations["length_group"] == "1")].iloc[0]
    assert one["episodes"] == 1
    assert one["raw_detected_share"] == 1.0
    assert one["smoothed_missed_share"] == 1.0
    categories = category_table(episodes)
    raw_only = categories[(categories["scope"] == "ALL") & (categories["category"] == "raw_only")].iloc[0]
    assert raw_only["episodes"] == 1
    assert raw_only["share"] == pytest.approx(1 / 3)
    empty = confidence_row(episodes.iloc[0:0])
    assert empty["episodes"] == 0
    assert empty["max_true_proba_mean"] is None
