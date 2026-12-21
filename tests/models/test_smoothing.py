import numpy as np
import pytest

from src.models.smoothing import (
    SmootherState, SmoothingParams, one_hot, smooth_probabilities, step,
)

MIN = 60_000


def _random_proba(n, seed=1):
    raw = np.random.default_rng(seed).dirichlet([1, 1, 1], size=n)
    return raw


def test_offline_matches_online_steps():
    proba = _random_proba(500)
    ts = np.arange(500) * MIN
    ts[250:] += 5 * MIN  # gap
    symbols = np.array(["A"] * 500)
    params = SmoothingParams(0.5, 0.35, 3, 0.4)
    offline, offline_low = smooth_probabilities(proba, symbols, ts, params)

    memory, online, online_low = SmootherState(), [], []
    for p, t in zip(proba, ts):
        memory = SmootherState.from_dict(memory.to_dict())  # как после рестарта сервиса
        memory, out, low = step(memory, p, int(t), params)
        online.append(out)
        online_low.append(low)
    assert offline.tolist() == online
    assert offline_low.tolist() == online_low


def test_causal_future_does_not_change_past():
    proba = _random_proba(300)
    ts = np.arange(300) * MIN
    symbols = np.array(["A"] * 300)
    params = SmoothingParams(0.45, 0.3, 2, 0.0)
    base, _ = smooth_probabilities(proba, symbols, ts, params)
    changed = proba.copy()
    changed[200:] = _random_proba(100, seed=99)
    other, _ = smooth_probabilities(changed, symbols, ts, params)
    assert base[:200].tolist() == other[:200].tolist()


def test_identity_params_reproduce_hard_labels():
    labels = np.array([0, 1, 1, -1, 0, 1, -1, -1], dtype=float)
    out, _ = smooth_probabilities(one_hot(labels), np.array(["A"] * 8), np.arange(8) * MIN,
                                  SmoothingParams.identity())
    assert out.tolist() == labels.astype(int).tolist()


def test_confirm_bars_filters_short_flips_and_adds_lag():
    labels = np.array([0, 1, 0, 0, 1, 1, 1, 1, 0], dtype=float)
    out, _ = smooth_probabilities(one_hot(labels), np.array(["A"] * 9), np.arange(9) * MIN,
                                  SmoothingParams(0.5, 0.5, 3, 0.0))
    # одиночный BUY на баре 1 отфильтрован; серия с бара 4 принята на баре 6 (lag 2)
    assert out.tolist() == [0, 0, 0, 0, 0, 0, 1, 1, 1]


def test_hysteresis_keeps_state_between_exit_and_enter():
    proba = np.array([[0.1, 0.2, 0.7], [0.2, 0.35, 0.45], [0.3, 0.4, 0.3]])
    out, _ = smooth_probabilities(proba, np.array(["A"] * 3), np.arange(3) * MIN,
                                  SmoothingParams(0.6, 0.4, 1, 0.0))
    assert out.tolist() == [1, 1, 0]


def test_low_confidence_gives_neutral_and_flag():
    proba = np.array([[0.1, 0.1, 0.8], [0.3, 0.32, 0.38]])
    out, low = smooth_probabilities(proba, np.array(["A"] * 2), np.arange(2) * MIN,
                                    SmoothingParams(0.35, 0.35, 1, 0.45))
    assert out.tolist() == [1, 0]
    assert low.tolist() == [False, True]


def test_gap_and_symbol_change_reset_state():
    labels = np.array([1, 1, 1, 1], dtype=float)
    ts = np.array([0, 1, 5, 6]) * MIN
    params = SmoothingParams(0.5, 0.5, 2, 0.0)
    out, _ = smooth_probabilities(one_hot(labels), np.array(["A"] * 4), ts, params)
    assert out.tolist() == [0, 1, 0, 1]
    out, _ = smooth_probabilities(one_hot(labels), np.array(["A", "A", "B", "B"]),
                                  np.array([0, 1, 2, 3]) * MIN, params)
    assert out.tolist() == [0, 1, 0, 1]


def test_nan_proba_resets_and_outputs_neutral():
    proba = np.array([[0, 0, 1], [np.nan] * 3, [0, 0, 1], [0, 0, 1]], dtype=float)
    out, _ = smooth_probabilities(proba, np.array(["A"] * 4), np.arange(4) * MIN,
                                  SmoothingParams(0.5, 0.5, 2, 0.0))
    assert out.tolist() == [0, 0, 0, 1]


def test_nan_warmup_after_gap_does_not_inherit_state():
    proba = np.tile([0.0, 0.0, 1.0], (140, 1))
    timestamps = np.arange(140) * MIN
    gap_start = 70
    timestamps[gap_start:] += 5 * MIN
    proba[gap_start:gap_start + 63] = np.nan

    out, _ = smooth_probabilities(
        proba,
        np.array(["A"] * 140),
        timestamps,
        SmoothingParams(0.5, 0.5, 2, 0.0),
    )

    assert out[gap_start - 1] == 1
    assert (out[gap_start:gap_start + 63] == 0).all()
    assert out[gap_start + 63] == 0
    assert out[gap_start + 64] == 1


def test_invalid_params_rejected():
    with pytest.raises(ValueError):
        SmoothingParams(0.4, 0.5, 1, 0.0)
    with pytest.raises(ValueError):
        SmoothingParams(0.5, 0.4, 0, 0.0)
