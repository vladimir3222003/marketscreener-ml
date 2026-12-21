from pathlib import Path

import numpy as np
import pandas as pd

from src.labels.direction_labels import (
    DirectionLabelConfig,
    generate_direction_labels,
    load_config,
    load_market_data,
    summarize_train_split_calibration,
)

STEP_MS = 60_000
BASE_TS = 1_790_812_800_000  # 2026-10-01T00:00:00Z


def _make_bars(
    closes: list[float],
    symbol: str = "BTCUSDT",
    start_ts: int = BASE_TS,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    timestamps: list[int] | None = None,
) -> pd.DataFrame:
    n = len(closes)
    ts = timestamps if timestamps is not None else [start_ts + i * STEP_MS for i in range(n)]
    c = np.asarray(closes, dtype=float)
    o = np.concatenate(([c[0]], c[:-1]))
    h = np.asarray(highs, dtype=float) if highs is not None else np.maximum(o, c) * 1.0002
    l = np.asarray(lows, dtype=float) if lows is not None else np.minimum(o, c) * 0.9998
    return pd.DataFrame(
        {
            "timestamp": ts,
            "symbol": symbol,
            "rd_value": np.zeros(n),
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "volume": np.full(n, 100.0),
        }
    )


def test_default_yaml_config_is_valid():
    cfg = load_config(Path("configs/direction.yaml"))
    assert cfg.horizon_bars == 10
    assert cfg.timeframe == "1m"


def test_all_three_classes_and_bitwise_reproducibility():
    up = np.linspace(100.0, 104.0, 25).tolist()
    flat = [104.0 + (0.01 if i % 2 == 0 else -0.01) for i in range(25)]
    down = np.linspace(104.0, 99.0, 25).tolist()
    df = _make_bars(up + flat + down)

    cfg = DirectionLabelConfig(deadband_mode="fixed", fixed_deadband=0.003)
    res1, manifest1 = generate_direction_labels(df, cfg)
    res2, _ = generate_direction_labels(df, cfg)

    pd.testing.assert_frame_equal(res1, res2)
    assert manifest1["summary_stats"]["all_three_classes_present"] is True
    assert set(res1.loc[res1["is_valid_label"], "label"].unique()) == {-1, 0, 1}


def test_forbidden_columns_have_zero_effect():
    df_clean = _make_bars(np.linspace(100.0, 105.0, 30).tolist())

    df_with_forbidden = df_clean.copy()
    df_with_forbidden["signal_barrier"] = ["BUY" if i % 2 == 0 else "SELL" for i in range(len(df_clean))]
    df_with_forbidden["custom_label"] = ["1" for _ in range(len(df_clean))]

    cfg = DirectionLabelConfig(deadband_mode="fixed", fixed_deadband=0.002)
    res_clean, manifest = generate_direction_labels(df_clean, cfg)
    res_forb, _ = generate_direction_labels(df_with_forbidden, cfg)

    pd.testing.assert_frame_equal(res_clean, res_forb)
    assert set(manifest["forbidden_columns"]) == {"signal_barrier", "custom_label"}


def test_unstable_whipsaw_becomes_neutral():
    closes = [100.0, 99.0, 98.0, 97.5, 98.0, 99.0, 99.5, 100.0, 100.5, 101.0, 102.0]
    lows = [99.9, 98.5, 97.0, 97.0, 97.5, 98.5, 99.0, 99.5, 100.0, 100.5, 101.5]
    highs = [100.1, 99.5, 99.0, 98.5, 99.0, 99.5, 100.0, 100.5, 101.0, 101.5, 102.2]
    df = _make_bars(closes, highs=highs, lows=lows)

    cfg = DirectionLabelConfig(deadband_mode="fixed", fixed_deadband=0.005)
    res, _ = generate_direction_labels(df, cfg)

    assert bool(res.loc[0, "is_valid_label"]) is True
    assert int(res.loc[0, "label"]) == 0
    assert res.loc[0, "state_reason"] == "failed_stability"


def test_missing_day_gap_and_tail_are_excluded():
    # Имитация разрыва в 1 день (как 16 октября в реальных данных)
    day_ms = 24 * 60 * STEP_MS
    n = 30
    ts = [BASE_TS + i * STEP_MS for i in range(13)] + [
        BASE_TS + day_ms + i * STEP_MS for i in range(13, n)
    ]
    df = _make_bars(np.linspace(100.0, 106.0, n).tolist(), timestamps=ts)

    cfg = DirectionLabelConfig(deadband_mode="fixed", fixed_deadband=0.002)
    res, _ = generate_direction_labels(df, cfg)

    assert res.iloc[:3]["is_valid_label"].all()
    assert (~res.iloc[3:13]["is_valid_label"]).all()
    assert (res.iloc[3:13]["exclude_reason"] == "gap_in_horizon").all()
    assert res.iloc[13:20]["is_valid_label"].all()
    assert (res.iloc[20:]["exclude_reason"] == "insufficient_future_bars").all()


def test_label_available_timestamp_semantics():
    df = _make_bars(np.linspace(100.0, 103.0, 15).tolist())

    cfg_open = DirectionLabelConfig(deadband_mode="fixed", timestamp_semantics="bar_open")
    res_open, manifest_open = generate_direction_labels(df, cfg_open)
    assert int(res_open.loc[0, "label_available_timestamp"]) == BASE_TS + 11 * STEP_MS
    assert manifest_open["temporal_contract"]["min_required_purge_bars"] == 11

    cfg_close = DirectionLabelConfig(deadband_mode="fixed", timestamp_semantics="bar_close")
    res_close, manifest_close = generate_direction_labels(df, cfg_close)
    assert int(res_close.loc[0, "label_available_timestamp"]) == BASE_TS + 10 * STEP_MS
    assert manifest_close["temporal_contract"]["min_required_purge_bars"] == 10


def test_causal_volatility_deadband_has_no_future_leakage():
    rng = np.random.default_rng(7)
    closes = (100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.001, size=80))).tolist()
    df_a = _make_bars(closes)

    # Резко меняем цены начиная с t = 51; deadband на t <= 50 не имеет права измениться
    closes_b = closes.copy()
    for i in range(51, 80):
        closes_b[i] = closes_b[i] * 1.5
    df_b = _make_bars(closes_b)

    cfg = DirectionLabelConfig(
        deadband_mode="causal_volatility",
        volatility_window_bars=30,
        volatility_min_periods=20,
    )
    res_a, _ = generate_direction_labels(df_a, cfg)
    res_b, _ = generate_direction_labels(df_b, cfg)

    assert (res_a.iloc[:20]["exclude_reason"] == "warmup_volatility_window").all()
    np.testing.assert_allclose(
        res_a.loc[20:50, "deadband_used"].to_numpy(),
        res_b.loc[20:50, "deadband_used"].to_numpy(),
    )


def test_multi_symbol_isolation_and_train_calibration(tmp_path: Path):
    df_a = _make_bars(np.linspace(100.0, 105.0, 40).tolist(), symbol="BTCUSDT")
    df_b = _make_bars(np.linspace(200.0, 190.0, 40).tolist(), symbol="PEPEUSDT")
    combined = pd.concat([df_b, df_a], ignore_index=True)
    combined["signal_barrier"] = "LEAK"
    combined["custom_label"] = "LEAK"

    csv_file = tmp_path / "day1.csv"
    combined.to_csv(csv_file, index=False)

    loaded = load_market_data(tmp_path)
    assert "signal_barrier" not in loaded.columns
    assert "custom_label" not in loaded.columns

    cfg = DirectionLabelConfig(deadband_mode="fixed", fixed_deadband=0.002)
    res, _ = generate_direction_labels(loaded, cfg)

    cal = summarize_train_split_calibration(res, train_ratio=0.70, purge_minutes=10)
    assert cal["train_valid_rows"] > 0
    assert "q50" in cal["train_abs_fwd_return_quantiles"]


def _reference_deadband(closes, cfg: DirectionLabelConfig) -> np.ndarray:
    close = pd.Series(np.asarray(closes, dtype=float))
    returns = close / close.shift(1) - 1
    sigma = returns.rolling(
        window=cfg.volatility_window_bars,
        min_periods=cfg.volatility_min_periods,
    ).std(ddof=1).to_numpy()
    return np.maximum(
        cfg.min_deadband,
        cfg.volatility_multiplier * sigma * np.sqrt(cfg.horizon_bars),
    )


def test_adaptive_deadband_resets_after_gap():
    cfg = DirectionLabelConfig(
        deadband_mode="causal_volatility",
        volatility_window_bars=60,
        volatility_min_periods=20,
    )
    pre_len = 35
    post_closes = 200 + np.arange(40) * 0.1 + np.sin(np.arange(40)) * 0.2
    post_start = pre_len + 5
    timestamps = (
        np.r_[np.arange(pre_len), np.arange(post_start, post_start + len(post_closes))]
        * STEP_MS
        + BASE_TS
    )
    calm_pre = 100 + np.arange(pre_len) * 0.01
    volatile_pre = calm_pre + np.where(np.arange(pre_len) % 2 == 0, -2.0, 2.0)

    res_calm, manifest = generate_direction_labels(
        _make_bars(np.r_[calm_pre, post_closes], timestamps=timestamps),
        cfg,
    )
    res_volatile, _ = generate_direction_labels(
        _make_bars(np.r_[volatile_pre, post_closes], timestamps=timestamps),
        cfg,
    )

    post_calm = res_calm.iloc[pre_len:].reset_index(drop=True)
    post_volatile = res_volatile.iloc[pre_len:].reset_index(drop=True)
    pd.testing.assert_series_equal(
        post_calm["deadband_used"],
        post_volatile["deadband_used"],
    )
    assert (post_calm.loc[:19, "exclude_reason"] == "warmup_volatility_window").all()
    assert not post_calm.loc[:19, "is_valid_label"].any()
    assert bool(post_calm.loc[20, "is_valid_label"])
    assert manifest["summary_stats"]["excluded_by_reason"]["warmup_volatility_window"] == 40

    expected = _reference_deadband(post_closes, cfg)
    np.testing.assert_allclose(
        post_calm.loc[20:29, "deadband_used"].to_numpy(),
        expected[20:30],
        rtol=1e-12,
        atol=0,
    )


def test_adaptive_deadband_continuous_series_matches_reference():
    cfg = DirectionLabelConfig(
        deadband_mode="causal_volatility",
        volatility_window_bars=60,
        volatility_min_periods=20,
    )
    closes = 100 + np.arange(90) * 0.05 + np.sin(np.arange(90) / 4) * 0.2
    result, _ = generate_direction_labels(_make_bars(closes), cfg)

    expected = _reference_deadband(closes, cfg)
    ready_positions = np.arange(20, len(closes) - cfg.horizon_bars)
    np.testing.assert_allclose(
        result.loc[ready_positions, "deadband_used"].to_numpy(),
        expected[ready_positions],
        rtol=1e-12,
        atol=0,
    )


def test_adaptive_deadband_symbols_are_isolated():
    cfg = DirectionLabelConfig(
        deadband_mode="causal_volatility",
        volatility_window_bars=60,
        volatility_min_periods=20,
    )
    df_a = _make_bars(
        100 + np.arange(70) * 0.05 + np.sin(np.arange(70) / 3) * 0.3,
        symbol="AAA",
    )
    timestamps = np.r_[np.arange(35), np.arange(40, 80)] * STEP_MS + BASE_TS
    df_b = _make_bars(
        200 + np.arange(75) * 0.03 + np.cos(np.arange(75) / 4) * 0.4,
        symbol="BBB",
        timestamps=timestamps,
    )
    expected_a, _ = generate_direction_labels(df_a, cfg)
    expected_b, _ = generate_direction_labels(df_b, cfg)

    combined = pd.concat([df_b, df_a], ignore_index=True).sample(frac=1, random_state=13)
    actual, _ = generate_direction_labels(combined, cfg)

    for symbol, expected in (("AAA", expected_a), ("BBB", expected_b)):
        pd.testing.assert_frame_equal(
            actual.loc[actual["symbol"] == symbol].reset_index(drop=True),
            expected,
        )