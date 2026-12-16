import sys
import joblib
import numpy as np
import pandas as pd
import pytest

from src.features.cli import main
from src.features.feature_builder import (
    FEATURES, INPUT, build_offline, build_online, fit_scaler, transform,
)


def sample():
    i = np.arange(240)
    c = 100 + np.sin(i / 5) + i / 20
    return pd.DataFrame(dict(symbol="A", timestamp=i * 60000, rd_value=i,
                             open=c + .1, high=c + .2, low=c - .2, close=c,
                             volume=i % 13, label=i % 3 - 1,
                             split=np.select([i < 110, i < 121, i < 170, i < 181],
                                             ["train", "purge", "val", "purge"], "test")))


def test_online_offline():
    df = sample()
    raw = build_offline(df)
    scaler = fit_scaler(raw.assign(split=df.split))
    offline = transform(raw, scaler)
    for t in (63, 109, 121, 164, 181, 239):
        online = build_online(df[INPUT].iloc[t-63:t+1].to_numpy(), scaler)
        np.testing.assert_allclose(online, offline.loc[[t], FEATURES], atol=1e-12, rtol=0)


def test_future_and_scaling():
    df = sample()
    a = build_offline(df)
    df.loc[110:, "volume"] += 1e6
    b = build_offline(df)
    pd.testing.assert_frame_equal(a.iloc[:110], b.iloc[:110])
    sa, sb = [fit_scaler(frame.assign(split=df.split)) for frame in (a, b)]
    assert sa.n_samples_seen_ == 47
    np.testing.assert_array_equal(sa.mean_, sb.mean_)
    np.testing.assert_array_equal(sa.scale_, sb.scale_)


def test_forbidden_fields():
    df = sample()
    other = df.assign(signal_barrier=np.nan, custom_label=2, label=0,
                      diag_forward_return=np.inf, rd_value=-10)
    pd.testing.assert_frame_equal(build_offline(df), build_offline(other))


def test_gap_and_symbols():
    df = sample()
    both = pd.concat([df.drop(70), df.assign(symbol="B")]).sample(frac=1, random_state=5)
    result = build_offline(both).set_index(["symbol", "timestamp"])
    assert result.loc["A"].loc[7100000:7200000, FEATURES].isna().all().all()
    assert result.loc[("A", 133*60000), FEATURES].isna().all()
    assert result.loc[("A", 134*60000), FEATURES].notna().all()
    assert result.loc[("B", 70*60000), FEATURES].notna().all()


def test_flat():
    df = sample().assign(open=1, high=1, low=1, close=1, volume=0)
    raw = build_offline(df)
    assert raw.iloc[:63][FEATURES].isna().all().all()
    assert raw.iloc[63].position_64 == .5
    assert raw.iloc[63].log_volume == 0


def test_rejections():
    df = sample()
    with pytest.raises(ValueError):
        build_offline(pd.concat([df, df]))
    with pytest.raises(ValueError):
        fit_scaler(build_offline(df).assign(split="test"))
    x = df[INPUT].to_numpy()[:64]
    for bad in (x[:-1], x[:, :-1], x * np.nan, -x):
        with pytest.raises(ValueError):
            build_online(bad, None)
    with pytest.raises(ValueError):
        build_online(x, None, columns=INPUT[::-1])


def test_cli(tmp_path, monkeypatch):
    df = sample().assign(signal_barrier="ignored")
    path = tmp_path / "input.parquet"
    df.to_parquet(path, index=False)
    monkeypatch.setattr(sys, "argv", ["cc-features", "--input", str(path),
                                     "--out", str(tmp_path), "--with-label"])
    main()
    out = pd.read_parquet(tmp_path / "direction_1m_dataset.parquet")
    scaler = joblib.load(tmp_path / "scaler_1m.joblib")
    assert set(out) == set(FEATURES + ["close", "timestamp", "symbol", "label", "split"])
    np.testing.assert_allclose(build_online(df[INPUT].to_numpy()[-64:], scaler),
                               out[FEATURES].tail(1), atol=1e-12, rtol=0)
