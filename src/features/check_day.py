"""One-day smoke test. Never exports the temporary scaler."""
import sys
import pandas as pd
import numpy as np
from .feature_builder import KEY, INPUT, FEATURES, build_online, build_offline, fit_scaler, transform


def main():
    df = pd.read_parquet(sys.argv[1], columns=KEY + INPUT).sort_values(KEY).reset_index(drop=True)
    raw = build_offline(df)
    ready = raw[FEATURES].notna().all(axis=1)
    # First 12 hours for temporary scaling only. No labels or model evaluation.
    split = np.where(raw.timestamp < raw.timestamp.min() + 720 * 60000, "train", "probe")
    scaler = fit_scaler(raw.assign(split=split))
    offline = transform(raw, scaler)
    last = raw[ready & (split == "probe")].groupby("symbol").tail(1)
    errors = []
    for i in last.index:
        online = build_online(df.loc[i-63:i, INPUT].to_numpy(), scaler)
        errors.append(np.max(np.abs(online.to_numpy() - offline.loc[[i], FEATURES].to_numpy())))
    print("rows", len(df), "symbols", df.symbol.nunique(), "ready", ready.sum(),
          "warmup", (~ready).sum(), "fit", scaler.n_samples_seen_,
          "windows", len(errors), "max_abs_error", max(errors))
    assert max(errors) <= 1e-12


if __name__ == "__main__":
    main()
