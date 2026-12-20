"""One-day smoke test. Never exports the temporary scaler."""
import sys
import pandas as pd
import numpy as np

from .feature_builder import (
    INPUT,
    KEY,
    build_offline,
    build_online,
    fit_scaler,
    get_feature_names,
    transform,
)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m src.features.check_day <path_to_canonical_parquet>")

    df = pd.read_parquet(sys.argv[1], columns=KEY + INPUT).sort_values(KEY).reset_index(drop=True)

    for use_rd in (False, True):
        feature_names = get_feature_names(include_rd=use_rd)
        raw = build_offline(df, include_rd=use_rd)
        ready = raw[feature_names].notna().all(axis=1)

        # First 12 hours for temporary scaling only. No labels or model evaluation.
        split = np.where(raw.timestamp < raw.timestamp.min() + 720 * 60000, "train", "probe")
        scaler = fit_scaler(raw.assign(split=split), include_rd=use_rd)
        offline = transform(raw, scaler)

        last = raw[ready & (split == "probe")].groupby("symbol", sort=False).tail(1)
        errors = []
        for i in last.index:
            online = build_online(df.loc[i - 63 : i, INPUT].to_numpy(), scaler)
            err = np.max(np.abs(online.to_numpy() - offline.loc[[i], feature_names].to_numpy()))
            errors.append(float(err))

        if not errors:
            raise ValueError("No READY windows in probe period")
        max_err = max(errors)
        print(
            f"[include_rd={use_rd}] features={len(feature_names)} rows={len(df)} "
            f"symbols={df.symbol.nunique()} ready={int(ready.sum())} "
            f"warmup={int((~ready).sum())} fit={scaler.n_samples_seen_} "
            f"windows={len(errors)} max_abs_error={max_err:.3e}"
        )
        assert max_err <= 1e-12, f"Offline/online parity mismatch for include_rd={use_rd}: {max_err}"


if __name__ == "__main__":
    main()
