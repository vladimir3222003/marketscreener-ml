"""python -m src.features.cli --help"""
import argparse
from pathlib import Path
import json

import joblib
import pandas as pd

from .feature_builder import KEY, INPUT, VERSION, FEATURES, build_offline, fit_scaler, transform


def main():
    parser = argparse.ArgumentParser(description="T-07 / direction-state 1m")
    parser.add_argument("--input", required=True, help="Canonical parquet with split and optional label")
    parser.add_argument("--with-label", action="store_true", help="Pass through T-06 label")
    parser.add_argument("--out", type=Path, default=Path("artifacts/t07"))
    parser.add_argument("--schema", type=Path, default=Path("manifests/feature-schema.json"))
    args = parser.parse_args()
    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    if (schema["version"], schema["features"], schema["featureColumns"]) != (VERSION, FEATURES, INPUT):
        parser.error("Schema mismatch")
    meta = ["split"] + (["label"] if args.with_label else [])
    data = pd.read_parquet(args.input, columns=KEY + INPUT + meta)
    periods = []
    for split in ("train", "val", "test"):
        times = data.loc[data.split.eq(split), "timestamp"]
        if not times.empty:
            periods.append((times.min(), times.max()))
    if any(a[1] >= b[0] for a, b in zip(periods, periods[1:])):
        parser.error("Overlapping or reversed splits")
    raw = build_offline(data).merge(data[KEY + ["close"] + meta], on=KEY, validate="1:1")
    scaler = fit_scaler(raw)
    output = transform(raw, scaler)
    args.out.mkdir(parents=True, exist_ok=True)
    output.to_parquet(args.out / "direction_1m_dataset.parquet", index=False)
    joblib.dump(scaler, args.out / "scaler_1m.joblib")
    print("rows", len(output), "warmup", output[FEATURES[0]].isna().sum(),
          "ready_train", scaler.n_samples_seen_)


if __name__ == "__main__":
    main()
