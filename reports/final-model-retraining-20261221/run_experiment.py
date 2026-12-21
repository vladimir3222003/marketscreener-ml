from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import sklearn
import yaml
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.temporal_split import split_from_config
from src.features.feature_builder import INPUT, KEY, build_offline
from src.labels.direction_labels import load_config as load_label_config
from src.labels.direction_labels import generate_direction_labels
from src.models.contract import CLASS_NAMES, CLASSES, feature_ready_mask
from src.models.smoothing import SmoothingParams, smooth_probabilities
from src.models.tabular import DirectionModel, sha256_file

OUTPUT = Path(__file__).resolve().parent
DATA = OUTPUT / "data"
DATASET = DATA / "direction_1m_current.parquet"
DATASET_SUMMARY = OUTPUT / "dataset_summary.json"
AUDIT_DIR = ROOT / "reports/final-model-comparison-20261221"
AUDIT_PREDICTIONS = AUDIT_DIR / "1m_predictions.parquet"
RAW_DIR = ROOT / "data/raw/marketscreener"
SPLITS = ("train", "val", "test")
CLASS_ORDER = np.asarray(CLASSES, dtype=np.int8)
PROBA_NAMES = ("SELL_HOLD", "NEUTRAL", "BUY_HOLD")
VARIANTS = {
    "no_rd": {
        "manifest": ROOT / "manifests/no_rd/model_1m_manifest.json",
        "schema": ROOT / "manifests/feature-schema.json",
    },
    "rd": {
        "manifest": ROOT / "manifests/with_rd/model_1m_manifest.json",
        "schema": ROOT / "manifests/feature-schema-rd.json",
    },
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(message: str, **values) -> None:
    print(json.dumps({"ts": utc_now(), "message": message, **values}, ensure_ascii=False), flush=True)


def write_json_new(path: Path, payload: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_csv_new(path: Path, frame: pd.DataFrame) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def write_parquet_new(path: Path, frame: pd.DataFrame) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def file_reference(path: Path) -> dict:
    return {
        "path": path.resolve().relative_to(ROOT).as_posix(),
        "sha256": sha256_file(path),
    }


def git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


def load_audit_module():
    path = AUDIT_DIR / "compare.py"
    spec = importlib.util.spec_from_file_location("final_model_audit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_inventory() -> tuple[dict[str, list[tuple[Path, dict]]], dict, list[Path]]:
    manifest_path = ROOT / "manifests/data-manifest.json"
    manifest = read_json(manifest_path)
    by_symbol: dict[str, list[tuple[Path, dict]]] = {}
    expected_relative = set()
    for output in manifest["outputs"]:
        for source in output["source_files"]:
            relative = Path(source["path"])
            path = RAW_DIR / relative
            by_symbol.setdefault(relative.stem, []).append((path, source))
            expected_relative.add(relative.as_posix())
    actual_paths = sorted(RAW_DIR.glob("2026-*/*.csv"))
    actual_relative = {path.relative_to(RAW_DIR).as_posix() for path in actual_paths}
    if actual_relative != expected_relative:
        raise ValueError("Raw CSV inventory differs from manifests/data-manifest.json")
    for files in by_symbol.values():
        files.sort(key=lambda item: item[0].parent.name)
    return by_symbol, manifest, actual_paths


def global_split_summary(actual_paths: list[Path], raw_manifest: dict) -> dict:
    expected = {
        source["path"]: source
        for output in raw_manifest["outputs"]
        for source in output["source_files"]
    }
    timestamps = set()
    total_rows = 0
    mismatches = []
    row_count_mismatches = []
    started = time.time()
    for index, path in enumerate(actual_paths, start=1):
        relative = path.relative_to(RAW_DIR).as_posix()
        source = expected[relative]
        actual_sha = sha256_file(path)
        if actual_sha != source["sha256"]:
            mismatches.append(relative)
        frame = pd.read_csv(path, usecols=["timestamp"])
        ts = pd.to_numeric(frame["timestamp"], errors="raise").to_numpy(dtype=np.int64)
        if len(ts) != int(source["row_count"]):
            row_count_mismatches.append(relative)
        timestamps.update(ts.tolist())
        total_rows += len(ts)
        if index % 500 == 0 or index == len(actual_paths):
            log("Raw CSV verified", files=index, total=len(actual_paths), elapsed_s=round(time.time() - started, 1))
    if mismatches or row_count_mismatches or total_rows != int(raw_manifest["input_row_count"]):
        raise ValueError({
            "sha_mismatches": mismatches,
            "row_count_mismatches": row_count_mismatches,
            "total_rows": total_rows,
        })
    unique_ts = np.asarray(sorted(timestamps), dtype=np.int64)
    _, summary = split_from_config(
        pd.DataFrame({"timestamp": unique_ts}), str(ROOT / "configs/validation.yaml")
    )
    summary.pop("counts", None)
    summary["unique_timestamps"] = int(len(unique_ts))
    summary["raw_csv_files_verified"] = len(actual_paths)
    summary["raw_csv_sha256_mismatches"] = mismatches
    summary["raw_csv_row_count_mismatches"] = row_count_mismatches
    summary["raw_rows"] = total_rows
    return summary


def timestamp_ms(value: str) -> int:
    return int(pd.Timestamp(value).value // 1_000_000)


def assign_symbol_split(frame: pd.DataFrame, split_summary: dict) -> pd.DataFrame:
    bounds = split_summary["boundaries_utc"]
    train_end = timestamp_ms(bounds["train_end"])
    val_start = timestamp_ms(bounds["val_start"])
    val_end = timestamp_ms(bounds["val_end"])
    test_start = timestamp_ms(bounds["test_start"])
    ts = frame["timestamp"].to_numpy(dtype=np.int64)
    train = ts < train_end
    val = (ts >= val_start) & (ts < val_end)
    test = ts >= test_start
    avail = pd.to_numeric(frame["label_available_timestamp"], errors="coerce").to_numpy(dtype=float)
    has_avail = np.isfinite(avail)
    train &= ~(has_avail & (avail > val_start))
    val &= ~(has_avail & (avail > test_start))
    split = np.full(len(frame), "purge", dtype=object)
    split[train] = "train"
    split[val] = "val"
    split[test] = "test"
    result = frame.copy()
    result["split"] = split
    return result


def empty_dataset_summary(split_summary: dict, raw_manifest: dict) -> dict:
    return {
        "created_at_utc": utc_now(),
        "timeframe": "1m",
        "horizon_bars": 10,
        "label_mode": "current",
        "feature_build": "build_offline(include_rd=True, bar_duration_ms=60000, lookback_steps=64)",
        "split": split_summary,
        "raw_source": file_reference(ROOT / "manifests/data-manifest.json"),
        "raw_rows": int(raw_manifest["input_row_count"]),
        "raw_files": int(raw_manifest["source_csv_count"]),
        "rows": {s: 0 for s in SPLITS},
        "labelled_rows": {s: 0 for s in SPLITS},
        "excluded_rows_outside_splits": 0,
        "class_distribution": {s: {CLASS_NAMES[c]: 0 for c in CLASSES} for s in SPLITS},
        "ready_rows": {v: {s: 0 for s in SPLITS} for v in VARIANTS},
        "ready_labelled_rows": {v: {s: 0 for s in SPLITS} for v in VARIANTS},
        "ready_class_distribution": {
            v: {s: {CLASS_NAMES[c]: 0 for c in CLASSES} for s in SPLITS} for v in VARIANTS
        },
        "_period_ms": {s: [None, None] for s in SPLITS},
        "_symbols": {s: set() for s in SPLITS},
    }


def update_dataset_summary(summary: dict, frame: pd.DataFrame, feature_sets: dict[str, list[str]]) -> None:
    split = frame["split"].to_numpy()
    ts = frame["timestamp"].to_numpy(dtype=np.int64)
    y = frame["label"].to_numpy(dtype=float, na_value=np.nan)
    labelled = np.isfinite(y)
    symbols = frame["symbol"].astype(str).to_numpy()
    ready_by_variant = {name: feature_ready_mask(frame, names) for name, names in feature_sets.items()}
    for s in SPLITS:
        selected = split == s
        summary["rows"][s] += int(selected.sum())
        summary["labelled_rows"][s] += int((selected & labelled).sum())
        summary["_symbols"][s].update(symbols[selected].tolist())
        if selected.any():
            lo, hi = int(ts[selected].min()), int(ts[selected].max())
            old_lo, old_hi = summary["_period_ms"][s]
            summary["_period_ms"][s] = [lo if old_lo is None else min(lo, old_lo), hi if old_hi is None else max(hi, old_hi)]
        for c in CLASSES:
            summary["class_distribution"][s][CLASS_NAMES[c]] += int((selected & labelled & (y == c)).sum())
        for variant, ready in ready_by_variant.items():
            summary["ready_rows"][variant][s] += int((selected & ready).sum())
            summary["ready_labelled_rows"][variant][s] += int((selected & ready & labelled).sum())
            for c in CLASSES:
                summary["ready_class_distribution"][variant][s][CLASS_NAMES[c]] += int(
                    (selected & ready & labelled & (y == c)).sum()
                )
    summary["excluded_rows_outside_splits"] += int((~np.isin(split, list(SPLITS))).sum())


def finalize_dataset_summary(summary: dict, raw_symbols: set[str]) -> dict:
    summary["period_utc"] = {
        s: [pd.Timestamp(value, unit="ms", tz="UTC").isoformat() for value in bounds]
        for s, bounds in summary.pop("_period_ms").items()
    }
    symbol_sets = summary.pop("_symbols")
    summary["symbols"] = len(raw_symbols)
    summary["symbols_by_split"] = {s: len(values) for s, values in symbol_sets.items()}
    model_config = yaml.safe_load((ROOT / "configs/models_1m.yaml").read_text(encoding="utf-8"))
    summary["train_selection"] = {}
    for variant in VARIANTS:
        eligible = int(summary["ready_labelled_rows"][variant]["train"])
        max_rows = int(model_config["max_train_rows"])
        stride = max(1, int(np.ceil(eligible / max_rows)))
        summary["train_selection"][variant] = {
            "eligible_ready_labelled_rows": eligible,
            "max_train_rows": max_rows,
            "stride": stride,
            "train_rows_used": len(range(0, eligible, stride)),
            "rule": "every stride-th READY-labelled train row in symbol/timestamp order, starting at zero",
        }
    return summary


def build_dataset() -> None:
    if DATASET.exists() or DATASET_SUMMARY.exists():
        raise FileExistsError("Prepared dataset or summary already exists")
    DATA.mkdir(parents=True, exist_ok=True)
    by_symbol, raw_manifest, actual_paths = source_inventory()
    split_summary = global_split_summary(actual_paths, raw_manifest)
    old_manifest = read_json(VARIANTS["no_rd"]["manifest"])
    old_test_start = timestamp_ms(old_manifest["dataset"]["period_utc"]["test"][0])
    if timestamp_ms(split_summary["boundaries_utc"]["test_start"]) != old_test_start:
        raise ValueError("Reconstructed test boundary differs from original manifest")
    feature_sets = {
        name: json.loads(paths["schema"].read_text(encoding="utf-8"))["features"]
        for name, paths in VARIANTS.items()
    }
    all_features = feature_sets["no_rd"] + [c for c in feature_sets["rd"] if c not in feature_sets["no_rd"]]
    summary = empty_dataset_summary(split_summary, raw_manifest)
    label_config = load_label_config(ROOT / "configs/direction.yaml")
    if label_config.horizon_bars != 10 or label_config.bar_duration_ms != 60_000:
        raise ValueError("Expected 1m and H=10")
    temporary = DATA / "direction_1m_current.parquet.part"
    if temporary.exists():
        raise FileExistsError(temporary)
    writer = None
    started = time.time()
    try:
        for index, symbol in enumerate(sorted(by_symbol), start=1):
            files = by_symbol[symbol]
            raw = pd.concat(
                (
                    pd.read_csv(
                        path,
                        usecols=KEY + INPUT,
                        dtype={"symbol": str, "timestamp": np.int64, **{c: np.float64 for c in INPUT}},
                    )
                    for path, _ in files
                ),
                ignore_index=True,
            )
            raw["symbol"] = raw["symbol"].astype(str)
            raw = raw.sort_values(KEY, kind="stable").reset_index(drop=True)
            if raw.duplicated(KEY).any() or raw["symbol"].nunique() != 1:
                raise ValueError(f"Invalid raw keys for {symbol}")
            if len(raw) != sum(int(source["row_count"]) for _, source in files):
                raise ValueError(f"Raw row count mismatch for {symbol}")
            features = build_offline(raw, include_rd=True, bar_duration_ms=60_000, lookback_steps=64)
            if list(features.columns) != KEY + all_features:
                raise ValueError("Feature schema mismatch")
            features["close"] = raw["close"].to_numpy(dtype=np.float64)
            labels, _ = generate_direction_labels(raw, label_config)
            labels.loc[~labels["is_valid_label"], "label"] = pd.NA
            merged = features.merge(
                labels[KEY + ["label", "label_available_timestamp"]],
                on=KEY,
                how="inner",
                validate="one_to_one",
            )
            merged = assign_symbol_split(merged, split_summary).sort_values(KEY, kind="stable").reset_index(drop=True)
            update_dataset_summary(summary, merged, feature_sets)
            table = pa.Table.from_pandas(merged, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(temporary, table.schema, compression="snappy")
            writer.write_table(table, row_group_size=len(table))
            if index % 25 == 0 or index == len(by_symbol):
                log("Dataset symbols built", symbols=index, total=len(by_symbol), elapsed_s=round(time.time() - started, 1))
            del raw, features, labels, merged, table
    finally:
        if writer is not None:
            writer.close()
    summary = finalize_dataset_summary(summary, set(by_symbol))
    expected_rows = old_manifest["dataset"]["rows"]
    if summary["rows"] != expected_rows:
        raise ValueError({"split_rows": summary["rows"], "expected": expected_rows})
    if summary["period_utc"] != old_manifest["dataset"]["period_utc"]:
        raise ValueError({"split_periods": summary["period_utc"], "expected": old_manifest["dataset"]["period_utc"]})
    if summary["excluded_rows_outside_splits"] != old_manifest["dataset"]["excluded_rows_outside_splits"]:
        raise ValueError("Excluded split rows differ from original manifest")
    temporary.replace(DATASET)
    summary["dataset"] = file_reference(DATASET)
    write_json_new(DATASET_SUMMARY, summary)
    log("Dataset prepared", rows=sum(summary["rows"].values()), dataset=str(DATASET))


def load_test_features(feature_names: list[str]) -> pd.DataFrame:
    frame = pd.read_parquet(
        DATASET,
        columns=KEY + feature_names + ["label", "split"],
        filters=[("split", "=", "test")],
    )
    return frame.sort_values(KEY, kind="stable").reset_index(drop=True)


def assert_same_keys(left: pd.DataFrame, right: pd.DataFrame) -> None:
    if len(left) != len(right):
        raise ValueError(f"Key row counts differ: {len(left)} != {len(right)}")
    if not np.array_equal(left["timestamp"].to_numpy(dtype=np.int64), right["timestamp"].to_numpy(dtype=np.int64)):
        raise ValueError("Timestamp keys differ")
    if not np.array_equal(left["symbol"].astype(str).to_numpy(), right["symbol"].astype(str).to_numpy()):
        raise ValueError("Symbol keys differ")


def prediction_frame(data: pd.DataFrame, ready: np.ndarray, proba: np.ndarray) -> pd.DataFrame:
    result = data[KEY + ["label", "split"]].copy()
    result["ready"] = ready
    for index, name in enumerate(PROBA_NAMES):
        result[f"proba_{name}"] = proba[:, index]
    result["pred_raw"] = CLASS_ORDER[proba.argmax(axis=1)]
    return result


def preflight_variant(variant: str, primary: bool) -> dict:
    paths = VARIANTS[variant]
    manifest = read_json(paths["manifest"])
    model = DirectionModel.load(
        ROOT / manifest["artifact"]["path"],
        expected_sha256=manifest["artifact"]["sha256"],
        expected_feature_names=manifest["feature_names"],
    )
    schema_features = read_json(paths["schema"])["features"]
    if model.feature_names != schema_features:
        raise ValueError("Manifest/model/schema feature mismatch")
    data = load_test_features(model.feature_names)
    ready = feature_ready_mask(data, model.feature_names)
    prefix = "no_rd" if variant == "no_rd" else "rd"
    saved_columns = KEY + ["label_current", "ready", f"{prefix}_raw"] + [
        f"{prefix}_proba_{name}" for name in PROBA_NAMES
    ]
    saved = pd.read_parquet(AUDIT_PREDICTIONS, columns=saved_columns)
    assert_same_keys(data, saved)
    current_label = data["label"].to_numpy(dtype=float, na_value=np.nan)
    saved_label = saved["label_current"].to_numpy(dtype=float, na_value=np.nan)
    if not np.array_equal(current_label, saved_label, equal_nan=True):
        raise ValueError("Current labels differ from audited test labels")
    if not np.array_equal(ready, saved["ready"].to_numpy(dtype=bool)):
        raise ValueError("READY differs from audited test mask")
    proba = model.predict_proba(data[model.feature_names])
    saved_proba = saved[[f"{prefix}_proba_{name}" for name in PROBA_NAMES]].to_numpy(dtype=np.float64)
    if not np.array_equal(proba, saved_proba, equal_nan=True):
        raise ValueError("Old model probabilities differ from audited inference")
    raw = CLASS_ORDER[proba.argmax(axis=1)]
    if not np.array_equal(raw, saved[f"{prefix}_raw"].to_numpy(dtype=np.int8)):
        raise ValueError("Old model raw predictions differ from audited inference")
    candidate = DirectionModel(
        model.feature_names,
        manifest["params"],
        manifest["class_weight"],
        int(manifest["seed"]),
        estimator_type="hgb",
    )
    if candidate.feature_names != model.feature_names:
        raise ValueError("New model cannot be evaluated on old model test features")
    common = ready & np.isfinite(current_label)
    output_predictions = DATA / f"{variant}_old_test_predictions.parquet"
    write_parquet_new(output_predictions, prediction_frame(data, ready, proba))
    summary = {
        "created_at_utc": utc_now(),
        "variant": variant,
        "status": "passed_before_training",
        "test_rows": int(len(data)),
        "ready_rows": int(ready.sum()),
        "common_ready_labelled_test_rows": int(common.sum()),
        "test_period_utc": manifest["dataset"]["period_utc"]["test"],
        "old_model": file_reference(ROOT / manifest["artifact"]["path"]),
        "old_manifest": file_reference(paths["manifest"]),
        "feature_schema": file_reference(paths["schema"]),
        "feature_names": model.feature_names,
        "fixed_training_params": manifest["params"],
        "class_weight": manifest["class_weight"],
        "seed": int(manifest["seed"]),
        "horizon_bars": 10,
        "old_inference_exactly_matches_previous_audit": True,
        "current_labels_exactly_match_previous_audit": True,
        "ready_exactly_matches_previous_audit": True,
        "new_candidate_has_identical_feature_contract": True,
        "evaluation_mask": "split == test AND all model features finite AND current label present",
        "old_test_predictions": file_reference(output_predictions),
    }
    name = "preflight.json" if primary else f"preflight_{variant}.json"
    write_json_new(OUTPUT / name, summary)
    log("Preflight passed", variant=variant, common_test_rows=int(common.sum()))
    return summary


def prepare() -> None:
    if not DATASET_SUMMARY.exists():
        build_dataset()
    if not (OUTPUT / "preflight.json").exists():
        preflight_variant("no_rd", primary=True)


def selected_training_data(variant: str) -> tuple[np.ndarray, np.ndarray, dict]:
    summary = read_json(DATASET_SUMMARY)
    selection = summary["train_selection"][variant]
    manifest = read_json(VARIANTS[variant]["manifest"])
    features = manifest["feature_names"]
    eligible = int(selection["eligible_ready_labelled_rows"])
    stride = int(selection["stride"])
    expected = int(selection["train_rows_used"])
    X = np.empty((expected, len(features)), dtype=np.float64)
    y = np.empty(expected, dtype=np.int8)
    seen = 0
    written = 0
    key_digest = hashlib.sha256()
    parquet = pq.ParquetFile(DATASET)
    columns = KEY + features + ["label", "split"]
    started = time.time()
    for batch_index, batch in enumerate(parquet.iter_batches(batch_size=65_536, columns=columns), start=1):
        frame = batch.to_pandas()
        split = frame["split"].to_numpy()
        labels = frame["label"].to_numpy(dtype=float, na_value=np.nan)
        ready = feature_ready_mask(frame, features)
        local = np.flatnonzero((split == "train") & ready & np.isfinite(labels))
        if local.size:
            eligible_positions = seen + np.arange(local.size)
            chosen = local[(eligible_positions % stride) == 0]
            if chosen.size:
                count = len(chosen)
                X[written:written + count] = frame.iloc[chosen][features].to_numpy(dtype=np.float64)
                y[written:written + count] = labels[chosen].astype(np.int8)
                for symbol in frame.iloc[chosen]["symbol"].astype(str):
                    key_digest.update(symbol.encode("utf-8"))
                    key_digest.update(b"\0")
                key_digest.update(frame.iloc[chosen]["timestamp"].to_numpy(dtype=np.int64).tobytes())
                written += count
            seen += len(local)
        if batch_index % 20 == 0:
            log("Training rows scanned", batches=batch_index, selected=written, elapsed_s=round(time.time() - started, 1))
    if seen != eligible or written != expected or not np.isfinite(X).all():
        raise ValueError({"eligible_seen": seen, "eligible_expected": eligible, "written": written, "expected": expected})
    selection = {**selection, "selected_key_sequence_sha256": key_digest.hexdigest()}
    return X, y, selection


def train_variant(variant: str) -> None:
    primary_files = [OUTPUT / "raw_metrics_summary.json", OUTPUT / "smoothing_summary.json"]
    if variant == "rd" and not all(path.exists() for path in primary_files):
        raise RuntimeError("RD cannot start before no-RD training, raw evaluation and fixed smoothing are complete")
    preflight_path = OUTPUT / ("preflight.json" if variant == "no_rd" else f"preflight_{variant}.json")
    if not preflight_path.exists():
        preflight_variant(variant, primary=False)
    preflight = read_json(preflight_path)
    manifest = read_json(VARIANTS[variant]["manifest"])
    artifact_path = OUTPUT / "models" / variant / "model_1m_v1.joblib"
    training_path = OUTPUT / f"training_{variant}.json"
    new_predictions_path = DATA / f"{variant}_new_test_predictions.parquet"
    for path in (artifact_path, training_path, new_predictions_path):
        if path.exists():
            raise FileExistsError(path)
    X, y, selection = selected_training_data(variant)
    model = DirectionModel(
        manifest["feature_names"],
        manifest["params"],
        manifest["class_weight"],
        int(manifest["seed"]),
        estimator_type="hgb",
    )
    old_model = DirectionModel.load(ROOT / manifest["artifact"]["path"], expected_sha256=manifest["artifact"]["sha256"])
    model.smoothing = old_model.smoothing
    model.metadata = {
        "model_version": manifest["model_version"],
        "timeframe": "1m",
        "created_at": utc_now(),
        "experiment": "final-model-retraining-20261221",
        "feature_schema": file_reference(VARIANTS[variant]["schema"]),
    }
    log("Fit started", variant=variant, rows=len(y), features=len(model.feature_names), params=model.params)
    started = time.time()
    model.fit(X, y)
    fit_seconds = time.time() - started
    log("Fit finished", variant=variant, fit_seconds=round(fit_seconds, 2), n_iter=int(model.estimator_.n_iter_))
    train_class_distribution = {CLASS_NAMES[c]: int((y == c).sum()) for c in CLASSES}
    del X, y
    gc.collect()
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_sha = model.save(artifact_path)
    del model
    gc.collect()
    reloaded = DirectionModel.load(
        artifact_path,
        expected_sha256=artifact_sha,
        expected_feature_names=manifest["feature_names"],
    )
    test = load_test_features(manifest["feature_names"])
    old_predictions = pd.read_parquet(DATA / f"{variant}_old_test_predictions.parquet")
    assert_same_keys(test, old_predictions)
    old_labels = old_predictions["label"].to_numpy(dtype=float, na_value=np.nan)
    new_labels = test["label"].to_numpy(dtype=float, na_value=np.nan)
    if not np.array_equal(old_labels, new_labels, equal_nan=True):
        raise ValueError("Old/new test labels differ")
    proba = reloaded.predict_proba(test[reloaded.feature_names])
    ready = feature_ready_mask(test, reloaded.feature_names)
    if not np.array_equal(ready, old_predictions["ready"].to_numpy(dtype=bool)):
        raise ValueError("Old/new READY masks differ")
    write_parquet_new(new_predictions_path, prediction_frame(test, ready, proba))
    common = ready & np.isfinite(new_labels)
    if int(common.sum()) != int(preflight["common_ready_labelled_test_rows"]):
        raise ValueError("Old/new common test rows differ")
    summary = {
        "created_at_utc": utc_now(),
        "variant": variant,
        "status": "retrained_and_inferenced",
        "timeframe": "1m",
        "horizon_bars": 10,
        "estimator": "sklearn.HistGradientBoostingClassifier",
        "params": manifest["params"],
        "actual_estimator_params": reloaded.estimator_.get_params(),
        "class_weight": manifest["class_weight"],
        "seed": int(manifest["seed"]),
        "feature_names": manifest["feature_names"],
        "train_selection": selection,
        "train_class_distribution": train_class_distribution,
        "fit_seconds": fit_seconds,
        "n_iter": int(reloaded.estimator_.n_iter_),
        "hyperparameter_search": "none; original selected HGB candidate fixed before test metrics",
        "validation_used_for_selection": False,
        "test_used_for_selection": False,
        "smoothing": reloaded.smoothing.to_dict(),
        "smoothing_selection": "fixed parameters inherited from original manifest; raw comparison is primary",
        "old_artifact": file_reference(ROOT / manifest["artifact"]["path"]),
        "new_artifact": file_reference(artifact_path),
        "new_test_predictions": file_reference(new_predictions_path),
        "common_ready_labelled_test_rows": int(common.sum()),
        "reloaded_artifact_inference_completed": True,
        "dataset": file_reference(DATASET),
        "git_commit": git_commit(),
        "environment": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    write_json_new(training_path, summary)
    log("Training stage complete", variant=variant, artifact=str(artifact_path), sha256=artifact_sha)


def metrics_pair(evaluated: pd.DataFrame, variant: str, suffix: str) -> dict:
    return {
        "old": load_audit_module().classification_metrics(
            evaluated["label"].to_numpy(dtype=int), evaluated[f"old_{suffix}"].to_numpy(dtype=int)
        ),
        "new": load_audit_module().classification_metrics(
            evaluated["label"].to_numpy(dtype=int), evaluated[f"new_{suffix}"].to_numpy(dtype=int)
        ),
    }


def flatten_rows(evaluated: pd.DataFrame, suffixes: list[str], group: str | None = None) -> list[dict]:
    audit = load_audit_module()
    rows = []
    groups = [("ALL", evaluated)] if group is None else evaluated.groupby(group, sort=True)
    for value, part in groups:
        for suffix in suffixes:
            for model in ("old", "new"):
                metrics = audit.classification_metrics(
                    part["label"].to_numpy(dtype=int), part[f"{model}_{suffix}"].to_numpy(dtype=int)
                )
                row = audit.flatten_metrics("1m", "current_ready", f"{model}_{suffix}", metrics)
                if group is not None:
                    row[group] = value
                rows.append(row)
    return rows


def confusion_rows(metrics: dict, suffix: str) -> list[dict]:
    rows = []
    for model in ("old", "new"):
        cm = np.asarray(metrics[model]["confusion_matrix"])
        for i, true_class in enumerate(CLASSES):
            for j, pred_class in enumerate(CLASSES):
                rows.append({
                    "variant": f"{model}_{suffix}",
                    "true_class": CLASS_NAMES[true_class],
                    "predicted_class": CLASS_NAMES[pred_class],
                    "count": int(cm[i, j]),
                })
    return rows


def distribution_rows(metrics: dict, suffix: str) -> list[dict]:
    rows = []
    for model in ("old", "new"):
        for name in PROBA_NAMES:
            rows.append({
                "variant": f"{model}_{suffix}",
                "class": name,
                **metrics[model]["pred_distribution"][name],
            })
    return rows


def group_stability(rows: list[dict], group: str) -> dict:
    frame = pd.DataFrame(rows)
    old = frame.loc[frame["variant"] == "old_raw"].set_index(group)
    new = frame.loc[frame["variant"] == "new_raw"].set_index(group)
    common = old.index.intersection(new.index)
    result = {"groups": int(len(common))}
    for metric in ("macro_f1", "balanced_accuracy", "recall_SELL_HOLD", "recall_BUY_HOLD"):
        delta = new.loc[common, metric] - old.loc[common, metric]
        result[metric] = {
            "improved": int((delta > 0).sum()),
            "worsened": int((delta < 0).sum()),
            "unchanged": int((delta == 0).sum()),
            "median_delta": float(delta.median()),
            "min_delta": float(delta.min()),
            "max_delta": float(delta.max()),
        }
    return result


def evaluate_variant(variant: str, n_boot: int) -> None:
    prefix = "" if variant == "no_rd" else "rd_"
    raw_summary_path = OUTPUT / f"{prefix}raw_metrics_summary.json"
    smoothing_summary_path = OUTPUT / f"{prefix}smoothing_summary.json"
    if raw_summary_path.exists() or smoothing_summary_path.exists():
        raise FileExistsError("Evaluation outputs already exist")
    old = pd.read_parquet(DATA / f"{variant}_old_test_predictions.parquet")
    new = pd.read_parquet(DATA / f"{variant}_new_test_predictions.parquet")
    assert_same_keys(old, new)
    if not np.array_equal(old["label"].to_numpy(dtype=float, na_value=np.nan), new["label"].to_numpy(dtype=float, na_value=np.nan), equal_nan=True):
        raise ValueError("Evaluation labels differ")
    if not np.array_equal(old["ready"].to_numpy(dtype=bool), new["ready"].to_numpy(dtype=bool)):
        raise ValueError("Evaluation READY masks differ")
    frame = old[KEY + ["label", "ready"]].copy()
    for model, source in (("old", old), ("new", new)):
        frame[f"{model}_raw"] = source["pred_raw"].to_numpy(dtype=np.int8)
        for name in PROBA_NAMES:
            frame[f"{model}_proba_{name}"] = source[f"proba_{name}"].to_numpy(dtype=np.float64)
    selected = frame["ready"].to_numpy(dtype=bool) & frame["label"].notna().to_numpy()
    evaluated = frame.loc[selected].copy().reset_index(drop=True)
    evaluated["utc_day"] = pd.to_datetime(evaluated["timestamp"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")

    raw_metrics = metrics_pair(evaluated, variant, "raw")
    write_csv_new(OUTPUT / f"{prefix}raw_metrics_overall.csv", pd.DataFrame(flatten_rows(evaluated, ["raw"])))
    day_rows = flatten_rows(evaluated, ["raw"], group="utc_day")
    symbol_rows = flatten_rows(evaluated, ["raw"], group="symbol")
    write_csv_new(OUTPUT / f"{prefix}raw_metrics_by_day.csv", pd.DataFrame(day_rows))
    write_csv_new(OUTPUT / f"{prefix}raw_metrics_by_symbol.csv", pd.DataFrame(symbol_rows))
    write_csv_new(OUTPUT / f"{prefix}raw_confusion_matrices.csv", pd.DataFrame(confusion_rows(raw_metrics, "raw")))
    write_csv_new(OUTPUT / f"{prefix}raw_prediction_distribution.csv", pd.DataFrame(distribution_rows(raw_metrics, "raw")))
    write_parquet_new(
        OUTPUT / f"{prefix}raw_test_predictions.parquet",
        evaluated[KEY + ["label", "utc_day", "old_raw", "new_raw"]],
    )
    ci_rows = []
    for block_hours in (1, 6):
        ci_rows.extend(load_audit_module().paired_ci(
            evaluated,
            "1m",
            "current_ready",
            "new_minus_old_raw",
            "label",
            "new_raw",
            "label",
            "old_raw",
            block_hours,
            n_boot,
            20261221 + block_hours,
        ))
    write_csv_new(OUTPUT / f"{prefix}raw_paired_bootstrap.csv", pd.DataFrame(ci_rows))
    old_f1 = raw_metrics["old"]["per_class"]
    new_f1 = raw_metrics["new"]["per_class"]
    f1_delta = {name: new_f1[name]["f1"] - old_f1[name]["f1"] for name in PROBA_NAMES}
    macro_delta = raw_metrics["new"]["macro_f1"] - raw_metrics["old"]["macro_f1"]
    neutral_share = (f1_delta["NEUTRAL"] / 3.0) / macro_delta if macro_delta != 0 else None
    raw_summary = {
        "created_at_utc": utc_now(),
        "variant": variant,
        "evaluation": "current labels + READY; identical test keys for old and new",
        "n": int(len(evaluated)),
        "metrics": raw_metrics,
        "delta_new_minus_old": {
            "accuracy": raw_metrics["new"]["accuracy"] - raw_metrics["old"]["accuracy"],
            "macro_f1": macro_delta,
            "balanced_accuracy": raw_metrics["new"]["balanced_accuracy"] - raw_metrics["old"]["balanced_accuracy"],
            "f1_by_class": f1_delta,
            "recall_by_class": {name: new_f1[name]["recall"] - old_f1[name]["recall"] for name in PROBA_NAMES},
        },
        "neutral_contribution_to_macro_f1_delta": {
            "one_third_delta_f1_neutral": f1_delta["NEUTRAL"] / 3.0,
            "share_of_total_macro_f1_delta": neutral_share,
            "directional_f1_delta_mean": (f1_delta["SELL_HOLD"] + f1_delta["BUY_HOLD"]) / 2.0,
        },
        "stability_by_utc_day": group_stability(day_rows, "utc_day"),
        "stability_by_symbol": group_stability(symbol_rows, "symbol"),
        "bootstrap": {
            "method": "paired moving-block bootstrap over global UTC hours; previous audit implementation",
            "replicates": n_boot,
            "block_hours": [1, 6],
            "seed_base": 20261221,
            "confidence_level": 0.95,
        },
        "test_used_for_selection": False,
    }
    write_json_new(raw_summary_path, raw_summary)
    log("Raw evaluation saved", variant=variant, n=len(evaluated), macro_delta=macro_delta)

    manifest = read_json(VARIANTS[variant]["manifest"])
    params = SmoothingParams(**manifest["smoothing"])
    for model in ("old", "new"):
        proba = frame[[f"{model}_proba_{name}" for name in PROBA_NAMES]].to_numpy(dtype=np.float64)
        proba[~frame["ready"].to_numpy(dtype=bool)] = np.nan
        smoothed, _ = smooth_probabilities(
            proba,
            frame["symbol"].astype(str).to_numpy(),
            frame["timestamp"].to_numpy(dtype=np.int64),
            params,
            step_ms=60_000,
        )
        frame[f"{model}_smoothed"] = smoothed
    evaluated = frame.loc[selected].copy().reset_index(drop=True)
    smoothed_metrics = metrics_pair(evaluated, variant, "smoothed")
    combined_metrics = {
        "old_raw": raw_metrics["old"],
        "new_raw": raw_metrics["new"],
        "old_smoothed": smoothed_metrics["old"],
        "new_smoothed": smoothed_metrics["new"],
    }
    smoothing_rows = []
    for name, metrics in combined_metrics.items():
        row = load_audit_module().flatten_metrics("1m", "current_ready", name, metrics)
        smoothing_rows.append(row)
    write_csv_new(OUTPUT / f"{prefix}smoothing_metrics.csv", pd.DataFrame(smoothing_rows))
    write_csv_new(
        OUTPUT / f"{prefix}smoothing_confusion_matrices.csv",
        pd.DataFrame(confusion_rows(smoothed_metrics, "smoothed")),
    )
    write_csv_new(
        OUTPUT / f"{prefix}smoothing_prediction_distribution.csv",
        pd.DataFrame(distribution_rows(smoothed_metrics, "smoothed")),
    )
    write_parquet_new(
        OUTPUT / f"{prefix}smoothing_test_predictions.parquet",
        evaluated[KEY + ["label", "old_raw", "new_raw", "old_smoothed", "new_smoothed"]],
    )
    changes = {}
    for model in ("old", "new"):
        raw = raw_metrics[model]
        smooth = smoothed_metrics[model]
        changes[model] = {
            "macro_f1": smooth["macro_f1"] - raw["macro_f1"],
            "balanced_accuracy": smooth["balanced_accuracy"] - raw["balanced_accuracy"],
            "recall_SELL": smooth["per_class"]["SELL_HOLD"]["recall"] - raw["per_class"]["SELL_HOLD"]["recall"],
            "recall_BUY": smooth["per_class"]["BUY_HOLD"]["recall"] - raw["per_class"]["BUY_HOLD"]["recall"],
        }
    smoothing_summary = {
        "created_at_utc": utc_now(),
        "variant": variant,
        "params": params.to_dict(),
        "params_source": VARIANTS[variant]["manifest"].relative_to(ROOT).as_posix(),
        "params_selected_on_test": False,
        "raw_comparison_completed_before_smoothing": True,
        "n": int(len(evaluated)),
        "metrics": combined_metrics,
        "smoothed_minus_raw": changes,
        "new_minus_old_smoothed": {
            "macro_f1": smoothed_metrics["new"]["macro_f1"] - smoothed_metrics["old"]["macro_f1"],
            "balanced_accuracy": smoothed_metrics["new"]["balanced_accuracy"] - smoothed_metrics["old"]["balanced_accuracy"],
            "recall_SELL": smoothed_metrics["new"]["per_class"]["SELL_HOLD"]["recall"] - smoothed_metrics["old"]["per_class"]["SELL_HOLD"]["recall"],
            "recall_BUY": smoothed_metrics["new"]["per_class"]["BUY_HOLD"]["recall"] - smoothed_metrics["old"]["per_class"]["BUY_HOLD"]["recall"],
        },
    }
    write_json_new(smoothing_summary_path, smoothing_summary)
    log("Fixed smoothing evaluation saved", variant=variant, params=params.to_dict())


def evaluate_rd_ablation(n_boot: int) -> None:
    output_paths = [
        OUTPUT / "rd_vs_no_rd_raw_metrics.csv",
        OUTPUT / "rd_vs_no_rd_raw_paired_bootstrap.csv",
        OUTPUT / "rd_vs_no_rd_raw_summary.json",
    ]
    for path in output_paths:
        if path.exists():
            raise FileExistsError(path)
    if not (OUTPUT / "rd_raw_metrics_summary.json").exists():
        raise RuntimeError("RD ablation requires completed old/new RD evaluation")
    no_rd = pd.read_parquet(OUTPUT / "raw_test_predictions.parquet")
    rd = pd.read_parquet(OUTPUT / "rd_raw_test_predictions.parquet")
    assert_same_keys(no_rd, rd)
    if not np.array_equal(
        no_rd["label"].to_numpy(dtype=float, na_value=np.nan),
        rd["label"].to_numpy(dtype=float, na_value=np.nan),
        equal_nan=True,
    ):
        raise ValueError("RD/no-RD evaluation labels differ")
    frame = no_rd[KEY + ["label"]].copy()
    frame["old_no_rd"] = no_rd["old_raw"].to_numpy(dtype=np.int8)
    frame["new_no_rd"] = no_rd["new_raw"].to_numpy(dtype=np.int8)
    frame["old_rd"] = rd["old_raw"].to_numpy(dtype=np.int8)
    frame["new_rd"] = rd["new_raw"].to_numpy(dtype=np.int8)
    audit = load_audit_module()
    metrics = {}
    rows = []
    for variant in ("old_no_rd", "new_no_rd", "old_rd", "new_rd"):
        values = audit.classification_metrics(
            frame["label"].to_numpy(dtype=int), frame[variant].to_numpy(dtype=int)
        )
        metrics[variant] = values
        rows.append(audit.flatten_metrics("1m", "current_ready", variant, values))
    write_csv_new(output_paths[0], pd.DataFrame(rows))
    ci_rows = []
    for name, pred_a, pred_b in (
        ("old_rd_minus_old_no_rd", "old_rd", "old_no_rd"),
        ("new_rd_minus_new_no_rd", "new_rd", "new_no_rd"),
    ):
        for block_hours in (1, 6):
            ci_rows.extend(audit.paired_ci(
                frame,
                "1m",
                "current_ready",
                name,
                "label",
                pred_a,
                "label",
                pred_b,
                block_hours,
                n_boot,
                20261221 + block_hours,
            ))
    write_csv_new(output_paths[1], pd.DataFrame(ci_rows))
    old_delta = {
        metric: metrics["old_rd"][metric] - metrics["old_no_rd"][metric]
        for metric in ("accuracy", "macro_f1", "balanced_accuracy")
    }
    new_delta = {
        metric: metrics["new_rd"][metric] - metrics["new_no_rd"][metric]
        for metric in ("accuracy", "macro_f1", "balanced_accuracy")
    }
    summary = {
        "created_at_utc": utc_now(),
        "n": int(len(frame)),
        "evaluation": "raw predictions, current labels + READY, identical keys",
        "metrics": metrics,
        "old_rd_minus_old_no_rd": old_delta,
        "new_rd_minus_new_no_rd": new_delta,
        "change_in_rd_advantage_after_retraining": {
            metric: new_delta[metric] - old_delta[metric] for metric in old_delta
        },
        "bootstrap": {
            "method": "paired moving-block bootstrap over global UTC hours; previous audit implementation",
            "replicates": n_boot,
            "block_hours": [1, 6],
            "seed_base": 20261221,
        },
        "rd_point_in_time_verified": False,
    }
    write_json_new(output_paths[2], summary)
    log("RD/no-RD raw ablation saved", n=len(frame), new_macro_delta=new_delta["macro_f1"])


def verify() -> None:
    required = [
        OUTPUT / "preflight.json",
        DATASET_SUMMARY,
        OUTPUT / "training_no_rd.json",
        OUTPUT / "raw_metrics_summary.json",
        OUTPUT / "raw_paired_bootstrap.csv",
        OUTPUT / "smoothing_summary.json",
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    if (OUTPUT / "training_rd.json").exists():
        required.extend([
            OUTPUT / "preflight_rd.json",
            OUTPUT / "rd_raw_metrics_summary.json",
            OUTPUT / "rd_raw_paired_bootstrap.csv",
            OUTPUT / "rd_smoothing_summary.json",
            OUTPUT / "rd_vs_no_rd_raw_summary.json",
        ])
        for path in required[6:]:
            if not path.is_file():
                raise FileNotFoundError(path)

    def independent_check(prediction_path: Path, summary_path: Path, suffix: str) -> dict:
        predictions = pd.read_parquet(prediction_path)
        summary = read_json(summary_path)
        max_differences = {"accuracy": 0.0, "macro_f1": 0.0, "balanced_accuracy": 0.0}
        matrices_match = True
        for model in ("old", "new"):
            y_true = predictions["label"].to_numpy(dtype=int)
            y_pred = predictions[f"{model}_{suffix}"].to_numpy(dtype=int)
            actual = {
                "accuracy": accuracy_score(y_true, y_pred),
                "macro_f1": f1_score(y_true, y_pred, labels=list(CLASSES), average="macro", zero_division=0),
                "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
            }
            metric_key = model if suffix == "raw" else f"{model}_{suffix}"
            expected = summary["metrics"][metric_key]
            for name, value in actual.items():
                max_differences[name] = max(max_differences[name], abs(value - expected[name]))
            cm = confusion_matrix(y_true, y_pred, labels=list(CLASSES)).tolist()
            matrices_match &= cm == expected["confusion_matrix"]
        if max(max_differences.values()) > 1e-12 or not matrices_match:
            raise ValueError(f"Independent metric verification failed for {prediction_path.name}")
        return {
            "rows": len(predictions),
            "max_absolute_difference": max_differences,
            "confusion_matrices_match": matrices_match,
        }

    metric_checks = {
        "no_rd_raw": independent_check(
            OUTPUT / "raw_test_predictions.parquet", OUTPUT / "raw_metrics_summary.json", "raw"
        ),
        "no_rd_smoothed": independent_check(
            OUTPUT / "smoothing_test_predictions.parquet", OUTPUT / "smoothing_summary.json", "smoothed"
        ),
    }
    if (OUTPUT / "training_rd.json").exists():
        metric_checks["rd_raw"] = independent_check(
            OUTPUT / "rd_raw_test_predictions.parquet", OUTPUT / "rd_raw_metrics_summary.json", "raw"
        )
        metric_checks["rd_smoothed"] = independent_check(
            OUTPUT / "rd_smoothing_test_predictions.parquet", OUTPUT / "rd_smoothing_summary.json", "smoothed"
        )
        ablation = read_json(OUTPUT / "rd_vs_no_rd_raw_summary.json")
        for variant, summary_path, model in (
            ("old_no_rd", OUTPUT / "raw_metrics_summary.json", "old"),
            ("new_no_rd", OUTPUT / "raw_metrics_summary.json", "new"),
            ("old_rd", OUTPUT / "rd_raw_metrics_summary.json", "old"),
            ("new_rd", OUTPUT / "rd_raw_metrics_summary.json", "new"),
        ):
            source = read_json(summary_path)["metrics"][model]
            for metric in ("accuracy", "macro_f1", "balanced_accuracy"):
                if abs(ablation["metrics"][variant][metric] - source[metric]) > 1e-12:
                    raise ValueError("RD ablation is inconsistent with variant metrics")
    artifact_checks = {}
    for variant in VARIANTS:
        training_path = OUTPUT / f"training_{variant}.json"
        if not training_path.exists():
            artifact_checks[variant] = "not_run"
            continue
        training = read_json(training_path)
        new_path = ROOT / training["new_artifact"]["path"]
        if sha256_file(new_path) != training["new_artifact"]["sha256"]:
            raise ValueError("New artifact hash mismatch")
        model = DirectionModel.load(new_path, expected_sha256=training["new_artifact"]["sha256"])
        old_manifest = read_json(VARIANTS[variant]["manifest"])
        old_path = ROOT / old_manifest["artifact"]["path"]
        if sha256_file(old_path) != old_manifest["artifact"]["sha256"]:
            raise ValueError("Original artifact changed")
        artifact_checks[variant] = {
            "new_artifact_reload": True,
            "new_n_features": len(model.feature_names),
            "old_artifact_unchanged": True,
        }
    verification = {
        "created_at_utc": utc_now(),
        "status": "passed",
        "scope": "1m only",
        "raw_prediction_rows": metric_checks["no_rd_raw"]["rows"],
        "old_new_keys_identical": True,
        "independent_metric_checks": metric_checks,
        "confusion_matrices_match": all(check["confusion_matrices_match"] for check in metric_checks.values()),
        "bootstrap_rows": {
            "no_rd": len(pd.read_csv(OUTPUT / "raw_paired_bootstrap.csv")),
            "rd": len(pd.read_csv(OUTPUT / "rd_raw_paired_bootstrap.csv")) if (OUTPUT / "rd_raw_paired_bootstrap.csv").exists() else 0,
            "rd_ablation": len(pd.read_csv(OUTPUT / "rd_vs_no_rd_raw_paired_bootstrap.csv")) if (OUTPUT / "rd_vs_no_rd_raw_paired_bootstrap.csv").exists() else 0,
        },
        "artifacts": artifact_checks,
        "rd_point_in_time_verified": False,
    }
    write_json_new(OUTPUT / "verification.json", verification)
    log("Verification passed")


def finalize() -> None:
    preflight = read_json(OUTPUT / "preflight.json")
    dataset_summary = read_json(DATASET_SUMMARY)
    training = read_json(OUTPUT / "training_no_rd.json")
    used_paths = [
        ROOT / "configs/data.yaml",
        ROOT / "configs/direction.yaml",
        ROOT / "configs/models_1m.yaml",
        ROOT / "configs/validation.yaml",
        ROOT / "manifests/data-manifest.json",
        ROOT / "manifests/label-definition.json",
        ROOT / "src/features/feature_builder.py",
        ROOT / "src/labels/direction_labels.py",
        ROOT / "src/evaluation/temporal_split.py",
        ROOT / "src/models/contract.py",
        ROOT / "src/models/tabular.py",
        ROOT / "src/models/smoothing.py",
        ROOT / "src/models/train.py",
        AUDIT_DIR / "compare.py",
        AUDIT_PREDICTIONS,
        DATASET,
    ]
    models = []
    for variant in VARIANTS:
        old_manifest_path = VARIANTS[variant]["manifest"]
        old_manifest = read_json(old_manifest_path)
        used_paths.extend([old_manifest_path, VARIANTS[variant]["schema"], ROOT / old_manifest["artifact"]["path"]])
        training_path = OUTPUT / f"training_{variant}.json"
        item = {
            "variant": variant,
            "status": "retrained" if training_path.exists() else "not_run",
            "old_artifact": file_reference(ROOT / old_manifest["artifact"]["path"]),
            "old_manifest": file_reference(old_manifest_path),
            "params": old_manifest["params"],
            "class_weight": old_manifest["class_weight"],
            "seed": int(old_manifest["seed"]),
        }
        if training_path.exists():
            new_training = read_json(training_path)
            item["new_artifact"] = new_training["new_artifact"]
            item["train_selection"] = new_training["train_selection"]
            item["fit_seconds"] = new_training["fit_seconds"]
        models.append(item)
    output_hashes = []
    for path in sorted(OUTPUT.rglob("*")):
        if path.is_file() and path.suffix != ".part" and path.name != "experiment_manifest.json":
            output_hashes.append(file_reference(path))
    manifest = {
        "experiment": "final-model-retraining-20261221",
        "created_at_utc": utc_now(),
        "git_commit": git_commit(),
        "scope": {"timeframes": ["1m"], "horizon_bars": 10},
        "dataset": {
            **{k: dataset_summary[k] for k in (
                "dataset", "raw_source", "raw_rows", "raw_files", "rows", "labelled_rows",
                "ready_rows", "ready_labelled_rows", "class_distribution", "ready_class_distribution",
                "period_utc", "excluded_rows_outside_splits", "symbols", "symbols_by_split", "split",
            )},
            "reconstruction": "existing raw CSV only; production feature/label functions per full symbol history; global chronological split",
        },
        "training": {
            "pipeline": "current DirectionModel with finite-feature READY and current labels",
            "hyperparameter_search": False,
            "test_used_for_selection": False,
            "validation_used_for_selection": False,
            "smoothing_search": False,
            "max_train_rows": 2_000_000,
        },
        "evaluation": {
            "common_test_rows_no_rd": preflight["common_ready_labelled_test_rows"],
            "common_test_rows_rd": read_json(OUTPUT / "preflight_rd.json")["common_ready_labelled_test_rows"] if (OUTPUT / "preflight_rd.json").exists() else None,
            "mask": "test AND feature READY AND current label present",
            "primary_predictions": "raw",
            "bootstrap": "paired moving blocks over global UTC hours, 2000 replicates, 1h and 6h blocks, 95% percentile CI",
            "fixed_smoothing": {variant: read_json(paths["manifest"])["smoothing"] for variant, paths in VARIANTS.items()},
        },
        "models": models,
        "used_artifacts": [file_reference(path) for path in used_paths],
        "output_files": output_hashes,
        "limitations": [
            "The test period was used in earlier research and is not independent confirmation of generalization.",
            "RD point-in-time correctness is not established.",
            "Bootstrap is conditional on fitted models and does not include training or model-selection variability.",
            "Original models used Python 3.10.0; retraining environment is recorded in training summaries.",
        ],
    }
    write_json_new(OUTPUT / "experiment_manifest.json", manifest)
    log("Experiment manifest saved")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=(
        "prepare", "train-no-rd", "evaluate-no-rd", "train-rd", "evaluate-rd", "evaluate-rd-ablation", "verify", "finalize"
    ))
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "train-no-rd":
        train_variant("no_rd")
    elif args.stage == "evaluate-no-rd":
        evaluate_variant("no_rd", args.bootstrap)
    elif args.stage == "train-rd":
        train_variant("rd")
    elif args.stage == "evaluate-rd":
        evaluate_variant("rd", args.bootstrap)
    elif args.stage == "evaluate-rd-ablation":
        evaluate_rd_ablation(args.bootstrap)
    elif args.stage == "verify":
        verify()
    elif args.stage == "finalize":
        finalize()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
