from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.diagnose_smoothing import historical_deadband, load_test_data
from src.data.aggregation import aggregate_from_config
from src.features.feature_builder import INPUT, KEY, build_offline
from src.labels.direction_labels import DirectionLabelConfig, generate_direction_labels
import src.labels.direction_labels as direction_labels
from src.models.contract import CLASS_NAMES, CLASSES, feature_ready_mask
from src.models.smoothing import SmoothingParams, smooth_probabilities
from src.models.tabular import DirectionModel, sha256_file
from src.config import load_yaml

OUTPUT_DIR = PROJECT_ROOT / "reports/final-model-comparison-20261221"
LABEL_COLUMNS = ("label_current", "label_historical")
CLASS_ORDER = (-1, 0, 1)


def write_json_new(path: Path, payload: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv_new(path: Path, frame: pd.DataFrame) -> None:
    if path.exists():
        raise FileExistsError(path)
    frame.to_csv(path, index=False)


def write_parquet_new(path: Path, frame: pd.DataFrame) -> None:
    if path.exists():
        raise FileExistsError(path)
    frame.to_parquet(path, index=False)


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=list(CLASS_ORDER)).astype(np.int64)


def metrics_from_cm(cm: np.ndarray) -> dict:
    cm = np.asarray(cm, dtype=np.int64)
    n = int(cm.sum())
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    predicted = cm.sum(axis=0).astype(float)
    precision = np.divide(tp, predicted, out=np.zeros(3), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros(3), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(3), where=(precision + recall) > 0)
    per_class = {}
    for i, cls in enumerate(CLASS_ORDER):
        name = CLASS_NAMES[cls]
        per_class[name] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
    pred_distribution = {
        CLASS_NAMES[cls]: {
            "count": int(predicted[i]),
            "share": float(predicted[i] / n) if n else 0.0,
        }
        for i, cls in enumerate(CLASS_ORDER)
    }
    return {
        "n": n,
        "accuracy": float(tp.sum() / n) if n else 0.0,
        "macro_f1": float(f1.mean()),
        "balanced_accuracy": float(recall.mean()),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "pred_distribution": pred_distribution,
    }


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return metrics_from_cm(confusion(y_true, y_pred))


def flatten_metrics(timeframe: str, evaluation: str, variant: str, metrics: dict) -> dict:
    row = {
        "timeframe": timeframe,
        "evaluation": evaluation,
        "variant": variant,
        "n": metrics["n"],
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "confusion_matrix_json": json.dumps(metrics["confusion_matrix"], separators=(",", ":")),
    }
    for name in ("SELL_HOLD", "NEUTRAL", "BUY_HOLD"):
        values = metrics["per_class"][name]
        for metric in ("precision", "recall", "f1"):
            row[f"{metric}_{name}"] = values[metric]
        row[f"support_{name}"] = values["support"]
        row[f"pred_count_{name}"] = metrics["pred_distribution"][name]["count"]
        row[f"pred_share_{name}"] = metrics["pred_distribution"][name]["share"]
    return row


def evaluate(frame: pd.DataFrame, label: str, pred: str) -> dict:
    return classification_metrics(frame[label].to_numpy(dtype=int), frame[pred].to_numpy(dtype=int))


def selected_mask(frame: pd.DataFrame, label: str, mask: str) -> np.ndarray:
    result = frame[label].notna().to_numpy()
    if mask == "ready":
        result &= frame["ready"].to_numpy(dtype=bool)
    elif mask != "all":
        raise ValueError(mask)
    return result


def evaluation_name(label: str, mask: str) -> str:
    return f"{label.replace('label_', '')}_{'ready' if mask == 'ready' else 'all_labelled'}"


def collect_overall(frame: pd.DataFrame, timeframe: str, variants: list[str]) -> list[dict]:
    rows = []
    for label in LABEL_COLUMNS:
        for mask in ("all", "ready"):
            selected = selected_mask(frame, label, mask)
            part = frame.loc[selected]
            evaluation = evaluation_name(label, mask)
            for variant in variants:
                rows.append(flatten_metrics(timeframe, evaluation, variant, evaluate(part, label, variant)))
    return rows


def collect_by_day(frame: pd.DataFrame, timeframe: str, variants: list[str]) -> list[dict]:
    rows = []
    timestamp = pd.to_datetime(frame["timestamp"].to_numpy(dtype=np.int64), unit="ms", utc=True)
    days = timestamp.strftime("%Y-%m-%d")
    for label, mask in (("label_current", "ready"), ("label_historical", "ready")):
        selected = selected_mask(frame, label, mask)
        evaluation = evaluation_name(label, mask)
        for day in sorted(days[selected].unique()):
            day_selected = selected & (days == day)
            part = frame.loc[day_selected]
            for variant in variants:
                row = flatten_metrics(timeframe, evaluation, variant, evaluate(part, label, variant))
                row["period"] = day
                rows.append(row)
    return rows


def collect_by_symbol(frame: pd.DataFrame, timeframe: str, variants: list[str]) -> list[dict]:
    rows = []
    for label, mask in (("label_current", "ready"), ("label_historical", "ready")):
        selected = selected_mask(frame, label, mask)
        evaluation = evaluation_name(label, mask)
        part = frame.loc[selected]
        for symbol in sorted(part["symbol"].unique()):
            symbol_part = part.loc[part["symbol"] == symbol]
            for variant in variants:
                row = flatten_metrics(timeframe, evaluation, variant, evaluate(symbol_part, label, variant))
                row["symbol"] = symbol
                rows.append(row)
    return rows


def smoothing_variants(
    proba: np.ndarray,
    ready: np.ndarray,
    symbols: np.ndarray,
    timestamps: np.ndarray,
    params: SmoothingParams,
    step_ms: int,
) -> dict[str, np.ndarray]:
    legacy, _ = smooth_probabilities(proba, symbols, timestamps, params, step_ms=60_000)
    step_all, _ = smooth_probabilities(proba, symbols, timestamps, params, step_ms=step_ms)
    ready_proba = proba.copy()
    ready_proba[~ready] = np.nan
    step_ready, _ = smooth_probabilities(ready_proba, symbols, timestamps, params, step_ms=step_ms)
    return {"legacy_smoothed": legacy, "step_all_smoothed": step_all, "step_ready_smoothed": step_ready}


def hourly_confusion(frame: pd.DataFrame, label: str, pred: str, first_hour: int, n_hours: int) -> np.ndarray:
    timestamps = frame["timestamp"].to_numpy(dtype=np.int64)
    hour_index = timestamps // 3_600_000 - first_hour
    y_true = frame[label].to_numpy(dtype=int) + 1
    y_pred = frame[pred].to_numpy(dtype=int) + 1
    result = np.zeros((n_hours, 3, 3), dtype=np.int64)
    np.add.at(result, (hour_index, y_true, y_pred), 1)
    return result


def block_indices(rng: np.random.Generator, n_hours: int, block_hours: int) -> np.ndarray:
    block_hours = min(block_hours, n_hours)
    n_blocks = int(np.ceil(n_hours / block_hours))
    starts = rng.integers(0, n_hours - block_hours + 1, size=n_blocks)
    indices = np.concatenate([np.arange(start, start + block_hours) for start in starts])
    return indices[:n_hours]


def paired_ci(
    frame: pd.DataFrame,
    timeframe: str,
    evaluation: str,
    comparison: str,
    label_a: str,
    pred_a: str,
    label_b: str,
    pred_b: str,
    block_hours: int,
    n_boot: int,
    seed: int,
) -> list[dict]:
    timestamps = frame["timestamp"].to_numpy(dtype=np.int64)
    first_hour = int(timestamps.min() // 3_600_000)
    last_hour = int(timestamps.max() // 3_600_000)
    n_hours = last_hour - first_hour + 1
    cm_a = hourly_confusion(frame, label_a, pred_a, first_hour, n_hours)
    cm_b = hourly_confusion(frame, label_b, pred_b, first_hour, n_hours)
    point_a = metrics_from_cm(cm_a.sum(axis=0))
    point_b = metrics_from_cm(cm_b.sum(axis=0))
    metric_names = ["macro_f1", "balanced_accuracy"]
    for name in ("SELL_HOLD", "NEUTRAL", "BUY_HOLD"):
        metric_names.extend([f"f1_{name}", f"precision_{name}", f"recall_{name}"])

    def values(metrics: dict) -> dict[str, float]:
        result = {name: metrics[name] for name in ("macro_f1", "balanced_accuracy")}
        for class_name in ("SELL_HOLD", "NEUTRAL", "BUY_HOLD"):
            for metric in ("f1", "precision", "recall"):
                result[f"{metric}_{class_name}"] = metrics["per_class"][class_name][metric]
        return result

    values_a = values(point_a)
    values_b = values(point_b)
    rng = np.random.default_rng(seed)
    samples = {name: np.empty(n_boot, dtype=float) for name in metric_names}
    for i in range(n_boot):
        indices = block_indices(rng, n_hours, block_hours)
        sampled_a = values(metrics_from_cm(cm_a[indices].sum(axis=0)))
        sampled_b = values(metrics_from_cm(cm_b[indices].sum(axis=0)))
        for name in metric_names:
            samples[name][i] = sampled_a[name] - sampled_b[name]
    rows = []
    for name in metric_names:
        delta = values_a[name] - values_b[name]
        rows.append({
            "timeframe": timeframe,
            "evaluation": evaluation,
            "comparison": comparison,
            "metric": name,
            "delta": delta,
            "ci_low": float(np.percentile(samples[name], 2.5)),
            "ci_high": float(np.percentile(samples[name], 97.5)),
            "block_hours": min(block_hours, n_hours),
            "n_hours": n_hours,
            "n_boot": n_boot,
            "seed": seed,
        })
    return rows


def ci_comparisons(
    frame: pd.DataFrame,
    timeframe: str,
    comparisons: list[tuple[str, str, str, str, str, str]],
    n_boot: int,
    seed: int,
) -> list[dict]:
    rows = []
    for label, mask, name, pred_a, pred_b, other_label in comparisons:
        selected = selected_mask(frame, label, mask)
        part = frame.loc[selected]
        evaluation = evaluation_name(label, mask)
        for block_hours in (1, 6):
            rows.extend(paired_ci(
                part,
                timeframe,
                evaluation,
                name,
                label,
                pred_a,
                other_label,
                pred_b,
                block_hours,
                n_boot,
                seed + block_hours,
            ))
    return rows


def raw_files(raw_dir: Path, dates: list[str] | None = None) -> list[Path]:
    if dates is None:
        return sorted(raw_dir.glob("2026-*/*.csv"))
    return sorted(path for date in dates for path in (raw_dir / date).glob("*.csv"))


def load_raw(raw_dir: Path, dates: list[str] | None = None) -> tuple[pd.DataFrame, list[Path]]:
    files = raw_files(raw_dir, dates)
    if not files:
        raise FileNotFoundError(raw_dir)
    frame = pd.concat(
        (pd.read_csv(path, usecols=KEY + INPUT) for path in files),
        ignore_index=True,
    )
    frame["symbol"] = frame["symbol"].astype(str)
    frame["timestamp"] = pd.to_numeric(frame["timestamp"], errors="raise").astype(np.int64)
    for column in INPUT:
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
    frame = frame.sort_values(KEY, kind="stable").reset_index(drop=True)
    if frame.duplicated(KEY).any():
        raise ValueError("Duplicate symbol/timestamp in raw input")
    return frame, files


def inventory() -> dict:
    manifest = json.loads((PROJECT_ROOT / "manifests/data-manifest.json").read_text(encoding="utf-8"))
    expected = {}
    for output in manifest["outputs"]:
        for source in output["source_files"]:
            expected[source["path"]] = source["sha256"]
    actual_files = raw_files(PROJECT_ROOT / "data/raw/marketscreener")
    actual_paths = {f"{path.parent.name}/{path.name}": path for path in actual_files}
    mismatches = []
    for relative, expected_sha in expected.items():
        path = actual_paths.get(relative)
        if path is None or sha256_file(path) != expected_sha:
            mismatches.append(relative)
    models = []
    manifest_paths = [
        Path("manifests/model_1m_manifest.json"),
        Path("manifests/with_rd/model_1m_manifest.json"),
        Path("manifests/no_rd/model_1m_manifest.json"),
        *[Path(f"manifests/model_{tf}_manifest.json") for tf in ("5m", "15m", "1h", "4h")],
    ]
    for manifest_path in manifest_paths:
        model_manifest = json.loads((PROJECT_ROOT / manifest_path).read_text(encoding="utf-8"))
        artifact_path = PROJECT_ROOT / model_manifest["artifact"]["path"]
        models.append({
            "manifest": str(manifest_path),
            "manifest_sha256": sha256_file(PROJECT_ROOT / manifest_path),
            "artifact": model_manifest["artifact"]["path"],
            "artifact_sha256_expected": model_manifest["artifact"]["sha256"],
            "artifact_sha256_actual": sha256_file(artifact_path),
            "artifact_matches": sha256_file(artifact_path) == model_manifest["artifact"]["sha256"],
            "timeframe": model_manifest["timeframe"],
            "feature_names": model_manifest["feature_names"],
            "smoothing": model_manifest["smoothing"],
            "dataset": model_manifest.get("dataset"),
            "split_summary": model_manifest.get("split_summary"),
            "test_evaluated": model_manifest.get("test_evaluated"),
            "test_headline": model_manifest.get("test_headline"),
        })
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_dataset": {
            "manifest": "manifests/data-manifest.json",
            "expected_files": len(expected),
            "actual_files": len(actual_files),
            "unexpected_files": sorted(set(actual_paths) - set(expected)),
            "missing_or_sha_mismatches": mismatches,
            "expected_rows": manifest["input_row_count"],
            "symbols": manifest["unique_symbols"],
            "time_range": manifest["time_range"],
            "rd_point_in_time_verified": False,
        },
        "processed_snapshots": {
            path: (PROJECT_ROOT / path).exists()
            for path in (
                "data/processed/direction_1m_dataset.parquet",
                "data/processed/canonical",
                "data/labels/direction_1m.parquet",
            )
        },
        "models": models,
        "stored_metrics": {
            path: sha256_file(PROJECT_ROOT / path)
            for path in (
                "reports/model_1m_metrics.json",
                "reports/no_rd/model_1m_metrics.json",
                "reports/with_rd/model_1m_metrics.json",
                "reports/multitf_summary.json",
                "reports/smoothing-diagnostic-20261220/test_predictions.parquet",
                "reports/smoothing-diagnostic-20261220-legacy/test_predictions.parquet",
            )
        },
        "comparison_design": {
            "training": "not run; saved models only",
            "historical_pipeline": "historical labels, all-labelled evaluation, all-row probabilities and actual timeframe step; HEAD's first minute segment assignment was overwritten before use",
            "current_pipeline": "current gap-aware labels, finite-feature READY, actual timeframe step and READY reset",
            "paired_bridge": "same artifact, raw probabilities, keys and label version on the same READY rows",
            "bootstrap": "paired moving block bootstrap over global UTC hours; 1h and 6h blocks; 95% percentile intervals",
        },
    }
    write_json_new(OUTPUT_DIR / "inventory.json", payload)
    return payload


def run_1m(n_boot: int) -> None:
    raw_dir = PROJECT_ROOT / "data/raw/marketscreener"
    manifest_path = PROJECT_ROOT / "manifests/model_1m_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    current = pd.read_parquet(PROJECT_ROOT / "reports/smoothing-diagnostic-20261220/test_predictions.parquet")
    historical = pd.read_parquet(PROJECT_ROOT / "reports/smoothing-diagnostic-20261220-legacy/test_predictions.parquet")
    if not current[KEY].equals(historical[KEY]):
        raise ValueError("1m current/historical keys differ")
    proba_columns = ["proba_SELL_HOLD", "proba_NEUTRAL", "proba_BUY_HOLD"]
    if not np.array_equal(current[proba_columns].to_numpy(), historical[proba_columns].to_numpy()):
        raise ValueError("1m current/historical probabilities differ")

    data, dataset_checks = load_test_data(raw_dir, manifest, PROJECT_ROOT / "configs/direction.yaml", "current")
    if not data[KEY].reset_index(drop=True).equals(current[KEY].reset_index(drop=True)):
        raise ValueError("Reconstructed keys differ from saved predictions")
    rd_model = DirectionModel.load(
        PROJECT_ROOT / "artifacts/model_1m_v1.joblib",
        expected_sha256=manifest["artifact"]["sha256"],
        expected_feature_names=manifest["feature_names"],
    )
    no_rd_manifest = json.loads((PROJECT_ROOT / "manifests/no_rd/model_1m_manifest.json").read_text(encoding="utf-8"))
    no_rd_model = DirectionModel.load(
        PROJECT_ROOT / "artifacts/no_rd/model_1m_v1.joblib",
        expected_sha256=no_rd_manifest["artifact"]["sha256"],
        expected_feature_names=no_rd_manifest["feature_names"],
    )
    rd_proba = rd_model.predict_proba(data[rd_model.feature_names])
    if not np.allclose(rd_proba, current[proba_columns].to_numpy(), rtol=0, atol=0, equal_nan=True):
        raise ValueError("RD inference differs from saved probabilities")
    no_rd_proba = no_rd_model.predict_proba(data[no_rd_model.feature_names])
    ready = feature_ready_mask(data, rd_model.feature_names)
    if not np.array_equal(ready, current["ready"].to_numpy(dtype=bool)):
        raise ValueError("READY differs from saved predictions")

    symbols = data["symbol"].to_numpy()
    timestamps = data["timestamp"].to_numpy(dtype=np.int64)
    rd_smoothing = smoothing_variants(rd_proba, ready, symbols, timestamps, rd_model.smoothing, 60_000)
    no_rd_smoothing = smoothing_variants(no_rd_proba, ready, symbols, timestamps, no_rd_model.smoothing, 60_000)
    if not np.array_equal(rd_smoothing["legacy_smoothed"], current["pred_legacy_smoothed"].to_numpy()):
        raise ValueError("Legacy smoothing mismatch")
    if not np.array_equal(rd_smoothing["step_ready_smoothed"], current["pred_smoothed"].to_numpy()):
        raise ValueError("READY smoothing mismatch")

    frame = data[KEY].copy()
    frame["label_current"] = current["label"].to_numpy(dtype="float64")
    frame["label_historical"] = historical["label"].to_numpy(dtype="float64")
    frame["ready"] = ready
    frame["rd_raw"] = np.asarray(CLASS_ORDER, dtype=np.int8)[rd_proba.argmax(axis=1)]
    frame["no_rd_raw"] = np.asarray(CLASS_ORDER, dtype=np.int8)[no_rd_proba.argmax(axis=1)]
    for name, values in rd_smoothing.items():
        frame[f"rd_{name}"] = values
    for name, values in no_rd_smoothing.items():
        frame[f"no_rd_{name}"] = values
    for column, values in zip(proba_columns, rd_proba.T):
        frame[f"rd_{column}"] = values
    for column, values in zip(proba_columns, no_rd_proba.T):
        frame[f"no_rd_{column}"] = values

    rd_with_no_rd_params, _ = smooth_probabilities(
        np.where(ready[:, None], rd_proba, np.nan), symbols, timestamps, no_rd_model.smoothing, step_ms=60_000
    )
    no_rd_with_rd_params, _ = smooth_probabilities(
        np.where(ready[:, None], no_rd_proba, np.nan), symbols, timestamps, rd_model.smoothing, step_ms=60_000
    )
    frame["rd_ready_smoothed_no_rd_params"] = rd_with_no_rd_params
    frame["no_rd_ready_smoothed_rd_params"] = no_rd_with_rd_params

    variants = [
        "rd_raw",
        "no_rd_raw",
        "rd_legacy_smoothed",
        "rd_step_all_smoothed",
        "rd_step_ready_smoothed",
        "no_rd_legacy_smoothed",
        "no_rd_step_all_smoothed",
        "no_rd_step_ready_smoothed",
        "rd_ready_smoothed_no_rd_params",
        "no_rd_ready_smoothed_rd_params",
    ]
    overall = collect_overall(frame, "1m", variants)
    by_day = collect_by_day(frame, "1m", variants)
    by_symbol = collect_by_symbol(frame, "1m", variants)

    comparisons = [
        ("label_historical", "ready", "rd_step_ready_minus_legacy", "rd_step_ready_smoothed", "rd_legacy_smoothed", "label_historical"),
        ("label_current", "ready", "rd_step_ready_minus_legacy", "rd_step_ready_smoothed", "rd_legacy_smoothed", "label_current"),
        ("label_current", "ready", "rd_smoothed_minus_raw", "rd_step_ready_smoothed", "rd_raw", "label_current"),
        ("label_current", "ready", "no_rd_smoothed_minus_raw", "no_rd_step_ready_smoothed", "no_rd_raw", "label_current"),
        ("label_current", "ready", "rd_minus_no_rd_raw", "rd_raw", "no_rd_raw", "label_current"),
        ("label_current", "ready", "rd_minus_no_rd_deployed_smoothed", "rd_step_ready_smoothed", "no_rd_step_ready_smoothed", "label_current"),
        ("label_current", "ready", "rd_minus_no_rd_common_rd_params", "rd_step_ready_smoothed", "no_rd_ready_smoothed_rd_params", "label_current"),
        ("label_current", "ready", "rd_minus_no_rd_common_no_rd_params", "rd_ready_smoothed_no_rd_params", "no_rd_step_ready_smoothed", "label_current"),
        ("label_current", "ready", "current_minus_historical_labels_rd_raw", "rd_raw", "rd_raw", "label_historical"),
        ("label_current", "ready", "current_minus_historical_labels_rd_smoothed", "rd_step_ready_smoothed", "rd_step_ready_smoothed", "label_historical"),
    ]
    ci = ci_comparisons(frame, "1m", comparisons, n_boot, 20261221)
    write_csv_new(OUTPUT_DIR / "1m_metrics_overall.csv", pd.DataFrame(overall))
    write_csv_new(OUTPUT_DIR / "1m_metrics_by_day.csv", pd.DataFrame(by_day))
    write_csv_new(OUTPUT_DIR / "1m_metrics_by_symbol.csv", pd.DataFrame(by_symbol))
    write_csv_new(OUTPUT_DIR / "1m_paired_ci.csv", pd.DataFrame(ci))
    write_parquet_new(OUTPUT_DIR / "1m_predictions.parquet", frame)

    old_report = json.loads((PROJECT_ROOT / "reports/model_1m_metrics.json").read_text(encoding="utf-8"))
    no_rd_old_report = json.loads((PROJECT_ROOT / "reports/no_rd/model_1m_metrics.json").read_text(encoding="utf-8"))
    overall_frame = pd.DataFrame(overall)

    def lookup(evaluation: str, variant: str, metric: str = "macro_f1") -> float:
        row = overall_frame.loc[(overall_frame["evaluation"] == evaluation) & (overall_frame["variant"] == variant)]
        return float(row.iloc[0][metric])

    summary = {
        "timeframe": "1m",
        "dataset_checks": dataset_checks,
        "rows": len(frame),
        "ready_rows": int(ready.sum()),
        "current_labelled_rows": int(frame["label_current"].notna().sum()),
        "historical_labelled_rows": int(frame["label_historical"].notna().sum()),
        "current_ready_labelled_rows": int(selected_mask(frame, "label_current", "ready").sum()),
        "historical_ready_labelled_rows": int(selected_mask(frame, "label_historical", "ready").sum()),
        "labels_changed_on_common_keys": int((frame.loc[frame["label_current"].notna() & frame["label_historical"].notna(), "label_current"] != frame.loc[frame["label_current"].notna() & frame["label_historical"].notna(), "label_historical"]).sum()),
        "probabilities_match_saved_current_and_legacy": True,
        "rd_inference_exact_match": True,
        "ready_match": True,
        "smoothing_match": True,
        "stored_old_macro_f1": {
            "rd_raw": old_report["metrics"]["test"]["ml_raw"]["classification"]["macro_f1"],
            "rd_smoothed": old_report["metrics"]["test"]["ml_smoothed"]["classification"]["macro_f1"],
            "no_rd_raw": no_rd_old_report["metrics"]["test"]["ml_raw"]["classification"]["macro_f1"],
            "no_rd_smoothed": no_rd_old_report["metrics"]["test"]["ml_smoothed"]["classification"]["macro_f1"],
        },
        "recomputed_historical_all_macro_f1": {
            "rd_raw": lookup("historical_all_labelled", "rd_raw"),
            "rd_smoothed": lookup("historical_all_labelled", "rd_legacy_smoothed"),
            "no_rd_raw": lookup("historical_all_labelled", "no_rd_raw"),
            "no_rd_smoothed": lookup("historical_all_labelled", "no_rd_legacy_smoothed"),
        },
        "bootstrap": {"replicates": n_boot, "blocks_hours": [1, 6], "seed": 20261221},
        "smoothing_params": {
            "rd": rd_model.smoothing.to_dict(),
            "no_rd": no_rd_model.smoothing.to_dict(),
        },
        "rd_point_in_time_verified": False,
    }
    write_json_new(OUTPUT_DIR / "1m_analysis_summary.json", summary)


def make_multitf_dataset(raw: pd.DataFrame, timeframe: str) -> tuple[pd.DataFrame, dict, list[str], int]:
    tf_config = load_yaml(PROJECT_ROOT / "configs/timeframes.yaml")["timeframes"][timeframe]
    base_config = load_yaml(PROJECT_ROOT / "configs/direction.yaml")
    bar_ms = int(tf_config["bar_duration_ms"])
    lookback = int(tf_config["lookback_steps"])
    aggregated = aggregate_from_config(raw, timeframe)
    label_config = DirectionLabelConfig(
        timeframe=timeframe,
        bar_duration_ms=bar_ms,
        horizon_bars=int(tf_config["horizon_bars"]),
        volatility_window_bars=int(tf_config["volatility_window_bars"]),
        volatility_min_periods=int(tf_config["volatility_min_periods"]),
        volatility_multiplier=float(base_config.get("volatility_multiplier", 0.75)),
        min_deadband=float(base_config.get("min_deadband", 0.0005)),
        min_directional_ratio=float(base_config.get("min_directional_ratio", 0.70)),
        max_adverse_to_return_ratio=float(base_config.get("max_adverse_to_return_ratio", 0.50)),
        min_efficiency_ratio=float(base_config.get("min_efficiency_ratio", 0.35)),
        include_rd=True,
    )
    current_labels, _ = generate_direction_labels(aggregated, label_config, source_reference=f"aggregated:{timeframe}")
    original_deadband = direction_labels._compute_causal_deadband
    try:
        direction_labels._compute_causal_deadband = historical_deadband
        historical_labels, _ = generate_direction_labels(aggregated, label_config, source_reference=f"aggregated:{timeframe}:historical")
    finally:
        direction_labels._compute_causal_deadband = original_deadband
    features = build_offline(aggregated, include_rd=True, bar_duration_ms=bar_ms, lookback_steps=lookback)
    current_part = current_labels[KEY + ["label", "label_available_timestamp"]].rename(
        columns={"label": "label_current", "label_available_timestamp": "label_available_timestamp_current"}
    )
    historical_part = historical_labels[KEY + ["label"]].rename(columns={"label": "label_historical"})
    dataset = features.merge(current_part, on=KEY, how="inner", validate="one_to_one")
    dataset = dataset.merge(historical_part, on=KEY, how="inner", validate="one_to_one")
    dataset = dataset.sort_values(KEY, kind="stable").reset_index(drop=True)
    return dataset, tf_config, [c for c in features.columns if c not in KEY], bar_ms


def run_multitf(n_boot: int) -> None:
    raw, files = load_raw(PROJECT_ROOT / "data/raw/marketscreener")
    print(f"Loaded {len(files)} raw CSV, {len(raw)} rows", flush=True)
    frames = []
    reproduction = {}
    for timeframe in ("5m", "15m", "1h", "4h"):
        print(f"Building {timeframe}", flush=True)
        manifest = json.loads((PROJECT_ROOT / f"manifests/model_{timeframe}_manifest.json").read_text(encoding="utf-8"))
        dataset, tf_config, built_features, bar_ms = make_multitf_dataset(raw, timeframe)
        if built_features != manifest["feature_names"]:
            raise ValueError(f"Feature mismatch for {timeframe}")
        model = DirectionModel.load(
            PROJECT_ROOT / manifest["artifact"]["path"],
            expected_sha256=manifest["artifact"]["sha256"],
            expected_feature_names=manifest["feature_names"],
        )
        start_ms = pd.Timestamp(manifest["split_summary"]["boundaries_utc"]["test_start"]).value // 1_000_000
        test = dataset.loc[dataset["timestamp"] >= start_ms].copy().reset_index(drop=True)
        expected_rows = int(manifest["split_summary"]["counts"]["test"])
        if len(test) != expected_rows:
            raise ValueError(f"Test rows mismatch for {timeframe}: {len(test)} != {expected_rows}")
        ready = feature_ready_mask(test, model.feature_names)
        proba = model.predict_proba(test[model.feature_names])
        symbols = test["symbol"].to_numpy()
        timestamps = test["timestamp"].to_numpy(dtype=np.int64)
        smoothed = smoothing_variants(proba, ready, symbols, timestamps, model.smoothing, bar_ms)
        frame = test[KEY + ["label_current", "label_historical"]].copy()
        frame.insert(0, "timeframe", timeframe)
        frame["ready"] = ready
        frame["raw"] = np.asarray(CLASS_ORDER, dtype=np.int8)[proba.argmax(axis=1)]
        frame["minute_step_smoothed"] = smoothed["legacy_smoothed"]
        frame["historical_smoothed"] = smoothed["step_all_smoothed"]
        frame["step_ready_smoothed"] = smoothed["step_ready_smoothed"]
        for i, name in enumerate(("SELL_HOLD", "NEUTRAL", "BUY_HOLD")):
            frame[f"proba_{name}"] = proba[:, i]
        frames.append(frame)

        historical_all = frame.loc[frame["label_historical"].notna()]
        raw_metrics = evaluate(historical_all, "label_historical", "raw")
        historical_metrics = evaluate(historical_all, "label_historical", "historical_smoothed")
        stored_raw = float(manifest["test_headline"]["hgb_raw"]["macro_f1"])
        stored_smoothed = float(manifest["test_headline"]["hgb_smoothed"]["macro_f1"])
        reproduction[timeframe] = {
            "test_rows": len(test),
            "expected_test_rows": expected_rows,
            "historical_labelled_rows": int(frame["label_historical"].notna().sum()),
            "current_labelled_rows": int(frame["label_current"].notna().sum()),
            "ready_rows": int(ready.sum()),
            "current_ready_labelled_rows": int((ready & frame["label_current"].notna().to_numpy()).sum()),
            "historical_ready_labelled_rows": int((ready & frame["label_historical"].notna().to_numpy()).sum()),
            "stored_raw_macro_f1": stored_raw,
            "recomputed_raw_macro_f1": raw_metrics["macro_f1"],
            "raw_absolute_difference": abs(stored_raw - raw_metrics["macro_f1"]),
            "stored_smoothed_macro_f1": stored_smoothed,
            "recomputed_smoothed_macro_f1": historical_metrics["macro_f1"],
            "smoothed_absolute_difference": abs(stored_smoothed - historical_metrics["macro_f1"]),
            "bar_ms": bar_ms,
            "smoothing": model.smoothing.to_dict(),
        }
        print(json.dumps(reproduction[timeframe], ensure_ascii=False), flush=True)

    all_frames = pd.concat(frames, ignore_index=True)
    variants = ["raw", "historical_smoothed", "step_ready_smoothed", "minute_step_smoothed"]
    overall_parts = []
    day_parts = []
    symbol_parts = []
    ci_parts = []
    for timeframe, frame in all_frames.groupby("timeframe", sort=False):
        frame = frame.reset_index(drop=True)
        overall_parts.extend(collect_overall(frame, timeframe, variants))
        day_parts.extend(collect_by_day(frame, timeframe, variants))
        symbol_parts.extend(collect_by_symbol(frame, timeframe, variants))
        comparisons = [
            ("label_historical", "ready", "step_ready_minus_historical", "step_ready_smoothed", "historical_smoothed", "label_historical"),
            ("label_current", "ready", "step_ready_minus_historical", "step_ready_smoothed", "historical_smoothed", "label_current"),
            ("label_current", "ready", "smoothed_minus_raw", "step_ready_smoothed", "raw", "label_current"),
            ("label_current", "ready", "current_minus_historical_labels_raw", "raw", "raw", "label_historical"),
        ]
        ci_parts.extend(ci_comparisons(frame, timeframe, comparisons, n_boot, 20261221 + int(reproduction[timeframe]["bar_ms"])))
    write_csv_new(OUTPUT_DIR / "multitf_metrics_overall.csv", pd.DataFrame(overall_parts))
    write_csv_new(OUTPUT_DIR / "multitf_metrics_by_day.csv", pd.DataFrame(day_parts))
    write_csv_new(OUTPUT_DIR / "multitf_metrics_by_symbol.csv", pd.DataFrame(symbol_parts))
    write_csv_new(OUTPUT_DIR / "multitf_paired_ci.csv", pd.DataFrame(ci_parts))
    write_parquet_new(OUTPUT_DIR / "multitf_predictions.parquet", all_frames)
    summary = {
        "raw_files": len(files),
        "raw_rows": len(raw),
        "reproduction": reproduction,
        "bootstrap": {"replicates": n_boot, "blocks_hours": [1, 6], "seed_base": 20261221},
        "rd_point_in_time_verified": False,
        "training": "not run",
        "historical_smoothing": "all-row probabilities with actual bar_ms; the earlier minute segment assignment in HEAD was overwritten before use",
        "minute_step_smoothed": "counterfactual sensitivity only, not the historical pipeline",
        "historical_stability_caveat": "old evaluate_predictions used its default minute step for stability on higher timeframes; classification metrics are unaffected",
    }
    write_json_new(OUTPUT_DIR / "multitf_analysis_summary.json", summary)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("inventory", "1m", "multitf", "all"), required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if args.stage in ("inventory", "all"):
        print(json.dumps(inventory()["raw_dataset"], ensure_ascii=False), flush=True)
    if args.stage in ("1m", "all"):
        run_1m(args.bootstrap)
    if args.stage in ("multitf", "all"):
        run_multitf(args.bootstrap)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
