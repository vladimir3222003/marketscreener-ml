from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.feature_builder import INPUT, KEY, build_offline
import src.labels.direction_labels as direction_labels
from src.models.contract import CLASS_NAMES, CLASSES, MINUTE_MS, feature_ready_mask, segment_ids
from src.models.smoothing import smooth_probabilities
from src.models.stability import runs
from src.models.tabular import DirectionModel, sha256_file

VARIANTS = ("raw", "smoothed")


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(CLASSES), zero_division=0
    )
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(
            y_true, y_pred, labels=list(CLASSES), average="macro", zero_division=0
        )),
        "macro_recall": float(recall_score(
            y_true, y_pred, labels=list(CLASSES), average="macro", zero_division=0
        )),
        "macro_f1": float(f1_score(
            y_true, y_pred, labels=list(CLASSES), average="macro", zero_division=0
        )),
        "weighted_f1": float(f1_score(
            y_true, y_pred, labels=list(CLASSES), average="weighted", zero_division=0
        )),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "per_class": {
            CLASS_NAMES[c]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, c in enumerate(CLASSES)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(CLASSES)).tolist(),
    }


def flat_metrics(metrics: dict) -> dict[str, float]:
    result = {
        "Accuracy": metrics["accuracy"],
        "Macro Precision": metrics["macro_precision"],
        "Macro Recall": metrics["macro_recall"],
        "Macro F1": metrics["macro_f1"],
        "Weighted F1": metrics["weighted_f1"],
        "Balanced Accuracy": metrics["balanced_accuracy"],
    }
    for class_name, short_name in (("BUY_HOLD", "BUY"), ("NEUTRAL", "NEUTRAL"), ("SELL_HOLD", "SELL")):
        for metric_name in ("precision", "recall", "f1"):
            result[f"{metric_name.title()} {short_name}"] = metrics["per_class"][class_name][metric_name]
    return result


def prediction_distribution(y_pred: np.ndarray) -> dict:
    counts = {CLASS_NAMES[c]: int((y_pred == c).sum()) for c in CLASSES}
    counts["DIRECTIONAL"] = counts["BUY_HOLD"] + counts["SELL_HOLD"]
    return {
        name: {"count": count, "share": float(count / len(y_pred))}
        for name, count in counts.items()
    }


def stability_row(y_pred: np.ndarray, segments: np.ndarray) -> dict:
    pred_runs = runs(y_pred, segments)
    lengths = pred_runs["length"].to_numpy(dtype=float)
    same_segment = segments[1:] == segments[:-1]
    switches = int(((y_pred[1:] != y_pred[:-1]) & same_segment).sum())
    result = {
        "n": int(len(y_pred)),
        "switches": switches,
        "switches_per_1000_ready": float(switches / len(y_pred) * 1000) if len(y_pred) else 0.0,
        "mean_run_length": float(lengths.mean()) if len(lengths) else None,
        "median_run_length": float(np.median(lengths)) if len(lengths) else None,
    }
    for c in CLASSES:
        class_lengths = pred_runs.loc[pred_runs["value"] == c, "length"].to_numpy(dtype=float)
        name = CLASS_NAMES[c]
        result[f"mean_run_{name}"] = float(class_lengths.mean()) if len(class_lengths) else None
        result[f"median_run_{name}"] = float(np.median(class_lengths)) if len(class_lengths) else None
    return result


def episode_delays(frame: pd.DataFrame, segments: np.ndarray) -> pd.DataFrame:
    y_true = frame["label"].to_numpy(dtype=int)
    true_runs = runs(y_true, segments)
    true_runs = true_runs[true_runs["value"] != 0]
    starts = true_runs["start"].to_numpy(dtype=int)
    ends = starts + true_runs["length"].to_numpy(dtype=int)
    episodes = pd.DataFrame({
        "symbol": frame["symbol"].to_numpy()[starts],
        "start_timestamp": frame["timestamp"].to_numpy(dtype="int64")[starts],
        "true_class": true_runs["value"].to_numpy(dtype=int),
        "episode_length": true_runs["length"].to_numpy(dtype=int),
    })
    for variant in VARIANTS:
        y_pred = frame[f"pred_{variant}"].to_numpy(dtype=int)
        hits = np.flatnonzero((y_pred == y_true) & (y_true != 0))
        first = np.searchsorted(hits, starts)
        found = first < len(hits)
        hit_pos = np.full(len(starts), -1, dtype=int)
        hit_pos[found] = hits[first[found]]
        detected = (hit_pos >= starts) & (hit_pos < ends)
        delay = np.full(len(starts), np.nan)
        delay[detected] = hit_pos[detected] - starts[detected]
        episodes[f"{variant}_detected"] = detected
        episodes[f"{variant}_delay_bars"] = delay
    return episodes


def delay_row(episodes: pd.DataFrame, variant: str) -> dict:
    detected = episodes[f"{variant}_detected"].to_numpy(dtype=bool)
    delays = episodes.loc[detected, f"{variant}_delay_bars"].to_numpy(dtype=float)
    return {
        "episodes": int(len(episodes)),
        "detected": int(detected.sum()),
        "detected_share": float(detected.mean()) if len(episodes) else None,
        "missed_share": float((~detected).mean()) if len(episodes) else None,
        "mean_delay_bars": float(delays.mean()) if len(delays) else None,
        "median_delay_bars": float(np.median(delays)) if len(delays) else None,
    }


def symbol_classification(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows = []
    for symbol, part in frame.groupby("symbol", sort=True):
        y_true = part["label"].to_numpy(dtype=int)
        for variant in VARIANTS:
            metrics = classification_metrics(y_true, part[f"pred_{variant}"].to_numpy(dtype=int))
            row = {"symbol": symbol, "variant": variant, "n": len(part), "macro_f1": metrics["macro_f1"]}
            for c in (1, -1):
                name = CLASS_NAMES[c]
                class_metrics = metrics["per_class"][name]
                row[f"support_{name}"] = class_metrics["support"]
                row[f"recall_{name}"] = class_metrics["recall"] if class_metrics["support"] else np.nan
            rows.append(row)
    by_symbol = pd.DataFrame(rows)
    raw = by_symbol[by_symbol["variant"] == "raw"].set_index("symbol")
    smoothed = by_symbol[by_symbol["variant"] == "smoothed"].set_index("symbol")
    f1_change = smoothed["macro_f1"] - raw["macro_f1"]
    recall_worse = {}
    for name in ("BUY_HOLD", "SELL_HOLD"):
        eligible = raw[f"support_{name}"] > 0
        recall_worse[name] = eligible & (smoothed[f"recall_{name}"] < raw[f"recall_{name}"])
    summary = {
        "symbols": int(len(raw)),
        "median": {
            variant: {
                "macro_f1": float(by_symbol.loc[by_symbol["variant"] == variant, "macro_f1"].median()),
                "recall_BUY": float(by_symbol.loc[by_symbol["variant"] == variant, "recall_BUY_HOLD"].median()),
                "recall_SELL": float(by_symbol.loc[by_symbol["variant"] == variant, "recall_SELL_HOLD"].median()),
            }
            for variant in VARIANTS
        },
        "macro_f1_improved": int((f1_change > 0).sum()),
        "macro_f1_worsened": int((f1_change < 0).sum()),
        "macro_f1_unchanged": int((f1_change == 0).sum()),
        "recall_BUY_worsened": int(recall_worse["BUY_HOLD"].sum()),
        "recall_SELL_worsened": int(recall_worse["SELL_HOLD"].sum()),
        "recall_BUY_or_SELL_worsened": int((recall_worse["BUY_HOLD"] | recall_worse["SELL_HOLD"]).sum()),
        "limitations": {
            "symbols_with_less_than_100_rows": int((raw["n"] < 100).sum()),
            "symbols_without_true_BUY": int((raw["support_BUY_HOLD"] == 0).sum()),
            "symbols_without_true_SELL": int((raw["support_SELL_HOLD"] == 0).sum()),
            "recall_medians_exclude_symbols_without_the_corresponding_true_class": True,
        },
    }
    return by_symbol, summary


def historical_deadband(ts: np.ndarray, close: np.ndarray, cfg) -> np.ndarray:
    # Воспроизводит реализацию до незакоммиченного gap-fix для сверки со старым report.
    if cfg.deadband_mode == "fixed":
        return np.full(len(ts), cfg.fixed_deadband, dtype=np.float64)
    previous_close = np.r_[np.nan, close[:-1]]
    contiguous = np.r_[False, np.diff(ts) == cfg.bar_duration_ms]
    valid = contiguous & np.isfinite(close) & np.isfinite(previous_close) & (close > 0) & (previous_close > 0)
    returns = np.full(len(ts), np.nan)
    returns[valid] = (close[valid] - previous_close[valid]) / previous_close[valid]
    rolling_std = (
        pd.Series(returns)
        .rolling(window=cfg.volatility_window_bars, min_periods=cfg.volatility_min_periods)
        .std(ddof=1)
        .to_numpy(dtype=np.float64)
    )
    scaled = cfg.volatility_multiplier * rolling_std * np.sqrt(cfg.horizon_bars)
    return np.where(np.isfinite(scaled), np.maximum(cfg.min_deadband, scaled), np.nan)


def load_test_data(raw_dir: Path, manifest: dict, label_config: Path, label_mode: str) -> tuple[pd.DataFrame, dict]:
    start_iso, end_iso = manifest["dataset"]["period_utc"]["test"]
    start_ms = pd.Timestamp(start_iso).value // 1_000_000
    end_ms = pd.Timestamp(end_iso).value // 1_000_000
    dates = pd.date_range(pd.Timestamp(start_iso).date() - pd.Timedelta(days=1), pd.Timestamp(end_iso).date())
    files = [path for date in dates for path in sorted((raw_dir / date.strftime("%Y-%m-%d")).glob("*.csv"))]
    if not files:
        raise FileNotFoundError("No raw CSV files for the test period and one-day history")
    columns = KEY + INPUT
    raw = pd.concat((pd.read_csv(path, usecols=columns) for path in files), ignore_index=True)
    raw["symbol"] = raw["symbol"].astype(str)
    raw["timestamp"] = pd.to_numeric(raw["timestamp"], errors="raise").astype("int64")
    for column in INPUT:
        raw[column] = pd.to_numeric(raw[column], errors="raise").astype("float64")
    raw = raw.sort_values(KEY, kind="stable").reset_index(drop=True)
    if raw.duplicated(KEY).any():
        raise ValueError("Duplicate symbol/timestamp keys in raw input")

    features = build_offline(raw, include_rd="rd_value" in manifest["feature_names"], bar_duration_ms=MINUTE_MS)
    label_cfg = direction_labels.load_config(label_config)
    if label_mode == "historical":
        current_deadband = direction_labels._compute_causal_deadband
        try:
            direction_labels._compute_causal_deadband = historical_deadband
            labels, _ = direction_labels.generate_direction_labels(raw, label_cfg)
        finally:
            direction_labels._compute_causal_deadband = current_deadband
    else:
        labels, _ = direction_labels.generate_direction_labels(raw, label_cfg)
    labels.loc[~labels["is_valid_label"], "label"] = pd.NA
    in_test = raw["timestamp"].between(start_ms, end_ms).to_numpy()
    test = features.loc[in_test].merge(
        labels.loc[in_test, ["symbol", "timestamp", "label", "label_available_timestamp"]],
        on=KEY,
        how="inner",
        validate="one_to_one",
    ).sort_values(KEY, kind="stable").reset_index(drop=True)

    expected = manifest["dataset"]
    actual_class_counts = {
        CLASS_NAMES[c]: int((test["label"] == c).sum())
        for c in CLASSES
    }
    checks = {
        "raw_files": len(files),
        "label_mode": label_mode,
        "raw_dates": [date.strftime("%Y-%m-%d") for date in dates],
        "test_start_utc": start_iso,
        "test_end_utc": end_iso,
        "test_rows": int(len(test)),
        "expected_test_rows": expected["rows"]["test"],
        "row_count_matches": len(test) == expected["rows"]["test"],
        "labelled_rows": int(test["label"].notna().sum()),
        "expected_labelled_rows": expected["labelled_rows"]["test"],
        "class_counts": actual_class_counts,
        "expected_class_counts": expected["class_distribution"]["test"],
        "class_counts_match": actual_class_counts == expected["class_distribution"]["test"],
        "symbols": int(test["symbol"].nunique()),
        "duplicate_keys": int(test.duplicated(KEY).sum()),
    }
    if not checks["row_count_matches"]:
        raise ValueError(f"Reconstructed test row count differs from manifest: {checks}")
    return test, checks


def legacy_reproduction(data: pd.DataFrame, saved_report: dict) -> dict:
    labelled = data["label"].notna()
    y_true = data.loc[labelled, "label"].to_numpy(dtype=int)
    result = {}
    for variant, saved_name in (("raw", "ml_raw"), ("legacy_smoothed", "ml_smoothed")):
        y_pred = data.loc[labelled, f"pred_{variant}"].to_numpy(dtype=int)
        matrix = confusion_matrix(y_true, y_pred, labels=list(CLASSES)).tolist()
        saved = saved_report["metrics"]["test"][saved_name]["classification"]
        macro_f1 = float(f1_score(y_true, y_pred, labels=list(CLASSES), average="macro", zero_division=0))
        result[variant] = {
            "n": int(len(y_true)),
            "confusion_matrix": matrix,
            "matches_saved_confusion_matrix": matrix == saved["confusion_matrix"]["rows_true_cols_pred"],
            "macro_f1": macro_f1,
            "saved_macro_f1": saved["macro_f1"],
            "macro_f1_absolute_difference": abs(macro_f1 - saved["macro_f1"]),
        }
    return result


def save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnostics of saved 1m model smoothing without training")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data/raw/marketscreener")
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "manifests/model_1m_manifest.json")
    parser.add_argument("--saved-report", type=Path, default=PROJECT_ROOT / "reports/model_1m_metrics.json")
    parser.add_argument("--label-config", type=Path, default=PROJECT_ROOT / "configs/direction.yaml")
    parser.add_argument("--label-mode", choices=("current", "historical"), default="current")
    parser.add_argument("--evaluation-mask", choices=("ready", "all-labelled"), default="ready")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports/smoothing-diagnostic-20261220")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.output_dir}")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    saved_report = json.loads(args.saved_report.read_text(encoding="utf-8"))
    artifact_path = PROJECT_ROOT / manifest["artifact"]["path"]
    actual_sha = sha256_file(artifact_path)
    model = DirectionModel.load(
        artifact_path,
        expected_sha256=manifest["artifact"]["sha256"],
        expected_feature_names=manifest["feature_names"],
    )
    data, dataset_checks = load_test_data(args.raw_dir, manifest, args.label_config, args.label_mode)
    feature_names = manifest["feature_names"]
    ready = feature_ready_mask(data, feature_names)
    dataset_checks["ready_rows"] = int(ready.sum())
    dataset_checks["ready_labelled_rows"] = int((ready & data["label"].notna().to_numpy()).sum())
    dataset_checks["artifact_sha256"] = actual_sha

    print(f"Inference: {len(data):,} rows, READY={ready.sum():,}", flush=True)
    all_proba = model.predict_proba(data[feature_names])
    classes = np.asarray(CLASSES, dtype=np.int8)
    data["pred_raw"] = classes[all_proba.argmax(axis=1)]
    data["pred_legacy_smoothed"], _ = smooth_probabilities(
        all_proba, data["symbol"].to_numpy(), data["timestamp"].to_numpy(dtype="int64"),
        model.smoothing, step_ms=MINUTE_MS,
    )
    ready_proba = all_proba.copy()
    ready_proba[~ready] = np.nan
    data["pred_ready_smoothed"], low_confidence = smooth_probabilities(
        ready_proba, data["symbol"].to_numpy(), data["timestamp"].to_numpy(dtype="int64"),
        model.smoothing, step_ms=MINUTE_MS,
    )
    if args.evaluation_mask == "ready":
        data["pred_smoothed"] = data["pred_ready_smoothed"]
        evaluated_mask = data["label"].notna() & ready
    else:
        data["pred_smoothed"] = data["pred_legacy_smoothed"]
        evaluated_mask = data["label"].notna()

    evaluated = data.loc[evaluated_mask].copy().reset_index(drop=True)
    y_true = evaluated["label"].to_numpy(dtype=int)
    segments = segment_ids(
        evaluated["symbol"].to_numpy(), evaluated["timestamp"].to_numpy(dtype="int64"), step_ms=MINUTE_MS
    )
    metrics = {
        variant: classification_metrics(y_true, evaluated[f"pred_{variant}"].to_numpy(dtype=int))
        for variant in VARIANTS
    }
    distributions = {
        variant: prediction_distribution(evaluated[f"pred_{variant}"].to_numpy(dtype=int))
        for variant in VARIANTS
    }

    metric_rows = []
    raw_flat = flat_metrics(metrics["raw"])
    smoothed_flat = flat_metrics(metrics["smoothed"])
    for name in raw_flat:
        metric_rows.append({
            "metric": name,
            "without_smoothing": raw_flat[name],
            "with_smoothing": smoothed_flat[name],
            "change_percentage_points": (smoothed_flat[name] - raw_flat[name]) * 100,
        })
    metrics_table = pd.DataFrame(metric_rows)

    distribution_rows = []
    for name in distributions["raw"]:
        before = distributions["raw"][name]
        after = distributions["smoothed"][name]
        distribution_rows.append({
            "class": name,
            "count_without_smoothing": before["count"],
            "count_with_smoothing": after["count"],
            "share_without_smoothing": before["share"],
            "share_with_smoothing": after["share"],
            "change_percentage_points": (after["share"] - before["share"]) * 100,
        })

    stability_summary = pd.DataFrame([
        {"variant": variant, **stability_row(evaluated[f"pred_{variant}"].to_numpy(dtype=int), segments)}
        for variant in VARIANTS
    ])
    stability_by_symbol_rows = []
    for symbol, indices in evaluated.groupby("symbol", sort=True).indices.items():
        positions = np.asarray(indices)
        for variant in VARIANTS:
            stability_by_symbol_rows.append({
                "symbol": symbol,
                "variant": variant,
                **stability_row(evaluated[f"pred_{variant}"].to_numpy(dtype=int)[positions], segments[positions]),
            })
    stability_by_symbol = pd.DataFrame(stability_by_symbol_rows)

    episodes = episode_delays(evaluated, segments)
    delay_rows = []
    for variant in VARIANTS:
        delay_rows.append({"variant": variant, "scope": "ALL", **delay_row(episodes, variant)})
        for c, name in ((1, "BUY_HOLD"), (-1, "SELL_HOLD")):
            delay_rows.append({
                "variant": variant, "scope": name,
                **delay_row(episodes[episodes["true_class"] == c], variant),
            })
    delay_summary = pd.DataFrame(delay_rows)
    delay_by_symbol_rows = []
    for symbol, part in episodes.groupby("symbol", sort=True):
        for variant in VARIANTS:
            delay_by_symbol_rows.append({"symbol": symbol, "variant": variant, **delay_row(part, variant)})
    delay_by_symbol = pd.DataFrame(delay_by_symbol_rows)

    both_detected = episodes["raw_detected"] & episodes["smoothed_detected"]
    paired_change = episodes.loc[both_detected, "smoothed_delay_bars"] - episodes.loc[both_detected, "raw_delay_bars"]
    paired_delay = {
        "episodes_detected_by_both": int(both_detected.sum()),
        "delay_increased": int((paired_change > 0).sum()),
        "delay_unchanged": int((paired_change == 0).sum()),
        "delay_decreased": int((paired_change < 0).sum()),
        "mean_change_bars": float(paired_change.mean()) if len(paired_change) else None,
        "median_change_bars": float(paired_change.median()) if len(paired_change) else None,
    }
    by_symbol, symbol_summary = symbol_classification(evaluated)

    transitions = []
    raw_pred = evaluated["pred_raw"].to_numpy(dtype=int)
    smoothed_pred = evaluated["pred_smoothed"].to_numpy(dtype=int)
    for true_class in CLASSES:
        for raw_class in CLASSES:
            for smoothed_class in CLASSES:
                count = int(((y_true == true_class) & (raw_pred == raw_class) & (smoothed_pred == smoothed_class)).sum())
                transitions.append({
                    "true_class": CLASS_NAMES[true_class],
                    "raw_prediction": CLASS_NAMES[raw_class],
                    "smoothed_prediction": CLASS_NAMES[smoothed_class],
                    "count": count,
                })

    legacy = legacy_reproduction(data, saved_report)
    summary = {
        "scope": {"timeframe": "1m", "model_version": manifest["model_version"], "evaluated_rows": len(evaluated)},
        "sources": {
            "manifest": str(args.manifest),
            "saved_report": str(args.saved_report),
            "artifact": str(artifact_path),
            "raw_dir": str(args.raw_dir),
            "label_config": str(args.label_config),
        },
        "smoothing": model.smoothing.to_dict(),
        "ready_rule": "all model feature values finite",
        "evaluation_mask": args.evaluation_mask,
        "evaluation_rule": "same reconstructed test keys, labels and evaluation mask for both variants; sorted by symbol/timestamp",
        "gap_rule": "new segment on symbol change or timestamp difference != 60000 ms after evaluation-mask filtering",
        "dataset_checks": dataset_checks,
        "metrics": metrics,
        "distributions": distributions,
        "stability": stability_summary.to_dict(orient="records"),
        "directional_delay": delay_summary.to_dict(orient="records"),
        "paired_delay": paired_delay,
        "per_symbol_summary": symbol_summary,
        "low_confidence_share_ready": float(low_confidence[ready].mean()),
        "legacy_reproduction": legacy,
    }

    predictions = data[["symbol", "timestamp", "label", "label_available_timestamp"]].copy()
    predictions["ready"] = ready
    predictions["proba_SELL_HOLD"] = all_proba[:, 0]
    predictions["proba_NEUTRAL"] = all_proba[:, 1]
    predictions["proba_BUY_HOLD"] = all_proba[:, 2]
    predictions["pred_raw"] = data["pred_raw"]
    predictions["pred_legacy_smoothed"] = data["pred_legacy_smoothed"]
    predictions["pred_ready_smoothed"] = data["pred_ready_smoothed"]

    args.output_dir.mkdir(parents=True, exist_ok=False)
    metrics_table.to_csv(args.output_dir / "metrics_comparison.csv", index=False)
    pd.DataFrame(distribution_rows).to_csv(args.output_dir / "prediction_distribution.csv", index=False)
    stability_summary.to_csv(args.output_dir / "stability_summary.csv", index=False)
    stability_by_symbol.to_csv(args.output_dir / "stability_by_symbol.csv", index=False)
    delay_summary.to_csv(args.output_dir / "directional_delay_summary.csv", index=False)
    delay_by_symbol.to_csv(args.output_dir / "directional_delay_by_symbol.csv", index=False)
    episodes.to_parquet(args.output_dir / "directional_episodes.parquet", index=False)
    by_symbol.to_csv(args.output_dir / "metrics_by_symbol.csv", index=False)
    pd.DataFrame(transitions).to_csv(args.output_dir / "prediction_transitions.csv", index=False)
    predictions.to_parquet(args.output_dir / "test_predictions.parquet", index=False)
    save_json(args.output_dir / "summary.json", summary)
    print(json.dumps({"output_dir": str(args.output_dir), "metrics": metric_rows}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
