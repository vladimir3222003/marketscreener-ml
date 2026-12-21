from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.diagnose_smoothing import (
    classification_metrics,
    delay_row,
    episode_delays,
    flat_metrics,
    stability_row,
)
from src.models.baselines import StratifiedRandomBaseline, momentum_rule, momentum_scores
from src.models.contract import CLASSES, MINUTE_MS, segment_ids
from src.models.smoothing import SmoothingParams, smooth_probabilities
from src.models.stability import runs
from src.models.tabular import DirectionModel, sha256_file

LENGTH_GROUPS = ("1", "2", "3", "4-5", "6-10", ">10")
CATEGORIES = ("both", "raw_only", "smoothed_only", "neither")
SCOPES = ("ALL", "BUY", "SELL")
PROBA_COLUMNS = ["proba_SELL_HOLD", "proba_NEUTRAL", "proba_BUY_HOLD"]
CONFIDENCE_COLUMNS = [
    "first_true_proba",
    "max_true_proba",
    "mean_true_proba",
    "max_true_minus_opposite",
    "max_true_minus_best_other",
    "enter_threshold_bar_share",
    "entry_eligible_bar_share",
]


def length_group(lengths: pd.Series) -> pd.Series:
    values = lengths.to_numpy(dtype=int)
    groups = np.select(
        [values == 1, values == 2, values == 3, (values >= 4) & (values <= 5), (values >= 6) & (values <= 10)],
        ["1", "2", "3", "4-5", "6-10"],
        default=">10",
    )
    return pd.Series(groups, index=lengths.index, dtype="object")


def detection_category(episodes: pd.DataFrame) -> pd.Series:
    raw = episodes["raw_detected"].to_numpy(dtype=bool)
    smoothed = episodes["smoothed_detected"].to_numpy(dtype=bool)
    return pd.Series(
        np.select(
            [raw & smoothed, raw & ~smoothed, ~raw & smoothed],
            ["both", "raw_only", "smoothed_only"],
            default="neither",
        ),
        index=episodes.index,
        dtype="object",
    )


def scope_part(episodes: pd.DataFrame, scope: str) -> pd.DataFrame:
    if scope == "BUY":
        return episodes[episodes["true_class"] == 1]
    if scope == "SELL":
        return episodes[episodes["true_class"] == -1]
    return episodes


def add_confidence(episodes: pd.DataFrame, frame: pd.DataFrame, params: SmoothingParams) -> pd.DataFrame:
    result = episodes.copy()
    proba = frame[PROBA_COLUMNS].to_numpy(dtype=float)
    rows = []
    for episode in result.itertuples():
        start, end = int(episode.start_pos), int(episode.end_pos)
        class_index = 2 if episode.true_class == 1 else 0
        opposite_index = 0 if episode.true_class == 1 else 2
        true_proba = proba[start:end, class_index]
        opposite_proba = proba[start:end, opposite_index]
        neutral_proba = proba[start:end, 1]
        other_max = np.maximum(opposite_proba, neutral_proba)
        reaches_enter = true_proba >= params.enter_threshold
        entry_eligible = (
            reaches_enter
            & (true_proba > opposite_proba)
            & (true_proba >= neutral_proba)
            & (np.maximum.reduce([true_proba, opposite_proba, neutral_proba]) >= params.min_confidence)
        )
        rows.append({
            "first_true_proba": float(true_proba[0]),
            "max_true_proba": float(true_proba.max()),
            "mean_true_proba": float(true_proba.mean()),
            "max_true_minus_opposite": float((true_proba - opposite_proba).max()),
            "max_true_minus_best_other": float((true_proba - other_max).max()),
            "enter_threshold_bars": int(reaches_enter.sum()),
            "enter_threshold_bar_share": float(reaches_enter.mean()),
            "entry_eligible_bars": int(entry_eligible.sum()),
            "entry_eligible_bar_share": float(entry_eligible.mean()),
            "threshold_blocked_by_neutral_bars": int((reaches_enter & (true_proba < neutral_proba)).sum()),
        })
    return pd.concat([result, pd.DataFrame(rows, index=result.index)], axis=1)


def confidence_row(part: pd.DataFrame) -> dict:
    if part.empty:
        return {
            "episodes": 0,
            **{f"{column}_mean": None for column in CONFIDENCE_COLUMNS},
            "threshold_reached_episode_share": None,
            "entry_eligible_episode_share": None,
            "max_below_enter_episode_share": None,
            "threshold_blocked_episode_share": None,
        }
    enter = float(part["enter_threshold"].iloc[0])
    return {
        "episodes": int(len(part)),
        **{f"{column}_mean": float(part[column].mean()) for column in CONFIDENCE_COLUMNS},
        "threshold_reached_episode_share": float((part["enter_threshold_bars"] > 0).mean()),
        "entry_eligible_episode_share": float((part["entry_eligible_bars"] > 0).mean()),
        "max_below_enter_episode_share": float((part["max_true_proba"] < enter).mean()),
        "threshold_blocked_episode_share": float(
            ((part["enter_threshold_bars"] > 0) & (part["entry_eligible_bars"] == 0)).mean()
        ),
    }


def state_condition_checks(episodes: pd.DataFrame) -> dict:
    return {
        "threshold_bars": int(episodes["enter_threshold_bars"].sum()),
        "entry_eligible_bars": int(episodes["entry_eligible_bars"].sum()),
        "threshold_blocked_by_neutral_bars": int(episodes["threshold_blocked_by_neutral_bars"].sum()),
        "episodes_with_any_blocked_bar": int((episodes["threshold_blocked_by_neutral_bars"] > 0).sum()),
        "missed_with_threshold": int((~episodes["smoothed_detected"] & (episodes["enter_threshold_bars"] > 0)).sum()),
        "detected_without_any_full_entry_bar": int((episodes["smoothed_detected"] & (episodes["entry_eligible_bars"] == 0)).sum()),
    }


def duration_table(episodes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scope in SCOPES:
        scoped = scope_part(episodes, scope)
        for group in LENGTH_GROUPS:
            part = scoped[scoped["length_group"] == group]
            raw = delay_row(part, "raw")
            smoothed = delay_row(part, "smoothed")
            rows.append({
                "scope": scope,
                "length_group": group,
                "episodes": len(part),
                "buy_episodes": int((part["true_class"] == 1).sum()),
                "sell_episodes": int((part["true_class"] == -1).sum()),
                "raw_detected_share": raw["detected_share"],
                "smoothed_detected_share": smoothed["detected_share"],
                "detected_change_pp": (
                    (smoothed["detected_share"] - raw["detected_share"]) * 100
                    if raw["detected_share"] is not None else None
                ),
                "raw_missed_share": raw["missed_share"],
                "smoothed_missed_share": smoothed["missed_share"],
                "raw_mean_delay_bars": raw["mean_delay_bars"],
                "smoothed_mean_delay_bars": smoothed["mean_delay_bars"],
                "raw_median_delay_bars": raw["median_delay_bars"],
                "smoothed_median_delay_bars": smoothed["median_delay_bars"],
            })
    return pd.DataFrame(rows)


def category_table(episodes: pd.DataFrame, by_length: bool = False) -> pd.DataFrame:
    rows = []
    groups = LENGTH_GROUPS if by_length else [None]
    for scope in SCOPES:
        scoped = scope_part(episodes, scope)
        for group in groups:
            length_part = scoped if group is None else scoped[scoped["length_group"] == group]
            for category in CATEGORIES:
                part = length_part[length_part["detection_category"] == category]
                rows.append({
                    "scope": scope,
                    **({"length_group": group} if by_length else {}),
                    "category": category,
                    "episodes": len(part),
                    "share": float(len(part) / len(length_part)) if len(length_part) else None,
                    "mean_episode_length": float(part["episode_length"].mean()) if len(part) else None,
                    "median_episode_length": float(part["episode_length"].median()) if len(part) else None,
                })
    return pd.DataFrame(rows)


def confidence_detection_table(episodes: pd.DataFrame, by_length: bool) -> pd.DataFrame:
    rows = []
    groups = LENGTH_GROUPS if by_length else [None]
    for scope in SCOPES:
        scoped = scope_part(episodes, scope)
        for group in groups:
            length_part = scoped if group is None else scoped[scoped["length_group"] == group]
            for variant in ("raw", "smoothed"):
                detected = length_part[f"{variant}_detected"]
                for status, mask in (("detected", detected), ("missed", ~detected)):
                    part = length_part[mask]
                    rows.append({
                        "scope": scope,
                        **({"length_group": group} if by_length else {}),
                        "variant": variant,
                        "status": status,
                        **confidence_row(part),
                    })
    return pd.DataFrame(rows)


def confidence_category_table(episodes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scope in SCOPES:
        scoped = scope_part(episodes, scope)
        for category in CATEGORIES:
            part = scoped[scoped["detection_category"] == category]
            rows.append({"scope": scope, "category": category, **confidence_row(part)})
    return pd.DataFrame(rows)


def metric_row(variant: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    metrics = classification_metrics(y_true, y_pred)
    row = {"variant": variant, **flat_metrics(metrics), "n": len(y_true)}
    for class_name in ("SELL_HOLD", "NEUTRAL", "BUY_HOLD"):
        for name, value in metrics["per_class"][class_name].items():
            row[f"{name}_{class_name}"] = value
    return row


def load_momentum(predictions: pd.DataFrame, raw_dir: Path, threshold: float) -> np.ndarray:
    start = pd.to_datetime(predictions["timestamp"].min(), unit="ms", utc=True)
    end = pd.to_datetime(predictions["timestamp"].max(), unit="ms", utc=True)
    dates = pd.date_range(start.date() - pd.Timedelta(days=1), end.date())
    files = [path for date in dates for path in sorted((raw_dir / date.strftime("%Y-%m-%d")).glob("*.csv"))]
    if not files:
        raise FileNotFoundError("No CSV files for momentum recomputation")
    raw = pd.concat(
        (pd.read_csv(path, usecols=["symbol", "timestamp", "close"]) for path in files),
        ignore_index=True,
    ).sort_values(["symbol", "timestamp"], kind="stable").reset_index(drop=True)
    raw["score"] = momentum_scores(raw, horizon=10, volatility_window=30)
    merged = predictions[["symbol", "timestamp"]].merge(
        raw[["symbol", "timestamp", "score"]], on=["symbol", "timestamp"],
        how="left", validate="one_to_one", sort=False,
    )
    if merged["score"].isna().all():
        raise ValueError("Momentum scores do not match prediction keys")
    return momentum_rule(merged["score"].to_numpy(), threshold)


def save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify smoothing diagnostics and analyse directional episodes")
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "reports/smoothing-diagnostic-20261220")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data/raw/marketscreener")
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "manifests/model_1m_manifest.json")
    parser.add_argument("--baselines-report", type=Path, default=PROJECT_ROOT / "reports/baselines_1m.json")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports/smoothing-episode-analysis-20261220")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.output_dir}")

    predictions = pd.read_parquet(args.input_dir / "test_predictions.parquet")
    previous_episodes = pd.read_parquet(args.input_dir / "directional_episodes.parquet")
    previous = json.loads((args.input_dir / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    baselines_report = json.loads(args.baselines_report.read_text(encoding="utf-8"))
    params = SmoothingParams(**previous["smoothing"])
    missing_proba = [column for column in PROBA_COLUMNS if column not in predictions.columns]
    if missing_proba:
        raise ValueError(f"Missing saved probabilities: {missing_proba}")

    evaluated = predictions.loc[predictions["ready"] & predictions["label"].notna()].copy().reset_index(drop=True)
    y_true = evaluated["label"].to_numpy(dtype=int)
    raw_pred = evaluated["pred_raw"].to_numpy(dtype=int)
    smoothed_pred = evaluated["pred_smoothed"].to_numpy(dtype=int)
    classes = np.asarray(CLASSES, dtype=np.int8)
    raw_replayed = classes[evaluated[PROBA_COLUMNS].to_numpy().argmax(axis=1)]
    raw_replay_match = np.array_equal(raw_replayed, raw_pred)

    all_proba = predictions[PROBA_COLUMNS].to_numpy().copy()
    all_proba[~predictions["ready"].to_numpy()] = np.nan
    smoothed_replayed, _ = smooth_probabilities(
        all_proba,
        predictions["symbol"].to_numpy(),
        predictions["timestamp"].to_numpy(dtype="int64"),
        params,
        step_ms=MINUTE_MS,
    )
    smoothing_replay_match = np.array_equal(smoothed_replayed, predictions["pred_smoothed"].to_numpy())
    if not raw_replay_match or not smoothing_replay_match:
        raise ValueError("Saved predictions do not match probability replay")

    segments = segment_ids(
        evaluated["symbol"].to_numpy(), evaluated["timestamp"].to_numpy(dtype="int64"), step_ms=MINUTE_MS
    )
    episodes = episode_delays(evaluated, segments)
    true_runs = runs(y_true, segments)
    true_runs = true_runs[true_runs["value"] != 0]
    episodes["start_pos"] = true_runs["start"].to_numpy(dtype=int)
    episodes["end_pos"] = episodes["start_pos"] + true_runs["length"].to_numpy(dtype=int)
    episode_columns = list(previous_episodes.columns)
    episodes_match = episodes[episode_columns].equals(previous_episodes)
    if not episodes_match:
        raise ValueError("Recomputed episodes differ from directional_episodes.parquet")

    verification_variants = {}
    confusion_payload = {}
    for variant, pred in (("raw", raw_pred), ("smoothed", smoothed_pred)):
        metrics = classification_metrics(y_true, pred)
        matrix = confusion_matrix(y_true, pred, labels=list(CLASSES))
        stability = stability_row(pred, segments)
        previous_metrics = previous["metrics"][variant]
        previous_stability = next(row for row in previous["stability"] if row["variant"] == variant)
        verification_variants[variant] = {
            "metrics": metrics,
            "stability": stability,
            "macro_f1_matches_previous": bool(np.isclose(metrics["macro_f1"], previous_metrics["macro_f1"])),
            "balanced_accuracy_matches_previous": bool(np.isclose(metrics["balanced_accuracy"], previous_metrics["balanced_accuracy"])),
            "per_class_matches_previous": all(
                np.isclose(metrics["per_class"][name][metric], previous_metrics["per_class"][name][metric])
                for name in metrics["per_class"] for metric in ("precision", "recall", "f1")
            ),
            "switches_match_previous": stability["switches"] == previous_stability["switches"],
        }
        confusion_payload[variant] = {
            "labels": ["SELL_HOLD", "NEUTRAL", "BUY_HOLD"],
            "rows_true_cols_pred": matrix.tolist(),
            "row_sums": matrix.sum(axis=1).tolist(),
            "column_sums": matrix.sum(axis=0).tolist(),
            "total": int(matrix.sum()),
        }
        assert matrix.tolist() == previous_metrics["confusion_matrix"]
        assert verification_variants[variant]["per_class_matches_previous"]
        assert verification_variants[variant]["switches_match_previous"]

    episodes = add_confidence(episodes, evaluated, params)
    episodes["length_group"] = length_group(episodes["episode_length"])
    episodes["detection_category"] = detection_category(episodes)
    episodes["enter_threshold"] = params.enter_threshold
    missed_with_entry = episodes.loc[
        ~episodes["smoothed_detected"] & (episodes["entry_eligible_bars"] > 0)
    ]
    if not missed_with_entry.empty:
        raise ValueError("A smoothed-missed episode contains a full entry-eligible bar")

    durations = duration_table(episodes)
    categories = category_table(episodes)
    categories_by_length = category_table(episodes, by_length=True)
    confidence_by_detection = confidence_detection_table(episodes, by_length=False)
    confidence_by_length = confidence_detection_table(episodes, by_length=True)
    confidence_by_category = confidence_category_table(episodes)

    majority_pred = np.zeros(len(evaluated), dtype=np.int8)
    print("Recomputing momentum on the same READY/label mask", flush=True)
    momentum_all = load_momentum(
        predictions, args.raw_dir, float(baselines_report["rule_selection"]["threshold"])
    )
    momentum_pred = momentum_all[predictions["ready"].to_numpy() & predictions["label"].notna().to_numpy()]
    stratified = StratifiedRandomBaseline(seed=42)
    stratified.priors_ = np.array([
        baselines_report["majority"]["priors"][str(c)] for c in CLASSES
    ])
    stratified_pred = stratified.predict(len(evaluated))
    metric_rows = [
        metric_row("raw", y_true, raw_pred),
        metric_row("smoothed", y_true, smoothed_pred),
        metric_row("majority_neutral", y_true, majority_pred),
        metric_row("momentum", y_true, momentum_pred),
        metric_row("stratified_random", y_true, stratified_pred),
    ]
    metrics_table = pd.DataFrame(metric_rows)

    artifact_path = PROJECT_ROOT / manifest["artifact"]["path"]
    model = DirectionModel.load(
        artifact_path,
        expected_sha256=manifest["artifact"]["sha256"],
        expected_feature_names=manifest["feature_names"],
    )
    data_contract = yaml.safe_load((PROJECT_ROOT / "configs/data.yaml").read_text(encoding="utf-8"))
    rd_features = [name for name in model.feature_names if name.startswith("rd_")]
    rd_caveat = data_contract["known_dataset_caveats"]["rd_recalculation_risk"]

    verification = {
        "input_files": {
            "predictions": str(args.input_dir / "test_predictions.parquet"),
            "episodes": str(args.input_dir / "directional_episodes.parquet"),
            "actual_metrics_filename": "metrics_comparison.csv",
            "user_mentioned_metrics_csv_exists": (args.input_dir / "metrics.csv").exists(),
        },
        "evaluated_rows": len(evaluated),
        "probability_columns_present": True,
        "raw_argmax_replay_match": bool(raw_replay_match),
        "smoothing_replay_match": bool(smoothing_replay_match),
        "episodes_exact_match": bool(episodes_match),
        "episodes": int(len(episodes)),
        "variants": verification_variants,
        "previous_report_examples": {
            "raw_SELL_F1": verification_variants["raw"]["metrics"]["per_class"]["SELL_HOLD"]["f1"],
            "smoothed_true_BUY_pred_SELL": confusion_payload["smoothed"]["rows_true_cols_pred"][2][0],
        },
    }
    analysis_summary = {
        "sources": {
            "input_dir": str(args.input_dir),
            "manifest": str(args.manifest),
            "baselines_report": str(args.baselines_report),
            "raw_dir": str(args.raw_dir),
        },
        "smoothing": params.to_dict(),
        "episode_definition": "same true BUY/SELL class inside one symbol and one contiguous READY/label segment",
        "confidence_aggregation": "unweighted mean across episodes; episode max/mean are retrospective",
        "entry_condition": "p_true >= enter and p_true > p_opposite and p_true >= p_neutral and max_proba >= min_confidence",
        "episodes": int(len(episodes)),
        "smoothed_missed_with_full_entry_eligible_bar": int(len(missed_with_entry)),
        "state_conditions": state_condition_checks(episodes),
        "raw_only_confidence": confidence_row(episodes[episodes["detection_category"] == "raw_only"]),
        "smoothed_only_confidence": confidence_row(episodes[episodes["detection_category"] == "smoothed_only"]),
        "neither_confidence": confidence_row(episodes[episodes["detection_category"] == "neither"]),
        "smoothed_missed_confidence": confidence_row(episodes[~episodes["smoothed_detected"]]),
        "rd": {
            "artifact_sha256": sha256_file(artifact_path),
            "feature_names_match_manifest": model.feature_names == manifest["feature_names"],
            "uses_rd_value": "rd_value" in model.feature_names,
            "rd_features": rd_features,
            "feature_schema_version": manifest["feature_schema"]["version"],
            "point_in_time_caveat": rd_caveat,
        },
        "baseline_provenance": {
            "majority": "always NEUTRAL on the same evaluated rows",
            "momentum": "existing scores; threshold from reports/baselines_1m.json; no retuning",
            "momentum_threshold": baselines_report["rule_selection"]["threshold"],
            "stratified_random": "historical train priors and seed 42; predictions regenerated on current rows",
            "train_priors": baselines_report["majority"]["priors"],
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=False)
    save_json(args.output_dir / "verification.json", verification)
    save_json(args.output_dir / "confusion_matrices_verified.json", confusion_payload)
    save_json(args.output_dir / "analysis_summary.json", analysis_summary)
    save_json(args.output_dir / "state_condition_checks.json", state_condition_checks(episodes))
    metrics_table.to_csv(args.output_dir / "metrics_verified.csv", index=False)
    durations.to_csv(args.output_dir / "episode_detection_by_length.csv", index=False)
    categories.to_csv(args.output_dir / "episode_detection_categories.csv", index=False)
    categories_by_length.to_csv(args.output_dir / "episode_categories_by_length.csv", index=False)
    confidence_by_detection.to_csv(args.output_dir / "confidence_by_detection.csv", index=False)
    confidence_by_length.to_csv(args.output_dir / "confidence_by_length.csv", index=False)
    confidence_by_category.to_csv(args.output_dir / "confidence_by_category.csv", index=False)
    episodes.to_parquet(args.output_dir / "episodes_enriched.parquet", index=False)
    print(json.dumps({
        "output_dir": str(args.output_dir),
        "episodes": len(episodes),
        "categories": categories[categories["scope"] == "ALL"][["category", "episodes", "share"]].to_dict(orient="records"),
        "verification": verification["previous_report_examples"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
