from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_data_contract, load_yaml
from src.data.aggregation import aggregate_from_config
from src.evaluation.temporal_split import assign_chronological_splits
from src.features.feature_builder import INPUT, KEY, build_offline
from src.labels.direction_labels import DirectionLabelConfig, generate_direction_labels
from src.models.baselines import MajorityBaseline, StratifiedRandomBaseline, momentum_rule, momentum_scores
from src.models.contract import CLASS_NAMES, feature_ready_mask, segment_ids, validate_dataset
from src.models.smoothing import SmoothingParams, one_hot, smooth_probabilities
from src.models.stability import evaluate_predictions, stability_metrics
from src.models.tabular import DirectionModel
from src.models.train import objective, smoothing_grid, stride_sample


def run_timeframe(
    df_1m: pd.DataFrame,
    tf: str,
    tf_cfg: dict,
    base_dir_cfg: dict,
    models_cfg: dict,
    include_rd: bool = True,
) -> dict:
    bar_ms = int(tf_cfg["bar_duration_ms"])
    lookback = int(tf_cfg["lookback_steps"])
    horizon = int(tf_cfg["horizon_bars"])
    seed = int(models_cfg.get("seed", 42))
    switch_penalty = float(models_cfg.get("switch_penalty", 0.05))
    short_run_bars = int(models_cfg.get("short_run_bars", 3))

    print(f"\n=== [{tf}] Агрегация из 1m (bar_ms={bar_ms}, lookback={lookback}, horizon={horizon}) ===")
    agg_df = aggregate_from_config(df_1m, tf)

    # 1. Метки
    lbl_cfg = DirectionLabelConfig(
        timeframe=tf,
        bar_duration_ms=bar_ms,
        horizon_bars=horizon,
        volatility_window_bars=int(tf_cfg["volatility_window_bars"]),
        volatility_min_periods=int(tf_cfg["volatility_min_periods"]),
        volatility_multiplier=float(base_dir_cfg.get("volatility_multiplier", 0.75)),
        min_deadband=float(base_dir_cfg.get("min_deadband", 0.0005)),
        min_directional_ratio=float(base_dir_cfg.get("min_directional_ratio", 0.70)),
        max_adverse_to_return_ratio=float(base_dir_cfg.get("max_adverse_to_return_ratio", 0.50)),
        min_efficiency_ratio=float(base_dir_cfg.get("min_efficiency_ratio", 0.35)),
        include_rd=include_rd,
    )
    labels_df, lbl_manifest = generate_direction_labels(agg_df, lbl_cfg, source_reference=f"aggregated:{tf}")
    labels_df.loc[~labels_df["is_valid_label"], "label"] = pd.NA

    # 2. Признаки
    feats_df = build_offline(agg_df, include_rd=include_rd, bar_duration_ms=bar_ms, lookback_steps=lookback)
    feature_names = [c for c in feats_df.columns if c not in KEY]
    feats_df["close"] = agg_df["close"].to_numpy()

    merged = pd.merge(
        feats_df,
        labels_df[["symbol", "timestamp", "label", "label_available_timestamp"]],
        on=KEY,
        how="inner",
        validate="one_to_one",
    )

    # 3. Хронологический сплит с purge / embargo
    dataset, split_summary = assign_chronological_splits(
        merged,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        purge_bars=int(tf_cfg["purge_bars"]),
        embargo_bars=int(tf_cfg["embargo_bars"]),
        bar_duration_ms=bar_ms,
    )
    dataset = validate_dataset(dataset, feature_names)

    split = dataset["split"].to_numpy()
    labelled = dataset["label"].notna().to_numpy()
    masks = {s: split == s for s in ("train", "val", "test")}
    ready = feature_ready_mask(dataset, feature_names)
    ready_masks = {s: masks[s] & ready for s in masks}
    split_summary["ready_counts"] = {s: int(ready_masks[s].sum()) for s in masks}
    split_summary["ready_labelled_counts"] = {
        s: int((ready_masks[s] & labelled).sum()) for s in masks
    }

    y_train = dataset.loc[ready_masks["train"] & labelled, "label"].to_numpy(dtype=int)
    val_frame = dataset.loc[ready_masks["val"], ["symbol", "timestamp", "label"]].copy()

    # Бейзлайны
    majority = MajorityBaseline().fit(y_train)
    stratified = StratifiedRandomBaseline(seed).fit(y_train)

    # Rule-based (считаем на шаге bar_ms через масштабированный timestamp)
    scaled_df = dataset[["symbol", "close"]].copy()
    scaled_df["timestamp"] = (dataset["timestamp"].to_numpy(dtype="int64") // (bar_ms // 60_000))
    scores = momentum_scores(scaled_df, horizon=horizon, volatility_window=int(tf_cfg["volatility_window_bars"]))

    rule_cfg = models_cfg["rule"]
    best_thr = max(
        rule_cfg["thresholds"],
        key=lambda t: objective(val_frame, momentum_rule(scores[ready_masks["val"]], t), switch_penalty, step_ms=bar_ms)["macro_f1"],
    )

    # ML: LogReg + HistGradientBoosting
    train_idx = np.flatnonzero(ready_masks["train"] & labelled)
    train_idx = train_idx[stride_sample(len(train_idx), int(models_cfg.get("max_train_rows", 2_000_000)))]
    X_train = dataset.loc[train_idx, feature_names]
    y_fit = dataset.loc[train_idx, "label"].to_numpy(dtype=int)
    X_val = dataset.loc[ready_masks["val"], feature_names]

    best_lr, best_lr_f1 = None, -1.0
    for params in models_cfg.get("ml", {}).get("logreg_candidates", [{"C": 1.0, "max_iter": 300}]):
        m = DirectionModel(feature_names, params, "balanced", seed, estimator_type="logreg").fit(X_train, y_fit)
        f1 = objective(val_frame, m.predict_raw(X_val), switch_penalty, step_ms=bar_ms)["macro_f1"]
        if f1 > best_lr_f1:
            best_lr, best_lr_f1 = m, f1

    best_hgb, best_hgb_f1 = None, -1.0
    for params in models_cfg["ml"]["candidates"]:
        # Для старших ТФ уменьшаем min_samples_leaf, чтобы деревья могли строить разбиения на меньшем числе строк
        adj_params = dict(params)
        adj_params["min_samples_leaf"] = min(int(adj_params["min_samples_leaf"]), max(20, len(X_train) // 50))
        m = DirectionModel(feature_names, adj_params, "balanced", seed, estimator_type="hgb").fit(X_train, y_fit)
        f1 = objective(val_frame, m.predict_raw(X_val), switch_penalty, step_ms=bar_ms)["macro_f1"]
        if f1 > best_hgb_f1:
            best_hgb, best_hgb_f1 = m, f1

    # Подбор сглаживания на val для лучшего ML
    val_proba = np.full((int(masks["val"].sum()), 3), np.nan, dtype="float64")
    val_proba[ready[masks["val"]]] = best_hgb.predict_proba(X_val)
    val_sequence = dataset.loc[masks["val"]]
    best_smooth, best_score = None, -1e9
    for sp in smoothing_grid(models_cfg["smoothing"]):
        out, _ = smooth_probabilities(
            val_proba, val_sequence["symbol"].to_numpy(),
            val_sequence["timestamp"].to_numpy(dtype="int64"), sp, step_ms=bar_ms
        )
        sc = objective(val_frame, out[ready[masks["val"]]], switch_penalty, step_ms=bar_ms)["score"]
        if sc > best_score:
            best_smooth, best_score = sp, sc
    best_hgb.smoothing = best_smooth

    # Оценка на test
    test_frame = dataset.loc[ready_masks["test"], ["symbol", "timestamp", "label"]].copy()
    test_proba = np.full((int(masks["test"].sum()), 3), np.nan, dtype="float64")
    test_proba[ready[masks["test"]]] = best_hgb.predict_proba(
        dataset.loc[ready_masks["test"], feature_names]
    )
    test_sequence = dataset.loc[masks["test"]]
    test_hgb_smooth, _ = smooth_probabilities(
        test_proba, test_sequence["symbol"].to_numpy(),
        test_sequence["timestamp"].to_numpy(dtype="int64"), best_smooth, step_ms=bar_ms
    )

    preds_test = {
        "majority": majority.predict(ready_masks["test"].sum()),
        "stratified_random": stratified.predict(ready_masks["test"].sum()),
        "rule_momentum": momentum_rule(scores[ready_masks["test"]], best_thr),
        "logreg_raw": best_lr.predict_raw(dataset.loc[ready_masks["test"], feature_names]),
        "hgb_raw": best_hgb.predict_raw(dataset.loc[ready_masks["test"], feature_names]),
        "hgb_smoothed": test_hgb_smooth[ready[masks["test"]]],
    }

    test_headline = {}
    for name, pr in preds_test.items():
        test_frame["pred"] = pr
        m = evaluate_predictions(
            test_frame, "pred", short_run_bars=short_run_bars, step_ms=bar_ms
        )
        test_headline[name] = {
            "macro_f1": round(m["classification"]["macro_f1"], 4),
            "switches_per_1000": round(m["stability"]["switches_per_1000_bars"], 2),
            "false_entry_rate": m["stability"].get("false_entry_rate"),
        }

    # Сохраняем артефакт и манифест для ТФ
    art_path = PROJECT_ROOT / f"artifacts/model_{tf}_v1.joblib"
    sha = best_hgb.save(art_path)
    manifest = {
        "model_version": f"direction-{tf}-v1",
        "timeframe": tf,
        "bar_duration_ms": bar_ms,
        "lookback_steps": lookback,
        "include_rd": include_rd,
        "feature_names": feature_names,
        "smoothing": best_smooth.to_dict(),
        "artifact": {"path": f"artifacts/model_{tf}_v1.joblib", "sha256": sha},
        "split_summary": split_summary,
        "label_class_shares": lbl_manifest["summary_stats"]["class_shares"],
        "test_headline": test_headline,
    }
    man_path = PROJECT_ROOT / f"manifests/model_{tf}_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"[{tf}] Test Macro F1: { {k: v['macro_f1'] for k, v in test_headline.items()} }")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Обучение и оценка direction-state на старших ТФ (Часть 2)")
    parser.add_argument("--timeframes", nargs="+", default=["5m", "15m", "1h", "4h", "1D"])
    parser.add_argument("--no-rd", action="store_true", help="Запустить без признаков rd_value")
    args = parser.parse_args()

    data_cfg = load_data_contract()
    tfs_cfg = load_yaml("configs/timeframes.yaml")["timeframes"]
    base_dir_cfg = load_yaml("configs/direction.yaml")
    models_cfg = load_yaml("configs/models_1m.yaml")

    canonical_dir = data_cfg["resolved_paths"]["canonical_dir"]
    parquet_files = sorted(canonical_dir.glob("*.parquet"))
    print(f"Загрузка {len(parquet_files)} канонических 1m файлов...")
    df_1m = pd.concat((pd.read_parquet(p, columns=KEY + INPUT) for p in parquet_files), ignore_index=True)

    summary = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "include_rd": not args.no_rd, "results": {}}
    for tf in args.timeframes:
        if tf not in tfs_cfg:
            raise ValueError(f"Таймфрейм {tf} не найден в configs/timeframes.yaml")
        try:
            summary["results"][tf] = run_timeframe(
                df_1m=df_1m,
                tf=tf,
                tf_cfg=tfs_cfg[tf],
                base_dir_cfg=base_dir_cfg,
                models_cfg=models_cfg,
                include_rd=not args.no_rd,
            )
        except ValueError as err:
            print(f"[{tf}] Ограничение данных: {err}")
            summary["results"][tf] = {
                "timeframe": tf,
                "status": "INSUFFICIENT_HISTORY_FOR_ML",
                "reason": str(err),
                "recommendation": "Для 1D при истории 26 дней использовать прозрачный rule-based baseline до накопления >= 180 торговых дней.",
            }

    out_report = PROJECT_ROOT / ("reports/multitf_no_rd_summary.json" if args.no_rd else "reports/multitf_summary.json")
    out_report.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nСводный отчёт Части 2 сохранён: {out_report}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())