"""cc-train: бейзлайны (T-08) и табличная модель direction-state (T-09) для 1m.

Пример:
    python -m src.models.train \
        --dataset data/processed/direction_1m_dataset.parquet \
        --feature-schema manifests/feature-schema.json \
        --label-definition manifests/label-definition.json \
        --config configs/models_1m.yaml

Порядок (всё, что подбирается, подбирается только на val):
1. majority / stratified_random: частоты train.
2. rule-based momentum: порог по val, затем confirm_bars по val.
3. ML: кандидаты гиперпараметров обучаются на train, выбор по macro F1 на val.
4. Сглаживание ML: сетка enter/exit/confirm/min_confidence по objective на val.
5. Сохранение artifact + manifest + отчёты. test считается только с --evaluate-test.
"""

from __future__ import annotations

import argparse
import itertools
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_timeframe_bar_duration_ms  # noqa: E402
from src.models.baselines import (  # noqa: E402
    MajorityBaseline,
    StratifiedRandomBaseline,
    momentum_rule,
    momentum_scores,
)
from src.models.contract import (  # noqa: E402
    CLASS_NAMES,
    MINUTE_MS,
    feature_ready_mask,
    infer_feature_names,
    segment_ids,
    validate_dataset,
)
from src.models.smoothing import SmoothingParams, one_hot, smooth_probabilities  # noqa: E402
from src.models.stability import evaluate_predictions, stability_metrics  # noqa: E402
from src.models.tabular import DirectionModel, sha256_file  # noqa: E402

from sklearn.metrics import f1_score  # noqa: E402


# ---------------------------------------------------------------------------
# загрузка
# ---------------------------------------------------------------------------

def load_dataset(path: Path) -> tuple[pd.DataFrame, list[Path]]:
    files = sorted(path.rglob("*.parquet")) if path.is_dir() else [path]
    if not files:
        raise FileNotFoundError(f"No parquet files in {path}")
    frame = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return frame, files


def load_feature_names(schema_path: Path | None, data: pd.DataFrame) -> tuple[list[str], dict]:
    """feature-schema.json: {"version": ..., "features": ["f1", ...] | [{"name": "f1"}, ...]}."""
    if schema_path is None:
        return infer_feature_names(data), {"source": "inferred_from_dataset"}
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    raw = schema.get("features")
    if not raw:
        raise ValueError(f"{schema_path} has no 'features' list")
    names = [item["name"] if isinstance(item, dict) else str(item) for item in raw]
    info = {"path": str(schema_path), "sha256": sha256_file(schema_path),
            "version": schema.get("version") or schema.get("schema_version")}
    return names, info


def file_info(path: Path | None) -> dict | None:
    if path is None:
        return None
    payload = {"path": str(path), "sha256": sha256_file(path)}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        payload["version"] = data.get("version") or data.get("label_version")
    except (ValueError, AttributeError):
        pass
    return payload


# ---------------------------------------------------------------------------
# подбор
# ---------------------------------------------------------------------------

def objective(frame: pd.DataFrame, pred: np.ndarray, switch_penalty: float,
              step_ms: int = MINUTE_MS) -> dict:
    """Быстрая оценка кандидата на строках frame с меткой."""
    labelled = frame["label"].notna().to_numpy()
    y = frame.loc[labelled, "label"].to_numpy(dtype=int)
    p = np.asarray(pred)[labelled].astype(int)
    seg = segment_ids(frame.loc[labelled, "symbol"].to_numpy(),
                      frame.loc[labelled, "timestamp"].to_numpy(dtype="int64"), step_ms=step_ms)
    stab = stability_metrics(p, seg, y)
    macro = float(f1_score(y, p, labels=[-1, 0, 1], average="macro", zero_division=0))
    ratio = stab["switch_ratio_vs_labels"]
    excess = max(0.0, ratio - 1.0) if ratio is not None else 0.0
    return {"macro_f1": macro, "switch_ratio": ratio,
            "score": macro - switch_penalty * excess}


def smoothing_grid(cfg: dict) -> list[SmoothingParams]:
    grid = []
    for enter, gap, confirm, min_conf in itertools.product(
        cfg["enter_thresholds"], cfg["exit_gaps"], cfg["confirm_bars"], cfg["min_confidence"]
    ):
        grid.append(SmoothingParams(enter_threshold=enter,
                                    exit_threshold=max(0.0, round(enter - gap, 6)),
                                    confirm_bars=int(confirm), min_confidence=min_conf))
    return grid


def stride_sample(n_rows: int, max_rows: int) -> np.ndarray:
    stride = max(1, int(np.ceil(n_rows / max_rows)))
    return np.arange(0, n_rows, stride)


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def log(message: str) -> None:
    print(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "msg": message},
                     ensure_ascii=False), flush=True)


# ---------------------------------------------------------------------------
# основной сценарий
# ---------------------------------------------------------------------------

def run(dataset: Path, config_path: Path, feature_schema: Path | None,
        label_definition: Path | None, artifacts_dir: Path, manifests_dir: Path,
        reports_dir: Path, evaluate_test: bool = False,
        baselines_only: bool = False) -> dict:
    started = time.time()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    tf = cfg.get("timeframe", "1m")
    bar_ms = load_timeframe_bar_duration_ms(str(tf))
    version = cfg["model_version"]
    switch_penalty = float(cfg.get("switch_penalty", 0.0))
    short_run_bars = int(cfg.get("short_run_bars", 3))

    raw, files = load_dataset(dataset)
    if baselines_only:
        feature_names, schema_info = [], {"source": "not_used_baselines_only"}
    else:
        feature_names, schema_info = load_feature_names(feature_schema, raw)
    data = validate_dataset(raw, feature_names)
    log(f"dataset rows={len(data)} features={len(feature_names)}")

    split = data["split"].to_numpy()
    labelled = data["label"].notna().to_numpy()
    masks = {s: split == s for s in ("train", "val", "test")}
    ready = feature_ready_mask(data, feature_names)
    ready_masks = {s: masks[s] & ready for s in masks}
    eval_splits = ["val"] + (["test"] if evaluate_test else [])

    def part(s: str) -> pd.DataFrame:
        return data.loc[ready_masks[s], ["symbol", "timestamp", "label"]].copy()

    def proba_sequence(model: DirectionModel, s: str) -> np.ndarray:
        proba = np.full((int(masks[s].sum()), 3), np.nan, dtype="float64")
        proba[ready[masks[s]]] = model.predict_proba(data.loc[ready_masks[s], feature_names])
        return proba

    summary = {
        "rows": {s: int(masks[s].sum()) for s in masks},
        "labelled_rows": {s: int((masks[s] & labelled).sum()) for s in masks},
        "ready_rows": {s: int(ready_masks[s].sum()) for s in masks},
        "ready_labelled_rows": {s: int((ready_masks[s] & labelled).sum()) for s in masks},
        "excluded_rows_outside_splits": int((~np.isin(split, list(masks))).sum()),
        "class_distribution": {
            s: {CLASS_NAMES[c]: int(((data["label"] == c) & masks[s]).sum()) for c in (-1, 0, 1)}
            for s in masks
        },
        "ready_class_distribution": {
            s: {CLASS_NAMES[c]: int(((data["label"] == c) & ready_masks[s]).sum()) for c in (-1, 0, 1)}
            for s in masks
        },
        "period_utc": {
            s: [pd.Timestamp(int(data.loc[masks[s], "timestamp"].min()), unit="ms", tz="UTC").isoformat(),
                pd.Timestamp(int(data.loc[masks[s], "timestamp"].max()), unit="ms", tz="UTC").isoformat()]
            for s in masks if masks[s].any()
        },
        "symbols": int(data["symbol"].nunique()),
    }

    y_train = data.loc[ready_masks["train"] & labelled, "label"].to_numpy(dtype=int)
    predictions: dict[str, dict[str, np.ndarray]] = {s: {} for s in eval_splits}

    # 1. no-skill
    majority = MajorityBaseline().fit(y_train)
    stratified = StratifiedRandomBaseline(seed).fit(y_train)
    for s in eval_splits:
        predictions[s]["majority"] = majority.predict(ready_masks[s].sum())
        predictions[s]["stratified_random"] = stratified.predict(ready_masks[s].sum())

    # 2. rule-based momentum: порог и confirm_bars по val
    rule_cfg = cfg["rule"]
    scores = momentum_scores(data, rule_cfg["horizon"], rule_cfg["volatility_window"])
    val_frame = part("val")
    rule_search = []
    for thr in rule_cfg["thresholds"]:
        res = objective(val_frame, momentum_rule(scores[ready_masks["val"]], thr), switch_penalty, step_ms=bar_ms)
        rule_search.append({"threshold": thr, **res})
    best_thr = max(rule_search, key=lambda r: r["macro_f1"])["threshold"]

    def rule_smoothed(s: str, confirm: int) -> np.ndarray:
        mask = masks[s]
        hard = momentum_rule(scores[mask], best_thr).astype("float64")
        hard[~np.isfinite(scores[mask]) | ~ready[mask]] = np.nan
        out, _ = smooth_probabilities(one_hot(hard), data.loc[mask, "symbol"].to_numpy(),
                                      data.loc[mask, "timestamp"].to_numpy(dtype="int64"),
                                      SmoothingParams(0.5, 0.5, confirm, 0.0), step_ms=bar_ms)
        return out[ready[mask]]

    rule_smooth_search = []
    for confirm in rule_cfg["confirm_bars"]:
        res = objective(val_frame, rule_smoothed("val", int(confirm)), switch_penalty, step_ms=bar_ms)
        rule_smooth_search.append({"confirm_bars": int(confirm), **res})
    best_rule_confirm = max(rule_smooth_search, key=lambda r: r["score"])["confirm_bars"]
    for s in eval_splits:
        predictions[s]["rule_momentum"] = momentum_rule(scores[ready_masks[s]], best_thr)
        predictions[s]["rule_momentum_smoothed"] = rule_smoothed(s, best_rule_confirm)
    log(f"rule threshold={best_thr} confirm_bars={best_rule_confirm}")

    if not baselines_only:
        # 3. ML: кандидаты на train (stride-подвыборка), выбор по macro F1 на val
        ml_cfg = cfg["ml"]
        train_idx = np.flatnonzero(ready_masks["train"] & labelled)
        train_idx = train_idx[stride_sample(len(train_idx), int(cfg.get("max_train_rows", 2_000_000)))]
        X_train = data.loc[train_idx, feature_names]
        y_fit = data.loc[train_idx, "label"].to_numpy(dtype=int)
        X_val = data.loc[ready_masks["val"], feature_names]

       # 3a. Линейный ML baseline: LogisticRegression
        logreg_search, best_logreg = [], None
        for params in ml_cfg.get("logreg_candidates", [{"C": 1.0, "max_iter": 300}]):
            lr_model = DirectionModel(
                feature_names, params, ml_cfg.get("class_weight", "balanced"), seed, estimator_type="logreg"
            )
            t0 = time.time()
            lr_model.fit(X_train, y_fit)
            res = objective(val_frame, lr_model.predict_raw(X_val), switch_penalty, step_ms=bar_ms)
            logreg_search.append({"estimator": "logreg", "params": params, **res, "fit_seconds": round(time.time() - t0, 2)})
            log(f"logreg candidate {params} val_macro_f1={res['macro_f1']:.4f}")
            if best_logreg is None or res["macro_f1"] > best_logreg[1]:
                best_logreg = (lr_model, res["macro_f1"])
        lr_model = best_logreg[0]

        lr_val_proba = proba_sequence(lr_model, "val")
        val_sequence = data.loc[masks["val"]]
        best_lr_smooth = None
        for params in smoothing_grid(cfg["smoothing"]):
            out, _ = smooth_probabilities(lr_val_proba, val_sequence["symbol"].to_numpy(),
                                          val_sequence["timestamp"].to_numpy(dtype="int64"), params, step_ms=bar_ms)
            res = objective(val_frame, out[ready[masks["val"]]], switch_penalty, step_ms=bar_ms)
            if best_lr_smooth is None or res["score"] > best_lr_smooth[1]:
                best_lr_smooth = (params, res["score"])
        lr_model.smoothing = best_lr_smooth[0]
        for s in eval_splits:
            proba = lr_val_proba if s == "val" else proba_sequence(lr_model, s)
            sequence_s = data.loc[masks[s]]
            predictions[s]["logreg_raw"] = lr_model.predict_raw(data.loc[ready_masks[s], feature_names])
            smoothed, _ = smooth_probabilities(proba, sequence_s["symbol"].to_numpy(),
                                               sequence_s["timestamp"].to_numpy(dtype="int64"),
                                               lr_model.smoothing, step_ms=bar_ms)
            predictions[s]["logreg_smoothed"] = smoothed[ready[masks[s]]]

        # 3b. Основной нелинейный кандидат: HistGradientBoosting
        ml_search, best = [], None
        for params in ml_cfg["candidates"]:
            model = DirectionModel(
                feature_names, params, ml_cfg.get("class_weight", "balanced"), seed, estimator_type="hgb"
            )
            t0 = time.time()
            model.fit(X_train, y_fit)
            res = objective(val_frame, model.predict_raw(X_val), switch_penalty, step_ms=bar_ms)
            ml_search.append({"estimator": "hgb", "params": params, **res, "fit_seconds": round(time.time() - t0, 2)})
            log(f"hgb candidate {params} val_macro_f1={res['macro_f1']:.4f}")
            if best is None or res["macro_f1"] > best[1]:
                best = (model, res["macro_f1"])
        model = best[0]

        # 4. сглаживание по val
        val_proba = proba_sequence(model, "val")
        smooth_search, best_smooth = [], None
        for params in smoothing_grid(cfg["smoothing"]):
            out, _ = smooth_probabilities(val_proba, val_sequence["symbol"].to_numpy(),
                                          val_sequence["timestamp"].to_numpy(dtype="int64"), params, step_ms=bar_ms)
            res = objective(val_frame, out[ready[masks["val"]]], switch_penalty, step_ms=bar_ms)
            smooth_search.append({**params.to_dict(), **res})
            if best_smooth is None or res["score"] > best_smooth[1]:
                best_smooth = (params, res["score"])
        model.smoothing = best_smooth[0]
        log(f"smoothing={model.smoothing.to_dict()}")

        for s in eval_splits:
            proba = val_proba if s == "val" else proba_sequence(model, s)
            sequence_s = data.loc[masks[s]]
            ready_proba = proba[ready[masks[s]]]
            predictions[s]["ml_raw"] = np.asarray((-1, 0, 1), dtype=np.int8)[ready_proba.argmax(axis=1)]
            smoothed, low = smooth_probabilities(proba, sequence_s["symbol"].to_numpy(),
                                                 sequence_s["timestamp"].to_numpy(dtype="int64"),
                                                 model.smoothing, step_ms=bar_ms)
            predictions[s]["ml_smoothed"] = smoothed[ready[masks[s]]]
            predictions[s]["_low_confidence_share"] = np.array([low[ready[masks[s]]].mean()])

    # 5. метрики
    metrics: dict[str, dict] = {}
    for s in eval_splits:
        frame_s = part(s)
        metrics[s] = {}
        for name, pred in predictions[s].items():
            if name.startswith("_"):
                continue
            frame_s["pred"] = pred
            metrics[s][name] = evaluate_predictions(
                frame_s, "pred", short_run_bars, step_ms=bar_ms
            )
        if "ml_smoothed" in metrics[s]:
            metrics[s]["ml_smoothed"]["low_confidence_share"] = float(
                predictions[s]["_low_confidence_share"][0])

    # 6. сохранение
    created = datetime.now(timezone.utc).isoformat()
    manifests_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    dataset_files = [{"path": _relative(f), "sha256": sha256_file(f)} for f in files]

    baseline_names = ["majority", "stratified_random", "rule_momentum", "rule_momentum_smoothed"]
    baselines_report = {
        "timeframe": tf, "created_at": created, "git_commit": git_commit(),
        "dataset": {"files": dataset_files, **summary},
        "label_definition": file_info(label_definition),
        "test_evaluated": evaluate_test,
        "rule_selection": {"threshold": best_thr, "confirm_bars": best_rule_confirm,
                           "threshold_search_val": rule_search,
                           "confirm_search_val": rule_smooth_search,
                           "horizon": rule_cfg["horizon"],
                           "volatility_window": rule_cfg["volatility_window"]},
        "majority": majority.to_dict(),
        "headline": {s: _headline({n: metrics[s][n] for n in baseline_names})
                     for s in eval_splits},
        "metrics": {s: {n: metrics[s][n] for n in baseline_names} for s in eval_splits},
    }
    (reports_dir / f"baselines_{tf}.json").write_text(
        json.dumps(baselines_report, ensure_ascii=False, indent=2), encoding="utf-8")
    if baselines_only:
        log(f"done (baselines only) in {time.time() - started:.1f}s")
        return {"baselines": baselines_report}

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model.metadata = {"model_version": version, "timeframe": tf, "created_at": created,
                      "feature_schema": schema_info}
    artifact_path = artifacts_dir / f"model_{tf}_{version.split('-')[-1]}.joblib"
    artifact_sha = model.save(artifact_path)

    manifest = {
        "model_version": version,
        "timeframe": tf,
        "task": "direction-state",
        "format_version": "direction-model/1",
        "created_at": created,
        "git_commit": git_commit(),
        "artifact": {"path": _relative(artifact_path), "sha256": artifact_sha},
        "estimator": "sklearn.HistGradientBoostingClassifier",
        "params": model.params,
        "class_weight": model.class_weight,
        "seed": seed,
        "output_mapping": {str(k): v for k, v in CLASS_NAMES.items()},
        "proba_columns": ["SELL_HOLD", "NEUTRAL", "BUY_HOLD"],
        "smoothing": model.smoothing.to_dict(),
        "feature_names": feature_names,
        "feature_schema": schema_info,
        "label_definition": file_info(label_definition),
        "dataset": {"files": dataset_files, **summary},
        "train_rows_used": int(len(train_idx)),
        "selection": {"metric": "val macro_f1 (raw) -> smoothing by objective",
                      "switch_penalty": switch_penalty},
        "val_summary": _headline(metrics["val"]),
        "test_evaluated": evaluate_test,
        "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                        "pandas": pd.__version__, "numpy": np.__version__},
        "config": cfg,
    }
    (manifests_dir / f"model_{tf}_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    model_report = {
        "model_version": version, "timeframe": tf, "created_at": created,
        "ml_search_val": ml_search,
        "logreg_search_val": logreg_search,
        "smoothing_search_val": smooth_search,
        "headline": {s: _headline(metrics[s]) for s in eval_splits},
        "metrics": metrics,
    }
    (reports_dir / f"model_{tf}_metrics.json").write_text(
        json.dumps(model_report, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"done in {time.time() - started:.1f}s artifact={artifact_path}")
    return {"manifest": manifest, "baselines": baselines_report, "model": model_report}


def _relative(path: Path) -> str:
    """Путь относительно корня проекта (если внутри него), чтобы manifest не зависел от машины."""
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _headline(split_metrics: dict) -> dict:
    """Короткая сравнительная таблица по моделям для README/презентации."""
    rows = {}
    for name, m in split_metrics.items():
        stab = m["stability"]
        rows[name] = {
            "macro_f1": round(m["classification"]["macro_f1"], 4),
            "switches_per_1000": round(stab["switches_per_1000_bars"], 2),
            "switch_ratio_vs_labels": stab.get("switch_ratio_vs_labels"),
            "mean_run_BUY": stab["mean_run_length"]["BUY_HOLD"],
            "mean_run_SELL": stab["mean_run_length"]["SELL_HOLD"],
            "short_run_share": stab["short_directional_run_share"],
            "false_entry_rate": stab.get("false_entry_rate"),
            "lag_median": stab.get("lag", {}).get("median"),
            "detected_share": stab.get("lag", {}).get("detected_share"),
        }
    return rows


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train direction-state baselines and ML model.")
    parser.add_argument("--dataset", type=Path, required=True,
                        help="Parquet (или папка) с features + label + split.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/models_1m.yaml")
    parser.add_argument("--feature-schema", type=Path, default=None)
    parser.add_argument("--label-definition", type=Path, default=None)
    parser.add_argument("--artifacts-dir", type=Path, default=PROJECT_ROOT / "artifacts")
    parser.add_argument("--manifests-dir", type=Path, default=PROJECT_ROOT / "manifests")
    parser.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Финальная оценка на test. Запускать один раз после фиксации параметров.")
    parser.add_argument("--baselines-only", action="store_true",
                        help="Только majority/stratified/rule (T-08): признаки не нужны.")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    result = run(args.dataset, args.config, args.feature_schema, args.label_definition,
                 args.artifacts_dir, args.manifests_dir, args.reports_dir, args.evaluate_test,
                 args.baselines_only)
    print(json.dumps(result["baselines"]["headline"] if args.baselines_only
                     else result["model"]["headline"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
