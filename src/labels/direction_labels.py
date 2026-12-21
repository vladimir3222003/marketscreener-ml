from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from numpy.lib.stride_tricks import sliding_window_view

FORBIDDEN_COLUMNS = ("signal_barrier", "custom_label")
REQUIRED_COLUMNS = ("timestamp", "symbol", "open", "high", "low", "close")
CLASS_NAMES: dict[int, str] = {
    -1: "SELL_HOLD",
    0: "NEUTRAL",
    1: "BUY_HOLD",
}

_LABEL_NAME_LUT = np.array(["SELL_HOLD", "NEUTRAL", "BUY_HOLD", None], dtype=object)
_EXCLUDE_REASON_LUT = np.array(
    [
        None,
        "gap_in_horizon",
        "invalid_price_in_horizon",
        "warmup_volatility_window",
        "insufficient_future_bars",
    ],
    dtype=object,
)
_STATE_REASON_LUT = np.array(
    [
        None,
        "within_deadband",
        "failed_stability",
        "sustained_up",
        "sustained_down",
    ],
    dtype=object,
)


@dataclass(frozen=True)
class DirectionLabelConfig:
    label_schema_version: str = "1.0.0"
    task: str = "direction-state"
    timeframe: str = "1m"
    bar_duration_ms: int = 60_000
    timestamp_semantics: str = "bar_open"
    horizon_bars: int = 10
    deadband_mode: str = "causal_volatility"
    fixed_deadband: float = 0.0015
    volatility_window_bars: int = 60
    volatility_min_periods: int = 20
    volatility_multiplier: float = 0.75
    min_deadband: float = 0.0005
    min_directional_ratio: float = 0.70
    max_adverse_to_return_ratio: float = 0.50
    min_efficiency_ratio: float = 0.35
    include_rd: bool = False  # <-- добавлено поле include_rd для режима использования rd_value в признаках

    def validate(self) -> None:
        if self.horizon_bars < 1:
            raise ValueError("horizon_bars должен быть >= 1")
        if self.bar_duration_ms <= 0:
            raise ValueError("bar_duration_ms должен быть > 0")
        if self.timestamp_semantics not in {"bar_open", "bar_close"}:
            raise ValueError("timestamp_semantics должен быть 'bar_open' или 'bar_close'")
        if self.deadband_mode not in {"fixed", "causal_volatility"}:
            raise ValueError("deadband_mode должен быть 'fixed' или 'causal_volatility'")
        if self.fixed_deadband < 0 or self.min_deadband < 0:
            raise ValueError("Пороги deadband не могут быть отрицательными")
        if self.volatility_window_bars < 2 or self.volatility_min_periods < 2:
            raise ValueError("Окно волатильности и min_periods должны быть >= 2")
        if not (0.0 <= self.min_directional_ratio <= 1.0):
            raise ValueError("min_directional_ratio должен быть в [0, 1]")
        if self.max_adverse_to_return_ratio < 0:
            raise ValueError("max_adverse_to_return_ratio должен быть >= 0")
        if not (0.0 <= self.min_efficiency_ratio <= 1.0):
            raise ValueError("min_efficiency_ratio должен быть в [0, 1]")


def load_config(config_path: Path) -> DirectionLabelConfig:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    cfg = DirectionLabelConfig(**raw)
    cfg.validate()
    return cfg


def _read_single_parquet(path: Path) -> pd.DataFrame:
    # Читаем с диска только обязательные колонки, физически не загружая signal_barrier / custom_label
    try:
        return pd.read_parquet(path, columns=list(REQUIRED_COLUMNS))
    except Exception:
        df = pd.read_parquet(path)
        return df.drop(columns=list(FORBIDDEN_COLUMNS), errors="ignore")


def load_market_data(input_path: Path) -> pd.DataFrame:
    if not input_path.exists():
        raise FileNotFoundError(f"Входной путь не найден: {input_path}")

    if input_path.is_dir():
        parquet_files = sorted(p for p in input_path.rglob("*.parquet") if p.is_file())
        if parquet_files:
            return pd.concat((_read_single_parquet(p) for p in parquet_files), ignore_index=True)

        csv_files = sorted(p for p in input_path.rglob("*.csv") if p.is_file())
        if csv_files:
            usecols = lambda c: c not in FORBIDDEN_COLUMNS
            return pd.concat(
                (pd.read_csv(p, usecols=usecols, low_memory=False) for p in csv_files),
                ignore_index=True,
            )

        raise FileNotFoundError(f"В папке {input_path} не найдено ни *.parquet, ни *.csv файлов")

    suffix = input_path.suffix.lower()
    if suffix == ".parquet":
        return _read_single_parquet(input_path)
    if suffix == ".csv":
        return pd.read_csv(input_path, usecols=lambda c: c not in FORBIDDEN_COLUMNS, low_memory=False)
    raise ValueError(f"Неподдерживаемый формат файла: {suffix}")


def _sanitize_input(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    dropped_forbidden = [c for c in FORBIDDEN_COLUMNS if c in df.columns]
    keep_cols = [c for c in REQUIRED_COLUMNS if c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Во входных данных отсутствуют обязательные колонки: {missing}")

    work = df.loc[:, keep_cols].copy()
    total_rows = len(work)

    work["symbol"] = work["symbol"].astype("string")
    for col in ("timestamp", "open", "high", "low", "close"):
        work[col] = pd.to_numeric(work[col], errors="coerce")

    null_key_mask = work["symbol"].isna() | work["timestamp"].isna()
    null_key_rows = int(null_key_mask.sum())
    if null_key_rows > 0:
        work = work.loc[~null_key_mask].copy()

    work["timestamp"] = work["timestamp"].astype("int64")
    work = work.sort_values(["symbol", "timestamp"], kind="mergesort")

    dup_mask = work.duplicated(subset=["symbol", "timestamp"], keep="first")
    duplicate_rows = int(dup_mask.sum())
    if duplicate_rows > 0:
        work = work.loc[~dup_mask]

    work = work.reset_index(drop=True)

    quality_stats = {
        "total_input_rows": int(total_rows),
        "dropped_forbidden_columns_count": len(dropped_forbidden),
        "dropped_null_key_rows": null_key_rows,
        "dropped_duplicate_key_rows": duplicate_rows,
        "unique_timeline_rows": int(len(work)),
    }
    return work, quality_stats


def _compute_causal_deadband(
    ts: np.ndarray,
    close: np.ndarray,
    cfg: DirectionLabelConfig,
) -> np.ndarray:
    n = len(ts)
    if cfg.deadband_mode == "fixed":
        return np.full(n, cfg.fixed_deadband, dtype=np.float64)

    # Строго каузальная волатильность по прошлым непрерывным 1m доходностям (без t+1)
    prev_contiguous = np.empty(n, dtype=bool)
    prev_contiguous[0] = False
    prev_contiguous[1:] = np.diff(ts) == cfg.bar_duration_ms

    prev_close = np.empty(n, dtype=np.float64)
    prev_close[0] = np.nan
    prev_close[1:] = close[:-1]

    valid_ret = (
        prev_contiguous
        & np.isfinite(close)
        & np.isfinite(prev_close)
        & (close > 0.0)
        & (prev_close > 0.0)
    )
    ret_1m = np.full(n, np.nan, dtype=np.float64)
    ret_1m[valid_ret] = (close[valid_ret] - prev_close[valid_ret]) / prev_close[valid_ret]

    rolling_std = np.full(n, np.nan, dtype=np.float64)
    segment_starts = np.r_[0, np.flatnonzero(np.diff(ts) != cfg.bar_duration_ms) + 1]
    segment_ends = np.r_[segment_starts[1:], n]
    for start, stop in zip(segment_starts, segment_ends):
        rolling_std[start:stop] = (
            pd.Series(ret_1m[start:stop])
            .rolling(window=cfg.volatility_window_bars, min_periods=cfg.volatility_min_periods)
            .std(ddof=1)
            .to_numpy(dtype=np.float64)
        )
    scaled = cfg.volatility_multiplier * rolling_std * np.sqrt(cfg.horizon_bars)
    return np.where(np.isfinite(scaled), np.maximum(cfg.min_deadband, scaled), np.nan)


def _label_single_symbol(grp: pd.DataFrame, cfg: DirectionLabelConfig) -> pd.DataFrame:
    symbol = str(grp["symbol"].iloc[0])
    ts = grp["timestamp"].to_numpy(dtype=np.int64)
    high = grp["high"].to_numpy(dtype=np.float64)
    low = grp["low"].to_numpy(dtype=np.float64)
    close = grp["close"].to_numpy(dtype=np.float64)

    n = len(ts)
    h = cfg.horizon_bars
    step_ms = cfg.bar_duration_ms
    avail_offset_ms = step_ms if cfg.timestamp_semantics == "bar_open" else 0

    label_vals = np.full(n, np.nan, dtype=np.float64)
    label_name_code = np.full(n, 3, dtype=np.int8)  # 3 -> None
    avail_ts = np.full(n, np.nan, dtype=np.float64)
    is_valid = np.zeros(n, dtype=bool)
    exclude_code = np.zeros(n, dtype=np.int8)
    state_code = np.zeros(n, dtype=np.int8)
    deadband_all = _compute_causal_deadband(ts, close, cfg)
    fwd_ret_all = np.full(n, np.nan, dtype=np.float64)

    if n <= h:
        exclude_code[:] = 4  # insufficient_future_bars
    else:
        m = n - h
        exclude_code[m:] = 4

        ts_win = sliding_window_view(ts, h + 1)
        high_win = sliding_window_view(high, h + 1)
        low_win = sliding_window_view(low, h + 1)
        close_win = sliding_window_view(close, h + 1)

        no_gaps = np.all(np.diff(ts_win, axis=1) == step_ms, axis=1)
        prices_ok = (
            np.isfinite(close_win)
            & np.isfinite(high_win)
            & np.isfinite(low_win)
            & (close_win > 0.0)
            & (high_win > 0.0)
            & (low_win > 0.0)
            & (high_win >= low_win)
        ).all(axis=1)

        deadband_m = deadband_all[:m]
        deadband_ok = np.isfinite(deadband_m)

        valid_m = no_gaps & prices_ok & deadband_ok
        is_valid[:m] = valid_m

        exc_m = np.zeros(m, dtype=np.int8)
        exc_m[~deadband_ok] = 3  # warmup_volatility_window
        exc_m[~prices_ok] = 2    # invalid_price_in_horizon
        exc_m[~no_gaps] = 1      # gap_in_horizon (высший приоритет)
        exclude_code[:m] = exc_m

        avail_ts_m = ts_win[:, -1] + avail_offset_ms
        avail_ts[:m] = np.where(valid_m, avail_ts_m, np.nan)

        if np.any(valid_m):
            c0 = np.where(valid_m, close_win[:, 0], 1.0)
            c_h = np.where(valid_m, close_win[:, -1], 1.0)
            c_fut = np.where(valid_m[:, None], close_win[:, 1:], 1.0)
            h_fut = np.where(valid_m[:, None], high_win[:, 1:], 1.0)
            l_fut = np.where(valid_m[:, None], low_win[:, 1:], 1.0)
            c_win_safe = np.where(valid_m[:, None], close_win, 1.0)

            fwd_ret = (c_h - c0) / c0
            fwd_ret_all[:m] = np.where(valid_m, fwd_ret, np.nan)

            up_ratio = np.mean(c_fut > c0[:, None], axis=1)
            down_ratio = np.mean(c_fut < c0[:, None], axis=1)

            min_low_ret = (np.min(l_fut, axis=1) - c0) / c0
            max_high_ret = (np.max(h_fut, axis=1) - c0) / c0
            max_adverse_limit = cfg.max_adverse_to_return_ratio * np.abs(fwd_ret)

            path_len = np.sum(np.abs(np.diff(c_win_safe, axis=1)), axis=1)
            efficiency = np.divide(
                np.abs(c_h - c0),
                path_len,
                out=np.zeros_like(path_len),
                where=path_len > 0.0,
            )

            above_db = fwd_ret >= deadband_m
            below_db = fwd_ret <= -deadband_m

            buy_stable = (
                above_db
                & (up_ratio >= cfg.min_directional_ratio)
                & (min_low_ret >= -max_adverse_limit)
                & (efficiency >= cfg.min_efficiency_ratio)
            )
            sell_stable = (
                below_db
                & (down_ratio >= cfg.min_directional_ratio)
                & (max_high_ret <= max_adverse_limit)
                & (efficiency >= cfg.min_efficiency_ratio)
            )

            lbl_m = np.zeros(m, dtype=np.int8)
            lbl_m[buy_stable] = 1
            lbl_m[sell_stable] = -1

            st_m = np.ones(m, dtype=np.int8)  # 1 -> within_deadband
            st_m[(above_db | below_db) & ~(buy_stable | sell_stable)] = 2  # failed_stability
            st_m[buy_stable] = 3   # sustained_up
            st_m[sell_stable] = 4  # sustained_down

            label_vals[:m] = np.where(valid_m, lbl_m, np.nan)
            label_name_code[:m] = np.where(valid_m, lbl_m + 1, 3)
            state_code[:m] = np.where(valid_m, st_m, 0)

    return pd.DataFrame(
        {
            "symbol": pd.Series(np.full(n, symbol, dtype=object), dtype="string"),
            "timestamp": ts,
            "label": pd.array(label_vals, dtype="Int8"),
            "label_name": pd.Series(_LABEL_NAME_LUT[label_name_code], dtype="string"),
            "label_available_timestamp": pd.array(avail_ts, dtype="Int64"),
            "is_valid_label": is_valid,
            "exclude_reason": pd.Series(_EXCLUDE_REASON_LUT[exclude_code], dtype="string"),
            "state_reason": pd.Series(_STATE_REASON_LUT[state_code], dtype="string"),
            "deadband_used": np.where(is_valid, deadband_all, np.nan),
            "diag_forward_return": fwd_ret_all,
        }
    )


def _compute_global_run_stats(labels_df: pd.DataFrame, step_ms: int) -> dict[str, Any]:
    valid = labels_df.loc[labels_df["is_valid_label"], ["symbol", "timestamp", "label"]]
    if valid.empty:
        return {"mean_state_duration_bars": {}, "contiguous_switch_rate": None}

    sym = valid["symbol"].to_numpy()
    ts = valid["timestamp"].to_numpy(dtype=np.int64)
    lbl = valid["label"].to_numpy(dtype=np.int8)

    same_sym = sym[1:] == sym[:-1]
    is_contiguous = same_sym & (np.diff(ts) == step_ms)
    label_changed = lbl[1:] != lbl[:-1]

    new_run = np.empty(len(lbl), dtype=bool)
    new_run[0] = True
    new_run[1:] = (~is_contiguous) | label_changed
    run_ids = np.cumsum(new_run)

    run_starts = np.flatnonzero(new_run)
    run_lengths = np.diff(np.append(run_starts, len(lbl)))
    run_labels = lbl[run_starts]

    mean_dur: dict[str, float] = {}
    for code, name in CLASS_NAMES.items():
        mask = run_labels == code
        if np.any(mask):
            mean_dur[name] = round(float(run_lengths[mask].mean()), 2)

    contiguous_pairs = int(is_contiguous.sum())
    switches = int((is_contiguous & label_changed).sum())
    switch_rate = round(switches / contiguous_pairs, 6) if contiguous_pairs > 0 else None

    return {
        "mean_state_duration_bars": mean_dur,
        "contiguous_switch_rate": switch_rate,
    }


def _summarize_labels(
    labels_df: pd.DataFrame,
    quality_stats: dict[str, int],
    cfg: DirectionLabelConfig,
) -> dict[str, Any]:
    valid_df = labels_df.loc[labels_df["is_valid_label"]]
    excluded_df = labels_df.loc[~labels_df["is_valid_label"]]

    total = len(labels_df)
    valid_count = len(valid_df)
    excluded_count = len(excluded_df)

    class_counts: dict[str, int] = {}
    class_shares: dict[str, float] = {}
    for code, name in CLASS_NAMES.items():
        cnt = int((valid_df["label"] == code).sum())
        class_counts[name] = cnt
        class_shares[name] = round(cnt / valid_count, 6) if valid_count > 0 else 0.0

    excluded_by_reason = {
        str(k): int(v)
        for k, v in excluded_df["exclude_reason"].value_counts(dropna=False).items()
    }
    state_reasons = {
        str(k): int(v)
        for k, v in valid_df["state_reason"].value_counts(dropna=False).items()
    }
    run_stats = _compute_global_run_stats(labels_df, step_ms=cfg.bar_duration_ms)

    return {
        "input_quality": quality_stats,
        "unique_symbols": int(labels_df["symbol"].nunique()) if total > 0 else 0,
        "total_timeline_rows": int(total),
        "valid_labeled_rows": int(valid_count),
        "excluded_rows": int(excluded_count),
        "valid_coverage_ratio": round(valid_count / total, 6) if total > 0 else 0.0,
        "all_three_classes_present": all(c > 0 for c in class_counts.values()),
        "class_counts": class_counts,
        "class_shares": class_shares,
        "state_reason_counts": state_reasons,
        "excluded_by_reason": excluded_by_reason,
        **run_stats,
    }


def build_label_definition_manifest(
    cfg: DirectionLabelConfig,
    summary_stats: dict[str, Any],
    source_reference: str | None = None,
) -> dict[str, Any]:
    avail_formula = (
        "timestamp[t + horizon_bars] + bar_duration_ms"
        if cfg.timestamp_semantics == "bar_open"
        else "timestamp[t + horizon_bars]"
    )
    min_purge = cfg.horizon_bars + (1 if cfg.timestamp_semantics == "bar_open" else 0)
    return {
        "label_schema_version": cfg.label_schema_version,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": cfg.task,
        "timeframe": cfg.timeframe,
        "source_reference": source_reference,
        "classes": {str(k): v for k, v in CLASS_NAMES.items()},
        "forbidden_columns": list(FORBIDDEN_COLUMNS),
        "parameters": asdict(cfg),
        "temporal_contract": {
            "timestamp_semantics": cfg.timestamp_semantics,
            "label_available_timestamp_formula": avail_formula,
            "min_required_purge_bars": min_purge,
            "uses_future_bars_for_target_only": True,
            "uses_future_bars_for_deadband": False,
        },
        "edge_case_policy": {
            "gap_in_horizon": "exclude (is_valid_label=False); бары через разрыв (включая выпавший день) не склеиваются",
            "insufficient_future_bars": "exclude (последние horizon_bars баров каждого инструмента)",
            "invalid_price_in_horizon": "exclude (NaN, <=0 или high < low внутри окна [t, t+H])",
            "warmup_volatility_window": "exclude (недостаточно прошлых непрерывных баров для causal_volatility)",
            "duplicate_timestamp": "дедупликация с keep='first' до расчёта окна; счётчик фиксируется в input_quality",
            "failed_stability": "присваивается класс 0 (NEUTRAL), причина фиксируется в state_reason",
        },
        "output_columns_contract": {
            "primary_key": ["symbol", "timestamp"],
            "modeling_target": "label",
            "diagnostic_only_never_use_as_feature": [
                "diag_forward_return",
                "state_reason",
                "label_available_timestamp",
            ],
        },
        "summary_stats": summary_stats,
    }


def generate_direction_labels(
    df: pd.DataFrame,
    cfg: DirectionLabelConfig,
    source_reference: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    cfg.validate()
    clean_df, quality_stats = _sanitize_input(df)

    if clean_df.empty:
        empty_out = pd.DataFrame(
            {
                "symbol": pd.Series(dtype="string"),
                "timestamp": pd.Series(dtype="int64"),
                "label": pd.Series(dtype="Int8"),
                "label_name": pd.Series(dtype="string"),
                "label_available_timestamp": pd.Series(dtype="Int64"),
                "is_valid_label": pd.Series(dtype="bool"),
                "exclude_reason": pd.Series(dtype="string"),
                "state_reason": pd.Series(dtype="string"),
                "deadband_used": pd.Series(dtype="float64"),
                "diag_forward_return": pd.Series(dtype="float64"),
            }
        )
        summary = _summarize_labels(empty_out, quality_stats, cfg)
        return empty_out, build_label_definition_manifest(cfg, summary, source_reference)

    parts = [
        _label_single_symbol(grp, cfg)
        for _, grp in clean_df.groupby("symbol", sort=True)
    ]
    labels_df = pd.concat(parts, ignore_index=True)
    summary = _summarize_labels(labels_df, quality_stats, cfg)
    manifest = build_label_definition_manifest(cfg, summary, source_reference)
    return labels_df, manifest


def summarize_train_split_calibration(
    labels_df: pd.DataFrame,
    train_ratio: float = 0.70,
    purge_minutes: int = 10,
    bar_duration_ms: int = 60_000,
) -> dict[str, Any]:
    """Сводка по распределению и квантилям |fwd_ret| строго на train (по правилам src/data/splitting.py)."""
    unique_ts = np.sort(labels_df["timestamp"].unique())
    if len(unique_ts) < 20:
        return {"train_valid_rows": 0}

    val_start = int(unique_ts[int(len(unique_ts) * train_ratio)])
    train_cutoff = val_start - purge_minutes * bar_duration_ms

    train_mask = (
        labels_df["is_valid_label"]
        & (labels_df["timestamp"] < train_cutoff)
        & (labels_df["label_available_timestamp"] <= val_start)
    )
    train_df = labels_df.loc[train_mask]
    if train_df.empty:
        return {"train_valid_rows": 0, "val_start_ts_ms": val_start}

    abs_ret = train_df["diag_forward_return"].abs().dropna()
    qs = [0.25, 0.35, 0.50, 0.60, 0.70, 0.80]
    counts = {name: int((train_df["label"] == code).sum()) for code, name in CLASS_NAMES.items()}
    n = len(train_df)

    return {
        "val_start_ts_ms": val_start,
        "train_cutoff_ts_ms": train_cutoff,
        "train_valid_rows": int(n),
        "train_class_shares": {k: round(v / n, 4) for k, v in counts.items()},
        "train_abs_fwd_return_quantiles": {
            f"q{int(q * 100)}": round(float(abs_ret.quantile(q)), 6) for q in qs
        },
    }


def save_labels(labels_df: pd.DataFrame, output_path: Path, include_diagnostics: bool) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    to_save = labels_df if include_diagnostics else labels_df.drop(columns=["diag_forward_return"])

    suffix = output_path.suffix.lower()
    if suffix == ".parquet":
        to_save.to_parquet(output_path, index=False)
    elif suffix == ".csv":
        to_save.to_csv(output_path, index=False)
    else:
        raise ValueError(f"Неподдерживаемый формат вывода: {suffix}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Генератор целевых меток direction-state 1m (T-06)")
    parser.add_argument("--input", type=Path, default=Path("data/processed"), help="Папка с *.parquet/*.csv или файл")
    parser.add_argument("--config", type=Path, default=Path("configs/direction.yaml"))
    parser.add_argument("--output", type=Path, default=Path("data/labels/direction_1m.parquet"))
    parser.add_argument("--manifest-out", type=Path, default=Path("manifests/label-definition.json"))
    parser.add_argument("--include-diagnostics", action="store_true")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--purge-minutes", type=int, default=10)
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_df = load_market_data(args.input)
    labels_df, manifest = generate_direction_labels(
        raw_df,
        cfg,
        source_reference=args.input.as_posix(),
    )

    save_labels(labels_df, args.output, include_diagnostics=args.include_diagnostics)
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    stats = manifest["summary_stats"]
    print(f"Сохранено меток: {args.output} ({stats['valid_labeled_rows']} / {stats['total_timeline_rows']} валидных)")
    print(f"Классы (all): {stats['class_counts']} ({stats['class_shares']})")
    print(f"Длительность состояний (баров): {stats['mean_state_duration_bars']}, switch_rate={stats['contiguous_switch_rate']}")
    print(f"Исключения: {stats['excluded_by_reason']}")

    train_cal = summarize_train_split_calibration(
        labels_df,
        train_ratio=args.train_ratio,
        purge_minutes=args.purge_minutes,
        bar_duration_ms=cfg.bar_duration_ms,
    )
    print("Статистика строго на train:", json.dumps(train_cal, ensure_ascii=False))


if __name__ == "__main__":
    main()