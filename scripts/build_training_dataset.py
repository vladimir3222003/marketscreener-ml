import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_data_contract
from src.evaluation.temporal_split import split_from_config
from src.features.feature_builder import (
    INPUT,
    KEY,
    VERSION_WITH_RD,
    build_offline,
    get_feature_names,
)
from src.models.contract import validate_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Сборка обучающего датасета direction-state 1m")
    parser.add_argument("--canonical-dir", type=Path, default=None)
    parser.add_argument("--labels-path", type=Path, default=PROJECT_ROOT / "data/labels/direction_1m.parquet")
    parser.add_argument("--validation-config", type=Path, default=PROJECT_ROOT / "configs/validation.yaml")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data/processed/direction_1m_dataset.parquet")
    parser.add_argument("--rd-schema-out", type=Path, default=PROJECT_ROOT / "manifests/feature-schema-rd.json")
    args = parser.parse_args()

    data_cfg = load_data_contract()
    canonical_dir = args.canonical_dir or data_cfg["resolved_paths"]["canonical_dir"]

    parquet_files = sorted(canonical_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"Parquet файлы не найдены в {canonical_dir}")

    print(f"Чтение {len(parquet_files)} канонических файлов...")
    raw_df = pd.concat(
        (pd.read_parquet(p, columns=KEY + INPUT) for p in parquet_files),
        ignore_index=True,
    )
    raw_df = raw_df.sort_values(KEY, kind="mergesort").reset_index(drop=True)

    print("Расчёт 16 причинных признаков (12 OHLCV + 4 RD)...")
    features_df = build_offline(raw_df, include_rd=True)
    features_df["close"] = raw_df["close"].to_numpy()

    print(f"Присоединение меток из {args.labels_path}...")
    labels_df = pd.read_parquet(
        args.labels_path,
        columns=["symbol", "timestamp", "label", "label_available_timestamp", "is_valid_label"],
    )
    labels_df.loc[~labels_df["is_valid_label"], "label"] = pd.NA
    labels_df = labels_df.drop(columns=["is_valid_label"])

    merged = pd.merge(features_df, labels_df, on=KEY, how="inner", validate="one_to_one")

    print("Применение хронологического разбиения (train / purge / val / test)...")
    dataset, split_summary = split_from_config(merged, str(args.validation_config))

    all_features = get_feature_names(include_rd=True)
    dataset = validate_dataset(dataset, all_features)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(args.output, index=False)

    # Сохраняем схему v1.1.0 (с RD) для двойного прогона в train.py
    rd_schema = {
        "version": VERSION_WITH_RD,
        "timeframe": "1m",
        "lookbackSteps": 64,
        "featureColumns": INPUT,
        "features": all_features,
        "order": "oldest first, closed bars only",
        "rd_value": "included (rd_value, rd_diff_1, rd_diff_5, rd_mean_10)",
    }
    args.rd_schema_out.parent.mkdir(parents=True, exist_ok=True)
    args.rd_schema_out.write_text(json.dumps(rd_schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Датасет сохранён: {args.output} ({len(dataset)} строк)")
    print("Сводка по сплитам:", json.dumps(split_summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
