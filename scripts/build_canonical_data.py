import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ConfigError, load_data_contract, resolve_path
from src.data.canonical import build_canonical_data


def main() -> int:
    parser = argparse.ArgumentParser(description="Построение Canonical Data из исходных CSV MarketScreener")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/data.yaml",
        help="Путь к контракту данных (configs/data.yaml)",
    )
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--manifest-path", type=Path, default=None)
    parser.add_argument("--report-path", type=Path, default=None)
    args = parser.parse_args()

    try:
        contract = load_data_contract(args.config)
        paths = contract["resolved_paths"]
    except (OSError, ConfigError) as error:
        parser.exit(2, f"Ошибка загрузки конфигурации {args.config}: {error}\n")

    raw_dir = resolve_path(args.raw_dir) if args.raw_dir else paths["raw_dir"]
    output_dir = resolve_path(args.output_dir) if args.output_dir else paths["canonical_dir"]
    manifest_path = resolve_path(args.manifest_path) if args.manifest_path else paths["canonical_manifest"]
    report_path = resolve_path(args.report_path) if args.report_path else paths["canonical_report"]

    try:
        manifest = build_canonical_data(
            raw_dir=raw_dir,
            output_dir=output_dir,
            manifest_path=manifest_path,
            report_path=report_path,
        )
    except (ImportError, OSError, ValueError) as error:
        parser.exit(2, f"Не удалось построить Canonical Data: {error}\n")

    print(f"Статус: {manifest['status']}")
    print(f"Исходных CSV: {manifest['source_csv_count']}")
    print(f"Итоговых Parquet: {manifest['output_parquet_count']}")
    print(f"Строк: {manifest['output_row_count']}")
    print(f"Parquet: {output_dir}")
    print(f"Манифест: {manifest_path}")
    print(f"Отчёт: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
