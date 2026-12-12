import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.canonical import build_canonical_data


def main() -> int:
    parser = argparse.ArgumentParser(description="Построение Canonical Data из исходных CSV MarketScreener")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data/raw/marketscreener")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data/processed/canonical")
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=PROJECT_ROOT / "data/manifests/canonical-data-manifest.json",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=PROJECT_ROOT / "data/reports/canonical-data-report.md",
    )
    args = parser.parse_args()

    try:
        manifest = build_canonical_data(
            raw_dir=args.raw_dir,
            output_dir=args.output_dir,
            manifest_path=args.manifest_path,
            report_path=args.report_path,
        )
    except (ImportError, OSError, ValueError) as error:
        parser.exit(2, f"Не удалось построить Canonical Data: {error}\n")

    print(f"Статус: {manifest['status']}")
    print(f"Исходных CSV: {manifest['source_csv_count']}")
    print(f"Итоговых Parquet: {manifest['output_parquet_count']}")
    print(f"Строк: {manifest['output_row_count']}")
    print(f"Parquet: {args.output_dir}")
    print(f"Манифест: {args.manifest_path}")
    print(f"Отчёт: {args.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
