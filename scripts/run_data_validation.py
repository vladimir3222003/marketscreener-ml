import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.validation import run_data_validation


def main() -> int:
    parser = argparse.ArgumentParser(description="Проверка Canonical Data MarketScreener")
    parser.add_argument(
        "--canonical-manifest",
        type=Path,
        default=PROJECT_ROOT / "data/manifests/canonical-data-manifest.json",
    )
    parser.add_argument(
        "--canonical-report",
        type=Path,
        default=PROJECT_ROOT / "data/reports/canonical-data-report.md",
    )
    parser.add_argument(
        "--validation-manifest",
        type=Path,
        default=PROJECT_ROOT / "data/manifests/data-validation-manifest.json",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=PROJECT_ROOT / "data/reports/data-validation-report.md",
    )
    args = parser.parse_args()

    try:
        manifest = run_data_validation(
            canonical_manifest_path=args.canonical_manifest,
            validation_manifest_path=args.validation_manifest,
            report_path=args.report_path,
            canonical_report_path=args.canonical_report,
            base_dir=PROJECT_ROOT,
            progress=print,
        )
    except (OSError, ValueError) as error:
        parser.exit(2, f"Не удалось выполнить Data Validation: {error}\n")

    print(f"Статус: {manifest['status']}")
    print(f"Файлов: {manifest['files']['processed_file_count']}/{manifest['files']['manifest_file_count']}")
    print(f"Строк: {manifest['files']['processed_row_count']}")
    print(f"Потенциальных 64-барных окон: {manifest['potential_windows']['total_count']}")
    print(f"Манифест: {args.validation_manifest}")
    print(f"Отчёт: {args.report_path}")
    return int(manifest["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
