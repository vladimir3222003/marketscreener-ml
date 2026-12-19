import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ConfigError, load_data_contract, resolve_path
from src.data.validation import run_data_validation


def main() -> int:
    parser = argparse.ArgumentParser(description="Проверка Canonical Data MarketScreener")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/data.yaml",
        help="Путь к контракту данных (configs/data.yaml)",
    )
    parser.add_argument("--canonical-manifest", type=Path, default=None)
    parser.add_argument("--canonical-report", type=Path, default=None)
    parser.add_argument("--validation-manifest", type=Path, default=None)
    parser.add_argument("--report-path", type=Path, default=None)
    args = parser.parse_args()

    try:
        contract = load_data_contract(args.config)
        paths = contract["resolved_paths"]
    except (OSError, ConfigError) as error:
        parser.exit(2, f"Ошибка загрузки конфигурации {args.config}: {error}\n")

    canonical_manifest = (
        resolve_path(args.canonical_manifest) if args.canonical_manifest else paths["canonical_manifest"]
    )
    canonical_report = (
        resolve_path(args.canonical_report) if args.canonical_report else paths["canonical_report"]
    )
    validation_manifest = (
        resolve_path(args.validation_manifest) if args.validation_manifest else paths["validation_manifest"]
    )
    report_path = resolve_path(args.report_path) if args.report_path else paths["validation_report"]

    try:
        manifest = run_data_validation(
            canonical_manifest_path=canonical_manifest,
            validation_manifest_path=validation_manifest,
            report_path=report_path,
            canonical_report_path=canonical_report,
            base_dir=PROJECT_ROOT,
            progress=print,
        )
    except (OSError, ValueError) as error:
        parser.exit(2, f"Не удалось выполнить Data Validation: {error}\n")

    print(f"Статус: {manifest['status']}")
    print(f"Файлов: {manifest['files']['processed_file_count']}/{manifest['files']['manifest_file_count']}")
    print(f"Строк: {manifest['files']['processed_row_count']}")
    print(f"Потенциальных 64-барных окон: {manifest['potential_windows']['total_count']}")
    print(f"Манифест: {validation_manifest}")
    print(f"Отчёт: {report_path}")
    return int(manifest["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
