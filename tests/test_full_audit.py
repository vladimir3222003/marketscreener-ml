from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from src.data.audit import audit_csv

DATA_DIR = Path("data/raw/marketscreener")
PROGRESS_INTERVAL = 100


def main() -> int:
    csv_files = sorted(DATA_DIR.rglob("*.csv"))

    if not csv_files:
        raise FileNotFoundError("CSV-файлы не найдены")

    status_counts: Counter[str] = Counter()
    error_counts: Counter[str] = Counter()
    processing_errors: list[tuple[Path, str]] = []

    with TemporaryDirectory(prefix="marketscreener-full-audit-") as output_dir:
        for index, file_path in enumerate(csv_files, start=1):
            try:
                report = audit_csv(file_path, output_dir)
            except (OSError, ValueError) as error:
                processing_errors.append((file_path, str(error)))
            else:
                status = report["status"]
                status_counts[status] += 1
                error_counts.update(report.get("errors", {}))

            if index % PROGRESS_INTERVAL == 0 or index == len(csv_files):
                print(f"Обработано: {index}/{len(csv_files)}")

    print("\nПолный аудит завершён")
    print(f"Всего CSV: {len(csv_files)}")
    print(f"Passed: {status_counts['passed']}")
    print(f"Failed: {status_counts['failed']}")
    print(f"Ошибки обработки: {len(processing_errors)}")

    print("\nСуммарные ошибки аудита:")
    if error_counts:
        for code, count in sorted(error_counts.items()):
            print(f"{code}: {count}")
    else:
        print("Ошибки не обнаружены")

    if processing_errors:
        print("\nФайлы с ошибками обработки:")
        for file_path, error in processing_errors:
            print(f"{file_path}: {error}")

    return int(bool(processing_errors))


if __name__ == "__main__":
    raise SystemExit(main())
