from pathlib import Path
from src.data.audit import audit_csv

DATA_DIR = Path("data/raw/marketscreener")


def main() -> int:
    csv_files = sorted(DATA_DIR.rglob("*.csv"))

    if not csv_files:
        raise FileNotFoundError("CSV-файлы не найдены")

    # Выбираем 10 файлов равномерно по списку
    step = max(1, len(csv_files) // 10)
    selected_files = csv_files[::step][:10]

    for file_path in selected_files:
        report = audit_csv(file_path)

        print(f"\nФайл: {file_path}")
        print(f"Status: {report.get('status')}")
        print(f"Errors: {report.get('errors', {})}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())