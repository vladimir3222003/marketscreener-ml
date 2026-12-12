import argparse
import sys
from pathlib import Path

import pandas as pd


# Добавляем корень проекта в PYTHONPATH
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.baselines import predict_direction_baseline


def parse_args():
    parser = argparse.ArgumentParser(
        description="Проверка Momentum Baseline на реальных Parquet-данных."
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Папка с каноническими Parquet-файлами.",
    )
    parser.add_argument(
        "--n-symbols",
        type=int,
        default=5,
        help="Количество инструментов для автоматического выбора.",
    )
    parser.add_argument(
        "--symbols",
        type=str,
        default=None,
        help="Инструменты через запятую, например BTCUSDT,ETHUSDT.",
    )
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--volatility-window", type=int, default=30)
    parser.add_argument("--threshold", type=float, default=1.0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/reports/baseline-real-data"),
    )

    return parser.parse_args()


def find_parquet_files(input_dir):
    if not input_dir.exists():
        raise FileNotFoundError(f"Папка не найдена: {input_dir}")

    files = sorted(input_dir.rglob("*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"В папке {input_dir} не найдено Parquet-файлов"
        )

    return files


def discover_symbols(files):
    """Считает, в скольких дневных файлах встречается каждый инструмент"""
    symbol_days = {}

    for file in files:
        frame = pd.read_parquet(
            file,
            columns=["symbol"],
            engine="pyarrow",
        )

        symbols = frame["symbol"].dropna().astype(str).unique()

        for symbol in symbols:
            symbol_days[symbol] = symbol_days.get(symbol, 0) + 1

    return symbol_days


def select_symbols(symbol_days, args):
    if args.symbols:
        selected = [
            symbol.strip()
            for symbol in args.symbols.split(",")
            if symbol.strip()
        ]

        unknown = set(selected) - set(symbol_days)

        if unknown:
            raise ValueError(
                f"Инструменты отсутствуют в данных: {sorted(unknown)}"
            )

        return selected

    if args.n_symbols <= 0:
        raise ValueError("--n-symbols должен быть больше нуля.")

    # Сначала выбираем инструменты с наибольшим числом дней в данных
    ranked = sorted(
        symbol_days,
        key=lambda symbol: (-symbol_days[symbol], symbol),
    )

    return ranked[:args.n_symbols]


def load_selected_data(files, selected_symbols):
    """Читает историю выбранных инструментов из всех дневных файлов"""
    frames = []

    for file in files:
        frame = pd.read_parquet(
            file,
            columns=["timestamp", "symbol", "close"],
            filters=[("symbol", "in", selected_symbols)],
            engine="pyarrow",
        )

        if not frame.empty:
            frames.append(frame)

    if not frames:
        raise ValueError("Не удалось загрузить данные выбранных инструментов.")

    data = pd.concat(frames, ignore_index=True)

    data["timestamp"] = pd.to_numeric(
        data["timestamp"], errors="raise"
    ).astype("int64")

    data["symbol"] = data["symbol"].astype(str)

    data["close"] = pd.to_numeric(
        data["close"], errors="raise"
    )

    return data.sort_values(
        ["symbol", "timestamp"]
    ).reset_index(drop=True)


def build_summary(result, symbol_days):
    rows = []

    for symbol, group in result.groupby("symbol", sort=True):
        group = group.sort_values("timestamp").reset_index(drop=True)

        # Переводим nullable-значения прогноза в обычные числа с NaN
        predictions = pd.to_numeric(
            group["baseline_prediction"],
            errors="coerce",
        ).astype("float64")

        valid = predictions.notna()
        counts = predictions[valid].astype(int).value_counts()

        n_valid = int(valid.sum())

        # Считаем переключения только между соседними минутами
        # для которых доступны оба прогноза
        consecutive = (
            group["timestamp"].diff().eq(60_000)
            & valid
            & valid.shift(1, fill_value=False)
        )

        switches = int(
            (predictions.ne(predictions.shift()) & consecutive).sum()
        )

        def percentage(state):
            if n_valid == 0:
                return 0.0

            return round(
                counts.get(state, 0) / n_valid * 100,
                2,
            )

        rows.append({
            "symbol": symbol,
            "available_days": symbol_days[symbol],
            "rows": len(group),
            "valid_predictions": n_valid,
            "buy_count": int(counts.get(1, 0)),
            "neutral_count": int(counts.get(0, 0)),
            "sell_count": int(counts.get(-1, 0)),
            "buy_pct": percentage(1),
            "neutral_pct": percentage(0),
            "sell_pct": percentage(-1),
            "state_switches": switches,
        })

    return pd.DataFrame(rows)


def main():
    args = parse_args()

    files = find_parquet_files(args.input_dir)

    print(f"Найдено Parquet-файлов: {len(files)}")

    symbol_days = discover_symbols(files)
    selected_symbols = select_symbols(symbol_days, args)

    print("\nВыбранные инструменты:")

    for symbol in selected_symbols:
        print(f"  {symbol}: {symbol_days[symbol]} дней")

    data = load_selected_data(files, selected_symbols)

    print(f"\nЗагружено строк: {len(data):,}")

    result = predict_direction_baseline(
        data,
        horizon=args.horizon,
        volatility_window=args.volatility_window,
        threshold=args.threshold,
    )

    summary = build_summary(result, symbol_days)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    predictions_path = args.output_dir / "baseline_predictions.parquet"
    summary_path = args.output_dir / "baseline_summary.csv"

    result.to_parquet(predictions_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("\nРезультаты по инструментам:")
    print(summary.to_string(index=False))

    print("\nОбщие результаты:")
    total_valid = int(summary["valid_predictions"].sum())

    for column, state_name in [
        ("buy_count", "BUY_HOLD"),
        ("neutral_count", "NEUTRAL"),
        ("sell_count", "SELL_HOLD"),
    ]:
        count = int(summary[column].sum())
        pct = count / total_valid * 100 if total_valid else 0

        print(f"{state_name}: {count:,} ({pct:.2f}%)")

    print(f"\nПрогнозы сохранены: {predictions_path}")
    print(f"Сводка сохранена: {summary_path}")


if __name__ == "__main__":
    main()