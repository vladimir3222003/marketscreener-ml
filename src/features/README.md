# T-07. Признаки направления рынка

Для 1m берём 64 закрытые последовательные свечи одного инструмента от старых к новым. Порядок полей — rd_value, open, high, low, close, volume. История сортируется по symbol и timestamp (Unix ms UTC). После начала истории или разрыва первые 63 строки имеют NaN. У окна без временных меток готовность, свежесть, инструмент и непрерывность проверяет вызывающий сервис.

## Варианты расчёта

- manifests/feature-schema.json, v1.0.0 — 12 признаков OHLCV. Отдельный CLI умеет обучать StandardScaler только на готовых строках train.
- manifests/feature-schema-rd.json, v1.1.0 — те же 12 плюс rd_value, разности за 1 и 5 минут и среднее за 10 минут. Модель из manifests/model_1m_manifest.json принимает 16 немасштабированных признаков. Входной RD должен быть доступен к закрытию бара и сопоставим с историческим источником.
- scripts/build_training_dataset.py и сервис используют общий расчёт _calculate. Внешний scaler_1m.joblib для сохранённой HGB не применяется. LogisticRegression масштабирует данные внутри обучаемого pipeline.

## Проверка из корня репозитория

    python -m pip install -e . pytest
    python -m pytest -q tests/test_features.py
    python -m src.features.check_day data/processed/canonical/2026-10-01.parquet

Последнюю команду также можно вызвать через ms-features с тем же путём. Для проверки одного дня временный скейлер обучается на первых 12 часах и не сохраняется. Сравнивается последнее доступное окно каждого инструмента во второй половине дня. Это проверка совпадения расчётов, а не оценка модели.

## Вход для основной модели 1m

    from src.features.feature_builder import build_online
    X = build_online(item["features"], columns=envelope["featureColumns"], include_rd=True)

Порядок X должен совпадать с feature_names в манифесте модели. На 5m и 15m используются 64 агрегированных бара, на 1h и 4h — 32 и 16. Для них передайте соответствующий lookback_steps. Тесты сверяют готовые окна с манифестами. Саму агрегацию проверяют отдельно.

## Отдельная сборка с масштабированием для 12 признаков

    python -m src.features.cli --input data/processed/t07_input.parquet --with-label --out artifacts/t07

Эквивалентная команда после установки — cc-features с теми же параметрами. Вход должен содержать symbol, timestamp, шесть исходных полей, split из временного разбиения и при --with-label колонку label. Читайте все даты вместе для сохранения истории через полночь. Результаты — direction_1m_dataset.parquet и scaler_1m.joblib. Для модели, обученной на этом варианте, передавайте соответствующий scaler в build_online. При обучении и оценке исключайте неготовые окна из сравнения всех методов.
