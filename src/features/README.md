# T-07 · Признаки направления рынка, 1m

На закрытии минуты t берём 64 последовательные свечи одного инструмента от t−63 до t. В 12 признаков входят пять доходностей, тело и диапазон свечи, две оценки волатильности, положение цены внутри диапазона за 64 минуты и две характеристики объёма. Формулы и порядок находятся в manifests/feature-schema.json. Нулевой объём допустим. Поле rd_value проверяется на конечность, но исключено из формул до сверки происхождения online и offline. Будущие метки, signal_barrier и custom_label в расчёт не входят.

## Проверка из корня проекта

    python -m pip install -e . pytest
    python -m pytest -q tests/test_features.py
    python -m src.features.check_day data/processed/canonical/2026-10-01.parquet

Для запуска без установки пакета подойдут numpy, pandas, pyarrow, scikit-learn, joblib, pytest. Вместо cc-features используйте python -m src.features.cli.

## Сборка для модели

Вход — подготовленный Parquet или папка одной схемы с symbol, timestamp (целые Unix ms UTC), rd_value, open, high, low, close, volume и split из T-05. С флагом --with-label нужна также label из T-06. Один canonical без split не подходит. Пример сборки входа, если у команды три DataFrame с одинаковыми ключами и полным набором строк в splits, включая purge.

    keys = ["symbol", "timestamp"]
    cols = keys + ["rd_value", "open", "high", "low", "close", "volume"]
    joined = canonical[cols].merge(splits[keys + ["split"]], how="left", on=keys, validate="1:1")
    assert joined["split"].notna().all()
    joined = joined.merge(labels[keys + ["label"]], how="left", on=keys, validate="1:1")
    joined.to_parquet("data/processed/t07_input.parquet", index=False)

    cc-features --input data/processed/t07_input.parquet --with-label --out artifacts/t07

Получаются direction_1m_dataset.parquet для --dataset из PR 4 и scaler_1m.joblib. Передайте модели также --feature-schema manifests/feature-schema.json. Храните скейлер с соответствующей версией модели. Используйте отдельный --out для каждого запуска. Для итоговой сборки обрабатывайте все даты вместе, чтобы не обрывать историю в полночь. CLI загружает весь вход в память. На малой машине проверяйте сначала один день.

T-05 задаёт границы и защитный интервал. CLI проверяет порядок периодов, но достаточность интервала нужно проверить в T-05 по label_available_timestamp. PR 2 предполагает минимум 11 баров для H=10 при timestamp открытия. Первый прогноз возможен на 64-й свече. Первые 63 строки после старта или разрыва сохраняют NaN во всех признаках. Для сопоставимой оценки команда должна исключать их из метрик всех методов одной маской. Скейлер обучается на готовых строках train, включая строки без метки. На остальных периодах только transform.

## Вызов из сервиса

    import joblib
    from src.features.feature_builder import build_online
    scaler = joblib.load("artifacts/t07/scaler_1m.joblib")
    X = build_online(item["features"], scaler, columns=envelope["featureColumns"])

Загружайте доверенный артефакт один раз при старте. X имеет форму (1, 12). До вызова сервис проверяет READY, 1m, закрытие, свежесть, symbol, порядок и непрерывность минут. В матрице нет времени и идентификатора. При ValueError прогноз не выдаётся. Исторический расчёт отклоняет дубли и некорректные свечи, разрывы запускают новый прогрев.

## Фактическая проверка

На файле 2026-10-01.parquet из feature/data-splitting SHA-256 совпал с отчётом канонизации (dcc4d48f9367b536b1e30eb47318b686ffdad26586aea7976227985b6d7aed1a). Из 274 065 строк готовы 261 731, прогрев занял 12 334. В check_day временный скейлер обучен на 124 495 готовых строках первых 12 часов. Во второй половине взято по последнему готовому окну каждого из 191 инструментов. Максимальная абсолютная разница всех 12 признаков после нормализации равна 0. Временный скейлер не сохраняется. Проверка не оценивает качество модели.

Тесты в среде Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, pyarrow 26.0.1. На основе архива main прошли 38 тестов, из них 7 для T-07. Синтетическая таблица из CLI (240 строк) прошла validate_dataset из PR 4.
