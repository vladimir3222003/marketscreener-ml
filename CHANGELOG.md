# CHANGELOG

## Конфигурация и защита от утечек

* Заполнены контракты configs/data.yaml, configs/validation.yaml, configs/timeframes.yaml и реализован единый загрузчик src/config.py с жёсткой блокировкой signal_barrier и custom_label.
* Подключена загрузка контрактов в CLI-скрипты (scripts/build_canonical_data.py, scripts/run_data_validation.py, scripts/build_training_dataset.py, scripts/run_multitf.py).

## Аудит и канонический слой данных

* Проведена канонизация 5 698 CSV (8 184 077 строк, 243 инструмента) и добавлена диагностика скачков |ΔRD| на 4-часовых границах в src/data/validation.py.
* Реализован каузальный агрегатор src/data/aggregation.py для старших таймфреймов (5m, 15m, 1h, 4h, 1D) по UTC-границам с контролем полноты баров и сохранением последнего закрытого rd_value.

## Разметка и причинные признаки

* Добавлена поддержка режима include_rd (v1.0.0 - без RD; v1.1.0 - с 4 причинными признаками по rd_value) и адаптивных окон прогрева/лагов (64, 32, 16, 5) в src/features/feature_builder.py.
* Обновлён smoke-тест src/features/check_day.py для проверки offline/online идентичности признаков.

## Временное разбиение, обучение и двойной прогон

* Заполнен configs/validation.yaml, реализован хронологический сплит с защитными интервалами (purge=11, embargo=5) в src/evaluation/temporal_split.py и скрипт сборки обучающего датасета scripts/build_training_dataset.py.
* Добавлен линейный ML-бейзлайн LogisticRegression в src/models/tabular.py и src/models/train.py.
* Проведены два сопоставимых прогона на независимом test (ml_smoothed HGB: Macro F1 0.3557 без RD и 0.4746 с RD).

## Обучение, валидация и мультитаймфреймовый бенчмарк (test)

* Реализовано хронологическое разбиение train / purge / val / test в src/evaluation/temporal_split.py с защитным интервалом под горизонт разметки (purge=11, embargo=5 на 1m).
* Добавлен линейный ML-бейзлайн LogisticRegression и проведена оценка HistGradientBoosting со сглаживанием на независимом test по всем таймфреймам:
  * 1m: Macro F1 0.4746 (с RD) / 0.3557 (без RD) против 0.3286 у rule_momentum_smoothed.
  * 5m: Macro F1 0.4398 против 0.3326 у rule-based.
  * 15m: Macro F1 0.4130 против 0.3429 у rule-based.
  * 1h: Macro F1 0.3559 против 0.3312 у rule-based.
  * 4h: Macro F1 0.3308 (raw) / 0.3243 (smoothed) на границе бейзлайна из-за малого объёма выборки на 26 днях.
  * 1D: зафиксировано ограничение данных (n_ts = 26 дней недостаточно для ML-сплита; рекомендован rule-based baseline).

## Мультитаймфреймовый inference-сервис, Swagger и Docker

* Реализованы мультитаймфреймовые валидаторы окон (src/service/schemas.py), движок инференса с каузальным гистерезисом (src/service/inference.py) и REST API с Swagger UI (/apidocs) в src/service/api.py (/health, /ready, /predict, /predict/batch, /predict/pull, /state/reset).
* Добавлен клиент внешнего API с Basic Auth и захватом снимков (src/service/live_client.py).
* Исправлены pyproject.toml, requirements.txt, docker/*.Dockerfile, compose.yml и .gitignore; добавлены integration-тесты API (tests/test_service_api.py).

## Inference-сервис, интеграция с live-API и Docker

* Реализованы валидация окон (src/service/schemas.py), движок инференса с каузальным гистерезисом SmootherState (src/service/inference.py) и REST API (src/service/api.py: /health, /ready, /predict, /predict/batch, /state/reset).
* Добавлен адаптер внешнего API с Basic Auth и логированием снимков (src/service/live_client.py, эндпоинт POST /predict/pull).
* Исправлены pyproject.toml, requirements.txt, docker/*.Dockerfile и compose.yml; добавлены integration-тесты API (tests/test_service_api.py).

## Документация сдачи

* Подготовлены отчёты reports/evaluation.md, reports/model-card.md и инструкция запуска README.md.

## Checklist приёмки (Definition of Done)

• Исходные CSV не изменены; зафиксированы размеры и SHA-256.
• signal_barrier и custom_label исключены из признаков, таргетов и фильтрации.
• Временное разбиение train / val / test изолировано с purge = 11 и embargo = 5 баров.
• Выполнены два сопоставимых прогона на независимом test (1.0.0 без RD и 1.1.0 с RD).
• Inference-сервис корректно обрабатывает READY, WARMUP, STALE (> 15 мин), незакрытые бары и идемпотентные повторы.
• Проверена интеграция с live-API MarketScreener по Basic Auth без сохранения секретов в репозитории.

## Как проверить (Test Plan)

1. Прогон модульных и интеграционных тестов:

```bash
python -B -m unittest discover -s tests -p "test_*.py" -v
```

2. Проверка offline/online эквивалентности признаков (с RD и без RD):

```bash
python -m src.features.check_day data/processed/canonical/2026-10-01.parquet
```

3. Сборка и запуск inference-сервиса в Docker:

```bash
docker compose up -d --build
curl -f <http://localhost:5000/ready>
```

4. Проверка пакетного и live-инференса:

```bash
curl -X POST <http://localhost:5000/predict> -H "Content-Type: application/json" -d '{"contractVersion":"model-window-64x6-v1","timeframe":"1m","lookbackSteps":64,"featureColumns":["rd_value","open","high","low","close","volume"],"items":[]}'
```

### Проверка контракта model-window-64x6-v1

curl -X POST <http://localhost:5000/predict/batch> -H "Content-Type: application/json" -d '{"contractVersion":"model-window-64x6-v1","timeframe":"1m","lookbackSteps":64,"featureColumns":["rd_value","open","high","low","close","volume"],"items":[]}'

### Проверка pull-запроса к внешнему API (при заполненном локальном .env)

curl -X POST <http://localhost:5000/predict/pull>
