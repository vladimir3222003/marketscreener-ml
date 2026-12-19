# MarketScreener ML. Direction State (`1m` - `1D`)

Воспроизводимый ML-пайплайн и мультитаймфреймовый inference-сервис для определения устойчивого состояния направления рынка (`SELL_HOLD`, `NEUTRAL`, `BUY_HOLD`) на таймфреймах `1m`, `5m`, `15m`, `1h`, `4h` и `1D`.

## Структура репозитория

- `configs/` - версионированные контракты данных, разметки, валидации, моделей и таймфреймов (`data.yaml`, `direction.yaml`, `validation.yaml`, `models_1m.yaml`, `timeframes.yaml`).
- `src/data/` - аудит исходных CSV (`audit.py`), сборка канонического слоя (`canonical.py`), валидация целостности (`validation.py`) и каузальная агрегация старших таймфреймов (`aggregation.py`).
- `src/labels/` - каузальный генератор целевых меток (`direction_labels.py`).
- `src/features/` - единый offline/online построитель причинных признаков (`feature_builder.py`, `check_day.py`).
- `src/evaluation/` - хронологический сплит с purge/embargo (`temporal_split.py`).
- `src/models/` - бейзлайны (`baselines.py`), табличные модели (`tabular.py`), каузальное сглаживание (`smoothing.py`), метрики стабильности (`stability.py`) и обучение (`train.py`).
- `src/service/` - REST API на Flask со Swagger UI (`api.py`), валидация окон (`schemas.py`), движок мультитаймфреймового online-инференса (`inference.py`) и клиент внешнего API (`live_client.py`).
- `tests/` - модульные и интеграционные тесты (`test_canonical_data.py`, `test_data_validation.py`, `test_service_api.py` и др.).
- `manifests/`, `reports/`, `artifacts/` - версионированные манифесты, отчёты и обученные модели (`model_1m_v1.joblib` .. `model_4h_v1.joblib`).

---

## Команды воспроизведения

### 1. Сборка канонического слоя и аудит данных (`1m`)

```bash
python scripts/build_canonical_data.py
python scripts/run_data_validation.py
```

### 2. Генерация целевых меток и сборка обучающего датасета (`1m`)

```bash
python -m src.labels.direction_labels --input data/processed/canonical --config configs/direction.yaml --output data/labels/direction_1m.parquet --manifest-out manifests/label-definition.json
python scripts/build_training_dataset.py
```

### 3. Проверка offline/online идентичности признаков

```bash
python -m src.features.check_day data/processed/canonical/2026-10-01.parquet
```

### 4. Обучение моделей и оценка на независимом `test` (`1m`: с RD и без RD)

```bash
# Основной прогон с RD (v1.1.0, 16 признаков)
python -m src.models.train --dataset data/processed/direction_1m_dataset.parquet --feature-schema manifests/feature-schema-rd.json --label-definition manifests/label-definition.json --evaluate-test

# Сопоставимый прогон без RD (v1.0.0, 12 признаков)
python -m src.models.train --dataset data/processed/direction_1m_dataset.parquet --feature-schema manifests/feature-schema.json --label-definition manifests/label-definition.json --reports-dir reports/no_rd --manifests-dir manifests/no_rd --artifacts-dir artifacts/no_rd --evaluate-test
```

### 5. Агрегация, обучение и оценка старших таймфреймов (`5m, 15m, 1h, 4h, 1D`)

```bash
python scripts/run_multitf.py --timeframes 5m 15m 1h 4h 1D
```

### 6. Запуск inference-сервиса (Docker / локально) и прогон тестов

```bash
# Запуск в Docker (http://localhost:5000, Swagger UI: http://localhost:5000/apidocs)
docker compose up -d --build

# Локальный запуск API (по умолчанию http://0.0.0, Swagger: /apidocs)
python -m src.service.api

# Запуск всех тестов
python -B -m unittest discover -s tests -p "test_*.py" -v
```

---

## Сводные результаты и Checklist приёмки

### 1. Data Audit и канонический слой (`src/data/`, `manifests/`, `reports/data-audit.md`)

- Исходные **5 698 CSV** (**8 184 077** строк, **243** тикера, `2026-10-01` - `2026-10-27`, календарная дата `2026-10-16` отсутствует) не изменены; зафиксированы размеры и SHA-256.
- Временные разрывы (`1 847` gaps) и нулевые объёмы (`1 497 244` строк) сохранены без искусственной интерполяции; после разрыва требуется прогрев `64` бара (**8 057 494** валидных окон на `1m`).
- Зафиксированы скачки `|ΔRD|` на 4-часовых границах интервалов (`0.2566` против `0.0354` внутри интервала - превышение в **7.24 раза**).
- Поля `signal_barrier` и `custom_label` заблокированы на уровне контракта (`configs/data.yaml`, `src/config.py`), схемы (`contract.py`) и генераторов.

### 2. Каузальная разметка и признаки (`src/labels/`, `src/features/`)

- Генератор целевых меток на `1m` (`H = 10` баров) использует адаптивный каузальный порог волатильности (`rolling std` строго по прошлому) и проверку устойчивости (**8 158 675** валидных меток: `SELL_HOLD` 13.25%, `NEUTRAL` 74.38%, `BUY_HOLD` 12.37%).
- Фиксируется `label_available_timestamp = timestamp[t + 10] + 60_000 ms` (требует защитного интервала `purge >= 11` баров).
- Offline и online расчёт признаков (`12` OHLCV без RD и `16` с RD) идентичны с точностью `<= 1e-12`.

### 3. Валидация без утечек и мультитаймфреймовый бенчмарк (`test`)

Хронологический сплит `70 / 15 / 15` с защитным интервалом (`purge = 11` баров + `embargo = 5` баров на `1m`, исключено `7 392` граничных строк):

| Таймфрейм | Режим признаков | `majority` (Macro F1) | `rule_momentum` (Macro F1) | `logreg` (Macro F1) | `HistGradientBoosting` raw / smoothed (Macro F1) | Статус и примечания |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **`1m`** | **Без RD (12, v1.0.0)** | 0.2843 | 0.3286 (smooth) | 0.3269 (smooth) | 0.2977 / **0.3557** | Превосходит все бейзлайны; резервный артефакт без риска пересчёта RD |
| **`1m`** | **С RD (16, v1.1.0)** | 0.2843 | 0.3286 (smooth) | 0.4447 (smooth) | 0.3669 / **0.4746** | Прирост **+0.1189** от RD; `false_entry_rate` снижен с 83.94% до 68.74% |
| **`5m`** | С RD (16) | 0.2835 | 0.3326 | 0.3452 | 0.3444 / **0.4398** | Уверенное улучшение над бейзлайнами (**+0.1072**) |
| **`15m`** | С RD (16) | 0.2768 | 0.3429 | 0.3464 | 0.3694 / **0.4130** | Уверенное улучшение над бейзлайнами (**+0.0701**) |
| **`1h`** | С RD (16) | 0.2802 | 0.3312 | 0.3098 | 0.3366 / **0.3559** | Превосходит бейзлайны (**+0.0247**) |
| **`4h`** | С RD (16) | 0.2814 | 0.3014 | 0.2890 | **0.3308** / 0.3243 | На границе `stratified_random` (0.3415) из-за малого числа баров на 26 днях |
| **`1D`** | - | - | - | - | - | `INSUFFICIENT_HISTORY_FOR_ML` (`n_ts = 26` дней недостаточно для сплита; рекомендован rule-based) |

### 4. Запускаемый inference-сервис, Docker и тесты (`src/service/`, `docker/`, `tests/`)

- REST API в Docker (`http://localhost:5000`, Swagger UI `/apidocs`) загружает версионированные `.joblib` артефакты (`1m, 5m, 15m, 1h, 4h`) с проверкой SHA-256 и схемы признаков.
- Реализованы каузальный гистерезис по инструментам (`SmootherState`), идемпотентность в SQLite, пакетный эндпоинт `/predict/batch` (`model-window-64x6-v1`) и live-адаптер `/predict/pull` с авторизацией Basic Auth через `.env`.
- При неполном окне (`WARMUP`), разрывах, незакрытых свечах или устаревании (`STALE > 15 мин`) сервис возвращает диагностический отказ `422 REJECTED` без генерации искусственного сигнала.
