# MarketScreener ML. Direction State (`1m` – `1D`)

Воспроизводимый ML-пайплайн и мультитаймфреймовый REST-сервис инференса для определения устойчивого состояния направления рынка (`BUY_HOLD`, `NEUTRAL`, `SELL_HOLD`) на таймфреймах `1m`, `5m`, `15m`, `1h`, `4h` и `1D`.

---

## Установка и проверка

Проверено с **Python 3.10** (`scikit-learn==1.6.1`, `pandas==2.3.3`, `numpy==2.2.6`). Все команды выполняются из корня проекта.

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -p "test_*.py" -v
```

### Linux / macOS / Git Bash

```bash
python -m venv .venv
source .venv/bin/activate  # в Git Bash: source .venv/Scripts/activate
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -p "test_*.py" -v
```

---

## Данные и правила безопасности

Исходные данные MarketScreener и производные датасеты не распространяются через Git. Локально исходники размещаются в директории:

```text
data/raw/marketscreener/<YYYY-MM-DD>/*.csv
```

- Исходные CSV не перезаписываются; размеры и контрольные суммы `SHA-256` зафиксированы в `manifests/dataset-manifest.json`.
- Поля `signal_barrier` и `custom_label` строго заблокированы от попадания в признаки, таргеты, веса и фильтрацию на уровне контрактов (`configs/data.yaml`, `src/config.py`, `src/models/contract.py`).
- Тяжёлые промежуточные файлы (`data/raw/`, `data/processed/`, `data/labels/`, `state/`) и секреты (`.env`) исключены через `.gitignore`. В репозитории передаются код, тесты, конфигурации, манифесты (`manifests/`), отчёты (`reports/`) и обученные артефакты моделей (`artifacts/`).

---

## Команды воспроизведения полного цикла

### 1. Сборка канонического слоя и аудит данных (`1m`)

```bash
python scripts/build_canonical_data.py
python scripts/run_data_validation.py
```

### 2. Генерация целевых меток и сборка обучающего датасета (`1m`)

```bash
python -m src.labels.direction_labels \
  --input data/processed/canonical \
  --config configs/direction.yaml \
  --output data/labels/direction_1m.parquet \
  --manifest-out manifests/label-definition.json

python scripts/build_training_dataset.py
```

### 3. Проверка offline/online идентичности признаков

```bash
python -m src.features.check_day data/processed/canonical/2026-10-01.parquet
```

### 4. Обучение моделей и оценка на независимом `test` (`1m`: с RD и без RD)

```bash
# Основной прогон с RD (v1.1.0, 16 признаков -> artifacts/model_1m_v1.joblib)
python -m src.models.train \
  --dataset data/processed/direction_1m_dataset.parquet \
  --feature-schema manifests/feature-schema-rd.json \
  --label-definition manifests/label-definition.json \
  --evaluate-test

# Сопоставимый прогон без RD (v1.0.0, 12 признаков -> artifacts/no_rd/model_1m_v1.joblib)
python -m src.models.train \
  --dataset data/processed/direction_1m_dataset.parquet \
  --feature-schema manifests/feature-schema.json \
  --label-definition manifests/label-definition.json \
  --reports-dir reports/no_rd \
  --manifests-dir manifests/no_rd \
  --artifacts-dir artifacts/no_rd \
  --evaluate-test
```

### 5. Агрегация, обучение и оценка старших таймфреймов (`5m, 15m, 1h, 4h, 1D`)

```bash
python scripts/run_multitf.py --timeframes 5m 15m 1h 4h 1D
```

### 6. Запуск inference-сервиса (Docker или локально)

```bash
# Вариант А: Запуск в Docker (http://localhost:5000, Swagger UI: http://localhost:5000/apidocs)
# Live snapshots сохраняются в именованный volume marketscreener-ml-live-captures.
docker compose up -d --build

# Вариант Б: Локальный запуск Flask API (по умолчанию http://0.0.0, Swagger: /apidocs)
python -m src.service.api
```

В Docker snapshots записываются в `/app/state/live-captures` и сохраняются при пересоздании контейнера. Запуск сбора, проверка хранилища, backup и restore описаны в `RUNBOOK.md`, раздел «Постоянное хранение live snapshots». Там же описан периодический вызов `/predict/pull` через PowerShell и Windows Task Scheduler.

Для исследования данных доступен ноутбук `notebooks/01_eda_market_data.ipynb` (использует локальные файлы из `data/processed/canonical/`).

---

## Структура проекта

```text
artifacts/           Обученные модели (.joblib) для 1m (с RD и без RD), 5m, 15m, 1h, 4h
configs/             Контракты данных, разметки, валидации, моделей и таймфреймов (*.yaml)
docker/              Dockerfile для API, feature-проверок и обучения
manifests/           Версионированные манифесты датасета, схем признаков, меток и моделей (*.json)
notebooks/           EDA без сохранённых выводов с данными
reports/             Итоговые отчёты: data-audit.md, evaluation.md, model-card.md, multitf_summary.json
scripts/             CLI-скрипты сборки данных, валидации, датасета и мультитаймфрейма
src/
  config.py          Единый загрузчик YAML-контрактов и блокировка запрещённых полей
  data/              Аудит, канонизация, валидация и каузальная агрегация таймфреймов
  evaluation/        Хронологическое разбиение с purge и embargo
  features/          Единый offline/online построитель причинных признаков
  labels/            Каузальный генератор целевых меток
  models/            Бейзлайны, табличные модели (LogReg, HGB), сглаживание и метрики стабильности
  service/           Flask REST API (Swagger), валидация окон, движок инференса и live-клиент
tests/               Модульные и интеграционные тесты (данные, валидация, API)
compose.yml          Конфигурация запуска контейнеров
pyproject.toml       Метаданные пакета и CLI entrypoints (ms-api, cc-train, cc-features)
requirements.txt     Зафиксированные зависимости Python
```

---

## Сводные результаты на независимом `test` (`2026-10-24` – `2026-10-27`)

| Таймфрейм | Режим признаков | `majority` (Macro F1) | `rule_momentum` (Macro F1) | `logreg` (Macro F1) | `HistGradientBoosting` raw / smoothed (Macro F1) | Статус |
|---|---|---:|---:|---:|---:|---|
| **`1m`** | **Без RD (12, v1.0.0)** | 0.2843 | 0.3286 (smooth) | 0.3269 (smooth) | 0.2977 / **0.3557** | Превосходит бейзлайны; резерв без риска пересчёта RD |
| **`1m`** | **С RD (16, v1.1.0)** | 0.2843 | 0.3286 (smooth) | 0.4447 (smooth) | 0.3669 / **0.4746** | Лучший результат (**+0.1189** от RD; `false_entry_rate` = 68.74%) |
| **`5m`** | С RD (16) | 0.2835 | 0.3326 | 0.3452 | 0.3444 / **0.4398** | Уверенное улучшение над бейзлайнами (**+0.1072**) |
| **`15m`** | С RD (16) | 0.2768 | 0.3429 | 0.3464 | 0.3694 / **0.4130** | Уверенное улучшение над бейзлайнами (**+0.0701**) |
| **`1h`** | С RD (16) | 0.2802 | 0.3312 | 0.3098 | 0.3366 / **0.3559** | Превосходит бейзлайны (**+0.0247**) |
| **`4h`** | С RD (16) | 0.2814 | 0.3014 | 0.2890 | **0.3308** / 0.3243 | На границе `stratified_random` (0.3415); малый объём выборки |
| **`1D`** | - | - | - | - | - | `INSUFFICIENT_HISTORY_FOR_ML` (`26` дней истории; рекомендован rule-based) |

---

## Статус этапов разработки

1. **Data Audit и Canonical Data (`выполнено`):** проверены и приведены к единому формату UTC **5 698** исходных CSV (**8 184 077** строк, **243** инструмента, **26** календарных дат). Временные разрывы (`1 847` gaps) и `volume = 0` (`1 497 244` строк) сохранены без искусственной интерполяции.
2. **Data Validation (`выполнено`):** подтверждено **8 057 494** валидных 64-барных окон на `1m`, зафиксированы скачки `|ΔRD|` на 4-часовых границах интервалов (`0.2566` против `0.0354`).
3. **Labels (`выполнено`):** реализован каузальный генератор целевых меток (`H = 10` баров, адаптивный deadband по прошлой волатильности, тройная проверка устойчивости). Получено **8 158 675** валидных меток (`NEUTRAL`: 74.38%, `SELL_HOLD`: 13.25%, `BUY_HOLD`: 12.37%) с фиксацией `label_available_timestamp`.
4. **Multi-Timeframe Aggregation (`выполнено`):** реализована каузальная агрегация минутных баров по UTC-границам в `5m`, `15m`, `1h`, `4h` и `1D` с контролем полноты интервалов и сохранением последнего закрытого `rd_value`.
5. **Feature Engineering (`выполнено`):** реализован единый offline/online построитель причинных признаков (12 OHLCV и 16 с RD) с проверкой эквивалентности `<= 1e-12`.
6. **Model Validation & Training (`выполнено`):** настроен хронологический сплит `70 / 15 / 15` с защитными зазорами (`purge = 11`, `embargo = 5`), проведено сравнение `majority`, `stratified_random`, `rule_momentum`, `LogisticRegression` и `HistGradientBoosting` с каузальным гистерезисом (`SmootherState`). Подробности в `reports/evaluation.md` и `reports/model-card.md`.
7. **Inference Service & Live Integration (`выполнено`):** реализован REST API на Flask со Swagger UI (`/apidocs`), упакованный в Docker (`GET /health`, `GET /ready`, `POST /predict`, `POST /predict/batch`, `POST /predict/pull`, `POST /state/reset`), с проверкой свежести окон, идемпотентностью в SQLite и интеграционными тестами.
