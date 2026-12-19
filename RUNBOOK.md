# Контрольные проверки и чек-лист приёмки (Часть 1 и Часть 2: `1m` – `1D`)

Этот документ содержит последовательный сценарий сквозной проверки воспроизводимости, отсутствия утечек, качества моделей на независимом `test` и работоспособности мультитаймфреймового inference-сервиса перед созданием Pull Request.

---

## 1. Чек-лист приёмки (Definition of Done)

- [ ] **Неизменность исходных данных:** 5 698 исходных CSV в `data/raw/` не перезаписаны; размеры и SHA-256 зафиксированы в `manifests/dataset-manifest.json`.
- [ ] **Блокировка запрещённых полей:** `signal_barrier` и `custom_label` исключены из признаков, таргетов, весов и фильтрации на уровне `configs/data.yaml`, `src/config.py` и `src/models/contract.py`.
- [ ] **Каузальность признаков и меток:** `rolling_std` для deadband и все признаки строятся строго по закрытым барам `<= t`; разрывы времени не заполняются искусственными свечами.
- [ ] **Изоляция сплитов:** `train / val / test` разделены глобально по времени с защитным зазором `purge = 11` баров + `embargo = 5` баров (учтена доступность метки в `timestamp[t + H] + 60_000 ms`).
- [ ] **Сопоставимый двойной прогон (`1m`):** получены независимые метрики на `test` без `rd_value` (`v1.0.0`, Macro F1 = `0.3557`) и с `rd_value` (`v1.1.0`, Macro F1 = `0.4746`), риск пересчёта RD задокументирован.
- [ ] **Мультитаймфреймовая оценка (`5m, 15m, 1h, 4h, 1D`):** выполнены обучение и оценка на `test`, зафиксированы ограничения по `1D` (`26` дней истории недостаточно для ML-сплита).
- [ ] **Inference-сервис и безопасность:** Docker-контейнер поднимается со статусом `READY`, Swagger UI (`/apidocs`) активен, отклоняются `WARMUP`, `STALE` (`> 15 мин`) и незакрытые бары (`422 REJECTED`), секреты (`.env`) и `state/` исключены из Git.

---

## 2. Пошаговые контрольные прогоны (PowerShell)

### Шаг 1. Завершение мультитаймфреймового прогона и проверка отчёта (`5m..1D`)

Убедитесь, что в `scripts/run_multitf.py` обработка `1D` обёрнута в `try ... except ValueError` и отчёт `reports/multitf_summary.json` сформирован по всем 5 старшим таймфреймам:

```powershell
python scripts/run_multitf.py --timeframes 5m 15m 1h 4h 1D
```

**Ожидаемый результат:**

- Созданы артефакты `artifacts/model_5m_v1.joblib`, `model_15m_v1.joblib`, `model_1h_v1.joblib`, `model_4h_v1.joblib` и соответствующие `manifests/model_<tf>_manifest.json`.
- Для `1D` в `reports/multitf_summary.json` зафиксирован статус `INSUFFICIENT_HISTORY_FOR_ML` с рекомендацией использовать rule-based baseline.

---

### Шаг 2. Проверка offline/online идентичности признаков (`1m`, с RD и без RD)

```powershell
python -m src.features.check_day data/processed/canonical/2026-10-01.parquet
```

**Ожидаемый результат:**

- `[include_rd=False] features=12 ... max_abs_error <= 1e-12`
- `[include_rd=True] features=16 ... max_abs_error <= 1e-12`

---

### Шаг 3. Прогон модульных и интеграционных тестов

```powershell
python -B -m unittest discover -s tests -p "test_*.py" -v
```

**Ожидаемый результат:**

- Все тесты (`test_canonical_data.py`, `test_data_validation.py`, `test_service_api.py`) завершаются со статусом `OK` (0 ошибок).

---

### Шаг 4. Пересборка Docker-контейнера и проверка эндпоинтов API

```powershell
# 1. Пересборка и запуск контейнера
docker compose up -d --build

# 2. Проверка статуса контейнера (ожидается healthy)
docker compose ps

# 3. Проверка готовности моделей (ожидаются 1m, 5m, 15m, 1h, 4h)
Invoke-RestMethod -Uri "http://localhost:5000/ready" | ConvertTo-Json -Depth 4
```

**Проверка интерактивной документации Swagger:**

- Откройте в браузере: `http://localhost:5000/apidocs` - должны отображаться все 6 эндпоинтов (`/health`, `/ready`, `/state/reset`, `/predict`, `/predict/batch`, `/predict/pull`).

---

### Шаг 5. Контрольный тест пакетного и live-инференса

```powershell
# 1. Проверка контракта model-window-64x6-v1 на пустом батче
Invoke-RestMethod -Method Post -Uri "http://localhost:5000/predict/batch" `
  -ContentType "application/json" `
  -Body '{"contractVersion":"model-window-64x6-v1","timeframe":"1m","lookbackSteps":64,"featureColumns":["rd_value","open","high","low","close","volume"],"generatedAt":"2026-12-18T12:39:07.742Z","items":[]}' | ConvertTo-Json -Depth 4

# 2. Проверка живого pull-запроса по Basic Auth из .env
Invoke-RestMethod -Method Post -Uri "http://localhost:5000/predict/pull" | ConvertTo-Json -Depth 6
```

**Ожидаемый результат:**

- `/predict/batch` возвращает `"status": "OK"`, `"diagnostic_code": "EMPTY_ITEMS_BATCH"`, `"count": 0`.
- `/predict/pull` авторизуется во внешнем API, возвращает `"status": "OK"` и сохраняет снимок ответа в `state/live_snapshots/`.

---

## 3. Финальная сверка файлов перед коммитом (PR)

Перед выполнением `git add` и `git commit` проверьте статус репозитория:

```powershell
# Синхронизация корневых манифестов и отчётов аудита
Copy-Item -Force data/manifests/canonical-data-manifest.json manifests/dataset-manifest.json
Copy-Item -Force data/reports/data-validation-report.md reports/data-audit.md

# Проверка списка файлов для коммита
git status
```

**Убедитесь перед отправкой PR:**

1. **Включены в коммит:** `README.md`, `pyproject.toml`, `requirements.txt`, `.gitignore`, `configs/*.yaml`, `src/`, `scripts/`, `tests/`, `docker/`, `docker-compose.yml`, `artifacts/model_*_v1.joblib`, `artifacts/no_rd/model_1m_v1.joblib`, `manifests/*.json`, `manifests/no_rd/*.json`, `reports/*.md`, `reports/*.json`.
2. **Исключены из коммита (не отображаются в `git status`):** `.env`, `state/`, `data/raw/`, `data/processed/`, `data/labels/`, любые `*.csv`, `*.parquet`, `*.sqlite`.
