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
- `/predict/pull` авторизуется во внешнем API, возвращает `"status": "OK"` и сохраняет снимок ответа в `/app/state/live-captures/`.

---

## 3. Постоянное хранение live snapshots

### Запуск и расположение данных

`compose.yml` задаёт `MS_LIVE_CAPTURE_DIR=/app/state/live-captures` и подключает туда именованный volume `marketscreener-ml-live-captures`:

```powershell
docker compose up -d --build ms-api
docker compose ps
docker compose exec ms-api sh -c 'id; printf "%s\n" "$MS_LIVE_CAPTURE_DIR"; test -w "$MS_LIVE_CAPTURE_DIR"'
```

Последняя команда проверяет пользователя контейнера, путь и право записи. Снимки имеют имена `snapshot_*.json` и находятся внутри контейнера в `/app/state/live-captures`. Каталог `./state` по-прежнему используется для SQLite.

Снаружи данные находятся в именованном volume `marketscreener-ml-live-captures`. Его физический путь можно посмотреть так:

```powershell
docker volume inspect marketscreener-ml-live-captures --format '{{.Mountpoint}}'
```

В Docker Desktop этот путь находится внутри Linux VM, а не в обычном каталоге Windows. Пустой `./state/live-captures` на хосте может присутствовать как техническая точка монтирования; рабочие файлы записываются в named volume. Проверка появления новых файлов:

```powershell
docker compose exec ms-api sh -c 'ls -lt /app/state/live-captures | head'
```

### Перезапуск и проверка сохранности

Обычные `docker compose restart ms-api`, `docker compose up -d --force-recreate ms-api` и `docker compose down` сохраняют именованный volume. Для безопасной проверки пересоздания используется временный файл:

```powershell
docker compose exec ms-api sh -c 'printf "persistence-check\n" > /app/state/live-captures/.persistence-check.tmp'
docker compose up -d --force-recreate ms-api
docker compose exec ms-api cat /app/state/live-captures/.persistence-check.tmp
docker compose exec ms-api rm /app/state/live-captures/.persistence-check.tmp
```

Ожидаемый результат `cat` — `persistence-check`. Команды `docker compose down -v` и `docker volume rm marketscreener-ml-live-captures` могут уничтожить накопленные снимки. Постоянный volume сам по себе не является резервной копией.

### Резервная копия

Остановка API даёт архиву фиксированное состояние каталога. Команды создают архив в `./state/backups` на хосте и затем снова запускают API:

```powershell
New-Item -ItemType Directory -Force state/backups | Out-Null
$BackupFile = "live-captures-$(Get-Date -Format yyyyMMdd-HHmmss).tar.gz"
docker compose stop ms-api
docker run --rm `
  --mount type=volume,source=marketscreener-ml-live-captures,target=/source,readonly `
  --mount type=bind,source="${PWD}/state/backups",target=/backup `
  marketscreener-ml-api:v1 sh -c "cd /source && tar -czf /backup/$BackupFile ."
docker compose start ms-api
```

Архив следует хранить отдельно от Docker volume. Автоматическая ротация и удаление снимков не настроены.

### Восстановление

Для восстановления укажите имя нужного архива в `$BackupFile`. Флаг `--skip-old-files` сохраняет уже существующие файлы в volume:

```powershell
$BackupFile = "live-captures-YYYYMMDD-HHMMSS.tar.gz"
docker compose stop ms-api
docker run --rm `
  --mount type=volume,source=marketscreener-ml-live-captures,target=/target `
  --mount type=bind,source="${PWD}/state/backups",target=/backup,readonly `
  marketscreener-ml-api:v1 sh -c "cd /target && tar --skip-old-files -xzf /backup/$BackupFile"
docker compose start ms-api
docker compose exec ms-api sh -c 'ls -lt /app/state/live-captures | head'
```

### Размер и свободное место

```powershell
docker run --rm `
  --mount type=volume,source=marketscreener-ml-live-captures,target=/source,readonly `
  marketscreener-ml-api:v1 sh -c 'du -sh /source; df -h /source'
```

`du` показывает размер снимков, а `df` — свободное место файловой системы Docker, в которой находится volume.

### Частота сбора

`MS_LIVE_CAPTURE_DIR` только включает запись ответов. Запрос к внешнему источнику выполняется, когда клиент отправляет локальному сервису `POST /predict/pull`; тогда сервис делает GET на `MS_SOURCE_API_URL`. Healthcheck вызывает только `/ready` и не создаёт snapshots. Без внешних POST новые снимки не появляются.

### Автоматический polling через Windows Task Scheduler

Скрипт `scripts/live_capture/pull_once.ps1` делает один вызов и завершается. Он проверяет `GET /health` и `GET /ready`, ждёт заданное число секунд и отправляет `POST /predict/pull` с телом `{}`. Локальная авторизация не требуется: Basic Auth для поставщика остаётся внутри API-контейнера. Скрипт не читает `.env` и не зависит от `.venv`.

Параметры по умолчанию:

- `ApiBaseUrl` — `http://localhost:5000`;
- `DelaySeconds` — `10` секунд после запуска;
- `HealthTimeoutSeconds` — `5` секунд для health и readiness;
- `PullTimeoutSeconds` — `60` секунд; внешний клиент API также имеет собственный timeout 10 секунд;
- `LogPath` — `state/live-capture-poller.log`.

#### Проверка перед регистрацией

Запустите Docker Desktop и API, затем выполните dry-run из корня проекта. Он проверяет только локальные health/readiness и не отправляет POST:

```powershell
docker compose up -d ms-api
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\scripts\live_capture\pull_once.ps1 `
  -DryRun -DelaySeconds 0
Get-Content .\state\live-capture-poller.log -Tail 10
```

Ожидается `DRY_RUN_OK health=UP ready=READY pull_sent=no`. Полный запуск скрипта без `-DryRun` и регистрация задачи инициируют реальные обращения к поставщику.

#### Создание задачи

Команды создают задачу `MarketScreenerML-LiveCapture` для текущего пользователя. Trigger выравнивается на начало следующей минуты и повторяется каждую минуту без даты окончания. `DelaySeconds 10` сдвигает POST примерно на десятую секунду. `Interactive` разрешает запуск только при входе пользователя; пароль не требуется.

```powershell
$TaskName = "MarketScreenerML-LiveCapture"
$ProjectRoot = (Resolve-Path ".").Path
$ScriptPath = Join-Path $ProjectRoot "scripts\live_capture\pull_once.ps1"
$LogPath = Join-Path $ProjectRoot "state\live-capture-poller.log"

$Action = New-ScheduledTaskAction `
  -Execute "powershell.exe" `
  -Argument "-NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$ScriptPath`" -ApiBaseUrl `"http://localhost:5000`" -DelaySeconds 10 -LogPath `"$LogPath`"" `
  -WorkingDirectory $ProjectRoot

$StartAt = (Get-Date).AddMinutes(1)
$StartAt = $StartAt.AddSeconds(-$StartAt.Second).AddMilliseconds(-$StartAt.Millisecond)
$Trigger = New-ScheduledTaskTrigger `
  -Once -At $StartAt `
  -RepetitionInterval (New-TimeSpan -Minutes 1) `
  -RepetitionDuration (New-TimeSpan -Days 1)
$Trigger.Repetition.Duration = ""

$Principal = New-ScheduledTaskPrincipal `
  -UserId ([System.Security.Principal.WindowsIdentity]::GetCurrent().Name) `
  -LogonType Interactive -RunLevel Limited
$Settings = New-ScheduledTaskSettingsSet `
  -MultipleInstances IgnoreNew -StartWhenAvailable `
  -ExecutionTimeLimit (New-TimeSpan -Minutes 2)

Register-ScheduledTask `
  -TaskName $TaskName -Action $Action -Trigger $Trigger `
  -Principal $Principal -Settings $Settings `
  -Description "MarketScreener ML: one live snapshot pull per minute"
```

Частота задаётся в `RepetitionInterval`, а задержка — в `-DelaySeconds`. Их можно изменить перед регистрацией, например на `New-TimeSpan -Minutes 2` и `-DelaySeconds 20`. Если увеличиваются задержка или `PullTimeoutSeconds`, нужно соответственно увеличить `ExecutionTimeLimit`. Точное время готовности данных у поставщика кодом проекта не подтверждено; 10 секунд являются начальной настройкой, которую следует проверить по результатам сбора.

#### Ручной запуск и статус

```powershell
Start-ScheduledTask -TaskName $TaskName
Get-ScheduledTask -TaskName $TaskName | Select-Object State
Get-ScheduledTaskInfo -TaskName $TaskName |
  Select-Object LastRunTime, LastTaskResult, NextRunTime
Get-Content .\state\live-capture-poller.log -Tail 30
```

`LastTaskResult = 0` означает успешный вызов, dry-run или пропуск уже работающего экземпляра; `1` означает ошибку скрипта. Ошибка одного запуска не отменяет следующие повторы trigger.

Остановка текущего запуска, отключение будущих запусков, повторное включение и удаление:

```powershell
Stop-ScheduledTask -TaskName $TaskName
Disable-ScheduledTask -TaskName $TaskName
Enable-ScheduledTask -TaskName $TaskName
Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
```

Последние snapshots проверяются командой из раздела «Запуск и расположение данных»:

```powershell
docker compose exec ms-api sh -c 'ls -lt /app/state/live-captures | head'
```

#### Устранение ошибок

- `FAILED stage=health`: проверьте Docker Desktop, `docker compose ps`, порт `5000` и `Invoke-RestMethod http://localhost:5000/health`.
- `FAILED stage=ready`: модели ещё не загружены; проверьте `/ready` и `docker compose logs --tail 100 ms-api`.
- `FAILED stage=pull http=500`: проверьте серверные настройки `MS_SOURCE_*`, не выводя их значения в журнал.
- `http=502`: ошибка источника, авторизации, доступности или JSON ответа поставщика.
- `http=503`: модели недоступны либо snapshot не записан; проверьте логи API, volume и свободное место.
- `web_status=Timeout`: превышен timeout скрипта; проверьте источник и загрузку API. При необходимости измените `PullTimeoutSeconds` и `ExecutionTimeLimit`.
- `SUCCESS ... rejected=N`: HTTP-запрос завершился успешно и snapshot сохранён, но N окон отклонены при валидации или inference. Проверьте diagnostic-коды в snapshot и логах API; при незакрытых окнах может потребоваться другая задержка.
- `SKIPPED reason=already_running`: предыдущий запуск ещё активен; параллельный POST не выполнялся.

#### Ограничения

Task Scheduler не гарантирует жёсткое реальное время. Пользователь должен быть вошёл в систему, Docker Desktop и `ms-api` должны работать. `StartWhenAvailable` помогает запустить пропущенную задачу, но не восстанавливает каждое пропущенное минутное окно. Endpoint запрашивает текущее окно поставщика без timestamp и не выполняет backfill. Повторные вызовы могут получить то же окно; каждый полученный ответ сохраняется как новый snapshot по существующим правилам API. Named mutex и `MultipleInstances IgnoreNew` предотвращают параллельные вызовы.

---

## 4. Финальная сверка файлов перед коммитом (PR)

Перед выполнением `git add` и `git commit` проверьте статус репозитория:

```powershell
# Синхронизация корневых манифестов и отчётов аудита
Copy-Item -Force data/manifests/canonical-data-manifest.json manifests/dataset-manifest.json
Copy-Item -Force data/reports/data-validation-report.md reports/data-audit.md

# Проверка списка файлов для коммита
git status
```

**Убедитесь перед отправкой PR:**

1. **Включены в коммит:** `README.md`, `pyproject.toml`, `requirements.txt`, `.gitignore`, `configs/*.yaml`, `src/`, `scripts/`, `tests/`, `docker/`, `compose.yml`, `artifacts/model_*_v1.joblib`, `artifacts/no_rd/model_1m_v1.joblib`, `manifests/*.json`, `manifests/no_rd/*.json`, `reports/*.md`, `reports/*.json`.
2. **Исключены из коммита (не отображаются в `git status`):** `.env`, `state/`, `data/raw/`, `data/processed/`, `data/labels/`, любые `*.csv`, `*.parquet`, `*.sqlite`.
