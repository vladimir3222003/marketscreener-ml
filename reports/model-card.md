# Model Card. Direction State (`1m` – `1D`)

## 1. Общая информация

- **Семейство моделей:** `direction-<tf>-v1` (`sklearn.ensemble.HistGradientBoostingClassifier`)
- **Задача:** классификация устойчивого текущего состояния направления рынка (`-1: SELL_HOLD`, `0: NEUTRAL`, `1: BUY_HOLD`) с отсечением краткосрочного шума.
- **Объём поставки:** Часть 1 (`1m`) и Часть 2 (`5m`, `15m`, `1h`, `4h`, `1D`) кейса MarketScreener. Модели `Turn Detection` и `Decision` в данную поставку не входят.
- **Передаваемые артефакты и манифесты:**
  - `1m` (основная, с `rd_value`, схема `1.1.0`, 16 признаков): `artifacts/model_1m_v1.joblib`, манифест `manifests/model_1m_manifest.json`.
  - `1m` (резервная, без `rd_value`, схема `1.0.0`, 12 признаков): `artifacts/no_rd/model_1m_v1.joblib`, манифест `manifests/no_rd/model_1m_manifest.json`.
  - `5m` (с `rd_value`, 16 признаков): `artifacts/model_5m_v1.joblib`, манифест `manifests/model_5m_manifest.json`.
  - `15m` (с `rd_value`, 16 признаков): `artifacts/model_15m_v1.joblib`, манифест `manifests/model_15m_manifest.json`.
  - `1h` (с `rd_value`, 16 признаков): `artifacts/model_1h_v1.joblib`, манифест `manifests/model_1h_manifest.json`.
  - `4h` (с `rd_value`, 16 признаков): `artifacts/model_4h_v1.joblib`, манифест `manifests/model_4h_manifest.json`.
  - `1D`: ML-артефакт не выпускается (`INSUFFICIENT_HISTORY_FOR_ML` на 26 днях истории; рекомендован прозрачный rule-based baseline).

---

## 2. Входной и выходной контракты

- **Вход:** закрытое окно матрицы `[lookbackSteps][6]` в порядке `[rd_value, open, high, low, close, volume]` от старых баров к новым, `symbol`, `tf` (`1m`, `5m`, `15m`, `1h`, `4h`), `windowEndTimestamp` (Unix ms UTC, время открытия последнего бара):
  - `1m`, `5m`, `15m`: `lookbackSteps = 64`;
  - `1h`: `lookbackSteps = 32`;
  - `4h`: `lookbackSteps = 16`.
- **Правило No False Readiness:** при неполном окне (`< lookbackSteps` баров, `WARMUP`), разрыве временной последовательности, незакрытом последнем баре, устаревании окна (`> 15 минут` сверх длительности свечи) или некорректных OHLCV/NaN сервис возвращает `422 REJECTED` с диагностическим кодом и не формирует торговый сигнал (`predicted_turn_state = null`).
- **Выход:** `symbol`, `timeframe`, `windowEndTimestamp`, `generatedAt`, `predicted_turn_state` (`SELL_HOLD`, `NEUTRAL`, `BUY_HOLD`), `state_probabilities`, `model_version`, `feature_schema_version`.
- **Пакетный и live-интерфейсы:** `POST /predict/batch` поддерживает конверт MarketScreener `model-window-64x6-v1`; `POST /predict/pull` забирает актуальный снимок по Basic Auth из `MS_SOURCE_API_URL` (учётные данные изолированы в `.env`) и фиксирует `receivedAtMs`.

---

## 3. Параметры модели и постобработки

- **Гиперпараметры `HistGradientBoostingClassifier`:** `learning_rate=0.05`, `max_iter=400`, `max_leaf_nodes=63`, `min_samples_leaf=500` (адаптивно масштабируется для старших ТФ), `l2_regularization=1.0`, `class_weight="balanced"`, `early_stopping=False`, `seed=42`.
- **Каузальное сглаживание (`SmootherState` per symbol & timeframe):** на `1m` используются подобранные на `val` пороги `enter_threshold=0.6`, `exit_threshold=0.4`, `confirm_bars=1`, `min_confidence=0.0` (для старших ТФ параметры гистерезиса сохранены в соответствующих манифестах `manifests/model_<tf>_manifest.json`). Состояние сглаживателя автоматически сбрасывается в `NEUTRAL` при пропуске бара (`gap != bar_duration_ms`) или смене инструмента.

---

## 4. Метрики на независимом `test` (`2026-10-24` — `2026-10-27`)

| Таймфрейм | Версия / Признаки | `majority` (Macro F1) | `rule_momentum` (Macro F1) | `logreg` (Macro F1) | `HGB` raw / smoothed (Macro F1) | Итоговая оценка |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **`1m`** | `1.1.0` (С RD, 16) | 0.2843 | 0.3286 | 0.4447 | 0.3669 / **0.4746** | Лучший результат (`false_entry_rate = 68.74%`, `165.05` перекл./1000) |
| **`1m`** | `1.0.0` (Без RD, 12) | 0.2843 | 0.3286 | 0.3269 | 0.2977 / **0.3557** | Независимый резерв без риска пересчёта RD (`false_entry_rate = 83.94%`) |
| **`5m`** | С RD (16) | 0.2835 | 0.3326 | 0.3452 | 0.3444 / **0.4398** | Уверенно превосходит все бейзлайны (`+0.1072` к rule-based) |
| **`15m`** | С RD (16) | 0.2768 | 0.3429 | 0.3464 | 0.3694 / **0.4130** | Уверенно превосходит все бейзлайны (`+0.0701` к rule-based) |
| **`1h`** | С RD (16) | 0.2802 | 0.3312 | 0.3098 | 0.3366 / **0.3559** | Превосходит бейзлайны (`+0.0247` к rule-based) |
| **`4h`** | С RD (16) | 0.2814 | 0.3014 | 0.2890 | **0.3308** / 0.3243 | На границе `stratified_random` (0.3415); ограничен размер выборки |
| **`1D`** | — | — | — | — | — | Недостаточно истории (`26` дней) для ML-обучения и валидации |

---

## 5. Известные ограничения и условия эксплуатации

1. **Не является торговым роботом:** модель формирует только аналитические сигналы состояния без управления капиталом и выставления реальных заявок.
2. **Ограничения `rd_value` в v1:** в исторических CSV до 16.12.2026 возможен пересчёт `rd_value`, а на границах 4-часовых интервалов (`00:00..20:00 UTC`) средний скачок `|ΔRD|` в 7.24 раза выше внутридневного (`0.2566` против `0.0354`). Для воспроизводимости при онлайн-эмуляции сервис логирует снимки ответов API вместе с `receivedAtMs` (`MS_LIVE_CAPTURE_DIR`).
3. **Ограничение глубины истории для `4h` и `1D`:** на 26 календарных днях архива для `4h` доступно ~156 баров на инструмент (недостаточно для устойчивой калибровки постобработки на `val`), а для `1D` — 26 баров (ML-модель не применяется до накопления ≥ 180 дней истории).
4. **Запрещённые поля:** `signal_barrier` и `custom_label` полностью исключены из обучения, признаков, весов и фильтрации.
