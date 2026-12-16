# src/models: бейзлайны и direction-state модель (T-08, T-09)

## Что внутри

| Файл | Назначение |
|---|---|
| `contract.py` | Контракт входного датасета, проверки (в том числе запрет `signal_barrier`), сегменты по gap |
| `baselines.py` | `predict_direction_baseline` (momentum, автор @syzrunba), `MajorityBaseline`, `StratifiedRandomBaseline`, `momentum_scores` / `momentum_rule` |
| `tabular.py` | `DirectionModel`: HistGradientBoosting (sklearn, CPU), сохранение и загрузка `.joblib` с проверкой версии, sha256 и порядка признаков |
| `smoothing.py` | Каузальная постобработка против частых переключений: гистерезис, `confirm_bars`, `min_confidence`, сброс на gap. Один и тот же `step()` для offline и online |
| `stability.py` | Метрики: отчёт по классам, confusion matrix, macro F1, переключения на 1000 баров, длительность состояний, доля коротких серий, ложные входы, задержка, разбивка по дням |
| `train.py` | CLI `cc-train`: majority, rule, ML, сглаживание, отчёты и manifest |

## Что нужно от соседних модулей

Один parquet-файл (или папка parquet-файлов), по строке на минутный бар:

| Колонка | Кто даёт | Значение |
|---|---|---|
| `timestamp`, `symbol`, `close` | canonical data (@syzrunba) | как в `data/processed/canonical` |
| `label` | T-06 (@Marks_Ded) | -1 / 0 / 1, NA, если метка не определена (хвост горизонта, gap) |
| признаки | T-07 (@anastasia_kolevatykh) | числовые колонки; их список и порядок задаются в `feature-schema.json` (`{"version": ..., "features": [...]}`) |
| `split` | T-05 (@syzrunba) | `train` / `val` / `test`; строки purge/embargo помечаются любым другим значением, например `purge` |

Проверки при загрузке: нет дубликатов `(symbol, timestamp)`; метки только из {-1, 0, 1}; нет `inf`; сплиты идут по времени без пересечений (train < val < test); колонки с `signal_barrier` в названии запрещены.

## Запуск

```powershell
python -m src.models.train --dataset data/processed/direction_1m_dataset.parquet --feature-schema manifests/feature-schema.json --label-definition manifests/label-definition.json --config configs/models_1m.yaml
```

Результат:

- `artifacts/model_1m_v1.joblib` (в git не коммитится)
- `manifests/model_1m_manifest.json`: версии, sha256 артефакта и данных, признаки, mapping классов, параметры сглаживания, распределение классов по сплитам
- `reports/baselines_1m.json`: majority, stratified, rule, rule + сглаживание
- `reports/model_1m_metrics.json`: перебор параметров на val и полные метрики

Подбор идёт только на val. `--evaluate-test` добавляет test и ставит в manifest `test_evaluated: true`. Его запускаем **один раз**, когда параметры зафиксированы.

## Как выбирается сглаживание

`objective = macro_f1 - switch_penalty * max(0, переключения_модели / переключения_меток - 1)`

Штраф начисляется только за переключения сверх тех, что есть в самих метках. Задержку из-за `confirm_bars` видно в `lag`.

## Online (для T-11 / T-26)

```python
model = DirectionModel.load(path, expected_sha256=manifest["artifact"]["sha256"],
                            expected_feature_names=schema_features)
proba = model.predict_proba(features_row)[0]          # [p_sell, p_neutral, p_buy]
state = SmootherState.from_dict(store.get(symbol)) if symbol in store else SmootherState()
state, output, low_conf = step(state, proba, window_end_ts, model.smoothing)
store[symbol] = state.to_dict()                       # переживает рестарт
```

Если `window_end_ts` отличается от предыдущего больше чем на 1 минуту, `step()` сам сбрасывает состояние в NEUTRAL. Дубликат того же окна сервис должен отсечь раньше, через идемпотентность (T-26): повторный `step()` по тому же окну сбросит состояние.

## Тесты

```powershell
python -m pytest tests/models -q
```

Проверяется: offline-сглаживание совпадает с пошаговым online, включая сериализацию состояния; будущие proba не меняют прошлые выходы; gap и смена инструмента дают сброс; гистерезис, low confidence и confirm; запрет `signal_barrier`; пересечение сплитов; roundtrip артефакта и диагностические отказы; end-to-end обучение на синтетике; воспроизводимость двух запусков.
